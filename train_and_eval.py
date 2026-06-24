"""
TakeMeter — train & evaluate, local mirror of the Colab starter notebook.

This is a standalone alternative to the Colab notebook. It runs the same
pipeline end to end so you can reproduce results outside Colab if you want.
The section numbers match the notebook so the README references line up.

  Section 1: load label map + CSV
  Section 2: train/val/test split (70/15/15, stratified) + tokenize
  Section 3: fine-tune distilbert-base-uncased
  Section 4: evaluate fine-tuned model on the test set (+ confusion matrix png)
  Section 5: zero-shot Groq baseline on the SAME test set     <-- PLACEHOLDER KEY
  Section 6: side-by-side comparison -> evaluation_results.json

USAGE
  pip install transformers datasets scikit-learn torch matplotlib groq
  export GROQ_API_KEY=your_key_here     # <-- add manually; see Section 5
  python3 train_and_eval.py

If GROQ_API_KEY is unset, Section 5 is skipped and Section 6 records the
fine-tuned numbers only (with the baseline fields left null). Everything else
still runs.

NOTE: fine-tuning on CPU is slow. Use a GPU (Colab T4) for real runs. This file
is provided so the pipeline is fully reproducible and inspectable; the official
deliverable path is still the Colab notebook.
"""

import json
import os

import numpy as np


def _load_dotenv(path=".env"):
    """Minimal .env loader so GROQ_API_KEY is picked up without `export`."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
CSV_PATH = "data/takes.csv"
MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "takemeter-model"
SEED = 42

# --- Hyperparameters -------------------------------------------------------
# Notebook defaults are 3 epochs / lr 2e-5 / batch 16. KEY DECISION (see README):
# we train for 5 epochs instead of 3. With only ~150 training examples, 3 epochs
# underfits the hard analysis<->hot_take boundary (val macro-F1 still climbing at
# epoch 3); 5 epochs + load_best_model_at_end on val macro-F1 captures the gain
# without overfitting. lr and batch size left at notebook defaults.
NUM_EPOCHS = 5
LEARNING_RATE = 2e-5
BATCH_SIZE = 16

# Section 1: label map (must match strings in the CSV `label` column)
LABELS = ["analysis", "hot_take", "reaction"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}


# ----------------------------------------------------------------------------
# Section 1: load CSV
# ----------------------------------------------------------------------------
def load_data():
    import csv

    texts, labels = [], []
    with open(CSV_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(row["text"])
            labels.append(LABEL2ID[row["label"].strip()])
    print(f"[1] Loaded {len(texts)} examples from {CSV_PATH}")
    from collections import Counter

    dist = Counter(ID2LABEL[l] for l in labels)
    for lab in LABELS:
        print(f"    {lab:10s} {dist[lab]:3d}")
    return texts, labels


# ----------------------------------------------------------------------------
# Section 2: split + tokenize
# ----------------------------------------------------------------------------
def split_and_tokenize(texts, labels):
    from sklearn.model_selection import train_test_split
    from transformers import AutoTokenizer

    # 70 / 15 / 15 stratified
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        texts, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED
    )
    print(f"[2] split  train={len(X_tr)}  val={len(X_val)}  test={len(X_te)}")

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    def enc(texts_):
        return tok(texts_, truncation=True, padding=True, max_length=128)

    from datasets import Dataset

    def make(texts_, labels_):
        d = Dataset.from_dict({"text": texts_, "label": labels_})
        return d.map(lambda b: enc(b["text"]), batched=True)

    return (
        make(X_tr, y_tr),
        make(X_val, y_val),
        make(X_te, y_te),
        (X_te, y_te),  # keep raw test text for baseline + error analysis
        tok,
    )


def _metrics(y_true, y_pred):
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "report": classification_report(
            y_true, y_pred, target_names=LABELS, output_dict=True, zero_division=0
        ),
    }


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    from sklearn.metrics import accuracy_score, f1_score

    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


# ----------------------------------------------------------------------------
# Section 3 + 4: fine-tune and evaluate
# ----------------------------------------------------------------------------
def train_and_eval_finetuned(train_ds, val_ds, test_ds, raw_test, tok):
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        seed=SEED,
        logging_steps=10,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
    )
    print("[3] fine-tuning...")
    trainer.train()

    print("[4] evaluating fine-tuned model on test set...")
    pred = trainer.predict(test_ds)
    y_true = pred.label_ids
    logits = pred.predictions
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    y_pred = probs.argmax(axis=-1)
    conf = probs.max(axis=-1)

    m = _metrics(y_true, y_pred)
    print(f"    fine-tuned accuracy={m['accuracy']:.3f}  macro_f1={m['macro_f1']:.3f}")

    _save_confusion_matrix(y_true, y_pred, "confusion_matrix.png")

    # dump wrong predictions for the README error analysis
    X_te, _ = raw_test
    wrong = []
    for i, (yt, yp) in enumerate(zip(y_true, y_pred)):
        if yt != yp:
            wrong.append(
                {
                    "text": X_te[i],
                    "true": ID2LABEL[int(yt)],
                    "pred": ID2LABEL[int(yp)],
                    "confidence": round(float(conf[i]), 3),
                }
            )
    with open("wrong_predictions.json", "w") as f:
        json.dump(wrong, f, indent=2)
    print(f"    wrote {len(wrong)} wrong predictions to wrong_predictions.json")

    trainer.save_model(OUTPUT_DIR)
    tok.save_pretrained(OUTPUT_DIR)
    return m, (y_true, y_pred, conf)


def _save_confusion_matrix(y_true, y_pred, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))))
    disp = ConfusionMatrixDisplay(cm, display_labels=LABELS)
    disp.plot(cmap="Blues", values_format="d")
    plt.title("TakeMeter — fine-tuned confusion matrix")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    print(f"    saved {path}")
    # also print the matrix as text for the README markdown table
    print("    confusion matrix (rows=true, cols=pred):")
    print("            " + "  ".join(f"{l[:8]:>8s}" for l in LABELS))
    for i, lab in enumerate(LABELS):
        print(f"    {lab:8s} " + "  ".join(f"{cm[i][j]:8d}" for j in range(len(LABELS))))


# ----------------------------------------------------------------------------
# Section 5: zero-shot Groq baseline  ---  PLACEHOLDER / fill GROQ_API_KEY
# ----------------------------------------------------------------------------
BASELINE_PROMPT = """You are classifying a comment from the r/soccer subreddit into exactly one of three categories that describe HOW it engages with the game.

analysis  - makes a structured argument backed by specific, verifiable evidence (stats, named tactical sequences, concrete comparisons). The reasoning would stand even if you removed the opinion.
hot_take  - a bold, confident evaluative claim asserted WITHOUT supporting evidence (rankings, "X is overrated/finished/the GOAT", sweeping generalisations). It asserts rather than argues.
reaction  - an immediate emotional response to a specific event/result, with little or no argument. Expresses a feeling in the moment.

Rules:
- If the post gives specific verifiable evidence used as reasoning -> analysis (even if it is also opinionated).
- A single decorative/cherry-picked stat wrapped in a verdict is NOT analysis -> hot_take.
- If it is mainly venting a feeling about a live moment -> reaction.

Respond with ONLY the single label: analysis, hot_take, or reaction. No other text.

Comment:
\"\"\"{post}\"\"\"
Label:"""


def run_groq_baseline(raw_test):
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print("[5] GROQ_API_KEY not set -> skipping baseline (placeholder).")
        print("    Set it and re-run, or run Section 5 of the Colab notebook.")
        return None

    from groq import Groq

    client = Groq(api_key=api_key)
    X_te, y_te = raw_test
    preds, unparsed = [], 0
    print(f"[5] running zero-shot baseline on {len(X_te)} test examples...")
    for text in X_te:
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": BASELINE_PROMPT.format(post=text)}],
            temperature=0,
            max_tokens=10,
        )
        raw = resp.choices[0].message.content.strip().lower()
        match = next((l for l in LABELS if l in raw), None)
        if match is None:
            unparsed += 1
            match = "hot_take"  # fallback to majority-ish; counted as unparsed
        preds.append(LABEL2ID[match])

    pct_unparsed = unparsed / len(X_te) * 100
    print(f"    unparseable responses: {unparsed} ({pct_unparsed:.1f}%)")
    if pct_unparsed > 10:
        print("    WARNING: >10% unparseable — tighten the prompt output format.")
    m = _metrics(y_te, preds)
    print(f"    baseline accuracy={m['accuracy']:.3f}  macro_f1={m['macro_f1']:.3f}")
    return m


# ----------------------------------------------------------------------------
# Section 6: comparison + export
# ----------------------------------------------------------------------------
def export_results(ft_metrics, base_metrics):
    out = {
        "labels": LABELS,
        "hyperparameters": {
            "base_model": MODEL_NAME,
            "epochs": NUM_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
        },
        "fine_tuned": {
            "accuracy": ft_metrics["accuracy"],
            "macro_f1": ft_metrics["macro_f1"],
            "per_class": ft_metrics["report"],
        },
        "baseline_zero_shot_groq": None
        if base_metrics is None
        else {
            "model": "llama-3.3-70b-versatile",
            "accuracy": base_metrics["accuracy"],
            "macro_f1": base_metrics["macro_f1"],
            "per_class": base_metrics["report"],
        },
    }
    with open("evaluation_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("[6] wrote evaluation_results.json")
    if base_metrics is not None:
        print(
            f"    baseline acc {base_metrics['accuracy']:.3f}  ->  "
            f"fine-tuned acc {ft_metrics['accuracy']:.3f}  "
            f"(delta {ft_metrics['accuracy'] - base_metrics['accuracy']:+.3f})"
        )


def main():
    texts, labels = load_data()
    train_ds, val_ds, test_ds, raw_test, tok = split_and_tokenize(texts, labels)
    ft_metrics, _ = train_and_eval_finetuned(train_ds, val_ds, test_ds, raw_test, tok)
    base_metrics = run_groq_baseline(raw_test)
    export_results(ft_metrics, base_metrics)


if __name__ == "__main__":
    main()
