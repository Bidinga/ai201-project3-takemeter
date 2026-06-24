"""
TakeMeter — simple classifier interface (stretch: deployed interface).

Loads the fine-tuned model and classifies a post, printing the predicted label
and confidence. Works two ways:

  # one-off
  python3 classify.py "Haaland is overrated, simple as that"

  # interactive REPL
  python3 classify.py
  > paste a post, hit enter, get label + confidence

  # optional web UI (if gradio is installed): python3 classify.py --web

Requires a trained model in ./takemeter-model (produced by train_and_eval.py or
downloaded from the Colab run). Install: pip install transformers torch
(and `gradio` only if you want --web).
"""

import sys

MODEL_DIR = "takemeter-model"


def load():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    id2label = model.config.id2label

    def predict(text):
        inputs = tok(text, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
        idx = int(probs.argmax())
        return id2label[idx], float(probs[idx]), {
            id2label[i]: round(float(p), 3) for i, p in enumerate(probs)
        }

    return predict


def main():
    args = [a for a in sys.argv[1:]]

    if "--web" in args:
        import gradio as gr

        predict = load()

        def fn(text):
            label, conf, dist = predict(text)
            return f"{label}  ({conf:.1%})", dist

        gr.Interface(
            fn=fn,
            inputs=gr.Textbox(lines=4, label="Paste an r/soccer post"),
            outputs=[gr.Label(label="Prediction"), gr.JSON(label="All class probabilities")],
            title="TakeMeter",
            description="Is this analysis, a hot take, or a reaction?",
        ).launch()
        return

    predict = load()

    if args:  # one-off mode
        text = " ".join(args)
        label, conf, dist = predict(text)
        print(f"\n  {label}   (confidence {conf:.1%})")
        print(f"  all: {dist}\n")
        return

    # interactive REPL
    print("TakeMeter — paste a post and press enter (Ctrl-C to quit).\n")
    try:
        while True:
            text = input("> ").strip()
            if not text:
                continue
            label, conf, dist = predict(text)
            print(f"    -> {label}  (confidence {conf:.1%})   {dist}\n")
    except (KeyboardInterrupt, EOFError):
        print("\nbye.")


if __name__ == "__main__":
    main()
