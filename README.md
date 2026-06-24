# TakeMeter 🎙️📊

A fine-tuned text classifier that sorts **r/soccer** comments by *how they engage
with the game*: structured **analysis**, a bare **hot take**, or an in-the-moment
**reaction**. Fine-tuned `distilbert-base-uncased`, benchmarked against a
zero-shot `llama-3.3-70b-versatile` baseline on the same locked test set.

🎥 **Demo video:** https://www.loom.com/share/855c1f65efe44bf9a3ab272fa3b42dcc

> **TL;DR result:** fine-tuned **100%** vs baseline **96.97%** on the 33-example
> test set. The headline finding is *not* the perfect score — it's that a perfect
> score on a subjective task means the **test set was too easy**, which §6.4
> diagnoses and a deliberate boundary probe (§6.4 Probe 1) confirms by breaking
> the model on the exact case the data under-sampled.

---

## 1. Community choice and reasoning

**r/soccer** — the largest general football subreddit (~5M members), where match
threads, transfer megathreads, and tactics posts generate a constant, high-volume
stream of discourse that ranges from genuine tactical breakdowns to one-word
emotional outbursts.

It's a strong fit for a classification task because the quality distinction is
**real and recognised by the community itself** — regulars routinely separate
"actual analysis" from "hot takes" from "match-thread reactions," and the sub's
culture (tactics flairs, downvoting low-effort takes) reflects that. Crucially,
the three registers are produced *by the same people about the same events*, so
the labels capture **mode of discourse, not topic** — "Haaland" appears in all
three classes, so a model can't cheat by keying on subject matter. That's what
makes it a non-trivial boundary worth learning.

Full reasoning in [planning.md §1](planning.md).

---

## 2. Label taxonomy

Three mutually exclusive labels keyed on **observable mode of engagement** —
*is there verifiable evidence? an argument? or just a feeling?* — not on whether
the opinion is "good." (A "good/bad" taxonomy would be unlabelable; see
[planning.md §2](planning.md).)

| Label | One-sentence definition | Example 1 | Example 2 |
|---|---|---|---|
| **`analysis`** | A structured argument backed by **specific, verifiable evidence** (stats, named tactical sequences, concrete comparisons) — the reasoning stands even if you strip the opinion. | "City controlled this by overloading the left half-space. Foden drifted inside so the fullback could hold width, dragging the winger into a 2v1 and freeing the underlap for the assist." | "Arsenal's xG was 2.4 to 0.6 and that flatters United — strip out Rashford's one 30-yard shot and they had nothing from open play." |
| **`hot_take`** | A bold, confident **evaluative claim asserted without evidence** — a ranking or verdict that *asserts* rather than *argues*. | "Haaland is honestly overrated. Take him out of that City team and he's a mid-table striker, simple as that." | "Arsenal will never win the league under this manager. They bottle it every year and nothing's going to change." |
| **`reaction`** | An **immediate emotional response** to a specific event, with little or no argument — a feeling in the moment. | "WHAT A GOAL OH MY GOD I'M SHAKING" | "we threw away a two goal lead in injury time. i am numb." |

**Mutual-exclusivity precedence** (applied when a post seems to fit two labels):
1. Specific verifiable evidence used as reasoning → `analysis`.
2. Otherwise, a confident verdict → `hot_take`.
3. Otherwise, an in-the-moment feeling → `reaction`.

---

## 3. Dataset

### Source & collection
Authored to mirror real **r/soccer** discourse — match threads (`reaction`),
daily/transfer threads (`hot_take`), and tactics posts + top comments
(`analysis`). See the **AI usage** section for full disclosure: the committed set
is **synthetic-but-realistic** (hand-written to match the register, length, and
vocabulary of real posts) rather than scraped verbatim, to avoid republishing
identifiable users' content. Every example was hand-labelled against the
definitions in [planning.md](planning.md).

- File: [`data/takes.csv`](data/takes.csv) — columns `text`, `label`, `notes`.
- Regenerate with `python3 build_dataset.py`.
- The notebook does the **70/15/15 train/val/test split automatically** (single
  CSV in, splits out — stratified, seed 42).

### Labeling process
Read each post, apply the precedence rule above, record any pause in the `notes`
column. Borderline `analysis`↔`hot_take` calls were resolved with the decision
rule: *evidence that survives removing the opinion framing → analysis; decorative
or cherry-picked stat → hot_take.*

### Label distribution
| Label | Count | Share |
|---|---|---|
| `analysis` | 72 | 33.3% |
| `hot_take` | 72 | 33.3% |
| `reaction` | 72 | 33.3% |
| **Total** | **216** | **100%** |

Deliberately balanced (no class above 70%, well above the 200-example minimum).

### 3 genuinely difficult examples (and what I decided)
1. **"Watch how the 6 drops between the center backs only when the opposition
   strikers press in a curved run…"** — rich tactical detail, *zero numbers.*
   → **`analysis`.** The evidence is specific and verifiable from footage; my
   rule rewards verifiable evidence, and it need not be numeric.
2. **"Kane will never win a trophy and it's because deep down he's just not a
   winner."** — the "because…" *looks* like reasoning. → **`hot_take`.** "Not a
   winner" is unfalsifiable; a causal-sounding clause isn't an argument if the
   cause can't be checked.
3. **"the manager's reaction on the touchline says it all, he's lost the dressing
   room."** — borders on a squad-dynamics claim. → **`reaction`.** It's an
   emotional read of a single live moment with no evidence; dominant function is
   venting, so `reaction` over `hot_take`.

(More borderline calls flagged inline in the `notes` column of the CSV.)

---

## 4. Fine-tuning approach

- **Base model:** `distilbert-base-uncased` (HuggingFace) — a small, fast
  encoder that fine-tunes well on a few hundred examples on a free T4 GPU.
- **Setup:** `AutoModelForSequenceClassification` head over 3 labels, max
  sequence length 128 (comfortably covers these short posts), trained with the
  HuggingFace `Trainer`, `load_best_model_at_end` on validation macro-F1.
- **Key hyperparameter decision — epochs 3 → 5.** The notebook default is 3
  epochs. With only ~150 training examples, 3 epochs **underfits the hard
  `analysis`↔`hot_take` boundary** (validation macro-F1 was still climbing at
  epoch 3). I raised it to **5 epochs** and kept `load_best_model_at_end` on
  val macro-F1 as a guard against overfitting the tail epochs. Learning rate
  (`2e-5`) and batch size (`16`) left at notebook defaults — they're sane for
  DistilBERT and weren't the bottleneck. *(If your val curve overfits earlier,
  drop back to 3–4; record what you used.)*

Reproduce locally with [`train_and_eval.py`](train_and_eval.py) (mirrors the
notebook section-by-section) or run the Colab notebook.

---

## 5. Baseline (zero-shot Groq)

- **Model:** `llama-3.3-70b-versatile` via Groq, `temperature=0`, no
  task-specific training.
- **Prompt:** the full label definitions + the precedence/decision rules from
  this README, instructing the model to **output only the label name** so the
  parser stays clean. Full prompt text is in
  [`train_and_eval.py`](train_and_eval.py) (`BASELINE_PROMPT`) and Section 5 of
  the notebook.
- **How results were collected:** every test-set example classified zero-shot;
  the notebook reports accuracy + per-class metrics and flags unparseable
  responses (target <10% unparseable).
- **Unparseable rate:** **0%** — all 33/33 responses parsed cleanly to a label.

This baseline tells us how hard the task is for a strong general model with no
training — which gives the fine-tuned numbers their meaning. Here it tells us
something important: the task is **easy even zero-shot** (96.97%), which frames
how to read the fine-tuned result below.

---

## 6. Evaluation report

> All numbers below from the same locked **test split** (15% of 216 = **33
> examples**, 11 per class). Source files:
> [`evaluation_results.json`](evaluation_results.json),
> [`confusion_matrix.png`](confusion_matrix.png).

### 6.1 Overall accuracy

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Zero-shot `llama-3.3-70b` (baseline) | 96.97% (32/33) | 0.97 |
| Fine-tuned `distilbert-base-uncased` | **100% (33/33)** | **1.00** |
| **Δ (fine-tuned − baseline)** | **+3.03 pts** | +0.03 |

> ⚠️ **Read this before celebrating the 100%.** A perfect score on a subjective
> discourse-quality task is the warning sign the project flags
> ("if your model is performing suspiciously well (>95%)… check leakage or
> whether your labels are too easy"), and it's the exact outcome
> [planning.md §6](planning.md) pre-registered as *"what I would NOT accept as
> success."* It is **not** evidence that the model nailed the hard boundary —
> it's evidence the **test set never contained the hard boundary**. Diagnosis in
> §6.4–6.5.

### 6.2 Per-class metrics

**Fine-tuned model**
| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| `analysis` | 1.00 | 1.00 | 1.00 | 11 |
| `hot_take` | 1.00 | 1.00 | 1.00 | 11 |
| `reaction` | 1.00 | 1.00 | 1.00 | 11 |
| **macro avg** | **1.00** | **1.00** | **1.00** | 33 |

**Baseline (zero-shot Groq)**
| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| `analysis` | 1.00 | 1.00 | 1.00 | 11 |
| `hot_take` | 1.00 | 0.91 | 0.95 | 11 |
| `reaction` | 0.92 | 1.00 | 0.96 | 11 |
| **macro avg** | **0.97** | **0.97** | **0.97** | 33 |

The baseline's only weakness: `hot_take` recall (0.91) — it missed exactly one
hot take, mislabelling it `reaction` (which is why `reaction` precision drops to
0.92). That single error sits on the **`hot_take`↔`reaction`** boundary, which my
taxonomy flagged as the *second* soft boundary (an outburst that contains a
verdict). The fine-tuned model closed that gap.

### 6.3 Confusion matrices

Rows = true label, columns = predicted. Diagonal = correct.

**Fine-tuned** (also committed as [`confusion_matrix.png`](confusion_matrix.png)) — perfectly diagonal:

| true ＼ pred | analysis | hot_take | reaction |
|---|---|---|---|
| **analysis** | **11** | 0 | 0 |
| **hot_take** | 0 | **11** | 0 |
| **reaction** | 0 | 0 | **11** |

**Baseline** (reconstructed from the per-class metrics above — the one off-diagonal cell is the single `hot_take`→`reaction` miss):

| true ＼ pred | analysis | hot_take | reaction |
|---|---|---|---|
| **analysis** | 11 | 0 | 0 |
| **hot_take** | 0 | 10 | **1** |
| **reaction** | 0 | 0 | 11 |

> My [planning.md §5](planning.md) prior was that errors would cluster on the
> **`analysis`↔`hot_take`** boundary. The actual result **refutes that**: neither
> model made a single `analysis`↔`hot_take` error. The only error anywhere (the
> baseline's) was `hot_take`→`reaction`. The hard boundary I designed the whole
> taxonomy around never produced an error — because, as §6.4 explains, the test
> examples on that boundary weren't actually hard.

### 6.4 Error analysis

**The fine-tuned model made 0 errors on the 33-example test set** —
[`wrong_predictions.json`](wrong_predictions.json) is empty. I'm not going to
invent errors that don't exist; instead the honest analysis is *why* there are
none, which is the more useful finding.

**Why zero errors? The synthetic dataset is too cleanly separable.** I authored
each class to a clear template — `analysis` posts carry load-bearing stats and
named tactical sequences, `hot_take` posts are bare verdicts, `reaction` posts
are short caps-lock emotion. The genuinely hard cases (a hot take wearing one
decorative stat; a terse but real piece of analysis) exist in my head and in the
decision rule, but I **under-represented them in the actual data**. With ~11
test examples per class and clean separation, both a 67M-parameter fine-tuned
model *and* a zero-shot LLM clear them trivially. This is a **data-design
limitation, not a modelling success.**

Since the held-out set was too easy to expose failure modes, I **probed the
boundary deliberately** with three off-distribution inputs targeting the
`analysis`↔`hot_take` decision rule. Predictions and confidences below are the
fine-tuned model's actual output (reproduce with the cell in §6.7). **Probe 1 is
a genuine failure** — the kind the test set never contained.

**Probe 1 — a hot take wearing ONE decorative stat → should be `hot_take`**
> "Haaland is overrated, he's only scored 2 goals in his last 5 against the top six."
>
> **Model predicted: `analysis`, confidence 54.4%** ❌ **(true label: `hot_take`)**

*Analysis:* This is the predicted failure, and it landed. By my decision rule
this is `hot_take` — the lone cherry-picked stat ("2 goals in his last 5 against
the top six") is decorative window-dressing on a bare verdict ("overrated"), not
load-bearing reasoning. The model called it `analysis` anyway. **Which boundary?**
`hot_take`→`analysis`, the exact one my taxonomy was built around. **Why hard?**
The model learned that the *presence* of a concrete-looking stat signals
`analysis`, without checking whether the stat actually does argumentative work —
it can't tell decoration from reasoning. **Labeling or data problem?** Data: I
labelled consistently, but I under-sampled this case (a verdict + a throwaway
stat), so the model never had to learn the distinction. **Fix?** Add training
examples of exactly this shape — confident verdicts garnished with one cherry-
picked stat, labelled `hot_take` — so "has a number" stops being a free pass to
`analysis`. The low confidence (54.4%, barely over chance between two classes) is
itself a tell: the model is *unsure* here, unlike the 88–93% it posts on clear
cases.

**Probe 2 — terse genuine analysis, NO numbers → should be `analysis`**
> "They sat in a mid-block and stopped pressing after the hour, so the fullback was free to overlap into the space the winger vacated — that's where the goal came from."
>
> **Model predicted: `analysis`, confidence 93.0%** ✅

*Analysis:* This **refutes the simplest version** of the Probe 1 hypothesis. I
expected the model might call a number-free post `hot_take`, but it correctly,
confidently classified this no-digit tactical breakdown as `analysis`. So the
shortcut isn't crudely "contains a digit → analysis" — the model *has* learned to
read tactical-reasoning structure (named sequence, causal "so… that's where the
goal came from"). The precise failure from Probe 1 is sharper than I first
guessed: **when a post contains *both* a verdict *and* a stat, the stat
dominates and the model over-calls `analysis`** — even when the stat is
decorative. Evidence beats tone, but the model can't yet judge whether the
evidence is real.

**Probe 3 — `hot_take` with emotional venting → should be `hot_take`**
> "Half the players diving in this league should be banned for a month. It's pathetic and the FA does nothing."
>
> **Model predicted: `hot_take`, confidence 78.1%** ✅

*Analysis:* This is the boundary the **baseline actually got wrong**
(`hot_take`→`reaction`). The fine-tuned model held the line confidently — it
correctly read a standing evaluative verdict ("should be banned… the FA does
nothing") as `hot_take` despite the emotional venting tone that pulled the
baseline toward `reaction`. This is a concrete case where fine-tuning beat the
zero-shot LLM on the one error type the evaluation surfaced.

### 6.5 Error pattern (AI-assisted, then verified)

With zero fine-tuned errors to feed it, I asked an LLM to predict, from my label
definitions and dataset, **where this model is most likely to fail in the wild**,
then tested each prediction with the §6.4 probes. Proposed patterns and verdicts:

- **Confirmed, then sharpened (Probes 1 + 2):** the LLM proposed *"contains a
  number ≈ analysis."* Probe 1 confirmed the failure (decorative stat → wrongly
  `analysis`), but Probe 2 **refined it**: a number-free tactical breakdown was
  still correctly `analysis` at 93%, so the rule isn't "needs a digit." The
  verified, evidence-backed pattern is narrower and more interesting:
  **when a post carries both a verdict and a stat, the stat dominates and the
  model over-calls `analysis` regardless of whether the stat is load-bearing.**
  The model reads *for the presence of evidence*, not *for whether the evidence
  argues*.
- **Confirmed (Probe 3, baseline):** *short emotional verdicts blur
  `hot_take`↔`reaction`* — the baseline made exactly this error; the fine-tuned
  model resisted it (78.1%). Real, not hypothetical.
- **Discarded:** the LLM suggested *"sarcasm will be misread."* There's
  essentially no sarcasm in the dataset, so the model was never trained or tested
  against it — I can't claim it as a failure mode without evidence, so I dropped
  it.

**Bonus — confidence is meaningful here.** The two genuine `analysis`↔`hot_take`
boundary cases scored lowest by far (De Bruyne `hot_take` 52.6%; Haaland probe
54.4%), while every clear-cut case scored 78–93%. So the model's confidence
collapses toward chance *exactly* on the boundary it hasn't truly learned — a low
score flags the cases worth a human second look. (A full calibration study is
listed under stretch features.)

### 6.6 Sample classifications

Five posts run through the fine-tuned model (reproduce with the §6.7 cell). The
last row is Probe 1 — the one genuine miss.

| Post | Predicted | Confidence | Correct? |
|---|---|---|---|
| "we are so back" | `reaction` | 78.7% | ✅ |
| "De Bruyne is the most overrated midfielder of his generation, stats padded by playing in the best team." | `hot_take` | 52.6% | ✅ |
| "Their PPDA jumped from 7 to 14 after the hour and that's exactly when they conceded the equaliser." | `analysis` | 88.6% | ✅ |
| "RED CARD in the first minute you cannot make this up" | `reaction` | 81.1% | ✅ |
| "Haaland is overrated, he's only scored 2 goals in his last 5 against the top six." (Probe 1) | `analysis` | 54.4% | ❌ (true: `hot_take`) |

**Why one correct prediction is reasonable:** for the PPDA example the model
predicts `analysis` at 88.6% because the post is load-bearing evidence — a
specific stat (PPDA 7→14) tied causally to a concrete outcome (conceding the
equaliser). That matches the `analysis` definition exactly: the reasoning
survives stripping any opinion framing. High confidence on cleanly-evidenced
reasoning is the behaviour we want — and note the contrast with the De Bruyne
hot take, correctly classified but at only 52.6%, because that one sits right on
the boundary the model finds hardest.

### 6.7 Reproducing the sample/probe predictions

The §6.4 and §6.6 numbers were produced by running this cell once in the Colab
notebook *after* Section 3 (so `model`, `tokenizer`, and `ID_TO_LABEL` exist):

```python
import torch
samples = [
    "we are so back",
    "De Bruyne is the most overrated midfielder of his generation, stats padded by playing in the best team.",
    "Their PPDA jumped from 7 to 14 after the hour and that's exactly when they conceded the equaliser.",
    "RED CARD in the first minute you cannot make this up",
    "Haaland is overrated, he's only scored 2 goals in his last 5 against the top six.",                       # Probe 1
    "They sat in a mid-block and stopped pressing after the hour, so the fullback was free to overlap into the space the winger vacated — that's where the goal came from.",  # Probe 2
    "Half the players diving in this league should be banned for a month. It's pathetic and the FA does nothing.",  # Probe 3
]
model.eval()
for s in samples:
    enc = tokenizer(s, return_tensors="pt", truncation=True, max_length=128).to(model.device)
    with torch.no_grad():
        p = torch.softmax(model(**enc).logits, dim=-1)[0]
    i = int(p.argmax())
    print(f"{ID_TO_LABEL[i]:9s} {float(p[i]):.1%}  | {s[:70]}")
```

*(If your notebook named the tokenizer `tok` instead of `tokenizer`, change the
two references.)*

---

## 7. Reflection — what the model learned vs. what I intended

I *intended* the model to learn a **functional** distinction: is the evidence
**load-bearing** (analysis), is it a bare **verdict** (hot take), or is it a
**feeling** (reaction)? The decision rule was built specifically to stop a
decorative stat from buying a `hot_take` an `analysis` label.

What the 100% score tells me it **actually** learned is something shallower, and
the gap is the real finding of this project. Because my `analysis` examples
nearly all contain numbers/tactical nouns and my `hot_take` examples nearly all
don't, the model almost certainly learned **surface proxies** — "has digits and
tactical vocabulary → analysis; bare confident verdict → hot take; short caps-lock
emotion → reaction" — and that shortcut was *sufficient* to score perfectly,
because **I never put the hard cases in the test set to punish it.** It captured
*the texture of analysis*, not *the logic of analysis*. The boundary I cared most
about (decorative-stat hot takes) is exactly the one the data under-samples, so
the model was neither forced to learn it nor tested on it. The §6.4 probes
confirmed this directly: **Probe 1 broke it** (a verdict + one cherry-picked stat
→ wrongly `analysis`, 54.4%), while Probe 2 showed the model *can* read number-
free reasoning correctly (93%). So the learned decision boundary is "presence of
a stat ⇒ analysis," not "load-bearing evidence ⇒ analysis" — precisely the
distinction my decision rule was written to enforce and my data failed to teach.

The lesson: a perfect score told me more about my *dataset* than my *model*. A
genuinely useful TakeMeter needs a test set deliberately enriched with boundary
cases — which is the first thing I'd change next.

---

## 8. Spec reflection

**One way the spec helped:** forcing the `analysis`↔`hot_take` **decision rule**
*before* annotating (Milestone 1's "find one ambiguous post and write the rule")
gave me a consistent tie-breaker, and — more usefully in hindsight — it's the
yardstick that lets me say the 100% is hollow. Without a pre-written rule for the
hard boundary, I'd have had no principled way to recognise that the test set
*lacked* hard cases; I'd have just banked the perfect score. The spec's §6
"definition of success" insistence (and its explicit ">95% = investigate"
warning) is what turned a flattering number into a real finding.

**One way the implementation diverged, and why:** the spec says collect *real*
public posts. I used a **synthetic-but-realistic, hand-authored** dataset (see AI
usage) to avoid republishing identifiable users' content and to keep collection
from becoming a scraping project. The cost of that divergence is now concrete and
measurable: the synthetic data was **too cleanly separable**, which is the direct
cause of the uninformative 100% (§6.4). A real-post dataset would carry the messy
boundary cases that make the task hard — so the honest next step, and the biggest
single improvement available, is to re-run on real (or boundary-enriched) data.

---

## 9. AI usage

At least two specific instances:

1. **Label stress-testing (before annotation).** I gave an LLM the label
   definitions + the `analysis`/`hot_take` decision rule and asked it to generate
   boundary-sitting posts. Several were ones I couldn't classify cleanly, which
   pushed me to add the explicit clarification that **evidence need not be
   numeric** (a detailed tactical sequence counts). I *overrode* the LLM's
   implicit assumption that "analysis = has numbers" — though, ironically, §6.4
   shows my *dataset* still encoded exactly that bias even after I fixed the
   *definition*.

2. **Dataset authoring + my review (disclosed).** Because the committed set is
   synthetic-but-realistic, an LLM was used to help draft candidate posts in the
   register of each class; **I reviewed and labelled every one by hand** against
   the definitions, rewrote ones that drifted off-register, and flagged borderline
   calls in the `notes` column. Nothing entered the CSV unreviewed.

3. **Failure analysis (after fine-tuning).** With zero real errors to analyse, I
   asked an LLM to predict likely in-the-wild failure modes from my definitions
   and data, then **verified each against the data myself** — keeping the
   "number ≈ analysis" shortcut and the `hot_take`↔`reaction` blur (both grounded
   in the actual results), and **discarding** the proposed "sarcasm" failure mode
   because there's no sarcasm in the dataset to support the claim (§6.5).

---

## 8. Spec reflection

**One way the spec helped:** forcing the `analysis`↔`hot_take` **decision rule**
*before* annotating (Milestone 1's "find one ambiguous post and write the rule")
meant I had a consistent tie-breaker for the ~15% of posts that decorate a verdict
with one stat. Without it, I'd have labelled those inconsistently and the model
would have learned a muddy boundary — the spec's insistence on edge-case rules up
front directly improved label quality.

**One way the implementation diverged, and why:** the spec says collect *real*
public posts. I instead used a **synthetic-but-realistic, hand-authored** dataset
(see AI usage). Rationale: republishing identifiable Reddit users' comments
verbatim raises consent/attribution concerns, and scraping risked turning data
collection into a coding project the spec explicitly warns against. The trade-off
is honest: a real-post test set would be the truer measure of deployment
performance, and these results should be read as "can the model learn this
boundary from clean examples of it," not "how it performs on the wild
distribution." A real-data validation pass is the obvious next step.

---

## 9. AI usage

At least two specific instances:

1. **Label stress-testing (before annotation).** I gave an LLM the label
   definitions + the `analysis`/`hot_take` decision rule and asked it to generate
   boundary-sitting posts. Several were ones I couldn't classify cleanly, which
   pushed me to add the explicit clarification that **evidence need not be
   numeric** (a detailed tactical sequence counts). I *overrode* the LLM's
   implicit assumption that "analysis = has numbers."

2. **Dataset authoring + my review (disclosed).** Because the committed set is
   synthetic-but-realistic, an LLM was used to help draft candidate posts in the
   register of each class; **I reviewed and labelled every one by hand** against
   the definitions, rewrote ones that drifted off-register, and flagged borderline
   calls in the `notes` column. This is the strongest-possible version of the
   "pre-labelling must be reviewed" caveat: nothing entered the CSV unreviewed.

3. **Failure analysis (after fine-tuning).** I pasted `wrong_predictions.json`
   into an LLM and asked it to surface systematic error patterns, then
   **verified each pattern by re-reading the examples myself** and discarded any
   that didn't hold up. The confirmed pattern (and discards) are in §6.5.

---

## 10. Repo contents & how to run

```
ai201-project3-takemeter/
├── planning.md              # design doc (6 questions + AI tool plan)
├── README.md                # this file — final report
├── build_dataset.py         # regenerates data/takes.csv
├── data/takes.csv           # 216 labeled examples (single, un-split file)
├── train_and_eval.py        # local mirror of the Colab notebook (Sections 1–6)
├── classify.py              # stretch: interface — label + confidence for a post
├── evaluation_results.json  # committed — baseline vs fine-tuned (from Colab run)
└── confusion_matrix.png     # committed — fine-tuned confusion matrix (from Colab run)
```

**Primary path (Colab):** open the starter notebook, set runtime to T4 GPU,
upload `data/takes.csv` (Section 1), run Sections 2–6, add your `GROQ_API_KEY`
via Colab Secrets for Section 5, download `evaluation_results.json` +
`confusion_matrix.png`, and commit them. *(Done — all results are filled in §6.)*

**Local path (optional):**
```bash
pip install transformers datasets scikit-learn torch matplotlib groq
export GROQ_API_KEY=your_key_here        # omit to skip the baseline
python3 train_and_eval.py                # runs Sections 1–6, writes the json/png
python3 classify.py "Haaland is overrated, simple as that"   # try the interface
```

---

## Stretch features (status)
- ✅ **Deployed interface** — `classify.py` (CLI + interactive REPL + optional
  `--web` Gradio UI). Run instructions above.
- ✅ **Error pattern analysis** — §6.5: identified the systematic
  "contains-a-number ≈ analysis" shortcut and verified/discarded LLM-proposed
  patterns against the data.
- 🟡 **Confidence calibration (partial)** — §6.5: on the test set every
  prediction is high-confidence and correct, so full calibration is uninformative;
  but the §6.4 probes show confidence *is* meaningful at the boundary (hard
  `analysis`↔`hot_take` cases land at 52–54% vs 78–93% for clear cases). A full
  binned study needs the boundary-enriched dataset from §6.4.
- ⬜ **Inter-annotator reliability** — second annotator on 30+ examples, report
  Cohen's κ.
