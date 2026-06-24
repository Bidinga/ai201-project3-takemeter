# TakeMeter — Planning

*Written before data collection. Updated during annotation (see "Hard edge cases")
and before any stretch feature.*

This document is my working notebook for the project: the design decisions, the
reasoning behind them, and the messy parts I worked through. The polished,
reader-facing version of the results lives in [README.md](README.md).

---

## 1. Community

**Community: r/soccer** (the largest general football/soccer subreddit, ~5M members).

Why this community:

- **Discourse is varied in quality and constantly flowing.** Match threads,
  transfer megathreads, and tactics posts produce thousands of comments a day,
  ranging from genuine tactical breakdowns to one-word emotional outbursts.
- **The quality distinction is real and *recognised by the community itself*.**
  Regulars routinely distinguish "actual analysis" from "hot takes" from "match
  thread reactions." The community even has a culture around it — tactics posts
  get flaired separately, and low-effort hot takes get downvoted or mocked.
  That means the label boundary isn't something I'm inventing; it maps onto how
  participants already talk about each other's contributions.
- **The three registers are produced by the *same people about the same events*.**
  A user might post a screaming reaction during a match and a measured tactical
  breakdown the next morning. So the labels capture *mode of discourse*, not
  topic — which is exactly what makes it a non-trivial classification task. You
  can't cheat by keying on subject matter; "Haaland" shows up in all three classes.

Why it's a good fit for classification specifically: the three registers have
**different surface signatures** (length, punctuation, presence of numbers/named
sequences) but **overlapping vocabulary**, so a bag-of-words shortcut gets you
part of the way but not all the way — there's a real boundary for a fine-tuned
model to learn beyond keyword matching.

---

## 2. Labels

Three mutually exclusive labels capturing **how a contribution engages with the
game**, independent of whether the opinion is correct.

### `analysis`
> A post that makes a structured argument backed by **specific, verifiable
> evidence** — statistics, named tactical sequences, or concrete comparisons.
> The reasoning would still stand if you stripped the opinion framing away.

Examples:
- "City controlled this by overloading the left half-space. Foden drifted inside
  so the fullback could hold width, which dragged the opposition winger into a
  2v1 and freed the underlap for the assist on the second goal."
- "Arsenal's xG was 2.4 to 0.6 and that flatters United honestly. Strip out the
  one 30-yard shot Rashford took and they had nothing from open play all match."

### `hot_take`
> A bold, confident **evaluative claim asserted without supporting evidence**.
> The claim might be true, but the post *asserts* rather than *argues*. Often a
> ranking, a "X is overrated/finished/the GOAT" verdict, or a sweeping
> generalisation.

Examples:
- "Haaland is honestly overrated. Take him out of that City team and he's a
  mid-table striker, simple as that."
- "Arsenal will never win the league under this manager. They bottle it every
  single year and nothing's going to change."

### `reaction`
> An **immediate emotional response** to a specific event or result, with little
> to no argument. The post is expressing a *feeling in the moment* — celebration,
> despair, outrage at a decision.

Examples:
- "WHAT A GOAL OH MY GOD I'M SHAKING"
- "we threw away a two goal lead in injury time. i am numb."

### Why these three and not "good/bad"

"Good take" / "bad take" would be unlabelable: quality is in the eye of the
beholder and two annotators would never agree. These three labels instead key on
**observable mode of engagement** — *is there evidence? is there an argument? is
it an in-the-moment feeling?* — which I can specify in a sentence each and which
two readers would agree on for most posts.

### Mutual exclusivity decision order

When a post seems to fit more than one label, I apply this precedence:

1. **Does it present specific, verifiable evidence used as part of an argument?**
   → `analysis`. (Evidence beats everything. A heated, opinionated post that
   nonetheless cites a real sequence or stat as *reasoning* is analysis.)
2. **Otherwise, is it a confident evaluative claim/verdict?** → `hot_take`.
3. **Otherwise, is it an in-the-moment emotional expression about an event?**
   → `reaction`.

This ordering makes the labels exhaustive in practice: every post is either
evidence-backed, a bare verdict, or a feeling.

---

## 3. Hard edge cases

The boundary that does the most work — and the one I expected to be hardest —
is **`analysis` vs `hot_take`**, because a hot take can *decorate* itself with a
single stat to sound credible.

**Decision rule (the most important rule in this project):**
If the post provides specific, verifiable evidence that would support the claim
*even if you removed the opinion framing*, label it `analysis`. If the "evidence"
is vague, cherry-picked, or decorative — just enough to sound credible but not
genuinely reasoning — label it `hot_take`.

> Worked example: *"LeBron is overrated — his playoff win rate against top seeds
> is below .500"* (NBA-flavoured, but same shape). One cherry-picked stat
> wrapped in accusatory framing → the stat is decorative, not reasoning →
> `hot_take`.

The second hard boundary is **`hot_take` vs `reaction`**: an outburst can
contain a verdict ("sack the manager. enough is enough."). Rule: if the dominant
function is *venting a feeling about something that just happened*, it's
`reaction`; if it's a *standing evaluative claim* that isn't tied to a single
live moment, it's `hot_take`.

### Hard cases I actually hit during annotation (filled in during Milestone 3)

1. **"Watch how the 6 drops between the center backs only when the opposition
   strikers press in a curved run…"** — Heavy tactical detail but *zero numbers*.
   Could read as just an opinion about positioning. **Decided `analysis`:** the
   evidence is specific and verifiable from the footage; my rule rewards
   verifiable evidence, and it doesn't have to be numeric.

2. **"Kane will never win a trophy and it's because deep down he's just not a
   winner."** — The "because…" *looks* like reasoning. **Decided `hot_take`:**
   "not a winner" is an unfalsifiable assertion, not evidence. A causal-sounding
   clause isn't an argument if the cause can't be checked.

3. **"the manager's reaction on the touchline says it all, he's lost the dressing
   room."** — Borders on a claim about squad dynamics. **Decided `reaction`:**
   it's an emotional read of a single live moment with no supporting evidence;
   the dominant function is venting in the moment, so `reaction` over `hot_take`.

(Two more borderline calls are flagged inline in the `notes` column of
`data/takes.csv`.)

---

## 4. Data collection plan

- **Source:** r/soccer — match threads (for `reaction`), the daily discussion /
  transfer threads (for `hot_take`), and tactics-flaired posts + top comments
  (for `analysis`). Public content only.
- **Target volume:** 200+ total, **~70 per label** to stay balanced. No label may
  exceed 70% of the set (hint requirement); I'm aiming for ~33% each.
- **Method & disclosure:** See the AI Tool Plan below and the AI-usage section of
  the README. The committed set is **synthetic-but-realistic** — authored to
  mirror the register, length, topic mix, and vocabulary of real r/soccer posts —
  rather than scraped verbatim, to avoid republishing identifiable users' content
  and to keep collection from becoming a scraping project. Every example is
  hand-written and hand-labelled against the definitions above. *(This is the one
  deliberate divergence from "collect real posts"; rationale and trade-offs are
  documented in the README spec-reflection.)*
- **If a label is underrepresented after the first pass:** write/collect more
  examples specifically for the thin label before training. I will *not* fix
  imbalance by down-sampling the majority (it throws away signal) unless the set
  is already large enough.

---

## 5. Evaluation metrics

Accuracy alone is insufficient because (a) with three balanced classes, accuracy
hides *which* boundary fails, and (b) the whole point is to know whether the
model learned the *hard* `analysis`↔`hot_take` distinction or just the easy
`reaction` one.

I will report:

- **Overall accuracy** — headline number, comparable across both models.
- **Per-class precision, recall, and F1** — to see if one class is being
  over- or under-predicted. F1 is the single best per-class summary.
- **Macro-F1** — unweighted mean across classes, so a good score *requires*
  getting all three classes right, not just the easy one.
- **Confusion matrix** — to read the *direction* of errors. My prior is that
  most errors will be `analysis`↔`hot_take`, and the matrix will confirm or
  refute that specific hypothesis.

Both the zero-shot Groq baseline and the fine-tuned DistilBERT are scored on the
**same locked test split** so the comparison is fair.

---

## 6. Definition of success

- **Minimum bar (fine-tuning "worked"):** fine-tuned macro-F1 **≥ 0.70** and a
  **meaningful margin over the zero-shot baseline** (≥ ~8 accuracy points).
  Below this, fine-tuning didn't justify itself over just prompting an LLM.
- **Genuinely useful for a community tool:** macro-F1 **≥ 0.80** with **no single
  class F1 below 0.70**, *and* the dominant error mode being the genuinely
  ambiguous `analysis`↔`hot_take` boundary (i.e. the model fails where humans
  also hesitate, not on `reaction`, which should be near-trivial).
- **What I would NOT accept as success:** >95% accuracy. On a task this
  subjective that signals leakage or labels that are too easy, not a good model.
  If I see it, I investigate before celebrating.

These thresholds are specific enough to objectively check at the end: I can read
macro-F1 and the per-class table and get an unambiguous pass/fail.

---

## AI Tool Plan

This is a design/annotation project, not an implementation project, so AI tools
help in three specific places:

### a) Label stress-testing — *done before annotating*
Give an LLM the label definitions + the `analysis`/`hot_take` decision rule and
ask it to generate 8–10 posts that sit *on the boundary*. If I can't classify
its output cleanly with my rule, the definitions need tightening. Outcome to
record in README: which definitions I sharpened as a result. (This is what led
to the explicit "evidence need not be numeric" clarification in case #1 above.)

### b) Annotation assistance — *partial, with disclosure*
I may use an LLM to **pre-label a batch** before reviewing each one by hand
against the definitions. Rule: every pre-labelled example is read and
corrected — pre-labelling is a speed aid, never a substitute for review. Any
pre-labelled rows are disclosed in the README AI-usage section. Where the
committed dataset is AI-*authored* (see §4), that is disclosed as the strongest
possible version of this caveat.

### c) Failure analysis — *done before writing the eval*
After fine-tuning, paste the list of misclassified test examples into an LLM and
ask it to find *systematic patterns* (label pair confused, post length,
sarcasm, decorative stats). Then **verify every claimed pattern by re-reading
the examples myself** — the LLM proposes, I confirm. Both the confirmed patterns
and anything I had to discard go in the evaluation report.

---

## Stretch features (update this section before starting each)

Planned, in priority order:
- [ ] **Deployed interface** — a small CLI/Gradio app that takes a post and
      returns label + confidence. (Scaffolding committed as `classify.py`.)
- [ ] **Confidence calibration** — check whether high-confidence predictions are
      actually right more often.
- [ ] **Error pattern analysis** — go past individual errors to one systematic
      failure mode (expected: short decorative-stat posts misread as analysis).
- [ ] **Inter-annotator reliability** — second annotator on 30+ examples,
      report Cohen's kappa.
