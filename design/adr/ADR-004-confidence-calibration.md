# ADR-004: Confidence calibration and decision thresholds

Status: accepted (2026-11-29)

## Context

The first prototype decided whether to answer with a hand-made formula (`0.4 × retrieval + 0.6 × LLM
self-rating`) and two guessed thresholds (0.35, 0.6). Nobody knew how often it sent a wrong
answer. LLM self-ratings are poorly calibrated, and a single retrieval score cannot tell "we can
answer this" from "a related article exists" (the first retrieval evaluation found an unanswerable question
with a re-rank score of 0.87).

## Decision

1. **Signals, not self-ratings.** The knowledge agent computes measurable signals: the best
   re-rank score (as a logit), the margin to the second score, the share of answer sentences that
   a small model finds supported by the cited sources (groundedness), and the classifier's
   confidence.
2. **A small fitted model.** A logistic regression (Newton's method, L2 penalty, standardised
   features) turns them into the probability that the answer is correct and faithful. The label
   comes from a stronger judge that compares the answer with a reference answer and with the cited
   sources. The coefficients live in `config/calibration.json`; at run time the prediction is a
   dot product.
3. **Rules around the model.** `answerable=false`, invalid citations, "policy requires a human" and
   "needs account data" decide on their own (they are not features). The evidence gate runs before
   the answer model, so unanswerable questions cost no answer call.
4. **Every threshold has a written rule and the data it was chosen on** (`rationale` and
   `fitted_on` in the file): the evidence gate keeps 98 % of answerable calibration questions; the
   answer threshold has the lowest cost on the calibration answers that pass the gate, where one
   wrong answer sent costs as much as 5 needless escalations (see "Revision"); the classifier
   threshold maximises route accuracy on the calibration tickets.
5. **Signals may only raise confidence.** Every weight must be ≥ 0; a feature that gets a
   negative weight is dropped and the model is refitted. With few wrong answers, noise can
   otherwise flip a signal's meaning.
6. **Separate splits.** Fitting, threshold choice and prompt fixes use the calibration split only;
   the reported metrics use the test split.
7. The file records the models it was fitted with; the graph warns at start-up when they differ.
   Re-run `scripts/calibrate.py` after any change of model, prompt, retriever or re-ranker.

## Alternatives considered

* **Self-reported confidence from the answer model.** One call cheaper, but uncalibrated and
  impossible to tune without labels.
* **Isotonic regression or a gradient-boosted model.** More flexible, but with tens of labelled
  answers it would overfit; a four-feature logistic model can be inspected coefficient by
  coefficient.
* **An NLI model for groundedness.** Free per call, but needs another local model and handles the
  German and Polish answers poorly. The small LLM check costs about 1.5 s; it could be replaced if
  latency becomes the bottleneck.
* **scikit-learn at run time.** Not needed for a dot product; the fit is 30 lines of numpy and is
  unit-tested against known coefficients.

## Consequences

* Each knowledge answer costs one extra small-model call (groundedness).
* The quality of the calibration depends on having wrong answers to learn from. The first answer
  run had none (every sent answer was correct), so a hard slice (partial, false-premise, near-miss
  and cross-article questions) was added to the evaluation set. With few negative examples the
  threshold rests on a handful of points; the evaluation report states the counts.

## Revision (2026-11-29): answer threshold rule

The first version chose the answer threshold as "the smallest value that blocks 95 % of the wrong
answers in the calibration split". The calibration run (Claude Sonnet 5.5) had only 3 wrong
answers, so the rule meant "block all three", and the threshold (0.9544) was set by the one
best-scored wrong answer. On the test split it escalated 20 correct answers (coverage 0.96 → 0.62)
and still sent both wrong ones; faithfulness fell from 0.962 to 0.939, below N2.

The rule is now a cost: `wrong_cost × wrong answers sent + correct answers escalated`, lowest on
the calibration answers that pass the evidence gate, with `wrong_cost = 5` (`--wrong-cost`). It
picks 0.7432, the same value for every ratio from 1 to 13. The change was made after the first
test result was seen; `design/EVALUATION.md` reports both rules. A cost rule states the business
trade-off directly and does not collapse when there are few wrong answers. The finding behind it
stays: with today's signals the confidence model cannot see the remaining errors, so the evidence
gate and the answer flags do the work.

## Revision: an informative groundedness signal and more wrong answers

Two changes made the confidence model useful instead of decorative:

* The groundedness check got a stricter prompt (unstated conclusions, generalisations and
  "the sources do not say" claims are unsupported). Same small model, same latency.
* The calibration split got 60 more hard questions, so the fit sees 17 wrong answers instead of 2.

Refit on the new run: weights (standardised) re-rank score 0.63, groundedness 0.27, classifier
confidence 0.18, margin 0.13; none had to be dropped. The cost rule (unchanged, `wrong_cost = 5`)
gives **0.790**. Test split: faithfulness 0.965 (N2 met), 2 wrong answers sent instead of 4 with
the first calibration on the same answers, 5 correct answers escalated. Test ECE is 0.124 because the
calibration split is now harder than the test split; the reliability diagram shows the model
under-confident there. Details: `design/EVALUATION.md`, `reports/eval_2026-11-30.md`.
