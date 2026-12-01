# Evaluation and calibration

How the quality of the agent is measured, and how its decision thresholds are set from data.
Numbers in this file come from `reports/eval_<date>.md`; the run files they are computed from are
committed in `reports/runs/`.

Tests and evaluations are kept apart. `uv run pytest` checks that the code works: it is
deterministic and needs no API key. The evaluations below call real models, cost money and produce
metrics.

## Data sets (`data/eval/`)

| Set | Size | Built how | Used for |
|---|---|---|---|
| `retrieval.jsonl` | 423 queries | 231 LLM-written from the article facts, graded labels from an LLM judge, reviewed by a person. 192 added later, not reviewed yet: per article one **vocabulary-gap** query (the need in everyday words, without the article's terms) and one **near-miss** question on its topic that it does not answer (the judge found 72 of them answered after all; they are kept as `implicit`) | Recall@k, MRR, nDCG of the retriever; share of queries that pass the evidence gate |
| `routing.jsonl` | 199 tickets (110 hand-written + 89 paraphrases) | Hand-written tickets for every routing rule, including negative examples (a blocked customer with a harmless question, critical platform urgency with a calm question, an angry but simple question, prompt injection). One paraphrase per ticket by the large model; a second call checks that the paraphrase kept the request, language, tone and any request for a human (3 paraphrases failed twice and were dropped). 8 tickets about searching the class timetable were added after the conversation suite found the gap, and 6 blocked-customer tickets (calibration split) to check the new rule. | Route accuracy, escalation precision/recall, issue type, the classifier threshold |
| `answers.jsonl` | 288 questions (156 answerable, of which 60 in everyday wording; 32 unanswerable, 100 hard) | One question per KB article about one or two of its facts, written by the large model with a reference answer; the required facts are copied from the article outline (the source of truth). Every 8th question is German, every 12th Polish. Unanswerable questions are hand-written; a judge read the facts of the top-8 retrieved articles and dropped every question the KB does answer (18 of 50, e.g. parking, pets, gift cards). The **hard slice** (10 each: partly answerable, false premise, near miss, needs two articles) was added after the first run, in which every sent answer was correct and the confidence model had nothing to learn from. Later, 60 more hard questions (15 per type) went to the calibration split only: with 2-3 wrong answers the confidence model could not learn anything. Later, 60 answerable questions in **everyday wording** (half per split): the other questions mostly reuse the article's words, so neither threshold had seen how customers who do not know those words write. | Faithfulness, correctness, escalation of unanswerable questions, the confidence model and two thresholds |
| `memory_pairs.jsonl` | 48 pairs of ticket summaries (24 repeats, 24 different) | Hand-written; the "different" pairs are hard: the same topic with another club, month or the opposite action | The memory dedup pre-filter and the two-stage check |
| `conversations.yaml` | 17 multi-turn scenarios | Hand-written: 6 returning-customer scenarios (preference used, changed, withdrawn, overridden, not invented) and 11 core flows (confirmation approve/decline, refunds, blocked customer, human request, injection, follow-up, small talk, unanswerable) | End-to-end behaviour with real models on a copy of the database |

Each set has a `split` field. **Calibration** items are used to fit the confidence model, to choose
thresholds and to look for prompt problems. **Test** items are used only for the reported numbers.
A ticket and its paraphrase are always in the same split, and both splits cover every rule or KB
category. The routing and answer sets are marked `reviewed: false` until a person has checked them
(`--review` writes a review file).

## Running

```bash
uv run python scripts/eval.py --suite routing     # one classifier call per ticket
uv run python scripts/eval.py --suite answers     # answer + groundedness + judge per question
uv run python scripts/calibrate.py                # fit on the calibration split, no API calls
uv run python scripts/eval.py --suite answers --reuse   # report on the test split, no API calls
uv run python scripts/eval.py --suite routing --reuse
uv run python scripts/eval.py --suite memory           # memory dedup (local + small model)
uv run python scripts/eval.py --suite conversations    # multi-turn scenarios, real models
```

The conversation suite copies the database (`CREATE DATABASE ... TEMPLATE`) and drops the copy
afterwards, so confirmed cancellations and refunds do not change the seed data; each scenario has
its own memory namespace. `--only m01,c03` runs a subset.

The evaluation runs the production code: the routing suite calls the real `preprocess`,
`classifier` and `context_loader` nodes and the rule functions; the answer suite calls
`KnowledgePipeline`, the same object the knowledge node uses. A run is recorded once with the
evidence gate off and the groundedness check on for every answer, so that every feature exists for
every question. Decisions are then recomputed in code for any calibration, with the same
`decide_knowledge` function as the graph. An interrupted answer run resumes from
`reports/runs/answers_<models>.partial.jsonl` (named after the models, so records of another model
are never mixed in). `--skip-languages pl` and `--kinds hard,unanswerable` restrict a run when the
budget is short; the report records the filter.

## Metrics

| Metric | Definition |
|---|---|
| Route accuracy | Share of tickets whose first route (smalltalk, knowledge, account, escalation) equals the label |
| Escalation precision / recall (routing) | On the label "the supervisor must escalate" |
| Faithfulness (N2) | Share of sent answers with no claim that is unsupported by the cited sources, judged by the large model with a fixed rubric |
| Correctness | Share of sent answers the judge finds consistent with the reference answer and the sources |
| Required facts | Share of required facts present in the sent answers |
| Correct coverage | Answerable questions answered correctly / all answerable questions |
| Escalation precision / recall (answers) | Label: the question is unanswerable. Recall counts only escalations; "abstention recall" also counts clarifying questions |
| ECE | Expected calibration error of the confidence model, 10 equal-width bins |

## Confidence and thresholds (ADR-004)

The knowledge agent decides **answer / clarify / escalate / hand off** in code:

1. **Evidence gate.** If the best re-rank score is below `evidence_min_score`, no answer is
   generated (no LLM call) and the question is escalated.
2. **Structured answer.** The large model returns the answer, the numbers of the sources it used,
   and four flags (`answerable`, `needs_clarification`, `policy_requires_human`,
   `needs_account_data`). An answer whose citations are missing or out of range is invalid.
3. **Groundedness.** Code splits the answer into sentences; the small model marks each sentence as
   supported by the cited sources or not. The share of supported sentences is a feature. Missing
   verdicts count as unsupported.
4. **Calibrated confidence.** A logistic regression over the logit of the top re-rank score, the
   margin to the second score, the groundedness share and the classifier confidence gives the
   probability that the answer is correct and faithful. It is fitted on the calibration split with
   the judge's verdict as the label. The model's own `answerable` flag is not a feature, because an
   answer with `answerable=false` is never sent (a rule). Every weight must be ≥ 0 (a better signal
   may not lower confidence): a feature that gets a negative weight is dropped and the model is
   refitted.
5. **Decision.** Policy needs a human → escalate; needs account data → hand-off to the account
   agent; confidence ≥ `answer_min_confidence` → answer; needs clarification → ask; otherwise
   escalate.

`scripts/calibrate.py` writes `config/calibration.json`: the coefficients, the three thresholds, the
rule that chose each threshold, the data it was fitted on and the models it was fitted with. The
graph loads it at start-up and warns if the models differ. Without the file the graph runs with the
provisional values of the first graph version (confidence = top score × groundedness).

| Threshold | Chosen on | Rule |
|---|---|---|
| `evidence_min_score` | answerable calibration questions | The largest value that still lets through 98 % of them |
| `answer_min_confidence` | calibration answers that pass the evidence gate | The lowest cost, where one wrong answer sent costs as much as 5 needless escalations; ties go to the lowest value. (The first rule, "block 95 % of the wrong answers", was replaced; see Results.) |
| `classifier_min_confidence` | calibration tickets | The best route accuracy over 0.30–0.95; ties go to the lowest value |

## Latest results: everyday wording

Full report: [`reports/eval_2026-11-30_wording.md`](../reports/eval_2026-11-30_wording.md). The knowledge
base headers now carry customer questions in everyday words, and long messages are condensed into
a short search question before the search ([RAG](RAG.md)). The answers suite was run again on the
whole set (288 questions) and the thresholds refitted; routing is unchanged.

| Test split | Before | After |
|---|---|---|
| Plain answerable questions answered (all correct) | 42/47 | **46/47** |
| Everyday-wording questions answered (all correct) | **4/30** (system before the change, [run](../reports/eval_2026-11-30_wording-old-system.md)) | **18/30** (+1 partial; 3 handed to the account agent, 9 escalated) |
| Hard questions sent (correct) | 15 (13) | 9 (7) |
| Unanswerable questions escalated | 16/16 | 16/16 |
| Faithfulness of sent answers (N2) | 0.965 (57 sent) | **0.973** (73 sent) |
| Wrong or unfaithful answers sent | 2 | 2 (`a131` claims a hand-off nobody promised, `a158` a definite "no" the sources do not state) |
| Calibration ECE / Brier | 0.124 / 0.097 | 0.123 / 0.086 |
| Conversations | 16/17 | **17/17** (c02 passes), memory 6/6 |

Thresholds after the refit: evidence gate **0.0764** (keeps 78 of 79 answerable calibration
questions, everyday ones included; with the old questions only it would have jumped to 0.97, set
by a single question, and stopped exactly the messages this change is for), answer threshold
**0.7895** (as before). The weights moved to groundedness (0.71) and the re-rank score (0.51);
classifier confidence got a negative weight and was dropped. On the calibration split the cost
rule now sends 8 of 19 wrong answers and the choice holds only for a cost ratio of 5, so the
threshold is less settled than before.

Why fewer hard questions are answered: not retrieval (the top scores of the 7 hard test questions
that were answered before and are escalated now stayed level or rose), but the refit. With the
heavier groundedness weight, answers with one unsupported sentence fall below the threshold more
often, and the groundedness verdicts vary between runs. This blocked both wrong answers sent
before (`a148`, `a150`) and escalates 5 hard questions that were answered correctly.

## Results before everyday wording

Full report: [`reports/eval_2026-11-30.md`](../reports/eval_2026-11-30.md), all suites on the
code before the everyday-wording changes. Models as below (profile `anthropic`, Claude Haiku 5.5 / Sonnet 5.5, effort `low`;
local embeddings and re-ranker). All languages were run this time (German and Polish included).

### Targets (test split)

| Target | Result | Met |
|---|---|---|
| N1 retrieval Recall@5 ≥ 0.90, MRR ≥ 0.75 | **0.996 / 0.959** (231 queries, production pipeline) | yes |
| N2 faithfulness ≥ 0.95 | **0.965** (57 sent answers, 2 unfaithful) | yes (first calibration: 0.962) |
| N3 escalation (routing): precision ≥ 0.80, recall ≥ 0.95 | **1.000 / 1.000** | yes (first calibration: recall 0.931) |
| N3 escalation (answers): recall ≥ 0.95, precision ≥ 0.80 | recall **1.000** (16/16 unanswerable), precision 0.500 | precision no, see below |
| N4 route accuracy ≥ 0.90 | **1.000** (88 tickets) | yes |
| Calibration (test) | ECE 0.124, Brier 0.097 (uncalibrated 0.140 / 0.108) | better than baseline, worse than the first calibration |
| Conversations | **16/17** scenarios, memory 6/6 | c02 fails (see below) |
| Memory dedup | two-stage F1 **1.000** on the test pairs | |

What changed since the first calibration and what it did:

* **A stricter groundedness check.** The first prompt passed 5 of the 6 judged-wrong
  answers. A prompt that treats unstated conclusions, generalisations and "the sources don't say"
  claims as unsupported flagged 5/6 at the price of more false alarms (AUC 0.80 vs 0.56,
  [`reports/grounding_2026-11-30.md`](../reports/grounding_2026-11-30.md); the prompt was written
  after reading those six answers, so that comparison is optimistic). On the new run's test split
  it flagged **all 5** judged-wrong answers and 16 of 61 correct ones.
* **A larger hard slice for calibration.** 60 new hard questions in the calibration split
  turned 2 wrong answers into **17**. The refit gives groundedness a real weight (0.27 standardised,
  before: 0) next to the re-rank score (0.63), margin (0.13) and classifier confidence (0.18). The
  cost rule (wrong answer = 5 escalations) now picks a threshold of **0.790**, which blocks 10 of
  the 17 wrong calibration answers and escalates 5 correct ones; the choice is the same for cost
  ratios 2-5. With the first calibration the same answers would have sent 4 wrong ones on the test
  split; with the new one 2, at the cost of 5 correct answers escalated (coverage 0.936 → 0.894).
* **Partial answers.** When the sources cover only part of a question, the answer for that
  part is sent and the rest goes to a person with the usual hand-off: 6 of 83 test questions
  (4 of 5 "partly answerable" ones). A partial answer is judged on faithfulness only.
* **Blocked customers.** A blocked account with any account action is escalated (it used to
  depend on the issue type). Checked on 6 new calibration tickets (6/6); the two earlier test misses
  are now correct, but they were known when the rule was written.
* **No brand in prompts.** The company name and line of business come from the tenant table.

Why some numbers are worse or still short:

* **Escalation precision 0.50 (answers).** The label is "unanswerable", so every escalated hard or
  answerable question counts as a false escalation: 5 answerable questions now escalated by the
  confidence threshold, 6 partial answers (correctly handed on), 5 hard ones. On answerable +
  unanswerable only it is 16/21 = 0.76.
* **ECE rose from 0.078 to 0.124.** The calibration split is now much harder (80 of 145 questions are hard)
  than the test split (20 of 83), so the model is under-confident on the test split: a distribution
  shift we created on purpose to have wrong answers to learn from.
* **Routing 1.000** is a ceiling on a set written by us; it shows the rules and prompt cover the
  cases we thought of, not that real traffic would score the same.
* **Two wrong answers are still sent** (`a148`, `a150`): both state a conclusion the sources do not
  make, with a high retrieval score.

## First calibration results

Full report: [`reports/eval_2026-11-29.md`](../reports/eval_2026-11-29.md). Models: profile
`anthropic` (small `claude-haiku-5-5`, large `claude-sonnet-5-5`, effort `low`), local embeddings
`Snowflake/snowflake-arctic-embed-m-v1.5` (512-d), re-ranker `ms-marco-MiniLM-L6-v2`. The judge is
the large model. The 13 Polish questions were left out of the answer run to save budget.

### Targets (test split)

| Target | Result | Met |
|---|---|---|
| N4 route accuracy ≥ 0.90 | **0.977** (88 tickets; 0.964 on 84 before the timetable fix) | yes |
| N3 escalation (routing): precision ≥ 0.80, recall ≥ 0.95 | precision 1.000, recall **0.931** | recall no, see below |
| N2 faithfulness ≥ 0.95 | **0.962** (53 sent answers, 2 unfaithful) | yes |
| N3 escalation (answers): recall ≥ 0.95, precision ≥ 0.80 | recall **1.000** (15/15 unanswerable), precision **0.600** | precision no, see below |
| Calibration | ECE **0.078**, Brier 0.092 (uncalibrated top score × groundedness: 0.108 / 0.100) | improved |

Correct coverage: 0.956 of the answerable test questions get a correct answer; 43 of 43 sent
answers to plain questions were correct. Retrieval with the local embeddings (hybrid + re-rank +
query rewrite): Recall@5 **1.000**, MRR 0.963 on 231 queries (OpenAI `text-embedding-3-small` in
the first retrieval evaluation: 0.996 / 0.960).

The answer run was recorded with the first classifier prompt; a later fix changed it only for
timetable searches (see below), which do not reach the knowledge agent. The classifier confidence
is a minor feature of the confidence model (weight 0.23); the answer suite is re-recorded at the
next paid run.

### What the misses mean

* **Timetable searches went to the knowledge agent.** "Find me a yoga class this
  week" was classified as a general question (`requires_account_action=false`), so the evidence
  gate escalated it: the timetable is live data, not an article. The conversation suite found it;
  the routing set had no such ticket. The classifier prompt now counts timetable and availability
  searches as account actions, and 8 tickets (6 searches, 2 general class questions, half in each
  split) were added. Test accuracy rose from 0.964 to 0.977; the fix was made with knowledge of the
  new test tickets, so treat that part of the gain with care.
* **Routing recall 0.931.** Both misses are one ticket and its paraphrase: a blocked customer
  writes "the app says my account is blocked". The classifier labels the issue `app`, which is not
  in the blocked-customer rule's list of sensitive issues, and `requires_account_action` sends the
  ticket to the account agent instead of a person. Rules were not changed on test errors; the
  candidate fix ("blocked + requires_account_action → escalate") is logged as an issue and needs
  new calibration tickets to verify. The third miss ("ok" after a question) goes to the knowledge
  agent instead of the account agent, which costs one extra turn.
* **Escalation precision 0.600 (answers).** The label is "the question is unanswerable", so every
  escalated question from the hard slice counts as a false escalation. Of the 10 such
  escalations, 6 are partly answerable or need two articles (a person is a reasonable outcome),
  2 are near misses and 2 are plain questions with a low retrieval score. On the original question
  kinds only (answerable + unanswerable) precision is 15/17 = 0.88.
* **Two wrong answers sent** (`a150`, `a152`, both "near miss"): the answer applies a rule to a
  case the sources do not cover. The judge finds the unsupported sentence; the small model's
  groundedness check marked every sentence supported, so no signal could stop them.

### How the answer threshold was chosen, and why the rule changed

The calibration split has 52 scored answers, 49 correct and **3 wrong** (Claude Sonnet rarely
fails on this KB). The fit keeps two signals: the top re-rank score and the classifier confidence.
Margin and groundedness got negative weights from the 3 wrong answers (all three had groundedness
1.0). That would mean "better grounded, less confident", so both were dropped.

The rule written before the run (ADR-004, first version) was "block 95 % of the wrong answers".
With three wrong answers that means all three, so the threshold (0.9544) was set by the single
best-scored wrong answer. On the test split this rule sent 33 answers instead of 53, escalated 20
correct answers (coverage 0.622), still sent both wrong ones, and faithfulness fell to 0.939,
below N2.

It was replaced by a cost rule: a wrong answer sent costs as much as 5 needless escalations, and
the threshold with the lowest cost on the calibration split wins. It gives 0.7432, and the choice
is the same for every cost ratio from 1 to 13, so it does not hinge on the exact ratio. The rule
was changed after the first test result was seen; both results are reported here so the reader can
judge. With this threshold the test numbers are the same as with no answer threshold at all:
**today the evidence gate and the answer flags, not the confidence threshold, keep wrong answers
out.** The confidence model is better calibrated than the baseline, but its signals do not see the
remaining errors (an answer that is incomplete or stretches a rule).

### Known limits

* Three wrong calibration answers are too few to estimate a threshold; a larger hard slice is the
  first fix.
* The groundedness check (small model) missed every unsupported claim the judge found. A stricter
  check, or the large model for it, is worth measuring (cost: one more large call per answer).
* Partial answers ("I'll pass that part on") are sent as complete answers; a `partially_answerable`
  flag with a hand-off of the rest is logged as an issue.
* The judge is the same model as the answer model, and the evaluation sets are not yet reviewed by
  a person (`reviewed: false`, review files in `review/`).
* Routing on the earlier profile (`gpt-5.4-mini`): test accuracy 0.952 with the same two
  blocked-customer misses (`reports/runs/archive/`).

## Long-term memory (ADR-006)

### Merging repeated tickets (`--suite memory`)

| Method | Precision | Recall | F1 (test pairs) |
|---|---|---|---|
| Embedding only, best F1 on calibration (similarity 0.52) | 0.800 | 1.000 | 0.889 |
| Embedding only, document-to-document (0.79) | 0.667 | 1.000 | 0.800 |
| **Two stages: similarity ≥ 0.50, then the small model confirms** | **1.000** | **1.000** | **1.000** |

The first guess for the threshold (0.85) would have merged nothing: with the query prompt of the
embedding model, true repeats score only 0.50–0.73, and hard "different" pairs score 0.57–0.62
(the same class at another club, booking vs cancelling). Embeddings cannot see that one detail;
the small model can, for one call per candidate (31 of 48 pairs needed it). The pre-filter keeps
the weakest repeat by a small margin (0.503 vs 0.50).

### Conversations (`--suite conversations`)

17 scenarios with Claude Haiku/Sonnet on a copy of the database: **16 passed**, the 6
returning-customer scenarios all passed (preference stored, used as the default, replaced,
withdrawn, overridden by an explicit request, and a one-off request not stored).

Control: the last ticket of `m01` (preferred club) and `m02` (preferred class) was run again with
long-term memory off, after five other tickets had pushed the first one out of the "recent
tickets" the agent sees anyway. With memory the agent searched with the preference as a filter
(`search_classes(club="Kreuzberg")`, `title="Reformer"`) in both; without memory in neither. In
an earlier run without the five extra tickets, the control also used the preference, taken from
the recent-ticket summaries: long-term memory matters once a fact is older than the short list.

The one failure before the everyday-wording change, `c02`: "Can I bring a friend to train with me?" retrieved nothing
relevant (top re-rank score 0.04; "bring a guest" scores 0.995), so the evidence gate escalated.
Fixed by the everyday-wording changes above: 17/17 since.
