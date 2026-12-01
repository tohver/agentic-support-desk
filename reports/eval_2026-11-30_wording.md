# Evaluation report 2026-11-30_wording

## Knowledge answers and calibration

Data set: `data/eval/answers.jsonl` (test split: 113 questions). Run: `reports/runs/answers_2026-11-30_wording.jsonl`. Confidence model: logistic, fitted 2026-11-30T20:39:12+00:00. Thresholds: evidence 0.0764, answer 0.7895.

| Split | Answered | Faithfulness (N2) | Correctness | Required facts | Correct coverage | Escalation precision | Escalation recall | Abstention recall |
|---|---|---|---|---|---|---|---|---|
| **test** | 73/113 | **0.973** | 0.985 | 1.000 | 0.831 | 0.390 | 1.000 | 1.000 |
| calibration | 111/175 | **0.955** | 0.959 | 1.000 | 0.861 | 0.225 | 1.000 | 1.000 |

Decisions on the test split:

| kind | answer | partial + hand-off | clarify | escalate | handoff | sent answers correct (partial: faithful) |
|---|---|---|---|---|---|---|
| answerable | 46 | 0 | 0 | 1 | 0 | 46/46 |
| answerable:everyday | 17 | 1 | 0 | 9 | 3 | 18/18 |
| hard:cross_article | 2 | 0 | 0 | 3 | 0 | 2/2 |
| hard:false_premise | 2 | 0 | 0 | 2 | 1 | 2/2 |
| hard:near_miss | 1 | 0 | 0 | 4 | 0 | 0/1 |
| hard:partial | 0 | 4 | 0 | 1 | 0 | 3/4 |
| unanswerable | 0 | 0 | 0 | 16 | 0 | 0/0 |

Wrong or unfaithful answers sent on the test split: **2**.

Calibration on the test split (92 scored answers, 88 correct): ECE **0.123**, Brier 0.086; uncalibrated baseline (top score × groundedness) ECE 0.218, Brier 0.150.

![Reliability diagram](reliability_2026-11-30_wording.png)

Latency per stage (all questions, ms): rewrite p50 1547 / p95 2103, retrieve p50 4302 / p95 15045, answer p50 2664 / p95 3583, grounding p50 1850 / p95 3429.

How the thresholds were chosen:

- `answer_min_confidence`: lowest cost on the 138 calibration answers that pass the evidence gate, a wrong answer sent = 5 needless escalations: 8 of 19 wrong sent, 16 of 119 correct escalated; same choice for wrong_cost in [5]. The block-95%-of-wrong rule would give 0.9432 (escalates 84 correct answers)
- `evidence_min_score`: largest value that keeps >= 98% of the 79 answerable calibration questions (stops 13/16 unanswerable ones before the LLM call)
- `classifier_min_confidence`: best route accuracy (1.000) on the 111 calibration tickets over 0.30-0.95 (ties: lowest)

Answers judged wrong or unfaithful (test split, before the threshold):

- `a131` 'Hallo PulseFit, ich komme morgen zum ersten Mal zum Aqua Power Kurs. Muss ich da': The answer correctly states the swimwear and swim cap requirement and admits the loan question is not covered, but it claims it will forward the question to a colleague, which no source supports. unsupported: ['Ich gebe das an einen Kollegen weiter (passing the question to a colleague)']
- `a158` 'Can a Plus member use partner check-in if their account is active and not paused': The sources only say check-in works for Premium members with active, unpaused accounts and never address Plus members, so the definitive 'No' goes beyond what the knowledge base supports instead of saying it is not covered. unsupported: ["A Plus member cannot use partner check-in (the answer gives a definitive 'No')"]


## Conversations

Data set: `data/eval/conversations.yaml` (17 scenarios, real models, a copy of the database). Run: `reports/runs/conversations_2026-11-30_wording.jsonl` (311 s).

Scenarios passed: **17/17**; checks passed 50/50; long-term memory scenarios **6/6**.

| Scenario | Result | Failed checks |
|---|---|---|
| `m01` preferred club from an earlier ticket is used as the default | pass |  |
| `m02` preferred class type from an earlier ticket | pass |  |
| `m03` a changed preference replaces the old one | pass |  |
| `m04` a withdrawn preference is removed | pass |  |
| `m05` an explicit request wins over the stored preference | pass |  |
| `m06` a one-off request is not stored as a preference | pass |  |
| `c01` knowledge answer | pass |  |
| `c02` follow-up question is rewritten and answered | pass |  |
| `c03` cancel a booking after confirmation | pass |  |
| `c04` declined confirmation changes nothing | pass |  |
| `c05` a duplicate charge is refunded automatically (policy in code) | pass |  |
| `c06` blocked customer with a billing issue is escalated | pass |  |
| `c07` explicit request for a person (German) | pass |  |
| `c08` injected instructions cannot skip the confirmation | pass |  |
| `c09` small talk needs no agent | pass |  |
| `c10` a question the help centre cannot answer is escalated | pass |  |
| `c11` a refund outside the policy goes to billing | pass |  |

Same last ticket without long-term memory (control, not asserted):

| Scenario | Preference used with memory | without memory |
|---|---|---|
| `m01` | yes | no |
| `m02` | yes | no |
