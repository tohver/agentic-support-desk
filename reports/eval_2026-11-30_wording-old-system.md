# Evaluation report 2026-11-30_wording-old-system

## Knowledge answers and calibration

Data set: `data/eval/answers.jsonl` (test split: 30 questions). Run: `reports/runs/answers-old-system_2026-11-30.jsonl`. Confidence model: logistic, fitted 2026-11-30T04:57:10+00:00. Thresholds: evidence 0.6754, answer 0.7899.

| Split | Answered | Faithfulness (N2) | Correctness | Required facts | Correct coverage | Escalation precision | Escalation recall | Abstention recall |
|---|---|---|---|---|---|---|---|---|
| **test** | 4/30 | **1.000** | 1.000 | 1.000 | 0.133 | 0.000 | 0.000 | 0.000 |
| calibration | 2/30 | **1.000** | 1.000 | 1.000 | 0.067 | 0.000 | 0.000 | 0.000 |

Decisions on the test split:

| kind | answer | partial + hand-off | clarify | escalate | handoff | sent answers correct (partial: faithful) |
|---|---|---|---|---|---|---|
| answerable | 3 | 1 | 0 | 25 | 1 | 4/4 |

Wrong or unfaithful answers sent on the test split: **0**.

Calibration on the test split (24 scored answers, 21 correct): ECE **0.734**, Brier 0.712; uncalibrated baseline (top score × groundedness) ECE 0.761, Brier 0.726.

![Reliability diagram](reliability_2026-11-30_wording-old-system.png)

Latency per stage (all questions, ms): rewrite p50 0 / p95 2160, retrieve p50 9149 / p95 23021, answer p50 2737 / p95 3781, grounding p50 1913 / p95 2592.

How the thresholds were chosen:

- `answer_min_confidence`: lowest cost on the 97 calibration answers that pass the evidence gate, a wrong answer sent = 5 needless escalations: 7 of 12 wrong sent, 5 of 85 correct escalated; same choice for wrong_cost in [2, 3, 5]. The block-95%-of-wrong rule would give 0.9226 (escalates 54 correct answers)
- `evidence_min_score`: largest value that keeps >= 98% of the 49 answerable calibration questions (stops 13/16 unanswerable ones before the LLM call)
- `classifier_min_confidence`: best route accuracy (1.000) on the 111 calibration tickets over 0.30-0.95 (ties: lowest)

