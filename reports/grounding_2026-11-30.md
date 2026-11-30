# Groundedness check variants 2026-11-30

110 judged answers of `answers_2026-11-29.jsonl` (6 judged wrong). A sentence share below 1 counts as 'flagged'. AUC: probability that a correct answer gets a higher share than a wrong one (0.5 = no signal).

| Variant | wrong flagged | correct flagged (false alarms) | AUC |
|---|---|---|---|
| small, M6 prompt | 1 / 6 | 5 / 104 | 0.56 |
| small, strict prompt (production since M10) | 5 / 6 | 26 / 104 | 0.80 |
| large, strict prompt | 4 / 6 | 14 / 104 | 0.79 |

Caveat: the strict prompt was written after reading these six wrong answers; the evidence is the
new answers run and its held-out test split (design/EVALUATION.md).
