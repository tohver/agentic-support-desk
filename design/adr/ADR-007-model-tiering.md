# ADR-007: Model tiering

Status: accepted (2026-11-29)

## Context

A customer message can involve up to six model calls: classification, query rewrite or translation,
the answer or the account-agent steps, a groundedness check and an escalation hand-off note. Calling
the strongest model for all of them makes every message slow and expensive. Calling a small model
for all of them makes answers and tool use less reliable. Each call has a different job and a
different cost of being wrong.

## Decision

Two tiers, resolved by one factory (`llm.py`) from `MODEL_SMALL` / `MODEL_LARGE` for the active
profile (defaults on the Vocareum and OpenAI profiles: `gpt-5.4-mini` / `gpt-5.5`; on the Anthropic
profile: `claude-haiku-5-5` / `claude-sonnet-5-5`). The M6 evaluation and calibration ran on the
Anthropic profile, because the Vocareum OpenAI budget ran out.

The settings below are written for the OpenAI models. On Claude 5.x the factory maps them: the
effort setting becomes `output_config.effort` ("none" → `low`, the lowest level), no temperature is
sent (Claude 5.x rejects non-default sampling parameters), and structured output uses
`output_config.format` instead of a forced tool call (which Claude Sonnet 5.5 rejects). For the
same reason the account agent's forced tool choice becomes "auto"; if the model answers with text,
the agent sends one reminder to call a tool and escalates if it still does not.

| Call | Tier | Settings | Why |
|---|---|---|---|
| Classifier (`TicketClassification`) | small | reasoning off, temperature 0 | A short description of the message; the code decides. Measured route accuracy is in the evaluation report. |
| Query rewrite / translation | small | reasoning off, temperature 0 | Paraphrasing, little room for error. Only for follow-ups and non-English messages. |
| Groundedness check | small | reasoning off, temperature 0 | A sentence-by-sentence yes/no against short sources. A separate, stronger judge measures faithfulness in the evaluation, so the check is not graded by itself. |
| Knowledge answer | large | low reasoning (the factory sends no temperature while reasoning is on) | The customer reads this text; it must use the sources exactly. |
| Account agent (tool loop) | large | low reasoning, Responses API | Multi-step tool use with ids and policies; errors cost money. |
| Escalation hand-off note | large | low reasoning | Read by staff; a template is used if the call fails. |
| Evaluation judges | large | low reasoning | Labels for calibration and the reported metrics. |

Rules that are not model calls stay in code: routing, thresholds, the confirmation of destructive
actions, the escalation team and the customer-facing time frame.

## Alternatives considered

* **One model for everything.** Simpler, but it either costs about twice as much per knowledge
  answer (large everywhere) or weakens the answer and tool steps (small everywhere).
* **A third, "nano" tier for the classifier.** Possible later. The classifier runs in parallel with
  the context loader and the query builder, so its latency is mostly hidden. Its errors change the
  route, so it is only worth trying with the routing set as the check.
* **Self-reported confidence from the answer model.** Not used: LLM self-ratings are poorly
  calibrated. Confidence comes from a fitted model over measured signals (ADR-004).

## Consequences

* Changing a tier's model invalidates the calibration. `config/calibration.json` records the
  models it was fitted with, and the graph logs a warning at start-up if they differ.
* Per-call latency and cost per tier are reported in the evaluation and observability milestones.
