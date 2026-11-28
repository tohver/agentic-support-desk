# ADR-001: Supervisor pattern with deterministic routing

* Status: accepted (2026-11-27)

## Context

Each customer message must end in one of three ways: an answer from the knowledge base, an account
operation, or a hand-off to a person. The decision must be auditable ("why was this escalated?"),
testable without an LLM, and bounded (no endless agent ping-pong).

## Options

1. **Supervisor**: a classifier (LLM, structured output) describes the ticket; a supervisor node in
   plain Python routes it to one specialist; specialists may hand the ticket back once.
2. **Network / swarm**: agents hand off freely to each other.
3. **Single ReAct agent** with all tools and the knowledge base as one more tool.

## Decision

Option 1. The LLM *perceives* (classification, answer text); Python *decides* (route, priority,
escalation rules) and logs a reason for every decision. Re-routing is allowed once per message
(`reroute_count ≤ 1`); a second hand-off escalates.

## Consequences

* Routing rules are unit-tested with parametrised cases and evaluated on a labelled routing set.
* Every route carries a human-readable reason that is logged and shown in the demo UI.
* Option 2 was rejected because free hand-offs are hard to bound and to audit. Option 3 was
  rejected because routing becomes implicit, escalation rules live only in the prompt, and every
  tool is exposed for every message (wider blast radius for prompt injection).
* Cost: a classification call per message (small model, run in parallel with context loading).
