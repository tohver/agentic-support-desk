# Agent graph

How one customer message moves through the LangGraph graph, which component decides what, and how
it is tested. Code: [`src/support_agent/graph/`](../src/support_agent/graph/).

## Flow

```mermaid
flowchart TD
    START([customer message + ticket]) --> PRE[preprocess<br/>PII mask · language · small talk]
    PRE -->|small talk| SMALL[smalltalk<br/>template, no LLM]
    PRE -->|otherwise, in parallel| CLS[classifier<br/>small LLM, structured]
    PRE --> CTX[context_loader<br/>profile · recent tickets · memories]
    PRE --> QRY[query_builder<br/>follow-up rewrite · query embedding<br/>speculative KB search]
    CLS --> SUP{supervisor<br/>routing rules in code}
    CTX --> SUP
    QRY --> SUP
    SUP -->|knowledge| KA[knowledge<br/>retrieve → evidence gate → cited answer]
    SUP -->|account| AA[account<br/>large LLM, tool loop]
    SUP -->|escalate| ESC[escalation<br/>team + SLA by rules, note by LLM]
    AA -->|tool calls| TL[tools]
    TL -->|destructive| HITL[[interrupt: customer confirms]]
    HITL --> TL
    TL --> AA
    KA -.->|needs account data| SUP
    AA -.->|pure how-to| SUP
    KA -->|no evidence / policy / low confidence<br/>partial answer: sent + rest handed on| ESC
    AA -->|tool flagged / limit / repeated failure| ESC
    KA --> SAVE[persist<br/>ticket · messages · tags, one transaction]
    AA --> SAVE
    SMALL --> SAVE
    ESC --> SAVE
    SAVE --> MEM[memory_consolidation<br/>closed tickets → long-term memory, background]
    MEM --> END([reply])
```

Dotted edges are hand-offs back to the supervisor: allowed **once** per message, a second hand-off
escalates. The diagram mirrors `build_graph()`; `graph.get_graph().draw_mermaid()` prints the
generated version.

## Who decides what

The models describe and write; code decides (engineering rule 1).

| Decision | Made by | Where |
|---|---|---|
| Is it small talk? | regex rules (short greetings, thanks, goodbyes; "ok" only if we did not just ask a question) | `nodes/preprocess.py` |
| Topic, urgency, sentiment, needs account data? | small LLM, structured output (`TicketClassification`) | `nodes/classifier.py` |
| Route and priority | 11 ordered rules, each with a logged reason | `rules.py` |
| Can the KB answer? | evidence gate (re-rank score) before any LLM call, then `decide_knowledge()` on the structured answer | `nodes/knowledge.py` |
| Which tool, which arguments | large LLM | `nodes/account.py` |
| Is the action allowed? | tool services (policy in code), customer id bound from the token | `tools/services.py` |
| Does the action run? | the **customer**, through `interrupt()` for booking, cancelling, freezing, cancelling the membership | `nodes/account.py` |
| What the customer confirms | code, from account data: class, club, time and price or fee; freeze dates and cost; the day the membership ends | `CustomerServices.preview()` |
| Must a human take over? | tool flag (`requires_escalation`), rules, limits; the model can ask but never cancel an escalation | `_finish()`, `rules.py` |
| Team, priority, response time | rules + the tenant's SLA table; only the internal note is written by the LLM | `nodes/escalation.py` |
| Ticket status | outcome enum → status mapping | `nodes/persist.py` |

## Routing rules (checked in order)

| # | Condition | Route |
|---|---|---|
| 1 | blocked account and an account-related topic or any account action | escalate (Trust & Safety) |
| 2 | customer asks for a human | escalate |
| 3 | critical urgency (classifier or platform) and negative/angry | escalate |
| 4 | complex and angry | escalate |
| 5 | more than `MAX_TURNS_PER_TICKET` messages | escalate |
| 6 | classifier failed | escalate |
| 7 | refund | account (unknown customer → escalate) |
| 8 | needs the customer's own data or a change | account (unknown customer → escalate) |
| 9 | classifier confidence below threshold | account (it can also search the KB) |
| 10 | otherwise | knowledge |
| 11 | hand-off from a specialist | the other specialist once, then escalate |

## State

`GraphState` holds the conversation (`messages`), the `ticket` (set by the API from the verified
identity, never by the LLM), the `customer` context and the current `turn`. Everything that belongs
to one message lives in `TurnState`, which `preprocess` replaces at the start of each message, so no
field leaks into the next message. Routes and outcomes are enums; `planned_route` (supervisor's
choice) and `handled_by` (who produced the reply) are separate fields.

The three parallel nodes write disjoint fields of the turn through a reducer (`merge_turn`).
Large data stays out of the checkpoint: retrieval is stored as an `EvidenceSummary` (ids and
scores, no texts).

## Human-in-the-loop

```
customer: "cancel my HIIT class"
account → list_bookings → cancel_booking(bkg_00006)
tools   → interrupt({"type": "confirm_action", "summary":
           "Cancel HIIT 30 at PulseFit Berlin Mitte on Tue 08 Dec 18:00 (free of charge)"})
          ⏸ thread paused in PostgreSQL; outcome = awaiting_confirmation
client  → Command(resume={"approved": true})        (any later process, after a restart too)
tools   → runs cancel_booking with idempotency key → account → reply → persist
```

* All confirmations of a step are collected **before** any tool in that step runs, because the node
  re-executes from the top on resume.
* Only a real boolean `true` approves; anything else counts as "no".
* A new message while a confirmation is pending is refused (`PendingConfirmationError`).
* The idempotency key is ticket + customer message + tool + arguments. A resumed or repeated step
  replays the stored result; a later message is a new request, so a class can be booked again after
  it was cancelled. The business rules refuse real duplicates ("You are already booked").
* Text in the customer message cannot skip the step: the check is in code, not in the prompt
  (tested with an injection message).

See [ADR-005](adr/ADR-005-human-in-the-loop.md).

## Keeping prompts small

* The account agent gets the last `HISTORY_MAX_TURNS` turns verbatim, including earlier tool results
  (so "cancel the first one" can use the ids listed before), and a short digest of older turns.
* Tool calls whose results are missing are dropped before the call (the API would reject them).
* The knowledge agent and the classifier see only the customer/agent text, not tool traffic.
* Customer text is PII-masked before it enters the graph (`customer_message()` in `runner.py`), so
  it never reaches a prompt, a checkpoint or the database. Masking in the first node alone is too
  late: LangGraph writes the input to a checkpoint before any node runs. `preprocess` masks again for
  direct graph calls.

## Limits and failure handling

| Situation | Behaviour |
|---|---|
| classifier error | escalate (rule 6) |
| retrieval error, answer error, account LLM error | escalate with the reason |
| no relevant article (top re-rank score below threshold) | escalate, no answer LLM call |
| answer with unsupported sentences or low calibrated confidence | escalate, the answer is not sent |
| the sources answer only part of the question | the answered part is sent, the rest is escalated with the usual hand-off |
| groundedness check fails | treated as 0 % grounded (fail closed) |
| message in another language than the KB | translated by the query builder before retrieval |
| more than `MAX_TOOL_ROUNDS` tool rounds | escalate |
| the same failing tool call repeated in a message | not executed again, escalate |
| hand-off twice in one message | escalate |
| hand-off note LLM fails | template note (the hand-off never fails) |
| account model answers with text instead of a tool call | one reminder, then escalate |
| memory consolidation fails | logged; the reply is unaffected (it runs in the background) |

## Tests (no API key)

`tests/graph/` runs the real graph with a scripted `BaseChatModel` (structured outputs and tool calls
go through LangChain's own parsing), a stub knowledge search and the real tool services on a
rolled-back database. The graph tests cover every route, each supervisor escalation rule, re-routing
(once, then escalate), interrupt → approve / decline, injected text, the tool-escalation flag
overriding the model, the tool-loop limit, repeated failures, follow-ups that reuse earlier ids, PII
masking, ticket ownership, unsupported answers, the calibrated threshold and translation for
retrieval. `test_persistence.py` interrupts a thread, opens a **new** `AsyncPostgresSaver`
connection and a **new** compiled graph, and resumes it.

The thresholds and the confidence model come from `config/calibration.json`, fitted on the labelled
sets by `scripts/calibrate.py` (see [EVALUATION.md](EVALUATION.md)).
