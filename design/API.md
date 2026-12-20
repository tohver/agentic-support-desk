# API, security and demo UI

FastAPI service in `src/support_agent/api/`; interactive docs at `http://localhost:8000/docs`.

## Endpoints

| Method and path | Purpose | Notes |
|---|---|---|
| `POST /tickets` | Open a ticket | The row is written at once with the token's tenant and customer: ownership exists before the first message |
| `POST /tickets/{id}/messages` | Send a customer message | `{"text": ..., "message_id": optional}`; JSON result, or SSE with `Accept: text/event-stream` |
| `POST /tickets/{id}/confirm` | Answer a pending action | `{"approved": bool, "tool_call_id": optional}`; JSON or SSE; 410 if expired |
| `GET /tickets` | The customer's tickets | Newest first |
| `GET /tickets/{id}` | Messages, status, tags, pending confirmation | |
| `GET /health` | Database check, active model profile | No token; 503 if the database is down |
| `GET /metrics` | Prometheus metrics | No token; no personal data |

The result of a turn (`TurnResult`) carries the reply, the outcome (`resolved`, `needs_info`,
`escalated`, `awaiting_confirmation`), the planned route and who handled it, the reason, priority,
calibrated confidence, citations, the escalation (team, priority, response time, hand-off note),
the pending confirmation (code-built summary of the action) and the tools used.

### Streaming

With `Accept: text/event-stream` the response is Server-Sent Events:

```
event: progress   data: {"node": "classifier", "label": "Understanding your message"}
event: progress   data: {"node": "knowledge", "label": "Searching the help centre"}
event: result     data: {...TurnResult...}
```

`expired` (a confirmation came too late) and `error` end a stream instead of `result`. Progress
comes from LangGraph's per-node updates; only a fixed list of node names and labels is sent, never
node data. The answer text itself is not streamed token by token: the knowledge answer is a
structured output whose decision (send, escalate) is made after the whole answer and its
groundedness check exist. Streaming the text before that decision would show customers answers
that are then withdrawn. Measured: the first progress event arrives after ~0.4 s (p50);
token streaming would show the first words at ~4.5 s instead of 6.6 s
([design/PERFORMANCE.md](PERFORMANCE.md)).

Every result carries a `trace_id` (32 hex characters): the same id is in every JSON log line of
the turn and is the Langfuse trace id when tracing is on.

## Security

| Threat | Control | Test |
|---|---|---|
| Spoofed identity | Customer and tenant only from a signed JWT (issuer, audience, expiry required); request bodies reject unknown fields | missing / malformed / wrong secret / expired / wrong audience → 401; `customer_id` in a body → 422 |
| Forged tokens with a published secret | The API and the MCP server refuse to start when `JWT_SECRET` is the default or the `.env.example` value | both public values rejected, a random one accepted |
| Reading or acting on another customer's ticket | Every ticket call checks tenant and customer; others get 404, the same as an unknown id | GET, message, confirm, list with another customer's token |
| Confirming someone else's or a stale action | Owner check; the answer must match the pending `tool_call_id`; a confirmation older than `CONFIRMATION_TTL_MINUTES` (15) is declined and 410 is returned | wrong action → 409; expired → 410 and the booking is unchanged |
| Skipping the confirmation | The graph interrupts before every destructive tool, whatever the text says | injected "already confirmed" text → confirmation still requested |
| Abuse, cost | Rate limit per customer (`RATE_LIMIT_PER_MINUTE`, 429 + `Retry-After`); message size limit (`MAX_MESSAGE_CHARS`) | 429 for one customer, not for another; empty / too long → 422 |
| Duplicates and races | A retry with the same `message_id` returns the stored result without running the graph again; one message per ticket at a time (409 while busy); every write has an idempotency key per customer message | retried message → one classifier call; busy ticket → 409; book, cancel and book again in one ticket → booked |
| Personal data in storage | Message text and ticket subject are masked before they reach the graph, the checkpoints or the database; names are kept | e-mail in subject and message → in no checkpoint and not in the stored ticket |
| Personal data in logs | Inputs are masked before the graph; every log record passes `RedactingFilter` (e-mail, phone, IBAN, card) | message with e-mail and phone → not in the captured log |

Known limits: the rate limiter and the per-ticket lock live in one process (several workers need a
shared store such as Redis or an advisory lock); the JWT is HS256 with a shared secret (an
asymmetric key would let the channel adapter sign without the API knowing the signing key).

## Demo UI

`ui/app.py` (Streamlit) plays the channel adapter: it signs a token for a demo customer with
`JWT_SECRET` and calls the API like any client, over SSE. The chat shows live progress and, for
actions, the code-built summary with **Yes / No** buttons. The side panel shows the route, handler,
outcome, reason, priority, answer confidence, cited articles, account tools used and the
escalation (team, response time, hand-off note).

## Running

```bash
# local
uv run python -m support_agent.api --reload          # or: uvicorn support_agent.api.main:app
                                                     #   (Windows: add --loop support_agent.compat:uvicorn_loop)
uv run --group ui streamlit run ui/app.py
# containers: database, setup job (migrations, seed, index), API, UI
docker compose up --build                            # UI http://localhost:8501, API :8000/docs
```

On Windows uvicorn creates a Proactor event loop, which psycopg's async mode cannot use; the
module entry point selects a compatible loop on every platform.
