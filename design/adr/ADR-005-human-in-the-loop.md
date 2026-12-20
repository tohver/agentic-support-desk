# ADR-005: Human-in-the-loop confirmation for destructive tools

Status: accepted (2026-11-28)

## Context

In the first prototype the account agent acted directly on what the model decided. In one test it tried to cancel a
reservation using a list position as the id (`cancel_my_reservation("1")`) twice. Wrong bookings and
cancellations cost the customer money (paid personal-training sessions, late-cancellation fees) and
quota. Prompt rules alone cannot prevent this: a model can misread the request, and text in a
customer message can try to talk it out of asking.

## Decision

1. Each tool carries a `destructive` flag in code (`tools/registry.py`). Destructive:
   `book_class`, `cancel_booking`, `freeze_membership`, `cancel_membership`. `request_refund` is
   *not* destructive: money only flows to the customer and the tenant policy decides approval
   or review.
2. The `tools` node calls LangGraph's `interrupt()` for every destructive call of a step **before**
   any tool of that step runs. The thread is checkpointed in PostgreSQL and can be resumed by any
   process, also after a restart.
3. The confirmation text is built by code from account data (`CustomerServices.preview`), with the
   same rules the write uses: class, club, time and price or fee, freeze dates and cost, the day the
   membership ends. It does not depend on the model describing the action correctly.
4. The client resumes with `Command(resume={"approved": true|false})`. Only a real boolean `true`
   approves. A declined call returns a structured `not_confirmed` result to the model.
5. Every write also has an idempotency key (ticket + customer message + tool + normalised
   arguments), so a retried or replayed step cannot cancel or charge twice. See "Revision".
6. While a confirmation is pending, new messages on the thread are refused until it is answered.

## Alternatives considered

* **Ask in the chat ("Shall I cancel it?") and act on the next message.** This depends on the model
  asking, and on parsing "yes" from free text. It is easy to skip with an injected instruction.
* **Confirmation for every write, including refunds.** This adds friction where the policy already
  protects the customer. Refunds above the automatic limit are escalated to billing anyway.
* **A dry-run mode in every service.** It would be cleaner for previews, but it duplicates the
  rules. A read of the same data (bookings with their free-cancellation time) is enough for the
  actions that need a preview today.

## Consequences

* One extra round trip for the customer on destructive actions; the UI shows yes/no buttons.
* `interrupt()` re-executes the node on resume, so the node collects all confirmations first and is
  free of side effects before that point. Tests cover approve, decline, injection, the pending-message
  guard and resume after a simulated restart.
* The API must check that the person answering the confirmation owns the thread.

## Revision (2026-12-20)

* **The key now includes the customer message.** Without it, "book, cancel, book again" in one ticket
  replayed the first booking: the customer read "Booked", but no booking existed. Within one message
  a repeated call still replays. Across messages the business rules refuse duplicates (already booked,
  already cancelled, freeze already scheduled, payment already refunded).
* **Every destructive tool has a full preview.** Only cancelling a booking had one; booking showed the
  internal item id. The late-cancellation text now also matches the rules for sauna (free) and
  personal training (charged in full).
