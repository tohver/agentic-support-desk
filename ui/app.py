"""Demo chat for the support API, with a side panel that shows why the agent did what it did.

    uv run --group ui streamlit run ui/app.py          # API at SUPPORT_API_URL (default :8000)

The UI plays the channel adapter: it signs a customer token with JWT_SECRET (demo only) and calls
the API like any other client. It never talks to the database or the models directly.
"""

from __future__ import annotations

import json
import os
from datetime import timedelta
from pathlib import Path
from typing import Any

import streamlit as st

from support_agent.api.client import APIError, SupportClient
from support_agent.auth import issue_token
from support_agent.config import get_settings

API_URL = os.environ.get("SUPPORT_API_URL", "http://127.0.0.1:8000")
SEED = Path(__file__).resolve().parents[1] / "data" / "seed" / "customers.jsonl"
DEMO_CUSTOMERS = 12

st.set_page_config(page_title="PulseFit support demo", page_icon="💬", layout="wide")


@st.cache_data
def customers() -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in SEED.read_text(encoding="utf-8").splitlines() if line]
    return rows[:DEMO_CUSTOMERS]


def client(customer_id: str) -> SupportClient:
    settings = get_settings()
    token = issue_token(
        customer_id, settings.default_tenant, ttl=timedelta(hours=2), settings=settings
    )
    return SupportClient(API_URL, token)


def reset(customer_id: str) -> None:
    st.session_state.customer = customer_id
    st.session_state.ticket = None
    st.session_state.history = []
    st.session_state.result = None


def label(customer: dict[str, Any]) -> str:
    status = "" if customer["status"] == "active" else f" ({customer['status']})"
    return f"{customer['full_name']} · {customer['id']}{status}"


# ---------------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("Demo customer")
    people = customers()
    chosen = st.selectbox("Signed in as", people, format_func=label, key="customer_pick")
    if st.session_state.get("customer") != chosen["id"]:
        reset(chosen["id"])
    if st.button("New ticket", use_container_width=True):
        reset(chosen["id"])
    api = client(chosen["id"])
    try:
        health = api.health()
        st.caption(
            f"API {health['status']} · models: {health['model_profile']} · "
            f"memory: {'on' if health['memory'] else 'off'}"
        )
    except Exception:
        st.error(f"API not reachable at {API_URL}")
        st.stop()
    if st.session_state.ticket:
        st.caption(f"Ticket `{st.session_state.ticket}`")
    st.divider()
    st.caption(
        "Try:\n"
        "- How do I freeze my membership?\n"
        "- Cancel my next class\n"
        "- I was charged twice\n"
        "- I want to talk to a person"
    )

chat, panel = st.columns([3, 2], gap="large")


def run(call: str, **kwargs: Any) -> None:
    """Call the API with a live progress box, store the result."""
    with chat, st.status("Working on it…", expanded=False) as box:

        def progress(text: str) -> None:
            box.update(label=text + "…")

        try:
            if st.session_state.ticket is None:
                st.session_state.ticket = api.create_ticket()
            fn = api.send if call == "send" else api.confirm
            result = fn(st.session_state.ticket, on_progress=progress, **kwargs)
        except APIError as exc:
            box.update(label=f"Error {exc.status}", state="error")
            st.session_state.history.append(("assistant", f"⚠️ {exc.detail}"))
            return
        box.update(label="Done", state="complete")
    st.session_state.result = result
    if result.get("expired"):
        st.session_state.history.append(
            ("assistant", "The confirmation expired; nothing was changed.")
        )
    if result.get("reply"):
        st.session_state.history.append(("assistant", result["reply"]))


# ---------------------------------------------------------------------- chat

with chat:
    st.subheader("Chat")
    for role, text in st.session_state.history:
        st.chat_message(role).write(text)

    result = st.session_state.result
    pending = result.get("confirmation") if result else None
    if pending:
        with st.chat_message("assistant"):
            if pending.get("agent_message"):
                st.write(pending["agent_message"])
            st.info(f"**Please confirm:** {pending['summary']}")
            yes, no = st.columns(2)
            if yes.button("Yes, do it", type="primary", use_container_width=True):
                st.session_state.history.append(("user", "Yes"))
                run("confirm", approved=True, tool_call_id=pending["tool_call_id"])
                st.rerun()
            if no.button("No", use_container_width=True):
                st.session_state.history.append(("user", "No"))
                run("confirm", approved=False, tool_call_id=pending["tool_call_id"])
                st.rerun()

    text = st.chat_input("Write to PulseFit support", disabled=bool(pending))
    if text:
        st.session_state.history.append(("user", text))
        run("send", text=text)
        st.rerun()

# ---------------------------------------------------------------------- why panel

with panel:
    st.subheader("Why")
    r = st.session_state.result
    if not r:
        st.caption("Send a message to see the route, the reason and the sources.")
    else:
        st.markdown(
            f"**Route:** `{r.get('planned_route') or '–'}` · "
            f"**Handled by:** `{r.get('handled_by') or '–'}` · "
            f"**Outcome:** `{r.get('outcome', '–')}`"
        )
        st.markdown(f"**Reason:** {r.get('route_reason') or '–'}")
        conf = r.get("confidence")
        st.markdown(
            f"**Priority:** {r.get('priority') or '–'} · "
            f"**Answer confidence:** {f'{conf:.2f}' if conf is not None else '–'}"
        )
        if r.get("citations"):
            st.markdown("**Sources**")
            for c in r["citations"]:
                sections = ", ".join(c.get("sections") or [])
                st.markdown(f"- {c.get('title')}" + (f" › {sections}" if sections else ""))
        if r.get("tools_used"):
            st.markdown("**Account tools:** " + ", ".join(f"`{t}`" for t in r["tools_used"]))
        esc = r.get("escalation")
        if esc:
            st.markdown(
                f"**Escalated to** {esc.get('team')} ({esc.get('priority')}) · "
                f"{esc.get('reason')} · response {esc.get('response_time')}"
            )
            st.caption(f"Hand-off note: {esc.get('summary')} Next step: {esc.get('next_step')}")
        if r.get("trace_id"):
            st.caption(f"Trace id `{r['trace_id']}` (logs and Langfuse)")
        with st.expander("Raw result"):
            st.json(r)
