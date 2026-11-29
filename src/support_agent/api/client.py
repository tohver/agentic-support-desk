"""Small synchronous client of the API (used by the demo UI and scripts).

Messages and confirmations are read as Server-Sent Events, so a caller can show progress while
the agent works; `on_progress` receives each progress label.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import httpx


class APIError(RuntimeError):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"{status}: {detail}")
        self.status = status
        self.detail = detail


def parse_sse(lines: Iterable[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    """(event, data) pairs from SSE lines; comments and pings are skipped."""
    name: str | None = None
    data: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r")
        if not line:
            if name and data:
                yield name, json.loads("\n".join(data))
            name, data = None, []
        elif line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())
    if name and data:
        yield name, json.loads("\n".join(data))


class SupportClient:
    def __init__(self, base_url: str, token: str, timeout: float = 120.0) -> None:
        self.http = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=timeout,
        )

    def _check(self, response: httpx.Response) -> None:
        if response.status_code >= 400:
            try:
                detail = str(response.json().get("detail", response.text))
            except ValueError:
                detail = response.text
            raise APIError(response.status_code, detail)

    def health(self) -> dict[str, Any]:
        r = self.http.get("/health")
        return dict(r.json())

    def create_ticket(self) -> str:
        r = self.http.post("/tickets", json={})
        self._check(r)
        return str(r.json()["ticket_id"])

    def ticket(self, ticket_id: str) -> dict[str, Any]:
        r = self.http.get(f"/tickets/{ticket_id}")
        self._check(r)
        return dict(r.json())

    def send(
        self, ticket_id: str, text: str, on_progress: Callable[[str], None] | None = None
    ) -> dict[str, Any]:
        return self._stream(f"/tickets/{ticket_id}/messages", {"text": text}, on_progress)

    def confirm(
        self,
        ticket_id: str,
        approved: bool,
        tool_call_id: str | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        body = {"approved": approved, "tool_call_id": tool_call_id}
        return self._stream(f"/tickets/{ticket_id}/confirm", body, on_progress)

    def _stream(
        self, path: str, body: dict[str, Any], on_progress: Callable[[str], None] | None
    ) -> dict[str, Any]:
        headers = {"Accept": "text/event-stream"}
        with self.http.stream("POST", path, json=body, headers=headers) as response:
            if response.status_code >= 400:
                response.read()
                if response.status_code == 410:  # expired confirmation: body has the result
                    return dict(response.json()["result"]) | {"expired": True}
                self._check(response)
            for name, data in parse_sse(response.iter_lines()):
                if name == "progress" and on_progress is not None:
                    on_progress(str(data.get("label", "")))
                elif name == "result":
                    return data
                elif name == "expired":
                    return dict(data["result"]) | {"expired": True}
                elif name == "error":
                    raise APIError(500, str(data.get("detail")))
        raise APIError(502, "the stream ended without a result")
