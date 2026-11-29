"""`python -m support_agent.api [--host 0.0.0.0] [--port 8000] [--reload]`: the API with an event
loop that psycopg's async mode supports on every platform."""

from __future__ import annotations

import argparse

import uvicorn

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true")
    a = p.parse_args()
    uvicorn.run(
        "support_agent.api.main:app",
        host=a.host,
        port=a.port,
        reload=a.reload,
        loop="support_agent.compat:uvicorn_loop",
    )
