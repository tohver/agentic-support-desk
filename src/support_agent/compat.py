"""Platform compatibility helpers.

psycopg's async mode cannot use Windows' default Proactor event loop. On Windows every entry point
(scripts, tests, the API) runs on a selector loop; on Linux (Docker, CI) nothing changes.
"""

from __future__ import annotations

import asyncio
import sys
import warnings
from collections.abc import Callable, Coroutine
from typing import Any

IS_WINDOWS = sys.platform == "win32"


def loop_factory() -> Callable[[], asyncio.AbstractEventLoop] | None:
    return asyncio.SelectorEventLoop if IS_WINDOWS else None


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    """`asyncio.run` that works with psycopg async on every platform."""
    return asyncio.run(coro, loop_factory=loop_factory())


def use_selector_loop_policy() -> None:
    """For frameworks that create their own loop (pytest-asyncio, uvicorn, Streamlit)."""
    if IS_WINDOWS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())  # type: ignore[attr-defined,unused-ignore]
