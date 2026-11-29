"""Print a customer JWT for local demos (what a channel adapter would issue after login).

    uv run python scripts/issue_token.py cus_0001            # 1 hour
    TOKEN=$(uv run python scripts/issue_token.py cus_0001)

Uses JWT_SECRET from the environment; never use the development default in production.
"""

from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from support_agent.auth import issue_token
from support_agent.config import get_settings

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("customer", help="customer id, e.g. cus_0001")
    p.add_argument("--tenant", default=None, help="tenant id (default: DEFAULT_TENANT)")
    p.add_argument("--minutes", type=int, default=60)
    a = p.parse_args()
    settings = get_settings()
    print(
        issue_token(
            a.customer,
            a.tenant or settings.default_tenant,
            ttl=timedelta(minutes=a.minutes),
            settings=settings,
        )
    )
