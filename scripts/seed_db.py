"""Load data/seed/*.jsonl into PostgreSQL (idempotent upsert, timestamps shifted to now).

Usage:
    uv run python scripts/seed_db.py            # upsert
    uv run python scripts/seed_db.py --reset    # truncate app + kb data first (demo reset)
"""

from __future__ import annotations

import argparse
import sys

from support_agent.compat import run
from support_agent.db.seed import load_seed, table_counts
from support_agent.db.session import make_engine


async def main(reset: bool) -> int:
    engine = make_engine()
    try:
        loaded = await load_seed(engine, reset_first=reset)
        print("loaded:", loaded)
        print("tables:", await table_counts(engine))
    finally:
        await engine.dispose()
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true")
    sys.exit(run(main(parser.parse_args().reset)))
