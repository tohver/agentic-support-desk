"""Long-term memory maintenance (run from cron or the API scheduler).

    uv run python scripts/memory_maintenance.py                  # idle tickets + expired items
    uv run python scripts/memory_maintenance.py --forget cus_0042  # erasure request

* consolidates open tickets without activity for MEMORY_IDLE_HOURS (summary and preferences);
* deletes memories past their retention (store TTL: MEMORY_SUMMARY_TTL_DAYS,
  MEMORY_PREFERENCE_TTL_DAYS);
* `--forget` deletes everything remembered about one customer.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from support_agent.compat import run
from support_agent.config import Tier, get_settings
from support_agent.db.session import get_sessionmaker
from support_agent.graph.deps import utcnow
from support_agent.llm import chat_model
from support_agent.memory import LongTermMemory, postgres_store


async def main(forget: str | None) -> int:
    settings = get_settings()
    async with postgres_store(settings) as store:
        memory = LongTermMemory(
            store, chat_model(Tier.SMALL, settings=settings), get_sessionmaker(), settings
        )
        if forget:
            deleted = await memory.forget(settings.default_tenant, forget)
            print(f"deleted {deleted} memory items of {forget}")
            return 0
        results = await memory.consolidate_idle(utcnow())
        written = sum(r.action == "written" for r in results)
        print(f"idle tickets: {len(results)} checked, {written} consolidated")
        expired = await store.sweep_ttl()
        print(f"expired memory items deleted: {expired}")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--forget", metavar="CUSTOMER_ID", help="delete a customer's memories")
    sys.exit(run(main(p.parse_args().forget)))
