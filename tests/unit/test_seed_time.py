"""Seed timestamps move by whole days and keep their local clock time."""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from support_agent.db.seed import SEED_DIR, TimeShift, seed_zone, time_shift

BERLIN = ZoneInfo("Europe/Berlin")


def test_clock_time_is_local_in_winter_and_summer() -> None:
    shift = TimeShift(days=0, zone=BERLIN)
    winter = shift.apply(datetime(2026, 1, 5, 7, 0, tzinfo=UTC))
    summer = shift.apply(datetime(2026, 7, 6, 7, 0, tzinfo=UTC))
    assert winter.astimezone(BERLIN).hour == 7
    assert summer.astimezone(BERLIN).hour == 7
    assert (winter.hour, summer.hour) == (6, 5)  # UTC+1, UTC+2


def test_shift_is_whole_days_to_the_local_load_date() -> None:
    assert seed_zone(SEED_DIR) == BERLIN
    late_evening = datetime(2026, 12, 1, 23, 30, tzinfo=UTC)  # already Dec 2 in Berlin
    shift = time_shift(SEED_DIR, late_evening)
    anchor = shift.apply(datetime(2026, 1, 5, 9, 0, tzinfo=UTC)).astimezone(BERLIN)
    assert (anchor.date().isoformat(), anchor.hour) == ("2026-12-02", 9)
