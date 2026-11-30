"""Screenshots of the demo UI (and optionally the Langfuse trace) for the README.

    uv run --with playwright python scripts/screenshots.py [--langfuse]

Needs the API and the UI running (`docker compose up` or the commands in the README) and a
locally installed Edge or Chrome (Playwright drives it; no browser download). The script signs in
as the demo customer, asks a knowledge question and an account question, and saves PNGs to
`design/img/`. It calls the real models: run it on a demo database.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

OUT = Path(__file__).resolve().parents[1] / "design" / "img"
UI = "http://localhost:8501"
LANGFUSE = "http://localhost:3000"


def ask(page: Page, text: str, wait_for: str, timeout_s: float = 90) -> None:
    box = page.get_by_placeholder("Write to PulseFit support")
    box.fill(text)
    box.press("Enter")
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if page.get_by_text(wait_for, exact=False).count():
            break
        time.sleep(1)
    time.sleep(2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--langfuse", action="store_true", help="also capture the latest trace")
    parser.add_argument("--channel", default="msedge", help="installed browser: msedge | chrome")
    parser.add_argument("--only-langfuse", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.channel, headless=True)
        if not args.only_langfuse:
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(UI)
            page.get_by_text("Signed in as").wait_for(timeout=60_000)
            time.sleep(3)
            ask(page, "How much does it cost to freeze my membership?", "Handled by")
            page.screenshot(path=str(OUT / "ui_knowledge.png"), full_page=True)
            ask(page, "Please cancel my next class.", "Please confirm")
            page.screenshot(path=str(OUT / "ui_confirmation.png"), full_page=True)
        if args.langfuse or args.only_langfuse:
            lf = browser.new_page(viewport={"width": 1440, "height": 900})
            lf.goto(f"{LANGFUSE}/auth/sign-in")
            lf.locator('input[name="email"]').fill("admin@pulsefit.local")
            lf.locator('input[name="password"]').fill("local-demo-password")
            lf.get_by_role("button", name="Sign in", exact=True).click()
            lf.wait_for_load_state("networkidle")
            lf.goto(f"{LANGFUSE}/project/support-desk/traces")
            lf.wait_for_load_state("networkidle")
            time.sleep(3)
            lf.locator("table tbody tr").first.click()
            time.sleep(5)
            lf.screenshot(path=str(OUT / "langfuse_trace.png"), full_page=False)
        browser.close()
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
