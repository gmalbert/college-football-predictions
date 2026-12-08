"""Capture pregame quotes from providers used by upcoming prospective signals."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.prospective_ledger import LEDGER_PATH, PROSPECTIVE_STRATEGIES  # noqa: E402


SOURCE_FLAGS = {
    "odds_api_io": "odds-api-io",
    "therundown": "rundown",
    "odds_api": "odds",
    "cfbd": "cfbd",
}
CLOSE_WINDOW = pd.Timedelta(minutes=45)


def due_signals(ledger: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Select already recorded signals in the final 45 minutes before kickoff."""
    kickoff = pd.to_datetime(ledger["kickoff"], utc=True, errors="coerce")
    entry = pd.to_datetime(ledger["prediction_time"], utc=True, errors="coerce")
    source_quote = pd.to_datetime(ledger["source_snapshot_at"], utc=True, errors="coerce")
    return ledger.loc[
        ledger["strategy_version"].isin(PROSPECTIVE_STRATEGIES.values())
        & ledger["status"].eq("shadow_not_a_bet")
        & ledger["odds_source"].isin(SOURCE_FLAGS)
        & ledger["sportsbook"].astype("string").str.strip().fillna("").ne("")
        & source_quote.le(entry)
        & entry.lt(now)
        & kickoff.gt(now)
        & kickoff.le(now + CLOSE_WINDOW)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=LEDGER_PATH)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--as-of", help="Inspect the plan at a historical UTC time")
    mode.add_argument("--execute", action="store_true", help="Capture quotes for the live plan")
    args = parser.parse_args()
    if not args.ledger.exists():
        print("No prospective ledger available")
        return 1

    ledger = pd.read_parquet(args.ledger)
    now = pd.to_datetime(args.as_of, utc=True) if args.as_of else pd.Timestamp.now(tz="UTC")
    due = due_signals(ledger, now)
    if due.empty:
        print(f"No prospective signals due for a closing quote at {now.isoformat()}")
        return 0

    failed = False
    for source, signals in due.groupby("odds_source", sort=True):
        games = sorted(signals["game_id"].unique().tolist())
        books = sorted(signals["sportsbook"].unique().tolist())
        print(f"{source} closing capture for games {games}, books {books}", flush=True)
        if args.execute:
            # A preceding provider call can take long enough to miss kickoff.
            if due_signals(signals, pd.Timestamp.now(tz="UTC")).empty:
                continue
            capture = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "snapshot_market.py"),
                 "--source", SOURCE_FLAGS[source]],
                cwd=ROOT,
                check=False,
            )
            if capture.returncode:
                failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
