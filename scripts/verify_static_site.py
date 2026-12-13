"""Validate the static snapshot catalog before it is committed for deploy.

The exporter (:mod:`scripts.export_static_site`) writes page payloads and
selection catalogs under ``frontend/public/data/snapshots``.  Cloudflare Pages
publishes whatever is committed, so this script runs between the export and
the workflow's commit step as a gate: every URL the frontend can request must
exist on disk, and every page entry must match the bytes and SHA-256 recorded
in the manifest.

Checks
------
1. ``manifest.json`` exists and carries the expected schema.
2. Every ``pages`` entry resolves to a file with matching ``bytes``/``sha256``.
3. Every catalog URL embedded anywhere in the manifest (team, preseason,
   historical, value-bets, total-signals, win-probability schedules and
   empty-state snapshots) resolves to a file on disk.
4. The weekly catalog's ``snapshot_pattern`` resolves for every
   season/week listed in ``weeks_by_season``.
5. The static logo referenced by the meta/home payloads exists.

Usage::

    python scripts/verify_static_site.py            # validate and report
    python scripts/verify_static_site.py --quiet    # only failures

Exit status is non-zero when any check fails, so GitHub Actions blocks the
data commit instead of publishing a broken catalog.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PUBLIC_DATA_DIR = ROOT / "frontend" / "public" / "data"
SNAPSHOTS_DIR = PUBLIC_DATA_DIR / "snapshots"
MANIFEST_PATH = SNAPSHOTS_DIR / "manifest.json"

URL_PREFIX = "/data/snapshots/"
WEEKLY_PATTERN_KEY = "snapshot_pattern"


def _fail(messages: list[str]) -> int:
    for message in messages:
        print(f"ERROR: {message}", file=sys.stderr)
    return 1 if messages else 0


def _collect_urls(node, found: list[str]) -> None:
    """Depth-first collection of every snapshot URL embedded in the manifest."""
    if isinstance(node, str):
        # Template patterns like ``weekly/{season}-{week}.json`` are validated
        # by expanding them, not as literal URLs.
        if node.startswith(URL_PREFIX) and "{" not in node:
            found.append(node)
    elif isinstance(node, dict):
        for value in node.values():
            _collect_urls(value, found)
    elif isinstance(node, list):
        for value in node:
            _collect_urls(value, found)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quiet", action="store_true", help="Only print failures.")
    args = parser.parse_args()

    errors: list[str] = []
    report = not args.quiet

    if not MANIFEST_PATH.exists():
        return _fail(["static snapshot manifest is missing; run scripts/export_static_site.py first"])
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _fail([f"manifest.json is unreadable: {exc}"])

    if manifest.get("schema_version") != 1:
        errors.append(f"unexpected schema_version {manifest.get('schema_version')!r}")

    generated_at = manifest.get("generated_at")
    try:
        parsed = datetime.fromisoformat(str(generated_at).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError("generated_at must carry a timezone")
    except (TypeError, ValueError):
        errors.append(f"manifest generated_at is not an ISO-8601 timestamp: {generated_at!r}")

    # ── page entries: existence + bytes + sha256 ────────────────────────────
    # The exporter records the payload without its trailing newline, and a
    # Windows checkout may store text files with CRLF endings; normalize both
    # away so the comparison is byte-identical to the Linux pipeline's.
    def _normalized(raw: bytes) -> bytes:
        return raw.replace(b"\r\n", b"\n").rstrip(b"\n")

    pages = manifest.get("pages", {})
    if not pages:
        errors.append("manifest lists no page payloads")
    for name, entry in sorted(pages.items()):
        path = SNAPSHOTS_DIR / f"{name}.json"
        if not path.exists():
            errors.append(f"page snapshot missing on disk: {name}.json")
            continue
        body = _normalized(path.read_bytes())
        if entry.get("bytes") != len(body):
            errors.append(f"page snapshot size mismatch: {name}.json")
        digest = hashlib.sha256(body).hexdigest()
        if entry.get("sha256") != digest:
            errors.append(f"page snapshot sha256 mismatch: {name}.json")

    # ── every URL embedded in the catalogs ──────────────────────────────────
    embedded_urls: list[str] = []
    for key in (
        "weekly_catalog", "team_catalog", "preseason_catalog",
        "total_signals_catalog", "historical_catalog",
        "value_bets_catalog", "win_probability_catalog",
    ):
        catalog = manifest.get(key)
        if catalog is None:
            errors.append(f"manifest is missing the {key} section")
            continue
        _collect_urls(catalog, embedded_urls)

    for url in sorted(set(embedded_urls)):
        relative = url.removeprefix("/data/")
        if not (PUBLIC_DATA_DIR / relative).exists():
            errors.append(f"catalog URL does not resolve on disk: {url}")

    # ── weekly pattern expansion ────────────────────────────────────────────
    weekly = manifest.get("weekly_catalog", {})
    pattern = weekly.get(WEEKLY_PATTERN_KEY)
    weeks_by_season = weekly.get("weeks_by_season", {})
    if pattern and pattern.startswith(URL_PREFIX):
        for season, weeks in sorted(weeks_by_season.items()):
            for week in weeks:
                relative = pattern.format(season=season, week=week).removeprefix("/data/")
                if not (PUBLIC_DATA_DIR / relative).exists():
                    errors.append(
                        f"weekly snapshot missing: season {season} week {week}"
                    )
    elif pattern:
        errors.append(f"weekly catalog snapshot_pattern is not a static URL: {pattern!r}")

    # ── static logo referenced by meta/home payloads ────────────────────────
    if not (PUBLIC_DATA_DIR / "tailgate-logo.png").exists():
        errors.append("static logo missing: frontend/public/data/tailgate-logo.png")

    if errors:
        return _fail(errors)

    if report:
        page_bytes = sum((SNAPSHOTS_DIR / f"{name}.json").stat().st_size for name in pages)
        catalog_files = len(set(embedded_urls))
        stamp = parsed.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        wp_unavailable = manifest.get("win_probability_catalog", {}).get("unavailable_seasons") or []
        print(f"pages: {len(pages)} ({page_bytes / 1e6:.1f} MB)")
        print(f"catalog URLs verified: {catalog_files}")
        print(f"weekly snapshots verified: {sum(len(w) for w in weeks_by_season.values())}")
        if wp_unavailable:
            print(
                "win-probability archive pending for seasons: "
                + ", ".join(str(s) for s in sorted(wp_unavailable))
                + " (catalog marks them unavailable)"
            )
        print(f"manifest generated_at: {stamp}")
        print(f"source revision: {manifest.get('source_revision') or 'local run (no GITHUB_SHA)'}")
        print("static snapshot catalog verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
