#!/usr/bin/env python3
"""Creates the folder for a new analysis run, or just reports a dataset's fingerprint.

Every analysis gets its own folder in /io, named

    <date>_<time, UTC>_<dataset name>_<first 8 characters of the dataset's SHA-256>

for example YYYY-MM-DD_140512_concrete_88a29fb1. The fingerprint (SHA-256) is computed
from every byte of the dataset, so two different versions of a file never share a run
id, and a resumed run can later prove the data is the same one it was built on. The time
keeps two fresh analyses of the same data apart: earlier runs sit in the archive, where
this script cannot look, so the date alone would give a second run the same id.

Ids made by older versions of this script have no time part
(YYYY-MM-DD_concrete_88a29fb1).

The folder gets two files from the start:

  run.json     the run's identity card: id, dataset, fingerprint, creation time.
               Written once, by this script, never by the agent.
  report.json  the empty structured report, with its sections in place, for the
               agent to fill in as the analysis goes (see the run-report skill).

With --fingerprint-only nothing is created: it prints the fingerprint and the run id
the dataset would get, which is what is needed to ask whether a previous run exists.

Usage:
    python3 new_run.py --data DATA [--io /io]
    python3 new_run.py --data DATA --fingerprint-only
"""

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

REPORT_SECTIONS = {
    "objective": None,      # task family, task type, outcome column, where it came from
    "findings": [],         # what the data showed: imbalance, outliers, time order, ...
    "flagged_values": [],   # values the agent stopped to judge: plausible, impossible, unsure
    "decisions": [],        # each decision with its reason, and its history of changes
    "checks": [],           # checks run and what they said
    "results": [],          # model results, added by later stages
    "open_doubts": [],      # what is still uncertain
    "leakage": None,        # columns judged for leakage, and the independent review (leakage-check)
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_slug(path: Path) -> str:
    """A short, safe name for the dataset. Underscores are reserved as separators
    inside the run id, so they become dashes here."""
    slug = re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")
    return slug[:30] or "dataset"


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a run folder for a dataset.")
    parser.add_argument("--data", required=True, help="path to the dataset")
    parser.add_argument("--io", default="/io", help="folder where run folders live")
    parser.add_argument(
        "--fingerprint-only",
        action="store_true",
        help="only print the fingerprint and the would-be run id; create nothing",
    )
    args = parser.parse_args()

    data = Path(args.data)
    if not data.is_file():
        print(json.dumps({"ok": False, "error": f"no such file: {data}"}, indent=2))
        return 1

    now = datetime.now(timezone.utc)
    fingerprint = sha256(data)
    base_id = f"{now:%Y-%m-%d_%H%M%S}_{dataset_slug(data)}_{fingerprint[:8]}"
    dataset = {
        "path": str(data),
        "file": data.name,
        "sha256": fingerprint,
        "bytes": data.stat().st_size,
    }

    if args.fingerprint_only:
        print(json.dumps({"ok": True, "run_id": base_id, "dataset": dataset}, indent=2))
        return 0

    # Same data started twice within the same second: a counter, so the earlier folder
    # is never overwritten. Runs already archived are kept apart by the time in the id.
    io = Path(args.io)
    run_id, n = base_id, 1
    while (io / run_id).exists():
        n += 1
        run_id = f"{base_id}-{n}"
    run_dir = io / run_id
    run_dir.mkdir(parents=True)

    created = now.isoformat(timespec="seconds")
    (run_dir / "run.json").write_text(
        json.dumps({"run_id": run_id, "created_utc": created, "dataset": dataset}, indent=2),
        encoding="utf-8",
    )
    report = {
        "run_id": run_id,
        "dataset": {"file": data.name, "sha256": fingerprint},
        "status": "in_progress",
        "created_utc": created,
        "updated_utc": created,
        **REPORT_SECTIONS,
    }
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps({"ok": True, "run_id": run_id, "run_dir": str(run_dir), "dataset": dataset}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
