#!/usr/bin/env python3
"""The archivist's only tool: moves analysis runs between /io and /archive.

Staty works in /io and cannot see /archive. Only the archivist sees both, so finished
analyses stay out of Staty's reach, which keeps every analysis independent. This script
does the moving, so nothing depends on an agent copying files by hand.

Commands:

  start   --sha256 S --name F       put away anything left in /io, then run `find`
  find    --sha256 S --name F       look for earlier runs of this dataset
  restore --run-id R --user-agreed  copy one archived run back into /io, to resume it
  archive --run-id R                move a finished run from /io into /archive
  handover --run-id R [--wait S]    give the leakage reviewer a frozen copy of Staty's
                                    leakage verdicts, only once its own verdict is saved;
                                    --wait: wait up to S seconds for that verdict to appear
                                    (Staty starts the reviewer and the hand-over together)

It only ever reports identity facts about runs — id, creation time, file name, status —
never their contents, so a lookup cannot leak an earlier analysis into a new one.

Every move is copy, check, then delete: the original is removed only after the copy is
confirmed complete, so a failure halfway leaves the run intact where it was.

An archived run is replaced only by the same run coming back after a resume (same
creation time in run.json). A different run under the same id is refused, never
overwritten.

The leakage reviewer works in /review, which Staty cannot see, and judges each run blind.
`handover` is the only way Staty's leakage verdicts reach it, and only after its own
verdict exists. `archive` and `start` move review folders into /archive/_leakage_reviews,
so /review never holds another run's verdicts on the same data.

Prints one JSON object.

Usage:
    python3 archive_tool.py start --sha256 S --name F [--io /io] [--archive /archive] [--review /review]
"""

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# The time part (_HHMMSS) is optional: ids made by older versions have none and stay valid.
RUN_ID_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(_\d{6})?_[a-z0-9-]+_[0-9a-f]{8}(-\d+)?$")
UNFILED = "_unfiled"
REVIEWS = "_leakage_reviews"


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def files_of(folder: Path) -> dict:
    """Every file under a folder, with its size: what a complete copy must match."""
    return {str(p.relative_to(folder)): p.stat().st_size for p in folder.rglob("*") if p.is_file()}


def move_folder(src: Path, dest: Path) -> None:
    """Copy, confirm the copy is complete, replace an older copy of the same run, then
    delete the source."""
    if (dest / "run.json").is_file():
        old = read_json(dest / "run.json").get("created_utc")
        new = read_json(src / "run.json").get("created_utc")
        if not old or old != new:
            raise RuntimeError(
                f"{dest.name} already holds a different run (created {old}, this one {new}); "
                "nothing was moved, nothing was overwritten"
            )
    partial = dest.parent / f".{dest.name}.partial"
    if partial.exists():
        shutil.rmtree(partial)
    shutil.copytree(src, partial)
    if files_of(partial) != files_of(src):
        shutil.rmtree(partial)
        raise RuntimeError(f"copy of {src.name} incomplete; nothing was moved")
    if dest.exists():
        shutil.rmtree(dest)
    partial.rename(dest)
    shutil.rmtree(src)


def identity(run_dir: Path) -> dict:
    """The facts about a run that may be shown: never its contents."""
    run = read_json(run_dir / "run.json")
    report = read_json(run_dir / "report.json")
    return {
        "run_id": run.get("run_id", run_dir.name),
        "created_utc": run.get("created_utc"),
        "dataset_file": (run.get("dataset") or {}).get("file"),
        "status": report.get("status"),
    }


def put_review_away(review, archive: Path, run_id: str):
    """Move one run's review folder into /archive/_leakage_reviews; an earlier review of the
    same run is kept, the new one gets a -2, -3 ... suffix."""
    if review is None or not (review / run_id).is_dir():
        return None
    base = archive / REVIEWS
    base.mkdir(exist_ok=True)
    dest, k = base / run_id, 2
    while dest.exists():
        dest, k = base / f"{run_id}-{k}", k + 1
    src = review / run_id
    shutil.copytree(src, dest)
    if files_of(dest) != files_of(src):
        shutil.rmtree(dest)
        raise RuntimeError(f"copy of the review of {run_id} incomplete; nothing was moved")
    shutil.rmtree(src)
    return dest.name


# ------------------------------------------------------------------- commands


def sweep(io: Path, archive: Path, review=None) -> dict:
    """Put away everything left in /io and /review, so a new analysis starts on an empty
    desk and the leakage reviewer never sees an earlier review."""
    archived, unfiled, reviews = [], [], []
    for item in sorted(io.iterdir()):
        if item.is_dir() and (item / "run.json").is_file() and RUN_ID_RE.match(item.name):
            move_folder(item, archive / item.name)
            archived.append(item.name)
        else:
            unfiled.append(item)
    if review is not None:
        for item in sorted(review.iterdir()):
            if item.is_dir():
                reviews.append(put_review_away(review, archive, item.name))
            else:
                unfiled.append(item)
    if unfiled:
        # Loose files are not part of any run, but they could still carry an earlier
        # analysis into a new one, so they leave /io too.
        bin_dir = archive / UNFILED / now()
        bin_dir.mkdir(parents=True)
        for item in unfiled:
            if item.is_dir():
                move_folder(item, bin_dir / item.name)
            else:
                shutil.copy2(item, bin_dir / item.name)
                item.unlink()
    out = {"archived_from_io": archived, "loose_items_moved": [p.name for p in unfiled]}
    if review is not None:
        out["leakage_reviews_put_away"] = reviews
    return out


def find(archive: Path, sha256: str, name: str) -> dict:
    same_data, same_name_other_data = [], []
    for run_json in archive.glob("*/run.json"):
        run_dir = run_json.parent
        if run_dir.name.startswith((".", UNFILED)):
            continue
        dataset = read_json(run_json).get("dataset") or {}
        if dataset.get("sha256") == sha256:
            same_data.append(identity(run_dir))
        elif name and dataset.get("file") == name:
            same_name_other_data.append(identity(run_dir))
    newest = lambda runs: sorted(runs, key=lambda r: r.get("created_utc") or "", reverse=True)
    return {
        "same_data": newest(same_data),
        "same_name_but_data_changed": newest(same_name_other_data),
    }


def restore(io: Path, archive: Path, run_id: str, user_agreed: bool) -> dict:
    if not user_agreed:
        raise RuntimeError("restore requires --user-agreed: the user must have said yes")
    src, dest = archive / run_id, io / run_id
    if not (src / "run.json").is_file():
        raise RuntimeError(f"no archived run {run_id}")
    if dest.exists():
        raise RuntimeError(f"{run_id} is already in /io")
    # A copy, not a move: the archive keeps its version until the resumed run is
    # archived again, and that newer version then replaces it.
    shutil.copytree(src, dest)
    if files_of(dest) != files_of(src):
        shutil.rmtree(dest)
        raise RuntimeError(f"copy of {run_id} incomplete; nothing was restored")
    return {"restored": identity(dest)}


def archive_run(io: Path, archive: Path, run_id: str, review=None) -> dict:
    src = io / run_id
    if not (src / "run.json").is_file():
        raise RuntimeError(f"no run {run_id} in /io")
    move_folder(src, archive / run_id)
    out = {"archived": identity(archive / run_id)}
    put = put_review_away(review, archive, run_id)
    if put:
        out["leakage_review_put_away"] = put
    return out


def sha256_of(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def give_features(run: Path, rdir: Path) -> dict:
    """Copy the run's own features (features.py + features.json, feature-engineering stage)
    to the reviewer at once, so it judges them blind, with the data. Only features that
    passed check_features.py and are unchanged since; otherwise none. features.json is
    written last: its arrival tells the reviewer everything is there."""
    rdir.mkdir(parents=True, exist_ok=True)
    code, listing = run / "features.py", run / "features.json"
    hashes = {"features_py": sha256_of(code), "features_json": sha256_of(listing)}
    feats = (read_json(listing).get("features") if listing.is_file() else None) or []
    names = [f["name"] for f in feats if isinstance(f, dict) and isinstance(f.get("name"), str)]
    check = read_json(run / "features_check.json")
    note = None
    if not listing.is_file():
        note, names = "the run has no features.json", []
    elif names and (not check.get("ok") or check.get("sha256") != hashes):
        note, names = "the features were not checked, or changed after the check: none handed over", []
    if names:
        shutil.copy2(code, rdir / "features.py")
        payload = read_json(listing)
    else:
        payload = {"features": []}
    if note:
        payload["note"] = note
    tmp = rdir / "features.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(rdir / "features.json")
    return {"names": names, "sha256": hashes if names else None, "note": note}


def handover(io: Path, review: Path, run_id: str, wait: int = 0) -> dict:
    """Give the reviewer the run's features at once; then, only once the reviewer's own
    verdict is saved, a frozen copy of the leakage section of the run's report; then write
    handover.json in the run folder (what was handed over, and the reviewer's verdicts on
    the features, which the model stage uses to leave flagged features out). Reports only
    counts, never the verdicts.
    `wait`: seconds to wait for the reviewer's verdict before refusing (0: refuse at once)."""
    rdir = review / run_id
    run = io / run_id
    if not (run / "run.json").is_file():
        raise RuntimeError(f"no run {run_id} in /io")
    if (rdir / "staty_leakage.json").exists():
        raise RuntimeError("already handed over; the frozen copy is never replaced")
    given = give_features(run, rdir)
    deadline = time.monotonic() + max(0, wait)
    while not (rdir / "verdict.json").is_file() and time.monotonic() < deadline:
        time.sleep(2)
    if not (rdir / "verdict.json").is_file():
        raise RuntimeError("the reviewer's own verdict is not saved yet"
                           + (f" (waited {wait} s)" if wait else "") + "; hand-over refused")
    frozen = rdir / "staty_leakage.json"
    if frozen.exists():
        raise RuntimeError("already handed over; the frozen copy is never replaced")
    report_path = io / run_id / "report.json"
    leak = read_json(report_path).get("leakage")
    if not isinstance(leak, dict) or not leak.get("columns"):
        raise RuntimeError("the run's report has no leakage verdicts yet; nothing to hand over")
    if leak.get("review") is not None:
        raise RuntimeError("the leakage section already holds a review; hand-over refused")
    payload = {
        "run_id": run_id,
        "handed_over_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "leakage": leak,
    }
    frozen.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    sealed = read_json(rdir / "verdict.json")
    reviewer = {c["column"]: c.get("verdict") for c in sealed.get("columns") or []
                if isinstance(c, dict) and c.get("column") in given["names"]}
    receipt = {"run_id": run_id, "handed_over_utc": payload["handed_over_utc"],
               "report_sha256": payload["report_sha256"],
               "features": {**given, "reviewer_verdicts": reviewer}}
    (run / "handover.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return {"handed_over": run_id, "columns": len(leak["columns"]), "features": len(given["names"])}


def main() -> int:
    parser = argparse.ArgumentParser(description="Move analysis runs between /io and /archive.")
    parser.add_argument("command", choices=["start", "find", "restore", "archive", "handover"])
    parser.add_argument("--sha256", help="dataset fingerprint, for start and find")
    parser.add_argument("--name", default="", help="dataset file name, for start and find")
    parser.add_argument("--run-id", help="run id, for restore, archive and handover")
    parser.add_argument("--user-agreed", action="store_true", help="required by restore")
    parser.add_argument("--io", default="/io")
    parser.add_argument("--archive", default="/archive")
    parser.add_argument("--review", default="/review", help="the leakage reviewer's folder")
    parser.add_argument("--wait", type=int, default=0,
                        help="handover: seconds to wait for the reviewer's verdict (default 0)")
    args = parser.parse_args()

    io, archive = Path(args.io), Path(args.archive)
    review = Path(args.review) if Path(args.review).is_dir() else None
    try:
        if not io.is_dir() or not archive.is_dir():
            raise RuntimeError(f"cannot see both {io} and {archive}; is this the archivist?")
        if args.command in {"start", "find"} and not args.sha256:
            raise RuntimeError(f"{args.command} needs --sha256")
        if args.command == "handover" and review is None:
            raise RuntimeError(f"cannot see {args.review}; is this the archivist?")
        if args.command in {"restore", "archive", "handover"}:
            if not args.run_id or not RUN_ID_RE.match(args.run_id):
                raise RuntimeError(f"--run-id must be a valid run id, got {args.run_id!r}")

        result = {"ok": True, "command": args.command}
        if args.command == "start":
            result["sweep"] = sweep(io, archive, review)
            result.update(find(archive, args.sha256, args.name))
        elif args.command == "find":
            result.update(find(archive, args.sha256, args.name))
        elif args.command == "restore":
            result.update(restore(io, archive, args.run_id, args.user_agreed))
        elif args.command == "handover":
            result.update(handover(io, review, args.run_id, args.wait))
        else:
            result.update(archive_run(io, archive, args.run_id, review))
    except Exception as exc:  # one readable JSON error rather than a traceback
        print(json.dumps({"ok": False, "command": args.command, "error": str(exc)}, indent=2))
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
