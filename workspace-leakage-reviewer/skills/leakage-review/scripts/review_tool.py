#!/usr/bin/env python3
"""The leakage reviewer's tool: seals its blind verdict, lines it up with Staty's once the
archivist has handed Staty's over, and writes the final comparison.

The reviewer works in /review/<run-id>/ and never sees /io. Its files, in order:

  features.json         the analyst's own features (+ features.py), put there by the
                        archivist at the start, before any verdict      (handover)
  screen.json           the leakage screen, on the data and those features (screen_leakage.py)
  verdict.json          its own verdict, written before seeing Staty's   (submit-verdict)
  staty_leakage.json    Staty's verdicts, frozen, put there by the archivist (handover)
  leakage_review.json   the comparison, and leakage_review.md            (submit-review)

A sealed file is never replaced: a second submit is refused.

Commands:

  init           --run-id R   create /review/R (refused once a verdict is sealed)
  features       --run-id R [--wait S]   the analyst's own features (name, columns, reason)
                              once the archivist has put them there; --wait: wait up to S s
  submit-verdict --run-id R   check verdict.draft.json, seal it as verdict.json
  line-up        --run-id R [--wait S]   both verdicts, column by column (only after the
                              hand-over); --wait: wait up to S seconds for the hand-over
  submit-review  --run-id R   check review.draft.json, write leakage_review.json and .md

Prints one JSON object.
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RUN_ID_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(_\d{6})?_[a-z0-9-]+_[0-9a-f]{8}(-\d+)?$")
VERDICTS = {"available", "not_available", "unsure"}
FLAGGED = {"not_available", "unsure"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise RuntimeError(f"{path.name} is not there")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{path.name} is not valid JSON: {exc}")


def text(v) -> bool:
    return isinstance(v, str) and bool(v.strip())


def check_columns(columns, label) -> list:
    problems = []
    if not isinstance(columns, list) or not columns:
        return [f"{label}: `columns` must be a non-empty list"]
    seen = set()
    for i, c in enumerate(columns):
        if not isinstance(c, dict) or not text(c.get("column")):
            problems.append(f"{label} column {i + 1}: needs `column`")
            continue
        if c["column"] in seen:
            problems.append(f"{label}: `{c['column']}` appears twice")
        seen.add(c["column"])
        if c.get("verdict") not in VERDICTS:
            problems.append(f"{label} `{c['column']}`: `verdict` must be one of {sorted(VERDICTS)}")
        if not text(c.get("reason")):
            problems.append(f"{label} `{c['column']}`: needs a `reason`")
    return problems


def init(rdir: Path) -> dict:
    if (rdir / "verdict.json").exists():
        raise RuntimeError("a verdict is already sealed for this run")
    rdir.mkdir(parents=True, exist_ok=True)
    return {"folder": str(rdir)}


def feature_names(rdir: Path) -> list:
    listing = read(rdir / "features.json")
    return [f["name"] for f in listing.get("features") or [] if isinstance(f, dict) and text(f.get("name"))]


def features(rdir: Path, wait: int) -> dict:
    deadline = time.monotonic() + max(0, wait)
    while not (rdir / "features.json").exists() and time.monotonic() < deadline:
        time.sleep(2)
    if not (rdir / "features.json").exists():
        raise RuntimeError("the analyst's features have not been put here yet"
                           + (f" (waited {wait} s)" if wait else ""))
    listing = read(rdir / "features.json")
    feats = [{"name": f.get("name"), "built_from": f.get("built_from"), "reason": f.get("reason")}
             for f in listing.get("features") or [] if isinstance(f, dict)]
    out = {"ok": True, "features": feats,
           "code": str(rdir / "features.py") if feats else None,
           "screen_with": f"--features-dir {rdir}" if feats else None}
    if listing.get("note"):
        out["note"] = listing["note"]
    return out


def submit_verdict(rdir: Path) -> dict:
    sealed, draft = rdir / "verdict.json", rdir / "verdict.draft.json"
    if sealed.exists():
        raise RuntimeError("a verdict is already sealed for this run; it is never replaced")
    if (rdir / "staty_leakage.json").exists():
        raise RuntimeError("Staty's verdicts are already here: a verdict written now would not be blind")
    v = read(draft)
    problems = [] if isinstance(v, dict) else ["the verdict must be a JSON object"]
    if isinstance(v, dict):
        if not text(v.get("moment_of_prediction")):
            problems.append("needs `moment_of_prediction`: when you assume the prediction is made")
        problems += check_columns(v.get("columns"), "verdict")
        screen = rdir / "screen.json"
        if screen.exists():
            ranked = read(screen).get("ranking") or []
            judged = {c.get("column") for c in v.get("columns") or [] if isinstance(c, dict)}
            missing = [c for c in ranked if c not in judged]
            if missing:
                problems.append(f"every screened column needs a verdict; missing: {missing}")
        else:
            problems.append("run the screen first (screen.json is not there)")
        if not (rdir / "features.json").exists():
            problems.append("run `features` first: the analyst's features must be judged too")
        else:
            judged = {c.get("column") for c in v.get("columns") or [] if isinstance(c, dict)}
            missing = [n for n in feature_names(rdir) if n not in judged]
            if missing:
                problems.append(f"every one of the analyst's features needs a verdict; missing: {missing}")
    if problems:
        return {"ok": False, "problems": problems}
    v["sealed_utc"] = now()
    sealed.write_text(json.dumps(v, indent=2), encoding="utf-8")
    draft.unlink()
    return {"ok": True, "verdict_saved": True}


def line_up(rdir: Path) -> list:
    mine = read(rdir / "verdict.json")
    staty = (read(rdir / "staty_leakage.json").get("leakage") or {})
    theirs = {c["column"]: c for c in staty.get("columns") or [] if isinstance(c, dict) and "column" in c}
    rows = []
    for c in mine.get("columns") or []:
        s = theirs.get(c["column"])
        r_flag = c["verdict"] in FLAGGED
        if s is None:
            group = "only_reviewer" if r_flag else "not_examined_by_staty"
        else:
            s_flag = s.get("verdict") in FLAGGED
            group = ("both_flag" if r_flag and s_flag else "only_reviewer" if r_flag
                     else "only_staty" if s_flag else "neither")
        rows.append({"column": c["column"], "group": group,
                     "reviewer": {"verdict": c["verdict"], "reason": c["reason"]},
                     "staty": None if s is None else {"verdict": s.get("verdict"), "reason": s.get("reason"),
                                                       "user_answer": s.get("user_answer")}})
    feats = set(feature_names(rdir)) if (rdir / "features.json").exists() else set()
    for name, s in theirs.items():
        if name not in {r["column"] for r in rows}:
            rows.append({"column": name, "group": "only_staty" if s.get("verdict") in FLAGGED else "neither",
                         "reviewer": None,
                         "staty": {"verdict": s.get("verdict"), "reason": s.get("reason"),
                                   "user_answer": s.get("user_answer")}})
    for r in rows:
        if r["column"] in feats:
            r["feature"] = True
    return rows


def submit_review(rdir: Path, run_id: str) -> dict:
    out_json, draft = rdir / "leakage_review.json", rdir / "review.draft.json"
    if out_json.exists():
        raise RuntimeError("the review is already written; it is never replaced")
    if not (rdir / "staty_leakage.json").exists():
        raise RuntimeError("Staty's verdicts have not been handed over yet")
    rows = line_up(rdir)
    d = read(draft)
    problems = [] if isinstance(d, dict) else ["the review must be a JSON object"]
    assessed = {}
    if isinstance(d, dict):
        if not text(d.get("summary")):
            problems.append("needs a `summary`: one or two sentences")
        for a in d.get("assessments") or []:
            if isinstance(a, dict) and text(a.get("column")) and text(a.get("assessment")):
                assessed[a["column"]] = a["assessment"]
        for r in rows:
            if r["group"] in {"only_reviewer", "only_staty"} and r["column"] not in assessed:
                problems.append(f"`{r['column']}` ({r['group']}): needs an assessment — which view is "
                                "more convincing, and why")
    if problems:
        return {"ok": False, "problems": problems}
    for r in rows:
        if r["column"] in assessed:
            r["assessment"] = assessed[r["column"]]
    groups = {g: [r["column"] for r in rows if r["group"] == g]
              for g in ["both_flag", "only_reviewer", "only_staty", "neither", "not_examined_by_staty"]}
    review = {"run_id": run_id, "written_utc": now(), "summary": d["summary"], "groups": groups,
              "columns": rows}
    out_json.write_text(json.dumps(review, indent=2), encoding="utf-8")
    (rdir / "leakage_review.md").write_text(render(review), encoding="utf-8")
    draft.unlink()
    disagreements = [{"column": r["column"], "group": r["group"],
                      "staty": r["staty"], "reviewer": r["reviewer"], "assessment": r.get("assessment")}
                     for r in rows if r["group"] in {"only_reviewer", "only_staty"}]
    # Both flag, but "flag" joins not_available and unsure: the analyst needs both verdicts to
    # see which columns neither of them could decide (both unsure), which go to the user.
    both_flag_verdicts = [{"column": r["column"], "staty": r["staty"], "reviewer": r["reviewer"],
                           **({"feature": True} if r.get("feature") else {})}
                          for r in rows if r["group"] == "both_flag"]
    return {"ok": True, "summary": d["summary"], "agreed_flagged": groups["both_flag"],
            "both_flag_verdicts": both_flag_verdicts, "disagreements": disagreements}


def render(review: dict) -> str:
    out = [f"# Leakage review — {review['run_id']}", "", review["summary"], ""]
    titles = {"both_flag": "Both flag", "only_reviewer": "Only the reviewer flags",
              "only_staty": "Only Staty flags", "neither": "Neither flags",
              "not_examined_by_staty": "Not examined by Staty (reviewer: available)"}
    for g, title in titles.items():
        rows = [r for r in review["columns"] if r["group"] == g]
        if not rows:
            continue
        out += [f"## {title}", ""]
        for r in rows:
            s, v = r.get("staty") or {}, r.get("reviewer") or {}
            out.append(f"- **{r['column']}** — Staty: {s.get('verdict', '—')} ({s.get('reason', '')}); "
                       f"reviewer: {v.get('verdict', '—')} ({v.get('reason', '')})")
            if r.get("assessment"):
                out.append(f"  - Assessment: {r['assessment']}")
        out.append("")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="The leakage reviewer's tool.")
    ap.add_argument("command", choices=["init", "features", "submit-verdict", "line-up", "submit-review"])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--review", default="/review")
    ap.add_argument("--wait", type=int, default=0,
                    help="features / line-up: seconds to wait for the archivist (default 0)")
    args = ap.parse_args()
    try:
        if not RUN_ID_RE.match(args.run_id):
            raise RuntimeError(f"--run-id must be a valid run id, got {args.run_id!r}")
        if not Path(args.review).is_dir():
            raise RuntimeError(f"cannot see {args.review}; is this the leakage reviewer?")
        rdir = Path(args.review) / args.run_id
        if args.command == "init":
            result = {"ok": True, **init(rdir)}
        elif args.command == "features":
            result = features(rdir, args.wait)
        elif args.command == "submit-verdict":
            result = submit_verdict(rdir)
        elif args.command == "line-up":
            if not (rdir / "verdict.json").exists():
                raise RuntimeError("seal your own verdict first (submit-verdict)")
            deadline = time.monotonic() + max(0, args.wait)
            while not (rdir / "staty_leakage.json").exists() and time.monotonic() < deadline:
                time.sleep(2)
            if not (rdir / "staty_leakage.json").exists():
                raise RuntimeError("Staty's verdicts have not been handed over yet"
                                   + (f" (waited {args.wait} s)" if args.wait else ""))
            result = {"ok": True, "columns": line_up(rdir)}
        else:
            result = submit_review(rdir, args.run_id)
    except Exception as exc:
        print(json.dumps({"ok": False, "command": args.command, "error": str(exc)}, indent=2))
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
