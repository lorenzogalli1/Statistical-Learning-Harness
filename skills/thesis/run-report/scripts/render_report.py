#!/usr/bin/env python3
"""Checks the structure of report.json and writes the readable report.md beside it.

The report is written by the agent; this script never adds or changes content. It only
checks that every section has the expected shape — every decision has a reason, every
replaced decision says why it was replaced — and renders the same content as Markdown,
so the two versions can never disagree.

Prints one JSON object: ok, the problems found, and where report.md was written. The
Markdown is written even when there are problems, so the report stays readable while
the agent fixes them.

Usage:
    python3 render_report.py --report /io/<run-id>/report.json
"""

import argparse
import json
import sys
from pathlib import Path

STATUSES = {"in_progress", "finished"}
SECTIONS = ["objective", "findings", "decisions", "checks", "results", "open_doubts"]
# Optional, so reports created before it still pass when resumed.
OPTIONAL_SECTIONS = ["flagged_values"]
VERDICTS = {"plausible", "impossible", "unsure"}
# The leakage section (leakage-check): an object, optional for older reports.
LEAKAGE_VERDICTS = {"available", "not_available", "unsure"}


def text(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate(report: dict) -> list[str]:
    problems = []
    for key in ["run_id", "dataset", "status", "created_utc", "updated_utc", *SECTIONS]:
        if key not in report:
            problems.append(f"`{key}` is missing")

    if report.get("status") not in STATUSES:
        problems.append(f"`status` must be one of {sorted(STATUSES)}")

    objective = report.get("objective")
    if objective is not None:
        if not isinstance(objective, dict):
            problems.append("`objective` must be an object")
        else:
            for key in ["task_family", "task_type", "outcome_column", "source"]:
                if key not in objective:
                    problems.append(f"`objective.{key}` is missing")

    for i, item in enumerate(report.get("findings") or []):
        if not isinstance(item, dict) or not text(item.get("finding")) or not text(item.get("evidence")):
            problems.append(f"finding {i + 1} needs `finding` and `evidence`")

    for i, item in enumerate(report.get("flagged_values") or []):
        label = f"flagged value {i + 1}"
        if not isinstance(item, dict):
            problems.append(f"{label} must be an object")
            continue
        for key in ["column", "reason"]:
            if not text(item.get(key)):
                problems.append(f"{label} needs a non-empty `{key}`")
        rows, values = item.get("rows"), item.get("values")
        if not isinstance(rows, list) or not rows or not all(
            isinstance(r, int) and not isinstance(r, bool) and r >= 0 for r in rows
        ):
            problems.append(f"{label} needs `rows`: a non-empty list of row numbers, counting from 0")
        if not isinstance(values, list) or not isinstance(rows, list) or len(values) != len(rows):
            problems.append(f"{label} needs `values`: one value per row, in the same order")
        if item.get("verdict") not in VERDICTS:
            problems.append(f"{label}: `verdict` must be one of {sorted(VERDICTS)}")
        if "user_answer" in item and not text(item.get("user_answer")):
            problems.append(f"{label}: `user_answer` must be a sentence, or left out if you did not ask")

    for i, item in enumerate(report.get("decisions") or []):
        label = f"decision {i + 1}"
        if not isinstance(item, dict):
            problems.append(f"{label} must be an object")
            continue
        for key in ["topic", "decision", "reason"]:
            if not text(item.get(key)):
                problems.append(f"{label} needs a non-empty `{key}`")
        for j, old in enumerate(item.get("history") or []):
            if not isinstance(old, dict) or not all(
                text(old.get(k)) for k in ["decision", "reason", "replaced_because"]
            ):
                problems.append(
                    f"{label}, history entry {j + 1}, needs `decision`, `reason` and "
                    "`replaced_because`"
                )

    for i, item in enumerate(report.get("checks") or []):
        if not isinstance(item, dict) or not text(item.get("check")) or not text(item.get("result")):
            problems.append(f"check {i + 1} needs `check` and `result`")

    for i, item in enumerate(report.get("results") or []):
        if not isinstance(item, dict) or not text(item.get("model")):
            problems.append(f"result {i + 1} needs at least `model`")

    for i, item in enumerate(report.get("open_doubts") or []):
        if not text(item):
            problems.append(f"open doubt {i + 1} must be a non-empty sentence")

    for key in SECTIONS[1:] + OPTIONAL_SECTIONS:
        if key in report and not isinstance(report[key], list):
            problems.append(f"`{key}` must be a list")
    problems += validate_leakage(report.get("leakage"))
    return problems


def validate_leakage(leak) -> list[str]:
    """The leakage section: null until leakage-check fills it."""
    if leak is None:
        return []
    if not isinstance(leak, dict):
        return ["`leakage` must be an object"]
    problems = []
    if not text(leak.get("moment_of_prediction")):
        problems.append("`leakage.moment_of_prediction` must say when the prediction is made")
    columns = leak.get("columns")
    if not isinstance(columns, list):
        problems.append("`leakage.columns` must be a list")
        columns = []
    for i, c in enumerate(columns):
        label = f"leakage column {i + 1}"
        if not isinstance(c, dict):
            problems.append(f"{label} must be an object")
            continue
        for key in ["column", "reason"]:
            if not text(c.get(key)):
                problems.append(f"{label} needs a non-empty `{key}`")
        if c.get("verdict") not in LEAKAGE_VERDICTS:
            problems.append(f"{label}: `verdict` must be one of {sorted(LEAKAGE_VERDICTS)}")
        if "user_answer" in c and not text(c.get("user_answer")):
            problems.append(f"{label}: `user_answer` must be a sentence, or left out if you did not ask")
        for j, old in enumerate(c.get("history") or []):
            if not isinstance(old, dict) or old.get("verdict") not in LEAKAGE_VERDICTS or not all(
                text(old.get(k)) for k in ["reason", "replaced_because"]
            ):
                problems.append(f"{label}, history entry {j + 1}, needs `verdict`, `reason` and "
                                "`replaced_because`")
    review = leak.get("review")
    if review is not None:
        if not isinstance(review, dict) or review.get("done") is not True:
            problems.append("`leakage.review` must be null, or an object with `done: true`")
        else:
            if not text(review.get("summary")):
                problems.append("`leakage.review.summary` must be a sentence")
            for j, d in enumerate(review.get("disagreed") or []):
                if not isinstance(d, dict) or not all(
                    text(d.get(k)) for k in ["column", "mine", "reviewer", "user_decision"]
                ):
                    problems.append(f"leakage disagreement {j + 1} needs `column`, `mine`, `reviewer` "
                                    "and `user_decision`")
    return problems


def render(report: dict) -> str:
    dataset = report.get("dataset") or {}
    out = [
        f"# Analysis report — {report.get('run_id', '?')}",
        "",
        f"- **Dataset:** {dataset.get('file', '?')} (fingerprint `{str(dataset.get('sha256', ''))[:16]}…`)",
        f"- **Status:** {report.get('status', '?')}",
        f"- **Started:** {report.get('created_utc', '?')} · **Last updated:** {report.get('updated_utc', '?')}",
        "",
        "## Objective",
        "",
    ]
    objective = report.get("objective")
    if isinstance(objective, dict):
        for key, value in objective.items():
            out.append(f"- **{key.replace('_', ' ').capitalize()}:** {value}")
    else:
        out.append("_Not set yet._")

    out += ["", "## Findings", ""]
    findings = report.get("findings") or []
    out += [f"- {f.get('finding')} — _{f.get('evidence')}_" for f in findings if isinstance(f, dict)] or ["_None yet._"]

    out += ["", "## Flagged values", ""]
    flagged = report.get("flagged_values") or []
    for f in flagged:
        if not isinstance(f, dict):
            continue
        pairs = ", ".join(f"{r} ({v})" for r, v in zip(f.get("rows") or [], f.get("values") or []))
        line = f"- **{f.get('column')}**, rows {pairs}: {f.get('verdict')} — {f.get('reason')}"
        if f.get("user_answer"):
            line += f" · _User: {f['user_answer']}_"
        out.append(line)
    if not flagged:
        out.append("_None._")

    out += ["", "## Leakage", ""]
    leak = report.get("leakage")
    if isinstance(leak, dict):
        out.append(f"- **Moment of prediction:** {leak.get('moment_of_prediction')}")
        for c in leak.get("columns") or []:
            if not isinstance(c, dict):
                continue
            line = f"- **{c.get('column')}**: {c.get('verdict')} — {c.get('reason')}"
            if c.get("user_answer"):
                line += f" · _User: {c['user_answer']}_"
            for old in c.get("history") or []:
                if isinstance(old, dict):
                    line += f" · was ~~{old.get('verdict')}~~ ({old.get('replaced_because')})"
            out.append(line)
        review = leak.get("review")
        if isinstance(review, dict):
            out += ["", f"Independent review: {review.get('summary')}"]
            for d in review.get("disagreed") or []:
                if isinstance(d, dict):
                    out.append(f"- **{d.get('column')}**: mine {d.get('mine')}, reviewer {d.get('reviewer')} "
                               f"→ user: {d.get('user_decision')}")
            if text(review.get("user_answer")):
                out.append(f"\nUser's answer to the leakage check: _{review['user_answer']}_")
        else:
            out += ["", "_Independent review not done yet._"]
    else:
        out.append("_Not checked yet._")

    out += ["", "## Decisions", ""]
    decisions = report.get("decisions") or []
    if not decisions:
        out.append("_None yet._")
    for d in decisions:
        if not isinstance(d, dict):
            continue
        out += [f"### {d.get('topic', '?')}", "", f"**{d.get('decision')}** — {d.get('reason')}", ""]
        history = d.get("history") or []
        if history:
            out.append("Earlier versions:")
            for old in history:
                if isinstance(old, dict):
                    out.append(
                        f"- ~~{old.get('decision')}~~ ({old.get('reason')}) — replaced because "
                        f"{old.get('replaced_because')}"
                    )
            out.append("")

    out += ["## Checks", ""]
    checks = report.get("checks") or []
    out += [
        f"- **{c.get('check')}:** {c.get('result')}" + (f" — {c['details']}" if c.get("details") else "")
        for c in checks
        if isinstance(c, dict)
    ] or ["_None yet._"]

    out += ["", "## Results", ""]
    results = report.get("results") or []
    if results:
        keys = sorted({k for r in results if isinstance(r, dict) for k in r})
        keys = ["model"] + [k for k in keys if k != "model"]
        out += ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
        out += ["| " + " | ".join(str(r.get(k, "")) for k in keys) + " |" for r in results if isinstance(r, dict)]
    else:
        out.append("_None yet._")

    out += ["", "## Open doubts", ""]
    out += [f"- {d}" for d in (report.get("open_doubts") or [])] or ["_None._"]
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Check report.json and write report.md.")
    parser.add_argument("--report", required=True, help="path to report.json")
    args = parser.parse_args()

    path = Path(args.report)
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(json.dumps({"ok": False, "error": f"no such file: {path}"}, indent=2))
        return 1
    except json.JSONDecodeError as exc:
        print(json.dumps({"ok": False, "error": f"report.json is not valid JSON: {exc}"}, indent=2))
        return 1

    problems = validate(report)
    md_path = path.with_suffix(".md")
    md_path.write_text(render(report), encoding="utf-8")
    print(json.dumps({"ok": not problems, "problems": problems, "markdown": str(md_path)}, indent=2))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
