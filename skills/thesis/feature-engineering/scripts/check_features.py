#!/usr/bin/env python3
"""Checks the run's own features (feature-engineering stage), before the leakage check.

Staty writes two files in the run folder:

  features.py     build(table) -> the table with the new columns, row by row; or a class
                  Features with fit(table) / transform(table) for a feature learned from
                  the rows (fitted on the training part of every fold inside the pipeline)
  features.json   {"features": [{"name", "built_from", "reason"}]}, or
                  {"features": [], "none_reason": "..."} when no feature is added

The code receives the predictors only: the outcome column is never passed to it, so a
feature cannot be computed from the outcome. This script runs it on the rows the folds use
(never the test set, the dropped or left-out rows) and refuses:

  bad_features_json         the list is missing or malformed
  no_none_reason            no feature, and no sentence saying why
  bad_feature               a name, `built_from` or `reason` missing
  feature_name_taken        a feature named like an existing column, or twice
  feature_from_outcome      the outcome listed in `built_from`
  unknown_column            `built_from` names a column the data does not have
  no_features_file          features listed, features.py missing
  features_reads_files      features.py opens files or folders (it must use the table only)
  features_failed           the code raises, or does not return the table
  inputs_changed            the code changed, removed or reordered an existing column
  feature_not_listed        a new column not in features.json
  listed_feature_not_built  a listed feature the code does not build
  feature_undefined         empty or infinite on a row whose inputs are all present (a value
                            would be left for the imputer to invent)
  feature_uses_unlisted_column  the feature changes when the columns outside `built_from`
                            are shuffled
  features_frozen           the leakage check has already handed the features over

On success it writes features_check.json (with the SHA-256 of both files, which the model
stage and the archivist compare); every attempt is logged in check_log.jsonl.

Usage:
    python3 check_features.py --run /io/<run-id>
"""

import argparse
import json
import re
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_SKILLS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_SKILLS / "regression" / "scripts"))
import modelling as m  # noqa: E402  (also puts validation-design's scripts on the path)
from make_splits import load_table, sha256  # noqa: E402

READS_FILES = re.compile(r"\bopen\s*\(|read_(csv|parquet|excel|json|table|pickle|feather|sql)\b|"
                         r"/workspace|/io\b|/data\b|/review\b|\bos\.|\bsubprocess\b|\bPath\s*\(|"
                         r"\bglob\b|\bshutil\b|\bjoblib\b|\bpickle\b|\burllib\b|\brequests\b|\bsocket\b")
SEED = 0


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def used_rows(splits, n):
    out = set(range(n))
    out -= set((splits.get("holdout") or {}).get("indices") or [])
    out -= set((splits.get("dropped_rows") or {}).get("rows") or [])
    out -= set((splits.get("excluded_rows") or {}).get("rows") or [])
    return sorted(out)


def build(run_dir, table):
    """The features the harness step would build (fit and transform on the same rows)."""
    step = m.Features(run_dir=str(run_dir))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return step.fit(table).transform(table)


def same(a: pd.Series, b: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        x, y = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
        return bool(np.allclose(x, y, equal_nan=True, rtol=1e-9, atol=1e-12))
    return bool(a.astype(str).reset_index(drop=True).equals(b.astype(str).reset_index(drop=True)))


def check(run_dir: Path):
    failures = []

    def fail(code, message):
        failures.append({"code": code, "message": message})

    if (run_dir / m.HANDOVER).exists():
        fail("features_frozen", "the leakage check has already handed the features over; they "
             "never change after that")
        return failures, [], None
    try:
        listing = json.loads((run_dir / m.FEATURES_LIST).read_text(encoding="utf-8"))
        feats = listing.get("features")
        if not isinstance(feats, list):
            raise ValueError
    except (OSError, ValueError, AttributeError):
        fail("bad_features_json", f"{m.FEATURES_LIST} must hold {{\"features\": [...]}}: one entry "
             "per feature, or an empty list with `none_reason`")
        return failures, [], None
    splits = json.loads((run_dir / "splits.json").read_text(encoding="utf-8"))
    outcome = splits["outcome_column"]
    df = load_table(Path(splits["dataset"]["path"]))
    columns = [c for c in df.columns if c != outcome]

    if not feats:
        reason = listing.get("none_reason")
        if not isinstance(reason, str) or len(reason.strip()) < 15:
            fail("no_none_reason", "no feature added: say in `none_reason`, in one sentence, why "
                 "your knowledge of the data suggests none")
        return failures, [], df
    names = []
    for i, f in enumerate(feats):
        if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not f["name"].strip():
            fail("bad_feature", f"feature {i + 1}: needs a `name`")
            continue
        name = f["name"]
        if name in df.columns or name in names:
            fail("feature_name_taken", f"{name!r}: already a column of the data, or listed twice")
        names.append(name)
        inputs = f.get("built_from")
        if not isinstance(inputs, list) or not inputs or not all(isinstance(c, str) for c in inputs):
            fail("bad_feature", f"{name}: `built_from` must list the columns it is built from")
            inputs = []
        for c in inputs:
            if c == outcome:
                fail("feature_from_outcome", f"{name}: a feature is never built from the outcome")
            elif c not in df.columns:
                fail("unknown_column", f"{name}: {c!r} is not a column of the data")
        if not isinstance(f.get("reason"), str) or len(f["reason"].strip()) < 15:
            fail("bad_feature", f"{name}: `reason` must say in one short sentence why, from what "
                 "the data means, this feature helps")
    code = run_dir / m.FEATURES_CODE
    if not code.exists():
        fail("no_features_file", f"features are listed but {m.FEATURES_CODE} is not in the run folder")
        return failures, names, df
    text = code.read_text(encoding="utf-8")
    hit = READS_FILES.search(text)
    if hit:
        fail("features_reads_files", f"{m.FEATURES_CODE} uses {hit.group(0)!r}: the features are built "
             "from the table the pipeline passes in, never from files")
    if failures:
        return failures, names, df

    rows = used_rows(splits, len(df))
    table = df.iloc[rows][columns].reset_index(drop=True)
    try:
        out = build(run_dir, table)
    except Exception as exc:
        fail("features_failed", f"{type(exc).__name__}: {exc}")
        return failures, names, df
    changed = [c for c in columns if c not in out.columns or not same(out[c], table[c])]
    if changed or list(out.columns[:len(columns)]) != columns:
        fail("inputs_changed", f"the code must return every column unchanged, in the same order, "
             f"and add new ones after them; changed or missing: {changed or 'the order'}")
    new = [c for c in out.columns if c not in columns]
    for c in new:
        if c not in names:
            fail("feature_not_listed", f"the code builds {c!r}, which {m.FEATURES_LIST} does not list")
    for f in feats:
        name = f.get("name")
        if name not in out.columns:
            fail("listed_feature_not_built", f"{name!r} is listed but the code does not build it")
            continue
        inputs = [c for c in f.get("built_from") or [] if c in table.columns]
        present = table[inputs].notna().all(axis=1) if inputs else pd.Series(True, index=table.index)
        col = out[name]
        bad = col.isna()
        if pd.api.types.is_numeric_dtype(col):
            bad = bad | np.isinf(col.astype(float))
        bad = present & bad
        if bad.any():
            fail("feature_undefined", f"{name!r} is empty or infinite on {int(bad.sum())} rows whose "
                 f"inputs are all present (e.g. data rows {[rows[i] for i in bad[bad].index[:5]]}): "
                 "define it from the observed values on every row; never leave a value to be invented")
    # only from the listed columns: shuffle every other column, rebuild, compare
    rng = np.random.default_rng(SEED)
    for f in feats:
        name = f.get("name")
        if name not in out.columns:
            continue
        others = [c for c in columns if c not in (f.get("built_from") or [])]
        if not others:
            continue
        shuffled = table.copy()
        for c in others:
            shuffled[c] = shuffled[c].to_numpy()[rng.permutation(len(shuffled))]
        try:
            again = build(run_dir, shuffled)
        except Exception as exc:
            fail("features_failed", f"with other columns shuffled: {type(exc).__name__}: {exc}")
            break
        if name in again.columns and not same(again[name], out[name]):
            fail("feature_uses_unlisted_column", f"{name!r} changes when the columns outside its "
                 "`built_from` are shuffled: list every column it is built from")
    return failures, names, df


def main() -> int:
    ap = argparse.ArgumentParser(description="Check the run's own features before the leakage check.")
    ap.add_argument("--run", required=True, help="the run folder, /io/<run-id>")
    args = ap.parse_args()
    run_dir = Path(args.run)
    try:
        failures, names, _ = check(run_dir)
    except Exception as exc:
        failures, names = [{"code": "features_failed", "message": f"{type(exc).__name__}: {exc}"}], []
    ok = not failures
    code, listing = run_dir / m.FEATURES_CODE, run_dir / m.FEATURES_LIST
    hashes = {"features_py": sha256(code) if code.exists() else None,
              "features_json": sha256(listing) if listing.exists() else None}
    result = {"ok": ok, "features": names, "failures": failures}
    if ok:
        (run_dir / m.FEATURES_CHECK).write_text(json.dumps(
            {"ok": True, "checked_utc": now(), "features": names, "sha256": hashes}, indent=2),
            encoding="utf-8")
        result["written"] = str(run_dir / m.FEATURES_CHECK)
    elif (run_dir / m.FEATURES_CHECK).exists() and not any(f["code"] == "features_frozen" for f in failures):
        (run_dir / m.FEATURES_CHECK).unlink()  # a passed check of an older version no longer holds
    log = run_dir / "check_log.jsonl"
    try:
        attempt = 1 + (sum(1 for line in log.open(encoding="utf-8") if line.strip()) if log.exists() else 0)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"attempt": attempt, "time_utc": now(), "source": "check_features",
                                     "ok": ok, "features": names, "failures": failures,
                                     "sha256": hashes}) + "\n")
    except OSError:
        pass
    print(json.dumps(result, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
