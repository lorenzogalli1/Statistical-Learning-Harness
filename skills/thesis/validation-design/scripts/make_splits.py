#!/usr/bin/env python3
"""Builds the actual row splits from a validated validation design.

This is the half of the stage the harness owns. Choosing time-ordered folds over
shuffled ones is a judgement and belongs to the agent; constructing those folds without leaking
a row across the boundary is protocol, and protocol is mechanical.

It refuses to run on a design that fails `check_design.py`, so there is no path to a
set of folds except through a design that was written down first. The splits it writes
carry the SHA-256 of that design (and of the scope contract) and the time they were made, which is what lets a
later stage prove the design was committed before anything was fitted, and not edited
afterwards to match the results.

Row indices are positions in the file as read, counting from 0, whatever sorting was
needed internally to respect time order.

Rows the user agreed to drop as impossible (`dropped_rows` in the design) are left out of
every fold and the holdout. Each stated value is checked against the file first, so a
wrong row number cannot drop the wrong row. Rows with an empty cell, and exact copies of
an earlier row, are left out too (`excluded_rows`). The file itself is never changed.

Prints one JSON object of splits, to stdout or to --out. Reads only; never modifies the
dataset. No network.

Usage:
    python3 make_splits.py --data DATA --design DESIGN.json --scan SCAN.json \
        [--scope SCOPE.json] [--out splits.json]
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from check_design import (
    STRATIFIED,
    TIME_AWARE,
    append_log,
    dropped_entries,
    norm,
    read_json,
    run_checks,
)


def load_table(path: Path) -> pd.DataFrame:
    """Read whatever tabular format was handed over, without inferring an index."""
    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(path)
    if suffix in {".tsv", ".tab"}:
        return pd.read_csv(path, sep="\t")
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"unsupported file type: {suffix}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_ints(values) -> list:
    return [int(i) for i in values]


class Refused(Exception):
    """A refusal found only once the data is read, with a code for the log."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


# ------------------------------------------------------------------- ordering


def time_order(df: pd.DataFrame, time_column: str) -> np.ndarray:
    """Original row positions, sorted oldest first.

    Sorted with a stable kind so rows sharing a timestamp keep their file order rather
    than being shuffled by the sort — otherwise two runs of the same design could put
    a tied row on different sides of a fold boundary.
    """
    parsed = pd.to_datetime(df[time_column], errors="coerce")
    if parsed.isna().all():
        parsed = pd.to_numeric(df[time_column], errors="coerce")
    if parsed.isna().any():
        raise Refused(
            "time_column_unusable",
            f"{time_column!r} has {int(parsed.isna().sum())} values that are neither a "
            "date nor a number; a split cannot be ordered on it"
        )
    return np.argsort(parsed.to_numpy(), kind="stable")


# --------------------------------------------------------------- dropped rows


def same_value(actual, stated) -> bool:
    """Whether the value in the file is the one the design says is there.

    Numbers are compared with a small tolerance, because the scan lists values rounded to
    six decimals; anything else is compared as text.
    """
    try:
        a, s = float(actual), float(stated)
    except (TypeError, ValueError):
        return str(actual).strip() == str(stated).strip()
    if np.isnan(a) or np.isnan(s):
        return False
    return bool(np.isclose(a, s, rtol=1e-6, atol=1e-6))


def rows_to_drop(df: pd.DataFrame, design) -> np.ndarray:
    """The rows to leave out, after checking each stated value against the file."""
    rows = set()
    for entry in dropped_entries(design):
        row, column, stated = entry["row"], entry["column"], entry["value"]
        if column not in df.columns:
            raise Refused(
                "dropped_row_not_in_data",
                f"dropped row {row}: column {column!r} is not in the dataset",
            )
        if not 0 <= row < len(df):
            raise Refused("dropped_row_not_in_data", f"dropped row {row} does not exist")
        actual = df[column].iloc[row]
        # A plain Python value, so the message reads 158.8 rather than np.float64(158.8).
        actual = actual.item() if hasattr(actual, "item") else actual
        if not same_value(actual, stated):
            raise Refused(
                "dropped_value_mismatch",
                f"dropped row {row}: the design says {column!r} is {stated!r} there, but "
                f"the file holds {actual!r}. Check the row number against the scan; nothing "
                "was dropped and no splits were built"
            )
        rows.add(row)
    return np.array(sorted(rows), dtype=int)


def rows_to_exclude(df: pd.DataFrame, dropped: np.ndarray):
    """Rows left out without asking: an empty cell anywhere (complete rows only; a missing
    outcome can be neither fitted nor scored), and exact copies of an earlier row (a copy on
    both sides of a fold is scored on a row the model was trained on). The first copy stays."""
    kept = df.drop(index=df.index[dropped])
    incomplete = kept.index[kept.isna().any(axis=1)]
    complete = kept.drop(index=incomplete)
    duplicates = complete.index[complete.duplicated(keep="first")]
    position = {label: i for i, label in enumerate(df.index)}
    return (np.array(sorted(position[r] for r in incomplete), dtype=int),
            np.array(sorted(position[r] for r in duplicates), dtype=int))


# -------------------------------------------------------------------- holdout


def carve_holdout(design, order, y, rng):
    """Split off the set that is scored once, at the end, and never tuned on.

    Returns (holdout positions, remaining positions). Remaining keeps time order when
    the data is ordered.
    """
    holdout = design.get("holdout") or {}
    if holdout.get("exists") is not True:
        return np.array([], dtype=int), order

    frac = float(holdout["fraction"])
    strategy = norm(holdout.get("strategy"))
    n_hold = max(1, int(round(len(order) * frac)))

    if strategy == "final_block":
        # The last rows in time. Anything else leaves later rows in training and the
        # estimate stops being about the future.
        return order[-n_hold:], order[:-n_hold]

    if strategy == "stratified":
        from sklearn.model_selection import StratifiedShuffleSplit

        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=frac, random_state=design["random_seed"]
        )
        train_idx, test_idx = next(splitter.split(order.reshape(-1, 1), y[order]))
        return order[test_idx], order[train_idx]

    shuffled = order.copy()
    rng.shuffle(shuffled)
    return shuffled[:n_hold], shuffled[n_hold:]


# ---------------------------------------------------------------------- folds


def build_folds(design, remaining, y, notes):
    """Fold indices for the committed scheme, over the rows the holdout left behind."""
    from sklearn.model_selection import (
        KFold,
        RepeatedKFold,
        RepeatedStratifiedKFold,
        StratifiedKFold,
        TimeSeriesSplit,
    )

    scheme = norm(design["scheme"])
    k = design.get("folds")
    repeats = design.get("repeats") or 1
    seed = design["random_seed"]
    x = remaining.reshape(-1, 1)

    if scheme == "holdout_only":
        return []

    if scheme in TIME_AWARE:
        # `remaining` is already oldest-first, so a positional split is a time split.
        kwargs = {"n_splits": k}
        if scheme == "rolling_origin":
            # A fixed-length training window that slides forward, rather than one that
            # grows. Sized so every fold has the same amount of history.
            window = max(1, len(remaining) // (k + 1))
            kwargs["max_train_size"] = window
            notes.append(
                f"rolling_origin: training window fixed at {window} rows; "
                "expanding_window is the same split with a growing window"
            )
        splitter = TimeSeriesSplit(**kwargs)
        pairs = splitter.split(x)

    elif scheme == "stratified_kfold":
        pairs = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(
            x, y[remaining]
        )

    elif scheme == "repeated_stratified_kfold":
        pairs = RepeatedStratifiedKFold(
            n_splits=k, n_repeats=repeats, random_state=seed
        ).split(x, y[remaining])

    elif scheme == "repeated_kfold":
        pairs = RepeatedKFold(n_splits=k, n_repeats=repeats, random_state=seed).split(x)

    else:  # kfold
        pairs = KFold(n_splits=k, shuffle=True, random_state=seed).split(x)

    folds = []
    for i, (train_idx, test_idx) in enumerate(pairs):
        folds.append(
            {
                "fold": i % k + 1 if k else i + 1,
                "repeat": i // k + 1 if k else 1,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "train": as_ints(remaining[train_idx]),
                "test": as_ints(remaining[test_idx]),
            }
        )
    return folds


# ------------------------------------------------------------------ integrity


def verify(folds, holdout, dropped, notes):
    """The splits are checked after construction, not assumed correct.

    Three properties matter and all are cheap to confirm: no row is in the training and
    test side of the same fold, no fold ever sees the holdout, and no dropped row appears
    anywhere.
    """
    held, gone = set(holdout), set(int(r) for r in dropped)
    if held & gone:
        raise AssertionError(f"the holdout contains {len(held & gone)} dropped rows")
    for fold in folds:
        if (set(fold["train"]) | set(fold["test"])) & gone:
            raise AssertionError(f"fold {fold['fold']} contains dropped rows")
        train, test = set(fold["train"]), set(fold["test"])
        overlap = train & test
        if overlap:
            raise AssertionError(
                f"fold {fold['fold']} has {len(overlap)} rows in both train and test"
            )
        leaked = (train | test) & held
        if leaked:
            raise AssertionError(
                f"fold {fold['fold']} contains {len(leaked)} holdout rows"
            )
    if folds:
        covered = set().union(*(set(f["test"]) for f in folds))
        notes.append(f"{len(covered)} distinct rows appear in at least one test fold")


# ------------------------------------------------------------------------ main


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build row splits from a validated validation design.",
    )
    parser.add_argument("--data", required=True, help="path to the dataset")
    parser.add_argument("--design", required=True, help="validation design JSON")
    parser.add_argument("--scan", required=True, help="scan_columns.py output JSON")
    parser.add_argument("--scope", help="scope-check contract JSON")
    parser.add_argument("--out", help="write here instead of stdout")
    args = parser.parse_args()

    design_path, data_path = Path(args.design), Path(args.data)
    design = read_json(design_path, "design")
    scan = read_json(Path(args.scan), "scan")
    scope = read_json(Path(args.scope), "scope") if args.scope else None

    # The gate. Same checks as check_design.py, so a failing design cannot reach folds
    # by calling this script directly.
    v = run_checks(design, scan, scope)

    if not v.passed:
        append_log(design_path, design, scan, scope, v, "make_splits")
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "the design did not pass check_design.py; no splits were built",
                    "failures": v.failures,
                },
                indent=2,
            )
        )
        return 1

    # Some refusals can only be found once the data is read. The log line is written
    # after them, so a refused build is never logged as a pass.
    def refuse(code: str, message: str) -> int:
        v.fail(code, message)
        append_log(design_path, design, scan, scope, v, "make_splits")
        print(json.dumps({"ok": False, "error": message, "failures": v.failures}, indent=2))
        return 1

    try:
        df = load_table(data_path)
    except (OSError, ValueError) as exc:
        return refuse("data_unreadable", f"the dataset could not be read: {exc}")
    n_rows = len(df)

    notes = []
    rng = np.random.default_rng(design["random_seed"])

    time_column = design.get("time_column")
    try:
        order = (
            time_order(df, time_column)
            if time_column and norm(design["scheme"]) in TIME_AWARE
            else np.arange(n_rows)
        )
    except Refused as exc:
        return refuse(exc.code, str(exc))
    if time_column and norm(design["scheme"]) not in TIME_AWARE:
        notes.append(
            f"{time_column!r} is recorded as the time column but the scheme is not "
            "time-aware; rows were not reordered"
        )

    outcome = (scope or {}).get("outcome_column") or (scan.get("target") or {}).get("column")
    needs_y = norm(design["scheme"]) in STRATIFIED or norm(
        (design.get("holdout") or {}).get("strategy")
    ) == "stratified"
    if needs_y and (not outcome or outcome not in df.columns):
        return refuse(
            "stratify_no_outcome",
            "a stratified split needs the outcome column, and it was not found; pass "
            "--scope, or rerun the scan with --target",
        )
    y = df[outcome].to_numpy() if outcome and outcome in df.columns else None

    try:
        dropped = rows_to_drop(df, design)
        if len(dropped):
            # Filtering keeps the order, so time-ordered data stays time-ordered.
            order = order[~np.isin(order, dropped)]
            notes.append(f"{len(dropped)} rows dropped as impossible, by the user's agreement")
        incomplete, duplicates = rows_to_exclude(df, dropped)
        excluded = np.union1d(incomplete, duplicates).astype(int)
        if len(excluded):
            order = order[~np.isin(order, excluded)]
        if len(incomplete):
            notes.append(f"{len(incomplete)} rows left out: an empty cell (complete rows only)")
        if len(duplicates):
            notes.append(f"{len(duplicates)} rows left out: exact copies of an earlier row")
        holdout_idx, remaining = carve_holdout(design, order, y, rng)
        folds = build_folds(design, remaining, y, notes)
        verify(folds, holdout_idx, np.union1d(dropped, excluded), notes)
    except Refused as exc:
        return refuse(exc.code, str(exc))
    except ValueError as exc:
        return refuse("folds_not_buildable", str(exc))
    except AssertionError as exc:
        return refuse("split_integrity", str(exc))

    append_log(design_path, design, scan, scope, v, "make_splits")

    result = {
        "ok": True,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "design": {
            "path": str(design_path),
            "sha256": sha256(design_path),
            "scheme": design["scheme"],
            "primary_metric": design["primary_metric"],
            "random_seed": design["random_seed"],
        },
        # The scope contract is committed like the design: the model stage refuses one
        # changed after the folds (a flipped positive class, a reordered scale).
        "scope": {"path": str(Path(args.scope)), "sha256": sha256(Path(args.scope))}
        if args.scope else None,
        "dataset": {
            "path": str(data_path),
            "sha256": sha256(data_path),
            "n_rows": n_rows,
            "n_used": n_rows - len(dropped) - len(excluded),
        },
        "outcome_column": outcome,
        "dropped_rows": {
            "n": int(len(dropped)),
            "rows": as_ints(dropped),
            "entries": dropped_entries(design),
        },
        "excluded_rows": {
            "n": int(len(excluded)),
            "rows": as_ints(excluded),
            "incomplete": as_ints(incomplete),
            "duplicates": as_ints(duplicates),
        },
        "holdout": {
            "exists": bool(len(holdout_idx)),
            "strategy": (design.get("holdout") or {}).get("strategy"),
            "n": int(len(holdout_idx)),
            "indices": as_ints(holdout_idx),
        },
        "n_folds": len(folds),
        "folds": folds,
        "notes": notes,
        "contract": (
            "Fit only on each fold's `train`. Score only on its `test`. Fit every "
            "preprocessing step — imputation, scaling, encoding, feature selection, "
            "resampling — inside the fold, on `train` alone. The holdout is scored "
            "once, at the end, after the model is final. Rows in `dropped_rows` and "
            "`excluded_rows` are in no fold and not in the holdout: never use them."
        ),
    }

    payload = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
        print(
            json.dumps(
                {
                    "ok": True,
                    "written": args.out,
                    "n_folds": len(folds),
                    "n_holdout": int(len(holdout_idx)),
                    "n_dropped": int(len(dropped)),
                    "n_incomplete": int(len(incomplete)),
                    "n_duplicates": int(len(duplicates)),
                    "notes": notes,
                },
                indent=2,
            )
        )
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
