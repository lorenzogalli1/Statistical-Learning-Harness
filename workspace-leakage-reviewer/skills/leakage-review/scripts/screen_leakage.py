#!/usr/bin/env python3
"""Leakage screen: numbers that point at columns which may leak the outcome. No verdict.

A column leaks when it is the outcome in disguise, or holds information known only after
the moment of prediction. Whether a column is available at prediction time
is domain knowledge: no number decides it. This script only ranks the columns by the
patterns leaks typically leave, so the judgement starts from evidence:

- alone      how well the column alone predicts the outcome, out of fold (a depth-3 tree on
             the one column, 5 folds; text columns target-encoded out of fold): ROC-AUC for
             two classes, one-vs-rest macro ROC-AUC for several, R² for numbers; and, for
             numeric columns, the rank statistic with no fitting (AUC, or |Spearman|)
- pure_value_share   share of rows holding a frequent value (at least 1 % of rows) that
             occurs with one class only (e.g. "0 for every row of class no")
- non_overlap_share  numeric columns, two classes: share of rows outside the range where
             both classes have values
- missing    the outcome among rows where the column is empty and where it is filled
- later_than_time    date columns: share of rows whose date is after the time column's

Rows: with --splits, only the rows the folds use (no test set, no dropped or left-out
rows); without it, every row of the file (said in the output).

Features: with --features-dir, the run's own features (features.py + features.json in that
folder, from the feature-engineering stage) are built on the same rows, from every column
but the outcome, and screened like any column (marked "feature": true).

Prints one JSON object (and writes it to --out when given).

Usage:
    python3 screen_leakage.py --data FILE --outcome COL [--task T] [--time-column COL]
                              [--splits splits.json] [--features-dir DIR]
                              [--exclude COL ...] [--out FILE]
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

TASKS = {"binary_classification", "multiclass_classification", "ordinal_classification",
         "regression", "count_regression", "forecasting"}
FOLDS = 5
FREQUENT = 0.01          # a value held by at least 1 % of the rows counts as frequent
SEED = 0


def load(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"cannot read {suffix} files")


def as_dates(s: pd.Series):
    """The column as dates when at least 90 % of its filled values parse as dates."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if pd.api.types.is_numeric_dtype(s):
        return None
    filled = s.dropna().astype(str)
    if filled.empty:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(s, errors="coerce")
    return parsed if parsed.notna().sum() >= 0.9 * len(filled) else None


def infer_task(y: pd.Series) -> str:
    levels = y.dropna().nunique()
    if levels == 2:
        return "binary_classification"
    if pd.api.types.is_numeric_dtype(y) and levels > 20:
        return "regression"
    return "multiclass_classification"


def used_rows(splits: dict, n: int) -> list:
    """The rows the folds use: everything but the test set and the dropped or left-out rows."""
    out = set(range(n))
    out -= set((splits.get("holdout") or {}).get("indices") or [])
    out -= {int(d["row"]) for d in splits.get("dropped_rows") or [] if isinstance(d, dict) and "row" in d}
    dropped = splits.get("dropped_rows")
    if isinstance(dropped, dict):
        out -= set(dropped.get("rows") or [])
    out -= set((splits.get("excluded_rows") or {}).get("rows") or [])
    return sorted(out)


def oof_target_encode(x: pd.Series, y: np.ndarray, classes: int) -> np.ndarray:
    """Each row gets its category's outcome mean (or class shares) computed on the other
    folds only, so a column unique per row (an identifier) earns nothing."""
    from sklearn.model_selection import KFold

    x = x.astype(str).to_numpy()
    width = max(classes, 1)
    out = np.zeros((len(x), width))
    prior = (np.eye(classes)[y].mean(axis=0) if classes else np.array([y.mean()]))
    for tr, te in KFold(FOLDS, shuffle=True, random_state=SEED).split(x):
        frame = pd.DataFrame(np.eye(classes)[y[tr]] if classes else y[tr].reshape(-1, 1))
        frame["key"] = x[tr]
        means = frame.groupby("key").mean()
        enc = means.reindex(x[te]).to_numpy()
        enc[np.isnan(enc).any(axis=1)] = prior
        out[te] = enc
    return out


def alone(x: pd.Series, y: np.ndarray, task: str, classes: int) -> dict:
    """How well this one column predicts the outcome, out of fold."""
    from sklearn.metrics import r2_score, roc_auc_score
    from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    out = {}
    numeric = pd.api.types.is_numeric_dtype(x)
    if numeric:
        X = x.to_numpy(dtype=float).reshape(-1, 1)
        if classes == 2:
            auc = roc_auc_score(y, X[:, 0])
            out["rank_auc"] = round(float(max(auc, 1 - auc)), 4)
        elif not classes:
            out["abs_spearman"] = round(float(abs(pd.Series(X[:, 0]).corr(pd.Series(y), method="spearman"))), 4)
    else:
        X = oof_target_encode(x, y, classes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if classes:
            cv = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
            if np.bincount(y).min() < FOLDS:
                cv = KFold(FOLDS, shuffle=True, random_state=SEED)
            P = cross_val_predict(DecisionTreeClassifier(max_depth=3, random_state=SEED), X, y, cv=cv,
                                  method="predict_proba")
            if classes == 2:
                out["tree_auc"] = round(float(roc_auc_score(y, P[:, 1])), 4)
            else:
                out["tree_auc_ovr_macro"] = round(float(roc_auc_score(y, P, multi_class="ovr",
                                                                      average="macro")), 4)
        else:
            pred = cross_val_predict(DecisionTreeRegressor(max_depth=3, random_state=SEED), X, y,
                                     cv=KFold(FOLDS, shuffle=True, random_state=SEED))
            out["tree_r2"] = round(float(r2_score(y, pred)), 4)
    return out


def strength(a: dict) -> float:
    """One number to rank the columns by: 0 = no signal, 1 = the outcome itself."""
    s = [2 * (v - 0.5) for k, v in a.items() if "auc" in k]
    s += [v for k, v in a.items() if k in {"tree_r2", "abs_spearman"}]
    return round(max([0.0] + s), 4)


def pure_value_share(x: pd.Series, y: np.ndarray) -> float:
    counts = x.value_counts(dropna=True)
    frequent = counts[counts >= FREQUENT * len(x)].index
    rows = 0
    for v in frequent:
        mask = (x == v).to_numpy()
        if len(np.unique(y[mask])) == 1:
            rows += int(mask.sum())
    return round(rows / len(x), 4) if len(x) else 0.0


def non_overlap_share(x: pd.Series, y: np.ndarray) -> float:
    v = x.to_numpy(dtype=float)
    a, b = v[y == 0], v[y == 1]
    lo, hi = max(a.min(), b.min()), min(a.max(), b.max())
    if lo > hi:
        return 1.0
    return round(float(np.mean((v < lo) | (v > hi))), 4)


def missing_pattern(missing: np.ndarray, y_all: pd.Series, classes: list) -> dict:
    out = {"n_empty": int(missing.sum())}
    if not missing.any() or missing.all():
        return out
    if classes:
        for name, mask in [("share_of_each_class_where_empty", missing), ("share_of_each_class_where_filled", ~missing)]:
            shares = y_all[mask].value_counts(normalize=True)
            out[name] = {str(c): round(float(shares.get(c, 0.0)), 4) for c in classes}
    else:
        out["outcome_mean_where_empty"] = round(float(y_all[missing].mean()), 4)
        out["outcome_mean_where_filled"] = round(float(y_all[~missing].mean()), 4)
    return out


def add_features(d: pd.DataFrame, outcome: str, folder: Path):
    """The table with the run's own features added (built without the outcome). Returns the
    table and the names of the features."""
    import importlib.util
    listing = json.loads((folder / "features.json").read_text(encoding="utf-8"))
    names = [f["name"] for f in listing.get("features") or [] if isinstance(f, dict) and f.get("name")]
    if not names:
        return d, []
    spec = importlib.util.spec_from_file_location("run_features", folder / "features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    X = d.drop(columns=[outcome])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if isinstance(getattr(mod, "Features", None), type):
            built = mod.Features().fit(X.copy()).transform(X.copy())
        else:
            built = mod.build(X.copy())
    out = d.copy()
    for name in names:
        if name in built.columns:
            out[name] = built[name].to_numpy()
    return out, [n for n in names if n in out.columns]


def screen(df, outcome, task, time_column, rows, exclude, rows_note, features=()):
    d = df.iloc[rows].reset_index(drop=True)
    y_raw = d[outcome]
    keep = y_raw.notna().to_numpy()
    classification = "classification" in task
    classes = sorted(y_raw.dropna().unique().tolist(), key=str) if classification else []
    time = as_dates(d[time_column]) if time_column else None

    columns = []
    for col in d.columns:
        if col == outcome or col in exclude:
            continue
        x_all = d[col]
        entry = {"column": col}
        if col in features:
            entry["feature"] = True
        dates = as_dates(x_all)
        if col == time_column:
            entry["role"] = "time column"
        if dates is not None:
            entry["kind"] = "date"
            if time is not None and col != time_column:
                both = dates.notna() & time.notna()
                entry["later_than_time_share"] = round(float((dates[both] > time[both]).mean()), 4) if both.any() else None
            x_all = dates.map(lambda t: t.toordinal() if pd.notna(t) else np.nan).astype(float)
        else:
            entry["kind"] = "number" if pd.api.types.is_numeric_dtype(x_all) else "text"
        entry["n_distinct"] = int(x_all.nunique(dropna=True))
        missing = x_all.isna().to_numpy()
        entry["missing"] = missing_pattern(missing, y_raw, classes)

        ok = keep & ~missing
        x, yv = x_all[ok].reset_index(drop=True), y_raw[ok]
        if classification:
            y = pd.Categorical(yv, categories=classes).codes.astype(int)
        else:
            y = yv.to_numpy(dtype=float)
        if len(x) < 2 * FOLDS or x.nunique() < 2 or (classification and len(np.unique(y)) < 2):
            entry["alone"] = {"note": "too few filled rows or values to score"}
            entry["strength"] = 0.0
        else:
            entry["alone"] = alone(x, y, task, len(classes) if classification else 0)
            entry["strength"] = strength(entry["alone"])
            if classification:
                entry["pure_value_share"] = pure_value_share(x, y)
                if len(classes) == 2 and pd.api.types.is_numeric_dtype(x):
                    entry["non_overlap_share"] = non_overlap_share(x, y)
        columns.append(entry)

    columns.sort(key=lambda e: (e["strength"], e.get("pure_value_share", 0)), reverse=True)
    return {
        "ok": True,
        "outcome": outcome,
        "task": task,
        "rows_used": len(rows),
        "rows_note": rows_note,
        "time_column": time_column,
        "ranking": [e["column"] for e in columns],
        "features": list(features),
        "columns": columns,
        "note": ("numbers only, no verdict: whether a column is available at the moment of "
                 "prediction is a judgement; strength 0 = no signal alone, 1 = as good as the "
                 "outcome itself; with a rare class, a frequent value can be held by one class "
                 "only by chance, so pure_value_share is not zero for a column with no signal"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Rank columns by the patterns leaks leave. No verdict.")
    ap.add_argument("--data", required=True)
    ap.add_argument("--outcome", required=True)
    ap.add_argument("--task", choices=sorted(TASKS))
    ap.add_argument("--time-column")
    ap.add_argument("--splits", help="splits.json: use only the rows the folds use")
    ap.add_argument("--features-dir", help="folder with features.py + features.json: screen the run's "
                    "own features too")
    ap.add_argument("--exclude", nargs="*", default=[], help="columns to leave out of the screen")
    ap.add_argument("--out", help="also write the JSON here")
    args = ap.parse_args()

    try:
        df = load(Path(args.data))
        if args.outcome not in df.columns:
            raise ValueError(f"no column {args.outcome!r}; columns: {list(df.columns)}")
        if args.time_column and args.time_column not in df.columns:
            raise ValueError(f"no column {args.time_column!r}")
        task = args.task or infer_task(df[args.outcome])
        if args.splits:
            splits = json.loads(Path(args.splits).read_text(encoding="utf-8"))
            rows = used_rows(splits, len(df))
            note = "the rows the folds use: no test set, no dropped or left-out rows"
        else:
            rows = list(range(len(df)))
            note = "every row of the file (no splits given)"
        features = []
        if args.features_dir:
            d, features = add_features(df.iloc[rows].reset_index(drop=True), args.outcome,
                                       Path(args.features_dir))
            df, rows = d, list(range(len(d)))
        result = screen(df, args.outcome, task, args.time_column, rows, set(args.exclude), note,
                        features)
        if args.task is None:
            result["task_note"] = "task inferred from the outcome's values"
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        return 1
    text = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
