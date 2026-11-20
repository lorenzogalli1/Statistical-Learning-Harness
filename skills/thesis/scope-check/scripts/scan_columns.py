#!/usr/bin/env python3
"""Deterministic column scan for the scope-check skill.

Reports facts about a tabular dataset and, when a target column is named, the task
type those facts imply. It does not guess intent; whether the user wants
prediction or structure is not recoverable from a dataframe, and this script never
pretends otherwise.

Where the mapping from values to task type is unambiguous (continuous with many
distinct values is regression; exactly two levels is binary classification) it states
the answer. Where it is arguable (ordinal levels, count-like integers,
mid-cardinality integers) it marks the result `ambiguous` and lists the candidates
with the evidence, so the question can be put to the user instead of being guessed at.

Prints one JSON object to stdout, and with --out also writes it to that file. Reads
only, never modifies the dataset. No access to network.

Usage:
    python3 scan_columns.py DATA [--target COLUMN] [--out FILE]
"""

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Thresholds 
THRESHOLDS = {
    # at most this many distinct levels to still be treated as classes
    "multiclass_max_classes": 20,
    # numeric with at least this many distinct values reads as continuous
    "continuous_min_unique": 20,
    # a column missing more than this fraction is disqualified as an outcome
    "high_missing_frac": 0.50,
    # non-numeric with more distinct values than this is free text, not classes
    "free_text_min_unique": 50,
    # p at or above this, or p > n, flags the dataset as wide
    "wide_min_cols": 40,
    # right-skew at or above this makes a non-negative integer column count-like
    "count_min_skew": 1.0,
    # variance/mean above this suggests overdispersion (negative binomial, not Poisson)
    "overdispersion_ratio": 1.5,
    # No imbalance threshold here: the scan reports the class shares, and the verdict
    # "imbalanced or not" is made by the agent and, separately, by check_design.py.
    # Fences for extreme values. Conventions, not laws: they are reported side by side
    # as counts, and whether an extreme value is plausible is for the agent to judge.
    # Interquartile-range fences: beyond 1.5 (and, far out, 3) times the interquartile range past the quartiles
    "iqr_fence": 1.5,
    "iqr_far_fence": 3.0,
    # Modified z-score (median and MAD) above 3.5
    "modified_z_cutoff": 3.5,
    # how many of the highest and of the lowest values to list, with their rows
    "extreme_values_listed": 5,
}
# ID column identifiers
IDENTIFIER_NAME_HINTS = ("id", "key", "index", "uuid", "guid")

# Words in a column name that suggest time order
TEMPORAL_NAME_WORDS = ("date", "datetime", "timestamp", "time", "year", "month", "day")


def name_words(name: str) -> list[str]:
    """Split a column name into lowercase words.

    Handles the usual separators and camelCase: "sale_year", "sale year", "sale-year"
    and "saleYear" all give ["sale", "year"]. 
    """
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(name))
    return [w for w in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if w]


def name_suggests_time(name: str) -> bool:
    """Whether a column name contains a time word ("years" and "days" count too).

    Not when a number comes right before it: "28-day" or "7_days" is a duration, not a
    date, and a false temporal flag would push later stages into time-ordered CV on
    data that has no time structure.
    """
    words = name_words(name)
    for i, word in enumerate(words):
        singular = word[:-1] if word.endswith("s") else word
        if word in TEMPORAL_NAME_WORDS or singular in TEMPORAL_NAME_WORDS:
            if i > 0 and words[i - 1].isdigit():
                continue
            return True
    return False


# Load data


def load_table(path: Path) -> pd.DataFrame:
    """Read a table by file extension, falling back to CSV."""
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix == ".json":
        return pd.read_json(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


# ---------------------------------------------------------------------- per column


def _finite(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def parses_as_datetime(series: pd.Series, sample: int = 200) -> bool:
    """Whether a text column is really dates.

    CSV carries no dtypes, so a date column arrives as strings and would otherwise be
    missed — and the temporal flag decides whether later cross-validation may shuffle,
    so a miss here is a methodological error, not a cosmetic one. Deliberately strict:
    plain numbers are rejected first, and nearly every sampled value must parse.
    """
    # Text can arrive as the old "object" type (pandas 2) or the newer "string" type
    # (the default from pandas 3). Accept both, or a pandas upgrade would silently stop
    # every text date from being recognised.
    is_text = pd.api.types.is_object_dtype(series) or isinstance(
        series.dtype, pd.StringDtype
    )
    if not is_text:
        return False
    non_null = series.dropna()
    if non_null.empty:
        return False
    text = non_null.head(sample).astype(str)
    # "2024" or "13.5" parse as dates but almost never are one.
    if text.str.fullmatch(r"[-+]?\d*\.?\d+").mean() > 0.5:
        return False
    # Try month-first (American, 03/20/2024) and day-first (European, 20/03/2024), and
    # keep whichever reads more values. Month-first alone rejects a European column as
    # soon as a day above 12 appears.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        month_first = pd.to_datetime(text, errors="coerce").notna().mean()
        day_first = pd.to_datetime(text, errors="coerce", dayfirst=True).notna().mean()
    return bool(max(month_first, day_first) >= 0.9)


def extreme_values(series: pd.Series, thresholds: dict) -> dict:
    """Two methods: the interquartile-range fences (quartiles plus or minus a multiple of the IQR) and the modified z-score 
    (median and MAD). The highest and lowest values are listed with their row numbers, 
    because whether a value is plausible or impossible cannot be judged from a count alone.
    """
    # Positional index, so the row numbers match splits.json whatever the file's index.
    numbers = pd.Series(series.to_numpy(dtype="float64", na_value=np.nan))
    numbers = numbers[np.isfinite(numbers)]
    out = {
        "n_zero": int((numbers == 0).sum()),
        "n_negative": int((numbers < 0).sum()),
    }
    # 0/1 columns or a handful of values.
    if numbers.nunique() <= 2 or len(numbers) < 4:
        return out

    q1, q3 = (float(q) for q in numbers.quantile([0.25, 0.75]))
    iqr = q3 - q1
    if iqr > 0:
        def beyond(k: float) -> int:
            return int(((numbers < q1 - k * iqr) | (numbers > q3 + k * iqr)).sum())

        n_out, n_far = beyond(thresholds["iqr_fence"]), beyond(thresholds["iqr_far_fence"]) # 1.5 and 3
        out.update({
            "n_beyond_iqr_fence": n_out,
            "frac_beyond_iqr_fence": round(n_out / len(numbers), 4),
            "n_beyond_iqr_far_fence": n_far,
        })
    else:
        out["iqr_note"] = "IQR is 0 (at least half the values are equal): fences not computed"

    median = float(numbers.median())
    mad = float((numbers - median).abs().median())
    if mad > 0:
        # 0.6745 rescales the MAD so the score reads like a z-score under normality.
        modified_z = 0.6745 * (numbers - median).abs() / mad
        n_z = int((modified_z > thresholds["modified_z_cutoff"]).sum())
        out.update({
            "n_beyond_modified_z": n_z,
            "frac_beyond_modified_z": round(n_z / len(numbers), 4),
        })
    else:
        out["mad_note"] = "MAD is 0 (at least half the values equal the median): modified z not computed"
    # 5 highest and lowest 
    k = thresholds["extreme_values_listed"]
    def listed(part: pd.Series) -> list[dict]:
        return [{"row": int(row), "value": round(float(v), 6)} for row, v in part.items()]

    out["highest"] = listed(numbers.nlargest(k))
    out["lowest"] = listed(numbers.nsmallest(k))
    return out


def column_facts(series: pd.Series, n_rows: int, thresholds: dict,
                 distinct: pd.Series | None = None) -> dict:
    """Everything measurable about one column. No judgement.

    `distinct` marks the rows that are not exact copies of an earlier row (every column
    equal). "Unique per row" is counted on those rows only: rows are assumed independent,
    so a real identifier repeats only when a whole row was copied.
    """
    non_null = series.dropna()
    n_missing = int(series.isna().sum())
    n_unique = int(non_null.nunique())

    is_bool = pd.api.types.is_bool_dtype(series)
    is_datetime = pd.api.types.is_datetime64_any_dtype(series)
    is_numeric = bool(pd.api.types.is_numeric_dtype(series) and not is_bool)
    text_dates = bool(not is_datetime and not is_numeric and parses_as_datetime(series))

    facts = {
        "name": str(series.name),
        "dtype": str(series.dtype),
        "n_unique": n_unique,
        "n_missing": n_missing,
        "missing_frac": round(n_missing / n_rows, 4) if n_rows else 0.0,
        "is_unique_per_row": bool(n_rows > 0 and (
            n_unique == n_rows if distinct is None
            else series[distinct].nunique(dropna=True) == int(distinct.sum()))),
        "is_constant": bool(n_unique <= 1),
        "is_datetime": bool(is_datetime or text_dates),
        "datetime_stored_as_text": text_dates,
        "is_boolean": bool(is_bool),
        "is_numeric": is_numeric,
    }

    if is_numeric and len(non_null) > 0:
        values = _finite(non_null.to_numpy(dtype="float64", na_value=np.nan))
        if values.size:
            is_integer_like = bool(np.all(np.equal(np.mod(values, 1), 0)))
            facts["is_integer_like"] = is_integer_like
            facts["is_non_negative"] = bool(np.all(values >= 0))
            facts["min"] = float(np.min(values))
            facts["max"] = float(np.max(values))
            mean = float(np.mean(values))
            facts["mean"] = round(mean, 6)
            facts["zero_frac"] = round(float(np.mean(values == 0)), 4)
            if values.size >= 3:
                facts["skew"] = round(float(pd.Series(values).skew()), 4)
            if values.size >= 2:
                variance = float(np.var(values, ddof=1))
                facts["variance"] = round(variance, 6)
                # Poisson assumes mean == variance; the ratio decides Poisson vs NB.
                if mean > 0:
                    facts["variance_mean_ratio"] = round(variance / mean, 4)
            facts["extremes"] = extreme_values(series, thresholds)

    return facts


def disqualifications(facts: dict, thresholds: dict) -> list[str]:
    """Every reason this column cannot be an outcome; empty if it survives.

    Every rule is checked, so no reason hides another. The order only decides which
    reason is listed first."""
    reasons = []
    if facts["is_constant"]:
        reasons.append("constant: a single value carries no information")
    if facts["is_datetime"]:
        stored = " (stored as text)" if facts.get("datetime_stored_as_text") else ""
        reasons.append(f"datetime{stored}: temporal structure, not an outcome")
    # Identifiers are discrete. A continuous measurement is naturally distinct in every
    # row — especially in a small sample — so exempt it, or every float column in a
    # narrow dataset gets thrown out as an "ID".
    continuous = facts["is_numeric"] and not facts.get("is_integer_like", False)
    if facts["is_unique_per_row"] and not continuous:
        reasons.append("unique per row (exact copies of rows set aside): an identifier, not an outcome")
    # Whole words only, and never for continuous measurements: IDs are whole numbers or
    # codes, so a fractional column such as body_mass_index is a measurement, whatever
    # its name says.
    words = name_words(facts["name"])
    if (
        any(hint in words for hint in IDENTIFIER_NAME_HINTS)
        and not continuous
        and facts["n_unique"] > 2
    ):
        reasons.append("name suggests an identifier")
    if facts["missing_frac"] > thresholds["high_missing_frac"]:
        reasons.append(f"missing {facts['missing_frac']:.0%} of values")
    if (
        not facts["is_numeric"]
        and not facts["is_boolean"]
        and facts["n_unique"] > thresholds["free_text_min_unique"]
    ):
        reasons.append("high-cardinality text: free text, not classes")
    return reasons


# Task derivation


def derive_task_type(facts: dict, thresholds: dict) -> dict:
    """Map measured values to a task type.

    `certainty` is "unambiguous" only where the values genuinely admit one reading.
    Everything else is "ambiguous" with the candidates listed: those are the cases
    that belong in a question to the user, not in a guess.
    """
    n_unique = facts["n_unique"]
    max_classes = thresholds["multiclass_max_classes"]
    min_continuous = thresholds["continuous_min_unique"]

    if facts["is_constant"]:
        return {
            "task_type": None,
            "certainty": "invalid",
            "alternatives": [],
            "note": "constant column cannot be an outcome",
        }

    # Binary classification: whatever the storage type (0/1, True/False,
    # "positive"/"negative") all read the same way.
    if n_unique == 2:
        return {
            "task_type": "binary_classification",
            "certainty": "unambiguous",
            "alternatives": [],
            "note": "exactly two distinct levels",
        }
    # Multiclass
    if not facts["is_numeric"]:
        if n_unique <= max_classes:
            return {
                "task_type": "multiclass_classification",
                "certainty": "unambiguous",
                "alternatives": [],
                # Whether text levels have an order (low/medium/high, grades) is not in
                # the data: the agent judges it from the level names and asks.
                "note": f"{n_unique} text levels; whether they have an order is not in the "
                "data",
            }
        return {
            "task_type": None,
            "certainty": "invalid",
            "alternatives": [],
            "note": f"{n_unique} distinct text values: free text, not classes",
        }

    integer_like = facts.get("is_integer_like", False)
    non_negative = facts.get("is_non_negative", False)
    skew = facts.get("skew")
    ratio = facts.get("variance_mean_ratio")

    count_like = bool(
        integer_like
        and non_negative
        and skew is not None
        and skew >= thresholds["count_min_skew"]
    )
    count_note = None
    if count_like:
        family = "Poisson"
        if ratio is not None and ratio > thresholds["overdispersion_ratio"]:
            family = "negative binomial (variance/mean = %.2f, overdispersed)" % ratio
        count_note = f"non-negative integers, skew {skew:.2f} -> count-like, {family}"
    # Regression
    # Fractional values with many distinct readings: continuous, no other reading.
    if not integer_like and n_unique >= min_continuous:
        return {
            "task_type": "regression",
            "certainty": "unambiguous",
            "alternatives": [],
            "note": f"continuous, {n_unique} distinct values",
        }

    if integer_like and n_unique >= min_continuous:
        if count_like:
            return {
                "task_type": "count_regression",
                "certainty": "ambiguous",
                "alternatives": ["regression"],
                "note": count_note
                + "; but a bounded integer such as age is ordinary regression",
            }
        return {
            "task_type": "regression",
            "certainty": "unambiguous",
            "alternatives": [],
            "note": f"integers, {n_unique} distinct values, not count-shaped",
        }

    # 3..min_continuous distinct numeric values: the genuinely arguable band.
    alternatives = ["multiclass_classification", "ordinal_classification", "regression"]
    note = (
        f"{n_unique} distinct numeric levels: could be unordered classes, an ordinal "
        "scale, or a discrete measurement"
    )
    if count_like:
        alternatives.append("count_regression")
        note += f"; {count_note}"
    return {
        "task_type": None,
        "certainty": "ambiguous",
        "alternatives": alternatives,
        "note": note,
    }


def class_balance(series: pd.Series, derived: dict) -> dict:
    """Class shares, for any outcome that is or could be treated as classes.

    Reports numbers only, no verdict: whether the classes are imbalanced is for the agent
    to judge from these numbers. Also runs when classification is only one of the
    options (a 1-5 rating, say), so the shares are there if the user chooses it.
    """
    classification = {"binary_classification", "multiclass_classification",
                      "ordinal_classification"}
    could_be_classes = derived.get("task_type") in classification or any(
        alt in classification for alt in derived.get("alternatives", [])
    )
    if not could_be_classes:
        return {}
    counts = series.value_counts(dropna=True)
    total = int(counts.sum())
    if total == 0:
        return {}
    shares = {str(k): round(int(v) / total, 4) for k, v in counts.items()} # turns counts into proportions
    return {
        "n_classes": len(shares),
        "class_shares": shares,
        "smallest_class_share": min(shares.values()),
        # also the accuracy of always predicting the most common class
        "majority_class_share": max(shares.values()),
    }


# ------------------------------------------------------------------ dataset flags


def structure_flags(
    df: pd.DataFrame, columns: list[dict], thresholds: dict, why: dict
) -> list[str]:
    """Constraints on later stages. These describe the data, never the task.

    `why` is filled in with the columns responsible for each soft flag: a flag with no
    stated cause cannot be judged or overruled.
    """
    flags = []
    n_rows, n_cols = df.shape

    datetime_cols = [c["name"] for c in columns if c["is_datetime"]]
    if datetime_cols:
        flags.append("temporal")
        why["temporal"] = datetime_cols
    else:
        named = [c["name"] for c in columns if name_suggests_time(c["name"])]
        if named:
            flags.append("possibly_temporal")
            why["possibly_temporal"] = named

    # Wide data constrains *how* you model (regularisation becomes mandatory when
    # p > n); it never decides *what* the task is.
    if n_cols >= thresholds["wide_min_cols"] or n_cols > n_rows:
        flags.append("wide")

    if any(c["missing_frac"] > thresholds["high_missing_frac"] for c in columns):
        flags.append("high_missingness")

    # No grouping flag, by decision: every dataset is assumed to have
    # independent rows, with no repeated units such as patients or sites. Time order is
    # still checked, because an independent-looking table can still carry a date column.

    return flags


# ------------------------------------------------------------------------- main


def scan(path: Path, target: str | None, thresholds: dict) -> dict:
    df = load_table(path)
    n_rows, n_cols = df.shape

    distinct = ~df.duplicated()
    columns = [column_facts(df[c], n_rows, thresholds, distinct) for c in df.columns]

    disqualified = {}
    candidates = []
    for facts in columns:
        reasons = disqualifications(facts, thresholds)
        if reasons:
            facts["disqualified"] = True
            facts["disqualified_reason"] = reasons[0]
            facts["disqualified_reasons"] = reasons
            disqualified[facts["name"]] = reasons
        else:
            facts["disqualified"] = False
            candidates.append(facts["name"])

    flag_reasons: dict[str, list[str]] = {}
    result = {
        "ok": True,
        "dataset": {
            "path": str(path),
            "n_rows": int(n_rows),
            "n_cols": int(n_cols),
            "n_duplicate_rows": int(df.duplicated().sum()),
        },
        "thresholds": thresholds,
        "structure_flags": structure_flags(df, columns, thresholds, flag_reasons),
        "structure_flag_reasons": flag_reasons,
        "n_candidate_targets": len(candidates),
        "candidate_targets": candidates,
        "disqualified": disqualified,
        "columns": columns,
    }

    if target is not None:
        if target not in df.columns:
            result["target"] = {
                "column": target,
                "error": "column not found",
                "available": [str(c) for c in df.columns],
            }
            return result
        facts = next(c for c in columns if c["name"] == str(target))
        derived = derive_task_type(facts, thresholds)
        block = {
            "column": str(target),
            "task_family": "supervised",
            **derived,
            "evidence": facts,
        }
        if facts.get("disqualified"):
            block["warning"] = (
                f"user named this as the outcome, but it looks unusable: "
                f"{'; '.join(facts['disqualified_reasons'])}"
            )
        block.update(class_balance(df[target], derived))
        result["target"] = block

    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic column scan for scope-check."
    )
    parser.add_argument("data", help="path to the dataset (csv, tsv, parquet, json, xlsx)")
    parser.add_argument(
        "--target",
        default=None,
        help="outcome column, when the user has named one; derives the task type",
    )
    parser.add_argument(
        "--out", "--output",
        dest="out",
        default=None,
        help="also write the JSON to this file (e.g. /io/<run-id>/scan.json)",
    )
    args = parser.parse_args()

    path = Path(args.data)
    if not path.exists():
        print(json.dumps({"ok": False, "error": f"no such file: {path}"}, indent=2))
        return 1

    try:
        result = scan(path, args.target, THRESHOLDS)
    except Exception as exc:  # a readable failure beats a traceback the agent must parse
        print(
            json.dumps(
                {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, indent=2
            )
        )
        return 1

    text = json.dumps(result, indent=2, default=str)
    if args.out:
        Path(args.out).write_text(text + chr(10), encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
