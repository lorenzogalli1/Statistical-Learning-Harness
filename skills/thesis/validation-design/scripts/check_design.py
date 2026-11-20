#!/usr/bin/env python3
"""Deterministic gate for the validation-design skill.

Reads a proposed validation design and the machine-produced scan of the dataset, and
decides whether the design is *valid* — not whether it is clever. Validity here means
the protocol cannot produce a number that overstates performance: folds that respect
time order, a metric that is computable and honest for the task, an
unbiased estimate somewhere when hyperparameters are searched, and no row dropped
except as impossible, by a stated rule, with the user's agreement.

The design is checked against `scan.json`, never against the agent's own summary of it.
A stage that verifies its own claims verifies nothing.

Judgement is left alone. Which models to fit, which hyperparameters to search, whether
5 folds or 10 — none of that is checked, because none of it is a protocol error.

Exit status is 0 when no hard failure was found, 1 otherwise. Prints one JSON verdict.

Usage:
    python3 check_design.py --design DESIGN.json --scan SCAN.json [--scope SCOPE.json]
"""

import argparse
import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

# --------------------------------------------------------------- vocabularies

TIME_AWARE = {"time_series_split", "rolling_origin", "expanding_window"}
STRATIFIED = {"stratified_kfold", "repeated_stratified_kfold"}
REPEATED = {"repeated_kfold", "repeated_stratified_kfold"}

# No grouped schemes, by decision: rows are assumed independent, with no
# repeated units such as patients or sites.
SCHEMES = TIME_AWARE | STRATIFIED | {
    "kfold",
    "repeated_kfold",
    "holdout_only",
}

CLASSIFICATION = {"binary_classification", "multiclass_classification", "ordinal_classification"}

# Metrics legal as the primary, per task. The primary decides which model wins, so it
# has to be computable out-of-sample for every model in the slate.
LEGAL_PRIMARY = {
    "regression": {
        "rmse", "mse", "mae", "median_absolute_error", "r2", "mape", "smape",
        "explained_variance", "huber_loss", "pinball_loss",
    },
    "count_regression": {
        "poisson_deviance", "negative_binomial_deviance", "rmse", "mse", "mae", "mape",
    },
    # Recall or precision alone is not a primary: maximising either slides the cutoff to
    # an extreme. The user may ask for one; it is written as F-beta (beta 2 or 0.5).
    "binary_classification": {
        "roc_auc", "average_precision", "pr_auc", "log_loss", "brier_score", "f1",
        "fbeta", "balanced_accuracy", "mcc", "accuracy", "average_cost",
    },
    # ROC-AUC one-vs-one, macro average only: one-vs-rest moves with
    # the class shares even when macro-averaged.
    "multiclass_classification": {
        "log_loss", "brier_score", "roc_auc_ovo", "balanced_accuracy", "macro_f1",
        "weighted_f1", "micro_f1", "accuracy", "cohen_kappa", "mcc", "average_cost",
    },
    # Ordered classes: absolute error on the levels; macro-averaged over the true levels
    # when the classes are imbalanced.
    "ordinal_classification": {"mae", "macro_mae"},
    "forecasting": {
        "rmse", "mse", "mae", "mape", "smape", "mase", "pinball_loss",
    },
}

# In-sample, likelihood-based, or complexity-penalised. Useful for comparing nested
# GLMs; useless for ranking a slate that also holds a random forest, and not comparable
# across a transformed and an untransformed response. Never the primary.
IN_SAMPLE_ONLY = {"aic", "bic", "aicc", "adjusted_r2", "deviance", "log_likelihood"}

UNSUPERVISED = {"clustering", "dimensionality_reduction"}

# Metrics that score well by always predicting the most common class. Blocked as the
# primary when the agent itself judged the classes imbalanced. Micro-F1 is included
# because, for single-label classification, it is exactly equal to accuracy. Plain F1 of
# the positive class is not: always predicting the majority gives it 0.
FOOLED_BY_MAJORITY = {"accuracy", "micro_f1"}

# There is deliberately no imbalance threshold in this script.
# Whether classes are imbalanced depends on the use case, the industry, which class
# matters, so no fixed number fits every dataset. The agent gives its own verdict; this
# script only checks that the rest of the design is consistent with it, and a human
# judges the verdict afterwards from the log.

METRIC_SOURCES = {"provided", "confirmed_by_human"}

# Classification metrics that score probabilities: they need no cutoff and no class rule.
CUTOFF_FREE = {"roc_auc", "average_precision", "pr_auc", "log_loss", "brier_score", "roc_auc_ovo"}
# Metrics that score yes/no answers or classes: they exist only where a cutoff or a class
# rule exists (with a cutoff-free primary the model reports
# probabilities, unless the user gives a cutoff).
LABEL_METRICS = {
    "accuracy", "balanced_accuracy", "f1", "fbeta", "mcc", "recall", "precision",
    "macro_f1", "weighted_f1", "micro_f1", "cohen_kappa", "average_cost", "mae", "macro_mae",
}
# The metrics each class task may use, primary or secondary. Recall and precision are
# secondaries only; ordered classes may report the unordered class metrics beside MAE.
# The model stage (`classification.py`) imports this same list.
TASK_METRICS = {
    "binary_classification": LEGAL_PRIMARY["binary_classification"] | {"recall", "precision"},
    "multiclass_classification": LEGAL_PRIMARY["multiclass_classification"],
    "ordinal_classification": LEGAL_PRIMARY["ordinal_classification"]
    | LEGAL_PRIMARY["multiclass_classification"] - {"average_cost"},
}

# Outcomes measured on a numeric scale: these get the extreme-values verdict.
NUMERIC_OUTCOME = {"regression", "count_regression", "forecasting"}

# RMSE and MSE are driven by the largest errors. MAE beside them shows by how much, so it
# is required whatever the agent's extremes verdict: a requirement
# that depended on the verdict could be skipped by saying "no extremes".
SQUARED_ERROR = {"rmse", "mse"}

# Same pattern as imbalance: there is no outlier threshold in this script. The scan
# reports the numbers, the agent says whether the outcome has heavy extremes, and a human
# judges that verdict from the log. Rows may be dropped only as impossible, by a stated
# rule, with the user's agreement — never for being far from the others. A rule that cites
# a statistical flag is refused: the flag says a value is unusual, not wrong, and it was
# computed on all rows, test rows included.
STATISTICAL_FLAG = re.compile(
    r"\b(iqr|fences?|z[- ]?scores?|modified z|mad|outliers?|extremes?|isolation forest|"
    r"lof|local outlier|standard deviations?|sd|sigma)\b",
    re.IGNORECASE,
)


# --------------------------------------------------------------------- helpers


def norm(value):
    """Lowercase and underscore a scheme or metric name so spelling is not a trap."""
    if not isinstance(value, str):
        return value
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def bare_name(candidate) -> str:
    """The column name out of a scan reason like `patient_id (60 levels, ~10 rows each)`.

    The scan appends the evidence to the name so a human can judge the flag without
    opening the data. Matching has to be against the name alone.
    """
    return str(candidate).split(" (")[0].strip()


def mentions(text, names) -> bool:
    """Whether the justification names at least one of `names`, case-insensitively."""
    if not isinstance(text, str) or not text.strip():
        return False
    low = text.lower()
    return any(bare_name(n).lower() in low for n in names if bare_name(n))


def resolve_task(scan, scope):
    """The task type the user settled on in the scope contract, else the scan's guess.

    The scope comes first: for a 1-5 rating the scan says "ambiguous", and only the
    user's answer makes it classification.
    """
    target = scan.get("target") or {}
    return norm((scope or {}).get("task_type") or target.get("task_type"))


def agent_imbalance(design):
    """The agent's own imbalance verdict from the design, or None if it gave none."""
    block = design.get("imbalance")
    if isinstance(block, dict) and isinstance(block.get("verdict"), bool):
        return block["verdict"]
    return None


def class_numbers(scan):
    """The class shares the scan measured, for the messages and the log."""
    target = scan.get("target") or {}
    return {
        "n_classes": target.get("n_classes"),
        "class_shares": target.get("class_shares"),
        "smallest_class_share": target.get("smallest_class_share"),
        "majority_class_share": target.get("majority_class_share"),
    }


def agent_extremes(design):
    """The agent's own verdict on the outcome's extreme values, or None if it gave none."""
    block = design.get("outcome_extremes")
    if isinstance(block, dict) and isinstance(block.get("verdict"), bool):
        return block["verdict"]
    return None


def outcome_extremes(scan, scope):
    """The `extremes` block the scan measured for the outcome, or None.

    Taken from the target block when the scan was run with --target, otherwise from the
    outcome's entry in the column list.
    """
    target = scan.get("target") or {}
    evidence = target.get("evidence") or {}
    if isinstance(evidence.get("extremes"), dict):
        return evidence["extremes"]
    outcome = (scope or {}).get("outcome_column") or target.get("column")
    for column in scan.get("columns", []):
        if column.get("name") == outcome and isinstance(column.get("extremes"), dict):
            return column["extremes"]
    return None


def extremes_numbers(scan, scope):
    """The outcome's extreme-value numbers, for the messages and the log."""
    block = outcome_extremes(scan, scope) or {}
    keys = [
        "n_beyond_iqr_fence", "n_beyond_iqr_far_fence", "n_beyond_modified_z",
        "n_zero", "n_negative", "highest", "lowest",
    ]
    return {key: block.get(key) for key in keys}


def positive_number(value) -> bool:
    """A real, finite number above 0 (True and False are not numbers here)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def dropped_entries(design):
    """The rows the design drops as impossible; an absent field means none."""
    entries = design.get("dropped_rows")
    return entries if isinstance(entries, list) else []


def dropped_rows(design):
    """The distinct row numbers dropped, whichever column made them impossible."""
    return {
        e["row"] for e in dropped_entries(design)
        if isinstance(e, dict) and isinstance(e.get("row"), int) and not isinstance(e.get("row"), bool)
    }


class Verdict:
    """Collects failures and warnings so every problem is reported in one pass.

    A gate that stops at the first error makes the agent fix things one at a time, and
    each round trip is another chance to quietly change something else.
    """

    def __init__(self):
        self.failures = []
        self.warnings = []

    def fail(self, code, message):
        self.failures.append({"code": code, "message": message})

    def warn(self, code, message):
        self.warnings.append({"code": code, "message": message})

    @property
    def passed(self):
        return not self.failures


# ------------------------------------------------------------- the checks

def check_shape(design, v):
    """Every field present, of the right type, in a usable range."""
    required = [
        "scheme", "folds", "repeats", "time_column", "holdout", "tuning",
        "primary_metric", "secondary_metrics", "metric_source", "metric_reason",
        "justification", "random_seed",
    ]
    for field in required:
        if field not in design:
            v.fail("missing_field", f"`{field}` is missing from the design")

    scheme = norm(design.get("scheme"))
    if scheme is not None and scheme not in SCHEMES:
        v.fail(
            "unknown_scheme",
            f"`{design.get('scheme')}` is not a recognised scheme; "
            f"expected one of: {', '.join(sorted(SCHEMES))}",
        )

    folds = design.get("folds")
    if scheme != "holdout_only":
        if not isinstance(folds, int) or isinstance(folds, bool) or folds < 2:
            v.fail("bad_folds", f"`folds` must be an integer of at least 2, got {folds!r}")

    repeats = design.get("repeats")
    if repeats is not None and (
        not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1
    ):
        v.fail("bad_repeats", f"`repeats` must be an integer of at least 1, got {repeats!r}")
    elif isinstance(repeats, int) and repeats > 1 and scheme in SCHEMES and scheme not in REPEATED:
        # kfold with repeats > 1 would build one repeat in silence, while the agent
        # could tell the user that the folds were repeated
        v.fail(
            "repeats_without_repeated_scheme",
            f"`repeats` is {repeats}, but `{scheme}` builds the folds once; for repeated folds "
            "use `repeated_kfold` or `repeated_stratified_kfold`, otherwise set `repeats` to 1",
        )

    seed = design.get("random_seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        v.fail(
            "no_seed",
            "`random_seed` must be an integer: without it the same design gives "
            "different splits on every run, so no two models are compared on the "
            "same folds and no result can be reproduced",
        )

    if not isinstance(design.get("justification"), str) or len(
        str(design.get("justification", "")).strip()
    ) < 40:
        v.fail(
            "thin_justification",
            "`justification` must be a real sentence or three citing the scan; a "
            "choice with no stated reason cannot be judged or overruled",
        )


def check_size(design, scan, v):
    """Folds have to fit inside the data that is left after the holdout."""
    n_rows = scan.get("dataset", {}).get("n_rows")
    folds = design.get("folds")
    if not isinstance(n_rows, int) or not isinstance(folds, int):
        return
    n_rows -= len(dropped_rows(design))

    holdout = design.get("holdout") or {}
    frac = holdout.get("fraction") if isinstance(holdout, dict) else None
    remaining = n_rows
    if isinstance(frac, (int, float)) and 0 < frac < 1:
        remaining = int(round(n_rows * (1 - frac)))

    if folds > remaining:
        v.fail(
            "folds_exceed_rows",
            f"{folds} folds but only {remaining} rows available after the holdout",
        )
    elif remaining and folds > 0 and remaining / folds < 10:
        v.warn(
            "thin_folds",
            f"{folds} folds over {remaining} rows leaves about {remaining // folds} "
            "rows per test fold; the estimate will be very noisy",
        )


def check_temporal(design, scan, v):
    """Random folds on ordered data train on the future to predict the past."""
    flags = scan.get("structure_flags", [])
    reasons = scan.get("structure_flag_reasons", {})
    scheme = norm(design.get("scheme"))
    time_col = design.get("time_column")

    if "temporal" in flags:
        if scheme not in TIME_AWARE:
            v.fail(
                "temporal_shuffled",
                f"the scan found datetime columns "
                f"({', '.join(reasons.get('temporal', []))}) but `{design.get('scheme')}` "
                "shuffles rows across time; a model trained on later rows to predict "
                "earlier ones scores well and cannot be deployed",
            )
        if not time_col:
            v.fail(
                "temporal_no_column",
                "the scan flagged temporal structure but `time_column` is null; the "
                "ordering column has to be named or the split cannot be verified",
            )

    elif "possibly_temporal" in flags and not time_col and scheme not in TIME_AWARE:
        candidates = reasons.get("possibly_temporal", [])
        if not mentions(design.get("justification"), candidates):
            v.fail(
                "temporal_unaddressed",
                f"the scan flagged {', '.join(candidates)} as possibly temporal on the "
                "column name alone. That flag is often a false positive, but declining "
                "it is a decision: name the column in `justification` and say why it "
                "carries no time order",
            )

    if time_col:
        names = {c.get("name") for c in scan.get("columns", [])}
        if names and time_col not in names:
            v.fail("time_column_absent", f"`time_column` {time_col!r} is not in the dataset")


def check_stratification(design, scan, scope, v):
    """If the agent judged the classes imbalanced, the folds must keep the class ratio."""
    if resolve_task(scan, scope) not in CLASSIFICATION or agent_imbalance(design) is not True:
        return
    scheme = norm(design.get("scheme"))

    if scheme in TIME_AWARE:
        # Stratifying would mean moving rows across time to balance the folds, which
        # destroys the ordering the scheme exists to preserve. Time order wins, and the
        # imbalance has to be handled by the metric instead.
        v.warn(
            "imbalance_unstratifiable",
            "you judged the classes imbalanced but the scheme is time-aware, so folds "
            "cannot be stratified without breaking the time order. Expect the minority "
            "share to vary between folds — and possibly to be absent from an early one — "
            "and make sure the primary metric tolerates that",
        )
        return

    if scheme not in STRATIFIED:
        v.fail(
            "imbalance_unstratified",
            f"you judged the classes imbalanced, but `{design.get('scheme')}` does not "
            "stratify; some folds will contain few or none of the rare classes, and the "
            "fold-to-fold scores will mostly measure that accident",
        )


def check_metrics(design, scan, scope, v):
    """One primary, computable out-of-sample, and not fooled by the class balance."""
    task = resolve_task(scan, scope)
    primary = norm(design.get("primary_metric"))
    secondary = [norm(m) for m in (design.get("secondary_metrics") or [])]

    if not primary:
        v.fail("no_primary_metric", "`primary_metric` is missing")
        return

    if primary in IN_SAMPLE_ONLY:
        v.fail(
            "in_sample_primary",
            f"`{design.get('primary_metric')}` is an in-sample criterion, not an "
            "out-of-sample metric. It needs a likelihood, so it cannot rank a slate "
            "containing a random forest or a boosted ensemble, and it is not comparable "
            "across a transformed and an untransformed response. Keep it as a secondary "
            "for comparing nested models within one family",
        )

    if task in UNSUPERVISED:
        v.fail(
            "unsupervised_task",
            f"task type is {task!r}; this stage covers supervised tasks only, because "
            "there is no held-out outcome to score against",
        )
    elif task in LEGAL_PRIMARY:
        legal = LEGAL_PRIMARY[task]
        if task == "binary_classification" and primary in {"recall", "precision"}:
            v.fail(
                "recall_or_precision_alone",
                f"`{primary}` alone is not a primary: maximising it slides the cutoff to an "
                "extreme (every row positive, or almost none). Use `fbeta` with `beta` 2 when "
                "recall is the priority, 0.5 when precision is; keep it as a secondary",
            )
        elif task == "multiclass_classification" and primary == "roc_auc":
            v.fail(
                "roc_auc_not_ovo",
                "for classes, ROC-AUC is `roc_auc_ovo`: one-vs-one, macro average. "
                "One-vs-rest is not used: it moves with the class shares",
            )
        elif primary not in legal and primary not in IN_SAMPLE_ONLY:
            v.fail(
                "metric_task_mismatch",
                f"`{design.get('primary_metric')}` is not a {task} metric; expected one "
                f"of: {', '.join(sorted(legal))}",
            )
    elif task:
        v.warn("unknown_task", f"task type {task!r} not recognised; metric not checked")

    if task in TASK_METRICS:
        wrong = [m for m in secondary if m not in TASK_METRICS[task]]
        if wrong:
            v.fail(
                "secondary_not_for_task",
                f"secondary metrics {wrong} are not {task} metrics; the model stage could "
                f"not compute them. Use some of: {', '.join(sorted(TASK_METRICS[task]))}",
            )

    if primary in secondary:
        v.warn(
            "metric_duplicated",
            f"`{design.get('primary_metric')}` appears in both primary and secondary",
        )

    # The veto, a hard block: the metric must be consistent with the agent's own verdict.
    if (
        task in CLASSIFICATION
        and agent_imbalance(design) is True
        and primary in FOOLED_BY_MAJORITY
    ):
        majority = class_numbers(scan)["majority_class_share"]
        detail = (
            f" — always predicting the most common class already scores {majority:.1%}"
            if isinstance(majority, (int, float))
            else ""
        )
        v.fail(
            "accuracy_on_imbalanced",
            f"you judged the classes imbalanced, yet chose `{design.get('primary_metric')}` "
            f"as the primary, which rewards ignoring the rare classes{detail}. Keep it as "
            "a secondary, and choose a primary that is not fooled by the majority class",
        )

    if task == "ordinal_classification" and agent_imbalance(design) is True and primary == "mae":
        v.fail(
            "plain_mae_on_imbalanced",
            "you judged the classes imbalanced, yet chose plain `mae` as the primary: it is "
            "dominated by the common levels. Use `macro_mae` (the error within each true "
            "level, levels weighted equally); keep `mae` as a secondary if useful",
        )

    # F-beta says how much more recall matters than precision (beta 2: twice as much).
    # That is a decision about which error costs more, so beta must be stated.
    if "fbeta" in [primary] + secondary:
        beta = design.get("beta")
        if not isinstance(beta, (int, float)) or isinstance(beta, bool) or beta <= 0:
            v.fail(
                "fbeta_without_beta",
                "F-beta is used but `beta` is not a positive number. State it: above 1 "
                "weights recall more, below 1 weights precision more",
            )

    # Huber loss counts errors up to `delta` squared and larger ones in proportion, so
    # `delta` decides which misses count as big. Pinball loss scores one quantile: at 0.9 an
    # under-prediction costs 9 times an over-prediction. Both are decisions about cost, and
    # neither metric can be computed without its number, so both must be stated.
    used = [primary] + secondary
    if "huber_loss" in used:
        delta = design.get("delta")
        if not positive_number(delta):
            v.fail(
                "huber_without_delta",
                "Huber loss is used but `delta` is not a positive number. State it, in the "
                "outcome's units: errors smaller than `delta` count squared, larger ones in "
                "proportion",
            )
    if "pinball_loss" in used:
        quantile = design.get("quantile")
        if not positive_number(quantile) or not quantile < 1:
            v.fail(
                "pinball_without_quantile",
                "pinball loss is used but `quantile` is not a number between 0 and 1. State "
                "it: 0.5 scores the median, 0.9 makes an under-prediction cost 9 times an "
                "over-prediction",
            )

    if task in NUMERIC_OUTCOME and primary in SQUARED_ERROR and "mae" not in secondary:
        v.fail(
            "squared_error_without_mae",
            f"`{design.get('primary_metric')}` is the primary, so `mae` must be among the "
            "secondary metrics. RMSE is driven by the largest errors; MAE beside it shows "
            "how much a few rows move the score. Keep your primary, add `mae`",
        )

    # MAPE divides each error by the true value: undefined at zero, meaningless below it.
    # Rows dropped as impossible no longer count, so a zero dropped by a rule is gone.
    if task in NUMERIC_OUTCOME and "mape" in [primary] + secondary:
        numbers = outcome_extremes(scan, scope) or {}
        outcome = (scope or {}).get("outcome_column") or (scan.get("target") or {}).get("column")
        dropped_non_positive = {
            e["row"] for e in dropped_entries(design)
            if isinstance(e, dict) and e.get("column") == outcome
            and isinstance(e.get("row"), int)
            and isinstance(e.get("value"), (int, float)) and not isinstance(e.get("value"), bool)
            and e["value"] <= 0
        }
        n_zero, n_negative = numbers.get("n_zero"), numbers.get("n_negative")
        if isinstance(n_zero, int) and isinstance(n_negative, int):
            left = n_zero + n_negative - len(dropped_non_positive)
            if left > 0:
                v.fail(
                    "mape_with_zeros",
                    f"MAPE divides by the true value, but the outcome has {n_zero} zeros "
                    f"and {n_negative} negative values"
                    + (f" ({len(dropped_non_positive)} of them dropped)" if dropped_non_positive else "")
                    + ": it is infinite at zero and meaningless below it. Choose another metric",
                )
        else:
            v.warn(
                "mape_unchecked",
                "MAPE is used, but the scan has no zero and negative counts for the "
                "outcome, so it cannot be checked; rerun the scan with --target",
            )

    if task == "count_regression" and primary in {"rmse", "mse"} and not secondary:
        v.warn(
            "count_squared_error",
            "squared error on counts weights the long right tail heavily; Poisson "
            "deviance is usually the better primary, or report MAE alongside",
        )


def check_class_fields(design, scan, scope, v):
    """The scope contract's class fields: which class is the positive one (binary), and
    the order of the levels (ordered classes). Both decide what the metrics mean."""
    task = resolve_task(scan, scope)
    contract = scope or {}
    shares = (scan.get("target") or {}).get("class_shares")
    levels = list(shares) if isinstance(shares, dict) and shares else None
    positive, order = contract.get("positive_class"), contract.get("level_order")

    if positive is not None and task != "binary_classification":
        v.fail("field_on_wrong_task",
               f"`positive_class` is set but the task is {task!r}; it is for two classes only")
    if order is not None and task != "ordinal_classification":
        v.fail("field_on_wrong_task",
               f"`level_order` is set but the task is {task!r}; it is for ordered classes only")

    if task == "binary_classification":
        if positive is None or (isinstance(positive, str) and not positive.strip()):
            v.fail(
                "no_positive_class",
                "two classes: the scope contract must name `positive_class`, the class that "
                "is the event of interest. F1, recall, precision and PR-AUC are about it",
            )
        elif levels and str(positive) not in levels:
            v.fail("bad_positive_class",
                   f"`positive_class` {positive!r} is not one of the classes {levels}, "
                   "spelled as in the scan's `class_shares`")

    if task == "ordinal_classification":
        if not levels:
            v.fail("ordinal_not_classes",
                   "ordered classes need class levels, and the scan found none for this "
                   "outcome; rerun the scan with --target, or reconsider the task")
            return
        if len(levels) < 3:
            v.fail("ordinal_two_levels",
                   "two levels have no order to use: this is `binary_classification`")
        numeric = True
        for level in levels:
            try:
                float(level)
            except ValueError:
                numeric = False
        if order is None:
            if not numeric:
                v.fail(
                    "no_level_order",
                    "ordered text classes: the scope contract must give `level_order`, the "
                    f"levels from lowest to highest, spelled as in `class_shares` ({levels})",
                )
        elif (not isinstance(order, list) or len(order) != len(set(map(str, order)))
              or sorted(map(str, order)) != sorted(levels)):
            v.fail("bad_level_order",
                   f"`level_order` must list every level once, lowest first, spelled as in "
                   f"`class_shares`: {levels}")


def check_decision(design, scan, scope, v):
    """From probabilities to answers: a fixed cutoff the user gave, a cost table, and the
    secondaries that need answers. Without a cutoff or a class rule there are none."""
    task = resolve_task(scan, scope)
    primary = norm(design.get("primary_metric"))
    secondary = [norm(m) for m in (design.get("secondary_metrics") or [])]
    used = [primary] + secondary

    cutoff_ok = False
    if "cutoff" in design:
        cutoff = design.get("cutoff")
        if task != "binary_classification":
            v.fail("cutoff_on_wrong_task",
                   f"`cutoff` is for two classes only; the task is {task!r}")
        elif primary not in CUTOFF_FREE:
            v.fail(
                "cutoff_with_tuned_metric",
                f"`{primary}` scores yes/no answers, so the cutoff is tuned on it inside the "
                "training rows; a fixed `cutoff` is only for a primary that needs none "
                "(ROC-AUC, PR-AUC, log loss, Brier)",
            )
        elif not positive_number(cutoff) or not cutoff < 1:
            v.fail("bad_cutoff", f"`cutoff` must be a number between 0 and 1, got {cutoff!r}")
        else:
            cutoff_ok = True

    if task in CLASSIFICATION:
        has_rule = primary not in CUTOFF_FREE or cutoff_ok
        needing = [m for m in secondary if m in LABEL_METRICS]
        if not has_rule and needing:
            v.fail(
                "cutoff_secondary_without_cutoff",
                f"{needing} score yes/no answers or classes, but the primary `{primary}` needs "
                "no cutoff and no cutoff was given: the model reports probabilities, so these "
                "cannot be computed. Leave them out, or set `cutoff` if the user gave one",
            )

    if "average_cost" in used:
        costs = design.get("costs")
        shares = (scan.get("target") or {}).get("class_shares")
        levels = list(shares) if isinstance(shares, dict) else []
        if task not in {"binary_classification", "multiclass_classification"}:
            v.fail("costs_on_wrong_task",
                   f"`average_cost` is for two or more unordered classes; the task is {task!r}")
        elif not isinstance(costs, dict) or not costs:
            v.fail(
                "average_cost_without_costs",
                "`average_cost` needs `costs`: for each true class, the cost of predicting "
                'each class, {"<true>": {"<predicted>": cost}}, 0 when they match',
            )
        else:
            problems = []
            for true in levels:
                row = costs.get(true)
                if not isinstance(row, dict):
                    problems.append(f"no row for true class {true!r}")
                    continue
                for pred in levels:
                    c = row.get(pred)
                    if (not isinstance(c, (int, float)) or isinstance(c, bool)
                            or not math.isfinite(c) or c < 0):
                        problems.append(f"{true!r} predicted as {pred!r}: not a number >= 0")
                    elif true == pred and c != 0:
                        problems.append(f"{true!r} predicted as {true!r} must cost 0")
            named = set(costs) | {k for r in costs.values() if isinstance(r, dict) for k in r}
            extra = named - set(levels)
            if extra:
                problems.append(f"classes not in the data: {sorted(map(str, extra))}")
            if not problems and not any(
                    c > 0 for r in costs.values() for c in r.values()):
                problems.append("every cost is 0")
            if problems:
                v.fail("bad_costs",
                       "`costs` must give every true class x predicted class, spelled as in "
                       f"`class_shares` ({levels}): " + "; ".join(problems[:5]))
    elif "costs" in design:
        v.fail("costs_unused", "`costs` is set but `average_cost` is not among the metrics")


def check_metric_choice(design, v):
    """Where the primary metric came from, and why."""
    source = norm(design.get("metric_source"))
    if "metric_source" in design and source not in METRIC_SOURCES:
        v.fail(
            "bad_metric_source",
            "`metric_source` must be `provided` (given by the user or the benchmark) or "
            f"`confirmed_by_human` (proposed by the agent, chosen by the user); got {source!r}",
        )

    reason = design.get("metric_reason")
    if "metric_reason" in design and (not isinstance(reason, str) or len(reason.strip()) < 40):
        v.fail(
            "thin_metric_reason",
            "`metric_reason` must say in a sentence or two why this metric is the one to "
            "optimise: the class balance, which error costs more, what the context says",
        )


def check_imbalance_verdict(design, scan, scope, v):
    """For classification, the agent must state whether the classes are imbalanced.

    Only the presence of the verdict is checked, never whether it is right: that depends
    on the use case, and is judged by a human afterwards from the log.
    """
    if resolve_task(scan, scope) not in CLASSIFICATION:
        return

    block = design.get("imbalance")
    if (
        not isinstance(block, dict)
        or not isinstance(block.get("verdict"), bool)
        or not isinstance(block.get("reason"), str)
        or not block["reason"].strip()
    ):
        v.fail(
            "no_imbalance_verdict",
            "classification task: `imbalance` must hold your own verdict, "
            '{"verdict": true or false, "reason": "..."}, based on the class shares '
            "in the scan and on the context",
        )
        return

    if class_numbers(scan)["class_shares"] is None:
        v.warn(
            "no_class_shares",
            "the scan holds no class shares for this outcome, so your imbalance verdict "
            "cannot be read against the numbers; rerun the scan with --target",
        )


def check_extremes_verdict(design, scan, scope, v):
    """For a numeric outcome, the agent must state whether it has heavy extreme values.

    Only the presence of the verdict is checked, never whether it is right: "no heavy
    extremes" is a valid verdict, and a human judges it afterwards from the log. Whether
    the extremes matter for the metric is a separate question, put to the user.
    """
    if resolve_task(scan, scope) not in NUMERIC_OUTCOME:
        return

    block = design.get("outcome_extremes")
    if (
        not isinstance(block, dict)
        or not isinstance(block.get("verdict"), bool)
        or not isinstance(block.get("reason"), str)
        or not block["reason"].strip()
    ):
        v.fail(
            "no_extremes_verdict",
            "numeric outcome: `outcome_extremes` must hold your own verdict, "
            '{"verdict": true or false, "reason": "..."} — does the outcome have heavy '
            "extreme values? Base it on `extremes` in the scan and on the context",
        )
        return

    if outcome_extremes(scan, scope) is None:
        v.warn(
            "no_extreme_numbers",
            "the scan holds no extreme-value numbers for this outcome, so your verdict "
            "cannot be read against them; rerun the scan with --target",
        )


def check_dropped_rows(design, scan, v):
    """Every dropped row is complete, has a rule, and was agreed by the user.

    Whether the value is really impossible cannot be checked — that is judged by a human
    from the log. `make_splits.py` checks each value against the data file itself.
    """
    if "dropped_rows" not in design:
        return
    entries = design.get("dropped_rows")
    if not isinstance(entries, list):
        v.fail("bad_dropped_rows", "`dropped_rows` must be a list, empty if nothing is dropped")
        return

    n_rows = scan.get("dataset", {}).get("n_rows")
    names = {c.get("name") for c in scan.get("columns", [])}
    seen = set()
    for i, entry in enumerate(entries):
        where = f"`dropped_rows[{i}]`"
        if not isinstance(entry, dict):
            v.fail("bad_dropped_row", f"{where} must be an object")
            continue

        row = entry.get("row")
        if not isinstance(row, int) or isinstance(row, bool):
            v.fail("bad_dropped_row", f"{where}: `row` must be the row number, got {row!r}")
        elif isinstance(n_rows, int) and not 0 <= row < n_rows:
            v.fail(
                "bad_dropped_row",
                f"{where}: row {row} does not exist; rows are numbered 0 to {n_rows - 1}",
            )

        column = entry.get("column")
        if not isinstance(column, str) or (names and column not in names):
            v.fail(
                "bad_dropped_row",
                f"{where}: `column` must name the column that holds the impossible value, "
                f"got {column!r}",
            )

        value = entry.get("value")
        if value is None or isinstance(value, (bool, dict, list)):
            v.fail(
                "bad_dropped_row",
                f"{where}: `value` must be the value in that row, as it appears in the data",
            )

        rule = entry.get("rule")
        if not isinstance(rule, str) or len(rule.strip()) < 8:
            v.fail(
                "dropped_without_rule",
                f"{where}: `rule` must state why the value is impossible, e.g. "
                '"height cannot be negative"',
            )
        elif STATISTICAL_FLAG.search(rule):
            v.fail(
                "dropped_for_being_extreme",
                f"{where}: the rule {rule!r} cites a statistical flag. Being far from the "
                "other values makes a row unusual, not wrong, and the flag was computed on "
                "all rows, test rows included. Drop a row only when its value is "
                "impossible, and state the rule that makes it so",
            )

        if norm(entry.get("source")) != "confirmed_by_human":
            v.fail(
                "dropped_without_confirmation",
                f"{where}: `source` must be `confirmed_by_human`. No row is dropped "
                "without asking the user first, even an obviously impossible one",
            )

        key = (row, column)
        if key in seen:
            v.warn("dropped_row_repeated", f"{where}: row {row!r}, {column!r} is listed twice")
        seen.add(key)


def check_tuning(design, v):
    """A tuned score reported as a performance estimate is the maximum of noise."""
    tuning = design.get("tuning")
    if not isinstance(tuning, dict):
        v.fail("bad_tuning", "`tuning` must be an object with at least a `mode`")
        return

    mode = norm(tuning.get("mode"))
    if mode not in {"none", "nested_cv", "holdout_tuning"}:
        v.fail(
            "unknown_tuning_mode",
            f"`tuning.mode` must be none, nested_cv or holdout_tuning, got {mode!r}",
        )
        return

    if mode == "none":
        return

    budget = tuning.get("budget")
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        v.fail(
            "budget_not_a_number",
            "`tuning.budget` must be a whole number: the search trials per model "
            f"(got {budget!r}); the reasons for it go in `justification`",
        )

    if mode == "nested_cv":
        inner = tuning.get("inner_folds")
        if not isinstance(inner, int) or isinstance(inner, bool) or inner < 2:
            v.fail(
                "nested_without_inner",
                "`tuning.mode` is nested_cv but `inner_folds` is not an integer of at "
                "least 2; without an inner loop the search sees the outer test fold",
            )

    holdout = design.get("holdout")
    holdout_exists = isinstance(holdout, dict) and holdout.get("exists") is True
    if mode == "holdout_tuning" and not holdout_exists:
        v.fail(
            "tuned_without_clean_estimate",
            "hyperparameters are searched on the cross-validation score and there is no "
            "held-out set. The best CV score is then the maximum over the search, not an "
            "estimate of performance. Use nested CV, or keep a holdout the search never "
            "touches",
        )


def check_holdout(design, scan, v):
    """The one honest number, and the rule that keeps it honest."""
    holdout = design.get("holdout")
    if holdout is None:
        v.fail("missing_field", "`holdout` is missing from the design")
        return
    if not isinstance(holdout, dict):
        v.fail("bad_holdout", "`holdout` must be an object")
        return

    if holdout.get("exists") is not True:
        v.warn(
            "no_holdout",
            "no held-out set. The cross-validation score is used to choose things, so "
            "it is optimistic; with no holdout there is no number that was never used "
            "for a decision",
        )
        return

    frac = holdout.get("fraction")
    if not isinstance(frac, (int, float)) or isinstance(frac, bool) or not 0 < frac < 0.5:
        v.fail(
            "bad_holdout_fraction",
            f"`holdout.fraction` must be between 0 and 0.5, got {frac!r}",
        )

    strategy = norm(holdout.get("strategy"))
    if strategy not in {"random", "stratified", "final_block"}:
        v.fail(
            "unknown_holdout_strategy",
            f"`holdout.strategy` must be random, stratified or final_block, "
            f"got {holdout.get('strategy')!r}",
        )

    flags = scan.get("structure_flags", [])
    if "temporal" in flags and strategy != "final_block":
        v.fail(
            "holdout_breaks_time",
            "the data is time-ordered, so the holdout must be the final block. A random "
            "slice leaves later rows in training and the estimate no longer says "
            "anything about future performance",
        )

    if holdout.get("touched") not in (False, None):
        v.fail(
            "holdout_already_touched",
            "`holdout.touched` is not false at design time. The holdout is spent the "
            "first time it is looked at",
        )


def check_scope_agreement(design, scan, scope, v):
    """The design has to be about the outcome the scope stage settled on."""
    if not scope:
        v.warn(
            "no_scope_contract",
            "no scope contract supplied; task type was taken from the scan alone",
        )
        return

    outcome = scope.get("outcome_column")
    target = scan.get("target") or {}
    if outcome and target.get("column") and outcome != target.get("column"):
        v.fail(
            "scope_scan_disagree",
            f"the scope contract names {outcome!r} as the outcome but the scan was run "
            f"against {target.get('column')!r}; rerun the scan with --target {outcome}",
        )

    if scope.get("task_family") == "unsupervised":
        v.fail(
            "unsupervised_task",
            "the scope contract is unsupervised; this stage covers supervised tasks only",
        )

    time_col = design.get("time_column")
    if time_col and outcome and time_col == outcome:
        v.fail(
            "time_column_is_outcome",
            f"{time_col!r} is the outcome column and cannot also be used to order the split",
        )


def run_checks(design, scan, scope) -> Verdict:
    """Every check, in one place, so `make_splits.py` runs exactly the same list."""
    v = Verdict()
    check_shape(design, v)
    check_scope_agreement(design, scan, scope, v)
    check_size(design, scan, v)
    check_temporal(design, scan, v)
    check_stratification(design, scan, scope, v)
    check_imbalance_verdict(design, scan, scope, v)
    check_extremes_verdict(design, scan, scope, v)
    check_dropped_rows(design, scan, v)
    check_class_fields(design, scan, scope, v)
    check_metrics(design, scan, scope, v)
    check_decision(design, scan, scope, v)
    check_metric_choice(design, v)
    check_tuning(design, v)
    check_holdout(design, scan, v)

    if design.get("group_column"):
        v.warn(
            "group_column_ignored",
            "`group_column` is set, but rows are assumed independent and grouped "
            "splitting is not supported; the field is ignored",
        )
    return v


# ------------------------------------------------------------------------- log


def append_log(design_path: Path, design, scan, scope, v, source: str):
    """Write one line per check to `check_log.jsonl`, next to the design.

    Written by the script, not the agent, so a failed first attempt cannot go
    unrecorded. The first line shows what the agent decided on its own, before any
    correction; the last shows what it ended with. The agent's imbalance verdict sits
    next to the class shares, and its extremes verdict next to the outcome's extreme-value
    numbers, so a human can judge them; the dropped rows are listed with their rules.
    Returns the log path, or an error message if it could not be written.
    """
    log_path = design_path.parent / "check_log.jsonl"
    try:
        attempt = 1
        if log_path.exists():
            with log_path.open(encoding="utf-8") as handle:
                attempt += sum(1 for line in handle if line.strip())
        digest = hashlib.sha256(design_path.read_bytes()).hexdigest()
        block = design.get("imbalance") if isinstance(design.get("imbalance"), dict) else {}
        extremes = (
            design.get("outcome_extremes")
            if isinstance(design.get("outcome_extremes"), dict)
            else {}
        )
        record = {
            "attempt": attempt,
            "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": source,
            "design_sha256": digest,
            "ok": v.passed,
            "failures": [f["code"] for f in v.failures],
            "warnings": [w["code"] for w in v.warnings],
            "primary_metric": design.get("primary_metric"),
            "beta": design.get("beta"),
            "delta": design.get("delta"),
            "quantile": design.get("quantile"),
            "metric_source": design.get("metric_source"),
            "task_type": resolve_task(scan, scope),
            "positive_class": (scope or {}).get("positive_class"),
            "level_order": (scope or {}).get("level_order"),
            "cutoff": design.get("cutoff"),
            "costs": design.get("costs"),
            "imbalance": {
                "agent_verdict": agent_imbalance(design),
                "agent_reason": block.get("reason"),
                **class_numbers(scan),
            },
            "outcome_extremes": {
                "agent_verdict": agent_extremes(design),
                "agent_reason": extremes.get("reason"),
                **extremes_numbers(scan, scope),
            },
            "dropped_rows": design.get("dropped_rows") or [],
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        return str(log_path)
    except OSError as exc:
        return f"log not written: {exc}"


# ------------------------------------------------------------------------ main


def read_json(path: Path, label: str):
    try:
        with path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        print(json.dumps({"ok": False, "error": f"no such {label} file: {path}"}, indent=2))
        raise SystemExit(2)
    except json.JSONDecodeError as exc:
        print(json.dumps({"ok": False, "error": f"{label} is not valid JSON: {exc}"}, indent=2))
        raise SystemExit(2)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check a validation design against the dataset scan.",
    )
    parser.add_argument("--design", required=True, help="proposed validation design JSON")
    parser.add_argument("--scan", required=True, help="scan_columns.py output JSON")
    parser.add_argument("--scope", help="scope-check contract JSON (recommended)")
    args = parser.parse_args()

    design = read_json(Path(args.design), "design")
    scan = read_json(Path(args.scan), "scan")
    scope = read_json(Path(args.scope), "scope") if args.scope else None

    v = run_checks(design, scan, scope)
    log = append_log(Path(args.design), design, scan, scope, v, "check_design")

    print(
        json.dumps(
            {
                "ok": v.passed,
                "design": str(Path(args.design)),
                "log": log,
                "n_failures": len(v.failures),
                "n_warnings": len(v.warnings),
                "failures": v.failures,
                "warnings": v.warnings,
                "note": (
                    "Failures are protocol errors and must be fixed. Warnings are "
                    "judgement calls: address them in `justification` or accept them."
                ),
            },
            indent=2,
        )
    )
    return 0 if v.passed else 1


if __name__ == "__main__":
    sys.exit(main())
