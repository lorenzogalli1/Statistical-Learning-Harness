"""The harness half of the model stage, for regression. The classification skill builds on
it: its own module subclasses `ModelStage` and replaces only the methods in the section
"What differs by task"; everything else (folds, tuning, logs, choice, test set) is shared.
Staty chooses the models, their loss, their search ranges and any transformation; this
module runs the protocol around those choices, so the numbers do not depend on how
carefully a notebook was written:

- the plan is checked before anything is fitted (`check_plan`, run by `ModelStage`)
- the design and the data must be the ones the folds were built from
- every fit sees only training rows; the holdout is never touched until `score_holdout`
- the metric is computed here, from `design.json`, never by the agent
- the procedure: every model searched with the full Optuna budget (attempts clearly
  worse after an inner fold are stopped by a halving pruner); a stacking of the 3 best;
  every candidate scored on rows it was not chosen or tuned on.
  With nested CV this runs inside every   outer fold, so the outer score estimates the whole procedure.
- only this module writes `cv_scores.json`
- a model the user asks for (`requested_by_user` in the plan), added to an unchanged plan,
  is fitted alone; the other models' results are reused; not a plan revision

Use from the notebook:

    import modelling as m
    stage = m.ModelStage("/io/<run-id>", models)   # checks the plan, refuses on failure
    stage.explained_variance()                      # optional, before run(): variance per principal component
    table = stage.run()                             # cv_scores.json, oof_predictions.csv
    stage.diagnose("ols")
    stage.choose("stacking", reason="...")
    stage.correlated()                             # pairs that must share an importance group
    stage.importance(groups={...}, reason="...")    # which columns the chosen model relies on
    stage.final_fit()
    stage.score_holdout()                           # only when the design has a holdout
    stage.predict("/workspace/new.csv")             # after final_fit: predictions for rows never seen
"""

import functools
import hashlib
import json
import math
import os
import platform
import re
import shutil
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_pinball_loss,
    mean_poisson_deviance,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)

# The validation-design scripts sit in their own skill, next to this one.
_SKILLS = Path(__file__).resolve().parents[2]
_HERE = _SKILLS / "validation-design" / "scripts"
if not (_HERE / "check_design.py").exists():
    _HERE = next((p.parent for p in _SKILLS.glob("**/check_design.py")), _HERE)
sys.path.insert(0, str(_HERE))
from check_design import TIME_AWARE, Verdict, norm  # noqa: E402
from make_splits import load_table, sha256, time_order  # noqa: E402

# Halving pruner: after inner fold 1, 3, 9, ... an attempt continues only if it is in the
# best third of the attempts checked at that fold; the first attempts are never stopped
PRUNE_REDUCTION = 3
PRUNE_AFTER = 5
DEFAULT_SELECTION_FOLDS = 5   # holdout_only gives no folds; models are compared on these
TOP = 3
MAX_PLAN_VERSIONS = 3         # the original plan plus at most 2 revisions
# free-text reasons in model_plan.json: left out of the fingerprints (not a revision, no refit)
TEXT_FIELDS = {"reason", "loss_reason", "predictors_reason"}
SMEARING_MAX_RESIDUALS = 2000
PAGE = 9                      # residual-vs-predictor plots per diagnostic page

TASKS = {"regression", "count_regression", "forecasting"}
HIGHER_IS_BETTER = {"r2", "explained_variance"}
ROLES = {"reference", "baseline", "candidate"}
FAMILIES = {"linear", "nonlinear"}
LOSSES = {"squared", "absolute", "huber", "quantile", "poisson", "epsilon_insensitive",
          "none", "other"}
P_VS_N = {"well_below", "close", "equal", "above"}

# The loss that matches each metric; a model fitted on another loss needs a stated reason.
MATCHING_LOSS = {
    "rmse": "squared", "mse": "squared", "r2": "squared", "explained_variance": "squared",
    "mae": "absolute", "median_absolute_error": "absolute",
    "huber_loss": "huber", "pinball_loss": "quantile", "poisson_deviance": "poisson",
}
# Back-transforming a transformed outcome: the plain inverse estimates the median; 
# smearing estimates the mean.
NEEDS_SMEARING = {"rmse", "mse", "r2", "explained_variance"}
NEEDS_PLAIN = {"mae", "median_absolute_error", "pinball_loss"}
LINEAR_SCALERS = (StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler)


class PlanRefused(Exception):
    """The plan or the run folder fails a check; nothing was fitted."""

    def __init__(self, failures):
        self.failures = failures
        lines = "\n".join(f"- {f['code']}: {f['message']}" for f in failures)
        super().__init__(f"the model plan was refused; nothing was fitted:\n{lines}")


class Refused(Exception):
    """A step the protocol does not allow at this point."""


#Outcome wrapper


class TransformedOutcome(RegressorMixin, BaseEstimator):
    """Fit on a transformed outcome, predict on the original scale.

    `transformer` is fitted on the training rows only (Yeo-Johnson by default).
    `back="plain"` returns g^-1(prediction), which estimates the median: right for MAE.
    `back="smearing"` returns the mean of g^-1(prediction + e_i) over the training
    residuals e_i, which estimates the mean: right for RMSE. No normality
    is assumed.
    """

    def __init__(self, regressor=None, transformer=None, back="smearing"): # model , transformation, convertion
        self.regressor = regressor
        self.transformer = transformer
        self.back = back

    def fit(self, X, y):
        if self.back not in ("plain", "smearing"):
            raise ValueError("back must be 'plain' or 'smearing'")
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        self.transformer_ = clone(self.transformer) if self.transformer is not None \
            else PowerTransformer(method="yeo-johnson")
        z = self.transformer_.fit_transform(y).ravel() # shape (n,)
        self.regressor_ = clone(self.regressor).fit(X, z)
        resid = z - self.regressor_.predict(X)
        if len(resid) > SMEARING_MAX_RESIDUALS: # randomly sample 2000 residuals if too much data
            rng = np.random.default_rng(0)
            resid = rng.choice(resid, SMEARING_MAX_RESIDUALS, replace=False)
        self.residuals_ = resid
        return self

    def predict(self, X):
        z = np.asarray(self.regressor_.predict(X), dtype=float)
        if self.back == "plain":
            return self.transformer_.inverse_transform(z.reshape(-1, 1)).ravel()
        out = np.empty(len(z))
        for start in range(0, len(z), 500):  # smearing 
            block = z[start:start + 500, None] + self.residuals_[None, :]
            back = self.transformer_.inverse_transform(block.reshape(-1, 1))
            out[start:start + 500] = back.reshape(block.shape).mean(axis=1)
        return out

#Metrics

def metric_function(name, design):
    """The metric as a function (y, prediction) -> number, with its parameters."""
    n = norm(name)
    if n == "rmse":
        return lambda y, p: float(np.sqrt(mean_squared_error(y, p)))
    if n == "mse":
        return lambda y, p: float(mean_squared_error(y, p))
    if n == "mae":
        return lambda y, p: float(mean_absolute_error(y, p))
    if n == "median_absolute_error":
        return lambda y, p: float(median_absolute_error(y, p))
    if n == "r2":
        return lambda y, p: float(r2_score(y, p))
    if n == "explained_variance":
        return lambda y, p: float(explained_variance_score(y, p))
    if n == "mape":
        return lambda y, p: float(mean_absolute_percentage_error(y, p))
    if n == "smape":
        return lambda y, p: float(np.mean(2 * np.abs(np.asarray(y) - np.asarray(p))
                                          / (np.abs(y) + np.abs(p) + 1e-12)))
    if n == "huber_loss":
        delta = float(design["delta"])

        def huber(y, p):
            e = np.abs(np.asarray(y) - np.asarray(p))
            return float(np.mean(np.where(e <= delta, 0.5 * e ** 2, delta * (e - 0.5 * delta))))
        return huber
    if n == "pinball_loss":
        alpha = float(design["quantile"])
        return lambda y, p: float(mean_pinball_loss(y, p, alpha=alpha))
    if n == "poisson_deviance":
        return lambda y, p: float(mean_poisson_deviance(y, np.clip(p, 1e-9, None)))
    raise KeyError(n)


def better(a, b, metric):
    """Whether score a beats score b on this metric."""
    return a > b if norm(metric) in HIGHER_IS_BETTER else a < b


def paired_gap(folds, a, b, metric, higher=None):
    """How much worse a is than b on the same folds (mean of the fold-by-fold differences,
    in the metric's units; positive = a worse) and its standard error, corrected for the
    training rows the folds share: var * (1/k + n_test/n_train).
    `higher`: whether higher is better on this metric (default: the regression list)."""
    if higher is None:
        higher = norm(metric) in HIGHER_IS_BETTER
    sign = -1 if higher else 1
    pairs = [(sign * (f["scores"][a][metric] - f["scores"][b][metric]), f["n_test"] / f["n_train"])
             for f in folds if a in f["scores"] and b in f["scores"] and f.get("n_train")]
    if not pairs:
        return None, None
    d = np.array([p[0] for p in pairs])
    if len(d) < 2:
        return float(d.mean()), None
    ratio = float(np.mean([p[1] for p in pairs]))
    return float(d.mean()), float(math.sqrt((1 / len(d) + ratio) * np.var(d, ddof=1)))


# Inspecting models


def parts(estimator):  
    """The estimator and every estimator nested inside it."""
    found = [estimator]
    for value in estimator.get_params(deep=True).values():
        if isinstance(value, BaseEstimator):
            found.append(value)
    return found


ENSEMBLE_CLASSES = ("VotingClassifier", "VotingRegressor", "StackingClassifier", "StackingRegressor",
                    "BaggingClassifier", "BaggingRegressor")


def is_tabpfn(estimator):
    """True when a TabPFN model (the `tabpfn` package) sits anywhere inside `estimator`."""
    return any(type(part).__module__.split(".")[0] == "tabpfn" for part in parts(estimator))


def is_model_ensemble(estimator):
    """True when `estimator` combines several models (voting, stacking, bagging)."""
    return any(type(part).__name__ in ENSEMBLE_CLASSES for part in parts(estimator))


def final_step(estimator):
    """The model that actually predicts, under pipelines and after outcome wrappers."""
    while True:
        if isinstance(estimator, Pipeline):
            estimator = estimator.steps[-1][1]
        elif isinstance(estimator, (TransformedOutcome, TransformedTargetRegressor)):
            estimator = estimator.regressor
        else:
            return estimator


def seeded(estimator, seed):
    """Every unset random seed set to the design's, so a rerun gives the same numbers. This is for some specific models"""
    est = clone(estimator)
    fixed = {k: seed for k, v in est.get_params(deep=True).items()
             if (k == "random_state" or k.endswith("__random_state")
                 or k == "random_seed" or k.endswith("__random_seed")) and v is None}
    return est.set_params(**fixed) if fixed else est


# The run's own features (feature-engineering stage)

FEATURES_CODE, FEATURES_LIST = "features.py", "features.json"
FEATURES_CHECK, HANDOVER = "features_check.json", "handover.json"
CORR_LIMIT = 0.8  # |Spearman rho| from which two columns must share an importance group 
IMPORTANCE_REPEATS = 5  # shuffles per group and fold
VIF_LIMIT = 10  
FLAGGED = {"not_available", "unsure"}


def load_features_module(run_dir):
    """The run's features.py as the module `features` (the saved model refers to it by that
    name, so the run folder goes on the path). Reloaded when another run's file was loaded."""
    import importlib
    folder = str(Path(run_dir).resolve())
    path = Path(folder) / FEATURES_CODE
    if not path.exists():
        raise Refused(f"{FEATURES_CODE} is not in {folder}")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    mod = sys.modules.get("features")
    if mod is None or Path(getattr(mod, "__file__", "") or "").resolve() != path:
        sys.modules.pop("features", None)
        importlib.invalidate_caches()
        mod = importlib.import_module("features")
    return mod


class Features(TransformerMixin, BaseEstimator):
    """First step of a pipeline: the run's own features (features.py), built from the
    predictors only — the outcome is never passed to them — without the features the leakage
    check dropped. Write it as `m.Features()`; ModelStage sets `run_dir` and `drop`."""

    def __init__(self, run_dir=None, drop=(), inputs=()):
        self.run_dir = run_dir
        self.drop = drop
        self.inputs = inputs

    def _complete(self, X):
        """X with every column the agent's code reads; an input the model does not receive
        (e.g. a column judged not available, needed only by a dropped feature) is empty."""
        X = X.copy()
        self.added_ = [c for c in self.inputs if c not in X.columns]
        for c in self.added_:
            X[c] = np.nan
        return X

    def fit(self, X, y=None):  # y is never given to the agent's code
        if self.run_dir is None:
            raise Refused("m.Features() works only inside ModelStage, which tells it the run folder")
        mod = load_features_module(self.run_dir)
        if isinstance(getattr(mod, "Features", None), type):
            self.impl_ = mod.Features()
            self.impl_.fit(self._complete(X))
        elif callable(getattr(mod, "build", None)):
            self.impl_ = mod.build
        else:
            raise Refused(f"{FEATURES_CODE} must define build(table) or a class Features")
        return self

    def transform(self, X):
        full = self._complete(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            built = self.impl_.transform(full) if hasattr(self.impl_, "transform") else self.impl_(full)
        if not isinstance(built, pd.DataFrame) or len(built) != len(X):
            raise Refused(f"{FEATURES_CODE} must return the table (a DataFrame, same rows) with the new columns")
        gone = [c for c in list(self.drop) + self.added_ if c in built.columns]
        return built.drop(columns=gone)


def uses_features_step(estimator):
    return any(isinstance(p, Features) for p in parts(estimator))


def outside_features_step(estimator):
    """Code from the run's features.py used anywhere but through m.Features() (it would skip
    the dropped features)."""
    found = []
    for part in parts(estimator):
        if type(part).__module__ == "features":
            found.append(type(part).__name__)
        for value in part.get_params(deep=False).values():
            if (callable(value) or isinstance(value, type)) and getattr(value, "__module__", None) == "features":
                found.append(getattr(value, "__name__", repr(value)))
    return sorted(set(found))


def defined_in_notebook(estimator):
    """Functions and classes inside a model that were defined in the notebook itself
    (module `__main__`): the saved model refers to them by name only, so a later notebook
    could not load it. Own code belongs in the run's features.py."""
    found = []
    for part in parts(estimator):
        if type(part).__module__ == "__main__":
            found.append(type(part).__name__)
        for value in part.get_params(deep=False).values():
            if (callable(value) or isinstance(value, type)) and getattr(value, "__module__", None) == "__main__":
                found.append(getattr(value, "__name__", repr(value)))
    return sorted(set(found))


def feature_table(estimator, X):
    """The table the model's own preprocessing receives: X passed through the first steps of
    its pipeline (m.Features() and any step returning a DataFrame), up to the first
    ColumnTransformer, restricted to the columns that transformer selects. Without such
    steps: X itself."""
    from sklearn.compose import ColumnTransformer
    while not isinstance(estimator, Pipeline):
        inner = getattr(estimator, "regressor", None) or getattr(estimator, "estimator", None)
        if inner is None:
            return X
        estimator = inner
    table = X
    for _, step in estimator.steps[:-1]:
        if isinstance(step, ColumnTransformer):
            return table[selected_columns(step, table)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = clone(step).fit_transform(table)
        if not isinstance(out, pd.DataFrame):
            break
        table = out
    return table


def _reducers():
    """Steps that replace the columns by fewer combinations of them (principal components and
    relatives, sklearn.decomposition; PCA is an optional tool)."""
    from sklearn.decomposition import PCA, IncrementalPCA, KernelPCA, TruncatedSVD
    return (PCA, IncrementalPCA, KernelPCA, TruncatedSVD)


def _pipeline_of(estimator):
    """The pipeline inside a model (under outcome wrappers or a calibration wrapper), or None."""
    while not isinstance(estimator, Pipeline):
        inner = getattr(estimator, "regressor", None) or getattr(estimator, "estimator", None)
        if inner is None:
            return None
        estimator = inner
    return estimator


def has_reducer(estimator):
    """Whether the model's pipeline reduces its columns (PCA and relatives) before the final
    estimator."""
    pipe = _pipeline_of(estimator)
    return pipe is not None and any(isinstance(s, _reducers()) for _, s in pipe.steps[:-1])


def model_input(estimator, X):
    """The table the model's final estimator really receives, and whether a reducing step
    (PCA and relatives) made it. With such a step before the final estimator: the pipeline's
    steps up to it, fitted and applied on X, columns named pc1, pc2, ... Without one: the
    table its own preprocessing receives (`feature_table`), as before."""
    pipe = _pipeline_of(estimator)
    if pipe is None or not any(isinstance(s, _reducers()) for _, s in pipe.steps[:-1]):
        return feature_table(estimator, X), False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = clone(Pipeline(pipe.steps[:-1])).fit_transform(X)
    if hasattr(out, "toarray"):
        out = out.toarray()
    out = np.asarray(out, dtype=float)
    return pd.DataFrame(out, index=X.index, columns=[f"pc{i + 1}" for i in range(out.shape[1])]), True


def selected_columns(ct, table):
    """The columns of `table` a ColumnTransformer passes on (named, chosen by a selector, or
    the remainder when it is kept)."""
    chosen = []
    for _, trans, cols in ct.transformers:
        if isinstance(trans, str) and trans == "drop":
            continue
        if callable(cols):
            cols = cols(table)
        if isinstance(cols, str):
            cols = [cols]
        for c in list(cols):
            name = table.columns[c] if isinstance(c, (int, np.integer)) else c
            if name in table.columns and name not in chosen:
                chosen.append(name)
    if not (isinstance(ct.remainder, str) and ct.remainder == "drop"):
        chosen += [c for c in table.columns if c not in chosen]
    return chosen


PENALISED_ALWAYS = {"Ridge", "RidgeCV", "RidgeClassifier", "RidgeClassifierCV", "Lasso", "LassoCV",
                    "ElasticNet", "ElasticNetCV", "LassoLars", "LassoLarsCV", "LassoLarsIC",
                    "MultiTaskLasso", "MultiTaskLassoCV", "MultiTaskElasticNet",
                    "MultiTaskElasticNetCV", "LogisticRegressionCV"}


def is_penalised(estimator):
    """Whether the model that predicts carries a penalty on its coefficients: the path-CV
    and ridge/lasso families always; a logistic (or ordinal) model with a finite C; a model
    with a positive `alpha`. A penalty is the remedy for columns carrying the same
    information, so only unpenalised linear models are refused for VIF > 10"""
    f = final_step(estimator)
    if type(f).__name__ in PENALISED_ALWAYS:
        return True
    params = f.get_params(deep=False) if hasattr(f, "get_params") else {}
    if "C" in params:
        try:
            return math.isfinite(float(params["C"])) and params.get("penalty", "l2") not in (None, "none")
        except (TypeError, ValueError):
            return False
    if "alpha" in params:
        try:
            return float(params["alpha"] or 0) > 0
        except (TypeError, ValueError):
            return False
    return False


def attach_fit_cache(estimator, location):
    """Every pipeline inside the model remembers its fitted preprocessing steps in `location`
    (scikit-learn's Pipeline memory). A step with the
    same settings meeting the same training rows again — every tuning attempt on the same
    fold — is reused instead of refitted. Same results: each fit still sees only its own
    training rows; any change of settings or rows misses the cache and refits. `location` is a
    plain folder name, so a saved model still loads where that folder does not exist (the cache
    is used only while fitting)."""
    for part in parts(estimator):
        if isinstance(part, Pipeline):
            part.memory = location
    return estimator


def vif_of(table):
    """VIF of every numeric column, on the rows where all of them are present.
    Returns ({column: VIF, or "infinite"}, rows used, the columns above VIF_LIMIT)."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    import statsmodels.api as sm
    numeric = [c for c in table.columns if pd.api.types.is_numeric_dtype(table[c])
               and not pd.api.types.is_bool_dtype(table[c])]
    Z0 = table[numeric].astype(float).replace([np.inf, -np.inf], np.nan)
    present = Z0.notna().all(axis=1).to_numpy()
    if len(numeric) < 2 or present.sum() <= len(numeric) + 1:
        return {}, int(present.sum()), []
    Z = sm.add_constant(Z0[present], has_constant="add")
    out, above = {}, []
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, c in enumerate(numeric):
            v = float(variance_inflation_factor(Z.values, i + 1))
            finite = math.isfinite(v) and v < 1e12
            out[c] = round(v, 2) if finite else "infinite"
            if not finite or v > VIF_LIMIT:
                above.append(c)
    return out, int(present.sum()), above


def fingerprint(estimator):
    """A stable text form of the estimator with all its settings, nested ones included.

    Built from `get_params`, never from `repr`: scikit-learn shortens a long repr to about
    700 characters with "..." in the middle (and long lists to 30 items), so a change
    inside a long pipeline would not show."""
    return _settings_text(estimator)


def _settings_text(value):
    if hasattr(value, "get_params") and not isinstance(value, type):
        params = value.get_params(deep=False)
        if isinstance(value, Pipeline):
            params.pop("memory", None)  # the harness's fit cache is not a setting of the model
        inner = ", ".join(f"{k}={_settings_text(params[k])}" for k in sorted(params))
        return f"{type(value).__module__}.{type(value).__qualname__}({inner})"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_settings_text(k)}: {_settings_text(value[k])}"
                               for k in sorted(value, key=repr)) + "}"
    if isinstance(value, (list, tuple)):
        inner = ", ".join(_settings_text(v) for v in value)
        return f"[{inner}]" if isinstance(value, list) else f"({inner})"
    if isinstance(value, (set, frozenset)):
        return "{" + ", ".join(sorted(_settings_text(v) for v in value)) + "}"
    if isinstance(value, np.ndarray):
        digest = hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
        return f"array({value.dtype}, {value.shape}, {digest})"
    if isinstance(value, functools.partial):
        return (f"functools.partial({_settings_text(value.func)}, {_settings_text(value.args)}, "
                f"{_settings_text(value.keywords)})")
    if isinstance(value, type) or (callable(value) and hasattr(value, "__qualname__")):
        return f"{getattr(value, '__module__', '?')}.{value.__qualname__}"
    if hasattr(value, "__dict__") and type(value).__module__ != "builtins":
        # an object without get_params, e.g. make_column_selector: its class and its settings,
        # never Python's default text, which holds the memory address
        attrs = {k: v for k, v in vars(value).items() if not k.startswith("_")}
        try:
            inner = ", ".join(f"{k}={_settings_text(attrs[k])}" for k in sorted(attrs))
        except RecursionError:
            inner = "..."
        return f"{type(value).__module__}.{type(value).__qualname__}({inner})"
    return re.sub(r" at 0x[0-9a-f]+", "", repr(value))


# Plan checks


def _same_value(a, b):
    """A setting on the estimator against the value written in the plan (JSON)."""
    try:
        return bool(a == b) or (isinstance(a, (int, float)) and isinstance(b, (int, float))
                                and math.isclose(a, b))
    except Exception:
        return False


def check_features_use(v, models, predictors, features):
    """The run's features in the models: only through m.Features(), never
    from notebook code; their inputs must reach the pipeline; the files must be the ones
    that went through check_features.py and the leakage check."""
    users = []
    for name, est in models.items():
        if not isinstance(est, BaseEstimator):
            continue
        own = defined_in_notebook(est)
        if own:
            v.fail("defined_in_notebook", f"{name}: {own} defined in the notebook; the saved model "
                   f"could not be loaded later. Your own code goes in the run's {FEATURES_CODE}")
        outside = outside_features_step(est)
        if outside:
            v.fail("features_outside_step", f"{name}: {outside} from {FEATURES_CODE} used directly; "
                   "the features enter a model only through m.Features(), first in its pipeline")
        if uses_features_step(est):
            users.append(name)
    if not users or not features:
        return
    for failure in features.get("failures") or []:
        v.fail(failure["code"], failure["message"])
    for f, inputs in (features.get("built_from") or {}).items():
        if f not in (features.get("used") or []):
            continue  # a dropped feature: its inputs need not reach the model
        missing = [c for c in inputs if c not in predictors]
        if missing:
            v.fail("feature_input_not_predictor", f"feature {f!r} is built from {missing}, which "
                   f"`predictors` does not list, so m.Features() never receives them")


def check_plan(plan, models, design, scope, scan, columns, stage=None, leakage=None, features=None):
    """Every protocol check on the plan, in one pass. Returns a Verdict.
    `stage`: the stage class whose task checks apply (ModelStage = regression).
    `leakage`: the report's leakage section (leakage-check), when it has been filled.
    `features`: what ModelStage found about the run's features (`_features_state`)."""
    stage = stage or ModelStage
    v = Verdict()
    outcome = (scope or {}).get("outcome_column") or (scan.get("target") or {}).get("column")
    task = norm((scope or {}).get("task_type") or (scan.get("target") or {}).get("task_type"))
    primary = norm(design.get("primary_metric"))
    #checking task and metric
    stage.check_task(v, task, design, scope, scan)
    for metric in [primary] + [norm(m) for m in design.get("secondary_metrics") or []]:
        try:
            stage.metric_function(metric, design)
        except KeyError:
            v.fail("metric_not_computable",
                   f"`{metric}` is not computed by this module; nothing can be scored on it")
    #checking predictors
    predictors = plan.get("predictors")
    if not isinstance(predictors, list) or not predictors:
        v.fail("no_predictors", "`predictors` must list the columns the models use")
        predictors = []
    for col in predictors:
        if col not in columns:
            v.fail("unknown_predictor", f"predictor {col!r} is not a column of the dataset")
        if col == outcome:
            v.fail("outcome_as_predictor", f"{col!r} is the outcome and cannot be a predictor")
    judged = {c.get("column"): c.get("verdict") for c in (leakage or {}).get("columns") or []
              if isinstance(c, dict)}
    for col in predictors:
        if judged.get(col) == "not_available":
            v.fail("leakage_predictor", f"{col!r} was judged not available at the moment of "
                   "prediction (the report's leakage section) and cannot be a predictor")
    if len(set(predictors)) != len(predictors):
        v.fail("repeated_predictor", "a column is listed twice in `predictors`")
    check_features_use(v, models, predictors, features)
    if not isinstance(plan.get("predictors_reason"), str) or len(plan["predictors_reason"].strip()) < 20:
        v.fail("no_predictors_reason",
               "`predictors_reason` must say why these columns, and why any column is left out")
    # n > p 
    pvn = plan.get("p_vs_n") if isinstance(plan.get("p_vs_n"), dict) else {}
    verdict = norm(pvn.get("verdict"))
    if verdict not in P_VS_N or not isinstance(pvn.get("reason"), str) or not pvn["reason"].strip():
        v.fail("no_p_vs_n_verdict",
               "`p_vs_n` needs your `verdict` (well_below, close, equal or above) and a "
               "`reason`: how the number of predictors compares with the training rows")

    entries = plan.get("models")
    if not isinstance(entries, list) or not entries:
        v.fail("no_models", "`models` must list the slate")
        return v
    names = [e.get("name") for e in entries if isinstance(e, dict)]
    if len(set(names)) != len(names) or None in names:
        v.fail("bad_model_names", "every model needs a unique `name`")
    if "stacking" in names:
        v.fail("reserved_name", "`stacking` is built by the module from the 3 best; do not list it")
    missing = set(names) - set(models)
    extra = set(models) - set(names)
    if missing:
        v.fail("model_not_supplied", f"in the plan but not passed to ModelStage: {sorted(missing)}")
    if extra:
        v.fail("model_not_in_plan", f"passed to ModelStage but not in the plan: {sorted(extra)}")
    # dummyregressor reference, linear baseline, non-linear candidate
    roles = {}
    for e in entries:
        if not isinstance(e, dict) or e.get("name") not in models:
            continue
        name, est = e["name"], models[e["name"]]
        role, family, loss = norm(e.get("role")), norm(e.get("family")), norm(e.get("loss"))
        roles.setdefault(role, []).append(name)
        if role not in ROLES:
            v.fail("bad_role", f"{name}: `role` must be reference, baseline or candidate")
        if family not in FAMILIES:
            v.fail("bad_family", f"{name}: `family` must be linear or nonlinear")
        if not isinstance(e.get("reason"), str) or len(e["reason"].strip()) < 10:
            v.fail("no_model_reason", f"{name}: `reason` must say why this model is on the slate")
        request = e.get("requested_by_user")
        if request is not None and (not isinstance(request, str) or len(request.strip()) < 3
                                    or role != "candidate"):
            v.fail("bad_addition", f"{name}: `requested_by_user` holds the user's request in their "
                   "words, and only for a candidate the user asked for")
        if not isinstance(est, BaseEstimator) or not hasattr(est, "fit"):
            v.fail("not_an_estimator", f"{name}: the object passed is not a scikit-learn style estimator")
            continue
        # TabPFN is a candidate on its own, never a member of an ensemble 
        if is_tabpfn(est) and is_model_ensemble(est):
            v.fail("tabpfn_in_ensemble",
                   f"{name}: TabPFN inside a voting, stacking or bagging model; TabPFN is never part "
                   "of an ensemble. List it as a model on its own")
        # reference type, loss, outcome transformations: they differ by task
        stage.check_model(v, name, e, est, role, loss, primary)
    # settings the user fixed: set on the model, never searched
        fixed = e.get("fixed_by_user")
        if fixed is not None:
            if not isinstance(fixed, dict) or not fixed:
                v.fail("bad_fixed_by_user", f"{name}: `fixed_by_user` maps each setting the user "
                       "fixed to its value")
                fixed = {}
            params = est.get_params(deep=True)
            for pname, value in fixed.items():
                if pname not in params:
                    v.fail("unknown_parameter", f"{name}: fixed_by_user `{pname}` is not a parameter "
                           "of the estimator (use the full nested name)")
                elif not _same_value(params[pname], value):
                    v.fail("fixed_setting_not_set", f"{name}: the user fixed `{pname}` = {value!r}, "
                           f"but the model has {params[pname]!r}")
                if pname in (e.get("search_space") or {}):
                    v.fail("fixed_setting_tuned", f"{name}: the user fixed `{pname}`; leave it out "
                           "of `search_space`")
    # hyperparameter search spaces
        space = e.get("search_space") or {}
        if not isinstance(space, dict):
            v.fail("bad_search_space", f"{name}: `search_space` must be an object")
            continue
        params = est.get_params(deep=True)
        for pname, spec in space.items():
            where = f"{name}: search_space `{pname}`"
            if pname not in params:
                v.fail("unknown_parameter", f"{where} is not a parameter of the estimator "
                       "(use the full nested name, e.g. `svr__C` inside a pipeline)")
            kind = spec.get("type") if isinstance(spec, dict) else None
            if kind in ("float", "int"):
                lo, hi = spec.get("low"), spec.get("high")
                if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (lo, hi)) or not lo < hi:
                    v.fail("bad_range", f"{where}: needs numbers `low` < `high`")
                elif spec.get("log") and lo <= 0:
                    v.fail("bad_range", f"{where}: a log range needs `low` > 0")
            elif kind == "categorical":
                if not isinstance(spec.get("choices"), list) or len(spec["choices"]) < 2:
                    v.fail("bad_range", f"{where}: needs at least 2 `choices`")
            else:
                v.fail("bad_range", f"{where}: `type` must be float, int or categorical")

    if len(roles.get("reference", [])) != 1:
        v.fail("no_reference", f"the slate needs exactly one reference: {stage.REFERENCE}, "
               "so every other number can be read against zero skill")
    baselines = [n for n in roles.get("baseline", [])
                 if norm(next(e for e in entries if e.get("name") == n).get("family")) == "linear"]
    nonlinear = [e["name"] for e in entries if isinstance(e, dict)
                 and norm(e.get("role")) == "candidate" and norm(e.get("family")) == "nonlinear"]
    if not nonlinear:
        v.fail("no_nonlinear", "the slate needs at least one non-linear candidate")
    # which baseline, and when it must be penalised: they differ by task
    stage.check_baselines(v, baselines, models, verdict, task)
    return v

# The model stage

class ModelStage:
    """One run folder's model stage. Constructing it already checks everything. No training yet, fitting waits."""

    # What differs by task. This class is regression; the classification module subclasses
    # it and replaces these. Below this section everything is shared, except what
    # classification also replaces: `_inner` (stratified folds), `_stack` (its own
    # combiner), `run` (adds the ROC and precision-recall curves) and the diagnostics
    # (`diagnose`, `_draw`, `_keep_plots`: probabilities, not residuals of numbers).

    TASKS = TASKS
    HIGHER_IS_BETTER = HIGHER_IS_BETTER
    REFERENCE = "the mean (or median) predictor"
    metric_function = staticmethod(metric_function)

    @staticmethod
    def check_task(v, task, design, scope, scan):
        """The task, and anything the design or the scope contract must hold for it."""
        if task not in TASKS:
            v.fail("not_regression", f"this module covers regression only; the task is {task!r}")

    @staticmethod
    def check_model(v, name, e, est, role, loss, primary):
        """The plan checks on one model that depend on the task: reference type, loss,
        and how a transformed outcome is brought back."""
        if role == "reference":
            if not isinstance(final_step(est), DummyRegressor):
                v.fail("reference_not_dummy",
                       f"{name}: the reference must be a DummyRegressor (mean or median predictor)")
        else:
            if loss not in LOSSES:
                v.fail("no_loss", f"{name}: `loss` must be one of {sorted(LOSSES)}")
            elif loss != MATCHING_LOSS.get(primary) and not (
                    isinstance(e.get("loss_reason"), str) and e["loss_reason"].strip()):
                v.fail("loss_differs_without_reason",
                       f"{name}: fitted on `{loss}` loss while the primary metric is `{primary}`; "
                       "state why in `loss_reason`")

        for part in parts(est):
            if isinstance(part, TransformedOutcome):
                if primary in NEEDS_SMEARING and part.back != "smearing":
                    v.fail("back_transform_mismatch",
                           f"{name}: the primary `{primary}` scores means, so a transformed "
                           "outcome must be back-transformed with back='smearing'")
                if primary in NEEDS_PLAIN and part.back != "plain":
                    v.fail("back_transform_mismatch",
                           f"{name}: the primary `{primary}` scores medians or quantiles, so a "
                           "transformed outcome must be back-transformed with back='plain'")
            if isinstance(part, TransformedTargetRegressor) and primary in NEEDS_SMEARING:
                linear = (part.transformer is None and part.func is None) or isinstance(
                    part.transformer, LINEAR_SCALERS)
                if not linear:
                    v.fail("back_transform_mismatch",
                           f"{name}: TransformedTargetRegressor back-transforms with the plain "
                           "inverse, which estimates the median; for a mean-scoring primary use "
                           "modelling.TransformedOutcome(back='smearing')")

    @staticmethod
    def check_baselines(v, baselines, models, verdict, task):
        """`baselines`: the plan's linear models with role baseline."""
        if not baselines:
            v.fail("no_baseline", "the slate needs a linear baseline (multiple linear regression, "
                   "or a penalised one when p is close to or above n)")
        if verdict in {"close", "equal", "above"}:
            for n in baselines:
                # penalised, or least squares on principal components 
                if n in models and type(final_step(models[n])) is LinearRegression \
                        and not has_reducer(models[n]):
                    v.fail("plain_ols_with_many_predictors",
                           f"{n}: your verdict says p is {verdict} n, so the baseline must be "
                           "penalised (Ridge, Lasso, Elastic-Net) or fitted on principal "
                           "components (a PCA step in its pipeline), not plain least squares "
                           "on the columns")

    def _fit(self, est, rows, decide=False):
        """A fresh copy of `est` fitted on these rows. `decide`: the fit that is scored or
        delivered (outer folds, final model), where classification also sets its cutoff."""
        return clone(est).fit(self.X.iloc[rows], self.y[rows])

    def _decision(self, fitted):
        """What a fitted model decided beyond its settings (a cutoff, class weights), for
        cv_scores.json; None for regression."""
        return None

    def _read_outcome(self):
        """The outcome as the models see it: numbers."""
        return self.df[self.outcome].to_numpy(dtype=float)

    def _tuning_metric(self):
        """The metric that scores each tuning attempt and ranks the 3 best: the primary."""
        return self.primary

    def _predict(self, fitted, X):
        """What a fitted model gives for rows X; the metrics are computed on it."""
        return fitted.predict(X)

    def _oof_rows(self, f, name, rows, pred):
        """Lines of oof_predictions.csv for one model on one fold's validation rows."""
        return [{"row": int(r), "fold": f["fold"], "repeat": f["repeat"], "candidate": name,
                 "y": float(self.y[r]), "prediction": float(p)} for r, p in zip(rows, pred)]

    def _stack_weights(self, fitted):
        """The stacking's weights per member, or None for any other model."""
        if not isinstance(fitted, StackingRegressor):
            return None
        return dict(zip([n for n, _ in fitted.estimators],
                        np.round(fitted.final_estimator_.coef_, 4).tolist()))

    def _harness_files(self):
        """The code that produces the scores; its SHA-256 goes into cv_scores.json."""
        return [__file__, sys.modules["make_splits"].__file__]

    def _higher(self, metric):
        return norm(metric) in self.HIGHER_IS_BETTER

    # Shared by every task from here on

    def __init__(self, run_dir, models):
        self.dir = Path(run_dir)
        self.models = dict(models)
        self.design_path = self.dir / "design.json"
        self.plan_path = self.dir / "model_plan.json"
        failures = []

        def load(name, required=True):
            path = self.dir / name
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                if required:
                    failures.append({"code": "missing_file", "message": f"{name} is not in {self.dir}"})
            except json.JSONDecodeError as exc:
                failures.append({"code": "bad_json", "message": f"{name} is not valid JSON: {exc}"})
            return None

        self.design = load("design.json")
        self.splits = load("splits.json")
        self.scan = load("scan.json")
        self.scope = load("scope_contract.json", required=False)
        self.plan = load("model_plan.json")
        if failures:
            self._log("check_plan", ok=False, failures=failures)
            raise PlanRefused(failures)

        # The design and the data must be the ones the folds were built from.
        if sha256(self.design_path) != self.splits["design"]["sha256"]:
            failures.append({"code": "design_changed",
                             "message": "design.json changed after splits.json was built; the "
                                        "design was not committed before fitting"})
        committed = self.splits.get("scope")
        if committed:
            path = self.dir / "scope_contract.json"
            if not path.exists() or sha256(path) != committed["sha256"]:
                failures.append({"code": "scope_changed",
                                 "message": "scope_contract.json changed after splits.json was "
                                            "built; the scope was not committed before fitting"})
        data_path = Path(self.splits["dataset"]["path"])
        if not data_path.exists():
            failures.append({"code": "data_missing", "message": f"the dataset {data_path} is not there"})
        elif sha256(data_path) != self.splits["dataset"]["sha256"]:
            failures.append({"code": "data_changed",
                             "message": "the dataset is not the file the folds were built from"})
        tuning = self.design.get("tuning") or {}
        budget = tuning.get("budget")
        if norm(tuning.get("mode")) != "none" and (
                not isinstance(budget, int) or isinstance(budget, bool) or budget < 1):
            failures.append({"code": "budget_not_a_number",
                             "message": f"tuning.budget must be a whole number of trials, got {budget!r}"})
        if failures:
            self._log("check_plan", ok=False, failures=failures)
            raise PlanRefused(failures)

        self.df = load_table(data_path)
        self.outcome = self.splits["outcome_column"]
        try:
            report = json.loads((self.dir / "report.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            report = {}
        report = report if isinstance(report, dict) else {}
        self.features = self._features_state(report)
        for est in self.models.values():
            if isinstance(est, BaseEstimator):
                for part in parts(est):
                    if isinstance(part, Features):
                        part.run_dir = str(self.dir)
                        part.drop = tuple(sorted(self.features["dropped"]))
                        part.inputs = tuple(sorted({c for cols in self.features["built_from"].values()
                                                    for c in cols}))
        if (self.dir / FEATURES_CODE).exists() and str(self.dir.resolve()) not in sys.path:
            sys.path.insert(0, str(self.dir.resolve()))  # a later notebook can load the saved model
        v = check_plan(self.plan, self.models, self.design, self.scope, self.scan,
                       list(self.df.columns), stage=type(self), leakage=report.get("leakage"),
                       features=self.features)
        if v.passed:
            self.holdout = np.array(self.splits["holdout"]["indices"], dtype=int)
            self.used = self._used_rows()
            if self.df[self.outcome].iloc[np.concatenate([self.used, self.holdout])].isna().any():
                v.fail("outcome_missing", "the outcome is missing in rows used for fitting or "
                       "scoring; decide what to do with them in the design")
            else:
                self.y = self._read_outcome()
        if v.passed:
            self._check_vif(v)
        self._log("check_plan", ok=v.passed, failures=v.failures,
                  features_used=self.features["used"], features_dropped=self.features["dropped"])
        if not v.passed:
            raise PlanRefused(v.failures)

        self.entries = {e["name"]: e for e in self.plan["models"]}
        self.reference = next(n for n, e in self.entries.items() if norm(e["role"]) == "reference")
        self.baselines = {n for n, e in self.entries.items() if norm(e["role"]) == "baseline"}
        self.X = self.df[self.plan["predictors"]]
        self.seed = int(self.design["random_seed"])
        self.primary = norm(self.design["primary_metric"])
        self.metrics = [self.primary] + [norm(m) for m in self.design.get("secondary_metrics") or []]
        self.tuning_metric = self._tuning_metric()
        self.score_fn = self.metric_function(self.tuning_metric, self.design)
        self.time_aware = norm(self.design["scheme"]) in TIME_AWARE
        self.mode = norm((self.design.get("tuning") or {}).get("mode"))
        self.budget, self.budget_note = self._budget()
        self.models = {n: seeded(est, self.seed) for n, est in self.models.items()}
        # fitted preprocessing remembered per training part (scratch space, wiped with /tmp)
        import tempfile
        self.cache_dir = tempfile.mkdtemp(prefix="harness-fit-cache-")
        self.models = {n: attach_fit_cache(est, self.cache_dir) for n, est in self.models.items()}
        self.choice = None
        self.final_model = None
        self._final_level = None
        self._scored = False
        print(f"plan accepted: {len(self.models)} models, primary {self.primary}, "
              f"tuning {self.mode}, " +
              (f"budget {self.budget} trials per model" if self.budget else "no search"))
        if self.features["listed"]:
            print(f"features m.Features() builds: {self.features['used']}"
                  + (f"; left out: {self.features['dropped']}" if self.features["dropped"] else ""))
        self._load_previous()

    def _features_state(self, report):
        """The run's features (feature-engineering) and which of them the models may use:
        those checked by check_features.py, handed to the independent check unchanged, and
        flagged neither by you nor by the reviewer, nor built from a column judged not
        available. Every other listed feature is dropped: a flagged or
        unsure feature reaches no model). Problems are returned, refused only when a model
        uses m.Features()."""
        state = {"listed": [], "used": [], "dropped": {}, "built_from": {}, "failures": []}
        path = self.dir / FEATURES_LIST
        if not path.exists():
            return state

        def fail(code, message):
            state["failures"].append({"code": code, "message": message})

        try:
            listed = json.loads(path.read_text(encoding="utf-8")).get("features")
        except (OSError, json.JSONDecodeError, AttributeError):
            fail("bad_features_json", f"{FEATURES_LIST} is not valid; run check_features.py")
            return state
        listed = [f for f in listed or [] if isinstance(f, dict) and isinstance(f.get("name"), str)]
        state["listed"] = [f["name"] for f in listed]
        state["built_from"] = {f["name"]: list(f.get("built_from") or []) for f in listed}
        if not listed:
            return state
        code = self.dir / FEATURES_CODE
        current = {"features_py": sha256(code) if code.exists() else None, "features_json": sha256(path)}

        def read(name):
            try:
                return json.loads((self.dir / name).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None

        check = read(FEATURES_CHECK)
        if not check or not check.get("ok"):
            fail("features_not_checked", f"{FEATURES_CHECK} is missing or not passed: run "
                 "check_features.py before the leakage check")
        elif check.get("sha256") != current:
            fail("features_changed", f"{FEATURES_CODE} or {FEATURES_LIST} changed after check_features.py")
        hand = read(HANDOVER)
        handed = (hand or {}).get("features") or {}
        if hand and handed.get("names") and handed.get("sha256") != current:
            fail("features_changed", f"{FEATURES_CODE} or {FEATURES_LIST} changed after the leakage "
                 "check; the features never change once they have been reviewed")
        reviewer = handed.get("reviewer_verdicts") or {}
        leak = (report or {}).get("leakage") or {}
        judged = {c.get("column"): c.get("verdict") for c in leak.get("columns") or [] if isinstance(c, dict)}
        for name in state["listed"]:
            if not hand:
                why = "not through the leakage check (no hand-over to the independent check)"
            elif name not in (handed.get("names") or []):
                why = "not handed over to the independent check"
            elif name not in reviewer:
                why = "the independent check gave no verdict on it"
            elif reviewer[name] in FLAGGED:
                why = f"the independent check judged it {reviewer[name]}"
            elif judged.get(name) in FLAGGED:
                why = f"your leakage check judged it {judged[name]}"
            else:
                bad = [c for c in state["built_from"][name] if judged.get(c) == "not_available"]
                why = f"built from {bad}, judged not available" if bad else None
            if why:
                state["dropped"][name] = why
            else:
                state["used"].append(name)
        return state

    def _check_vif(self, v):
        """Unpenalised linear models: VIF of every numeric column the model receives (the
        run's features included), on the rows used for fitting; above VIF_LIMIT is refused
        before fitting. Penalised linear models are not refused: the penalty is the remedy;
        their VIF is still shown by diagnose()."""
        X = self.df[self.plan["predictors"]].iloc[self.used]
        for e in self.plan["models"]:
            if norm(e.get("family")) != "linear" or norm(e.get("role")) == "reference":
                continue
            if is_penalised(self.models[e["name"]]):
                continue
            try:
                # after a PCA step the model receives components: their VIF is what counts
                vif, _, above = vif_of(model_input(self.models[e["name"]], X)[0])
            except Exception as exc:
                v.fail("features_failed", f"{e['name']}: building its columns failed: "
                       f"{type(exc).__name__}: {exc}")
                continue
            if above:
                v.fail("vif_above_10", f"{e['name']}: VIF above {VIF_LIMIT} for "
                       + ", ".join(f"{c} ({vif[c]})" for c in above)
                       + "; these columns carry the same information: leave some out, "
                         "penalise the model, or keep them for the non-linear models")

    def _load_previous(self):
        """Scores of an earlier run() of this same plan, on the same design, data and
        harness code, so choosing and refitting can happen in a later notebook, and run()
        again, without fitting everything again."""
        path = self.dir / "cv_scores.json"
        if not path.exists() or not (self.dir / "oof_predictions.csv").exists():
            return
        cv = json.loads(path.read_text(encoding="utf-8"))
        if cv.get("plan_fingerprint") != self._plan_fingerprint():
            return
        if any(cv.get(k) != v for k, v in self._context().items()):
            return
        self.cv = cv
        self.table_ = pd.DataFrame(cv["table"]).set_index("model")
        self.oof = pd.read_csv(self.dir / "oof_predictions.csv")
        if cv.get("choice"):
            self.choice = cv["choice"]
        self._scored = True
        print(f"scores of this plan loaded from cv_scores.json (plan version {cv['plan_version']}); "
              "run() returns them without refitting, run(refit=True) recomputes them")

    # Helpers functions

    def _log(self, source, **fields):
        """One line in check_log.jsonl, next to the design."""
        path = self.dir / "check_log.jsonl"
        attempt = 1
        if path.exists():
            with path.open(encoding="utf-8") as handle:
                attempt += sum(1 for line in handle if line.strip())
        # which notebook started this, as the run_notebook.py tool says; None = not started by the tool
        record = {"attempt": attempt,
                  "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "source": source, "notebook": os.environ.get("HARNESS_NOTEBOOK"), **fields}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")

    def _log_lines(self, source):
        path = self.dir / "check_log.jsonl"
        if not path.exists():
            return []
        lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        return [l for l in lines if l.get("source") == source]

    def _used_rows(self):
        """Every row that may be fitted on: not the holdout, not dropped; in time order if needed."""
        gone = set(self.splits["holdout"]["indices"]) | set(self.splits["dropped_rows"]["rows"]) \
            | set((self.splits.get("excluded_rows") or {}).get("rows", []))
        if norm(self.design["scheme"]) in TIME_AWARE and self.design.get("time_column"):
            order = time_order(self.df, self.design["time_column"])
        else:
            order = np.arange(len(self.df))
        return np.array([r for r in order if r not in gone], dtype=int)

    def _budget(self):
        if self.mode == "none":
            return 0, "tuning.mode is none: no hyperparameter search"
        return self.design["tuning"]["budget"], "from tuning.budget"

    def _inner(self, rows):
        """Selection folds inside a set of training rows (nested CV, and the final refit)."""
        k = int((self.design.get("tuning") or {}).get("inner_folds") or DEFAULT_SELECTION_FOLDS)
        splitter = TimeSeriesSplit(n_splits=k) if self.time_aware else \
            KFold(n_splits=k, shuffle=True, random_state=self.seed)
        return [(rows[a], rows[b]) for a, b in splitter.split(rows)]

    def _selection_splits(self):
        """Where models are compared when there is no outer loop."""
        folds = self.splits.get("folds") or []
        if folds:
            return [(np.array(f["train"]), np.array(f["test"])) for f in folds], "the folds of splits.json"
        return self._inner(self.used), f"{len(self._inner(self.used))} folds built over the non-holdout rows"

    def _cv(self, est, splits):
        """Mean tuning-metric score of one estimator over a set of splits."""
        scores = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for tr, va in splits:
                fitted = self._fit(est, tr)
                scores.append(self.score_fn(self.y[va], self._predict(fitted, self.X.iloc[va])))
        return float(np.mean(scores))

    def _suggest(self, trial, space):
        params = {}
        for pname, spec in space.items():
            if spec["type"] == "float":
                params[pname] = trial.suggest_float(pname, spec["low"], spec["high"], log=bool(spec.get("log")))
            elif spec["type"] == "int":
                params[pname] = trial.suggest_int(pname, int(spec["low"]), int(spec["high"]), log=bool(spec.get("log")))
            else:
                params[pname] = trial.suggest_categorical(pname, spec["choices"])
        return params

    def _stack(self, members, tuned):
        return StackingRegressor(
            [(n, clone(tuned[n])) for n in members],
            final_estimator=LinearRegression(positive=True, fit_intercept=False),
            cv=KFold(n_splits=DEFAULT_SELECTION_FOLDS, shuffle=True, random_state=self.seed))

    # The procedure

    def _procedure(self, rows, splits, start=None, only=None):
        """Every model searched with the full budget -> 3 best -> stacking, on these rows and splits only.
        `start`: an earlier fold record on the same splits; its models are taken as they are and
        only the models it lacks are fitted (a model the user asked for). `only`: fit just these."""
        import optuna
        optuna.logging.set_verbosity(optuna.logging.ERROR)  # failures are kept in out["errors"]
        direction = "maximize" if self._higher(self.tuning_metric) else "minimize"
        out = {"selection": {}, "params": {}, "trials": {}, "pruned": {}, "errors": {}}
        if start:
            for key, src in [("selection", "selection_scores"), ("params", "params"),
                             ("trials", "trials"), ("pruned", "pruned"), ("errors", "errors")]:
                out[key] = {n: v for n, v in (start.get(src) or {}).items() if n != "stacking"}
        known = set(out["selection"]) | set(out["trials"]) | set(out["errors"])

        def objective(name):
            est, space = self.models[name], self.entries[name].get("search_space") or {}

            def run_trial(trial):
                params = self._suggest(trial, space) # asking Optuna to suggest hyperpar.
                model = clone(est).set_params(**params)
                scores = []
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        for step, (tr, va) in enumerate(splits, 1):
                            fitted = self._fit(model, tr)
                            scores.append(self.score_fn(self.y[va], self._predict(fitted, self.X.iloc[va])))
                            if step == len(splits):
                                break
                            # the running mean on the same inner folds, compared across attempts
                            trial.report(float(np.mean(scores)), step)
                            if trial.should_prune() and trial.number >= PRUNE_AFTER:
                                raise optuna.TrialPruned()
                except optuna.TrialPruned:
                    raise
                except Exception as exc:  # a failing setting is dropped, not fatal
                    out["errors"][name] = f"{type(exc).__name__}: {exc}"
                    raise
                return float(np.mean(scores))
            return run_trial

        for name, est in self.models.items(): #name and actual estimator
            if name in known or (only is not None and name not in only):  # already fitted, or not needed
                continue
            space = self.entries[name].get("search_space") or {} #takes hyperparametrs
            if not space or self.budget == 0: # case of no hyperparameters or zero evaluations
                try:
                    out["selection"][name] = self._cv(est, splits)
                    out["params"][name], out["trials"][name] = {}, 0
                except Exception as exc:
                    out["errors"][name] = f"{type(exc).__name__}: {exc}"
                continue
            study = optuna.create_study(
                direction=direction,
                sampler=optuna.samplers.TPESampler(seed=self.seed),
                pruner=optuna.pruners.SuccessiveHalvingPruner(min_resource=1,
                                                              reduction_factor=PRUNE_REDUCTION))
            study.optimize(objective(name), n_trials=self.budget, n_jobs=1, catch=(Exception,))
            states = [t.state for t in study.trials]
            out["trials"][name] = len(states)
            out["pruned"][name] = states.count(optuna.trial.TrialState.PRUNED)
            if optuna.trial.TrialState.COMPLETE in states:
                out["selection"][name] = float(study.best_value)
                out["params"][name] = dict(study.best_params)

        # the stacking's members: never the reference, never TabPFN (the next best takes its place)
        ranked = sorted((n for n in out["selection"]
                         if n != self.reference and not is_tabpfn(self.models[n])),
                        key=lambda n: out["selection"][n], reverse=direction == "maximize") #sort by asc or desc depending on metric (R^2 vs MSE/MAE/..)
        out["top3"] = ranked[:TOP]

        out["candidates"] = {n: clone(self.models[n]).set_params(**out["params"][n])
                             for n in out["selection"]}
        if len(out["top3"]) >= 2 and not self.time_aware:
            stack = self._stack(out["top3"], out["candidates"]) # stacking
            same = start and start.get("top3") == out["top3"] and \
                "stacking" in (start.get("selection_scores") or {})
            try:
                out["selection"]["stacking"] = start["selection_scores"]["stacking"] if same \
                    else self._cv(stack, splits)
                out["candidates"]["stacking"] = stack
            except Exception as exc:
                out["errors"]["stacking"] = f"{type(exc).__name__}: {exc}"
        out["pick"] = (max if direction == "maximize" else min)( # choose the best scoring model
            (n for n in out["selection"] if n != self.reference), key=lambda n: out["selection"][n],
            default=None)
        return out

    def _score_rows(self, est, tr, te):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = self._fit(est, tr, decide=True)
            pred = self._predict(fitted, self.X.iloc[te])
        scores = {m: self.metric_function(m, self.design)(self.y[te], pred) for m in self.metrics}
        return pred, scores, self._stack_weights(fitted), self._decision(fitted)

    @staticmethod
    def _without_text(entry):
        """A plan entry without its free-text reasons: rewording a reason changes nothing
        that is fitted, so it is neither a revision nor a reason to refit.
        The plan checks still require the reasons."""
        return {k: v for k, v in entry.items() if k not in TEXT_FIELDS}

    def _plan_fingerprint(self, names=None):
        """The plan and every estimator's settings, without the free-text reasons; with
        `names`, only those models."""
        plan = self.plan if names is None else \
            dict(self.plan, models=[e for e in self.plan["models"] if e["name"] in names])
        plan = dict(self._without_text(plan),
                    p_vs_n=self._without_text(plan.get("p_vs_n") or {}),
                    models=[self._without_text(e) for e in plan["models"]])
        text = json.dumps(plan, sort_keys=True) + "".join(
            f"{n}={fingerprint(self.models[n])}" for n in sorted(names or self.models))
        return hashlib.sha256(text.encode()).hexdigest()

    def _base_fingerprint(self):
        """The plan without the models the user asked for: what counts as a plan version."""
        return self._plan_fingerprint([n for n, e in self.entries.items() if not e.get("requested_by_user")])

    def _model_fingerprints(self):
        return {n: hashlib.sha256((json.dumps(self._without_text(self.entries[n]), sort_keys=True)
                                   + fingerprint(self.models[n])).encode()).hexdigest()
                for n in self.models}

    def _context(self):
        """What must be unchanged for earlier results to be reused."""
        return {"design_sha256": self.splits["design"]["sha256"],
                "dataset_sha256": self.splits["dataset"]["sha256"],
                "harness_sha256": {Path(f).name: sha256(Path(f)) for f in self._harness_files()},
                "predictors": self.plan["predictors"],
                "features_sha256": {name: sha256(self.dir / name) if (self.dir / name).exists() else None
                                    for name in (FEATURES_CODE, FEATURES_LIST)}}

    def _reuse(self):
        """(earlier scores, models to fit, models reused). The run scored last, on the same
        design, data, harness code and predictors: a model whose plan entry and settings
        are unchanged keeps its results, and only the new or changed models are fitted.
        Each model is tuned on its own (own study, same seed, same
        folds), so its results do not depend on the others; the 3 best and the stacking
        are worked out again. Otherwise (None, every model, [])."""
        everything = (None, list(self.models), [])
        path = self.dir / "cv_scores.json"
        if not path.exists() or not (self.dir / "oof_predictions.csv").exists():
            return everything
        prev = json.loads(path.read_text(encoding="utf-8"))
        if any(prev.get(k) != v for k, v in self._context().items()):
            return everything
        old, now = prev.get("model_fingerprints") or {}, self._model_fingerprints()
        reused = [n for n in now if old.get(n) == now[n]]
        if not reused:
            return everything
        return prev, [n for n in now if n not in reused], reused

    @staticmethod
    def _keep_only(fold, keep):
        """An earlier fold record cut down to the models kept; its stacking only if all 3
        members are kept (otherwise it is built and scored again)."""
        names = set(keep)
        if fold.get("top3") and all(n in names for n in fold["top3"]):
            names.add("stacking")
        out = dict(fold)
        for key in ("selection_scores", "params", "trials", "pruned", "errors", "scores", "decisions"):
            if isinstance(fold.get(key), dict):
                out[key] = {n: v for n, v in fold[key].items() if n in names}
        if "stacking" not in names:
            out["stacking_weights"] = None
        return out

    def _already_scored(self, refit=False):
        return self._scored and not refit

    def run(self, refit=False):
        """The whole procedure; writes cv_scores.json and oof_predictions.csv.
        Only the models that are new or changed since the last run are fitted; the others'
        results are reused (same folds, seed and budget). Models the user asked for, added
        to an unchanged plan, are not a plan revision; any other change is. A plan already scored
        on the same design, data and harness code is not fitted again: run() returns its
        table; run(refit=True) recomputes it."""
        if self._already_scored(refit):
            print("already computed for this plan, design and data: scores loaded, nothing "
                  "refitted", flush=True)
            return self.table_
        fp, base = self._plan_fingerprint(), self._base_fingerprint()
        earlier = []
        for line in self._log_lines("model_procedure"):
            key = line.get("base_fingerprint") or line.get("plan_fingerprint")
            if key not in earlier:
                earlier.append(key)
        if base not in earlier and len(earlier) >= MAX_PLAN_VERSIONS:
            raise Refused(f"this would be plan version {len(earlier) + 1}; the original plan "
                          f"plus at most {MAX_PLAN_VERSIONS - 1} revisions are allowed")
        version = earlier.index(base) + 1 if base in earlier else len(earlier) + 1
        prev, to_fit, reused = self._reuse()
        old = (prev or {}).get("model_fingerprints") or {}
        added = [n for n in to_fit if n not in old and self.entries[n].get("requested_by_user")]
        prev_folds = {(f["fold"], f["repeat"]): self._keep_only(f, reused) for f in prev["folds"]} \
            if prev else {}
        prev_oof = pd.read_csv(self.dir / "oof_predictions.csv") if prev else None
        if prev:
            why = "addition asked by the user: " if added and added == to_fit else ""
            print(f"{why}fitting only {to_fit}; the results of {reused} are reused, unchanged "
                  f"since plan version {prev.get('plan_version')} (same folds, seed and budget)",
                  flush=True)
        start = time.time()
        rows, folds_out = [], []

        if self.mode == "nested_cv":
            level = "outer folds of splits.json; tuning on inner folds inside each"
            n_outer = len(self.splits["folds"])
            for i, f in enumerate(self.splits["folds"], 1):
                tr, te = np.array(f["train"]), np.array(f["test"])
                t0 = time.time()
                p = prev_folds.get((f["fold"], f["repeat"]))
                res = self._procedure(tr, self._inner(tr), start=p)
                folds_out.append(self._fold_record(f, res, tr, te, rows, p, prev_oof))
                print(f"outer fold {i}/{n_outer} done (fold {f['fold']}, repeat {f['repeat']}): "
                      f"top 3 {res['top3']}, best inner {res['pick']}, {time.time() - t0:.0f} s", flush=True)
        else:
            splits, where = self._selection_splits()
            level = f"{where}; the same folds chose and tuned the models, so these scores are optimistic"
            res = self._procedure(self.used, splits, start=prev_folds.get((1, 1)))
            self._final_level = res
            # the labels of splits.json, so repeated folds stay apart; folds built here: one repeat
            labels = [(f["fold"], f["repeat"]) for f in self.splits.get("folds") or []] \
                or [(i, 1) for i in range(1, len(splits) + 1)]
            for (tr, te), (fold, repeat) in zip(splits, labels):
                f = {"fold": fold, "repeat": repeat}
                folds_out.append(self._fold_record(f, res, tr, te, rows, prev_folds.get((fold, repeat)), prev_oof))
            print(f"top 3 {res['top3']}, best on the selection folds {res['pick']}", flush=True)

        oof = pd.DataFrame(rows)
        oof.to_csv(self.dir / "oof_predictions.csv", index=False)
        self.oof = oof
        self.table_ = self._table(folds_out)
        self.cv = {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "written_by": "modelling.py",
            "plan_sha256": sha256(self.plan_path),
            "plan_fingerprint": fp,
            "plan_version": version,
            **self._context(),
            "model_fingerprints": self._model_fingerprints(),
            "additions": [a for a in ((prev.get("additions") or []) if prev else [])
                          if a.get("model") in self.models] + [
                {"model": n, "requested_by_user": self.entries[n]["requested_by_user"],
                 "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")} for n in added],
            "fitted": to_fit,
            "features": {"used": self.features["used"], "dropped": self.features["dropped"]},
            "reused": {"models": reused, "from_plan_version": prev.get("plan_version")} if prev else None,
            "tuning_mode": self.mode,
            "scores_are_from": level,
            "primary_metric": self.primary,
            "tuning_metric": self.tuning_metric,
            "metrics": self.metrics,
            "higher_is_better": self._higher(self.primary),
            "budget": {"trials_per_model": self.budget, "note": self.budget_note,
                       "pruner": f"successive halving after inner fold 1, {PRUNE_REDUCTION}, "
                                 f"{PRUNE_REDUCTION ** 2}, ...: best 1/{PRUNE_REDUCTION} continue; "
                                 f"the first {PRUNE_AFTER} attempts never stopped"},
            "random_seed": self.seed,
            "versions": self._versions(),
            "seconds": round(time.time() - start, 1),
            "table": self.table_.reset_index().to_dict(orient="records"),
            "folds": folds_out,
            "choice": None,
        }
        self._write_cv()
        self._log("model_procedure", ok=True, plan_fingerprint=fp, base_fingerprint=base,
                  plan_version=version, tuning_mode=self.mode, primary_metric=self.primary,
                  added=added, requested_by_user={n: self.entries[n]["requested_by_user"] for n in added},
                  fitted=to_fit, reused=reused,
                  best=self.table_.index[0], seconds=self.cv["seconds"])
        self._scored = True
        print(f"done in {self.cv['seconds']:.0f} s (plan version {version}"
              + (f", addition of {added}" if added else "") + ")")
        return self.table_

    def _fold_record(self, f, res, tr, te, rows, prev=None, prev_oof=None):
        """One fold's scores. With `prev` (the same fold of the run this one adds to), a model
        scored there is copied, and the stacking too if its 3 members did not change."""
        record = {"fold": f["fold"], "repeat": f["repeat"], "n_train": int(len(tr)), "n_test": int(len(te)),
                  "top3": res["top3"], "best_on_selection": res["pick"],
                  "selection_scores": dict(res["selection"]),
                  "params": res["params"], "trials": res["trials"], "pruned": res["pruned"],
                  "errors": res["errors"],
                  "scores": {}, "stacking_weights": None}
        for name, est in res["candidates"].items():
            if prev and name in prev["scores"] and (name != "stacking" or prev["top3"] == res["top3"]):
                record["scores"][name] = prev["scores"][name]
                if name == "stacking":
                    record["stacking_weights"] = prev["stacking_weights"]
                if name in (prev.get("decisions") or {}):
                    record.setdefault("decisions", {})[name] = prev["decisions"][name]
                old = prev_oof[(prev_oof.fold == f["fold"]) & (prev_oof.repeat == f["repeat"])
                               & (prev_oof.candidate == name)]
                rows.extend(old.to_dict(orient="records"))
                continue
            try:
                pred, scores, weights, decision = self._score_rows(est, tr, te)
            except Exception as exc:
                record["errors"][name] = f"{type(exc).__name__}: {exc}"
                continue
            record["scores"][name] = scores
            if weights:
                record["stacking_weights"] = weights
            if decision is not None:
                record.setdefault("decisions", {})[name] = decision
            rows.extend(self._oof_rows(f, name, te, pred))
        return record

    def _table(self, folds_out):
        names = sorted({n for f in folds_out for n in f["scores"]})
        out = []
        for n in names:
            vals = [f["scores"][n][self.primary] for f in folds_out if n in f["scores"]]
            row = {"model": n,
                   "role": "ensemble" if n == "stacking" else self.entries[n]["role"],
                   f"{self.primary}_mean": float(np.mean(vals)),
                   f"{self.primary}_se": float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else None,
                   "n_folds": len(vals),
                   "in_top3": sum(n in f["top3"] for f in folds_out)}
            for m in self.metrics[1:]:
                row[f"{m}_mean"] = float(np.mean([f["scores"][n][m] for f in folds_out if n in f["scores"]]))
            out.append(row)
        table = pd.DataFrame(out).set_index("model")
        key = f"{self.primary}_mean"
        higher = self._higher(self.primary)
        table = table.sort_values(key, ascending=not higher)
        best = table[key].iloc[0]
        table.insert(2, "pct_worse_than_best",
                     (100 * (table[key] - best) / abs(best) * (-1 if higher else 1)).round(2)
                     if best else np.nan)
        gaps = [paired_gap(folds_out, n, table.index[0], self.primary, higher) if i else (0.0, None)
                for i, n in enumerate(table.index)]
        table.insert(3, "gap_to_best", [g for g, _ in gaps])
        table.insert(4, "gap_se", [s for _, s in gaps])
        return table

    def compare(self, a, b):
        """a against b on the same folds: how much worse a is (positive = worse, in the
        primary metric's units) and the standard error of that gap, corrected for the
        training rows the folds share."""
        if not hasattr(self, "cv"):
            raise Refused("run() first")
        gap, se = paired_gap(self.cv["folds"], a, b, self.primary, self._higher(self.primary))
        if gap is None:
            raise Refused(f"no folds where both {a!r} and {b!r} were scored")
        return {"a": a, "b": b, "metric": self.primary, "gap": gap, "gap_se": se,
                "gap_in_se": gap / se if se else None}

    def _versions(self):
        names = ["numpy", "pandas", "sklearn", "optuna", "xgboost", "catboost", "statsmodels"]
        return {"python": platform.python_version(),
                **{n: getattr(sys.modules[n], "__version__", "?") for n in names if n in sys.modules}}

    def _write_cv(self):
        (self.dir / "cv_scores.json").write_text(json.dumps(self.cv, indent=1, default=str), encoding="utf-8")

    def table(self):
        """The candidates, best first: mean and SE over the folds, % behind the best."""
        return self.table_

    # Diagnostics

    def _residuals(self, name):
        from scipy.stats import spearmanr

        if not hasattr(self, "oof"):
            raise Refused("run() first: diagnostics use the out-of-fold predictions")
        d = self.oof[(self.oof.candidate == name) & (self.oof.repeat == 1)]
        if d.empty:
            raise Refused(f"no out-of-fold predictions for {name!r}")
        resid = d.y - d.prediction
        return d, resid, spearmanr(np.abs(resid), d.prediction).correlation

    def _vif_report(self, name):
        """VIF of every numeric column a linear model receives (the run's features
        included), on the rows used for fitting where all of them are present."""
        table, reduced = model_input(self.models[name], self.X.iloc[self.used])
        vif, rows, _ = vif_of(table)
        what = ("the principal components the model receives after its PCA step (pc1, pc2, ...), "
                "learned on these rows" if reduced else
                "every numeric column the model receives, your features included")
        return {"vif_training_rows": vif, "vif_rows_used": rows, "vif_on_components": reduced,
                "vif_note": f"{what}; above {VIF_LIMIT} is refused before fitting for an "
                            "unpenalised linear model; a penalised one is allowed"}

    def _numeric_predictors(self):
        return [c for c in self.plan["predictors"] if pd.api.types.is_numeric_dtype(self.df[c])]

    def _draw(self, name, folder, predictors=True):
        """Pages of plots for one candidate: `<name>_overall.png` (residual and |residual| vs
        fitted), then `<name>_predictors_<k>.png`, PAGE predictors each. Returns the paths."""
        import matplotlib.pyplot as plt

        d, resid, rho = self._residuals(name)
        folder.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        axes[0].scatter(d.prediction, resid, s=12, alpha=.7)
        axes[0].axhline(0, color="grey", lw=1)
        axes[0].set(title=f"{name}: residual vs fitted", xlabel="fitted", ylabel="residual")
        axes[1].scatter(d.prediction, np.abs(resid), s=12, alpha=.7)
        axes[1].set(title=f"|residual| vs fitted (Spearman {rho:.2f})", xlabel="fitted", ylabel="|residual|")
        fig.tight_layout()
        paths = [folder / f"{name}_overall.png"]
        fig.savefig(paths[0], dpi=110)
        figs = [fig]

        numeric = self._numeric_predictors() if predictors else []
        for k in range(math.ceil(len(numeric) / PAGE)):
            page = numeric[k * PAGE:(k + 1) * PAGE]
            fig, axes = plt.subplots(3, 3, figsize=(13, 10.8))
            axes = axes.ravel()
            for ax, c in zip(axes, page):
                ax.scatter(self.df[c].iloc[d.row.values], resid, s=12, alpha=.7)
                ax.axhline(0, color="grey", lw=1)
                ax.set(title=f"{name}: residual vs {c}", xlabel=c, ylabel="residual")
            for ax in axes[len(page):]:
                ax.axis("off")
            fig.tight_layout()
            paths.append(folder / f"{name}_predictors_{k + 1}.png")
            fig.savefig(paths[-1], dpi=110)
            figs.append(fig)
        return paths, figs

    def diagnose(self, name, show=True):
        """Out-of-fold residuals of one candidate: numbers and plots. You judge them.
        Every page goes to diagnostics/working/ (removed by choose()); the overall page, and
        for the baseline every page, are kept in diagnostics/."""
        import matplotlib.pyplot as plt

        d, resid, rho = self._residuals(name)
        worst = d.assign(residual=resid).reindex(resid.abs().sort_values(ascending=False).index).head(5)
        out = {"model": name, "n": int(len(d)), "mean_residual": float(resid.mean()),
               "spearman_abs_residual_vs_fitted": float(rho),
               "largest_residuals": worst[["row", "y", "prediction", "residual"]].round(4).to_dict(orient="records")}

        numeric = self._numeric_predictors()
        if norm(self.entries.get(name, {}).get("family")) == "linear" and numeric:
            import statsmodels.api as sm
            Z = sm.add_constant(self.df.iloc[self.used][numeric].astype(float), has_constant="add")
            out.update(self._vif_report(name))
            comps, reduced = model_input(self.models[name], self.X.iloc[self.used])
            if reduced:  # Cook's distance on what the model fits: its components
                Z = sm.add_constant(comps, has_constant="add")
            if type(final_step(self.models[name])) is LinearRegression:
                fit = sm.OLS(self.y[self.used], Z).fit()
                cooks = fit.get_influence().cooks_distance[0]
                top = np.argsort(cooks)[::-1][:5]
                out["cooks_distance_top5"] = [{"row": int(self.used[i]), "cooks_d": round(float(cooks[i]), 4)}
                                              for i in top]

        pages, figs = self._draw(name, self.dir / "diagnostics" / "working")
        out["pages"] = [str(p) for p in pages]
        keep = pages if name in self.baselines else pages[:1]
        for p in keep:
            shutil.copy2(p, self.dir / "diagnostics" / p.name)
        out["kept"] = [str(self.dir / "diagnostics" / p.name) for p in keep]
        if show:
            try:  # the overall page, shown in the notebook whatever the plotting backend
                from IPython import get_ipython
                from IPython.display import display
                if get_ipython() is not None:
                    display(figs[0])
            except ImportError:
                pass
        for fig in figs:
            plt.close(fig)

        path = self.dir / "diagnostics.json"
        saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        saved[name] = out
        path.write_text(json.dumps(saved, indent=1), encoding="utf-8")
        return out

    # Final choice

    def choose(self, name, reason):
        """Record your choice and why, once: refused after the final fit. Read the table
        first: when a more complex model is better only by a little, the simpler one wins."""
        if not hasattr(self, "table_"):
            raise Refused("run() first")
        if name not in self.table_.index:
            raise Refused(f"{name!r} is not a scored candidate: {list(self.table_.index)}")
        if name == self.reference:
            raise Refused("the reference is a yardstick, not a model to deliver")
        if (self.cv or {}).get("final"):
            raise Refused(f"the final model ({self.cv['final']['model']}) is already fitted; the "
                          "choice and its reason cannot change after that")
        if not isinstance(reason, str) or len(reason.strip()) < 20:
            raise Refused("state the comparison and the reason")
        row = self.table_.loc[name]
        self.choice = {"model": name, "reason": reason,
                       "pct_worse_than_best": float(row["pct_worse_than_best"]),
                       "best": self.table_.index[0]}
        self.cv["choice"] = self.choice
        self._write_cv()
        self._log("model_choice", ok=True, **self.choice)
        self._keep_plots(name)
        return self.choice

    def _keep_plots(self, chosen):
        """What stays in diagnostics/: every candidate's overall page, and every page of the
        baseline and of the chosen model, drawn again from oof_predictions.csv. The working
        pages are removed."""
        import matplotlib.pyplot as plt

        folder = self.dir / "diagnostics"
        for name in self.table_.index:
            if name == self.reference:
                continue
            _, figs = self._draw(name, folder, predictors=name == chosen or name in self.baselines)
            for fig in figs:
                plt.close(fig)
        shutil.rmtree(folder / "working", ignore_errors=True)

    # Which columns the chosen model relies on (grouped permutation importance)

    def correlated(self, show=True):
        """Pairs of numeric predictors with |Spearman rho| >= CORR_LIMIT on the rows the folds
        use (never the test set); importance() requires each such pair in one group. Writes
        the whole matrix to diagnostics/correlation.csv. Pairwise rho misses a column that is
        a combination of several others (the VIF shows those): group them from what the
        columns mean."""
        num = [c for c in self.plan["predictors"] if pd.api.types.is_numeric_dtype(self.df[c])]
        if len(num) < 2:
            return []
        corr = self.df.iloc[self.used][num].astype(float).corr(method="spearman")
        folder = self.dir / "diagnostics"
        folder.mkdir(exist_ok=True)
        corr.round(4).to_csv(folder / "correlation.csv")
        pairs = []
        for i, a in enumerate(num):
            for b in num[i + 1:]:
                rho = corr.loc[a, b]
                if pd.notna(rho) and abs(rho) >= CORR_LIMIT:
                    pairs.append({"a": a, "b": b, "rho": round(float(rho), 4)})
        pairs.sort(key=lambda p: -abs(p["rho"]))
        if show:
            print(f"pairs with |Spearman rho| >= {CORR_LIMIT}: "
                  + (", ".join(f"{p['a']} - {p['b']} ({p['rho']})" for p in pairs) or "none"))
        return pairs

    def explained_variance(self, scale=True, show=True):
        """How much of the numeric columns' variance each principal component carries, to help
        choose how many components a PCA step keeps. PCA on the numeric predictors
        and the run's own features, on the rows the folds use (never the test set), each column
        standardised first when `scale` (as a StandardScaler before PCA would). Rows with an
        empty cell are left out. Returns a table (component, share, cumulative) and saves
        diagnostics/pca_variance.png. A help to look at, not a rule: you may instead tune
        n_components in the model's search_space."""
        from sklearn.decomposition import PCA
        table = self.X.iloc[self.used]
        if self.features.get("used"):
            step = Features(run_dir=str(self.dir), drop=tuple(sorted(self.features["dropped"])),
                            inputs=tuple(sorted({c for cols in self.features["built_from"].values()
                                                 for c in cols})))
            table = step.fit(table).transform(table)
        num = table.select_dtypes("number").dropna()
        if num.shape[1] < 2:
            raise Refused("explained_variance(): fewer than two numeric columns")
        Z = (num - num.mean()) / num.std(ddof=0).replace(0, 1) if scale else num - num.mean()
        pca = PCA().fit(Z)
        share = pca.explained_variance_ratio_
        out = pd.DataFrame({"component": [f"pc{i + 1}" for i in range(len(share))],
                            "share": share.round(4), "cumulative": share.cumsum().round(4)})
        import matplotlib.pyplot as plt
        folder = self.dir / "diagnostics"
        folder.mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 3.8))
        k = np.arange(1, len(share) + 1)
        ax.bar(k, share, color="#7aa6c2", label="share of variance")
        ax.plot(k, share.cumsum(), "o-", color="#c0504d", label="cumulative")
        ax.set(xlabel="component", ylabel="share of variance", ylim=(0, 1.02),
               title=f"PCA of {num.shape[1]} numeric columns, {len(num)} rows"
                     + (" (standardised)" if scale else ""))
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / "pca_variance.png", dpi=110)
        plt.close(fig)
        self._log("explained_variance", columns=list(num.columns), rows=int(len(num)), scale=scale,
                  cumulative=[round(float(c), 4) for c in share.cumsum()])
        if show:
            print(out.to_string(index=False))
        return out

    def _fold_rows(self):
        """(fold record of cv_scores.json, training rows, held-out rows) for every outer fold."""
        records = (self.cv or {}).get("folds") or []
        folds = self.splits.get("folds") or []
        if folds:
            by = {(f["fold"], f["repeat"]): f for f in folds}
            return [(r, np.array(by[(r["fold"], r["repeat"])]["train"]),
                     np.array(by[(r["fold"], r["repeat"])]["test"])) for r in records]
        splits, _ = self._selection_splits()
        return [(r, tr, te) for r, (tr, te) in zip(records, splits)]

    def _fold_model(self, name, record):
        """The model as it was in this fold: the plan's estimator with the settings tuned in
        this fold (no new tuning); the stacking from this fold's 3 best."""
        params = record.get("params") or {}

        def tuned(n):
            return clone(self.models[n]).set_params(**(params.get(n) or {}))

        if name == "stacking":
            return self._stack(record["top3"], {n: tuned(n) for n in record["top3"]})
        return tuned(name)

    def importance(self, groups=None, reason=None, repeats=IMPORTANCE_REPEATS):
        """How much the chosen model relies on each column: in every outer fold the model is
        rebuilt with that fold's tuned settings, fitted on the fold's training rows, and
        scored on its held-out rows; then each group's columns are shuffled together
        (`repeats` times) and the main metric scored again. Importance = how much worse it
        gets (positive = the model relies on the group); mean and standard error over the
        folds. Never the test set; the final model is not touched.

        `groups` = {"name": [columns]}; columns not named are groups of one. Two numeric
        predictors with |Spearman rho| >= CORR_LIMIT must share a group (see correlated());
        a group the correlation does not force needs `reason`: why the columns carry the same
        information. Permuting a column also changes every feature built from it."""
        if not self.choice:
            raise Refused("choose() first: the importance explains the chosen model only")
        name = self.choice["model"]
        predictors = list(self.plan["predictors"])
        groups = dict(groups or {})
        problems, where = [], {}
        if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
            problems.append(("bad_repeats", "`repeats` must be a whole number of at least 1"))
        for g, cols in groups.items():
            if not isinstance(g, str) or not g.strip() or not isinstance(cols, (list, tuple)) or not cols:
                problems.append(("bad_group", f"{g!r}: a group is a name and a list of columns"))
                continue
            for c in cols:
                if c not in predictors:
                    problems.append(("bad_group", f"{g}: {c!r} is not one of the plan's predictors"))
                elif c in where:
                    problems.append(("bad_group", f"{c!r} is in two groups ({where[c]}, {g})"))
                else:
                    where[c] = g
        pairs = self.correlated(show=False)
        split = [p for p in pairs if where.get(p["a"], p["a"]) != where.get(p["b"], p["b"])]
        if split:
            problems.append(("correlated_not_grouped",
                             f"|Spearman rho| >= {CORR_LIMIT} must share a group: "
                             + ", ".join(f"{p['a']} - {p['b']} ({p['rho']})" for p in split)))
        # a group is forced when its columns are all linked through pairs >= CORR_LIMIT
        link = {c: c for c in predictors}

        def root(c):
            while link[c] != c:
                c = link[c]
            return c

        for p in pairs:
            link[root(p["a"])] = root(p["b"])
        free = [g for g, cols in groups.items() if isinstance(cols, (list, tuple)) and len(cols) > 1
                and len({root(c) for c in cols if c in link}) > 1]
        if free and (not isinstance(reason, str) or len(reason.strip()) < 20):
            problems.append(("group_without_reason",
                             f"{free}: not forced by the correlation; say in `reason` why these "
                             "columns carry the same information"))
        if problems:
            self._log("importance", ok=False, model=name, groups=groups,
                      failures=[{"code": c, "message": msg} for c, msg in problems])
            raise Refused("\n".join(f"- {c}: {msg}" for c, msg in problems))

        glist = [(g, list(cols)) for g, cols in groups.items()] + \
                [(c, [c]) for c in predictors if c not in where]
        score = self.metric_function(self.primary, self.design)
        higher = self._higher(self.primary)
        drops = {g: [] for g, _ in glist}
        baselines = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for k, (record, tr, te) in enumerate(self._fold_rows()):
                if name not in (record.get("scores") or {}):
                    continue  # the chosen model failed or was not built in this fold
                fitted = self._fit(self._fold_model(name, record), tr, decide=True)
                X_te, y_te = self.X.iloc[te], self.y[te]
                base = score(y_te, self._predict(fitted, X_te))
                baselines.append({"fold": record["fold"], "repeat": record["repeat"],
                                  "score": float(base)})
                for gi, (g, cols) in enumerate(glist):
                    rng = np.random.default_rng([self.seed, k, gi])
                    worse = []
                    for _ in range(repeats):
                        order = rng.permutation(len(te))
                        X_p = X_te.copy()
                        for c in cols:
                            X_p[c] = X_p[c].to_numpy()[order]
                        s = score(y_te, self._predict(fitted, X_p))
                        worse.append((base - s) if higher else (s - base))
                    drops[g].append(float(np.mean(worse)))
        if not baselines:
            raise Refused(f"{name} has no fold scores to rebuild")
        rows = []
        for g, cols in glist:
            v = np.array(drops[g])
            rows.append({"group": g, "columns": cols, "importance": float(v.mean()),
                         "se": float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else None,
                         "folds": [round(x, 6) for x in v.tolist()]})
        rows.sort(key=lambda r: -r["importance"])
        note = (f"importance = how much the {self.primary} gets worse when the group's columns are "
                "shuffled together on each fold's held-out rows (positive = the model relies on "
                "it); a value within its standard error is no evidence; it describes the model, "
                "not causes; columns in one group share their credit")
        if (self.choice or {}).get("calibrated"):
            note += "; computed on the fold models without the calibrator"
        result = {"model": name, "metric": self.primary, "higher_is_better": higher,
                  "repeats": repeats, "random_seed": self.seed, "corr_limit": CORR_LIMIT,
                  "correlated_pairs": pairs, "groups": {g: cols for g, cols in glist if len(cols) > 1},
                  "reason": reason, "baseline_per_fold": baselines, "table": rows, "note": note,
                  "harness_sha256": self._context()["harness_sha256"],
                  "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        (self.dir / "importance.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        self._importance_plot(rows, name)
        self._log("importance", ok=True, model=name, groups=result["groups"], reason=reason,
                  repeats=repeats, metric=self.primary,
                  ranking=[(r["group"], round(r["importance"], 4)) for r in rows])
        table = pd.DataFrame([{k: r[k] for k in ("group", "importance", "se")} | {
            "columns": ", ".join(r["columns"])} for r in rows]).set_index("group")
        print(note)
        return table

    def _importance_plot(self, rows, name):
        import matplotlib.pyplot as plt
        folder = self.dir / "diagnostics"
        folder.mkdir(exist_ok=True)
        rows = rows[::-1]
        fig, ax = plt.subplots(figsize=(8, 0.45 * len(rows) + 1.5))
        ax.barh([r["group"] for r in rows], [r["importance"] for r in rows],
                xerr=[r["se"] or 0 for r in rows], color="#4C72B0", capsize=3)
        ax.axvline(0, color="grey", lw=1)
        ax.set(title=f"{name}: how much the {self.primary} gets worse when shuffled (± SE)",
               xlabel=f"{self.primary} worse by")
        fig.tight_layout()
        fig.savefig(folder / "importance.png", dpi=110)
        plt.close(fig)

    def final_fit(self):
        """Rebuild the chosen model on every non-holdout row, by the same procedure: only the
        chosen model is tuned again; for the stacking, every model, to find its 3."""
        import joblib
        if not self.choice:
            raise Refused("choose() first")
        name = self.choice["model"]
        if self.mode == "nested_cv" or self._final_level is None:
            splits = self._inner(self.used) if self.mode == "nested_cv" else self._selection_splits()[0]
            res = self._procedure(self.used, splits, only=None if name == "stacking" else [name])
        else:
            res = self._final_level
        if name not in res["candidates"]:
            raise Refused(f"{name} could not be rebuilt: {res['errors'].get(name)}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.final_model = self._fit(res["candidates"][name], self.used, decide=True)
        joblib.dump(self.final_model, self.dir / "final_model.joblib")
        self.cv["final"] = {"model": name, "params": res["params"].get(name),
                            "top3": res["top3"] if name == "stacking" else None,
                            "models_tuned": sorted(n for n in res["selection"] if n != "stacking"),
                            "n_rows": int(len(self.used)),
                            "file": "final_model.joblib"}
        weights = self._stack_weights(self.final_model)
        if weights:
            self.cv["final"]["stacking_weights"] = weights
        decision = self._decision(self.final_model)
        if decision is not None:
            self.cv["final"]["decision"] = decision
        self._write_cv()
        self._log("final_fit", ok=True, model=name, n_rows=int(len(self.used)))
        return self.cv["final"]

    def score_holdout(self, reason=None):
        """The holdout, scored once. A second scoring needs a reason and is logged."""
        if not len(self.holdout):
            raise Refused("the design has no holdout; the cross-validated scores are the estimate")
        if self.final_model is None:
            raise Refused("final_fit() first: the holdout is scored only when the model is final")
        earlier = self._log_lines("score_holdout")
        if earlier and not (isinstance(reason, str) and reason.strip()):
            raise Refused(f"the holdout was already scored {len(earlier)} time(s); a new scoring "
                          "needs a reason, and it will be recorded")
        pred = self._predict(self.final_model, self.X.iloc[self.holdout])
        scores = {m: self.metric_function(m, self.design)(self.y[self.holdout], pred) for m in self.metrics}
        result = {"model": self.choice["model"], "n": int(len(self.holdout)), "scores": scores,
                  "scoring": len(earlier) + 1, "reason": reason,
                  "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        path = self.dir / "holdout_scores.json"
        saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        path.write_text(json.dumps(saved + [result], indent=1), encoding="utf-8")
        self._log("score_holdout", ok=True, **result)
        return result

    PREDICT_SHOWN = 30  # rows of predictions printed; the saved file always holds them all

    def _prediction_columns(self, pred):
        """The columns predict() puts beside the rows: here the predicted value."""
        return {"prediction": np.asarray(pred, dtype=float)}

    def predict(self, new):
        """Predictions of the final model for rows it has never seen. `new` is the path of
        a table that has the plan's predictors among its columns, or the rows themselves:
        one {column: value} dictionary, a list of them, or a DataFrame. Nothing is fitted
        and nothing is scored: an outcome column, like any other column the model does not
        use, is ignored. A missing predictor is refused; an empty cell is passed on as empty.

        Returns the table of the values used with the predictions beside them, prints it,
        saves it as predictions/prediction_<k>.csv in the run folder and logs it."""
        import joblib
        cv_path, model_path = self.dir / "cv_scores.json", self.dir / "final_model.joblib"
        final = (json.loads(cv_path.read_text(encoding="utf-8")).get("final")
                 if cv_path.exists() else None)
        if not final or not model_path.exists():
            raise Refused("final_fit() first: predictions come from the final model")
        if isinstance(new, (str, Path)):
            table = load_table(Path(new))
            origin = {"file": str(new), "sha256": sha256(Path(new))}
        else:
            table = pd.DataFrame([new] if isinstance(new, dict) else new)
            origin = {"file": None, "sha256": None}
        predictors = list(self.plan["predictors"])
        problems = []
        if not len(table):
            problems.append(("no_rows", "there are no rows to predict"))
        missing = [c for c in predictors if c not in table.columns]
        if missing:
            problems.append(("predictor_missing", f"the rows lack the predictors {missing}; every "
                             "predictor of the model is needed (an unknown value is an empty cell)"))
        X = table[[c for c in predictors if c in table.columns]].reset_index(drop=True).copy()
        for c in X.columns:
            if pd.api.types.is_numeric_dtype(self.df[c]) and not pd.api.types.is_numeric_dtype(X[c]):
                try:
                    X[c] = pd.to_numeric(X[c])
                except (ValueError, TypeError):
                    problems.append(("not_a_number", f"{c!r} is a number in the training data, "
                                     "but some of the new values are not numbers"))
        if problems:
            self._log("predict", ok=False, data=origin,
                      failures=[{"code": c, "message": msg} for c, msg in problems])
            raise Refused("\n".join(f"- {c}: {msg}" for c, msg in problems))
        model = self.final_model if self.final_model is not None else joblib.load(model_path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = self._predict(model, X)
        out = X.copy()
        for name, values in self._prediction_columns(pred).items():
            out[name] = values
        folder = self.dir / "predictions"
        folder.mkdir(exist_ok=True)
        saved = folder / f"prediction_{len(list(folder.glob('prediction_*.csv'))) + 1}.csv"
        out.to_csv(saved, index=False)
        ignored = [str(c) for c in table.columns if c not in predictors]
        self._log("predict", ok=True, model=final.get("model"), n_rows=int(len(out)), data=origin,
                  ignored_columns=ignored, file=f"predictions/{saved.name}")
        print(f"predictions of the final model ({final.get('model')}) for {len(out)} row(s); "
              f"saved in predictions/{saved.name}"
              + (f"; columns not used by the model, ignored: {ignored}" if ignored else ""))
        print(out.head(self.PREDICT_SHOWN).to_string(index=False))
        if len(out) > self.PREDICT_SHOWN:
            print(f"... the first {self.PREDICT_SHOWN} of {len(out)} rows; the file holds them all")
        return out
