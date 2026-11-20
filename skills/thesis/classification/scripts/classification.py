"""The harness half of the model stage, for classification: two classes, several classes,
and ordered classes. Built on `modelling.ModelStage` (the regression skill): the folds,
tuning, pruner, plan versions, user additions, paired gap, logs, choice, final fit and
test set are shared; this module replaces only what differs by task (see `modelling.py`,
section "What differs by task").

What is particular to classes:

- every model gives class probabilities; a model without them is refused
- from probabilities to answers, the rule follows the main metric:
  with two classes and a metric on yes/no answers -> the cutoff is tuned on the inner folds of
  each training part with scikit-learn's TunedThresholdClassifierCV, never 0.5 by default;
  several classes -> the class with the largest w x p, w by the main metric (argmax,
  1 / class share, searched on the inner folds, or the expected cost); ordered classes ->
  the median (weighted median for macro MAE); a main metric on probabilities -> no rule,
  unless the user gave a cutoff
- the tuning attempts are scored on PR-AUC (two classes, cutoff metric) or log loss
  (several classes, searched weights); otherwise on the main metric
- the stacking: logistic regression on the members' out-of-fold log-probabilities,
  weights >= 0, intercept free
- the baseline is logistic regression (proportional odds for ordered classes),
  plain or with C tuned; no resampling inside any pipeline
- diagnostics from the out-of-fold probabilities: ROC and precision-recall curves of
  every candidate with the table; per model, calibration, probabilities by true class,
  binned residuals against every predictor, and where answers exist the confusion
  matrix, classification report and cutoff picture; VIF and separation for the baseline
- calibration (main metric log loss or Brier only, if the user agrees, before the choice):
  learned on the saved out-of-fold probabilities, never by fitting a model again; a
  calibrator inside the plan is refused (except around SVC, for its probabilities)

Use from the notebook:

    import classification as c
    stage = c.ClassificationStage("/io/<run-id>", models)   # checks the plan
    table = stage.run()                                      # + diagnostics/curves.png
    stage.diagnose("logit")                                  # the baseline first, always
    stage.calibrate("rf", "sigmoid", reason="...", user_agreed="...")   # log loss / Brier only
    stage.choose("logit", reason="...")                      # calibrated=True for a calibrated one
    stage.final_fit()
    stage.score_holdout()
"""

import json
import math
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    make_scorer,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, TunedThresholdClassifierCV

# The shared model stage sits in the regression skill, next to this one.
_SKILLS = Path(__file__).resolve().parents[2]
_HERE = _SKILLS / "regression" / "scripts"
if not (_HERE / "modelling.py").exists():
    _HERE = next((p.parent for p in _SKILLS.glob("**/modelling.py")), _HERE)
sys.path.insert(0, str(_HERE))
import modelling as m  # noqa: E402
from check_design import CUTOFF_FREE, LABEL_METRICS, STRATIFIED, TASK_METRICS, norm  # noqa: E402

Features = m.Features  # the run's own features, first step of a pipeline: c.Features()

TASKS = {"binary_classification", "multiclass_classification", "ordinal_classification"}
HIGHER_IS_BETTER = {
    "roc_auc", "roc_auc_ovo", "average_precision", "pr_auc", "f1", "fbeta", "mcc",
    "accuracy", "balanced_accuracy", "recall", "precision", "macro_f1", "weighted_f1",
    "micro_f1", "cohen_kappa",
}
LOSSES = {"log_loss", "hinge", "squared_hinge", "exponential", "gini", "entropy", "none", "other"}

# Binary main metrics on yes/no answers: the cutoff is tuned on them.
TUNED_CUTOFF = {"f1", "fbeta", "mcc", "accuracy", "balanced_accuracy", "average_cost"}
# Several classes: main metrics whose class weights are searched on the inner folds.
SEARCHED_WEIGHTS = {"macro_f1", "weighted_f1", "mcc", "cohen_kappa"}
FIXED_RULE = {"accuracy": "argmax", "micro_f1": "argmax",
              "balanced_accuracy": "inverse_share", "average_cost": "expected_cost"}
WEIGHT_GRID = np.logspace(-1, 1, 21)   # each class weight tried from 0.1 to 10
WEIGHT_PASSES = 10
STACK_FOLDS = 5

# Diagnostics
CURVE_GRID = np.linspace(0, 1, 101)   # where the outer-fold curves are averaged
CLASSES_PER_PAGE = 3                  # several classes: classes per page of curves or calibration
CALIBRATION_BINS = 10                 # equal-count bins of the calibration curve
EXTREME = 1e-6                        # a probability this close to 0 or 1 is "practically 0 or 1"

# Calibration: only for these main metrics, by these methods.
CALIBRATION_METRICS = {"log_loss", "brier_score"}
CALIBRATION_METHODS = {"sigmoid", "isotonic"}


def decision_rule(task, primary, design):
    """How probabilities become answers, from the main metric. None = probabilities only."""
    if task == "binary_classification":
        if primary in TUNED_CUTOFF:
            return "tuned_cutoff"
        return "user_cutoff" if design.get("cutoff") is not None else None
    if task == "multiclass_classification":
        if primary in SEARCHED_WEIGHTS:
            return "searched_weights"
        return FIXED_RULE.get(primary)
    if task == "ordinal_classification":
        return "weighted_median" if primary == "macro_mae" else "median"
    return None


# Metrics


class Pred:
    """What a classifier gives for some rows: the class probabilities (one column per
    class, in the stage's class order) and the answers, when a cutoff or rule exists."""

    def __init__(self, P, labels, classes):
        self.P, self.labels, self.classes = P, labels, list(classes)

    def __len__(self):
        return len(self.P)


def cost_matrix(design, classes):
    """The user's cost table as a matrix: rows = true class, columns = predicted class."""
    costs = design["costs"]
    return np.array([[float(costs[str(t)][str(p)]) for p in classes] for t in classes])


def label_metric(name, design):
    """A metric on answers, as a function (y, labels, classes) -> number."""
    n = norm(name)
    beta = design.get("beta")
    simple = {
        "accuracy": accuracy_score,
        "balanced_accuracy": balanced_accuracy_score,
        "mcc": matthews_corrcoef,
        "cohen_kappa": cohen_kappa_score,
    }
    if n in simple:   # just the related scikit-learn function
        return lambda y, lab, classes: float(simple[n](y, lab))
    if n == "f1":
        return lambda y, lab, classes: float(f1_score(y, lab, pos_label=1, zero_division=0))
    if n == "fbeta":
        return lambda y, lab, classes: float(fbeta_score(y, lab, beta=float(beta), pos_label=1,
                                                         zero_division=0))
    if n == "recall":
        return lambda y, lab, classes: float(recall_score(y, lab, pos_label=1, zero_division=0))
    if n == "precision":
        return lambda y, lab, classes: float(precision_score(y, lab, pos_label=1, zero_division=0))
    if n in ("macro_f1", "weighted_f1", "micro_f1"):
        average = n.split("_")[0]
        return lambda y, lab, classes: float(f1_score(y, lab, average=average,
                                                      labels=list(range(len(classes))),
                                                      zero_division=0))
    if n == "average_cost":
        return lambda y, lab, classes: float(np.mean(cost_matrix(design, classes)[y, lab]))
    if n == "mae":   # on the levels: positions in the level order
        return lambda y, lab, classes: float(np.mean(np.abs(np.asarray(y) - np.asarray(lab))))
    if n == "macro_mae":   # the error within each true level, levels weighted equally
        def macro_mae(y, lab, classes):
            y, lab = np.asarray(y), np.asarray(lab)
            return float(np.mean([np.mean(np.abs(lab[y == k] - k)) for k in np.unique(y)]))
        return macro_mae
    raise KeyError(n)


def metric_function(name, design):
    """The metric as a function (y, Pred) -> number. y holds class positions 0..K-1."""
    n = norm(name)
    if n == "log_loss":
        return lambda y, p: float(log_loss(y, p.P, labels=list(range(p.P.shape[1]))))
    if n == "brier_score":   # binary: mean (p - y)^2; classes: sum over classes, range 0-2
        def brier(y, p):
            if p.P.shape[1] == 2:
                return float(np.mean((p.P[:, 1] - np.asarray(y)) ** 2))
            return float(np.mean(np.sum((p.P - np.eye(p.P.shape[1])[y]) ** 2, axis=1)))
        return brier
    if n == "roc_auc":
        return lambda y, p: float(roc_auc_score(y, p.P[:, 1]))
    if n in ("average_precision", "pr_auc"):
        return lambda y, p: float(average_precision_score(y, p.P[:, 1]))
    if n == "roc_auc_ovo":   # one-vs-one, macro average 
        return lambda y, p: float(roc_auc_score(y, p.P, multi_class="ovo", average="macro",
                                                labels=list(range(p.P.shape[1]))))
    core = label_metric(n, design)

    def on_answers(y, p):
        if p.labels is None:
            raise ValueError(f"`{n}` scores answers, and this model has no cutoff or class "
                             "rule: it reports probabilities only")
        return core(y, p.labels, p.classes)
    return on_answers


# From probabilities to answers


def median_class(P):
    """The first class where the cumulative probability reaches one half."""
    return np.argmax(np.cumsum(P, axis=1) >= 0.5, axis=1)


def full_proba(model, X, k):
    """predict_proba with a column for every class, also those absent from the training rows."""
    P = model.predict_proba(X)
    if P.shape[1] == k:
        return P
    out = np.zeros((len(P), k))
    out[:, np.asarray(model.classes_, dtype=int)] = P
    return out


class Decided(ClassifierMixin, BaseEstimator):
    """A classifier plus the rule that turns its probabilities into answers.

    `rule` comes from the main metric (`decision_rule`). With `tune`, a tuned rule is set
    inside the training rows only: the cutoff by TunedThresholdClassifierCV on the inner
    folds `cv`, the class weights by a coordinate search on the same folds. Without
    `tune` (the tuning attempts) a tuned rule gives no answers. The reference never gets
    a tuned rule: it gives one constant answer to every row, the class that scores best on
    the main metric on the same inner folds (with F-beta often "every row positive"), the
    most common class on a tie. So the table shows what a model with no skill can score.
    """

    def __init__(self, estimator=None, rule=None, metric=None, design=None, classes=None,
                 cv=None, tune=False, reference=False):
        self.estimator = estimator
        self.rule = rule
        self.metric = metric
        self.design = design
        self.classes = classes
        self.cv = cv
        self.tune = tune
        self.reference = reference

    def fit(self, X, y):
        y = np.asarray(y, dtype=int)
        k = len(self.classes)
        self.classes_ = np.arange(k)
        self.shares_ = np.bincount(y, minlength=k) / len(y)   # fraction of obs in each class
        self.cutoff_, self.weights_, self.cutoff_curve_ = None, None, None  # init
        self.constant_ = None
        tuned = self.tune and not self.reference
        if self.reference and self.tune and self.rule in ("tuned_cutoff", "searched_weights"):
            self.constant_ = self._best_constant(X, y, k)
        if self.rule == "tuned_cutoff" and tuned:
            core = label_metric(self.metric, self.design)
            higher = norm(self.metric) in HIGHER_IS_BETTER
            scorer = make_scorer(lambda yt, yp: core(yt, yp, self.classes), greater_is_better=higher) #scikit
            inner = TunedThresholdClassifierCV(clone(self.estimator), scoring=scorer,
                                               response_method="predict_proba", cv=self.cv,
                                               store_cv_results=True, refit=True).fit(X, y)
            self.estimator_ = inner.estimator_
            self.cutoff_ = float(inner.best_threshold_)
            self.cutoff_curve_ = {"cutoffs": np.round(inner.cv_results_["thresholds"], 4).tolist(),
                                  "scores": np.round(inner.cv_results_["scores"], 4).tolist()}
        elif self.rule == "searched_weights" and tuned:
            self.weights_ = self._search_weights(X, y, k)
            self.estimator_ = clone(self.estimator).fit(X, y)
        else:
            self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def _best_constant(self, X, y, k):
        """The reference's answer: the class that, given to every row, scores best on the
        main metric, averaged over the inner validation folds. Starts from the most common
        class and moves only for a strictly better score."""
        core = label_metric(self.metric, self.design)
        higher = norm(self.metric) in HIGHER_IS_BETTER
        parts = [y[va] for _, va in self.cv.split(X, y)]

        def score(c):
            return np.mean([core(yv, np.full(len(yv), c), self.classes) for yv in parts])
        best = int(np.argmax(self.shares_))
        best_score = score(best)
        for c in range(k):
            s = score(c)
            if (s > best_score + 1e-12) if higher else (s < best_score - 1e-12):
                best, best_score = c, s
        return best

    def _search_weights(self, X, y, k):
        """One weight per class, the first fixed at 1; each other weight tried over
        WEIGHT_GRID in turn, kept when the main metric improves on the inner validation
        folds; repeated until a pass changes nothing."""
        core = label_metric(self.metric, self.design)
        parts = []
        for tr, va in self.cv.split(X, y):
            fitted = clone(self.estimator).fit(X.iloc[tr], y[tr])
            parts.append((y[va], full_proba(fitted, X.iloc[va], k))) # save true labels and predicted probabilities

        def score(w):
            return np.mean([core(yv, (P * w).argmax(axis=1), self.classes) for yv, P in parts])
        w = np.ones(k)
        best = score(w)
        for _ in range(WEIGHT_PASSES): # evaluate weights candidates untile the score improves.
            improved = False
            for j in range(1, k):
                for g in WEIGHT_GRID:
                    trial = w.copy()
                    trial[j] = g
                    s = score(trial)
                    if s > best + 1e-12:
                        best, w, improved = s, trial, True
            if not improved:
                break
        return w

    def predict_proba(self, X):
        return full_proba(self.estimator_, X, len(self.classes))

    def decide(self, P):
        """The answers for these probabilities, or None when this model has no rule."""
        rule = self.rule
        if rule is None:
            return None
        if rule in ("tuned_cutoff", "searched_weights") and self.reference:
            if self.constant_ is None:
                return P.argmax(axis=1)
            return np.full(len(P), self.constant_)
        if rule == "tuned_cutoff":
            return None if self.cutoff_ is None else (P[:, 1] >= self.cutoff_).astype(int)
        if rule == "searched_weights":
            return None if self.weights_ is None else (P * self.weights_).argmax(axis=1)
        if rule == "user_cutoff":
            return (P[:, 1] >= float(self.design["cutoff"])).astype(int)
        if rule == "argmax":
            return P.argmax(axis=1)
        share = np.maximum(self.shares_, 1e-12)
        if rule == "inverse_share":
            return (P / share).argmax(axis=1)
        if rule == "expected_cost":
            return (P @ cost_matrix(self.design, self.classes)).argmin(axis=1)
        if rule == "median":
            return median_class(P)
        if rule == "weighted_median":
            Q = P / share
            return median_class(Q / Q.sum(axis=1, keepdims=True))
        raise ValueError(f"unknown rule {rule!r}")

    def predict(self, X):
        labels = self.decide(self.predict_proba(X))
        if labels is None:
            raise ValueError("this model reports probabilities only: the main metric needs no "
                             "cutoff and none was given")
        return labels

    def record(self):
        """The rule and what was set inside the training rows, for cv_scores.json."""
        out = {"rule": self.rule}
        if self.reference and self.rule in ("tuned_cutoff", "searched_weights"):
            out["rule"] = "constant answer"
            if self.constant_ is not None:
                out["constant"] = str(self.classes[self.constant_])
        if self.cutoff_ is not None:
            out["cutoff"] = self.cutoff_
            out["cutoff_curve"] = self.cutoff_curve_
        if self.rule == "user_cutoff":
            out["cutoff"] = float(self.design["cutoff"])
        if self.weights_ is not None:
            out["weights"] = dict(zip(map(str, self.classes), np.round(self.weights_, 4).tolist()))
        return out


# The stacking


class StackLogit(ClassifierMixin, BaseEstimator):
    """Stacking for classes: a logistic regression on the members' out-of-fold
    log-probabilities, learned inside the training rows. Weights >= 0 (one per member;
    one per member and class with several classes), intercept free: a weight of 1 on one
    member and 0 elsewhere gives back that member; the intercept corrects a calibration
    shift the members share. Fitted with bounds in scipy (L-BFGS-B), because
    scikit-learn's LogisticRegression cannot bound its weights."""

    def __init__(self, estimators=None, cv=None, n_classes=2):
        self.estimators = estimators
        self.cv = cv
        self.n_classes = n_classes

    def _features(self, probas):
        """Binary: each member's log-odds (n x M). Classes: log-probabilities (M x n x K)."""
        eps = 1e-6
        P = [np.clip(p, eps, 1 - eps) for p in probas]
        if self.n_classes == 2:
            return np.column_stack([np.log(p[:, 1] / p[:, 0]) for p in P])
        return np.stack([np.log(p) for p in P])

    def _combine(self, F, w, b):
        """Probabilities from the features and the combiner's weights."""
        if self.n_classes == 2:
            p1 = 1 / (1 + np.exp(-(F @ w + b)))
            return np.column_stack([1 - p1, p1])
        z = b + np.einsum("mnk,mk->nk", F, w)
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def fit(self, X, y):
        y = np.asarray(y, dtype=int)
        k, names = self.n_classes, [n for n, _ in self.estimators]
        oof = [np.zeros((len(y), k)) for _ in self.estimators]
        for tr, va in self.cv.split(X, y):
            for i, (_, est) in enumerate(self.estimators):
                fitted = clone(est).fit(X.iloc[tr], y[tr])
                oof[i][va] = full_proba(fitted, X.iloc[va], k)
        F = self._features(oof)
        n_m = len(names)
        onehot = np.eye(k)[y]

        if k == 2:
            def loss(theta):
                w, b = theta[:n_m], theta[n_m]
                z = F @ w + b
                value = np.mean(np.logaddexp(0, z) - y * z)
                g = (1 / (1 + np.exp(-z)) - y) / len(y)
                return value, np.append(F.T @ g, g.sum())
            x0 = np.append(np.full(n_m, 1 / n_m), 0.0)
            bounds = [(0, None)] * n_m + [(None, None)]
        else:
            def loss(theta):
                w, b = theta[:n_m * k].reshape(n_m, k), theta[n_m * k:]
                P = self._combine(F, w, b)
                value = -np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-15, None)))
                G = (P - onehot) / len(y)
                return value, np.append(np.einsum("nk,mnk->mk", G, F).ravel(), G.sum(axis=0))
            x0 = np.append(np.full(n_m * k, 1 / n_m), np.zeros(k))
            bounds = [(0, None)] * (n_m * k) + [(None, None)] * k
        res = minimize(loss, x0, jac=True, method="L-BFGS-B", bounds=bounds)
        self.coef_ = res.x[:-1] if k == 2 else res.x[:n_m * k].reshape(n_m, k)
        self.intercept_ = res.x[-1] if k == 2 else res.x[n_m * k:]
        self.estimators_ = [clone(est).fit(X, y) for _, est in self.estimators]
        self.classes_ = np.arange(k)
        return self

    def predict_proba(self, X):
        F = self._features([full_proba(e, X, self.n_classes) for e in self.estimators_])
        return self._combine(F, self.coef_, self.intercept_)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def weights(self):
        names = [n for n, _ in self.estimators]
        if self.n_classes == 2:
            return dict(zip(names, np.round(self.coef_, 4).tolist()))
        return {n: np.round(row, 4).tolist() for n, row in zip(names, self.coef_)}


# The ordinal baseline


class OrdinalLogit(ClassifierMixin, BaseEstimator):
    """Proportional-odds logistic regression: P(Y <= k) = F(t_k - x'b), one
    slope per predictor and K - 1 cutoffs t_k on the logit scale. Wrapped so it can sit in a
    scikit-learn pipeline. The predictors must not contain a constant column (one-hot encode
    with drop="first").

    `C` as in scikit-learn's LogisticRegression: C = infinity (the default) is the plain
    model, fitted by statsmodels' OrderedModel; a finite C adds a ridge penalty on the
    slopes, never on the cutoffs, minimising 0.5 * |b|^2 + C * (sum of the rows' negative
    log-likelihoods). statsmodels has no penalised fit for this model, so the penalised one
    is fitted here, with L-BFGS-B and the exact gradient, in OrderedModel's own
    parametrisation (first cutoff, then the log of each gap), so both give the same
    numbers as C grows. Scale the predictors first: the penalty depends on their units."""

    def __init__(self, C=np.inf, maxiter=2000):
        self.C = C
        self.maxiter = maxiter

    def fit(self, X, y):
        y = np.asarray(y, dtype=int)
        X = np.asarray(X, dtype=float)
        self.classes_ = np.unique(y)
        codes = np.searchsorted(self.classes_, y)
        if self.C == np.inf:
            import pandas as pd
            from statsmodels.miscmodels.ordinal_model import OrderedModel

            endog = pd.Series(pd.Categorical(codes, categories=range(len(self.classes_)), ordered=True))
            result = OrderedModel(endog, X, distr="logit").fit(method="bfgs", maxiter=self.maxiter,
                                                                disp=False)
            params = np.asarray(result.params)
            self.converged_ = bool(result.mle_retvals.get("converged", True))
        else:
            params = self._penalised(X, codes, len(self.classes_))
        self.coef_ = params[:X.shape[1]]
        self.threshold_params_ = params[X.shape[1]:]
        return self

    @staticmethod
    def _cutoffs(a):
        """OrderedModel's parametrisation: the first cutoff, then the log of each gap."""
        return np.cumsum(np.concatenate([a[:1], np.exp(a[1:])]))

    def _penalised(self, X, codes, k):
        n, p = X.shape
        F = lambda u: 1 / (1 + np.exp(-u))  # noqa: E731
        lo, hi = codes - 1, codes   # the row's class lies between cutoff lo and cutoff hi

        def objective(theta):
            b, a = theta[:p], theta[p:]
            t = np.concatenate([[-np.inf], self._cutoffs(a), [np.inf]])
            eta = X @ b
            u_hi, u_lo = t[hi + 1] - eta, t[lo + 1] - eta
            Fh, Fl = F(u_hi), F(u_lo)
            prob = np.clip(Fh - Fl, 1e-300, None)
            fh = np.where(np.isfinite(u_hi), Fh * (1 - Fh), 0.0)
            fl = np.where(np.isfinite(u_lo), Fl * (1 - Fl), 0.0)
            value = 0.5 * b @ b - self.C * np.sum(np.log(prob))
            # d log prob / d eta, and / d each cutoff
            g_eta = -(fh - fl) / prob
            g_t = np.zeros(k - 1)
            np.add.at(g_t, hi[hi < k - 1], (fh / prob)[hi < k - 1])
            np.add.at(g_t, lo[lo >= 0], -(fl / prob)[lo >= 0])
            # cutoff j = a_0 + sum of exp(a_m) for m = 1..j
            g_a = np.empty(k - 1)
            g_a[0] = g_t.sum()
            for m_ in range(1, k - 1):
                g_a[m_] = np.exp(a[m_]) * g_t[m_:].sum()
            grad = np.concatenate([b - self.C * (X.T @ g_eta), -self.C * g_a])
            return value, grad

        share = np.bincount(codes, minlength=k) / n
        start = np.log(np.cumsum(share)[:-1] / (1 - np.cumsum(share)[:-1]))   # the marginal cutoffs
        a0 = np.concatenate([start[:1], np.log(np.maximum(np.diff(start), 1e-3))])
        res = minimize(objective, np.concatenate([np.zeros(p), a0]), jac=True, method="L-BFGS-B",
                       options={"maxiter": self.maxiter})
        self.converged_ = bool(res.success)
        return res.x

    def predict_proba(self, X):
        t = np.concatenate([[-np.inf], self._cutoffs(self.threshold_params_), [np.inf]])
        cdf = 1 / (1 + np.exp(-(t[None, :] - (np.asarray(X, dtype=float) @ self.coef_)[:, None])))
        return np.diff(cdf, axis=1)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


# Diagnostic pieces


def fold_curves(y01, s):
    """One outer fold's ROC curve (true-positive rate at CURVE_GRID false-positive rates)
    and precision-recall curve (precision at CURVE_GRID recalls), with their areas; None
    when the fold holds one class only. Precision is the interpolated one, the best
    precision at that recall or above, so a fold
    whose top-scored row is wrong does not drag the curve to 0 at recall 0."""
    if y01.min() == y01.max():
        return None
    fpr, tpr, _ = roc_curve(y01, s)
    precision, recall, _ = precision_recall_curve(y01, s)   # recall from 1 down to 0
    best = np.maximum.accumulate(precision)
    return (np.interp(CURVE_GRID, fpr, tpr), np.interp(CURVE_GRID, recall[::-1], best[::-1]),
            roc_auc_score(y01, s), average_precision_score(y01, s))


def calibration_fit(y01, p):
    """Calibration intercept a and slope b: b from logit P(Y = 1) = a' + b logit(p);
    a, the calibration-in-the-large, from logit P(Y = 1) = a + logit(p), the slope
    held at 1, so that a alone says whether the probabilities are too high (a < 0) or too
    low (a > 0) on average. a = 0 and b = 1 when calibrated; None when not estimable."""
    import statsmodels.api as sm

    p = np.clip(np.asarray(p, dtype=float), EXTREME, 1 - EXTREME)
    z = np.log(p / (1 - p))
    if np.ptp(z) == 0 or y01.min() == y01.max():
        return None, None
    try:
        y = np.asarray(y01, dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            slope = sm.Logit(y, sm.add_constant(z)).fit(disp=0).params[1]
            large = sm.Logit(y, np.ones((len(z), 1)), offset=z).fit(disp=0).params[0]
        return round(float(large), 4), round(float(slope), 4)
    except Exception:
        return None, None


# Calibration after fitting: learned on saved out-of-fold
# probabilities, never by fitting the model again.


class ProbabilityCalibrator:
    """A monotone correction of a model's probabilities, learned on probabilities the model
    gave to rows it was not fitted on. Two classes: on the positive class, `"sigmoid"`
    (a logistic regression on the log-odds) or `"isotonic"` (an increasing
    staircase). Several classes: each class against the rest, then
    every row rescaled to sum to 1, as scikit-learn's CalibratedClassifierCV does."""

    def __init__(self, method):
        self.method = method

    def _one(self, p, y01):
        if y01.min() == y01.max():   # one class only in the rows learned on
            return float(y01[0])
        if self.method == "sigmoid":
            z = np.log(np.clip(p, EXTREME, 1 - EXTREME) / np.clip(1 - p, EXTREME, 1 - EXTREME))
            return LogisticRegression(C=np.inf, max_iter=1000).fit(z.reshape(-1, 1), y01)
        return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y01)

    def _apply(self, j, p):
        part = self.parts_[j]
        if isinstance(part, float):
            return np.full(len(p), part)
        if self.method == "sigmoid":
            z = np.log(np.clip(p, EXTREME, 1 - EXTREME) / np.clip(1 - p, EXTREME, 1 - EXTREME))
            return part.predict_proba(z.reshape(-1, 1))[:, 1]
        return part.predict(p)

    def fit(self, P, y):
        y = np.asarray(y, dtype=int)
        targets = [1] if P.shape[1] == 2 else range(P.shape[1])
        self.parts_ = {j: self._one(P[:, j], (y == j).astype(int)) for j in targets}
        return self

    def transform(self, P):
        if P.shape[1] == 2:
            q = np.clip(self._apply(1, P[:, 1]), EXTREME, 1 - EXTREME)
            return np.column_stack([1 - q, q])
        Q = np.clip(np.column_stack([self._apply(j, P[:, j]) for j in range(P.shape[1])]),
                    EXTREME, 1 - EXTREME)
        return Q / Q.sum(axis=1, keepdims=True)


class CalibratedModel(ClassifierMixin, BaseEstimator):
    """The final model with its calibrator on top: the model is not fitted again; its
    probabilities pass through the calibrator, and its rule (if any) acts on the result."""

    def __init__(self, model=None, calibrator=None):
        self.model = model
        self.calibrator = calibrator

    @property
    def classes_(self):
        return self.model.classes_

    def predict_proba(self, X):
        return self.calibrator.transform(self.model.predict_proba(X))

    def decide(self, P):
        return self.model.decide(P)

    def predict(self, X):
        labels = self.decide(self.predict_proba(X))
        if labels is None:
            raise ValueError("this model reports probabilities only: the main metric needs no "
                             "cutoff and none was given")
        return labels

    def record(self):
        return {**self.model.record(), "calibrator": self.calibrator.method}


def bin_count(n):
    """Bins of a binned residual plot: sqrt(n) from 100
    rows, 10 between 11 and 99, n / 2 below."""
    if n >= 100:
        return int(math.sqrt(n))
    return 10 if n > 10 else max(1, n // 2)


def binned_residuals(x, resid, p):
    """Binned residuals: rows sorted by the predictor and cut into bins of equal
    size; each bin's mean predictor value, mean residual y - p, and the band
    +-2 sqrt(p(1 - p) / n_bin) from its mean probability. A text predictor, or a numeric
    one with 10 values or fewer, gets one bin per value. Returns (x, residual, band,
    text labels or None)."""
    x = pd.Series(np.asarray(x)).reset_index(drop=True)
    resid, p = np.asarray(resid, dtype=float), np.asarray(p, dtype=float)
    numeric = pd.api.types.is_numeric_dtype(x)
    if not numeric or x.nunique() <= 10:
        values = sorted(x.dropna().unique(), key=float if numeric else str)
        groups = [np.flatnonzero((x == v).to_numpy()) for v in values]
        labels = [str(v) for v in values]
    else:
        groups = np.array_split(np.argsort(x.to_numpy(), kind="stable"), bin_count(len(x)))
        labels = None
    xs, rs, bands = [], [], []
    for g in groups:
        if len(g):
            pbar = p[g].mean()
            xs.append(float(x.iloc[g].mean()) if labels is None else len(xs))
            rs.append(float(resid[g].mean()))
            bands.append(2 * math.sqrt(max(pbar * (1 - pbar), 0) / len(g)))
    return np.array(xs), np.array(rs), np.array(bands), labels


def show_figure(fig):
    """Shown in the notebook whatever the plotting backend; nothing outside one."""
    try:
        from IPython import get_ipython
        from IPython.display import display
        if get_ipython() is not None:
            display(fig)
    except ImportError:
        pass


def _calibration_axes(ax_cal, ax_hist, y01, p, label, other, name, ab):
    """Calibration curve of p = P(label), and the histograms of p for the rows truly of
    `label` and truly `other`."""
    from sklearn.calibration import calibration_curve

    ax_cal.plot([0, 1], [0, 1], color="grey", lw=1, ls="--")
    if np.ptp(p) > 0:
        observed, predicted = calibration_curve(y01, p, n_bins=CALIBRATION_BINS, strategy="quantile")
        ax_cal.plot(predicted, observed, marker="o")
    a, b = ab
    detail = ("slope and intercept not estimable" if b is None
              else f"slope {b:.2f}, intercept (in the large) {a:.2f}")
    ax_cal.set(title=f"{name}: calibration, {label}\n{detail}", xlabel="predicted probability",
               ylabel="observed share", xlim=(0, 1), ylim=(0, 1))
    bins = np.linspace(0, 1, 21)
    ax_hist.hist(p[y01 == 1], bins=bins, alpha=.55, label=f"true {label}")
    ax_hist.hist(p[y01 == 0], bins=bins, alpha=.55, label=f"true {other}")
    ax_hist.set(title=f"{name}: predicted probability of {label}, by true class",
                xlabel=f"p({label})", ylabel="rows")
    ax_hist.legend(fontsize=8)


def _confusion_axes(ax, cm, classes, title):
    ax.imshow(cm, cmap="Blues")
    rotate = 45 if len(classes) > 4 else 0
    ax.set_xticks(range(len(classes)), labels=classes, rotation=rotate)
    ax.set_yticks(range(len(classes)), labels=classes)
    for i, j in np.ndindex(cm.shape):
        ax.text(j, i, f"{cm[i, j]:g}", ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(title=title, xlabel="predicted", ylabel="true")


# Plan checks


def class_order(task, scope, scan):
    """The classes in the order the models see them (positions 0..K-1), as text spelled
    like the scan's class_shares. Two classes: the positive class last (position 1).
    Ordered classes: lowest first. Raises ValueError when it cannot be settled."""
    shares = (scan.get("target") or {}).get("class_shares") or {}
    levels = list(shares)
    if not levels:
        raise ValueError("the scan holds no class shares for the outcome; rerun it with --target")
    scope = scope or {}
    if task == "binary_classification":
        positive = scope.get("positive_class")
        if positive is None or str(positive) not in levels or len(levels) != 2:
            raise ValueError("two classes need `positive_class` in the scope contract, one of "
                             f"{levels}")
        return [l for l in levels if l != str(positive)] + [str(positive)]
    if task == "ordinal_classification":
        order = scope.get("level_order")
        if order is not None:
            if sorted(map(str, order)) != sorted(levels):
                raise ValueError(f"`level_order` must list every level once: {levels}")
            return [str(o) for o in order]
        try:
            return sorted(levels, key=float)
        except ValueError:
            raise ValueError("ordered text classes need `level_order` in the scope contract")
    return sorted(levels)


PENALISABLE = (LogisticRegression, OrdinalLogit)


def logistic_parts(est):
    """Every LogisticRegression (not the CV one) and OrdinalLogit inside `est`, with the full
    name of its C."""
    found = [(est, "C")] if type(est) in PENALISABLE else []
    for key, value in est.get_params(deep=True).items():
        if type(value) in PENALISABLE:
            found.append((value, f"{key}__C"))
    return found


def is_plain(lr):
    """Unpenalised: C = infinity (scikit-learn 1.8+), or the old penalty=None."""
    return lr.C == np.inf or getattr(lr, "penalty", "l2") is None


class ClassificationStage(m.ModelStage):
    """One run folder's model stage, for classes. Constructing it already checks
    everything; see `modelling.ModelStage` for the shared steps."""

    TASKS = TASKS
    HIGHER_IS_BETTER = HIGHER_IS_BETTER
    REFERENCE = "DummyClassifier(strategy='prior'), the class shares as every row's probability"
    metric_function = staticmethod(metric_function)

    @staticmethod
    def check_task(v, task, design, scope, scan):
        if task not in TASKS:
            v.fail("not_classification", f"this module covers classes only; the task is {task!r}")
            return
        try:
            class_order(task, scope, scan)
        except ValueError as exc:
            v.fail("no_class_order", str(exc))
        primary = norm(design.get("primary_metric"))
        used = [primary] + [norm(x) for x in design.get("secondary_metrics") or []]
        wrong = [x for x in used if x not in TASK_METRICS[task]]
        if wrong:
            v.fail("metric_not_for_task", f"{wrong} are not metrics for {task}; use one of "
                   f"{sorted(TASK_METRICS[task])}")
        if decision_rule(task, primary, design) is None:
            needing = [x for x in used[1:] if x in LABEL_METRICS]
            if needing:
                v.fail("cutoff_secondary_without_cutoff",
                       f"{needing} score answers, but `{primary}` needs no cutoff and none was "
                       "given: the models report probabilities only")

    @staticmethod
    def check_model(v, name, e, est, role, loss, primary):
        if role == "reference":
            ref = m.final_step(est)
            if not isinstance(ref, DummyClassifier) or ref.strategy != "prior":
                v.fail("reference_not_prior",
                       f"{name}: the reference must be DummyClassifier(strategy='prior'): the "
                       "class shares as every row's probability")
        elif loss not in LOSSES:
            v.fail("no_loss", f"{name}: `loss` must be one of {sorted(LOSSES)}")
        if not hasattr(est, "predict_proba"):
            v.fail("no_probabilities",
                   f"{name}: the model gives no class probabilities. For SVC use "
                   "CalibratedClassifierCV(SVC(), ensemble=False), its settings named "
                   "`estimator__C` etc.")
        for part in m.parts(est):
            if type(part).__module__.startswith("imblearn") and hasattr(part, "fit_resample"):
                v.fail("resampling",
                       f"{name}: {type(part).__name__} resamples the training rows. No "
                       "oversampling, undersampling or SMOTE: the cutoff or class rule, set "
                       "on the main metric, handles rare classes, and resampling distorts the "
                       "probabilities")
            if isinstance(part, CalibratedClassifierCV) and part.estimator is not None \
                    and hasattr(part.estimator, "predict_proba"):
                v.fail("calibrator_in_plan",
                       f"{name}: a calibrator inside the plan refits the model inside every fit. "
                       "Calibration comes after the table, only for log loss or Brier, and only "
                       "if the user agrees: stage.calibrate(...), on the saved probabilities. "
                       "CalibratedClassifierCV belongs in the plan only around a model with no "
                       "probabilities of its own (SVC)")
        space, fixed = e.get("search_space") or {}, e.get("fixed_by_user") or {}
        for lr, cname in logistic_parts(est):
            if not is_plain(lr) and cname not in space and cname not in fixed:
                v.fail("logistic_fixed_penalty",
                       f"{name}: {type(lr).__name__} has a fixed penalty (C = {lr.C}; "
                       "LogisticRegression is penalised by default). Make it plain (C=np.inf), "
                       f"or tune `{cname}` in `search_space`"
                       + (", or use LogisticRegressionCV" if type(lr) is LogisticRegression else ""))

    @staticmethod
    def check_baselines(v, baselines, models, verdict, task):
        if not baselines:
            v.fail("no_baseline", "the slate needs a linear baseline: logistic regression "
                   "(OrdinalLogit for ordered classes)")
        for n in baselines:
            if n not in models:
                continue
            final = m.final_step(models[n])
            wanted = OrdinalLogit if task == "ordinal_classification" else LogisticRegression
            if not isinstance(final, wanted):
                v.fail("baseline_not_logistic",
                       f"{n}: the baseline must be {wanted.__name__}"
                       + (" (or LogisticRegressionCV)" if wanted is LogisticRegression else ""))
            elif verdict in {"close", "equal", "above"} and type(final) in PENALISABLE \
                    and is_plain(final) and not m.has_reducer(models[n]):
                # penalised, or fitted on principal components 
                v.fail("plain_logistic_with_many_predictors",
                       f"{n}: your verdict says p is {verdict} n, so the baseline must be "
                       "penalised with C tuned, or fitted on principal components (a PCA "
                       "step in its pipeline), not plain on the columns")

    def _read_outcome(self):
        """The classes as positions 0..K-1 in `self.classes` order."""
        self.task = norm((self.scope or {}).get("task_type")
                         or (self.scan.get("target") or {}).get("task_type"))
        self.classes = class_order(self.task, self.scope, self.scan)
        self.rule = decision_rule(self.task, norm(self.design.get("primary_metric")), self.design)
        index = {c: i for i, c in enumerate(self.classes)}
        return np.array([index[str(x)] for x in self.df[self.outcome]], dtype=int)

    def _tuning_metric(self):
        if self.rule == "tuned_cutoff":
            return "average_precision"
        if self.rule == "searched_weights":
            return "log_loss"
        return self.primary

    def _inner_splitter(self):
        """The inner folds: time order when the data is ordered; stratified when the outer
        folds are, or the classes were judged imbalanced; plain otherwise."""
        k = int((self.design.get("tuning") or {}).get("inner_folds") or m.DEFAULT_SELECTION_FOLDS)
        if self.time_aware:
            return TimeSeriesSplit(n_splits=k)
        verdict = (self.design.get("imbalance") or {}).get("verdict")
        if norm(self.design["scheme"]) in STRATIFIED or verdict is True:
            return StratifiedKFold(n_splits=k, shuffle=True, random_state=self.seed)
        return KFold(n_splits=k, shuffle=True, random_state=self.seed)

    def _inner(self, rows):
        return [(rows[a], rows[b]) for a, b in self._inner_splitter().split(rows, self.y[rows])]

    def _fit(self, est, rows, decide=False):
        reference = isinstance(m.final_step(est), DummyClassifier)
        model = Decided(estimator=est, rule=self.rule, metric=self.primary, design=self.design,
                        classes=self.classes, cv=self._inner_splitter(), tune=decide,
                        reference=reference)
        return model.fit(self.X.iloc[rows], self.y[rows])

    def _predict(self, fitted, X):
        P = fitted.predict_proba(X)
        return Pred(P, fitted.decide(P), self.classes)

    def _prediction_columns(self, pred):
        """The columns predict() puts beside the rows: the probability of every class and,
        when the model has a cutoff or a rule, its answer."""
        cols = {f"p_{c}": pred.P[:, j] for j, c in enumerate(pred.classes)}
        if pred.labels is not None:
            cols["answer"] = [pred.classes[int(i)] for i in pred.labels]
        return cols

    def _oof_rows(self, f, name, rows, pred):
        out = []
        for i, r in enumerate(rows):
            line = {"row": int(r), "fold": f["fold"], "repeat": f["repeat"], "candidate": name,
                    "y": self.classes[self.y[r]],
                    "prediction": None if pred.labels is None else self.classes[pred.labels[i]]}
            line.update({f"p_{c}": float(pred.P[i, k]) for k, c in enumerate(self.classes)})
            out.append(line)
        return out

    def _stack(self, members, tuned):
        return StackLogit([(n, clone(tuned[n])) for n in members],
                          cv=StratifiedKFold(n_splits=STACK_FOLDS, shuffle=True, random_state=self.seed),
                          n_classes=len(self.classes))

    def _stack_weights(self, fitted):
        inner = getattr(fitted, "estimator_", None)
        return inner.weights() if isinstance(inner, StackLogit) else None

    def _decision(self, fitted):
        return fitted.record() if isinstance(fitted, (Decided, CalibratedModel)) else None

    def _harness_files(self):
        return super()._harness_files() + [__file__]

    # Diagnostics. All from the saved out-of-fold probabilities.

    def run(self, refit=False):
        """As `modelling.ModelStage.run`, then the ROC and precision-recall curves of every
        candidate, drawn once with the table and always kept (diagnostics/curves*.png).
        A plan already scored is not fitted again and its curves are not redrawn."""
        import matplotlib.pyplot as plt

        if self._already_scored(refit):
            return super().run(refit)
        table = super().run(refit)
        paths, figs = self._curves()
        if figs:
            show_figure(figs[0])
        for fig in figs:
            plt.close(fig)
        self.cv["curves"] = [str(p) for p in paths]
        self._write_cv()
        return table

    def _codes(self, values):
        """Class positions of values read back from oof_predictions.csv; -1 = no answer."""
        index = {c_: i for i, c_ in enumerate(self.classes)}
        out = []
        for v in values:
            if isinstance(v, (float, np.floating)):
                if np.isnan(v):
                    out.append(-1)
                    continue
                if float(v).is_integer():
                    v = int(v)
            out.append(index.get(str(v), -1))
        return np.array(out, dtype=int)

    def _targets(self):
        """The classes looked at one by one: the positive class, or every class."""
        return [1] if len(self.classes) == 2 else list(range(len(self.classes)))

    def _oof_of(self, name, all_repeats=False):
        """One model's out-of-fold rows (the first repeat, so each row once, unless
        `all_repeats`), their true class positions, and their probabilities."""
        if not hasattr(self, "oof"):
            raise m.Refused("run() first: diagnostics use the out-of-fold probabilities")
        d = self.oof[self.oof.candidate == name]
        if not all_repeats:
            d = d[d.repeat == 1]
        if d.empty:
            raise m.Refused(f"no out-of-fold predictions for {name!r}")
        return d, self._codes(d.y), d[[f"p_{c_}" for c_ in self.classes]].to_numpy(dtype=float)

    def _answers(self, name):
        """Every repeat's out-of-fold answers of one model: (true, answer, repeats), or None
        when the model has no cutoff or class rule."""
        d, y, _ = self._oof_of(name, all_repeats=True)
        lab = self._codes(d.prediction)
        if (lab < 0).any():
            return None
        return y, lab, int(d.repeat.nunique())

    def _confusion(self, name):
        """The confusion matrix out of fold: every outer fold's counts added, divided by the
        number of repeats, so the total is the number of rows used."""
        got = self._answers(name)
        if got is None:
            return None
        y, lab, repeats = got
        return confusion_matrix(y, lab, labels=list(range(len(self.classes)))) / repeats

    def _cutoffs(self, name):
        """Each outer fold's tuned cutoff and its curve on the inner folds, for one model."""
        out = []
        for f in (getattr(self, "cv", None) or {}).get("folds", []):
            dec = (f.get("decisions") or {}).get(name) or {}
            if dec.get("cutoff_curve"):
                out.append({"fold": f["fold"], "repeat": f["repeat"], "cutoff": dec["cutoff"],
                            "curve": dec["cutoff_curve"]})
        return out

    def _curves(self):
        """ROC and precision-recall curves, every candidate on one plot (several classes:
        each class against the rest, CLASSES_PER_PAGE classes per page). One curve per
        model = the average of its outer-fold curves, each from its own fit (vertical
        averaging); the legend gives the mean area over the folds +- its
        standard error. The reference is drawn as the diagonal and as the class share."""
        import matplotlib.pyplot as plt

        folder = self.dir / "diagnostics"
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("curves*.png"):
            old.unlink()
        names = [n for n in self.table_.index if n != self.reference]
        targets, cols = self._targets(), [f"p_{c_}" for c_ in self.classes]
        curves = {}
        for n in names:
            d = self.oof[self.oof.candidate == n]
            for k in targets:
                per_fold = [fold_curves((self._codes(g.y) == k).astype(int), g[cols[k]].to_numpy(dtype=float))
                            for _, g in d.groupby(["fold", "repeat"])]
                curves[n, k] = [x for x in per_fold if x is not None]

        def mean_se(v):
            se = np.std(v, ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float("nan")
            return f"{np.mean(v):.3f} ± {se:.3f}"

        pages = [targets[i:i + CLASSES_PER_PAGE] for i in range(0, len(targets), CLASSES_PER_PAGE)]
        paths, figs = [], []
        for j, page in enumerate(pages, 1):
            fig, axes = plt.subplots(len(page), 2, figsize=(12, 4.8 * len(page)), squeeze=False)
            for row, k in zip(axes, page):
                label = self.classes[k]
                what = f"positive class {label}" if len(self.classes) == 2 else f"class {label} against the rest"
                share = float(np.mean(self.y[self.used] == k))
                row[0].plot([0, 1], [0, 1], color="grey", lw=1, ls="--", label="reference (area 0.5)")
                row[1].axhline(share, color="grey", lw=1, ls="--", label=f"reference (share {share:.2f})")
                for n in names:
                    fc = curves[n, k]
                    if fc:
                        row[0].plot(CURVE_GRID, np.mean([x[0] for x in fc], axis=0),
                                    label=f"{n}  ROC-AUC {mean_se([x[2] for x in fc])}")
                        row[1].plot(CURVE_GRID, np.mean([x[1] for x in fc], axis=0),
                                    label=f"{n}  PR-AUC {mean_se([x[3] for x in fc])}")
                row[0].set(title=f"ROC, {what}", xlabel="false-positive rate",
                           ylabel="true-positive rate", xlim=(0, 1), ylim=(0, 1.02))
                row[1].set(title=f"precision-recall, {what}", xlabel="recall", ylabel="precision",
                           xlim=(0, 1), ylim=(0, 1.02))
                row[0].legend(fontsize=8, loc="lower right")
                row[1].legend(fontsize=8, loc="best")
            fig.tight_layout()
            paths.append(folder / ("curves.png" if len(pages) == 1 else f"curves_{j}.png"))
            fig.savefig(paths[-1], dpi=110)
            figs.append(fig)
        return paths, figs

    def _cutoff_axes(self, ax, name, cuts):
        """The cutoff picture: per outer fold, the main metric against the cutoff on that
        fold's inner folds (what chose the cutoff), a dot at the cutoff chosen."""
        sign = 1 if self._higher(self.primary) else -1   # the scorer negates a lower-is-better metric
        for c_ in cuts:
            x = np.array(c_["curve"]["cutoffs"])
            s = sign * np.array(c_["curve"]["scores"])
            line, = ax.plot(x, s, lw=1, alpha=.8,
                            label=f"fold {c_['fold']}" + (f", repeat {c_['repeat']}" if c_["repeat"] > 1 else ""))
            ax.scatter([c_["cutoff"]], [np.interp(c_["cutoff"], x, s)], color=line.get_color(), zorder=3)
        listed = ", ".join(f"{c_['cutoff']:.2f}" for c_ in cuts[:12]) + (" ..." if len(cuts) > 12 else "")
        ax.set(title=f"{name}: {self.primary} against the cutoff, inner folds\nchosen: {listed}",
               xlabel="cutoff", ylabel=self.primary)
        if len(cuts) <= 10:
            ax.legend(fontsize=7)

    def _draw(self, name, folder, predictors=True):
        """Pages of one model. Two classes: `<name>_overall.png` (calibration, the
        probabilities by true class, confusion matrix, cutoff picture). Several classes:
        `<name>_overall.png` (confusion matrix) and `<name>_classes_<k>.png` (calibration and
        probabilities, each class against the rest). Then the binned residuals against every
        predictor, PAGE per page: `<name>_predictors_<k>.png`, or with several classes one
        set per class, `<name>_predictors_c<class position>_<k>.png`. Returns the paths."""
        import matplotlib.pyplot as plt

        d, y, P = self._oof_of(name)
        folder.mkdir(parents=True, exist_ok=True)
        K = len(self.classes)
        cm = self._confusion(name)
        paths, figs = [], []

        def save(fig, stem):
            fig.tight_layout()
            paths.append(folder / f"{name}_{stem}.png")
            fig.savefig(paths[-1], dpi=110)
            figs.append(fig)

        def no_answers(ax):
            ax.axis("off")
            ax.text(.5, .5, "no cutoff or class rule:\nthis model reports probabilities only",
                    ha="center", va="center")

        if K == 2:
            neg, pos = self.classes
            y01 = (y == 1).astype(int)
            fig, axes = plt.subplots(2, 2, figsize=(12, 9.6))
            _calibration_axes(axes[0, 0], axes[0, 1], y01, P[:, 1], pos, neg, name,
                              calibration_fit(y01, P[:, 1]))
            if cm is None:
                no_answers(axes[1, 0])
            else:
                _confusion_axes(axes[1, 0], cm, self.classes, f"{name}: confusion matrix, out of fold")
            cuts = self._cutoffs(name)
            if cuts:
                self._cutoff_axes(axes[1, 1], name, cuts)
            else:
                axes[1, 1].axis("off")
            save(fig, "overall")
        else:
            side = max(5.0, 0.6 * K + 3)
            fig, ax = plt.subplots(figsize=(side + 1, side))
            if cm is None:
                no_answers(ax)
            else:
                _confusion_axes(ax, cm, self.classes, f"{name}: confusion matrix, out of fold")
            save(fig, "overall")
            for j, i in enumerate(range(0, K, CLASSES_PER_PAGE), 1):
                page = list(range(K))[i:i + CLASSES_PER_PAGE]
                fig, axes = plt.subplots(len(page), 2, figsize=(12, 4.6 * len(page)), squeeze=False)
                for row, k in zip(axes, page):
                    yk = (y == k).astype(int)
                    _calibration_axes(row[0], row[1], yk, P[:, k], self.classes[k], "other classes",
                                      name, calibration_fit(yk, P[:, k]))
                save(fig, f"classes_{j}")

        if predictors:
            cols = list(self.plan["predictors"])
            Xd = self.df.iloc[d.row.to_numpy()]
            for k in self._targets():
                resid = (y == k).astype(int) - P[:, k]
                what = "" if K == 2 else f", class {self.classes[k]}"
                for j in range(math.ceil(len(cols) / m.PAGE)):
                    page = cols[j * m.PAGE:(j + 1) * m.PAGE]
                    n_rows = math.ceil(len(page) / 3)
                    fig, axes = plt.subplots(n_rows, 3, figsize=(13, 3.6 * n_rows), squeeze=False)
                    axes = axes.ravel()
                    for ax, col in zip(axes, page):
                        xs, rs, band, labels = binned_residuals(Xd[col], resid, P[:, k])
                        order = np.argsort(xs)
                        ax.scatter(xs, rs, s=14)
                        ax.plot(xs[order], band[order], color="grey", lw=1)
                        ax.plot(xs[order], -band[order], color="grey", lw=1)
                        ax.axhline(0, color="grey", lw=.8, ls="--")
                        if labels is not None:
                            ax.set_xticks(range(len(labels)), labels=labels,
                                          rotation=45 if len(labels) > 5 else 0)
                        ax.set(title=f"{name}{what}: binned residual vs {col}", xlabel=col,
                               ylabel="mean of y - p per bin")
                    for ax in axes[len(page):]:
                        ax.axis("off")
                    save(fig, f"predictors_{j + 1}" if K == 2 else f"predictors_c{k}_{j + 1}")
        return paths, figs

    def _separation(self, name):
        """The baseline fitted on every non-test row, with the settings written in the plan:
        how many of those rows get a probability of practically 0 or 1, its largest
        coefficient, and whether the fit converged. Under (quasi-)complete separation the
        maximum-likelihood estimates do not exist. Numbers only."""
        est = clone(self.models[name])
        rows = self.used
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            est.fit(self.X.iloc[rows], self.y[rows])
            P = full_proba(est, self.X.iloc[rows], len(self.classes))
        final = m.final_step(est)
        coef = np.abs(np.asarray(getattr(final, "coef_", []), dtype=float)).ravel()
        converged = getattr(final, "converged_", None)
        if converged is None:
            converged = np.max(getattr(final, "n_iter_", 0)) < getattr(final, "max_iter", np.inf)
        notes = sorted({str(w.message).splitlines()[0][:160] for w in caught
                        if "onvergence" in w.category.__name__})
        return {"rows": int(len(rows)), "settings": "as written in the plan, not the tuned values",
                "rows_practically_0_or_1": int(np.sum(P.max(axis=1) > 1 - EXTREME)),
                "practically_means": f"within {EXTREME:g} of 0 or 1",
                "largest_abs_coefficient": round(float(coef.max()), 4) if coef.size else None,
                "coefficient_scale": "as the model sees the predictors, after any scaling in its pipeline",
                "converged": bool(converged) and not notes,
                "convergence_warnings": notes}

    def diagnose(self, name, show=True):
        """Out-of-fold diagnostics of one model: numbers and pages. You judge them.
        Always: calibration (curve; slope b and calibration-in-the-large a, the
        intercept with the slope held at 1; Brier score), the predicted probabilities by true class, and the
        binned residuals against every predictor. With a cutoff
        or class rule: the confusion matrix and scikit-learn's classification report; with a
        tuned cutoff, the cutoff picture. Linear models: the VIF. The baseline: the
        separation check. Several classes: each class against the rest. Pages go to
        diagnostics/working/ (removed by choose()); the baseline's are kept in diagnostics/."""
        import matplotlib.pyplot as plt

        d, y, P = self._oof_of(name)
        K = len(self.classes)
        out = {"model": name, "n": int(len(d)),
               "rule": self.rule or "none: the model reports probabilities only",
               "brier_score": round(metric_function("brier_score", self.design)(y, Pred(P, None, self.classes)), 4)}
        cal = {}
        for k in self._targets():
            a, b = calibration_fit((y == k).astype(int), P[:, k])
            cal[str(self.classes[k])] = {"intercept": a, "slope": b}
        out["calibration"] = cal
        out["calibration_note"] = ("on the out-of-fold rows: slope b from logit P(Y = class) = a' + b "
                                   "logit(p), b < 1 the probabilities are too extreme, b > 1 too "
                                   "timid; intercept a (calibration-in-the-large) from logit P(Y = "
                                   "class) = a + logit(p) with the slope held at 1, a < 0 the "
                                   "probabilities are too high on average, a > 0 too low; a = 0 and "
                                   "b = 1 when calibrated"
                                   + ("" if K == 2 else "; each class against the rest"))
        got = self._answers(name)
        if got is None:
            out["answers"] = "none: no cutoff or class rule, so no confusion matrix or report"
        else:
            yy, lab, repeats = got
            cm = confusion_matrix(yy, lab, labels=list(range(K))) / repeats
            out["confusion_matrix"] = {str(t): {str(p): round(float(cm[i, j]), 1) for j, p in enumerate(self.classes)}
                                       for i, t in enumerate(self.classes)}
            out["confusion_note"] = ("rows = true class, columns = answer; every outer fold's counts "
                                     "added" + (f", divided by the {repeats} repeats" if repeats > 1 else ""))
            report = classification_report(yy, lab, labels=list(range(K)),
                                           target_names=[str(c_) for c_ in self.classes],
                                           output_dict=True, zero_division=0)
            out["classification_report"] = {   # support divided by the repeats, as the matrix
                key: ({kk: round(float(vv) / (repeats if kk == "support" else 1), 4) for kk, vv in val.items()}
                      if isinstance(val, dict) else round(float(val), 4)) for key, val in report.items()}
        cuts = self._cutoffs(name)
        if cuts:
            out["cutoffs_per_fold"] = [{"fold": c_["fold"], "repeat": c_["repeat"],
                                        "cutoff": round(c_["cutoff"], 4)} for c_ in cuts]
        weights = [{"fold": f["fold"], "repeat": f["repeat"], "weights": f["decisions"][name]["weights"]}
                   for f in (getattr(self, "cv", None) or {}).get("folds", [])
                   if "weights" in ((f.get("decisions") or {}).get(name) or {})]
        if weights:
            out["class_weights_per_fold"] = weights

        if norm(self.entries.get(name, {}).get("family")) == "linear":
            # as in regression: the columns the model receives, so the same for logistic regression
            out.update(self._vif_report(name))
        if name in self.baselines:
            out["separation"] = self._separation(name)

        pages, figs = self._draw(name, self.dir / "diagnostics" / "working")
        out["pages"] = [str(p) for p in pages]
        keep = pages if name in self.baselines else []
        for p in keep:
            shutil.copy2(p, self.dir / "diagnostics" / p.name)
        out["kept"] = [str(self.dir / "diagnostics" / p.name) for p in keep]
        if show and figs:
            show_figure(figs[0])
        for fig in figs:
            plt.close(fig)

        path = self.dir / "diagnostics.json"
        saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        saved[name] = out
        path.write_text(json.dumps(saved, indent=1), encoding="utf-8")
        return out

    def _keep_plots(self, chosen):
        """What stays in diagnostics/: the ROC and precision-recall curves, and every page of
        the baseline and of the chosen model, drawn again from oof_predictions.csv. The
        working pages are removed."""
        import matplotlib.pyplot as plt

        folder = self.dir / "diagnostics"
        for name in self.table_.index:
            if name == chosen or name in self.baselines:
                _, figs = self._draw(name, folder)
                for fig in figs:
                    plt.close(fig)
        shutil.rmtree(folder / "working", ignore_errors=True)

    # Calibration. Only when the main metric is log loss or Brier, only
    # if the user agrees, before the choice. Learned on the saved out-of-fold probabilities:
    # no model is fitted again.

    def _calibration_folds(self, name):
        """The model's out-of-fold rows (every repeat), their classes and probabilities, and
        per outer fold the rows it scores and the rows its calibrator learns on: the other
        folds of the same repeat; with time order, only the earlier ones (the first fold is
        then not scored)."""
        d, y, P = self._oof_of(name, all_repeats=True)
        fold, rep = d.fold.to_numpy(), d.repeat.to_numpy()
        out = []
        for f in self.cv["folds"]:
            here = (fold == f["fold"]) & (rep == f["repeat"])
            learn = (rep == f["repeat"]) & ((fold < f["fold"]) if self.time_aware else (fold != f["fold"]))
            if here.any() and learn.any() and f.get("n_train"):
                out.append((f, here, learn))
        return y, P, rep, out

    def _prob_scores(self, y, P):
        """Every metric of the design on these probabilities (the user's cutoff, if any,
        applied to them)."""
        labels = (P[:, 1] >= float(self.design["cutoff"])).astype(int) if self.rule == "user_cutoff" else None
        pred = Pred(P, labels, self.classes)
        out = {}
        for k in self.metrics:
            try:
                out[k] = float(self.metric_function(k, self.design)(y, pred))
            except ValueError:   # e.g. ROC-AUC on a fold holding one class
                pass
        return out

    def calibrate(self, name, method, reason, user_agreed):
        """Calibrate one scored candidate's probabilities, and measure whether it helps.
        Only when the main metric is log loss or Brier, and only if the user agreed (their
        words in `user_agreed`). `method`: "sigmoid" (2 numbers, works with few rows)
        or "isotonic" (any increasing shape, about 1000 or more rows to learn on); `reason`
        weighs the rows and the shape of the calibration curve.

        No model is fitted again. For each outer fold, a calibrator is learned on the
        model's out-of-fold probabilities of the other folds (time order: the earlier
        ones) and scores this fold: the main metric before and after, fold by fold, and the
        paired gap (after minus before, positive = worse) with its standard error.
        Call it for every close candidate, compare them with
        `compare(a, b, calibrated=True)`, then `choose(name, reason, calibrated=True)`: only
        the chosen model's calibrator goes onto the final model."""
        if not hasattr(self, "table_"):
            raise m.Refused("run() first")
        if self.primary not in CALIBRATION_METRICS:
            raise m.Refused(f"calibration only when the main metric is log loss or Brier; it is "
                            f"{self.primary}. A calibrator keeps the order of the rows, so it does "
                            "not change ROC-AUC, PR-AUC or answers at a tuned cutoff")
        if name not in self.table_.index:
            raise m.Refused(f"{name!r} is not a scored candidate: {list(self.table_.index)}")
        if name == self.reference:
            raise m.Refused("the reference is a yardstick, not a model to calibrate")
        if (self.cv or {}).get("final"):
            raise m.Refused("the final model is already fitted; calibrate before choose()")
        if method not in CALIBRATION_METHODS:
            raise m.Refused(f"method must be one of {sorted(CALIBRATION_METHODS)}")
        if not isinstance(reason, str) or len(reason.strip()) < 20:
            raise m.Refused("state why this method: the rows it learns on and the shape of the "
                            "calibration curve")
        if not isinstance(user_agreed, str) or not user_agreed.strip():
            raise m.Refused("calibration only if the user agrees: ask first, and give their "
                            "answer in `user_agreed`")
        y, P, rep, parts = self._calibration_folds(name)
        folds, ys, ps = [], [], []
        for f, here, learn in parts:
            cal = ProbabilityCalibrator(method).fit(P[learn], y[learn])
            Q = cal.transform(P[here])
            folds.append({"fold": f["fold"], "repeat": f["repeat"],
                          "n_train": f["n_train"], "n_test": f["n_test"], "n_learned_on": int(learn.sum()),
                          "scores": {"before": self._prob_scores(y[here], P[here]),
                                     "after": self._prob_scores(y[here], Q)}})
            if f["repeat"] == 1:   # each row once, for the calibration of the result
                ys.append(y[here])
                ps.append(Q)
        if len(folds) < 2:
            raise m.Refused("fewer than 2 folds can be scored: the gain cannot be measured")
        gap, se = m.paired_gap(folds, "after", "before", self.primary, self._higher(self.primary))

        def mean(side, k):
            vals = [f["scores"][side][k] for f in folds if k in f["scores"][side]]
            return float(np.mean(vals)) if vals else None
        after = [f["scores"]["after"][self.primary] for f in folds]
        result = {"model": name, "method": method, "reason": reason, "user_agreed": user_agreed,
                  "metric": self.primary, "folds_scored": len(folds),
                  "before": mean("before", self.primary), "after": mean("after", self.primary),
                  "after_se": float(np.std(after, ddof=1) / math.sqrt(len(after))),
                  "gap": gap, "gap_se": se,
                  "secondary": {k: {"before": mean("before", k), "after": mean("after", k)}
                                for k in self.metrics[1:]}}
        if len(self.classes) == 2 and ys:   # intercept and slope of the calibrated probabilities
            a, b = calibration_fit(np.concatenate(ys), np.concatenate(ps)[:, 1])
            result["calibration_after"] = {"intercept": a, "slope": b}
        self.cv.setdefault("calibration", {})[name] = {**result, "folds": folds}
        self._write_cv()
        self._log("calibrate", ok=True, **result)
        return result

    def calibration_table(self):
        """Every calibrated candidate: the main metric before and after (mean over the folds
        scored), the gap and its standard error."""
        cal = (getattr(self, "cv", None) or {}).get("calibration") or {}
        rows = [{"model": n, "method": r["method"], "folds_scored": r["folds_scored"],
                 f"{self.primary}_before": r["before"], f"{self.primary}_after": r["after"],
                 "after_se": r["after_se"], "gap": r["gap"], "gap_se": r["gap_se"]}
                for n, r in cal.items()]
        if not rows:
            return pd.DataFrame()
        return (pd.DataFrame(rows).set_index("model")
                .sort_values(f"{self.primary}_after", ascending=not self._higher(self.primary)))

    def compare(self, a, b, calibrated=False):
        """As `modelling.ModelStage.compare`; with `calibrated=True`, the two models'
        calibrated scores (both must have been calibrated), on the folds both scored."""
        if not calibrated:
            return super().compare(a, b)
        cal = (getattr(self, "cv", None) or {}).get("calibration") or {}
        missing = [n for n in (a, b) if n not in cal]
        if missing:
            raise m.Refused(f"calibrate {missing} first")
        fb = {(f["fold"], f["repeat"]): f for f in cal[b]["folds"]}
        folds = [{"n_train": f["n_train"], "n_test": f["n_test"],
                  "scores": {a: f["scores"]["after"], b: fb[(f["fold"], f["repeat"])]["scores"]["after"]}}
                 for f in cal[a]["folds"] if (f["fold"], f["repeat"]) in fb]
        gap, se = m.paired_gap(folds, a, b, self.primary, self._higher(self.primary))
        if gap is None:
            raise m.Refused(f"no folds where both {a!r} and {b!r} were scored")
        return {"a": a, "b": b, "metric": self.primary, "calibrated": True, "gap": gap,
                "gap_se": se, "gap_in_se": gap / se if se else None}

    def choose(self, name, reason, calibrated=False):
        """As `modelling.ModelStage.choose`; `calibrated=True` delivers the model with the
        calibrator of `calibrate(name, ...)` on top (learned again on all its out-of-fold
        probabilities by final_fit; the model itself is not fitted again)."""
        cal = None
        if calibrated:
            cal = ((getattr(self, "cv", None) or {}).get("calibration") or {}).get(name)
            if cal is None:
                raise m.Refused(f"calibrate({name!r}, ...) first")
        choice = super().choose(name, reason)
        self.choice["calibrated"] = cal["method"] if cal else None
        self.cv["choice"] = self.choice
        self._write_cv()
        if cal:
            self._log("model_choice_calibrated", ok=True, model=name, method=cal["method"])
        return choice

    def final_fit(self):
        """As `modelling.ModelStage.final_fit`; when the choice is calibrated, the calibrator
        is learned on every out-of-fold probability of the chosen model and put on top of
        the final model (saved together in final_model.joblib)."""
        import joblib

        out = super().final_fit()
        method = (self.choice or {}).get("calibrated")
        if not method:
            return out
        _, y, P = self._oof_of(self.choice["model"], all_repeats=True)
        self.final_model = CalibratedModel(self.final_model, ProbabilityCalibrator(method).fit(P, y))
        joblib.dump(self.final_model, self.dir / "final_model.joblib")
        self.cv["final"]["calibrator"] = {"method": method, "n_rows_learned_on": int(len(y)),
                                          "learned_on": "the chosen model's out-of-fold probabilities"}
        self.cv["final"]["decision"] = self.final_model.record()
        self._write_cv()
        self._log("final_calibrator", ok=True, model=self.choice["model"], method=method,
                  n_rows=int(len(y)))
        return self.cv["final"]
