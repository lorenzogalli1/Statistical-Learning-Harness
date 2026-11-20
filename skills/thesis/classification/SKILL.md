---
name: classification
description: "Run after leakage-check, for a classification task (two classes, several classes, ordered classes): set up the predictors, write the model plan, run every model through the harness module in a notebook, read the diagnostics, choose, refit, and score the holdout once."
---

# Model fit — classification

The step where classification models are fitted. You choose the following: the predictors, the models and
their search ranges. The module `classification.py` runs the protocol around your choices:
the folds, the tuning, how probabilities become answers, the scores, the diagnostics, the
holdout. It computes every number; you read them, judge them and decide.

## The rule

- `splits.json` must exist (`validation-design`). Do not edit `design.json` or
  `scope_contract.json`: the module checks both hashes and refuses to run if either changed.
- Every fit goes through `ClassificationStage`. Never fit or score a model outside it, and
  never compute a score yourself: the scores that count are the ones in `cv_scores.json`,
  which only the module writes.
- The holdout is scored only by `score_holdout()`, once, after the final fit.
- Rows dropped in the design are already out of every fold; never use them.

## Step 1 — locate the module

```bash
find /workspace/skills -name classification.py
```

Each command is one plain command; a file of your own is written and run in two separate
exec calls (see `validation-design`, Step 1).

## Step 2 — set up the variables

Decide which columns are predictors. Read `scan.json` and what you know of the domain.
Write why each column you leave out is left out.

- An identifier is never a predictor. The scan's `disqualified` list shows which columns
  look like one (unique per row, or a name that suggests one). If you are unsure whether
  a column is really an identifier, ask the user.
- Categorical columns are encoded and missing values imputed inside the model's
  pipeline (`ColumnTransformer`, `OneHotEncoder`, `SimpleImputer`), never on the whole
  table first.
- Give your verdict on how the number of predictors, after encoding, compares with the
  number of training rows: `well_below`, `close`, `equal` or `above`, with the numbers.
  If it is not `well_below`, the baseline must be penalised with its C tuned, or fitted on
  principal components (a PCA step in its pipeline).
- **Your features** (`features.json`, from `feature-engineering`) reach a model only through
  `c.Features()`, the first step of its pipeline: it builds them from the predictors and
  leaves out those the leakage check dropped (the stage prints which it builds). List their
  input columns in `predictors`; in the `ColumnTransformer`, name the built columns you use,
  never a dropped one. Never call `features.py` yourself and never define a function or class
  in the notebook: the stage refuses both.
- Unpenalised linear models (plain least squares, logistic regression without a penalty):
  the VIF of every numeric column the model receives, your features included, must be at
  most 10, or the stage refuses the plan before fitting. Leave some columns out, penalise the
  model (the penalty is the remedy for columns carrying the same information), give it
  principal components (below), or keep them for the non-linear models. A penalised model is
  not refused; its VIF is still shown. After a PCA step the VIF is the components'.
- **Many correlated columns: principal components (optional, your choice).** Worth
  considering when many numeric columns carry overlapping information, when p is close to n,
  or when a plain logistic regression is refused for VIF. Put it inside the model's pipeline,
  after scaling and on the numeric columns only (leave text columns out of it), e.g.
  `make_pipeline(make_column_transformer((make_pipeline(StandardScaler(), PCA(n_components=4)),
  numeric_cols), (OneHotEncoder(handle_unknown="ignore"), text_cols)), LogisticRegression())`;
  it is then learned on each training part. Choose the number of components from
  `stage.explained_variance()` (variance per component, on the rows the folds use; call it
  before `run()`) or tune it in `search_space` (e.g. `columntransformer__pipeline__pca__n_components`);
  say which and why in the model's `reason`. The price: coefficients are on components, not on
  the original columns; tree models rarely need it. Permutation importance still speaks about
  the original columns.

## Step 3 — the plan

Write `/io/<run-id>/model_plan.json` with a heredoc. Example (a template, not a default):

```json
{
  "predictors": ["x1", "x2", "x3"],
  "predictors_reason": "...",
  "p_vs_n": { "verdict": "well_below", "reason": "3 predictors, about 200 training rows per fold" },
  "models": [
    { "name": "prior", "role": "reference", "family": "linear", "loss": "none",
      "reason": "zero-skill yardstick: the class shares as every row's probability" },
    { "name": "logit", "role": "baseline", "family": "linear", "loss": "log_loss",
      "reason": "..." },
    { "name": "rf", "role": "candidate", "family": "nonlinear", "loss": "gini",
      "reason": "...",
      "search_space": {
        "max_depth": { "type": "int", "low": 2, "high": 12 },
        "min_samples_leaf": { "type": "int", "low": 1, "high": 30, "log": true }
      } }
  ]
}
```

List of models:

- **one reference**, `role: reference`: `DummyClassifier(strategy="prior")`, the class
  shares as every row's probability. Every other models' score is read against it.
- **a linear baseline**, `role: baseline`, `family: linear`: logistic regression. For
  ordered classes use the proportional-odds model `c.OrdinalLogit`. Plain (`C=np.inf`), or
  penalised with C tuned: `LogisticRegressionCV`, or C in `search_space`. scikit-learn's
  `LogisticRegression()` is penalised by default (C = 1): the module refuses a fixed C the
  user did not ask for. When p is not `well_below` n, the baseline must be penalised.
  Scale the predictors in the pipeline when it is penalised: the penalty depends on their
  units. `OrdinalLogit` needs no constant column: one-hot encode with `drop="first"`.
- **at least one non-linear candidate**. Choose the rest from trees, random forest,
  gradient boosting, XGBoost, CatBoost, SVM, KNN, TabPFN, and say in `reason` why each
  belongs on this data. When the classes are imbalanced, tree models, ensembles, XGBoost and CatBoost
  are preferred.
- SVC gives probabilities only through `CalibratedClassifierCV(SVC(), ensemble=False)`;
  its settings take the `estimator__` prefix (`estimator__C`). This wrapper is needed to
  have probabilities: it is not a revision. Around any other model, a calibrator in the
  plan is refused: calibration comes later, on the saved probabilities (Step 7).
- **TabPFN-3.5-Fast** (optional, your choice like any candidate): a pre-trained model for
  tables, installed in this sandbox. It predicts without being trained or tuned on your data.
  - `TabPFNClassifier(model_path=os.environ["TABPFN_FAST_CHECKPOINT"], device="cpu")`, from
    `tabpfn`; with features, `make_pipeline(c.Features(), TabPFNClassifier(...))`.
  - Give it the predictors as they are: it handles text columns and empty cells itself; no
    encoder, no imputer, no scaling.
  - No `search_space`: there is nothing to tune. In the plan: `family: nonlinear`,
    `loss: other`.
  - Never part of an ensemble: the module leaves it out of the stacking (the next best model
    takes its place) and refuses a voting, stacking or bagging model that contains it.
  - It runs on the processor: about 5 s per fit and prediction at 500 rows, more with more
    rows, in every fold. If you choose it, the importance step (run only if the user asks,
    Step 8) predicts once per fold, group and shuffle, so it takes much longer than for the
    other models.
  - It has no coefficients to read; if you choose it, tell the user.
- The **stacking** of the 3 best is built by the module; do not list it. TabPFN is never
  among its members.

Every model must give class probabilities (`predict_proba`); the module refuses one that
does not.

`loss` per model: `log_loss`, `hinge`, `squared_hinge`, `exponential`, `gini`, `entropy`,
`none` (KNN, the reference), or `other`. No `loss_reason` is needed: the step from
probabilities to answers (below) is what ties every model to the metric.

Rare classes:

- No resampling: no SMOTE or its variants, no oversampling, no undersampling. The module
  refuses any sampler inside a pipeline.
- No class weights (`class_weight`, `scale_pos_weight`, `auto_class_weights` and the like).
- Why: both distort the probabilities, and the cutoff or class rule, set on the main
  metric, already handles rare classes.

Search spaces for hyperparameters:

- the full nested parameter name, as `model.get_params()` shows it for the model exactly
  as you build it in the notebook: `C` for a bare `LogisticRegression()`,
  `logisticregression__C` inside `make_pipeline(StandardScaler(), LogisticRegression())`,
  `estimator__svc__C` for an SVC pipeline inside `CalibratedClassifierCV`
- `float` / `int` with `low`, `high` and `log: true` for scale parameters (C, γ, learning
  rate); `categorical` with `choices`
- models with nothing to tune: no `search_space`

## From probabilities to answers

Every model gives probabilities. How they become answers follows the main metric in the
design; the module does it, so you can explain it:

- **Two classes, a metric on answers** (F1, F-beta, MCC, accuracy, balanced accuracy,
  average cost): the cutoff is tuned on the inner folds of each training part, to the best
  main metric. Never 0.5 by default.
- **Two classes, a metric on probabilities** (ROC-AUC, PR-AUC, log loss, Brier): no
  cutoff; the model reports probabilities. If the user gave a cutoff (`cutoff` in the
  design), that one is used.
- **Several classes**: each row gets the class with the largest weight × probability.
  Accuracy: all weights 1. Balanced accuracy: 1 / the class's share. Macro- or
  weighted-F1, MCC, kappa: weights searched on the inner folds. If a cost table is given
  by the user: the class with the smallest expected cost. A metric on probabilities: no answers.
- **Ordered classes**: the median level of the predicted probabilities; for macro MAE, the
  median with each class's probability divided by its share.
- The reference applies the same rule to its constant probabilities; where the rule is
  tuned (a cutoff, searched weights), it gives one constant answer to every row: the class
  that scores best on the main metric on the inner folds (with F1 or F-beta often "every
  row positive"). Its score is what a model with no skill reaches; read the others
  against it, not against 0.

The tuning attempts are scored on PR-AUC when a cutoff is tuned, on log loss when class
weights are searched, and on the main metric otherwise.

## Step 4 — the notebook

Write `/io/<run-id>/models.py` with a heredoc, in cells starting with `# %%`
(`# %% [markdown]` for text). The models dictionary uses the same names as the plan:

```python
# %% [markdown]
# # Models — <dataset>

# %%
import sys
sys.path.insert(0, "<folder of classification.py>")
import classification as c
import numpy as np
from sklearn.dummy import DummyClassifier
# ... the imports your models need

# %%
models = {
    "prior": DummyClassifier(strategy="prior"),
    "logit": make_pipeline(StandardScaler(), LogisticRegression(C=np.inf, max_iter=2000)),
    "rf": RandomForestClassifier(),
    # with your features: make_pipeline(c.Features(), <ColumnTransformer on the columns you use>, <model>)
}
stage = c.ClassificationStage("/io/<run-id>", models)
stage.run()

# %%
stage.diagnose("logit")
```

Then run it as a notebook, as `AGENTS.md` says:
`python3 /workspace/tools/run_notebook.py /io/<run-id>/models.py`. It is a long command:
it can take many minutes.

`ClassificationStage(...)` checks the plan first and refuses with every problem listed; fix
the plan and run again. What `run()` does, so you can explain it: every model
with a search space is searched on the inner folds with the design's full budget (an
attempt clearly worse than the others after an inner fold is stopped early), the 3 best are
stacked (non-negative weights), the cutoff or class weights are set on the inner folds, and
every candidate is scored on rows it was neither tuned nor chosen on. With nested CV this
happens inside each outer fold. Every model gets the whole budget, so the time grows with
the number of models you list.

## Step 5 — read the results

`stage.table()`: per candidate, the primary metric's mean and standard error over the folds,
how far it is behind the best (in % and as `gap_to_best`, with its standard error
`gap_se`), how often it was among the 3 stacked, and the secondary metrics.

`run()` also draws `diagnostics/curves.png`: the ROC and precision-recall curves of every
candidate, each the average of its outer-fold curves, with the mean area ± its standard
error; with several classes, each class against the rest (`curves_1.png`, … when there are
more than 3 classes). The reference is the diagonal and the class-share line. ROC ignores
how rare the positives are; precision-recall does not: a good ROC-AUC can hide poor
precision on a rare class.

Run `stage.diagnose(name)` on the baseline and on every model you are considering. Its
numbers are in `diagnostics.json`, its pages in `pages`. Open them with the image tool.
Look at the baseline's pages first, always, and say what they show before judging the
other models.

- **Calibration**, always: the calibration curve, the slope b and the intercept a, with
  the Brier score. b < 1: probabilities too extreme; b > 1: too timid. a is fitted with the
  slope held at 1, so it reads alone: a < 0, probabilities too high on average; a > 0, too
  low. a = 0 and b = 1 when calibrated. Say what it shows, every time.
- **Probabilities by true class**: how well the probabilities of the true classes are
  separated.
- **Confusion matrix and classification report**, when the model gives answers: at the
  tuned cutoff, the user's cutoff or the class rule, out of fold.
- **Cutoff picture**, when the cutoff is tuned: per outer fold, the main metric against
  the cutoff on the inner folds, a dot at the cutoff chosen. Dots that agree and a flat
  top: the cutoff is stable. Dots far apart on a pointed top: the cutoff is unstable
  (usually too few positives); tell the user.
- **Binned residuals** against every predictor, 9 per page (`<name>_predictors_1.png`, …):
  the mean of y − p in bins of the predictor, with a band of ±2 standard errors. A curve,
  or points outside the band in a pattern, means the effect on the log-odds bends: for
  the baseline, splines, a transformation or polynomial terms.
- **Linear models**: the VIF (10 is a convention, not a rule; the remedy is your choice).
- **The baseline**: the separation check — how many training rows get a probability of
  practically 0 or 1, the largest coefficient, whether the fit converged. Many such rows,
  a huge coefficient or no convergence point to (quasi-)complete separation, where the
  plain estimates do not exist. The remedy is yours: penalise, or check that predictor
  for a leak.

## Step 6 — revise, at most twice

If the diagnostics call for it, change the plan (a model, a range, a predictor's form) and
run the notebook again. A calibrator is never a revision: see Step 7. The original plan
plus at most 2 revisions: the module counts them and refuses a fourth. Rerunning the same plan is not a revision, nor is rewording a reason in the plan. Only
the models you changed (in the plan or in the code) are fitted again; the others keep their results. Each
revision is a decision in the report, with what the diagnostics showed. A model the user
asks for is not a revision: see "When the user asks for a model".

## Step 7 — calibrate (log loss or Brier only), choose, refit, holdout

**Calibration, only when the main metric is log loss or Brier.** A calibrator keeps the
order of the rows, so it cannot change ROC-AUC, PR-AUC or the answers at a tuned cutoff:
with those main metrics, never calibrate. With log loss or Brier it changes the score, so
it can change which model is best. Then, after showing the user the table (Step 8's
table) and before choosing:

1. Read each close candidate's calibration (Step 5). If none is off, say so and choose.
2. If some are off, **ask the user** whether to calibrate them — it is never done
   without a yes:

   ```markdown
   ### Calibration

   <which models' probabilities are off, and how: too extreme, too timid, too high or too low>

   1. **Calibrate them** — a correction learned on the probabilities already computed; no model is fitted again
   2. **Leave them as they are**
   ```
3. On a yes, calibrate every close candidate, the same method for all, in `final.py`
   before `choose`:

   ```python
   # %%
   stage.calibrate("<name>", "sigmoid", reason="<rows it learns on, shape of the curve>", user_agreed="<the user's answer>")
   stage.calibration_table()
   stage.compare("<a>", "<b>", calibrated=True)
   ```
   Method, with a reason that weighs the rows it learns on (the other folds' rows, fewer
   than the dataset) and the shape of the calibration curve:
   - `"sigmoid"` (Platt): two numbers, smooth, works with few rows; fixes probabilities
     that are too extreme, too timid or shifted.
   - `"isotonic"`: any increasing shape, but overfits with few rows (about 1000 or more
     rows to learn on).

   No model is fitted again: for each outer fold the calibrator learns on the other folds'
   saved probabilities and scores this fold, so `gap` (after minus before, positive =
   worse) and `gap_se` say honestly whether it helps. With time-ordered folds it learns on
   the earlier folds only, so the first fold is not scored.
4. Choose on the calibrated scores (`compare(a, b, calibrated=True)`), with the same
   rule as below, and pass `calibrated=True` to `choose` if the chosen model is delivered
   calibrated (only if its calibration helped). `final_fit` then puts the calibrator on
   top of the final model, learned on all its saved probabilities, without fitting it again.

**Choosing.**

Choose on the table. This is very important: if a more complex model is better only by a
little, choose the simpler one. For metrics that are shares of rows (accuracy, balanced
accuracy, F1, F-beta, macro-, weighted- or micro-F1, precision, recall): a gap of 1–2
points (0.01–0.02) or less does not justify the more complex model. For the others
(ROC-AUC, PR-AUC, log loss, Brier, MCC, kappa, MAE, average cost) there is no fixed
threshold: judge whether the gap matters, against what the simpler model saves in
complexity. The stacking is a candidate like the others, it is never chosen as the final
one by default.

Choose on the main metric. Calibration is not a reason to pass over the best model: when
the main metric scores the ranking (ROC-AUC, PR-AUC), a calibrator would fix the
probabilities of the best-ranked model without changing its ranking, while nothing fixes a
worse ranking. With log loss or Brier, compare the calibrated scores when the user agreed
to calibrate (above).

Every model is scored on the same folds, so compare two models through their gap, fold by
fold: `gap_to_best` and `gap_se` in the table, or `stage.compare(a, b)` for any two (`gap`
= a's score minus b's, positive when a is worse; `gap_se` its standard error). The
standard error is corrected for the training rows the folds share.
A gap smaller than its standard error is noise; a larger one can still be too small to
matter. Never combine the two models' own standard errors: the folds are paired, not
independent. In the reason, give the gap, its standard error and your judgement.

Write `/io/<run-id>/final.py`, with the same imports and the same `models` dictionary as
`models.py`, and run it the same way. A new `ClassificationStage` with the same plan loads
the scores already computed, so nothing is fitted twice. `run()` on a plan already scored, with the same
design and data, returns its table without fitting again (`run(refit=True)` recomputes it):

```python
# %%
stage = c.ClassificationStage("/io/<run-id>", models)
stage.table()

# %%
stage.choose("<name>", reason="<the comparison, in numbers, and why>")   # once; refused after final_fit; calibrated=True if delivered calibrated
stage.final_fit()       # the chosen model tuned again on every non-holdout row, its cutoff or rule set again; saved to final_model.joblib
stage.score_holdout()   # only if the design has a holdout
```

`choose()` keeps the curves and every page of the baseline and of the chosen model in
`diagnostics/`, and removes the other working pages. The holdout is scored once. A second
scoring is refused unless the user asks for it with a reason, which is recorded:
`stage.score_holdout(reason="...")`.

### Which columns the chosen model relies on

Only when the user asks for it: it is an option of the "Next steps" question (Step 8), never
run by yourself. Then write `/io/<run-id>/importance.py`, with the same imports and the same
`models` dictionary as `final.py`, and run it the same way:

```python
# %%
stage = c.ClassificationStage("/io/<run-id>", models)
stage.correlated()      # column pairs with |Spearman rho| >= 0.8: they must share a group below
stage.importance(groups={"<group>": ["<column>", "<column>"]}, reason="<why, for a group the correlation does not force>")
```

It works after the final fit, and changes neither the final model nor the holdout score.
Nothing is tuned again. `stage.importance(...)` measures it on the held-out rows of every fold:
the model is rebuilt with that fold's settings, then each column's values are shuffled and
the main metric scored again. How much worse it gets is how much the model relies on that
column. Columns that carry the same information are shuffled together, as one group:
every pair `stage.correlated()` lists (|Spearman rho| >= 0.8) must share a group, and you
may add groups from what the columns mean (e.g. weight, height and a BMI built from them),
saying why in `reason`. Pairwise correlation misses a column that is a combination of
several others; the VIF and your knowledge of the data catch those. Reading it: a value
within its standard error is no evidence; it describes the model, not causes; the columns
of a group share their credit; shuffling a column also shuffles every feature built from it.

## Step 8 — the report and the user

Record in `report.json` (see `run-report`), with numbers read from `cv_scores.json`,
`diagnostics.json` and `holdout_scores.json`:

- `decisions`: the predictors, the slate, each revision, the calibration if you asked
  (the user's answer; the method, before and after), the choice — each with its reason
- `results`: one entry per candidate — model, metric, mean, standard error, notes
- `findings`: what the diagnostics showed, calibration included, and, if the user asked
  for it, which columns the chosen model relies on (the importance table)
- `checks`: plan refusals and the attempt that passed

Tell the user, starting with a table of every model on the slate, the reference included:
the model and its main metric (mean ± standard error), read from `cv_scores.json`, nothing
else. Then, below it, the chosen model and why, in numbers (the gap to the next models and
its standard error, and whether that gap is worth the more complex model). Then, in a few plain lines: the
holdout score if there is one, how it turns probabilities into answers (the cutoff, the
class rule, or probabilities only), whether its probabilities can be trusted as they are,
and what else the diagnostics showed that matters. With two imbalanced classes, when you
speak of how well the model separates the classes, give PR-AUC next to the share of
positives (what a model with no skill scores), not ROC-AUC alone. No file names, no module
names, no harness rules.

End that message, always, with this question:

```markdown
### Next steps

1. **Which columns the model relies on most** — each column is shuffled in turn to see how much worse the predictions get; no model is tuned again
2. **Predictions for new data** — give me the values, or put a file with the new rows in the data folder and tell me its name
3. **Close the analysis**
```

If the chosen model is TabPFN, option 1 also says that for this model it takes much longer
than for the other models. Do not add options for things you cannot do.

- Option 1: run the importance (Step 7, "Which columns the chosen model relies on"), add it
  to `findings`, and give the user a short table of the groups (or columns) and how much the
  main metric gets worse when each is shuffled (± standard error), with one plain sentence on
  what it means — the model leans on these columns, not a cause. Then ask "Next steps" again,
  without option 1.
- Predictions: see "Predictions for new data" below. Then ask "Next steps" again, with
  this option still there (the user may have more rows).
- Close: follow the closing steps of `run-report`, as for "the analysis is done".
- Anything else the user asks: do it, then ask "Next steps" again.

## Predictions for new data

After the final fit the user may ask what the model predicts for rows it has never seen,
from "Next steps" or at any time. They give them in one of two ways:

- **A file** with the new rows (in `/workspace`, where the data is; you cannot receive files
  in the chat, so if it is not there, say where to put it).
- **The values in their message** ("predict for cement 300, water 180, ...").

Either way, write `/io/<run-id>/predict.py`, with the same imports and the same `models`
dictionary as `final.py`, and run it the same way:

```python
# %%
stage = c.ClassificationStage("/io/<run-id>", models)
stage.predict("/workspace/<file>")                     # a file
stage.predict([{"<column>": <value>, "<column>": <value>}])   # or the values: one dictionary per row
```

- Nothing is fitted: the saved final model predicts. It gives the probability of every class and, when the
  model has a cutoff or a rule, its answer; with probabilities only, there is no answer column.
- Every predictor of the plan is needed, under its exact column name. Columns the model
  does not use are ignored, an outcome column included: new rows are never scored.
- Values from a message: copy them exactly as the user wrote them, one dictionary per row.
  If a predictor's value was not given, **ask the user for it**; never fill it in, never
  guess, never use an average. Only when the user says a value is unknown, pass `None`. If a
  value comes in another unit than the column's, convert it and say so; if the unit is
  unclear, ask.
- Do not ask the user to confirm the values you read before predicting. Show them with the
  result instead.
- Tell the user with the table `predict` prints: the values used and the prediction beside
  them, copied from it, never retyped from memory. For a long file, the first rows and where
  the full table is (`predictions/` in the run folder, one file per request).
- A refusal says what is missing or not a number: get it from the user, then run it again.

## When the user asks for a model

When the user asks for a model that is not on the slate, it is an addition:

- Add it to `model_plan.json` as a `candidate`, with `"requested_by_user": "<the user's
  request, in their words>"` and the usual fields, and to the `models` dictionary in
  `models.py` and `final.py`. Change nothing else, then run `models.py` again.
- The module fits only the new model, with the same folds, seed and budget, and reuses
  the other models' results; the stacking is rebuilt where the new model enters the 3
  best. It is not a revision. Changing anything else at the same time makes it one, and
  the models you changed are fitted again too.
- A variant of a model already fitted (another kernel, another depth limit) is a new
  model with its own name, e.g. `svc_poly`. Never change the model already fitted.
- Settings the user fixes go into the model itself and into
  `"fixed_by_user": {"<parameter>": <value>}`, never into `search_space`; the module
  refuses otherwise. Every other setting is tuned as usual. If the user fixes every
  setting, fit it so, and say in one line that it is not tuned while the others are, and
  offer to tune the settings they did not name.
- Read the table, diagnose the new model, and choose again (Step 7). If the holdout was
  already scored and the choice changes, score it again with the reason, and tell the user
  in one sentence that this is a second look at the same holdout, so it is less
  independent than the first.
- Record the addition as a decision in the report, with the user's request.
- Only the user adds models this way. Your own slate is chosen in Step 3 and changed only
  by revisions (Step 6).
- Never fit or score a model outside `ClassificationStage` in the notebook, never call the
  module's functions whose names start with `_`, never read the module: to know what a
  function does, print `help(...)` on it in the notebook.
- If the request cannot be done this way, say why in one line and propose the closest
  valid alternative.

## Limits

- Classification only. Regression has its own stage.
- Do not edit `cv_scores.json`, `oof_predictions.csv`, `diagnostics.json`,
  `holdout_scores.json` or `check_log.jsonl`.
- No network.
