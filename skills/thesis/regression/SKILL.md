---
name: regression
description: "Run after leakage-check, for a regression task (continuous or count outcome, forecasting): set up the predictors, write the model plan, run every model through the harness module in a notebook, read the diagnostics, choose, refit, and score the holdout once."
---

# Model fit — regression

The step where regression models are fitted. You choose the predictors, the models, their
search ranges and any transformation. Each model's loss follows the metric agreed with the user: 
you only state it, and where a model cannot use the matching loss, why (Step 3). 
The module `modelling.py` runs the protocol around your choices: the folds, the tuning, the scores, the holdout. 
It computes every number; you read them, judge them and decide.

## The rule

- `splits.json` must exist (`validation-design`). Do not edit `design.json`: the module
  checks its hash and refuses to run if it changed.
- Every fit goes through `ModelStage`. Never fit or score a model outside it, and never
  compute a score yourself: the scores that count are the ones in `cv_scores.json`, which
  only the module writes.
- The holdout is scored only by `score_holdout()`, once, after the final fit.
- Rows dropped in the design are already out of every fold; never use them.

## Step 1 — locate the module

```bash
find /workspace/skills -name modelling.py
```

Each command is one plain command; a file of your own is written and run in two separate
exec calls (see `validation-design`, Step 1).

## Step 2 — set up the variables

Decide which columns are predictors. Read `scan.json` and what you know of the domain.
Write why each column you leave out is left out.

- An identifier is never a predictor. The scan's `disqualified` list shows which columns
  look like one (unique per row, or a name that suggests one). If you are unsure whether
  a column is really an identifier, ask the user.
- Categorical columns are encoded and missing values imputed **inside the model's
  pipeline** (`ColumnTransformer`, `OneHotEncoder`, `SimpleImputer`), never on the whole
  table first.
- Give your verdict on how the number of predictors, after encoding, compares with the
  number of training rows: `well_below`, `close`, `equal` or `above`, with the numbers.
  If it is not `well_below`, the linear baseline must be penalised, or fitted on principal
  components (a PCA step in its pipeline).
- **Your features** (`features.json`, from `feature-engineering`) reach a model only through
  `m.Features()`, the first step of its pipeline: it builds them from the predictors and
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
  or when a plain linear model is refused for VIF. Put it inside the model's pipeline, after
  scaling and on the numeric columns only (leave text columns out of it), e.g.
  `make_pipeline(make_column_transformer((make_pipeline(StandardScaler(), PCA(n_components=4)),
  numeric_cols), (OneHotEncoder(handle_unknown="ignore"), text_cols)), LinearRegression())`;
  it is then learned on each training part. Choose the number of components from
  `stage.explained_variance()` (variance per component, on the rows the folds use; call it
  before `run()`) or tune it in `search_space` (e.g. `columntransformer__pipeline__pca__n_components`);
  say which and why in the model's `reason`. The price: coefficients are on components, not on
  the original columns; tree models rarely need it. Permutation importance still speaks about
  the original columns. (Principal components regression)

## Step 3 — the plan

Write `/io/<run-id>/model_plan.json` with a heredoc. Example (a template, not a default):

```json
{
  "predictors": ["x1", "x2", "x3"],
  "predictors_reason": "...",
  "p_vs_n": { "verdict": "well_below", "reason": "3 predictors, about 80 training rows per fold" },
  "models": [
    { "name": "mean", "role": "reference", "family": "linear", "loss": "none",
      "reason": "zero-skill yardstick" },
    { "name": "ols", "role": "baseline", "family": "linear", "loss": "squared",
      "reason": "..." },
    { "name": "svr", "role": "candidate", "family": "nonlinear", "loss": "epsilon_insensitive",
      "loss_reason": "...",
      "reason": "...",
      "search_space": {
        "svr__C": { "type": "float", "low": 0.01, "high": 1000, "log": true },
        "svr__gamma": { "type": "float", "low": 0.0001, "high": 1, "log": true }
      } }
  ]
}
```

List of models:

- **one reference**, `role: reference`: a `DummyRegressor` that predicts the mean, or the median when the
  metric is absolute error. Every other score is read against it.
- **a linear baseline**, `role: baseline`, `family: linear`: multiple linear regression, or,
  when p is close to or above n, Ridge / Lasso / Elastic-Net or least squares on principal
  components (a PCA step in its pipeline).
- **at least one non-linear candidate**. Choose the rest from polynomial terms, splines, SVR,
  KNN, random forest, gradient boosting, XGBoost, CatBoost, TabPFN, and say in `reason` why
  each belongs on this data.
- **TabPFN-3.5-Fast** (optional, your choice like any candidate): a pre-trained model for
  tables, installed in this sandbox. It predicts without being trained or tuned on your data.
  - `TabPFNRegressor(model_path=os.environ["TABPFN_FAST_CHECKPOINT"], device="cpu")`, from
    `tabpfn`; with features, `make_pipeline(m.Features(), TabPFNRegressor(...))`.
  - Give it the predictors as they are: it handles text columns and empty cells itself; no
    encoder, no imputer, no scaling.
  - No `search_space`: there is nothing to tune. In the plan: `family: nonlinear`,
    `loss: other`, with a `loss_reason` (its prediction is the mean of a predictive
    distribution learned in pre-training).
  - Never part of an ensemble: the module leaves it out of the stacking (the next best model
    takes its place) and refuses a voting, stacking or bagging model that contains it.
  - It runs on the processor: about 5 s per fit and prediction at 500 rows, more with more
    rows, in every fold. If you choose it, the importance step (run only if the user asks,
    Step 8) predicts once per fold, group and shuffle, so it takes much longer than for the
    other models; and the saved model is about 330 MB.
  - It has no coefficients to read; if you choose it, tell the user.
- The **stacking** of the 3 best is built by the module; do not list it. TabPFN is never
  among its members.

Loss function per model, in `loss`: `squared`, `absolute`, `huber`,
`quantile`, `poisson`, `epsilon_insensitive`, `none` (KNN), or `other`. The loss that
matches the primary metric: RMSE/MSE → squared; MAE → absolute; Huber → huber; pinball →
quantile. Use it where the model allows (`criterion`, `loss`, `objective`, `QuantileRegressor`).
Where it does not, the metric still tunes and ranks the model: say why in `loss_reason`.

Search spaces for hyperparameters:

- the full nested parameter name, as `model.get_params()` shows it for the model exactly
  as you build it in the notebook: `C` for a bare `SVR()`, `svr__C` inside
  `make_pipeline(StandardScaler(), SVR())`, `regressor__svr__C` only when that pipeline is
  also wrapped in `m.TransformedOutcome`
- `float` / `int` with `low`, `high` and `log: true` for scale parameters (C, γ, α,
  learning rate); `categorical` with `choices`
- Ridge, Lasso and Elastic-Net: use `RidgeCV`, `LassoCV`, `ElasticNetCV`, which choose α by
  their own cross-validation inside the training rows; no `search_space`. They choose α by
  squared error: with an absolute-error primary, say so in `loss_reason`.
- models with nothing to tune: no `search_space`

Preprocessing goes inside each model's pipeline: scaling for KNN, SVR and penalised models.

Transformations are yours to judge from the diagnostics (Step 5):

- funnel in the residuals → transform the **outcome**: wrap the model in
  `m.TransformedOutcome(regressor, PowerTransformer("yeo-johnson"), back=...)`.
  `back="smearing"` for RMSE/MSE (it estimates the mean), `back="plain"` for MAE and pinball
  (it estimates the median or the quantile). The checker refuses the wrong one.
- curve in the residuals against a predictor → transform that **predictor**
  (`PowerTransformer` in the pipeline), or use splines or polynomial terms. You may compare.

## Step 4 — the notebook

Write `/io/<run-id>/models.py` with a heredoc, in cells starting with `# %%`
(`# %% [markdown]` for text). The models dictionary uses the same names as the plan:

```python
# %% [markdown]
# # Models — <dataset>

# %%
import sys
sys.path.insert(0, "<folder of modelling.py>")
import modelling as m
from sklearn.dummy import DummyRegressor
# ... the imports your models need

# %%
models = {
    "mean": DummyRegressor(),
    "ols": LinearRegression(),
    "svr": make_pipeline(StandardScaler(), SVR()),   # parameters svr__C, svr__gamma
    # with your features: make_pipeline(m.Features(), <ColumnTransformer on the columns you use>, <model>)
}
stage = m.ModelStage("/io/<run-id>", models)
stage.run()

# %%
stage.diagnose("ols")
```

Then run it as a notebook, as `AGENTS.md` says:
`python3 /workspace/tools/run_notebook.py /io/<run-id>/models.py`. It is a long command:
it can take many minutes.

`ModelStage(...)` checks the plan first and refuses with every problem listed; fix the plan
and run again. What `run()` does, so you can explain it: every model with a search space
is searched on the inner folds with the design's full budget (an attempt clearly worse than
the others after an inner fold is stopped early), the 3 best are stacked (non-negative
weights), and every candidate is scored on rows it was neither tuned nor chosen on. With
nested CV this happens inside each outer fold. Every model gets the whole budget, so the
time grows with the number of models you list.

## Step 5 — read the results

`stage.table()`: per candidate, the primary metric's mean and standard error over the folds,
how far it is behind the best (in % and as `gap_to_best`, with its standard error
`gap_se`), how often it was among the 3 stacked, and the secondary metrics.

Run `stage.diagnose(name)` on the baseline and on every model you are considering. It
returns the largest out-of-fold residuals with their rows, and for linear models the VIF
(10 is a convention, not a rule) and, for least squares, Cook's distance. Its plots are in
`pages`: `<name>_overall.png` (residuals and |residuals| against the fitted values), then
`<name>_predictors_1.png`, `_2.png`, … (residuals against the predictors, 9 per page).
Open them with the image tool.

Look at the baseline's pages first, always, and say what they show before judging the
other models; then the pages of every model you are considering choosing. Judge them: a
funnel, a curve, one row driving the fit, predictors carrying the same information.

## Step 6 — revise, at most twice

If the diagnostics call for it, change the plan (a transformation, a model, a range) and
run the notebook again. The original plan plus at most 2 revisions: the module counts them
and refuses a fourth. Rerunning the same plan is not a revision, nor is rewording a reason in the plan. Only the models you
changed (in the plan or in the code) are fitted again; the others keep their results. Each revision is a
decision in the report, with what the diagnostics showed. A model the user asks for is not
a revision: see "When the user asks for a model".

## Step 7 — choose, refit, holdout

Choose on the table. This is very important: if a more complex model is better only by a
little, choose the simpler one. There is no fixed threshold: judge whether the gap matters
on the outcome's scale, against what the simpler model saves in complexity. The stacking is
a candidate like the others, it is never chosen as the final one by default.

Every model is scored on the same folds, so compare two models through their gap, fold by
fold: `gap_to_best` and `gap_se` in the table, or `stage.compare(a, b)` for any two (`gap`
= a's score minus b's, positive when a is worse; `gap_se` its standard error). The
standard error is corrected for the training rows the folds share.
A gap smaller than its standard error is noise; a larger one can still be too small to
matter. Never combine the two models' own standard errors: the folds are paired, not
independent. In the reason, give the gap, its standard error and your judgement.

Write `/io/<run-id>/final.py`, with the same imports and the same `models` dictionary as
`models.py`, and run it the same way. A new `ModelStage` with the same plan
loads the scores already computed, so nothing is fitted twice. `run()` on a plan already scored, with the same
design and data, returns its table without fitting again (`run(refit=True)` recomputes it):

```python
# %%
stage = m.ModelStage("/io/<run-id>", models)
stage.table()

# %%
stage.choose("<name>", reason="<the comparison, in numbers, and why>")   # once; refused after final_fit
stage.final_fit()       # the chosen model tuned again on every non-holdout row; saved to final_model.joblib
stage.score_holdout()   # only if the design has a holdout
```

The holdout is scored once. A second scoring is refused unless the user asks for it with a
reason, which is recorded: `stage.score_holdout(reason="...")`.

### Which columns the chosen model relies on

Only when the user asks for it: it is an option of the "Next steps" question (Step 8), never
run by yourself. Then write `/io/<run-id>/importance.py`, with the same imports and the same
`models` dictionary as `final.py`, and run it the same way:

```python
# %%
stage = m.ModelStage("/io/<run-id>", models)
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

- `decisions`: the predictors, the slate, each revision, the choice — each with its reason
- `results`: one entry per candidate — model, metric, mean, standard error, notes
- `findings`: what the diagnostics showed, and, if the user asked for it, which columns
  the chosen model relies on (the importance table)
- `checks`: plan refusals and the attempt that passed

Tell the user, starting with a table of every model on the slate, the reference included:
the model and its main metric (mean ± standard error), read from `cv_scores.json`, nothing
else. Then, below it, the chosen model and why, in numbers (the gap to the next models and
its standard error, and whether that gap is worth the more complex model). Then, in a few plain lines: the
holdout score if there is one, and what the diagnostics showed that matters. No file names,
no module names, no harness rules.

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
stage = m.ModelStage("/io/<run-id>", models)
stage.predict("/workspace/<file>")                     # a file
stage.predict([{"<column>": <value>, "<column>": <value>}])   # or the values: one dictionary per row
```

- Nothing is fitted: the saved final model predicts. It gives the predicted value, in the outcome's units.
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
- A variant of a model already fitted (another kernel, another loss) is a new model with
  its own name, e.g. `svr_poly`. Never change the model already fitted.
- Settings the user fixes go into the model itself (`SVR(kernel="poly")`) and into
  `"fixed_by_user": {"svr__kernel": "poly"}`, never into `search_space`; the module
  refuses otherwise. Every other setting is tuned as usual. If the user fixes every
  setting, fit it so, and say in one line that it is not tuned while the others are, and
  offer to tune the settings they did not name. The same holds for a model on your first
  slate whose settings the user fixed from the start.
- Read the table, diagnose the new model, and choose again (Step 7). If the holdout was
  already scored and the choice changes, score it again with the reason, and tell the user
  in one sentence that this is a second look at the same holdout, so it is less
  independent than the first.
- Record the addition as a decision in the report, with the user's request.
- Only the user adds models this way. Your own slate is chosen in Step 3 and changed only
  by revisions (Step 6).
- Never fit or score a model outside `ModelStage` in the notebook, never call the
  module's functions whose names start with `_`, never read the module: to know what a
  function does, print `help(...)` on it in the notebook.
- If the request cannot be done this way, say why in one line and propose the closest
  valid alternative.

## Limits

- Regression only. Classification has its own stage.
- Do not edit `cv_scores.json`, `oof_predictions.csv`, `holdout_scores.json` or
  `check_log.jsonl`.
- No network.
