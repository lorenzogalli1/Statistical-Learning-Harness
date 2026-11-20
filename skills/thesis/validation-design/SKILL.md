---
name: validation-design
description: "Run after scope-check and before fitting anything on a supervised tabular task: commit the resampling scheme, holdout, tuning plan and metrics in writing, check them against the scan, and build the actual folds. Nothing may be fitted until the splits exist."
---

# Validation design

The step between knowing what the task is and fitting anything. Decide how performance
will be measured, write it down, and have it checked, before a model exists.

The order is the point: a validation design chosen after seeing results is not the correct procedure. Committing first is what makes the eventual number mean anything.

You choose. The scripts check the choice against the data and build the folds. Which
models to fit, which hyperparameters to tune, which plausible transformations to make are not decided here.

For supervised tasks only: regression, count regression, binary, multiclass and ordered
(ordinal) classification, forecasting. Clustering and dimensionality reduction have no held-out
outcome to score against and are out of scope for this skill.

## The rule

- `scope-check` must have run. This stage reads its scan output.
- No model is fitted until `splits.json` exists. No baseline nor exploratory model. The first fit uses the folds this stage produced.
- The design is written **before** it is checked, and checked **before** folds are built.
  `make_splits.py` refuses a design that fails, so there is no way round this.

## Step 1 — locate the scripts

Do not guess the path. Grouping folders are flattened when the skill is copied in:

```bash
find /workspace/skills -name check_design.py
```

`make_splits.py` sits beside it.

Run each script as **one plain command**, `python3 <script> <arguments>`. Set the folder
with the exec tool's working-directory option instead of `cd … &&`, and never pipe a
script's output into another `python3` — OpenClaw refuses such combined commands. A script
of your own is written and run in **two separate exec calls**: first the heredoc that
writes it to `/tmp`, then `python3 /tmp/<script>.py`. A heredoc and `python3` in the same
command is refused too.

## Step 2 — write the design

One JSON object, written to `/io/<run-id>/design.json`. It has to be a file: the
checker reads a file, and the hash of that file is what later stages use to prove the
design was not edited after the folds were built. There are no `write` or `edit` tools:
create it with a shell heredoc, `cat > /io/<run-id>/design.json << 'EOF'` … `EOF`. If the
checker sends you back, write the whole file again the same way — never patch it with `sed`.
Here's an example (not a default design, it's just a template):

```json
{
  "scheme": "stratified_kfold",
  "folds": 5,
  "repeats": 1,
  "time_column": null,
  "holdout": { "exists": true, "fraction": 0.2, "strategy": "stratified", "touched": false },
  "tuning": { "mode": "nested_cv", "inner_folds": 3, "budget": 60 },
  "imbalance": { "verdict": true, "reason": "..." },
  "primary_metric": "fbeta",
  "beta": 2,
  "secondary_metrics": ["average_precision", "roc_auc", "brier_score", "balanced_accuracy"],
  "metric_source": "confirmed_by_human",
  "metric_reason": "...",
  "justification": "...",
  "random_seed": 42
}
```

- `imbalance` — classification only; leave it out for regression. See below.
- `outcome_extremes` — regression, count regression and forecasting only, in place of
  `imbalance`, same shape: `{"verdict": true or false, "reason": "..."}`. See below.
- `dropped_rows` — only when the user agreed to drop impossible values; otherwise leave it
  out. See below.
- `beta` — only when F-beta is used, as primary or secondary.
- `cutoff` — two classes only, and only when the user gave a cutoff for yes/no answers
  with a primary that needs none. See "Choosing the metric".
- `costs` — only with `average_cost`: the user's cost table. See "Choosing the metric".
- `delta` — only when Huber loss is used; `quantile` — only when pinball loss is used, as
  primary or secondary. See below.
- `tuning.budget` — a whole number: the search trials per model; every model with
  settings to search gets all of them. Leave it out only with `"mode": "none"`. Why this
  number goes in `justification`.
- `metric_source` — `provided` or `confirmed_by_human`. See Step 3.
- `metric_reason` — why this primary metric, in a sentence or two.
- `justification` — everything else: the scheme, the holdout, the tuning plan.

### What the scan already constrains

Read `structure_flags` and `structure_flag_reasons` from the scan and let them drive the
scheme. These are not suggestions:

- `temporal` → a time-aware scheme (`time_series_split`, `rolling_origin`,
  `expanding_window`), `time_column` named, and the holdout is the **final block**
- `possibly_temporal` → a guess from the column name, often wrong. Use it, or **name the
  column in `justification` and say why** it carries no time order

Rows are assumed independent: no repeated units such as patients or sites, so there are
no grouped schemes.

`repeats` above 1 works only with `repeated_kfold` or `repeated_stratified_kfold`; the
other schemes build the folds once, so keep `repeats` at 1 with them.

### Class balance — your verdict

For a classification outcome, the scan's `target` block reports `class_shares`,
`smallest_class_share` and `majority_class_share` — numbers, not a verdict. There is no
fixed threshold: whether the classes are imbalanced depends on the numbers and on the
context (which class matters, how rare it is in this field). The verdict is yours: write
it in `imbalance`, with the numbers and the reasoning in `reason`.

The checker does not second-guess the verdict, but it holds you to it. If you judge the
classes imbalanced:

- the scheme must stratify, unless it is time-aware — time order comes first
- accuracy and micro-F1 cannot be the primary metric
- for ordered classes, plain `mae` cannot be the primary: use `macro_mae`

Your verdict is logged next to the class shares and reviewed afterwards.

### Extreme values — your verdict

For every numeric column, outcome and predictors alike, the scan reports `extremes`: how
many values lie beyond the IQR fences (1.5 and 3 × IQR) and beyond a modified z-score of
3.5, the zeros and negatives, and the 5 highest and lowest values with their row numbers.
For the outcome it is in the scan's `target.evidence`. Numbers, not a verdict: the fences
are conventions, and a long right tail puts many perfectly real values beyond them.

Row numbers are positions counting from 0, header excluded: row `r` is `df.iloc[r]` in
pandas, and line `r + 2` of a CSV file with a header. Use them as they are; do not add or
subtract one.

**For a numeric outcome, write `outcome_extremes`:** does the outcome have heavy extreme
values? There is no threshold. Judge from the numbers and from what you know of the
domain, and put both in `reason`. "No heavy extremes" is a valid verdict.

The verdict says whether the extremes are there, not whether they matter. Whether they
matter — is one big miss worse than several small ones adding up to the same total — is
the user's, asked in the metric question (Step 3).

**Go through every numeric column.** Not only the outcome, and not only the values that
catch your eye. For each numeric column in the scan, read its `extremes` block: the values
beyond the far fence, the zeros, the negatives, the highest and the lowest. For each, ask
whether it can happen for what that column measures. A zero or a negative needs the same
look as a huge value: in one column zero means "none used", in another it cannot happen.

**Plausible or impossible.** For each value you flag, in the outcome or a predictor, judge
as the expert in the field:

- **plausible** — rare but possible (a 1.5 kg newborn, a very strong concrete mix): keep
  it. This is the default.
- **impossible** — cannot happen (a negative height, a percentage above 100): may be
  dropped, only by a stated rule and only with the user's agreement.
- **unsure** — it depends on something only the user knows (how the data was collected,
  the units): ask.

Record every value you flagged, whatever your verdict, in `flagged_values` in
`report.json` (see `run-report`). Columns where nothing needed a second look are not
listed.

Never drop a row for being far from the others. Beyond a fence, a high modified z, a
flag from Isolation Forest or LOF: all say a value is unusual, not wrong, and all were
computed on every row, test rows included. Isolation Forest, kNN and LOF may be used to
rank rows worth a look, never to decide.

**Before dropping anything — even an obviously impossible value — ask the user.** One
question, the rows grouped by rule, its own reply, nothing before the heading, asked
before the metric question:

```markdown
### Impossible values

<one sentence naming the rule and the column>

- rows 57, 81, 90: `height` below 0 (−5, −2, −1)

1. **Drop them** — left out of every fold and the holdout; the file is not changed
2. **Keep them**

Reply with a number, or say what you want instead.
```

With several rules, give each its own bullet; the user may answer rule by rule. Rows the
user does not name in the answer are kept: do not ask about them again. Only the rows the
user agreed to drop go in `dropped_rows`, one entry per value:

```json
"dropped_rows": [
  { "row": 57, "column": "height", "value": -5,
    "rule": "height cannot be negative", "source": "confirmed_by_human" }
]
```

`row` is the row number as the scan gives it, counting from 0 (`df.iloc[row]`). `value` is the value in
that row: `make_splits.py` checks it against the file and builds nothing if it does not
match. The rows are left out of every fold and the holdout; the file itself is never
changed.

The checker holds you to it:

- every dropped row names its row, column, value and rule, with
  `"source": "confirmed_by_human"`
- a rule that cites a statistical flag (fence, z-score, MAD, outlier, …) is refused
- your verdict and the dropped rows are logged next to the scan's numbers and reviewed
  afterwards

### Choosing the metric

Three different things, kept apart:

- loss: what the model fitting minimises. Changes the fitted model. Declared per model in
  a later stage, not here.
- metric: what scores the fitted model on held-out rows. Committed here.
- information criterion: AIC, BIC, adjusted R². In-sample, needs a likelihood, so it
  cannot rank a slate containing an ensemble, and it is not comparable across a
  transformed and an untransformed response. Never the primary; fine as a secondary for
  comparing nested models within one family.

One primary, because with three primaries you can always find the one your preferred
model wins on. It is the metric you care about most: later stages choose the model on
it, and, when it scores answers, set the cutoff or class rule on it. Everything else informative goes in
`secondary_metrics` — MAE beside RMSE (the gap between them measures the outlier load),
calibration beside discrimination, per-class breakdown when classes are imbalanced.

For classification:

- **Never accuracy or micro-F1 as the primary on imbalanced classes.** Both score well
  by always predicting the most common class (micro-F1 equals accuracy). If your own
  verdict says imbalanced, this is a hard block in the checker. Keep them as secondaries
  if useful.
- **PR-AUC on imbalanced classes (two classes).** If your verdict says imbalanced, put
  `average_precision` (PR-AUC) among the metrics, as the primary or a secondary. ROC-AUC
  ignores how rare the positives are, PR-AUC does not: its zero-skill value is the share
  of positives, and a good ROC-AUC can hide poor precision on a rare class.
- **Binary:** F1 is fine. When one error costs more than the other, use F-beta and state
  `beta` — above 1 weights recall more, below 1 weights precision more.
- **Recall or precision:** when recall is what matters, the option in the metric question
  is **Recall** (when precision matters, **Precision**), with its reason in plain words.
  Once the user has chosen it, write `fbeta` with `beta` 2 (for precision, `beta` 0.5),
  and tell the user in one sentence that recall is scored with F2 (precision with F0.5), so
  the model cannot score well just by flagging every row (or, for precision, almost none).
  Either alone is never the primary (a hard block): maximising it slides the cutoff to an
  extreme — every row positive gives a recall of 1. Both may be secondaries.
- **Answers or probabilities.** Some metrics score yes/no answers or classes (F1, F-beta,
  MCC, accuracy, balanced accuracy, average cost); the model stage then sets the cutoff
  (or the class rule) on the primary, inside the training rows — never 0.5 by default.
  Others score the probabilities (ROC-AUC, PR-AUC, log loss, Brier); with one of them as
  the primary there is no cutoff, and the model reports probabilities. If the user wants
  yes/no answers at a cutoff they name, write it in `cutoff` (two classes only).
  Without a cutoff, a secondary that scores answers cannot be computed: leave it out
  (a hard block).
- **Multiclass:** macro-F1 weighs every class equally, so a rare class counts as much as
  a common one. Weighted-F1 is dominated by the large classes. ROC-AUC for several
  classes is `roc_auc_ovo` (one-vs-one, macro average); `brier_score` works for several
  classes too.
- **A cost table.** If the user can say what each mistake costs, use `average_cost` (two
  or more unordered classes) and write the table in `costs`: for each true class, the
  cost of predicting each class, 0 when they match, spelled as in `class_shares` —
  `{"0": {"0": 0, "1": 1}, "1": {"0": 5, "1": 0}}` says a missed positive costs 5 false
  alarms.
- **Ordered classes:** `mae` on the levels — one level off costs 1, two levels off cost
  2. When you judge the classes imbalanced, `macro_mae` (the error within each true
  level, then the levels averaged with equal weight), so the common levels do not hide
  the rare ones.

For regression, count regression and forecasting:

- RMSE (or MSE) makes big misses count much more; MAE counts every unit of error the
  same, so a few extreme rows weigh less. Choosing between them is choosing whether the
  extreme cases or the typical ones matter more. That is a matter of cost, which is not in
  the data: state your assumption in `metric_reason`, and let the user choose in Step 3.
- RMSE: choose this if you want to penalize large errors in either direction,
  particularly when extreme prediction errors are undesirable.
- Quantile (pinball): choose this if you have a reason to penalize one direction of error
  more than the other, or want to train a model to predict a particular conditional
  quantile.
- **RMSE or MSE as the primary → `mae` always among the secondaries.** A hard block in the
  checker, whatever your extremes verdict. The gap between them shows how much a few rows
  drive the score.
- **Never offer R² in the metric question, and never choose it as the primary.** It is
  not a choice of focus: on the same rows it is 1 − MSE / variance of the outcome, so it
  ranks models exactly as MSE does. It may be a secondary. If the user asks for it, use
  it (`"metric_source": "provided"`).
- MAPE divides each error by the true value: infinite at zero, meaningless below it.
  Never propose it when the outcome has zeros or negatives (`n_zero`, `n_negative` in the
  scan), unless the user agreed to drop them all as impossible. A hard block in the
  checker.
- Huber loss needs `delta`, in the outcome's units: errors smaller than `delta` count
  squared, larger ones in proportion. Pinball loss needs `quantile`, between 0 and 1: 0.5
  scores the median, 0.9 makes an under-prediction cost 9 times an over-prediction. Each
  is a choice about cost: state it, and why, in `metric_reason`. A hard block in the
  checker.

### Tuning

If hyperparameters are searched on the cross-validation score, that score is the maximum
over the search, not an estimate of performance. Either `nested_cv` with an inner loop,
or a holdout the search never touches. `"mode": "none"` is honest and allowed.

With `nested_cv` the whole tuning runs again in every outer fold, so the time grows with
folds × repeats × budget × the number of models searched.

## Step 3 — the primary metric: use it if given, otherwise propose and ask

**If the user or the benchmark states the metric**, use it. Write
`"metric_source": "provided"` and do not ask.

**Otherwise it is your choice, confirmed by the user.** Base it on:

- the data: the task type, the class shares, the extreme values
- the context: what the data describes, the industry it comes from
- which error costs more there (a missed diagnosis, a wasted inspection, one large
  miss against several small ones)
- what is usually optimised for this kind of problem

Write your assumptions into `metric_reason` — "no cost information given; in fraud
detection a missed case usually costs more than a false alarm, so…". Then put a
recommended metric and one or two plausible alternatives to the user. Same format as
`scope-check` — the question is the whole reply, nothing before the heading:

```markdown
### Metric

<one sentence naming what the choice depends on>

1. **<metric>** (Recommended) — <why, in one line>
2. **<metric>** — <why, in one line>
3. **<metric>** — <why, in one line, only if a third one fits>

Reply with a number, or say what you want instead.
```

Two or three options, each one you would actually use. Never list a metric only to say it
is not offered or cannot be used: leave it out.

Each option says what the metric rewards, in plain words, so that choosing the metric is
choosing what matters — for regression, for example, "big misses count much more" against
"every unit of error counts the same". Explaining more for a non-technical user is fine.
Saying whether or why a metric may be used on this data ("usable since no zeros remain")
is not: that check is yours, so never offer one that cannot be used.

Record the answer as `"metric_source": "confirmed_by_human"`.

## Step 4 — check, then build

```bash
python3 <path>/check_design.py \
    --design /io/<run-id>/design.json \
    --scan   /io/<run-id>/scan.json \
    --scope  /io/<run-id>/scope_contract.json
```

Prints failures and warnings. **Failures are protocol errors** — the design would produce
a number that overstates performance. Fix the design and rerun; do not argue with them and
do not work around them. **Warnings are judgement calls** — address them in
`justification` or accept them deliberately. A warning stays in the output even once
answered: the script cannot read `justification`. So write your answer there and go
straight on to `make_splits.py`, which runs every check again; never rerun the check only
to see a warning go away.

Every run of the check adds one line to `check_log.jsonl`, next to the design: the
attempt number, pass or fail, the metric, your imbalance verdict beside the class
shares, your extremes verdict beside the outcome's numbers, and the dropped rows. Fixing
and rerunning is normal; the log keeps every attempt.

Then, once it passes:

```bash
python3 <path>/make_splits.py --data <dataset> \
    --design /io/<run-id>/design.json \
    --scan   /io/<run-id>/scan.json \
    --scope  /io/<run-id>/scope_contract.json \
    --out    /io/<run-id>/splits.json
```

This writes the fold indices, the holdout indices, the dropped rows, the SHA-256 of the
design and the time it was built. It re-runs every check first, so it cannot be used to
skip the check.

Then record what this stage decided in `/io/<run-id>/report.json` (see `run-report`): the
imbalance or extremes verdict as a finding, the values you flagged in `flagged_values`,
the scheme, the primary metric and any dropped rows as decisions with their reasons —
values the user chose to keep included — and the check results, failed attempts included.

### What to tell the user

Once the splits are built, tell the user in a few lines: the rows left out (if any: the
ones they agreed to drop, and those the folds leave out by themselves — rows with an empty
cell and exact copies of an earlier row, counted in `n_incomplete` and `n_duplicates`), the
validation scheme, the holdout and the primary metric. Nothing else — no files, no check
results, no harness rules, no side remarks on the statistics. Those belong in
`report.json`, where they are kept.

## Step 5 — what the splits oblige you to do

`splits.json` is the contract for every later stage:

- fit only on a fold's `train`, score only on its `test`
- fit **every** preprocessing step inside the fold, on `train` alone — imputation,
  scaling, encoding, feature selection, resampling. A scaler fitted on all rows before
  splitting leaks the test distribution into training and the correct fold structure will
  not save you
- the holdout is scored **once**, at the end, when the model is final
- rows in `dropped_rows` are in no fold and not in the holdout: never use them
- every model in the slate uses the same folds, or their scores are not comparable

## Step 6 — go on

Go straight on to `feature-engineering`, unless the user asked to stop before fitting; it
leads on to `leakage-check`, then the model stage (`regression` or `classification`).

## Limits

- No fitting here. This stage produces indices, not predictions.
- Do not modify the dataset. Rows the user agreed to drop are excluded by row number in
  `design.json`, never deleted from the file.
- Do not edit `design.json` after `splits.json` exists — the hash will no longer match,
  and a design that changed after the folds were built is not a commitment.
- Do not edit or delete `check_log.jsonl`.
- No network.
