---
name: "feature-engineering"
description: "Run after validation-design and before leakage-check, on a supervised task: from your knowledge of what the data means, decide whether new columns built from the existing ones would help the models; write them in features.py with a one-sentence reason each, check them, and go on to the leakage check, which reviews them too. The data file itself never changes."
---

# Feature engineering

A new column can carry what the raw columns hold only together: a body-mass index from
weight and height, a dose per kilogram, a rate per year of exposure. Whether such a column
makes sense is **domain knowledge**: what the columns mean, how the data was collected,
what drives the outcome in this field. Use yours. Each feature needs a good reason from
the domain, said in one short sentence; never build columns mechanically (every ratio,
every product). Adding no feature is a valid answer when nothing in the domain calls for
one: say why.

The data file never changes. Your code builds the new columns in memory, inside every
model's pipeline, so anything learned from rows is learned on the training part only.

## Step 1 — decide

Read the scan (`/io/<run-id>/scan.json`) and the column names. For each idea, know:

- which existing columns it is built from (never the outcome: your code never receives it);
- what it means in the domain, and why it should help predict the outcome;
- that it is **defined on every row** where its inputs are present: think through zero
  denominators, single events, the log of zero or a negative value, before you write it.
  A feature left empty for the imputer to fill would be an invented value.

## Step 2 — write the two files

`/io/<run-id>/features.py`, with a heredoc. Either a function that works row by row:

```python
import numpy as np

def build(table):
    table = table.copy()
    table["bmi_calc"] = table["weight_kg"] / (table["height_cm"] / 100) ** 2
    return table
```

or, for a feature learned from the rows (e.g. a group's typical value), a class:

```python
class Features:
    def fit(self, table):
        self.medians_ = table.groupby("ward")["stay_days"].median()
        self.overall_ = table["stay_days"].median()   # for a ward not seen in training
        return self

    def transform(self, table):
        table = table.copy()
        typical = table["ward"].map(self.medians_).astype(float).fillna(self.overall_)
        table["stay_vs_ward"] = table["stay_days"] - typical
        return table
```

Return the whole table: every existing column unchanged and in its place, the new ones
added after them. Use only the table you are given: never open files.

`/io/<run-id>/features.json`:

```json
{"features": [
  {"name": "bmi_calc", "built_from": ["weight_kg", "height_cm"],
   "reason": "Body mass relative to height, the usual risk measure; weight alone mixes size and fat."}
]}
```

With no feature: `{"features": [], "none_reason": "<one sentence: why the domain suggests none>"}`
(no `features.py` needed).

## Step 3 — check

```bash
find /workspace/skills -name check_features.py
python3 <path from above> --run /io/<run-id>
```

It runs your code on the rows the folds use and refuses, listing every problem: a column
not listed or listed and not built, an existing column changed, a feature empty or infinite
where its inputs are present, a feature that changes when columns outside its `built_from`
change, a file opened, the outcome among the inputs. Fix and run it again until it passes.

## Step 4 — record and go on

Add a decision to the report (`run-report`): the features and their reasons, or why none.
Then go straight on to `leakage-check`: its screen and the independent reviewer judge your
features as well as the raw columns.

**After the leakage check the features never change.** A feature that you or the
independent check judge not available, or unsure, is left out of every model by the harness
itself; `features.py` stays as it is. If the diagnostics later suggest a transformation,
use the library steps in the pipeline (splines, polynomial terms, power transforms) as a
revision, as the model stage says.

## What to tell the user

Each feature in one line — its name, what it is, and why — inside the Leakage check
question (`leakage-check` Step 5), with any feature left out and why. Nothing about files
or checks.
