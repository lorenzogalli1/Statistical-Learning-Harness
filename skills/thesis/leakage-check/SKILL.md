---
name: "leakage-check"
description: "Run after feature-engineering and before any model is fitted, on a supervised task: screen every column, and your own features, for leakage (the outcome in disguise, or information known only after the moment of prediction), judge each suspect, have the independent leakage reviewer check the same data blind, ask the user only about a column neither of you can decide, and always have the user confirm the result before the models."
---

# Leakage check

The folds already stop leakage through the procedure (preprocessing, copies, time order,
the holdout). This step is about the **columns**: a column leaks when it is the outcome in
disguise, or holds information that only exists after the moment the prediction would be
made — for example a cost, a result or a status recorded after the event. A model that
uses it scores well here and fails in use.

No number decides this: whether a column is available at the moment of prediction is
domain knowledge. The screen points; you judge; an independent reviewer checks the same data
without seeing your judgement; the user decides only what neither of you can decide, and
confirms the result.

## Step 1 — the screen

```bash
find /workspace/skills -name screen_leakage.py
python3 <path from above> --data /workspace/<file> --outcome <outcome column> --task <task_type> --time-column <time column, only if the design has one> --splits /io/<run-id>/splits.json --features-dir /io/<run-id> --out /io/<run-id>/leakage_screen.json
```

One plain command, as everywhere. For each column it reports, on the rows the folds use:

- `strength`: how well the column **alone** predicts the outcome, out of fold (0 = no signal,
  1 = as good as the outcome itself), with the scores it comes from in `alone`
- `pure_value_share`: share of rows holding a frequent value seen with one class only
- `non_overlap_share`: two classes, numeric column: share of rows outside the range both
  classes share
- `missing`: the outcome where the column is empty and where it is filled
- `later_than_time_share`: date columns: share of rows dated after the time column

The columns come ranked by `strength`. Your own features (`feature-engineering`) are built
on the same rows and screened like any column, marked `"feature": true`.

## Step 2 — your judgement

Decide the **moment of prediction**: when would the model be used, and what is known then?
Take it from what the user said; otherwise state your assumption (e.g. "at discharge").

Then go through the columns, from the top of the ranking down, and also any column whose
name or meaning suggests it is recorded after that moment. For each one you examine, give a
verdict:

- `available` — known at the moment of prediction
- `not_available` — known only later, or the outcome in disguise
- `unsure` — it depends on how the data was collected, and you cannot tell which

The numbers point, they do not decide: a strong column can be a real predictor, and a weak
one can still be recorded after the event. A strength near 1, a large `pure_value_share`
or `non_overlap_share`, emptiness tied to the outcome, or dates after the time column are
reasons to look closely, and to say why the column is or is not available.

Judge **every one of your features** too: a feature is available only if every column it is
built from is, and nothing in how it is built is known later. A feature you judge
`not_available` or `unsure` is simply left out of every model by the harness: never ask the
user about a feature.

**Do not ask the user anything yet**, even about a column you are `unsure` of: write
`unsure` with your reason and go on. The independent review comes first; the user is asked
only about the columns that neither of you can decide (Step 5).

## Step 3 — record it

Fill the `leakage` section of `/io/<run-id>/report.json` (load → change → save in a small
Python script, as `run-report` says; then render):

```json
"leakage": {
  "moment_of_prediction": "at discharge (assumed: not stated by the user)",
  "screen": "leakage_screen.json",
  "columns": [
    { "column": "<name>", "verdict": "not_available", "reason": "<why>" }
  ],
  "review": null
}
```

Every column you examined gets an entry, with its reason; every feature too, with
`"feature": true` in its entry. Write your own verdicts as they are, `unsure` included: this
section is what the reviewer is compared with.

## Step 4 — the independent review

Always, once Step 3 is written. The leakage reviewer is another agent: its sandbox holds
only the data, never `/io`, so it judges without seeing yours. Start **two** agents, one
right after the other in the same turn, each with `sessions_spawn`, then wait **once** with
`sessions_yield`:

1. `agentId: "leakage-reviewer"`, task:
   ```
   review --run-id <run-id> --data <dataset file name> --outcome <outcome column> --task <task_type> --time-column <time column, only if any>
   ```
   It judges every column and every one of your features blind and seals its verdict, then
   waits for your verdicts and compares. Its reply is the comparison: the columns you both
   flag (`agreed_flagged`, with both verdicts in `both_flag_verdicts`), those only it flags
   or only you flag (`disagreements`, with both verdicts and reasons), and its summary. "Flag"
   means `not_available` or `unsure`.
2. `agentId: "archivist"`, task:
   ```
   handover --run-id <run-id> --wait 1200
   ```
   It gives the reviewer your features at once, waits until the reviewer's own verdict is
   sealed, then gives it a frozen copy of your `leakage` section. Its reply only counts the
   columns and features.

Do not change your `leakage` section from now until the user has answered the Leakage
check question (Step 6). Both results come back together, after both agents have finished
(usually a few minutes). **They are the answers you were waiting for — not duplicates, not
late events.** When they arrive, go on to Step 5 in that same turn. Never answer them with
`NO_REPLY`. If either reply is an error (for example the hand-over waited in vain), there is
no second opinion: say so in the Step 6 question, the independent check could not be
completed, and why.

## Step 5 — the columns with a doubt

Look at every raw column that you or the reviewer judged `unsure` (your section, and the
reviewer's verdicts in `both_flag_verdicts` and `disagreements`). A column you did not
examine counts as `available` from you:

- **Both `unsure`** → neither of you can decide: the user decides (the question below).
- **Only one of you `unsure`** → the verdict of the one who is sure stands, with its reason
  (`available` or `not_available`), whichever of you it is. Do not ask; it is shown in the
  Step 6 question, where the user can still change it.
- **The review failed** → there is no second opinion, so every column you judged `unsure`
  counts as both `unsure`.

Features are never asked about: a feature either of you judged `not_available` or `unsure`
is left out of every model.

If at least one raw column is `unsure` for both of you, ask this question. **It is your
first and only action in that turn:** no command before it, no report update. Nothing else
before the heading:

```markdown
### Possible leakage

I assume the prediction is made <moment of prediction>. An independent check could not
decide these columns either.

- `<column>` — <what it seems to record, and why it may only be known later>

1. **Leave <it / them> out** — not used as a predictor
2. **Keep <it / them>** — available at the moment of prediction

Reply with a number, or answer column by column.
```

When the user answers, the Step 6 question is your first and only action in that next turn.
With no column `unsure` for both of you, go straight to Step 6 in the same turn.

## Step 6 — the user confirms, always

Always end the turn with this question, whether or not you and the reviewer agree — the
user knows how the data was collected. **The question is your first and only action in
that turn:** no command before it, no report update — the section is updated after the
user answers (below). Nothing else before the heading:

```markdown
### Leakage check

I assume the prediction is made <moment of prediction>.

- Left out: `<column>` — <what it records, and why it is known only later> (decided by:
  <both of us / the independent check / me / you>)
- Kept: <the other columns you examined, in one line>
- New features: `<name>` — <what it is, and why it helps> (one line each; leave out if none)
- Features left out: `<name>` — <who judged it not available or unsure, and why>
- Independent check: <agreed on every column / differs on the columns below>
- `<column>` — my view: <verdict and reason>. Independent check: <verdict and reason>.

1. **Continue to the models** (Recommended)
2. **Change something** — say which column, and whether to leave it out or keep it

Reply with a number, or answer column by column.
```

List a disagreement line only for a raw column where the two verdicts differ; with no
disagreement, leave those lines out. A feature either of you flags is never a
disagreement: it is left out, and listed under "Features left out". When one of you was
`unsure` and the other sure, the line says that the sure verdict was used. When both of you
were sure and the verdicts differ, option 1 means your verdicts stand. A column the user
decided in Step 5 is listed as left out or kept, with "(decided by: you)".

After the user answers, update the section (load → change → save, then render, as
`run-report` says). Every raw column ends with a final verdict, `available` or
`not_available`, never `unsure`. A changed verdict keeps your earlier one in a `history`
list (`verdict`, `reason`, `replaced_because`: e.g. "both unsure; the user said leave it
out", or "the independent check was sure: …"); a column the user decided in Step 5 gets
`user_answer`. `review` becomes

```json
"review": {
  "done": true,
  "agreed": ["<columns you both judged the same>"],
  "disagreed": [
    { "column": "<name>", "mine": "<verdict>", "reviewer": "<verdict>",
      "decided_by": "<user / independent check / mine>",
      "user_decision": "<leave out / keep, as finally used>" }
  ],
  "summary": "<one or two sentences from the comparison>",
  "user_answer": "<the user's reply to the Leakage check question>"
}
```

## Step 7 — go on

A column judged `not_available` is never a predictor: the model stage refuses a plan that
uses one. Once the user has answered and the section is updated, go straight on to the
model stage in that same turn: regression, count regression or forecasting →
`regression`; two classes, several classes or ordered classes → `classification`.

## What to tell the user

Only through the Step 5 and Step 6 questions: the columns left out as leakage and why, in
plain words, and that an independent check was made and whether it agreed. No file names,
no scripts, no agents' names.

## Limits

- Do not edit `leakage_screen.json`.
- Never pass your verdicts to the reviewer, and never ask it what it found before the
  hand-over.
- No fitting here.
