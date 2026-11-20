---
name: scope-check
description: "Run first on any tabular dataset, before EDA or modelling: validates the outcome column, derives the task type, reports class shares, and flags identifiers and temporal structure. Use it even when the target is already known."
---

# Scope check

The first step on any tabular dataset, whatever the project. Establish what analysis to run,
and confirm it with the user unless they already said, before any EDA or modelling.

Measure with the script. Decide with judgement. Ask the user whenever the goal is theirs to
state.

**Run the scan every time — including when the target is already known.** A stated scope
skips the *question*, not the *scan*. Even with the outcome column named, the scan still
confirms that column is usable, derives the task type from its actual values, and reports
class shares and temporal order that later stages depend on. Skipping it
because "there is no ambiguity here" is the one failure this skill exists to prevent.

## The rule

Start without asking **only** when scope is already complete:

- **supervised** — the user named the outcome column, the script derives the task type
  from its values as `unambiguous`, and nothing in "Classes" below is left open
- **unsupervised** — the user asked to group observations (clustering) or reduce columns
  (dimensionality reduction); no outcome column exists to name

Otherwise — no outcome named, nothing stated, or the script returns `ambiguous` — propose
and **ask**. Every time. There is no confidence bar to clear: confidence is recorded in the
output, never a gate on whether to ask.

## Structure constrains the task; it does not determine it

Supervised vs unsupervised is a question about intent, and intent is not recoverable from
dtypes. The same table supports predicting a column, grouping the rows, or compressing the
features. Never present an inferred goal as though the data settled it.

## Step 0 — start the run: new, or resume

Every analysis lives in its own folder in `/io`, and analyses are independent: never open a
folder in `/io` that belongs to another analysis. Before anything else:

**1. Fingerprint the dataset.** The user's files are in `/workspace`; look there, never
search the whole filesystem. This creates nothing:

```bash
find /workspace/skills -name new_run.py
python3 <path from above> --data <dataset> --fingerprint-only
```

Run every script in this skill the same way: **one plain command**, `python3 <script>
<arguments>`. Set the folder with the exec tool's working-directory option instead of
`cd … &&`, and never pipe a script's output into another `python3` — OpenClaw refuses such
combined commands.

**2. Ask the archivist.** Previous analyses are stored where you cannot see them; only the
archivist agent can. Spawn it with `sessions_spawn`, `agentId: "archivist"`, and this task:

```
start --sha256 <sha256 from step 1> --name <dataset file name>
```

then wait with `sessions_yield`. The archivist first puts away any analysis left in `/io`,
then tells you whether a previous run of this dataset exists. Until it has answered, do not
look inside `/io`.

**The archivist's result is the answer you were waiting for — not a duplicate, not a late
event.** When it arrives, continue with step 3 and reply to the user normally. Never answer
it with `NO_REPLY`. Do not stop after step 3 either: in that same turn go straight on
(create the run, scan, and the steps after) until you put a question to the user. Saying
"no previous analysis found" does not give the user anything to answer, so the turn is not
over; never end it with `NO_REPLY`.

**3. Act on the answer.**

- **Previous runs with the same fingerprint** → ask the user, in this format, nothing
  before the heading:

  ```markdown
  ### Previous analysis

  An analysis of this same data (<file>) exists: `<run id>`, from <date>.

  1. **Resume it** — continue where it stopped; nothing is refitted
  2. **Start fresh** — a new, independent analysis; the earlier one is kept

  Reply with a number.
  ```

  If the archivist found several, list each as its own **Resume** option, newest first
  (as the archivist gives them), with its run id, date and status, then **Start fresh**
  last:

  ```markdown
  ### Previous analysis

  This same data (<file>) has been analysed before.

  1. **Resume `<run id>`** — from <date>, <status>
  2. **Resume `<run id>`** — from <date>, <status>
  3. **Start fresh** — a new, independent analysis; the earlier ones are kept

  Reply with a number.
  ```

  Always write the run ids in the question: the archivist's answer is not kept in the
  conversation, so by the time the user replies, your question is the only place they
  are written down.

  If the user chooses to resume:

  1. Spawn the archivist again with `restore --run-id <run id> --user-agreed`, and wait.
     **Never request a restore unless the user said yes in this conversation.**
  2. **Read `run-report/SKILL.md`.** It says how to resume, and how to close the analysis
     at the end.
  3. Read `/io/<run id>/report.json`.
  4. Run step 1 again. If the fingerprint does not equal `dataset.sha256` in the report,
     tell the user the data has changed and start fresh.
  5. Continue from the report — do not refit, do not redo finished steps.

- **A previous run of a file with the same name but a different fingerprint** → tell the
  user an earlier analysis exists but the data has changed since, and start fresh.

- **Nothing found**, or the user chose to start fresh → create the run:

  ```bash
  python3 <path from step 1> --data <dataset>
  ```

  It prints the `run_id`. Every file of this analysis goes into `/io/<run id>/` — written
  below as `/io/<run-id>/`. The folder already holds `run.json` (its identity card, never
  edit it) and an empty `report.json`, which you keep up to date: read
  `run-report/SKILL.md` now.

## Step 1 — scan, do not eyeball

Locate the script first — do not guess its path. The skill is copied into the sandbox with
any grouping folders flattened, so it lands at `/workspace/skills/scope-check/`, not under
the folder layout you may see elsewhere:

```bash
find /workspace/skills -name scan_columns.py
python3 <path from above> <dataset> [--target COLUMN] --out /io/<run-id>/scan.json
```

Keep the output. `/io/<run-id>/scan.json` is read by every later stage, and it is the only
machine-produced record of the data — a stage that checks an agent's summary of the scan
instead of the scan itself checks nothing.

Reads csv, tsv, parquet, json, xlsx. Reads the data only, writes only the `--out` file, needs no network. Prints one
JSON object: per-column facts, disqualified columns with reasons, candidate targets,
structure flags, and — with `--target` — the derived task type.

Pass `--target` whenever the user named the outcome; the script then maps its values to a
task type and reports class balance.

**Use its numbers verbatim.** Do not recompute, estimate, or overrule them. Judging dtypes,
cardinality and skew by eye is exactly what this replaces.

## Step 2 — what the scan settles, and what it cannot

Settled — take it as given:

- which columns cannot be an outcome, and why (identifier, constant, datetime, free text,
  mostly missing); every reason that applies is listed
- for a named target, where `certainty` is `unambiguous`: continuous with many distinct
  values → `regression`; exactly two levels → `binary_classification` (`0`/`1`,
  true/false and `"positive"`/`"negative"` alike); 3–20 text levels →
  `multiclass_classification`, unless their names carry an order (see "Classes")
- structure flags
- class shares, for any outcome that is or could be classes. These are numbers only:
  whether they count as imbalanced is your judgement, made in `validation-design`
- `extremes`, for every numeric column, outcome and predictors alike: how many values lie
  beyond the IQR fences and beyond a modified z-score of 3.5, the counts of zeros and
  negatives, and the highest and lowest values with their row numbers. Numbers only:
  the fences are conventions, and whether an extreme value is plausible is your judgement.
  Here, only note in `rationale` what stands out. Judging the values and asking the user
  about them belong to `validation-design`, which says how

Not settled — yours to judge, or the user's to state:

- **what the user wants.** Not in the data.
- **`certainty: "ambiguous"`** — ordinal scales (ratings, grades, stages), count-like
  integers, mid-cardinality integers. The script lists the candidates and the evidence
  (skew, zero fraction, variance/mean). Put these to the user; do not pick one silently.
- which of several candidate columns is the intended outcome
- the two things about classes in "Classes" below

## Classes

**Ordered or not.** Whether class levels have an order is not in the data, and the scan
cannot tell. Judge it from the level names: low / medium / high, grades, stages, ratings
in words have one; colours, species, brands do not. For 3–19 numeric levels the scan
already lists `ordinal_classification` among the alternatives. When the levels may have an
order, ask in the scope question, whatever the scan says:

- `ordinal_classification` — ordered classes: predicting "high" for a true "low" is a
  bigger mistake than predicting "medium". Write the order inside the option, lowest
  first: `Predict grade as ordered levels: low < medium < high`
- `multiclass_classification` — the order is ignored
- `regression` — numeric levels only: equal steps between levels, predictions may fall
  between them

**The positive class.** With two classes, one is the event of interest: the disease, the
fraud, the default, the customer who leaves. F1, recall, precision and PR-AUC are all
about it. State it from the column name and the context. If it is not clear (two neutral
labels such as `A` / `B`), ask — inside the scope question if you ask one anyway, as its
own question otherwise.

Spell both as the scan's `class_shares` does: `"1"`, `"yes"`, `"high"`.

On counts: `count_regression` means Poisson territory. The script reports
`variance_mean_ratio` — well above 1 means overdispersion, so negative binomial rather than
Poisson. Note it; do not fit anything here.

`wide` is a constraint, not a task. p > n forces regularisation and rules out plain OLS, but
a named outcome still decides the task. Propose `dimensionality_reduction` only when no
outcome was given **and** the user has not said what they want.

Rows are assumed independent: no repeated units such as patients or sites. There is no
grouping flag, and later stages do not split by group.

`structure_flag_reasons` names the column behind every soft flag. Read it before acting on a
flag — never accept `temporal` or `possibly_temporal` without checking which column caused it.

## Step 3 — ask

Ask only for what is genuinely missing or ambiguous. Never to confirm a plan, request
permission to continue, or check finished work. One question, not several.

### The reply is the question — nothing else

When something is missing, your entire reply is the question below. **Emit this and stop.**

```markdown
### Scope

<one sentence naming what is missing>

1. **<option>** (Recommended) — <one line of evidence>
2. **<option>** — <one line of evidence>
3. **<option>** — <one line of evidence>

Reply with a number, or say what you want instead.
```

**Nothing may precede the heading.** No description of the dataset, no "what the data is",
no "what's ambiguous", no scan summary, no observations, no preamble of any kind. If you have
written a sentence about the data before the heading, delete it.

The person is choosing a goal, not reading an analysis. Everything that helps them choose
fits in the one-line evidence beside each option; anything that does not help them choose
does not belong in the reply at all.

Observations that hold whatever they pick — collinearity, skew, floor effects, anything for
later stages — go in the contract's `rationale` in Step 4, **not** into this reply. They are
not lost; they are recorded where later stages read them.

### Option shape

- complete, concrete framings — `Predict Compressive Strength (regression)`,
  `Group similar rows (clustering)` — choosable by someone who has not seen the data
- 2 to 4 of them; when both the task and the column are missing, bundle into one question
- the option the scan best supports goes first, suffixed `(Recommended)`
- name real columns; never ask an abstract question
- do not offer an option you would refuse to carry out

Take the answer as decisive: it is the user's goal, and it overrules the scan.

### If an `ask_user` tool is available

Use it instead of the markdown block, with the same options and the same silence around it:
`header` is `Scope` (12 characters maximum, truncated without warning), 2–4 options, and
never author an "Other" option — free text is added automatically. If you are writing
"Other" yourself, you are not using the tool.

## Step 4 — emit the contract

Show it in the reply **and** save it to `/io/<run-id>/scope_contract.json`. The next stage
reads the file. There are no `write` or `edit` tools: create it with a shell heredoc,
`cat > /io/<run-id>/scope_contract.json << 'EOF'` … `EOF`.

```json
{
  "scope_source": "provided | confirmed_by_human",
  "task_family": "supervised | unsupervised",
  "task_type": "binary_classification | multiclass_classification | ordinal_classification | regression | count_regression | forecasting | clustering | dimensionality_reduction",
  "outcome_column": "column name, or null for unsupervised",
  "positive_class": "two classes only: the event of interest, e.g. \"1\"",
  "level_order": ["ordered classes only: the levels, lowest first"],
  "confidence": "high | medium | low",
  "human_answered": "true, or null when no question was needed",
  "rationale": "two or three sentences naming the evidence used, citing the scan; plus any observation that holds whatever the user picks (collinearity, skew, floor effects) — this is where such notes are recorded instead of being put to the user",
  "alternatives_considered": [
    { "task_type": "...", "outcome_column": "...", "why_rejected": "..." }
  ],
  "structure_flags": ["temporal"],
  "asked": "the question put to the user, or null"
}
```

`confidence` records how sure you were **before** asking — it never decides whether to ask.
Do not inflate it; a wrong confident guess that the user then corrects is the useful signal
here.

`scope_source` is `provided` when the user stated the scope up front, `confirmed_by_human`
when they chose it in answer to your question.

`positive_class` — required for `binary_classification`, and only there. `level_order` —
required for `ordinal_classification` with text levels, and only there; numeric levels are
ordered by value when it is left out. Leave both out for every other task.

The contract is committed with the folds: once `splits.json` exists, do not edit it.

## Step 5 — go on

Once the contract is saved, do not stop here.

- **Supervised** → go straight on to `validation-design`. A request to stop before fitting,
  or to fit nothing, means stop before fitting: the validation design still comes first.
- **Unsupervised** → there is no next stage yet. Tell the user the scope is settled, and stop.

## Limits

- Description, dtypes, cardinality, missingness only. Do not fit a model at this stage.
- Do not modify the dataset.
- No network.
