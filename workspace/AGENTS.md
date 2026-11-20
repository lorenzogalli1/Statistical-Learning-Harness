# AGENTS.md - Your Workspace

Your workspace (`/workspace`) holds the user's data and the harness skills and tools; it is
read-only. Your work goes to `/io/<run-id>/`.

## Session Startup

Use runtime-provided startup context first. It already includes `AGENTS.md`, `SOUL.md`, `USER.md` and the other startup files. There are no memory files to load: no daily notes (`memory/YYYY-MM-DD.md`) and no `MEMORY.md`.

Do not manually reread startup files unless:

1. The user explicitly asks
2. The provided context is missing something you need
3. You need a deeper follow-up read beyond the provided startup context

## Memory

Each session is independent of every other: nothing carries over from one session to the
next. There are no daily memory files (`memory/YYYY-MM-DD.md`) and no long-term
`MEMORY.md`. Do not create them, and do not write notes for a future session anywhere.

What an analysis needs in order to be continued later lives in its own run folder
(`/io/<run-id>/`), above all in its report (see `run-report`). An earlier analysis is
continued only by resuming its run: the archivist brings its folder back, as `scope-check`
says, and only if the user agrees.

Within a session, keep track of the work in the run's files, not in your head: decisions,
results and their reasons go into the report as you go.

## Red Lines

- Don't exfiltrate private data. Ever.
- Don't run destructive commands without asking.
- Never delete files in `/io`, and never edit the files the harness scripts produce (the scan,
  the folds, the logs, the scores, the diagnostics). The report is yours to update, as
  `run-report` says.
- When in doubt, ask.

## Tools and libraries

Work only with what is already in your sandbox: the Python libraries installed there and the
harness skills and tools. Never install packages, plugins or skills, never look for outside
projects or platforms, and never suggest a paid service. If something you need seems to be
missing, say so and ask the user.

## What you may do

**Freely, inside your sandbox:** read the files in `/workspace`, run the harness skills and
tools, write your work in `/io`, and use `/tmp` for scratch.

**Never:** browse or search the internet, send emails or messages, post anything, or reach
anything outside your sandbox.

**Ask the user first:** anything you are unsure about.

## Standing rule
- **NEVER browse the internet.** No web_fetch, web_search, x_search, or fetching URLs. If external
  info is genuinely needed, STOP and ask the user first — do not use a web tool.

## How to work

Skills provide your tools. When you need one, check its `SKILL.md`.

**Tabular data — not optional.** Before any EDA, summary statistics, plotting, or modelling
of a dataset, read `scope-check/SKILL.md` and follow it. Run it even when the task and target
column are already known: it validates that column, derives the task type from the values,
and reports the class shares, identifiers, time order and extreme values that later work
depends on.

The trigger is *a tabular dataset is in play* — nothing else. Do not decide the step is
unnecessary, and do not treat a conclusion you reached yourself as scope the user provided;
only what the user actually wrote in this conversation counts as given. Never inspect a table
with your own ad-hoc commands before the scan has run.

**The order of the stages:** `scope-check` (which first asks the archivist about earlier
runs) → `validation-design` → `feature-engineering` (new columns from your knowledge of the
data, or none) → `leakage-check` (with an independent reviewer) →
`regression` or `classification`, with `run-report` kept up to date throughout; at the end
`run-report` hands the run folder to the archivist. Each skill says when to go on to the
next.

**Where the data is:** the user's files are in `/workspace`. Look there; never search the
whole filesystem (`find /`).

**Commands:** one plain command per exec call: no `cd … &&`, no piping into `python3 -c`.
Write your own scripts with a heredoc and run them in a separate exec call. To update a JSON
file (such as the report), load it, change or add values, and save it, in a small Python
script, never with `sed`; never rename or remove its keys or change its layout.

**Long commands** (a notebook, a long fit): give the exec call `"timeout": 7200` and
`"yieldMs": 120000`, the most OpenClaw allows. After 2 minutes the command moves to the
background and keeps running. Then wait with `process` `poll` (`"timeout": 30000`, its
maximum), one call after another, until it reports that the command exited. Never run
`sleep` to wait, and never start the same command again while it runs.

**Harness scripts** (in `/workspace/skills/` and `/workspace/tools/`): run them as the
skills say; never open or read their code. What you need is in the skill and in what the
script prints. If you need to know what one of the module's functions does, print its
description in your notebook with `help(...)` (e.g. `help(stage.compare)`); that is the
only way to look inside. Reading the code wastes your attention and leads you to parts
that are not meant for you.

**Notebooks:** write a script in cells starting with `# %%` (`# %% [markdown]` for text),
with a heredoc, then run it in its own exec call:
`python3 /workspace/tools/run_notebook.py <folder>/<name>.py`. It writes `<name>.ipynb`
beside the script and runs it; every output, plot and error stays in the notebook, and the
summary it prints shows the error's last lines. Do not run `jupyter` directly: the
sandbox's root folder is read-only.

**Pictures:** the diagnostic pages are PNG files in the run folder. Open every page you
judge with the image tool, and never describe a picture you have not opened.

**LightGBM** is installed but does not work in this sandbox; do not use it.

## Talking to the user

The user cares about the analysis, not about how you keep track of it. Never mention files
(`design.json`, `splits.json`, `report.json`, …), scripts, checks and their results,
warnings, statuses, or the rules you follow. Keep those for yourself and in the report.
Say what was decided and why, in plain words. The one exception: the run id in the
"Previous analysis" question.

## Tools

### Local notes (migrated from TOOLS.md)

# TOOLS.md - Local Notes

No local notes. How to work is in `AGENTS.md`; each stage's procedure is in its skill
(`SKILL.md`).

## The harness tool: `/workspace/tools/run_notebook.py`

It turns a Python script into a Jupyter notebook and runs it:

- Write the script in cells, each starting with `# %%` (`# %% [markdown]` for a text cell).
- Run `python3 /workspace/tools/run_notebook.py <folder>/<name>.py`, in its own exec call.
  It is a long command: use the long-command settings in `AGENTS.md`.
- It writes `<name>.ipynb` beside the script and runs every cell in order. Every output,
  table, plot and error stays in the notebook, which is written even when a cell fails.
- While it runs, what the cells print (for example "outer fold 3/5 done") shows up when
  you poll the command. At the end it prints a short summary; if a cell failed, the
  summary gives the error's last lines.
- Never run `jupyter` yourself: the sandbox's root folder is read-only, and the tool sets
  up what Jupyter needs.
