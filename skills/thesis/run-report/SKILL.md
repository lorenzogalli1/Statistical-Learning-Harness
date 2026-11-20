---
name: run-report
description: "Keep the structured report of the current analysis up to date in /io/<run-id>/report.json: every finding, decision (with its reason and history of changes), check, result and open doubt, recorded as it happens. Use from the start of an analysis to its end, and when resuming one. When the user says the analysis is done or to stop it, follow its closing steps."
---

# Run report

Each analysis keeps one structured report: `/io/<run-id>/report.json`. It is the memory of
the analysis. When the user comes back later, this report — nothing else — is what the
analysis is resumed from. Anything not written here is lost.

`new_run.py` creates it with every section empty. You fill it in, as you go.

## The rule

- **Update it as you go**, right after each step — not at the end from memory.
- **Review it often.** It must always match what you currently think and what the files in
  the run folder say. If you change your mind, the report changes too.
- **Never overwrite a decision silently.** Move the old version into its `history`, with why
  it was replaced. Revisions are part of the analysis, not noise to clean up.
- **Facts come from the files.** Numbers in the report must be read from `scan.json`,
  `check_log.jsonl` and the other script outputs, not recalled or estimated. Say which file.
- Never edit `run_id`, `dataset` or `created_utc`. Set `updated_utc` on every change.

## The sections

```json
{
  "status": "in_progress",
  "objective": {
    "task_family": "supervised",
    "task_type": "binary_classification",
    "outcome_column": "relapse",
    "source": "confirmed_by_human"
  },
  "findings": [
    { "finding": "Classes are imbalanced: relapse is 10.2% of rows",
      "evidence": "scan.json, target.class_shares" }
  ],
  "flagged_values": [
    { "column": "age", "rows": [12, 40], "values": [-3, -1],
      "verdict": "impossible", "reason": "an age cannot be negative",
      "user_answer": "drop them" }
  ],
  "decisions": [
    { "topic": "primary metric",
      "decision": "F1 on the positive class",
      "reason": "...",
      "history": [
        { "decision": "accuracy", "reason": "...",
          "replaced_because": "with 10% positives, always predicting 'no' scores 90%" }
      ] }
  ],
  "checks": [
    { "check": "check_design.py", "result": "pass on attempt 2",
      "details": "attempt 1 failed: accuracy_on_imbalanced" }
  ],
  "results": [
    { "model": "logistic regression", "metric": "f1", "value": 0.41, "notes": "..." }
  ],
  "open_doubts": [
    "Whether visit_date reflects collection order or entry order"
  ]
}
```

- `objective` — once the scope is settled. `source` is `provided` or `confirmed_by_human`.
- `findings` — what the data showed that matters later: imbalance, outliers, time order,
  missing values, suspicious columns. Each with its evidence.
- `flagged_values` — the values you stopped to judge (see `validation-design`), and only
  those: one entry per column and verdict. `rows` as the scan gives them, counting from 0,
  with `values` in the same order. `verdict` is yours: `plausible`, `impossible` or
  `unsure`. `user_answer` only when you asked the user about them.
- `decisions` — one entry per topic (scope, validation scheme, metric, model choice,
  transformation, …), with its reason and `history`.
- `checks` — every script check you ran and what it said, failures included.
- `results` — model results, added by later stages.
- `open_doubts` — what is still uncertain, one sentence each. Remove a doubt only when it
  is resolved, and record how in `findings` or `decisions`.
- `leakage` — `null` until `leakage-check` fills it: the moment of prediction, your verdict
  on each column examined, and the independent review (see that skill).

## Changing report.json

There are no `write` or `edit` tools. Change the report with a short Python script, in
**two separate exec calls**: the first writes it to `/tmp` with a shell heredoc, the second
runs it. A heredoc and `python3` in the same command is refused by OpenClaw.

```bash
cat > /tmp/update_report.py << 'EOF'
import json
from datetime import datetime, timezone
path = "/io/<run-id>/report.json"
report = json.load(open(path))
report["findings"].append({"finding": "...", "evidence": "scan.json, ..."})
report["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
json.dump(report, open(path, "w"), indent=2)
EOF
```

```bash
python3 /tmp/update_report.py
```

Never change the report with `sed` or by replacing text: on JSON that fails silently or
breaks the file. Load it, change the field, save it.

## After every update

```bash
find /workspace/skills -name render_report.py
python3 <path from above> --report /io/<run-id>/report.json
```

It checks the structure and writes `report.md` beside it. If it lists problems, fix the
JSON and run it again. Run it as **one plain command** like above — no `cd … &&`, no piping
into another `python3`; OpenClaw refuses such combined commands.

## When the analysis ends

When the user says the analysis is done, or to stop it, close the run — whichever they said:

1. Set `status`:
   - `"finished"` — the user said the analysis is done or finished
   - `"in_progress"` — the user only said to stop, pause, or leave it for now; or it is
     unclear which they meant. Do not ask.

   Update `updated_utc`, render once more.
2. Spawn the archivist with `sessions_spawn`, `agentId: "archivist"`, task
   `archive --run-id <run-id>`, and wait with `sessions_yield`.

Do not leave the run in `/io` for the next session to clear away. Once archived, it can be
resumed in a later session, from this report.

## When resuming

Read the whole report before saying or doing anything else. Continue from it: do not refit,
do not redo finished steps, and keep adding to the same report.

If its `status` is `"finished"`, set it back to `"in_progress"` and update `updated_utc`:
the analysis is open again. When it ends, close it as above.

## If the run folder has disappeared

If `/io/<run-id>/` is missing in the middle of a conversation, the run has been archived —
finished earlier, or put away when another analysis started. Do not recreate it, and do not
carry on from what you remember of this conversation. Ask the user, in the same format as
`scope-check` Step 0, nothing before the heading:

```markdown
### Previous analysis

This analysis has been archived: `<run-id>`.

1. **Resume it** — bring it back and continue where it stopped; nothing is refitted
2. **Start fresh** — a new, independent analysis

Reply with a number.
```

If the user chooses to resume, spawn the archivist with
`restore --run-id <run-id> --user-agreed` and wait with `sessions_yield`. **Never request a
restore unless the user said yes in this conversation.** Then follow "When resuming", and
fingerprint the dataset again as in `scope-check` Step 0 — it must equal `dataset.sha256` in
the report, or tell the user the data has changed and start fresh.
