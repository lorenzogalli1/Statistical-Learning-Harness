---
name: "leakage-review"
description: "Leakage reviewer only, task `review`: judge every column of a dataset, and the analyst's own features, for leakage blind and seal the verdict (part 1), then wait for the analyst's verdicts, handed over afterwards, and compare (part 2), in one session."
---

# Leakage review

Find the two scripts once:

```bash
find /workspace/skills -name screen_leakage.py
find /workspace/skills -name review_tool.py
```

Run every command as **one plain command** (`python3 <script> <arguments>`): no `cd … &&`,
no pipes into `python3`. Write a file with a heredoc in one exec call, run the tool in the
next.

The task `review` is part 1 and then part 2, in this one session, without replying in
between.

## Part 1 — your blind verdict

1. `python3 <review_tool.py> init --run-id <R>`
2. `python3 <review_tool.py> features --run-id <R> --wait 600` — the analyst's own features
   (new columns built from the data: name, the columns each is built from, the analyst's
   reason), put in `/review/<R>/` by the archivist; usually there at once. If it still
   reports nothing, run it once more; if that fails too, reply with its JSON.
3. The screen, on every row of the file, with those features:
   ```bash
   python3 <screen_leakage.py> --data /data/<file> --outcome <outcome> --task <task> --time-column <only if given> --features-dir /review/<R> --out /review/<R>/screen.json
   ```
   Per column: `strength` (how well the column alone predicts the outcome, out of fold:
   0 none, 1 as good as the outcome), `pure_value_share` (rows with a frequent value seen
   with one class only), `non_overlap_share` (two classes: rows outside the range both
   classes share), `missing` (the outcome where the column is empty and filled),
   `later_than_time_share` (dates after the time column). Numbers point; they do not decide.
4. Look at the data itself as you need: the column names, a few rows, the values a column
   takes, how it relates to the outcome (small `python3` scripts on `/data/<file>`).
5. Decide the **moment of prediction** you assume — the time and the outcome's meaning
   usually tell (e.g. "at discharge, for readmission within 30 days").
6. Judge **every column** the screen lists, the features included (`"feature": true`; read
   `/review/<R>/features.py` to see how each is built: a feature is available only if every
   column it is built from is, and nothing in how it is built is known later): `available` (known at that moment),
   `not_available` (known only later, or the outcome in disguise), `unsure` (depends on how
   the data was collected — say what would settle it). A strong column can be a real
   predictor; a weak one can still be recorded after the event. Give a reason for each.
7. Write `/review/<R>/verdict.draft.json`:
   ```json
   {
     "moment_of_prediction": "<when, and why you assume it>",
     "columns": [
       { "column": "<name>", "verdict": "available", "reason": "<why>" }
     ]
   }
   ```
8. `python3 <review_tool.py> submit-verdict --run-id <R>` — fix any problem it lists and run
   it again. Once it says `"verdict_saved": true`, go straight on to part 2: no reply.

## Part 2 — the comparison

1. `python3 <review_tool.py> line-up --run-id <R> --wait 600` — it waits until the analyst's
   verdicts have been handed over (usually seconds), then lists every column with your
   verdict and the analyst's, and its group: `both_flag`, `only_reviewer`, `only_staty`,
   `neither`, `not_examined_by_staty` (flag = `not_available` or `unsure`). If it still
   reports that nothing was handed over, run the same command once more; if that fails
   too, reply with its JSON.
2. For every `only_reviewer` and `only_staty` column, weigh both reasons against the data and
   the screen, and say which view is more convincing and why. You may also comment on a
   `both_flag` column. If the analyst's reason convinces you, say so: the point is the right
   answer, not your own.
3. Write `/review/<R>/review.draft.json`:
   ```json
   {
     "summary": "<one or two sentences: how far the two agree, and what matters>",
     "assessments": [
       { "column": "<name>", "assessment": "<which view is more convincing, and why>" }
     ]
   }
   ```
4. `python3 <review_tool.py> submit-review --run-id <R>` — fix any problem it lists and run
   it again. Reply with the JSON it prints, exactly.
