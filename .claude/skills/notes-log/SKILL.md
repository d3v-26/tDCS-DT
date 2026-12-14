---
name: notes-log
description: How to record tDCS-DT work - append dated sections to NOTES_training.md and rows to experiments/results.csv (the experiment registry). Use after any job finishes, after a user decision, after a bug is found, or whenever results or defaults change.
---

# Recording work

`NOTES_training.md` is the lab notebook. `experiments/results.csv` is the machine-readable registry. Both are tracked in git. Nothing counts as done until it is recorded.

## NOTES_training.md
- **Append** a new numbered section at the end (`## <N>. <Title> (<YYYY-MM-DD>)`, subsections `### <N>a.`). Never rewrite history. If an old claim is wrong, add a correction and put a short "→ see §N" pointer at the old place.
- Use absolute dates, never "yesterday".
- Each section has:
  - **What and why** (1–3 lines).
  - **Jobs**: SLURM job id, commit hash, exact command, GPU type and count, wall time.
  - **Results**: a table in the style of §10l (All/Old/Young × MAE/MSE/SSIM/ECE_eq2), with n and seeds.
  - **Decisions**: mark user decisions as `Decision (user, <date>)`.
  - **Files changed**.
- Plain, direct style. No marketing words. Numbers with 4–5 significant digits.

## experiments/results.csv
Create the file with this header if it does not exist:
```
date,exp_id,commit,job_id,seed,model_path,group,n,MAE,MSE,SSIM,MSCR,ECE_eq2,ECE_legacy,Accuracy,NegFrac,notes
```
- One row per (model, seed, group). Fill the values from the summary lines of test.py (`<group> (n=..) - MAE: ...`).
- Keep per-sample metrics in `experiments/<exp_id>/seed<k>_per_sample.csv` (columns `name,subject,montage,group,<metrics>`), parsed from the `Finished Running:` lines. These files drive the bootstrap statistics in `experiment-protocol`.
- Never edit old rows. Add a correcting row with a note.

## Experiment spec
Update the `Status:` line of `experiments/<NN>-<slug>.md`, and link the NOTES section from it.
