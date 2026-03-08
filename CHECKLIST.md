# Notebook-Inspired Experiment Checklist

Source: `resources/first-place-final-solution-ncaa-2025.ipynb`

Acceptance rule for any candidate:
- Must lower mean validation Brier over the current accepted model.
- Must improve at least 4 of the 5 walk-forward folds: 2021, 2022, 2023, 2024, 2025.

Portable ideas from the notebook:
- [x] Add prior-season `team_quality` features built from regular-season game results only, shifted into the next season.
Result: Rejected. Mean Brier `0.191474`; improved `0/5` folds versus the current accepted model.
- [x] Test a small prior-season detailed-stat subset inspired by the notebook's selected box-score features instead of a broad detailed-stat block.
Result: Rejected. Mean Brier `0.189105`; improved `2/5` folds.
- [x] Replace fixed probability shrink with learned fold-safe calibration from model score to win probability.
Result: Rejected. Mean Brier `0.189099`; improved `2/5` folds.
- [x] Try richer men-only Massey summary features that mirror the notebook's stronger latent-strength signals without using external data.
Result: Rejected. Mean Brier `0.189306`; improved `2/5` folds.

Ideas from the notebook that are not portable to this repo's rules:
- Same-season regular-season averages for a tournament in that same season.
- Current-season tournament seeds or seed differences for 2026 Stage 2 predictions.
- Mixed men and women training via a shared `men_women` flag.
- Manual prediction overrides or expert-driven matchup edits.

Current takeaway:
- The notebook's winning ingredients did not transfer cleanly into this repo's preseason-only LightGBM setup.
- The accepted current best remains `scripts/train_iteration_04_men_ensemble.py`.
