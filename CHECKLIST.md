# Vilnius Notebook Checklist

Source:
- `resources/vilnius-ncaa.ipynb`

What looks portable to this repo:
- one-dimensional spline calibration from predicted margin to win probability
- the notebook's exact same-season Elo recipe: `base_elo=1000`, `k_factor=100`, `elo_width=400`, no location adjustment
- the notebook's filtered same-season quality fit on seeded teams plus teams that beat seeded teams, with non-relevant opponents collapsed into a bucket team
- the notebook's narrower selected-stat subset, which drops the offensive- and defensive-rebound averages from our broader pooled stat block

What does not transfer cleanly:
- `XGBoost`, notebook-specific hyperparameters, and direct reuse of the notebook training code
- pandas and statsmodels notebook plumbing as the implementation path
- visual EDA cells and tournament-only notebook assumptions that are not needed for the Stage 2 pipeline

Acceptance rule for any candidate:
- Must lower mean validation Brier over the current accepted model.
- Must improve at least 4 of the 5 walk-forward folds: 2021, 2022, 2023, 2024, 2025.

Current benchmark to beat:
- `scripts/train_iteration_28_mike_filtered_quality.py`
- Mean Brier `0.170581`

Experiments to run now:

- [x] Replace iteration 28's bracket-aware logistic calibration with a Vilnius-style nested OOF spline on predicted margin only.
Result: Rejected in iteration 30. Mean Brier `0.173795`; improved `2/5` folds versus iteration 28.
Goal: test whether the notebook's one-dimensional spline map outperforms the current bracket-aware logistic map once the regressor and feature stack are fixed.

- [x] Add the Vilnius Elo variant on top of iteration 28.
Result: Rejected in iteration 31. Mean Brier `0.170745`; improved `2/5` folds versus iteration 28.
Goal: test whether the notebook's much more aggressive same-season Elo update rule adds signal beyond the current bracket-aware margin-regression stack.

- [x] Replace Mike's filtered quality feature with a Vilnius-style filtered GLM-quality analogue.
Result: Accepted in iteration 32. Mean Brier `0.169282`; improved `4/5` folds versus iteration 28.
Goal: test whether the notebook's unregularized filtered quality fit works better than the accepted ridge-regularized Mike quality feature.

- [x] Prune the pooled stat block down to the Vilnius-selected subset on top of iteration 28.
Result: Rejected in iteration 33 versus the new benchmark from iteration 32. Mean Brier `0.170658`; improved `2/5` folds.
Goal: test whether the notebook's narrower current-season detailed-stat subset is cleaner than our broader selected-stat block once bracket features and filtered quality are already present.

Ideas intentionally skipped for now:

- [ ] Do not port the notebook's `XGBRegressor`.
Reason: this repo is LightGBM-only.

- [ ] Do not port the notebook's pandas or statsmodels workflow literally.
Reason: the project uses Polars-first feature engineering and we only need the transferable modeling ideas.

- [ ] Do not port the notebook's plotting and notebook-only diagnostics.
Reason: they are useful for exploration but they are not feature or model candidates.

Execution order:
1. Run the calibration swap first because it is the most distinct modeling change and isolates the spline idea cleanly.
2. Test the Vilnius Elo feature family on the current accepted model.
3. Test the Vilnius filtered-quality analogue against the accepted Mike-quality benchmark.
4. Test the Vilnius-selected stat subset last, since it is mostly a pruning experiment on the existing pooled feature table.

Current best after this checklist:
- `scripts/train_iteration_32_vilnius_filtered_quality.py`
- Mean Brier `0.169282`
