# Mike Kim Notebook Checklist

Source:
- `resources/4th-place-gold-medal-solution-mike-kim.ipynb`

What looks portable to this repo:
- late-season form from the last two weeks of regular-season play
- same-season head-to-head Laplace-smoothed matchup priors
- away-performance summaries
- Mike's seeded-team-focused regular-season quality estimate

What does not transfer cleanly:
- `SVC`, `KNN`, `XGBoost`, and non-LightGBM model stacking
- leaf-index text calibration built from XGBoost trees
- submission-time filtering to only seeded teams plus `0.5` for all others as the primary solution

Acceptance rule for any candidate:
- Must lower mean validation Brier over the current accepted model.
- Must improve at least 4 of the 5 walk-forward folds: 2021, 2022, 2023, 2024, 2025.

Current benchmark to beat:
- `scripts/train_iteration_28_mike_filtered_quality.py`
- Mean Brier `0.170581`

Experiments to run now:

- [x] Add Mike-style late-season form, away-performance, and Laplace matchup priors to iteration 26.
Result: Rejected in iteration 27. Mean Brier `0.174070`; improved `1/5` folds versus iteration 26.
Goal: test whether `WinRatio14d`, away win rate, and current-season head-to-head priors improve the current bracket-aware margin-regression pipeline.

- [x] Add Mike's seeded-team-focused regular-season quality estimate to iteration 26.
Result: Accepted in iteration 28. Mean Brier `0.170581`; improved `5/5` folds versus iteration 26.
Goal: test whether his filtered same-season quality construction beats our broader quality attempts when paired with the current bracket-aware model.

- [x] Combine the portable Mike features on top of iteration 26.
Result: Rejected in iteration 29 versus the new benchmark from iteration 28. Mean Brier `0.170950`; improved `2/5` folds.
Goal: test whether the notebook's value comes from the interaction of short-term form, matchup priors, and filtered quality rather than any single feature family.

Ideas intentionally skipped for now:

- [ ] Do not port non-LightGBM auxiliary models from the notebook.
Reason: this repo is LightGBM-only.

- [ ] Do not port XGBoost leaf-text calibration directly.
Reason: the notebook's leaf-TF-IDF logistic stack depends on XGBoost and a different validation setup.

- [ ] Do not port the submission rule that sets all non-seeded matchups to `0.5` as the main model.
Reason: our evaluation workflow is model-first and covers the full Stage 2 matchup universe.

Execution order:
1. Add the short-horizon form and matchup-prior block to the current best model.
2. Test the filtered quality feature family separately.
3. Run the combined variant only if the single-family runs remain interpretable.
