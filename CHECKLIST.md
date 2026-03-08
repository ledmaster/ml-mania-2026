# Notebook-Inspired Pooled Experiment Checklist

Source: `resources/first-place-final-solution-ncaa-2025.ipynb`

Acceptance rule for any candidate:
- Must lower mean validation Brier over the current accepted model.
- Must improve at least 4 of the 5 walk-forward folds: 2021, 2022, 2023, 2024, 2025.

Current benchmark to beat:
- `scripts/train_iteration_21_pooled_selection_sunday_margin_regression.py`
- Mean Brier `0.180056`

Current execution status:
- [x] Measured: pooled Selection Sunday LightGBM baseline with current-season selected regular-season features and current-season seeds for historical folds.
Result: Rejected. Mean Brier `0.196802`; improved `2/5` folds.
- [x] Measured: pooled Selection Sunday LightGBM with current-season Massey features on top of the pooled baseline.
Result: Rejected. Mean Brier `0.197086`; improved `2/5` folds.
- [x] Measured: pooled Selection Sunday LightGBM with current-season Elo end ratings on top of the pooled baseline.
Result: Rejected. Mean Brier `0.194569`; improved `2/5` folds.
- [x] Measured: pooled Selection Sunday LightGBM with current-season team-quality on top of the pooled baseline.
Result: Rejected. Mean Brier `0.192945`; improved `2/5` folds.
- [x] Measured: smoother pooled LightGBM on the shared pooled baseline feature table.
Result: Rejected under the project acceptance rule. Mean Brier `0.181490`; improved `2/5` folds.
- [x] Measured: pooled margin-regression with a learned probability map from predicted margin.
Result: Accepted. Mean Brier `0.180056`; improved `4/5` folds and becomes the new current best model.
- [x] Measured: nested OOF isotonic calibration on the smoother pooled classifier.
Result: Rejected versus the new current best. Mean Brier `0.183863`; improved `1/5` folds.
- [x] Measured: pooled smooth LightGBM blend across baseline and team-quality feature views.
Result: Rejected versus the new current best. Mean Brier `0.179937`; improved `2/5` folds.
- [x] Checklist complete.

Notebook ideas to test now that pooled LightGBM setups are allowed:
- [x] Build a pooled men+women training table with a division indicator and shared feature schema.
Result: Implemented in `scripts/train_iteration_16_pooled_selection_sunday_baseline.py`.
Goal: reproduce the notebook's `men_women` setup in a leak-safe, submission-aligned pipeline using Selection Sunday cutoff data.

- [x] Train a pooled tree model on the notebook-style core features.
Result: Rejected in iteration 16. Mean Brier `0.196802`; improved `2/5` folds.
Goal: test whether sharing signal across men and women improves calibration or robustness versus separate division models.

- [x] Add current-season tournament seeds and seed-difference features within the pooled pipeline.
Result: Included in iteration 16 for historical folds.
Goal: preserve the notebook's seed structure using the final Kaggle pre-tournament refresh for each validation season and for 2026.

- [x] Add current-season Massey features using the best available Selection Sunday or submission-week `DayNum=132` snapshot.
Result: Rejected in iteration 17. Mean Brier `0.197086`; improved `2/5` folds.
Goal: test whether late-week Massey completions add value beyond the Selection Sunday refresh without breaking the stage-specific information cutoff.

- [x] Add pooled selected stat averages inspired by the notebook's box-score feature subset.
Result: Included in iteration 16 for current-season regular-season features.
Goal: test whether the notebook's small selected-stat block works better when the model is trained jointly across divisions under the Selection Sunday cutoff.

- [x] Add pooled Elo features with division indicator interaction available to the model.
Result: Rejected in iteration 18. Mean Brier `0.194569`; improved `2/5` folds.
Goal: retest Elo inside the pooled setup instead of the old separate-division LightGBM framing.

- [x] Add pooled team-quality features.
Result: Rejected in iteration 19. Mean Brier `0.192945`; improved `2/5` folds.
Goal: retest the notebook's `team_quality` idea in the modeling setup it was closer to originally.

- [x] Compare pooled LightGBM variants on the shared feature table.
Result: One smoother pooled LightGBM variant was measured in iteration 20 and rejected by the 4-of-5-fold rule despite a much lower mean Brier of `0.181490`.
Goal: run multiple pooled LightGBM configurations on the same dataset instead of assuming the current separate-division LightGBM setup remains best.

- [x] Test notebook-style regression-on-margin versus direct win-probability classification.
Result: Accepted in iteration 21. Mean Brier `0.180056`; improved `4/5` folds versus the previous accepted benchmark.
Goal: compare predicting margin first, then calibrating to win probability, against direct binary models.

- [x] Fit a learned probability map on pooled out-of-fold predictions.
Result: Rejected in iteration 22. Mean Brier `0.183863`; improved `1/5` folds versus iteration 21.
Goal: retest the notebook's learned prediction-to-probability mapping in the pooled setting where it may matter more.

- [x] Evaluate pooled single-model versus pooled LightGBM ensemble variants.
Result: Rejected in iteration 23. Mean Brier `0.179937`; improved `2/5` folds versus iteration 21.
Goal: compare one pooled LightGBM model, one pooled calibrated LightGBM model, and small pooled LightGBM blends.

Ideas still disallowed or out of scope:
- [ ] Do not use manual overrides or expert-edited matchup predictions.
- [ ] Do not use validation leakage from information that would not have been available by Selection Sunday for that season.
- [ ] Do not spend meaningful optimization effort on play-in games, since they do not affect official scoring.

Execution order:
1. Build the pooled feature table and pooled validation pipeline.
2. Reproduce the notebook's core pooled baseline as closely as possible with Selection Sunday-safe features.
3. Add current-season seed, selected stat, Elo, team-quality, and Massey features one family at a time.
4. Compare pooled LightGBM variants on the same folds.
5. Test margin-regression plus learned calibration.
6. Rerun the best current-season feature set with any late-week `DayNum=132` Massey refresh that arrives before deadline.
7. Keep iteration 21 as the active benchmark unless a later candidate beats it under the same 4-of-5-fold rule.
