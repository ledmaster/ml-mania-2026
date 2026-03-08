# Notebook-Inspired Pooled Experiment Checklist

Source: `resources/first-place-final-solution-ncaa-2025.ipynb`

Acceptance rule for any candidate:
- Must lower mean validation Brier over the current accepted model.
- Must improve at least 4 of the 5 walk-forward folds: 2021, 2022, 2023, 2024, 2025.

Current benchmark to beat:
- `scripts/train_iteration_04_men_ensemble.py`
- Mean Brier `0.188035`

Notebook ideas to test now that pooled and mixed-model setups are allowed:
- [ ] Build a pooled men+women training table with a division indicator and shared feature schema.
Goal: reproduce the notebook's `men_women` setup in a leak-safe, submission-aligned pipeline.

- [ ] Train a pooled tree model on the notebook-style core features.
Goal: test whether sharing signal across men and women improves calibration or robustness versus separate division models.

- [ ] Add prior-season seed and seed-difference proxies within the pooled pipeline.
Goal: preserve the notebook's seed structure using only information available before each target season.

- [ ] Add pooled prior-season selected stat averages inspired by the notebook's box-score feature subset.
Goal: test whether the notebook's small selected-stat block works better when the model is trained jointly across divisions.

- [ ] Add pooled prior-season Elo features with division indicator interaction available to the model.
Goal: retest Elo inside the pooled setup instead of the old separate-division LightGBM framing.

- [ ] Add pooled prior-season team-quality features.
Goal: retest the notebook's `team_quality` idea in the modeling setup it was closer to originally.

- [ ] Compare pooled LightGBM variants on the shared feature table.
Goal: run multiple pooled LightGBM configurations on the same dataset instead of assuming the current separate-division LightGBM setup remains best.

- [ ] Test notebook-style regression-on-margin versus direct win-probability classification.
Goal: compare predicting margin first, then calibrating to win probability, against direct binary models.

- [ ] Fit a learned probability map on pooled out-of-fold predictions.
Goal: retest the notebook's learned prediction-to-probability mapping in the pooled setting where it may matter more.

- [ ] Evaluate pooled single-model versus pooled LightGBM ensemble variants.
Goal: compare one pooled LightGBM model, one pooled calibrated LightGBM model, and small pooled LightGBM blends.

Ideas still disallowed or out of scope:
- [ ] Do not use current-season tournament seeds for 2026 Stage 2 predictions.
- [ ] Do not use manual overrides or expert-edited matchup predictions.
- [ ] Do not use validation leakage from same-season post-tournament information.

Execution order:
1. Build the pooled feature table and pooled validation pipeline.
2. Reproduce the notebook's core pooled baseline as closely as possible with prior-season-safe features.
3. Add selected stat, Elo, and team-quality features one family at a time.
4. Compare pooled LightGBM variants on the same folds.
5. Test margin-regression plus learned calibration.
6. Blend only the models that independently earn inclusion.
