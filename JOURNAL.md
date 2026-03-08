# JOURNAL.md

## Purpose

- Track meaningful experiments for March Machine Learning Mania 2026.
- Keep a lightweight record of what was tried, how it scored on the mandatory 5-fold walk-forward validation, and what to do next.
- Append entries rather than rewriting history.

## Entry Template

### YYYY-MM-DD HH:MM UTC - Short Experiment Name

- Hypothesis:
- Data window:
- Validation folds:
- Feature set:
- LightGBM config:
- Mean Brier:
- Fold scores:
- Artifacts:
- Notes:
- Next step:

## Entries

### 2026-03-07 23:41 UTC - Prior-Season Compact Baseline

- Hypothesis: A pre-season LightGBM baseline built from prior-season compact results, prior tournament outcomes, prior seeds, conference strength, and rolling team history should produce a usable first Stage 2 submission without current-season leakage.
- Data window: Men 1985-2025 inputs with 1986-2025 feature seasons, women 1998-2025 inputs with 1999-2025 feature seasons, 2026 submission target from `data/SampleSubmissionStage2.csv`.
- Validation folds: 2021, 2022, 2023, 2024, 2025.
- Feature set: Separate men and women models using prior-season regular-season compact aggregates, opponent-strength aggregates, conference-strength aggregates, prior NCAA tournament wins/appearance/margin, prior seed features, rolling 3-season team summaries, and men-only prior-season Massey summary features.
- LightGBM config: `objective=binary`, `learning_rate=0.03`, `n_estimators=400`, `num_leaves=31`, `min_child_samples=20`, `subsample=0.9`, `subsample_freq=1`, `colsample_bytree=0.9`, `reg_lambda=1.0`, `random_state=7`.
- Mean Brier: 0.197565.
- Fold scores: 2021=0.189475, 2022=0.210162, 2023=0.232854, 2024=0.174545, 2025=0.180786.
- Artifacts: `artifacts/first_lightgbm_baseline/submission.csv`, `artifacts/first_lightgbm_baseline/validation_summary.json`, `artifacts/first_lightgbm_baseline/men_lightgbm.joblib`, `artifacts/first_lightgbm_baseline/women_lightgbm.joblib`.
- Notes: Submission row count matches Stage 2 sample row count at 132133 with no null predictions or duplicate IDs. Men underperformed women in every validation fold, with 2023 men the weakest fold. `uvx ruff check` passed. `uvx ty check` reported Polars/LightGBM typing issues that did not block execution.
- Next step: Improve the men model first with stronger prior-season team-strength features, especially ratings derived from prior full-season game history and better conference or schedule-strength signals.

### 2026-03-07 23:56 UTC - Prior-Season Last-10 Momentum

- Hypothesis: Adding prior-season late-season momentum from each team’s last 10 regular-season games should improve tournament prediction quality, especially for men.
- Data window: Same as baseline, with prior-season last-10 regular-season aggregates added before shifting to the next feature season.
- Validation folds: 2021, 2022, 2023, 2024, 2025.
- Feature set: Baseline features plus `prev_last10_win_pct`, `prev_last10_margin`, and `prev_last10_games`, with matchup deltas derived from those team-level features.
- LightGBM config: `objective=binary`, `learning_rate=0.03`, `n_estimators=400`, `num_leaves=31`, `min_child_samples=20`, `subsample=0.9`, `subsample_freq=1`, `colsample_bytree=0.9`, `reg_lambda=1.0`, `random_state=7`.
- Mean Brier: 0.196799.
- Fold scores: 2021=0.191195, 2022=0.207599, 2023=0.229680, 2024=0.175106, 2025=0.180413.
- Artifacts: `artifacts/iteration_01_prior_last10/submission.csv`, `artifacts/iteration_01_prior_last10/validation_summary.json`, `artifacts/iteration_01_prior_last10/men_lightgbm.joblib`, `artifacts/iteration_01_prior_last10/women_lightgbm.joblib`.
- Notes: Candidate beat the baseline average Brier, but it improved only 3 of 5 folds: 2022, 2023, and 2025. It regressed on 2021 and 2024, so it fails the robustness rule and is rejected as not improved. Submission format checks passed and `uvx ruff check` passed.
- Next step: Try a strength feature that is less season-phase specific and more stable across years, such as prior-season Elo-style ratings or better prior-season schedule-strength summaries.

### 2026-03-08 00:15 UTC - Prior-Season Elo Features

- Hypothesis: Prior-season regular-season Elo summaries should provide a more stable team-strength signal than raw aggregate margins and improve fold robustness.
- Data window: Same as baseline, with prior-season Elo features derived from previous regular-season compact results only.
- Validation folds: 2021, 2022, 2023, 2024, 2025.
- Feature set: Baseline features plus `prev_elo_end`, `prev_elo_max`, `prev_elo_min`, `prev_elo_range`, and `rolling_3_elo_end`.
- LightGBM config: `objective=binary`, `learning_rate=0.03`, `n_estimators=400`, `num_leaves=31`, `min_child_samples=20`, `subsample=0.9`, `subsample_freq=1`, `colsample_bytree=0.9`, `reg_lambda=1.0`, `random_state=7`.
- Mean Brier: 0.198873.
- Fold scores: 2021=0.194543, 2022=0.212224, 2023=0.241834, 2024=0.178335, 2025=0.167427.
- Artifacts: `artifacts/iteration_02_prior_elo/submission.csv`, `artifacts/iteration_02_prior_elo/validation_summary.json`, `artifacts/iteration_02_prior_elo/men_lightgbm.joblib`, `artifacts/iteration_02_prior_elo/women_lightgbm.joblib`.
- Notes: Candidate regressed on 4 of 5 folds and only improved 2025, so it is clearly rejected. `uvx ruff check` passed.
- Next step: Try a lighter-weight composition change rather than another broad feature family.

### 2026-03-08 00:22 UTC - Baseline Probability Shrink

- Hypothesis: The baseline LightGBM outputs are too extreme for Brier score, so shrinking probabilities toward `0.5` by division should improve calibration and produce a more robust validation profile.
- Data window: Same as the baseline. No feature changes.
- Validation folds: 2021, 2022, 2023, 2024, 2025.
- Feature set: Same as the baseline.
- LightGBM config: `objective=binary`, `learning_rate=0.03`, `n_estimators=400`, `num_leaves=31`, `min_child_samples=20`, `subsample=0.9`, `subsample_freq=1`, `colsample_bytree=0.9`, `reg_lambda=1.0`, `random_state=7`.
- Mean Brier: 0.189316.
- Fold scores: 2021=0.183365, 2022=0.197698, 2023=0.213655, 2024=0.174349, 2025=0.177515.
- Artifacts: `artifacts/iteration_03_probability_shrink/submission.csv`, `artifacts/iteration_03_probability_shrink/validation_summary.json`, `artifacts/iteration_03_probability_shrink/men_lightgbm.joblib`, `artifacts/iteration_03_probability_shrink/women_lightgbm.joblib`.
- Notes: Applied division-specific shrink factors of `0.70` for men and `0.80` for women. This candidate improves the mean Brier and all 5 folds versus the baseline, so it is accepted as the new current best model. Submission format checks passed and `uvx ruff check` passed.
- Next step: Build future feature iterations on top of this calibrated baseline rather than the original unshrunk predictions.

### 2026-03-08 01:06 UTC - Men Two-Model Ensemble With Calibrated Shrink

- Hypothesis: Men can benefit from blending the accepted baseline LightGBM with a smoother LightGBM variant, while keeping the accepted women model fixed.
- Data window: Same as the accepted probability-shrink model. No feature changes.
- Validation folds: 2021, 2022, 2023, 2024, 2025.
- Feature set: Same as the baseline.
- LightGBM config: Women keep the baseline LightGBM config. Men use a weighted two-model ensemble:
  `baseline`: `objective=binary`, `learning_rate=0.03`, `n_estimators=400`, `num_leaves=31`, `min_child_samples=20`, `subsample=0.9`, `subsample_freq=1`, `colsample_bytree=0.9`, `reg_lambda=1.0`, `random_state=7`
  `smooth`: `objective=binary`, `learning_rate=0.03`, `n_estimators=400`, `num_leaves=31`, `min_child_samples=100`, `subsample=0.9`, `subsample_freq=1`, `colsample_bytree=0.9`, `reg_lambda=5.0`, `random_state=7`
- Mean Brier: 0.188035.
- Fold scores: 2021=0.182922, 2022=0.196307, 2023=0.210755, 2024=0.174183, 2025=0.176009.
- Artifacts: `artifacts/iteration_04_men_ensemble/submission.csv`, `artifacts/iteration_04_men_ensemble/validation_summary.json`, `artifacts/iteration_04_men_ensemble/men_lightgbm.joblib`, `artifacts/iteration_04_men_ensemble/women_lightgbm.joblib`.
- Notes: Men ensemble weights are `0.30` baseline and `0.70` smooth, followed by probability shrink `0.80` for men; women stay at shrink `0.80`. This candidate improves the mean Brier and all 5 folds over the prior accepted model, so it is accepted as the new current best. Submission format checks passed and `uvx ruff check` passed.
- Next step: Search for a women-side ensemble or a similarly stable composition change on top of this new best model.
