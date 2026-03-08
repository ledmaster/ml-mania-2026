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
