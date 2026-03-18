# Vibe-coded March Machine Learning Mania 2026 Solution

I saw [Dimitris Papailiopoulos ](https://github.com/anadim/AdderBoard/) experiments about running an autonomous research loop to find the smallest Transformer that could learn to add two 10-digit numbers and decided to try creating a semi-autonomous ("vibe-coded") solution to a machine learning competition.

I wanted a competition that had a small dataset, that I could allow the model to iterate on locally on my computer when I was not using it. March Machine Learning Mania seemed like the perfect candidate.

The only downside is that the final results are very luck-driven, so a bad solution doesn't necessarily mean the LLM was terrible, and a good solution might also be due to some lucky guesses on upsets.

This repository contains my script-driven research pipeline for Kaggle's March Machine Learning Mania 2026 Stage 2 competition. The public version is centered on the reproducible LightGBM-only base submission pipeline, while [JOURNAL.md](JOURNAL.md) keeps the full experiment log and [CHECKLIST.md](CHECKLIST.md) tracks the exhaustive feature-family sweep.

## Overview

- Competition scope: March Machine Learning Mania 2026, Stage 2 only.
- Modeling rule: LightGBM only, including all accepted component models and blends.
- Prediction target: `Pred = P(lower TeamID wins)` for every same-division 2026 matchup in `data/SampleSubmissionStage2.csv`.
- Validation rule: 5-fold walk-forward by season on the official Stage 2 scoring surface, excluding First Four rows.
- Repo shape: research scripts plus saved artifacts, not a packaged library.

## Results

| Snapshot | Meaning | Mean Brier | Artifact |
| --- | --- | ---: | --- |
| Pre-refresh accepted benchmark | Best accepted historical benchmark from the feature sweep | 0.159473 | [`artifacts/iteration_116_pending_feature_family_sweep/full_run/current_season_block_rate_features/validation_summary.json`](artifacts/iteration_116_pending_feature_family_sweep/full_run/current_season_block_rate_features/validation_summary.json) |
| Refreshed current snapshot | Reproduced benchmark used for the archived base submission | 0.159773 | [`artifacts/final_stage2_current_snapshot_block_rate/validation_summary.json`](artifacts/final_stage2_current_snapshot_block_rate/validation_summary.json) |
| Archived base submission | Rebuilt 2026 Stage 2 submission on the refreshed data snapshot | n/a | [`submissions/2026_stage2_current_snapshot_block_rate.csv`](submissions/2026_stage2_current_snapshot_block_rate.csv) |

Pre-refresh fold scores: `2021=0.178115`, `2022=0.185049`, `2023=0.170476`, `2024=0.141028`, `2025=0.122699`.

Refreshed-snapshot fold scores: `2021=0.178380`, `2022=0.185079`, `2023=0.171144`, `2024=0.142189`, `2025=0.122073`.

These two validation numbers come from different local data snapshots after the Kaggle files were refreshed, so they should not be compared as if they were produced on identical inputs.

## Final Model

The final base pipeline is not a single LightGBM model. It is a routed blend of multiple accepted LightGBM margin-model families built on bracket-aware Selection Sunday features.

At a high level, the stack does the following:

- builds pooled matchup tables with seeds, matchup geometry, same-season team stats, and tournament-focused quality views
- trains multiple complementary LightGBM margin models from earlier accepted branches
- converts raw margins into two calibrated probability views using nested out-of-fold calibration
- routes those calibrated probabilities through separate men and women gap tables
- carries the accepted current-season block-rate feature family into the final benchmark and submission path

The current-season block-rate upgrade adds block-rate split views rather than replacing the earlier stack. The accepted block-rate family contributes overall, late-season, neutral-site, and home-road-gap block-rate signals on top of the already accepted routed benchmark.

## Validation Protocol

- Validation folds are the latest 5 completed seasons: `2021-2025`.
- Each fold trains only on prior seasons.
- Historical feature construction respects a Selection Sunday style information cutoff.
- Official evaluation excludes actual First Four rows to match the competition scoring surface.
- A candidate is accepted only if it lowers mean Brier and improves at least 4 of the 5 folds.
- Final submission generation first reproduces the saved refreshed-data benchmark exactly and aborts if the numbers do not match.

## Reproduce The Base Submission

This repo does not currently include a pinned environment file, package config, or Makefile. Reproduction is therefore script-first and assumes you install the required Python dependencies yourself.

Place the Kaggle CSV files under `data/`, then run from the repository root:

```bash
python scripts/generate_final_stage2_current_snapshot_block_rate_submission.py
```

That script:

- validates the 2026 snapshot facts before predicting
- reproduces the refreshed-data benchmark recorded in [`artifacts/iteration_120_iteration_116_block_rate_nested_men_upset_band_rule_search/validation_summary.json`](artifacts/iteration_120_iteration_116_block_rate_nested_men_upset_band_rule_search/validation_summary.json)
- writes the base submission to [`submissions/2026_stage2_current_snapshot_block_rate.csv`](submissions/2026_stage2_current_snapshot_block_rate.csv)
- writes an exact reproduction check to [`artifacts/final_stage2_current_snapshot_block_rate/validation_summary.json`](artifacts/final_stage2_current_snapshot_block_rate/validation_summary.json)
- writes snapshot facts and feature manifests to [`artifacts/final_stage2_current_snapshot_block_rate/submission_manifest.json`](artifacts/final_stage2_current_snapshot_block_rate/submission_manifest.json)

## Repository Guide

- [JOURNAL.md](JOURNAL.md): full experiment log, including every accepted and rejected run.
- [scripts/generate_final_stage2_current_snapshot_block_rate_submission.py](scripts/generate_final_stage2_current_snapshot_block_rate_submission.py): canonical public entrypoint for rebuilding the archived base submission.
- [scripts/official_current_block_rate_benchmark.py](scripts/official_current_block_rate_benchmark.py): benchmark utilities, cached fold inputs, and the final men/women router used by the base submission path.
- [scripts/official_feature_family_driver.py](scripts/official_feature_family_driver.py): shared framework for official feature-family evaluation, benchmark state, and acceptance rules.
- [scripts/train_iteration_116_pending_feature_family_sweep.py](scripts/train_iteration_116_pending_feature_family_sweep.py): feature-family sweep that accepted the current-season block-rate upgrade.
- [scripts/train_iteration_111_iteration_110_official_joint_men_post_threshold_women_tail_blend.py](scripts/train_iteration_111_iteration_110_official_joint_men_post_threshold_women_tail_blend.py): fixed official router configuration that the later block-rate benchmark builds on.
- [scripts/official_feature_family_current_season.py](scripts/official_feature_family_current_season.py): current-season team-feature construction, including the block-rate signals used in the accepted family.

## Submission-Time Overlays

The repo also archives Polymarket-based submission-time experiments. These are not part of the validated benchmark above.

- [POLY-ODDS-BLEND.md](POLY-ODDS-BLEND.md): notes for a conservative direct-game market blend policy.
- [scripts/analyze_polymarket_title_bias.py](scripts/analyze_polymarket_title_bias.py): computes team-level title-futures bias from Polymarket's 2026 men's title market.
- [scripts/generate_conservative_polymarket_title_overlay_submission.py](scripts/generate_conservative_polymarket_title_overlay_submission.py): applies a tightly capped title-futures overlay on top of an existing submission.
- [`submissions/2026_stage2_current_snapshot_block_rate_polymarket_quintile_blend_title_conservative_2026-03-17.csv`](submissions/2026_stage2_current_snapshot_block_rate_polymarket_quintile_blend_title_conservative_2026-03-17.csv): archived title-futures overlay variant.

Important caveats:

- The Polymarket overlays were not validated under the repo's 5-fold walk-forward acceptance rule.
- The archived direct-game Polymarket submission file [`submissions/2026_stage2_current_snapshot_block_rate_polymarket_quintile_blend_2026-03-17.csv`](submissions/2026_stage2_current_snapshot_block_rate_polymarket_quintile_blend_2026-03-17.csv) is present, but this repo snapshot does not include the full code path that produced that direct-game blend.

## Research Lineage

The short version of the search history is:

1. Move from preseason-only baselines to Selection Sunday-safe, bracket-aware pooled matchup models.
2. Add same-season filtered-quality views inspired by prior winning notebook ideas, especially the Vilnius filtered-quality branch.
3. Switch to division-specific margin models and conservative blended margin views to capture complementary men and women behavior.
4. Freeze an official-score router that excludes First Four rows and mixes calibrated probability views differently for men and women.
5. Run an exhaustive pending-feature-family sweep and accept the current-season block-rate family as the last meaningful feature upgrade.
6. Rebuild the final base submission on the refreshed local data snapshot and verify that the saved refreshed-data benchmark reproduces exactly before writing the submission.

For the full trail, start with [JOURNAL.md](JOURNAL.md).

## Limits

- This README does not claim a final leaderboard position or placement.
- The public base pipeline is reproducible from the current repo; some archived submission variants are not.
- The direct-game and title-futures Polymarket overlays are archival submission-time experiments, not validated model improvements.
- There is no pinned environment definition in the current repo snapshot, so exact package versions are not yet documented here.
