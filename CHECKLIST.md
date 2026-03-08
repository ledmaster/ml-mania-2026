# Previous-Winner Translation Checklist

Sources:
- `resources/ncaa2025-3th-place-solution.ipynb`
- `resources/goto-conversion-winning-solution.ipynb`
- `resources/updated-goto-conversion-winning-solution.ipynb`

What these notebooks actually add:
- The GOTO notebook is an external-prior solution. It converts tournament progression probabilities into head-to-head win probabilities with a favourite-longshot correction.
- The third-place notebook is mostly a thin layer on top of GOTO. Its main extra idea is bracket-aware round logic plus manual medal-risk overrides.
- The portable ideas for our LightGBM pipeline are therefore:
  - bracket-geometry features from seeds and slots
  - tournament-eligibility flags for Stage 2 rows
  - external progression priors as features or blend ingredients
  - favourite-longshot style probability correction through a learned mapping

Acceptance rule for any candidate:
- Must lower mean validation Brier over the current accepted model.
- Must improve at least 4 of the 5 walk-forward folds: 2021, 2022, 2023, 2024, 2025.

Current benchmark to beat:
- `scripts/train_iteration_26_pooled_selection_sunday_bracket_calibration.py`
- Mean Brier `0.173684`

Current local constraint:
- The repo does not currently contain local `538` forecast files or GOTO probability matrices.
- So bracket-feature ideas can be run now.
- External-prior ideas are valid, but blocked until we add the source data locally.
- Historical validation rows are tournament games only, so tournament-eligibility flags are constant in fold evaluation and cannot be measured as a standalone improvement.

## Run Now With Local Data

- [x] Add bracket-path features from current-season tournament seeds.
Result: Accepted in iteration 24. Mean Brier `0.179351`; improved `4/5` folds versus iteration 21.
Goal: translate the `get_roundOfMatch` logic into LightGBM features such as `possible_round`, `same_region_flag`, `final_four_pair_flag`, `title_game_pair_flag`, `first_four_pair_flag`, and `seed_slot_distance`.

- [x] Add seed decomposition features instead of only numeric seed.
Result: Included in iteration 24 with `seed_region`, `seed_number`, `shared_seed_line_flag`, opening-slot structure, and play-in flags.
Goal: use `Seed` string structure directly via `seed_region`, `seed_number`, `shared_seed_line_flag`, `same_seed_number_flag`, and `play_in_seed_flag`.

- [x] Add Stage 2 tournament-eligibility flags for all matchup rows.
Result: Not separately testable under the current tournament-only validation, because historical labeled rows all have both teams seeded. Keep this for future submission-building work rather than validation-driven model selection.
Goal: port the third-place notebook's `get_tourneyFlag` concept into features like `both_seeded_flag`, `exactly_one_seeded_flag`, `neither_seeded_flag`, and `possible_tourney_round`.

- [x] Add seed-path interaction features on top of iteration 21.
Result: Rejected in iteration 25. Mean Brier `0.179691`; improved `2/5` folds versus iteration 24.
Goal: let the current accepted margin-regression model condition on bracket structure using interactions such as `possible_round x seed_diff`, `same_region_flag x seed_diff`, and `possible_round x predicted_margin`.

- [x] Add a seeded-only calibration layer and compare it with global calibration.
Result: Accepted in iteration 26 as a bracket-aware calibration layer. Mean Brier `0.173684`; improved `4/5` folds versus iteration 24.
Goal: the GOTO and third-place notebooks are purely tournament-structured; test whether seeded matchups need a different learned probability map than the full Stage 2 universe.

- [x] Add play-in-aware seed features without optimizing play-ins directly.
Result: Included in iteration 24 with low/high/either/both play-in flags and shared-seed-line structure.
Goal: capture whether a seeded team is a shared play-in seed or a stable single seed while preserving the rule that play-ins are not worth direct optimization effort.

- [x] Compare a bracket-aware variant of iteration 21 against the current benchmark.
Result: Iteration 24 answered yes. Bracket structure alone improved `4/5` folds versus iteration 21, and iteration 26 improved further with bracket-aware calibration.
Goal: answer whether the missing signal from these notebooks is mainly bracket structure rather than raw team strength.

## Blocked Until External Priors Are Added Locally

- [ ] Add historical 538 or GOTO-style tournament progression probabilities as team-level same-season features.
Goal: bring in `rd2_win`, `rd3_win`, `rd4_win`, `rd5_win`, `rd6_win`, and title probabilities as model inputs once the historical files exist locally.

- [ ] Derive round-conditional head-to-head probabilities from progression priors.
Goal: reproduce the GOTO notebook's core transformation:
  conditional round win rates from progression tables, then convert them into matchup probabilities that sum to `1`.

- [ ] Test favourite-longshot correction as an external-prior feature family.
Goal: compare raw multiplicative conversion versus GOTO-style corrected conversion as features or blend components.

- [ ] Blend iteration 21 with an external progression-prior model.
Goal: treat the GOTO submission as an ingredient, not a replacement, and test whether a simple weighted blend improves robustly under our 5-fold rule.

- [ ] Build a submission-week external-prior refresh path.
Goal: if late 2026 betting-implied or published progression tables become available, rerun the best prior-based candidate without changing the core validation protocol.

## Likely Low Value Or Out Of Scope

- [ ] Do not port manual medal-risk overrides from the third-place notebook.
Reason: those are submission-only bets, not validation-stable model improvements, and they do not fit our 4-of-5-fold acceptance rule.

- [ ] Do not hard-set matchup probabilities to `0` or `1` based on bracket beliefs.
Reason: this is the same manual-risk idea in another form and is not appropriate for model selection.

- [ ] Do not treat the GOTO notebook as a pure replacement for our pipeline unless we add the missing external data and it wins validation.
Reason: the notebook depends on external progression matrices that are not in the repo today.

## Execution Order

1. Add bracket-path and tournament-eligibility features using only local seeds and slots.
2. Re-test iteration 21 with those bracket features before touching any blocked external-prior work.
3. If local bracket features help, test seeded-only calibration on top of that stronger bracket-aware model.
4. Separately, add historical external progression tables to the repo if we decide to pursue the GOTO ingredient path.
5. Only after the external priors exist locally, test conversion-based features and blends against the same benchmark.
