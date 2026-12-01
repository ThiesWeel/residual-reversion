# Plan: environment change as a warning for OU failure

Definitions: `DEFINITION.md` (fixed before results). Every run and its outcome: `LOG.md`. Intermediate per stock files go to `outputs/crsp/environment/` (never published).

## Why this can work where the earlier attempts could not

The chain was: 0 residualize, 1 OU fit on the spread, 2 signals and patterns, 3 ML layer, 4 a statement on when OU works. Signals taken from the spread inherit the residualization, which has no ground truth, so a mapping learned in step 3 learns the residualization. Here step 0 enters only where OU performance is measured (the selection and the failure), and the inputs of step 3 are raw data no residualization touches. The question for step 3 is relative and local: has this stock's environment moved away from its own window in which OU worked?

## Steps

| step | script | what |
|---|---|---|
| E0 | `DEFINITION.md` | definitions, fixed first |
| E1 | `e1_features.py` | raw CRSP features (groups A, B), coverage by year |
| E2 to E5 | `e2_episodes.py` | daily OU skill, episodes, z scored rows; `--null` for the sign flip null; `--method` for the invariance runs |
| E6 | `e6_models.py` | univariate and nested models on train and validation, real against null |
| E7 | `e2_episodes.py --method pca6/pca50/market` then `e7_invariance.py` | do the same features warn under other residualizations? |
| E8 | variants, logged | threshold, failure level, label horizon |
| E9 | test split from 2019, once | only after the setup is fixed |

## Decision rule

The environment counts as a warning only if the gain of model (c) over model (b) on validation is above zero with its interval, and clearly larger than the same gain in the null.
