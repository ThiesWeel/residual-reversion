# Runs for the narrative

*Commands and run times of the long reruns, appended automatically by `narrative/reruns.sh` (written by Claude). Logs of each command are in `narrative/logs/` (not for publication: they print per period numbers only, but are not curated). Machine: the local laptop, 16 cores, 16 GB RAM.*

| Started | Command | Run time | Result |
|---|---|---|---|
| 2026-11-29 16:20 | `python environment/e8_skill_diagnostics.py pca18` | 67 s | exit 0 |
| 2026-11-29 16:21 | check default unchanged: `skill_diagnostics_pca18.csv` | | identical |
| 2026-11-29 16:21 | `python environment/e2_episodes.py --method pca18` | 53 s | exit 0 |
| 2026-11-29 16:22 | `python environment/e2_episodes.py --method pca18 --null` | 51 s | exit 0 |
| 2026-11-29 16:23 | `python environment/e6_models.py` | 7 s | exit 0 |
| 2026-11-29 16:23 | check default unchanged: `meta_pca18.csv` | | identical |
| 2026-11-29 16:23 | check default unchanged: `meta_pca18_null.csv` | | identical |
| 2026-11-29 16:23 | check default unchanged: `models_pca18.csv` | | DIFFERENT |
| 2026-11-29 16:23 | check default unchanged: `models_pca18_null.csv` | | DIFFERENT |
| 2026-11-29 16:23 | check default unchanged: `univariate_pca18.csv` | | identical |
| 2026-11-29 16:23 | check default unchanged: `univariate_pca18_null.csv` | | identical |
| 2026-11-29 16:23 | `python environment/e2_episodes.py --method pca18 --detrend local --d2 a` | 63 s | exit 0 |
| 2026-11-29 16:24 | `python environment/e2_episodes.py --method pca18 --null --detrend local --d2 a` | 82 s | exit 0 |
| 2026-11-29 16:25 | `python environment/e6_models.py --detrend local --d2 a` | 7 s | exit 0 |
| 2026-11-29 16:25 | `python environment/e8_skill_diagnostics.py pca18 --detrend local --d2 a` | 132 s | exit 0 |
| 2026-11-29 16:27 | `python environment/e2_episodes.py --method pca18 --detrend local --d2 b` | 57 s | exit 0 |
| 2026-11-29 16:28 | `python environment/e2_episodes.py --method pca18 --null --detrend local --d2 b` | 55 s | exit 0 |
| 2026-11-29 16:29 | `python environment/e6_models.py --detrend local --d2 b` | 7 s | exit 0 |
| 2026-11-29 16:29 | `python environment/e8_skill_diagnostics.py pca18 --detrend local --d2 b` | 126 s | exit 0 |
| 2026-11-29 16:32 | `python environment/e8_skill_diagnostics.py pca18 --detrend joint --d2 a` | 523 s | exit 0 |
| 2026-11-29 16:47 | `python narrative/poc_label_invariance.py` | 30 s | exit 0 |
| 2026-11-29 16:32 | `python narrative/poc_beyond_window.py` | 949 s | exit 0 |
| 2026-11-29 16:48 | `python narrative/poc_label_null.py` | 32 s | exit 0 |
| 2026-11-29 16:49 | `python narrative/poc_positive_control.py` | 30 s | exit 0 |
| 2026-11-29 16:46 | `python narrative/power_check.py crsp --trend local --d2 a` | 214 s | exit 0 |
| 2026-11-29 16:50 | `python narrative/poc_beyond_window.py` (from the cached window table) | 108 s | exit 0 |
| 2026-11-29 16:52 | `python narrative/poc_honest_label.py` | 38 s | exit 0 |
| 2026-11-29 16:50 | `python narrative/power_check.py crsp --trend local --d2 a --w 252 --h 21 --L 252` | 211 s | exit 0 |
| 2026-11-29 16:53 | `python narrative/power_check.py crsp --trend local --d2 b` | 198 s | exit 0 |
| 2026-11-29 16:57 | `python narrative/power_check.py crsp --trend local --d2 b --w 252 --h 21 --L 252` | 202 s | exit 0 |
| 2026-11-29 17:01 | `python narrative/trend_analysis.py t0`, then `t6d` | 26 s | exit 0 |
| 2026-11-29 17:02 | `python narrative/trend_analysis.py t6d` (wider grid) | 27 s | exit 0 |
| 2026-11-29 17:00 | `python narrative/power_check.py crsp --trend none` | 146 s | exit 0 |
| 2026-11-29 17:03 | `python narrative/trend_analysis.py t3` | 28 s | exit 0 |
| 2026-11-29 17:05 | `python narrative/trend_analysis.py t4 --every 3` (T4, T5, T6a to T6c) | 22 s | exit 0 |
| 2026-11-29 17:06 | `python narrative/trend_analysis.py t4 --every 3` (rerun with the explained share) | 22 s | exit 0 |
| 2026-11-29 17:02 | `python narrative/trend_analysis.py t1` (T1 and T2) | 378 s | exit 0 |
| 2026-11-29 16:40 | `python narrative/run_dependence_detrended.py` | 2483 s | exit 0 |
| 2026-11-29 17:13 | `python narrative/residualization_consistency.py synthetic` (R3) | 637 s | exit 0 |
| 2026-11-29 17:23 | `python narrative/residualization_consistency.py crsp` (R1, R2) | 1222 s | exit 0 |
| 2026-11-29 17:03 | `python narrative/power_check.py synthetic --trend local --d2 a --sims 30 --levels 0,0.02,0.05,0.1,0.2,0.4 --workers 3` | 4676 s | exit 0 |
| 2026-11-29 19:04 | `python narrative/route/run_hmm_step1.py` | 15 s | exit 0 |
| 2026-11-29 18:21 | `python narrative/power_check.py synthetic --trend local --d2 b --sims 30 --levels 0,0.02,0.05,0.1,0.2,0.4 --workers 3` | | **no output**: the shell was stopped for memory at about 19:40 and logged this row; its Python process ran on as an orphan and was killed as a duplicate of the 19:01 restart |
| 2026-11-29 19:41 | `python narrative/poc_drift_null.py` (Q5) | 736 s | exit 0 |
| 2026-11-29 19:52 | `python narrative/trend_analysis.py t1seeds` | 2084 s | exit 0 |
| 2026-11-29 19:01 | `python narrative/power_check.py synthetic --trend local --d2 b --sims 30 --levels 0,0.02,0.05,0.1,0.2,0.4 --workers 3` (restart after the memory stop) | 5200 s | exit 0 |
| 2026-11-29 19:40 | `python narrative/ou_null_diagnosis.py` (Q6) | 2851 s | exit 0 |
| 2026-11-29 20:28 | `python narrative/ou_gated.py` | 119 s | exit 0 |
| 2026-11-29 20:30 | `python narrative/ou_by_method.py` | 285 s | exit 0 |
| 2026-11-29 19:23 | `python narrative/heterogeneity/run_het.py crsp --passes 20` | 4885 s | exit 0 |
| 2026-11-29 19:53 | `python narrative/power_pca.py --sims 10 --workers 2` (Q4, restarted smaller; 9 earlier simulations reused) | 4026 s | exit 0 |
| 2026-11-29 20:44 | `python narrative/heterogeneity/run_het.py crsp --passes 20 --fit none` | 2683 s | exit 0 |
| 2026-11-29 21:29 | `python narrative/heterogeneity/run_het.py pairs --passes 20` | 34 s | exit 1 |
| 2026-11-29 21:36 | `python narrative/heterogeneity/run_het.py pairs --passes 20` (rerun after the n_neighbors fix) | 439 s | exit 0 |
| 2026-11-29 21:30 | `python narrative/heterogeneity/run_het.py synthetic --workers 3` | 3179 s | exit 0 |
| 2026-11-29 22:23 | `python narrative/heterogeneity/run_het.py summarize` | 4 s | exit 0 |
| 2026-11-29 22:23 | `python narrative/route/run_hmm_step2.py --workers 10` | 5197 s | exit 127 |
| 2026-11-29 23:49 | `python narrative/route/hmm_summary.py` | 19 s | exit 0 |
| 2026-11-29 23:50 | `python narrative/route/run_hmm_step2.py --workers 10` | | **stopped** at 33 of 96 tasks for the 3 worker limit (see OVERNIGHT.md); 36 task files kept |
| 2026-11-29 23:50 | `python narrative/crsp_residual_stats.py` | 6 s | exit 0 |
| 2026-11-30 05:28 | `python narrative/route/hmm_summary.py` (on the 90 main tasks; the 21 day checks still running) | 37 s | exit 0 |
| 2026-11-29 23:50 | `python narrative/route/run_hmm_step2.py --workers 3` (restart with 3 workers; 36 finished tasks reused) | 25859 s | exit 0 |
| 2026-11-30 07:01 | `python narrative/route/hmm_summary.py` | 31 s | exit 0 |
| 2026-11-30 07:01 | `python narrative/make_private_examples.py` (E2 to E6, private, gitignored) | 35 s | exit 0 |
| 2026-11-30 07:03 | `python narrative/make_private_examples.py` (rerun: captions, E3 axes) | 33 s | exit 0 |
| 2026-11-30 07:03 | `pytest tests narrative` (full suite) | 193 s | 134 passed |
| 2026-11-30 07:08 | `pytest environment` | 1 s | 3 passed |
| 2026-11-30 09:15 | `python narrative/route/pairs_data.py` (pair data description and quality; no model) | 8 s | exit 0 |
| 2026-11-30 09:16 | `python narrative/route/pairs_data.py` (rerun: GOOG table, flag rules) | | exit 0 |
| 2026-11-30 09:21 | `python narrative/e0_synthetic.py --workers 3` (E0: recovery and VR on a small synthetic market) | 151 s | exit 0 |
| 2026-11-30 09:25 | `python narrative/e0_synthetic.py --only vr` (VR on 1,500 days: the 600 day sample was too short for q = 60) | 84 s | exit 0 |
| 2026-11-30 09:36 | `python narrative/make_evidence_notebooks.py` (all eight, reading order; context sections, E7 parts, E0) | 199 s | exit 0; every figure an image |
| 2026-11-30 09:54 | `python narrative/make_evidence_notebooks.py E0` (text rework only; no new runs) | 17 s | exit 0; 5 of 5 figures render |
| 2026-11-30 10:03 | `python narrative/make_evidence_notebooks.py E0` (text: which block nulls E2 used; no new runs) | 17 s | exit 0 |
| 2026-11-30 10:06 | `python narrative/route/clean_screen.py` (Rerun 3: candidates, screen on 2006 to 2014, drops) | 120 s | exit 0 |
| 2026-11-30 10:09 | `python narrative/route/clean_screen.py` (rerun: zero price holiday rows dropped) | 116 s | exit 0 |
| 2026-11-30 10:12 | `python narrative/route/run_hmm_step3.py --workers 2 --only PSX_VLO` (timing test; kept as part of the run) | 557 s | exit 0 |
| 2026-11-30 12:09 | `python narrative/cnn_oos/build.py real` (2 BLAS threads, alongside the HMM run) | 65 s | exit 0 |
| 2026-11-30 12:10 | `python narrative/cnn_oos/build.py null` (2 BLAS threads, alongside the HMM run) | 56 s | exit 0 |
| 2026-11-30 10:22 | `python narrative/route/run_hmm_step3.py --workers 3` (Rerun 3, 43 clean pairs, 2 variants) | 10731 s | exit 0 |
| 2026-11-30 13:21 | `python narrative/route/hmm_summary3.py` | 14 s | exit 0 |
| 2026-11-30 12:11 | `python narrative/cnn_oos/train.py` (V1 real, V1 null, V2, V3; GPU, 2 CPU threads, alongside the HMM run) | 5730 s | exit 0 |
| 2026-11-30 13:47 | `python narrative/cnn_oos/report.py` | 343 s | exit 0 |
| 2026-11-30 14:01 | `python narrative/route/run_hmm_config.py --config narrative/route/hmm_config_rerun3.yaml --name rerun3_check --pairs PSX_VLO,CAG_CPB` (reproduction check) | 749 s | exit 0 |
| 2026-11-30 14:17 | `python narrative/route/make_hmm_procedure_notebook.py` (created once and executed) | 85 s | exit 0 |
| 2026-11-30 14:17 | `python narrative/route/run_hmm_config.py --config narrative/route/hmm_config_rerun3.yaml --name rerun3_check2 --pairs PSX_VLO,CAG_CPB --workers 2` (reproduction check after the CSV fix) | 856 s | exit 0 |
| 2026-11-30 14:32 | `pytest narrative/route/test_hmm_config.py narrative/route/test_hmm_step3.py` | 41 s | 7 passed |
| 2026-11-30 14:36 | `python narrative/cnn_oos/build.py both --config narrative/cnn_oos/cnn_config_run1.yaml --name run1_check` (reproduction check of the windows) | 2 s | **failed** (KeyError: the YAML key `null` reads as missing; renamed to `null_model`, rerun below) |
| 2026-11-30 14:36 | `python narrative/cnn_oos/build.py both --config narrative/cnn_oos/cnn_config_run1.yaml --name run1_check` (reproduction check of the windows) | 123 s | exit 0 |
| 2026-11-30 14:38 | report.main with cnn_config_run1.yaml on the stored predictions (reproduction check, to results/narrative/cnn_oos/run1_report_check) | 323 s | exit 0 |
| 2026-11-30 14:40 | `python narrative/cnn_oos/train.py v1 real --config narrative/cnn_oos/cnn_config_run1.yaml --name run1_check` | | **stopped** at epoch 3 by the session crash; restarted below |
| 2026-11-30 14:45 | `python narrative/cnn_oos/analysis.py --config narrative/cnn_oos/cnn_config_run1.yaml` | | **stopped** by the session crash before any output; restarted below |
| 2026-11-30 15:05 | `python narrative/route/make_hmm_presentation.py` then executed (Claude in chat: presentable HMM notebook; hedge_ratio_sign signed, spread_variants [b], AVB/UDR as example; old notebook kept as hmm_procedure_v1.ipynb) | about 80 s | 0 errors, 7 figures |
| 2026-11-30 14:57 | `python narrative/cnn_oos/analysis.py --config narrative/cnn_oos/cnn_config_run1.yaml` (trend strength analysis; restart after the crash) | 651 s | exit 0 |
| 2026-11-30 14:57 | `python narrative/cnn_oos/train.py v1 real --config narrative/cnn_oos/cnn_config_run1.yaml --name run1_check` (retrain reproduction check, GPU; restart after the crash) | 1358 s | exit 0 |
| 2026-11-30 15:22 | `python narrative/cnn_oos/make_cnn_procedure_notebook.py` (created once and executed; a trial build in the scratch folder before it) | 66 s | exit 0 |
| 2026-11-30 15:24 | `python narrative/make_evidence_notebooks.py E1` (trend strength section) | 30 s | exit 0 |
| 2026-11-30 15:25 | `pytest narrative/cnn_oos/` | 3 s | 8 passed |
| 2026-11-30 16:13 | `python narrative/make_evidence_notebooks.py E1` (after the chat edits to E1's text) | 41 s | exit 0 |
| 2026-11-30 16:17 | `pytest tests narrative environment` (before publishing) | 202 s | exit 1; 1 failed, 152 passed, 3 warnings in 195.06s (0:03:15) |
| 2026-11-30 20:34 | `pytest narrative/route/test_hmm_config.py` (after fixing the test's premise: it now starts from hmm_config_rerun3.yaml) | | 3 passed |
| 2026-11-30 20:36 | `pytest tests/test_readme_numbers.py tests/test_readme_public_numbers.py` (old README test retargeted to docs/README_v0.md; new test for the public README) | 7 s | 64 passed |
| 2026-11-30 20:36 | `pytest tests narrative environment` (after the test fixes) | 211 s | exit 0; 189 passed, 3 warnings in 204.27s (0:03:24) |
| 2026-11-30 21:12 | `pytest narrative/power_regime/test_power_regime.py` and a simulator smoke test (one small market; before DESIGN.md, no test statistic) | 13 s | 4 passed |
| 2026-11-30 21:12 | `python narrative/power_regime/run_power_regime.py --arm true --trial --workers 2` (timing trial, not used) | 64 s | exit 0 |
| 2026-11-30 21:14 | `python narrative/power_regime/run_power_regime.py --arm pca --trial --workers 2` (timing trial, not used) | 56 s | exit 0 |
| 2026-11-30 22:05 | inline count of CRSP residual stretches and windows (finiteness pattern of residuals_daily_k18.pkl only; before cnn_crsp/DESIGN.md) | 20 s | 3,076 stocks, 4,806 stretches, 1,187,870 windows at step 5 |
| 2026-11-30 21:15 | `python narrative/power_regime/run_power_regime.py --arm true --sims 12 --null-sims 30 --workers 2` (regime power check; sizes fixed from the timing trials) | 3517 s | exit 0; 126 simulations |
| 2026-11-30 22:13 | `python narrative/power_regime/run_power_regime.py --arm pca --sims 12 --null-sims 30 --workers 2` | about 1170 s | **stopped by Claude Code for low system memory** (not by the job): 48 of 126 PCA simulations saved in sims.csv (resumable); the true arm (126) was complete. The queued `narrative/cnn_crsp/run_all.sh` was stopped too, before its first step. Nothing restarted. |
| 2026-11-30 22:35 | `python narrative/cnn_crsp/build.py demo real` (demo windows, real) | 91 s | exit 0 |
| 2026-11-30 22:36 | `python narrative/cnn_crsp/build.py demo sign_flip` (demo windows, sign flip) | 88 s | exit 0 |
| 2026-11-30 22:37 | `python narrative/cnn_crsp/train.py demo v1 real` (demo training) | 5 s | exit 1 |
| 2026-11-30 23:50 | `python narrative/cnn_crsp/make_windows_notebook.py --check <scratch>` (synthetic stand in, no CRSP; checks the notebook code) and `pytest narrative/cnn_crsp/` | 45 s | exit 0; 7 passed. Also: the 22:35 to 22:37 rows above were run by run_all.sh, whose wait line matched the 22:13 row; the demo training failed on an np.int64 in the .npy header (fixed in build.py); run_all.sh now exits at its top (on hold) |
| 2026-11-30 23:58 | `python narrative/power_regime/run_power_regime.py --arm pca --sims 12 --null-sims 30 --workers 2` (resume of the PCA arm; the 48 saved simulations skipped) | 1208 s | exit 0; pca constant pi=0.8 seed=50011 31s (total 1206s) |
| 2026-12-01 00:18 | `python narrative/power_regime/run_power_regime.py --summarize` | | exit 0 |
| 2026-12-01 00:18 | `python narrative/cnn_crsp/make_windows_notebook.py` (window inspection, no training; after the PCA arm) | 31 s | exit 0 |
| 2026-12-01 00:20 | `python narrative/cnn_crsp/make_windows_notebook.py` (rerun with the written text; same picks and numbers) | 30 s | exit 0 |
| 2026-12-01 00:53 | `python narrative/cnn_crsp/make_windows_notebook.py` (rebuilt around the screen question: all train and validation stocks, windows every 10 days, 8 sigma_pre jump filter, 5 screens x 3 options x 2 modes x H 5 and 10, real and sign flip; no training; first version kept as make_windows_notebook_v1.py and cnn_crsp_windows_v1.ipynb) | 76 s | exit 0 |
| 2026-12-01 00:55 | `python narrative/cnn_crsp/make_windows_notebook.py` (rerun with the written text, and the fixed no-history count in the candidate table; numbers otherwise unchanged) | 78 s | exit 0 |
| 2026-12-01 01:10 | `evidence_synthetic.e0_power_regime()` (E0_power_regime.png; after fixing a broken string literal in evidence_synthetic.py) and REPORT.md written | 5 s | exit 0 |
| 2026-12-01 01:15 | `python narrative/cnn_crsp/context2.py` (CNN v2 context arrays: turnover, cap rank, market volatility, dispersion; private) | 23 s | exit 0 |
| 2026-12-01 01:16 | `python narrative/cnn_crsp/build2.py real 5` (CNN v2 windows; private) | 27 s | exit 0 |
| 2026-12-01 01:16 | `python narrative/cnn_crsp/build2.py real 10` (CNN v2 windows; private) | 27 s | exit 0 |
| 2026-12-01 01:17 | `python narrative/cnn_crsp/build2.py sign_flip 5` (CNN v2 windows; private) | 27 s | exit 0 |
| 2026-12-01 01:17 | `python narrative/cnn_crsp/build2.py sign_flip 10` (CNN v2 windows; private) | 28 s | exit 0 |
| 2026-12-01 01:20 | `python narrative/cnn_crsp/prechecks2.py pytest` (CNN v2 precheck) | 16 s | exit 0 |
| 2026-12-01 01:20 | `python narrative/cnn_crsp/prechecks2.py smoke` (CNN v2 precheck) | 25 s | exit 0 |
| 2026-12-01 01:21 | `python narrative/cnn_crsp/prechecks2.py shuffled` (CNN v2 precheck) | 17 s | exit 0 |
| 2026-12-01 01:21 | `python narrative/cnn_crsp/prechecks2.py pos_a` (CNN v2 precheck) | 78 s | exit 0 |
| 2026-12-01 01:22 | `python narrative/cnn_crsp/prechecks2.py pos_b` (CNN v2 precheck) | 135 s | exit 0 |
| 2026-12-01 01:25 | inline diagnostic of precheck 4a (scratchpad diag_pos_a.py; synthetic only, no training): Spearman of simple window features with the target on the same synthetic windows | 40 s | exit 0; real: 91,083 windows, mean y -0.036, share y > 0 0.562, rho(Baseline 1, y) 0.016, rho(-phi, y) 0.013, rho(-distance of the last fit day from the mean, y) 0.021; null: 53,301 windows, share y > 0 0.525, rho 0.015, -0.003, 0.077 |
| 2026-12-01 01:27 | `python narrative/route/hmm_crsp.py select` (Rerun CRSP: the 30 test stocks; counts only) and an inline self test of the HMM fit on simulated data (scratchpad hmm_selftest.py) | 3 s | exit 0 |
| 2026-12-01 01:28 | `python narrative/route/hmm_crsp.py run` (Rerun CRSP, first start) | about 6,450 s | **stopped by Claude Code for low system memory** at 03:15 (not by the job; 3.4 GB free afterwards): 19 of 30 stocks saved; resumed at once on the standing instruction to resume where possible |
| 2026-12-01 03:16 | `python narrative/route/hmm_crsp.py run` (Rerun CRSP, resumed: the 11 stocks left; 0 low memory pauses) | 4588 s | exit 0 |
| 2026-12-01 04:32 | `python narrative/route/hmm_crsp.py summary` (aggregates to results/narrative/route/hmm_crsp_*.csv) | 19 s | exit 0 |
| 2026-12-01 10:37 | `python narrative/cnn_crsp/prechecks_t2.py pos_a` (CNN target 2, precheck 4a; synthetic only) | 34 s | exit 0; passes: real 0.455, real minus null +0.097 (+0.029 to +0.168) |
| 2026-12-01 10:37 | `python narrative/cnn_crsp/prechecks_t2.py pos_b` (CNN target 2, precheck 4b; synthetic only) | 21 s | exit 0; **fails**: volatility aware 0.318, shape only 0.324, difference -0.005 (-0.031 to +0.024) |
| 2026-12-01 10:37 | `python narrative/cnn_crsp/prechecks_t2.py write` (Target 2 section of PRECHECKS.md) | 1 s | exit 1 (not both pass; step 2 not run) |
| 2026-12-01 10:53 | `python narrative/cnn_crsp/build_t2.py real` (CNN target 2 windows; private outputs) | 1 s | exit 3; paused: 2.0 GB free |
| 2026-12-01 10:54 | `python narrative/cnn_crsp/build_t2.py real` (CNN target 2 windows, real; private outputs) | 8 s | exit 0; 0 low memory pauses; real: {'windows': 251105, 'pass_jump': 221885, 'pass_jump_and_screen': 60764}; parts {np.str_('test'): np.int64(1615), np.str_('train'): np.int64(30194), np.str_('unused'): np.int64(28115), np.str_('val'): np.int64(840)} |
| 2026-12-01 10:54 | `python narrative/cnn_crsp/build_t2.py sign_flip` (CNN target 2 windows, sign flip; private outputs) | 8 s | exit 0; 0 low memory pauses; sign_flip: {'windows': 251105, 'pass_jump': 221813, 'pass_jump_and_screen': 51690}; parts {np.str_('test'): np.int64(1321), np.str_('train'): np.int64(25216), np.str_('unused'): np.int64(24376), np.str_('val'): np.int64( |
| 2026-12-01 10:54 | `python narrative/cnn_crsp/train_t2.py real` (CNN target 2 training, real) | 22 s | exit 0; 0 low memory pauses; done in 19s; epochs 10 (best 7); val rho 0.2575; peak 1.41 GB |
| 2026-12-01 10:55 | `python narrative/cnn_crsp/train_t2.py sign_flip` (CNN target 2 training, sign flip) | 22 s | exit 0; 0 low memory pauses; done in 19s; epochs 12 (best 9); val rho 0.2905; peak 1.4 GB |
| 2026-12-01 10:55 | `python narrative/cnn_crsp/report_t2.py` (CNN target 2 evaluation; aggregates and figure) | 14 s | exit 0; 0 low memory pauses; {'beats_closure': np.False_, 'beats_four_features': np.True_, 'beats_null': np.True_, 'beats_null_given_trend': np.True_, 'counts': False} |
| 2026-12-01 11:06 | `python narrative/cnn_crsp/explore_t2.py run` (CNN target 2 setup search: 5 fold CV on development data) | about 1,850 s | **stopped by Claude Code for low system memory** during variant 5 (H 20), after 4 of 10 variants were saved (base, closure scalars, 60 day window, H 5); 3.7 GB free afterwards; not restarted (waiting for Thies); the pick and the test run not made |
| 2026-12-01 (resume 1) | `python narrative/cnn_crsp/explore_t2.py run` (resumed setup search with the TCN) | about 15 min | **stopped when the Claude Code session ended**, during the TCN on H 20 (fold 1); CNN H 20 saved; restarted on request ("continue where you left off") |
