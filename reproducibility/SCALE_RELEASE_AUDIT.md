# Integrated scale-study release audit

Release: `visionresearch-scale-mechanism-20261204`, version 0.3.0. Checked December 4, 2026. The machine-readable evidence is [scale_release_validation.json](../provenance/scale_release_validation.json).

The release preserves the frozen scientific outcomes while making the completed study and its earlier cohorts reproducible outside the authors' directory structure. No published model was retrained for the release. Validation covers the implementation, configuration generation, numerical reconstruction, figures, and tables; it does not claim an independent full retraining.

## Scientific implementation and release adaptations

All 18 Python files in `revision/` match the frozen complete-study implementation byte for byte. The change relative to the previous public release is the already-used explicit `zeros`/`replicate` padding option in `RevisionCNN`; default zero-padding behavior is retained. Tests check forward values, gradients, and random-generator parity for the default path, and copied-weight geometry identities.

The study builders, queues, probes, analysis, completion audit, and regression-prediction audit are included for the pilot, confirmation, expansion, and complete study. Release wrappers replace private directory defaults with explicit paths, supply archived configuration metadata and the original null calibration, rebuild scene partitions from the same sampled spectra, and allow a separately labeled CPU replication. New replication environments are recorded explicitly; a running queue still enforces its own frozen environment and source hashes. Historical follow-up builders retain their MPS/environment matching requirements.

The public results retain each cohort separately. Deterministic gzip preserves full numerical content while keeping the large complete-study summary below hosting size limits. The bundle manifest records compressed, uncompressed, and original hashes. Only private path strings were changed to symbolic archive labels. Raw third-party scenes, trained checkpoints, credentials, and private correspondence are excluded.

## Verification results

| Check | Result |
|---|---|
| Complete automated suite | 108 passed, 5 skipped, 0 failed, 0 errors; 116.088 seconds |
| Public result hashes | All 38 artifacts passed compressed and uncompressed checks |
| Declared statistical reanalysis | All 120 contrasts in nine families exactly reproduced |
| Portable CPU configuration generation | All 1,180 configurations match published settings except the explicitly requested backend |
| Configuration inventory | 4,480 model/control records: 3,420 trained models and 1,060 initialization controls |
| Actual-data scene reconstruction | All eight 10,000-spectrum scene blocks exactly matched original prepared banks |
| Scene-partition preparation | Four partitions built; all required category pools have at least eight spectra |
| Integrated figure/table command | Completed successfully from the public bundle without raw scenes or checkpoints |
| Figure data audit | 1,252 summary groups, 5,082 per-network values, 539 paired contrast values, and 28 complete-case memberships checked |
| Output coverage | Eight integrated PDF/PNG figures, two inherited figures, all seven historical figures, and both generated TeX tables |
| Table coverage | 16 primary contrasts and all 120 planned contrasts, without outcome-based selection |
| Physical illustration checks | All 24 checks passed |

The command `python scripts/scale_bundle.py --verify --recheck` compares the recomputed inference to the full stored inference exactly, including paired seed values, bootstrap intervals, exact sign tests, and within-family Holm corrections. It does not add new tests or remove adverse outcomes. `python scripts/reproduce.py --output NEW_OUTPUT` was rerun successfully for this release, including the historical figure generation invoked by that command. The figure audit confirms visible text stays within the canvases and all finite plotted line/seed values remain within their axis limits; minimum figure text at the declared manuscript placement is at least 8 points.

The five skipped tests require externally stored published checkpoints via `COLOR_REFERENCE_RUN` (and, where applicable, `COLOR_DATA_DIR`). They are explicitly optional checkpoint comparisons, not failed scientific checks. Successful process-control tests require permission to inspect child processes on macOS. An earlier combined run exposed test-global gradient-mode leakage and a test fixture's private protocol path; test isolation and portable fixture access were corrected. Neither correction changed the frozen training implementation or numerical outcomes.

## Reproduction limits

The direct portable builder was exercised on the actual prepared scenes with a CPU backend, but training those 1,180 new configurations was not launched. The complete original production → pilot → confirmation → expansion chain was not retrained. Published training used Apple MPS float32; newly fitted models can differ across software or hardware even with identical scientific settings. Keep new runs and their provenance separate from the published cohort.

Public reanalysis and figure regeneration need neither external data nor a GPU. Independent retraining requires the external eight-scene dataset, sufficient compute, and the steps in [SCALE_REPRODUCTION.md](SCALE_REPRODUCTION.md) and the active [README](../README.md). Negative regression scores, out-of-range predictions, null calibrations, and inconclusive normalized-opponency tests remain in the release and its analysis.
