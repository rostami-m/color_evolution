# Spatial scale separates learned color organization from contextual response

Code, frozen numerical results, and manuscript for the integrated color-vision study. Version **0.3.0**, release tag `visionresearch-scale-mechanism-20261204`. The current experiment varies training size, spatial support, noise, scene partition, readout, and learning duration; fixed-weight probes distinguish learned changes from immediate stimulus geometry. The main implementation is `revision/`.

The release retains the original production study and every later cohort with explicit provenance. The earlier positive amplitude-based counts and the original inconclusive normalized primary interaction are both retained. Larger training patterns can reduce amplitude-threshold counts while increasing contextual responses on a common small probe. These measurements are distinct, and neither identifies a biological neuron type or proves evolutionary benefit.

## Install

Use Python 3.10+ on macOS or Linux and keep the checkout at the release commit while a queue is running:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

`provenance/production_requirements.lock` records the original environment. The original training backend was Apple MPS with float32; analyses run on CPU. A new CPU replication is supported for the complete study, but backend/software changes can alter fitted weights. CUDA is not a silently substituted backend. POSIX process groups are required by the resource-bounded queues.

## Reproduce published figures and analyses without training

No external scenes, checkpoints, or GPU are needed:

```bash
python scripts/scale_bundle.py --verify --recheck
python scripts/reproduce.py --output generated
```

The first command verifies all 38 compressed/public source artifacts and recomputes the 120 declared contrasts in nine families from per-network measurements. It requires exact agreement with the frozen inference, including paired differences, intervals, exact sign tests, and within-family Holm correction.

The second command writes eight integrated PDF/PNG figures, the inherited stimulus guide and signed-probe figure, two generated TeX tables, and numerical source/validation reports. The integrated and historical result sources remain separate: the latter's complete seven-figure set and tables are under `generated/historical/`. The main figure stems are `study_framework`, `scale_dissociation`, `support_interventions`, `fixed_geometry_and_function`, `context_and_readout`, and `information_and_performance`; supplementary stems are `functional_cone_responses` and `fixed_geometry_initialization`.

The lossless `published_results/scale_mechanism/summary.json.gz` contains every per-network measurement and inference from the complete study. Deterministic gzip makes the 249 MB JSON distributable as a 28.6 MB file. `provenance/scale_release_bundle.json` records compressed, uncompressed, and original source hashes. Only private path strings were replaced with neutral archive labels; numerical values were not changed. Use `python scripts/scale_bundle.py --cohort scale_confirmation --export NEW_FILE.json` to inspect a decompressed cohort.

## Cohorts and scope

| Cohort | Configurations | New model/control records | Seeds and purpose |
|---|---:|---:|---|
| Original production, E0–E5 | 2,430 model configurations plus 13 aggregate jobs | 6,870 | 0–29; original paired study, controls, robustness and task/utility analyses |
| Multi-size pilot | 30 new | 120 | 0–9; 15, 21, 45 pixels, plus 80 reused 9/27-pixel production records |
| Fresh confirmation | 100 | 400 | 30–49; all five sizes trained anew |
| Noise/partition expansion | 150 | 600 | 50–59; fresh white-noise and alternate scene-partition controls |
| Complete mechanism study | 1,180 | 4,480 | 60–79; fresh core and declared diagnostic subsets |

There are 12,470 unique model/control records across these cohorts: 9,750 trained models (9,690 Adam and 60 evolutionary-search models) and 2,720 initialization controls. Cohorts are never pooled as independent repetitions. The pilot's 80 reused records and 80 reused factorial jobs within the complete study are not counted twice. The older CPU predecessor and original submitted draft are historical provenance, not extra confirmatory samples.

The complete study has 400 core jobs, 160 support jobs, 240 additional factorial jobs, 200 readout jobs, 60 neutral-context jobs, and 120 longer-training jobs. The design contains 3,420 trained models and 1,060 initialization controls. Core sizes are 9, 15, 21, 27, and 45 pixels, with central targets one third as wide. Most fits use 80 Adam epochs, 4,000/800/1,000 train/validation/test trials, batch size 128 and learning rate 0.002. The separately declared longer-training arm uses 320 epochs. Exact cell-wise seeds, modes, padding, dilation, and readout are in `reproducibility/cohorts/scale_mechanism/protocol.json` and its compressed configurations.

## Train an independent complete-study replication

The eight Foster/Nascimento hyperspectral scenes are external research data, not redistributed here. The downloader uses source links and array validation; alternatively place `scene1.mat` through `scene8.mat` in `../color_data/foster/` before preparation. Keep source data and new outputs outside the code checkout and separate from each other:

```bash
python -m revision.prepare_data --data-dir ../color_data
python scripts/prepare_scale_study.py --workspace ../scale_replication --data-dir ../color_data --backend mps
python scripts/scale_mechanism/queue_runner.py start --run ../scale_replication/mechanism --runtime . --workers 4 --threads 2 --cpu-cores 6 --worker-memory-gib 4 --memory-gib 32
python scripts/scale_mechanism/complete.py --run ../scale_replication/mechanism --wait
```

The preparer builds all 1,180 jobs without training. It reconstructs the original 10,000 sampled spectra per scene, checks exact equality against the original prepared banks, and assembles alternate partitions from those same samples. Historical configuration metadata and the original null calibration are included, so no historical checkpoints or private workspace are needed. Published environment information is preserved as metadata; any environment/backend differences are explicitly recorded. Existing outputs are never overwritten.

For CPU training, build a **new** workspace with `--backend cpu`, then use a modest queue allocation such as `--workers 2 --threads 1 --cpu-cores 1.5 --worker-memory-gib 4 --memory-gib 16`. The scheduler conservatively reserves up to 8 GiB per worker, including its retained MPS allowance even for CPU replication. Choose limits appropriate for the machine; the CPU cap is a sampled process-group average, not an instantaneous utilization ceiling. MPS training fails if MPS is unavailable; fallback is disabled. Queue actions are `status`, `pause`, `resume`, and `stop`, using the same `--run` and `--runtime`. Resume completed work with `start`; failed jobs require explicit `--retry-failed`. The machine must remain awake.

After training, `complete.py` requires all jobs and runs the completion audit, fixed-weight probes, independent regression-prediction audit, and statistical analysis in order. It refuses pre-existing stage outputs; inspect those stages before resuming them individually. No training is performed by the completion script. Reproduce a new run's integrated figures and tables with:

```bash
python scripts/reproduce.py --summary ../scale_replication/mechanism/analysis/summary.json --output ../scale_replication/manuscript
```

The historical results are not automatically appended to this new replication. Compare it with the published cohort separately. A new run can differ numerically even when its design matches exactly.

## Regenerate all earlier cohorts

See [the full historical chain](reproducibility/SCALE_REPRODUCTION.md) for exact commands. The original E0–E5 production builder, reanalysis, fixed-weight diagnostics, and seven historical figures remain available; [the detailed original-production instructions](reproducibility/HISTORICAL_REPRODUCTION.md) preserve their scope. The pilot, confirmation, and expansion wrappers require newly completed predecessor runs and preserve their original MPS/environment-matching guards. Their protocols, configurations, numerical results, and analysis scripts are bundled separately.

The complete study can be trained directly, without first training the historical chain. Published summaries can be redrawn or statistically checked independently of any training.

## Measurement and interpretation

- Amplitude-based filter counts, scale-normalized weight indices, functional cone responses, locally calibrated induction, global representations, and output predictions answer different questions. A count is not a physiological cell classification.
- A sparse dilated 3×3 kernel changes its spatial footprint without adding kernel parameters. Target size, dilation, padding, and readout are explicitly distinguished. Pixel sizes have no calibrated retinal eccentricity or visual-angle interpretation.
- Local induction disappearing when the surround lies outside the convolutional support is a geometrical limit. Global pooled sensitivity does not demonstrate local filling-in or calibrated human appearance.
- Scene partitions reuse eight physical scenes. Paired seed uncertainty is conditional on this dataset and protocol, not an estimate across independent natural environments.
- Illumination uses generated Planck spectra. Ecological proxy curves are analytic rather than measured fruit, foliage, or skin spectra. Utility/decoding probes are model measures, not human JNDs or evidence of reproductive fitness.
- Historical negative results and representational limits remain part of the study. The original Dress claim lacks recoverable calibrated inputs and is not claimed as reproduced.

## Validate

```bash
python -m pytest -q
```

Tests cover scientific matrix and cohort guards, default-model forward/backward/RNG parity, copied-weight geometry identities, padding, controls, signed probes, statistics, complete-cohort artifact audits, CPU/MPS selection, resource caps, queue recovery, and public-result integrity. MPS-only checks and optional checkpoint checks skip without their required resources. Process-control tests require permission to inspect their own child processes; a restricted macOS sandbox can deny that OS operation.

`provenance/scale_release_validation.json` and `reproducibility/SCALE_RELEASE_AUDIT.md` describe release-only adaptations and verification. Frozen experiment folders were not edited, and this release did not retrain the published models. Raw third-party scenes, thousands of checkpoints, and private correspondence are intentionally omitted from Git.
