VISION RESEARCH: FINAL REPRODUCTION PACKAGE
Software version 0.6.0
Repository: https://github.com/rostami-m/color_evolution
Archived version: visionresearch-data-generation-20261206

Purpose
Reproduce the task-learning/color-phenomena study with jointly interpreted
9x9, 15x15, and 27x27 spatial configurations. The training-support comparison uses
27x27/dilation3. Complete five-size curves and related scene-partition sensitivity are
included so selection of three main-text sizes does not conceal departures
from a monotonic trend.

Contents
source_data/network_measurements.csv: 1,920 model/control records in wide form;
all five sizes x four related partitions x four modes x 20 seeds, plus the
27x27/dilation3 support condition for all four partitions (320 more records).
source_data/group_summary.csv: 11,616 available-case descriptive summaries,
with valid n, total n, and excluded/undefined seed identities.
source_data/fixed_weights_probe_measurements.csv: the S0 9x9-trained
classifier checkpoints evaluated at 9/15/27 and matched 27/dilation3 geometry.
source_data/support27_contrasts.csv: all eight support27 tests,
with their complete-family Holm adjustment; no selected-size redefinition.
source_data/normalized_contrasts.csv and factorial_control_*.csv retain the
complete normalized and padding/noise contrast families reported in the article.
source_data/retained_contrast_families.json records the exact contrast operands,
paired seed membership, retained intervals, and complete-family adjustments.
source_data/uniform_cone_responses.csv and uniform_cone_sign_counts.csv retain
the first-layer uniform L/M/S responses and all 80 ten-seed functional records
behind the S0/S2 width 9/27 measurements; raw signs reproduce the stated counts.
configs/main: the 80 S0 configurations supporting the main size/support figure.
configs/sensitivity: the remaining 400 configurations underlying the complete
five-size and four-partition evidence. Configurations preserve source identity.
configs/controls: 260 padding/noise and support45 configurations needed for
the complete contrast families. All three configuration directories total 740.
checkpoints/jobs: all model/control outputs and weights for the 80 main jobs
(320 model/control records).
supporting_checkpoints/jobs: 40 S2 width9/27 classifier and initialization
checkpoints, completing the 80 uniform-cone assays alongside the main weights.
Other checkpoints can be recreated from retained code/data/configurations;
they are unnecessary for regeneration from the supplied outcome tables.
source_data/original_model_records.jsonl.gz: 6,870 compact per-model records
for the separate 30-seed mechanistic/control cohort. The frozen filename is
a source identifier, not obsolete code. Its manifest records input hashes.
protocol/scene_partitions.json: fixed scene membership and order for S0-S3;
this is experimental design, independent of saved outcome tables.
protocol/focused_contrasts.json: contrast operands, seed sets, and bootstrap
settings; outcome values are computed from supplied model records.
code/revision: scientific implementation used by the completed experiments.
code/geometry_probes.py: pure spatial-probe functions used by the saved-weight
geometry measurements.
code/published_results: numerical evidence from the 30-seed mechanistic/control
cohort: primary normalized controls, signed illusions, utility, cardinal axes,
and robustness.
code/reproducibility/scale_diagnostics: 30-seed fixed-weight diagnostic
data needed to regenerate the signed-induction comparisons.

Scientific distinctions
Seeds 60-79 are paired within each size/support condition. The mechanistic/control
cohort (30 seeds, 0-29) is kept separate; do not pool these cohorts.
S0-S3 reuse the same eight scenes in different train/validation/test roles;
they are sensitivity analyses, not four independent ecological datasets.
All raw weight metrics and task-performance values retain 20 seeds per cell.
Some normalized chromatic responses are undefined when calibration norm
squared does not exceed 1e-14. Blank CSV values are missing, never zero.
Main figures show each condition's available-case mean; paired contrasts
use only seeds valid in every operand. Therefore a paired mean difference
need not equal the difference of the two plotted available-case means.
Positive signed BY responses denote assimilation toward the surround;
negative responses denote contrast. These are model response projections,
not psychophysical appearance units. Weight counts are not neural cell counts.

Environment and data
Use Python >=3.10 with numpy, scipy, torch, matplotlib, scikit-learn, h5py,
and psutil. The recorded runs used Python3.12.14, PyTorch2.15.0, NumPy2.5.5,
macOS26.7.3/Apple MPS, float32; these are source provenance, not a guarantee
of bitwise retraining on a different backend or package version.
The project-level data/prepared/ directory must contain manifest.json,
train_bank.npy, validation_bank.npy, test_bank.npy, and scene1.npy--scene8.npy.
Use one local data directory for this study; no other project is required.
Install in an existing environment with:
  python -m pip install -e ./code
The optional requirements-reference.txt records the tested version pins:
  python -m pip install -r requirements-reference.txt
Install the package after those dependencies, with --no-deps if desired.
The package uses setuptools>=68 to build. A pip-free uv environment can use
  uv pip install --python /path/to/python --no-deps --no-build-isolation ./code
provided the declared build dependencies are already installed. CPU and MPS
are supported; CUDA training is not implemented. Numerical equivalence across
different hardware, backends, or library versions is not guaranteed.

To acquire and prepare the natural data from scratch, before training:
  PYTHONPATH=code python -m revision.prepare_data --data-dir ../data
The source contains all eight Foster source-data download URLs, preparation,
scene allocation, deterministic sampling, and saved-file provenance. With the
package installed, PYTHONPATH=code is optional. Acquisition requires internet
access; existing raw MAT files can be reused. Subsequent commands use local
prepared data. The 2026-12-05 audit rebuilt every prepared array and the
manifest exactly from the raw files and checked all eight download endpoints.

Commands, run with this directory as the working directory

FULL DATA GENERATION: source spectra -> trained weights -> measurements -> figures
   python scripts/generate_data.py --data-dir ../color_data --output ../color_run --device cpu
This prints the complete plan only. To execute every declared seed in both
cohorts and regenerate the figure data, append --execute:
   python scripts/generate_data.py --data-dir ../color_data --output ../color_run --device cpu --execute
Use --device mps for Apple GPU training. CUDA training is not implemented.
This route acquires/prepares source scenes, prepares S1-S3, trains all 740
size/control configurations and the separate full 30-seed mechanistic cohort,
recomputes checkpoint assays/diagnostics, exports per-model records, calculates
statistics, and renders all twelve figures. It does not consume packaged
outcome tables or pretrained weights. It produces 2,960 size model/control
records and 6,870 mechanistic model/control records, without pooling cohorts.

Default training limits: one worker,1.5 CPU cores,two compute threads,4GiB RSS.
Post-run analysis uses at most two compute threads. Full retraining is substantially longer
than replotting; runtime and numerical equality are backend dependent.
Repeat the identical command with --resume to continue; --retry-failed retries
failed training jobs. Configuration, code, data and completed-output hashes
are checked. Failed derived outputs are archived before retry, not mixed with
retained scientific evidence. Do not edit frozen inputs during a run.
For a bounded data-preparation check add --stop-after prepare_partitions;
the workflow explicitly records that subsequent stages are not completed.

Outputs:
  ../color_run/runs/sizes and runs/mechanistic: new weights and native records
  ../color_run/analysis/sizes/source_data: new size tables and full contrasts
  ../color_run/analysis/diagnostics: new fixed-weight and precision measurements
  ../color_run/data/mechanistic: portable new per-model statistical inputs
  ../color_run/analysis/mechanistic_statistics: new mechanistic statistics
  ../color_run/figures: all12 figures drawn from the generated evidence
  ../color_run/workflow.json: commands,completion state,provenance and hashes

The commands below also expose each stage independently.

Complete paper regeneration on CPU (no new training or external scenes):
   python scripts/reproduce_paper.py --output generated/paper
This verifies the packaged evidence, recomputes the retained statistics, and
renders all 12 current manuscript figures, including the seven Methods
figures and Results overview. Use a new output directory. The commands below
provide individual stages and the separate routes for training new models.

1. Regenerate the size-comparison figures and their tables without training:
   python scripts/render_figures.py

2. Verify retained checkpoints against signed responses in the source table:
   python scripts/verify_checkpoint_probes.py
   Validation on the supplied environment: 320 checkpoints; 5,120 comparisons;
   264 jointly undefined comparisons; zero absolute discrepancy in finite values.
   python scripts/verify_supporting_tables.py
   This independently recomputes all 80 functional counts, 36 paired contrasts,
   and the four complete Holm families (8/4/16/8 tests).

3. Regenerate 30-seed cohort figures/tables without training:
   python code/scripts/reproduce.py --output regenerated_mechanistic
   The script verifies both retained numerical bundles before plotting.
   Independently recompute 30-seed cohort statistics from per-model records:
   python scripts/reanalyze_mechanistic.py --output regenerated_mechanistic_statistics
   python scripts/render_induction.py --analysis regenerated_mechanistic_statistics --output regenerated_mechanistic_induction
   These commands keep the 30-seed cohort separate from seeds 60-79.
   The compact per-model export is hash checked; the supporting frozen
   diagnostics are explicitly identified, not presented as new-run output.

4. Inspect a capped sequential retraining plan (does not launch):
   python scripts/run_training.py --data-dir ../data --output ../reruns/focused --device mps
   To launch the displayed 80-job plan, append --execute. Defaults cap the
   process group to 1.5 CPU cores, two compute threads and 4GiB worker RSS;
   training uses the explicitly selected backend, and analysis uses CPU.
   --device cpu is supported as a backend sensitivity. Only one job runs at
   a time. Existing retained checkpoints are protected from this command.

   Recompute the main evidence directly from the included model parameters:
   python scripts/reanalyze_focused_run.py --run checkpoints --data-dir ../data --output regenerated_main --scope main --compare-to source_data
   python scripts/render_figures.py --source regenerated_main/source_data --output regenerated_main/figures --main-only
   Recompute all 80 uniform-cone sign assays using only packaged weights:
   python scripts/reanalyze_focused_run.py --run checkpoints supporting_checkpoints --data-dir ../data --output regenerated_functional --scope all --models untrained classify --compare-to source_data
   This evaluates the declared float32 uniform L/M/S perturbations at the
   center of an 81-pixel canvas using pre-ReLU conv1 responses and strict
   S*(L+M)<0 signs; no opponent threshold or perceptual calibration is used.

   For fresh training outputs substitute --run ../reruns/focused and choose
   another new --output. The analyzer recomputes null thresholds, weight
   scores, spatial responses, fixed-weight probes, and functional assays.
   Held-out task scores, decoders, learning losses, and production native-gray
   summaries come from that same run's native experiment JSON, produced by
   the training worker. No reference outcome table supplies these values.
   --compare-to is an optional audit against published outcomes, not an
   input to calculations; omit it when studying backend differences.
   A seed subset produces descriptive subset figures with its actual n,
   never replacement full-cohort inferential results.

5. Recreate scene allocations for the sensitivity configurations if needed:
   python scripts/prepare_partitions.py --data-dir ../data --output ../data/partitions
   This verifies source scene hashes and exact per-scene sampled spectra,
   then rearranges those same blocks; it does not draw new scene samples.
   python scripts/run_training.py --data-dir ../data --partition-data ../data/partitions --output ../reruns/sensitivity --scope sensitivity --device mps
   Append --execute only to perform training. Relative scene links stay within
   this project's data tree. To run all 480 configurations, use --scope all.
   The additional 260 configurations in configs/controls reproduce the
   retained padding/noise and support45 comparisons. To run every condition
   needed by the complete four contrast families (740 configurations):
   python scripts/run_training.py --data-dir ../data --partition-data ../data/partitions --output ../reruns/complete --scope everything --device mps --execute
   python scripts/reanalyze_focused_run.py --run ../reruns/complete --data-dir ../data --output regenerated_complete --scope everything --require-complete-contrasts
   python scripts/render_figures.py --source regenerated_complete/source_data --output regenerated_complete/figures
   Reanalysis uses two CPU compute threads and never retrains a model. The
   fixed contrast definitions and bootstrap seed are in protocol/. All 36
   tests retain their complete Holm families (8/4/16/8). Missing conditions
   or seeds are reported in incomplete_contrast_families.json; no reduced
   family is silently substituted. --require-complete-contrasts fails if any
   family is incomplete. Undefined calibration remains missing throughout.

6. Regenerate the complete 30-seed mechanistic/control cohort separately.
   These commands are substantial training, not required for replotting:
   PYTHONPATH=code python -m revision.build_queue --project code --data-dir ../data --output ../reruns/mechanistic --backend mps --seeds 30
   PYTHONPATH=code python -m revision.queue run --output ../reruns/mechanistic/queue --manifest ../reruns/mechanistic/manifest.json --workdir code --threads 2 --cpu-cores 1.5 --memory-gib 4 --gpu
   For CPU training select --backend cpu and omit --gpu. After the full run,
   recompute its own fixed-weight and padding diagnostics before analysis:
   mkdir -p ../reruns/mechanistic_diagnostics
   cp code/reproducibility/scale_diagnostics/protocol.json code/reproducibility/scale_diagnostics/precision_protocol.json ../reruns/mechanistic_diagnostics/
   python code/reproducibility/scale_diagnostics/run_scale_diagnostics.py --run ../reruns/mechanistic --runtime code --data-dir ../data --output ../reruns/mechanistic_diagnostics
   python code/reproducibility/scale_diagnostics/check_identity_precision.py --run ../reruns/mechanistic --runtime code --data-dir ../data --output ../reruns/mechanistic_diagnostics
   python code/reproducibility/scale_diagnostics/summarize_diagnostics.py --input ../reruns/mechanistic_diagnostics --output ../reruns/mechanistic_diagnostics
   python code/scripts/reanalyze.py --run ../reruns/mechanistic --output ../reruns/mechanistic_analysis --data-dir ../data --raw-decoding --diagnostics ../reruns/mechanistic_diagnostics
   This computes new-run statistics and the mechanistic figure set.
   Export a complete fresh run for the current final paper renderers:
   python scripts/export_mechanistic_run.py --run ../reruns/mechanistic --analysis ../reruns/mechanistic_analysis --diagnostics ../reruns/mechanistic_diagnostics --output ../reruns/mechanistic_bundle
   python scripts/reanalyze_mechanistic.py --source ../reruns/mechanistic_bundle --output ../reruns/mechanistic_statistics
   python scripts/render_induction.py --source ../reruns/mechanistic_bundle --analysis ../reruns/mechanistic_statistics --output ../reruns/mechanistic_induction
   python paper/visual_guides/render_results_overview.py --focused-source regenerated_complete/source_data --mechanistic-source ../reruns/mechanistic_bundle --output ../reruns/overview --validation ../reruns/overview_checks
   python paper/visual_guides/render_methods_foundations.py --prepared-data ../data/prepared --output ../reruns/methods
   The exporter requires the complete 30-seed scientific design, verifies
   completed jobs and input identities, and records every source hash.
   Never pair new training with frozen published diagnostics. Protocols are
   copied before execution and hash recorded; no retained output is replaced.

Provenance
source_data/manifest.json records source analysis/protocol SHA256 identifiers,
the selected conditions, the eight-scene allocations, and exported table
hashes. Absolute source-run paths inside copied historical JSON are provenance;
the regeneration commands resolve local files or explicit CLI paths.
Frozen source-data filenames, JSON keys, hashes, and scientific condition IDs
are retained to preserve traceability; their historical names do not indicate
a separate obsolete implementation. The active code serves this manuscript.

The 2026-12-05 end-to-end audit rebuilt the raw-data preparation and replayed 24 model or
control records: 19 full training runs (18 Adam and one 300-generation
evolutionary run) and five untrained controls. Weights and scientific outputs
matched exactly in the recorded MPS environment. This is representative
full-training verification, not retraining of every historical seed. See
REPRODUCTION_AUDIT.txt for the scope and limitations of the audit.

Version 0.6.0 contains the final scientific implementation, evidence, all
manuscript figure renderers, the complete data-generation workflow, and a
separate retained-evidence reanalysis command.
Package organization and entry-point names are simplified; the scientific
calculations and retained outcomes are unchanged. Historical training
environment versions and source identifiers remain unchanged for provenance.
PACKAGE_SHA256.json covers the released repository files except itself.
