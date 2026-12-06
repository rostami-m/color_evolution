# Color perception as a task-driven strategy

Final reproduction code and evidence for **Color perception as a task-driven strategy: opponency, constancy, and contextual induction from learning on natural spectra**, software version **0.6.0**.

The study tests 9×9, 15×15, and 27×27 center–surround configurations, with targets of 3×3, 5×5, and 9×9 pixels. Common-probe, native-geometry, fixed-weight, and dilated-support comparisons distinguish changes in learned weights from changes in spatial access. Readout controls distinguish local assimilation from global contrast responses.

The size comparisons use 20 paired seeds per condition; mechanistic and task controls use a separate 30-seed cohort. The cohorts are not pooled. Complete five-size sensitivity and padding/noise controls are included, along with inconclusive and adverse findings. Pixel sizes are not calibrated biological receptive fields, and nominal opponent probes also vary model luminance.

## Generate the experimental data and figures

Use Python 3.10 or later on macOS or Linux. Install from the repository root, then inspect the full plan:

```bash
python -m pip install -e ./code
python scripts/generate_data.py --data-dir ../color_data --output ../color_run --device cpu
```

Add `--execute` to download/prepare the eight source scenes, train all declared configurations, measure the new networks, compute statistics, and render all 12 figures:

```bash
python scripts/generate_data.py --data-dir ../color_data --output ../color_run --device cpu --execute
```

This is the complete data-generation route. It trains the 740 size/control configurations (2,960 model/control records) and the separate 30-seed mechanistic/control cohort (6,870 model/control records). Newly generated weights, measurements, diagnostics, and statistics supply the figures. Packaged outcome tables and checkpoints are not inputs. This is substantial computation; it is not a 49-second training run.

Training runs sequentially, capped by default at 1.5 CPU cores, two compute threads, and 4 GiB worker memory. Post-run analysis uses at most two compute threads. Choose `--device mps` for Apple GPU training; CUDA training is not implemented. Resume the same command with `--resume`, adding `--retry-failed` if needed. Resume checks frozen code, environment, inputs, and completed outputs. Resource settings must stay the same. `workflow.json` records commands, logs, hashes, and completion status. `--stop-after prepare_partitions` allows a preparation-only check and explicitly records an incomplete workflow.

Final figure PDFs/PNGs are in `color_run/figures/`. Their generated data are in `color_run/analysis/sizes/source_data/`, `color_run/data/mechanistic/`, and `color_run/analysis/`. Training outputs remain in `color_run/runs/`. The separate cohorts and complete contrast families are preserved. New results may differ across hardware or library versions; published measurements are never substituted for missing or different new results.

## Reanalyze the retained evidence quickly

```bash
python scripts/reproduce_paper.py --output generated/paper
```

This separate command verifies supplied checkpoints and measurements and regenerates the published analyses and all 12 figures on CPU, without training or source-scene downloads. The recorded 49.3-second check applies only to this route.

See [README.txt](README.txt) for individual preparation, training, measurement, and analysis commands, and [REPRODUCTION_AUDIT.txt](REPRODUCTION_AUDIT.txt) for executed checks and their limits.

## Files and verification

- [paper/](paper/): the manuscript, compiled PDF, and figures, including all Methods and control analyses in the article body.
- [code/](code/): model, training, probe, and mechanistic analysis implementation.
- [scripts/](scripts/): complete-paper regeneration, size-study training, and independent numerical checks.
- [paper/visual_guides/](paper/visual_guides/): explanatory diagrams and the data-based Results overview.
- [configs/](configs/): all 740 size-comparison and control configurations.
- [source_data/](source_data/): per-model measurements, statistical definitions, source hashes, and compact records for the 30-seed cohort.
- [checkpoints/](checkpoints/) and [supporting_checkpoints/](supporting_checkpoints/): selected weights for checkpoint and uniform-cone verification.
- [REPRODUCTION_AUDIT.txt](REPRODUCTION_AUDIT.txt): verification already executed, with its limits.
- [PACKAGE_SHA256.json](PACKAGE_SHA256.json): package integrity manifest.
- [requirements-reference.txt](requirements-reference.txt): tested environment versions.

The raw source scenes are distributed by their investigators and are not included here. Commands requiring them take an explicit prepared-data directory. Analyses of newly trained models never substitute published outcomes for missing results.

The original scientific audit rebuilt all 11 prepared arrays, recalculated the reported statistics and complete contrast families, and replayed 19 full training runs plus five initialization controls. Those representative replays matched exactly in the reference Apple MPS environment. Every historical seed was not retrained, and exact equality across hardware or library versions is not promised. The data-generation update additionally passed twelve full CPU training runs and four initialization controls; a copy without saved outcomes regenerated their measurements and a figure. Its complete mechanistic measurement/export route also reproduced 42,014 numerical values from existing trained models. See the audit for the distinction between fresh training and saved-model checks.

## Version and citation

The paper's code link is this repository: <https://github.com/rostami-m/color_evolution>. The complete final package is archived as [`visionresearch-data-generation-20261206`](https://github.com/rostami-m/color_evolution/tree/visionresearch-data-generation-20261206), version **0.6.0**, including the scientific code, evidence, manuscript, and figure scripts.

Please cite the paper and identify the release tag when using these results. Metadata is in [CITATION.cff](CITATION.cff). Software is distributed under the [MIT License](LICENSE); external source data retain their original terms.
