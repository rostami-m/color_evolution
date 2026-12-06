# Color perception as a task-driven strategy

Final reproduction code and evidence for **Color perception as a task-driven strategy: opponency, constancy, and contextual induction from learning on natural spectra**, software version **0.5.0**.

The study tests 9×9, 15×15, and 27×27 center–surround configurations, with targets of 3×3, 5×5, and 9×9 pixels. Common-probe, native-geometry, fixed-weight, and dilated-support comparisons distinguish changes in learned weights from changes in spatial access. Readout controls distinguish local assimilation from global contrast responses.

The size comparisons use 20 paired seeds per condition; mechanistic and task controls use a separate 30-seed cohort. The cohorts are not pooled. Complete five-size sensitivity and padding/noise controls are included, along with inconclusive and adverse findings. Pixel sizes are not calibrated biological receptive fields, and nominal opponent probes also vary model luminance.

## Reproduce the paper on CPU

Use Python 3.10 or later. From this repository's root:

```bash
python -m pip install -e ./code
python scripts/reproduce_paper.py --output generated/paper
```

The single command verifies the packaged evidence, recomputes statistics from retained model records, and regenerates all **12 manuscript figures**, including the seven Methods diagrams. It uses CPU and the supplied measurements and checkpoints; a GPU and the external hyperspectral scenes are not required. Use a new output directory for each run. This route reproduces the published analyses and figures without retraining models.

For individual commands, raw-data preparation, and full retraining, see [README.txt](README.txt). Retraining uses eight external source scenes and separate size-comparison and mechanistic/control workflows. The complete size-comparison workflow contains **740 configurations**: 80 main, 400 sensitivity, and 260 additional controls. These are needed to reproduce the complete contrast families. The 30-seed mechanistic/control cohort has its own queue. Runs execute sequentially with configurable CPU and memory caps. CPU and Apple MPS are supported; CUDA training is not implemented.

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

The audit rebuilt all 11 prepared arrays, recalculated the reported statistics and complete contrast families, and replayed 19 full training runs plus five initialization controls. Those representative replays matched exactly in the reference Apple MPS environment. Every historical seed was not retrained, and exact equality across hardware or library versions is not promised.

## Version and citation

The paper's code link is this repository: <https://github.com/rostami-m/color_evolution>. The complete final package is archived as [`visionresearch-final-20261206`](https://github.com/rostami-m/color_evolution/tree/visionresearch-final-20261206), version **0.5.0**, including the scientific code, evidence, manuscript, and figure scripts.

Please cite the paper and identify the release tag when using these results. Metadata is in [CITATION.cff](CITATION.cff). Software is distributed under the [MIT License](LICENSE); external source data retain their original terms.
