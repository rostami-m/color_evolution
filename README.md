# Color perception as a task-driven strategy

Code and reproducible results for **Color perception as a task-driven strategy: opponency, constancy, and contextual induction from learning on natural spectra**. This is the focused Vision Research study, software version **0.4.0**.

Three center–surround configurations—9×9, 15×15, and 27×27 pixels, with targets 3×3, 5×5, and 9×9 pixels—test how relative spatial support connects task learning, color organization, and contextual responses. Common-probe, native-geometry, fixed-weight, and dilated-support comparisons distinguish changes in learned weights from changes in the inputs those weights can access. The readout controls distinguish local assimilation from a global contrast response.

The size comparisons use 20 paired seeds per condition. Mechanistic and task controls use a separate 30-seed cohort. These cohorts are not pooled. Complete five-size sensitivity and the necessary padding/noise controls remain available, including inconclusive and adverse results. The model's pixel sizes are not calibrated biological receptive fields, and its nominal opponent probes also vary model luminance.

## Reproduce the paper

Use Python 3.10 or later. From this repository's root:

```bash
python -m pip install -e ./code
python scripts/render_figures.py --output generated/size_figures
python scripts/verify_checkpoint_probes.py
python scripts/verify_supporting_tables.py
python scripts/reanalyze_original.py --output generated/mechanistic_statistics
python scripts/render_original_induction.py --analysis generated/mechanistic_statistics --output generated/induction_figure
python code/scripts/reproduce.py --output generated/supporting_figures
```

These commands use packaged measurements and checkpoints; they do not require a GPU or the external hyperspectral scenes. Choose new output directories for the statistical reanalysis commands. The original source identifiers in filenames remain stable for provenance.

See [README.txt](README.txt) for the complete commands to acquire the eight source scenes, rebuild prepared data, retrain models, analyze a new run, and regenerate the figures. The 80 main configurations, 400 sensitivity configurations, and 260 additional controls total 740 configurations. Training runs sequentially, with configurable CPU and memory caps. MPS and CPU are supported; CUDA training is not implemented.

The source scenes are distributed by their investigators and are not included here. Commands that train models or recompute probes requiring the reference spectrum take an explicit prepared-data directory. A new run never substitutes published outcomes for missing results.

## Files and verification

- [paper/](paper/): the integrated manuscript, with figures and a compiled PDF. Methods, sensitivity analyses, and controls are included in the article body.
- [code/](code/): scientific implementation and mechanistic analysis scripts.
- [scripts/](scripts/): size-study reproduction and independent statistical checks.
- [configs/](configs/): the complete focused study's configurations.
- [source_data/](source_data/): per-model measurements, contrast families, source hashes, and compact records for the 30-seed cohort.
- [checkpoints/](checkpoints/) and [supporting_checkpoints/](supporting_checkpoints/): the selected weights needed for checkpoint and uniform-cone verification.
- [REPRODUCTION_AUDIT.txt](REPRODUCTION_AUDIT.txt): executed verification and its limits.
- [PACKAGE_SHA256.json](PACKAGE_SHA256.json): integrity manifest for the accompanying supplementary package.
- [requirements-reference.txt](requirements-reference.txt): tested environment versions.

The audit rebuilt all 11 prepared arrays, recalculated the reported statistics and complete contrast families, and replayed 19 full training runs plus five initialization controls. Those representative replays matched exactly on the reference Apple MPS environment. Every historical seed was not retrained, and exact equality across hardware or library versions is not promised.

## Version and citation

The paper cites the versioned release [`visionresearch-three-size-20261205`](https://github.com/rostami-m/color_evolution/tree/visionresearch-three-size-20261205). Its supplementary code archive contains the same executable package and scientific evidence. The manuscript integration of December 6, 2026 changes document organization only; the code release and numerical results are unchanged. Git history and existing tags retain earlier repository states; the current tree contains the focused study described here.

Please cite the paper and identify the release tag when using these results. Software citation metadata is in [CITATION.cff](CITATION.cff). Software is distributed under the [MIT License](LICENSE); external source data retain their original terms.
