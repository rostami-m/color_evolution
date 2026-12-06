# Reproduce the visual guides

These scripts draw the seven Methods diagrams and the descriptive Results overview added for readability. They do not train models, change retained results, or replace the complete scientific reanalysis. The scientific release remains version 0.4.0 (`visionresearch-three-size-20261205`). The rendering scripts are identified by the separate `visionresearch-visual-guides-20261206` tag.

From the repository root, in the environment installed using the repository README:

```bash
python paper/visual_guides/render_methods_foundations.py --output generated/visual_guides
python paper/visual_guides/render_methods_assays.py --output generated/visual_guides
python paper/visual_guides/render_results_overview.py --source . --output generated/visual_guides --validation generated/visual_guides_audit
```

The first renderer imports the released spectral functions and model class, verifies cone normalization and parameter counts, and draws the source-to-LMS pipeline, three spatial configurations, and network. The single retained training-bank spectrum in `visual_guide_sources/spectral_example.json` illustrates rendering only; its source checksum and index are recorded. It is not a representative sample or a new research result.

The second renderer draws distinct opponent assays, signed induction and explicit antagonistic readout, spatial access and utility comparisons, and the seed-level inference/reproduction workflow. Weight maps and process arrows are conceptual; access masks are computed from geometry. Display colors are schematic and do not depict inferred human percepts.

The third renderer reads the retained per-model records and summary tables, checks their source hashes and all 20 plotted means, and records finite seed identities and denominators. The 20-seed size-comparison and 30-seed mechanistic/control cohorts remain separate. It adds no inferential tests or error bars. CSV/JSON outputs preserve figure provenance.

Outputs are vector PDFs, PNG previews, and validation/source records. Full size sensitivity and all existing signed-induction figures remain available through the scientific release's original rendering commands.
