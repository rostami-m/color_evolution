# Reproduction levels and historical chain

The active README describes direct regeneration of the complete 1,180-job study. This document covers the earlier production → pilot → confirmation → expansion chain. All commands are run from the repository root. Use fresh output directories, retain the same software/platform throughout this historical chain, and do not modify the code after a builder freezes its hashes. The external prepared data directory must contain the original eight scenes; scene files and checkpoints are not public repository contents.

## Public results only

```bash
python scripts/scale_bundle.py --verify --recheck
python scripts/reproduce.py --output generated
python scripts/reproduce.py --historical --output generated/historical_only
```

The first two commands check and redraw the integrated publication without raw data or fitted checkpoints. `--historical` redraws the original two-size publication cohort, retaining its original scope. To inspect a cohort losslessly:

```bash
python scripts/scale_bundle.py --cohort scale_pilot --export ../pilot_summary.json
python scripts/scale_bundle.py --cohort scale_confirmation --export ../confirmation_summary.json
python scripts/scale_bundle.py --cohort scale_expansion --export ../expansion_summary.json
```

Export destinations must be new files. Each cohort keeps its own protocol, seeds, records and inferential status; exporting never pools outcomes.

## Original production

```bash
python -m revision.prepare_data --data-dir ../color_data
python -m revision.build_queue --project . --data-dir ../color_data --output ../production_replication --backend mps
python -m revision.queue run --manifest ../production_replication/manifest.json --output ../production_replication/queue --workdir . --gpu --threads 2 --cpu-cores 1.5 --memory-gib 4
python scripts/reanalyze.py --run ../production_replication --data-dir ../color_data --output ../production_replication/postrun --raw-decoding
```

This stage has 2,443 jobs, including 13 aggregate jobs, and 6,870 model/control records. The historical follow-ups below require a completed MPS production run because their original builders enforce matching backend and environment. To recreate only the original production on CPU, follow [HISTORICAL_REPRODUCTION.md](HISTORICAL_REPRODUCTION.md); a CPU historical run cannot be substituted into the unchanged MPS follow-up builders.

The original fixed-weight diagnostic commands are in that same document. They operate on saved production checkpoints and are separate evaluations, not newly trained seed replicates. Reproduce figures from a new original-production run only with its matching diagnostics:

```bash
python scripts/reproduce.py --bundle ../production_replication/postrun --diagnostics ../production_replication/scale_diagnostics --output ../production_replication/manuscript --skip-verification
```

## Multi-size pilot

```bash
python scripts/prepare_historical_study.py --study scale_pilot --run ../pilot_replication --data-dir ../color_data --source-run ../production_replication
python scripts/intermediate_scale/queue_runner.py start --run ../pilot_replication --runtime . --workers 4 --threads 2 --cpu-cores 6 --worker-memory-gib 4 --memory-gib 32
```

Wait for all 30 jobs to complete, then:

```bash
python scripts/complete_historical_study.py --study scale_pilot --run ../pilot_replication
```

This creates 120 new model/control records for sizes 15, 21, and 45 and evaluates them alongside 80 reused 9/27-pixel records from the new production run. The analysis reports reuse explicitly. It must not be described as 200 newly trained/independent records.

## Fresh confirmation

```bash
python scripts/prepare_historical_study.py --study scale_confirmation --run ../confirmation_replication --data-dir ../color_data --source-run ../production_replication --pilot-run ../pilot_replication
python scripts/scale_confirmation/queue_runner.py start --run ../confirmation_replication --runtime . --workers 4 --threads 2 --cpu-cores 6 --worker-memory-gib 4 --memory-gib 32
```

After all 100 jobs complete:

```bash
python scripts/complete_historical_study.py --study scale_confirmation --run ../confirmation_replication
```

Seeds 30–49 are excluded from both prior configuration indexes. All five sizes are retrained, producing 400 new records. Pilot observations remain a distinct exploratory cohort.

## Noise and scene-partition expansion

```bash
python scripts/prepare_historical_study.py --study scale_expansion --run ../expansion_replication --data-dir ../color_data --source-run ../production_replication --pilot-run ../pilot_replication --confirmation-run ../confirmation_replication
python scripts/scale_expansion/queue_runner.py start --run ../expansion_replication --runtime . --workers 4 --threads 2 --cpu-cores 6 --worker-memory-gib 4 --memory-gib 32
```

After all 150 jobs complete:

```bash
python scripts/complete_historical_study.py --study scale_expansion --run ../expansion_replication
```

This creates 600 new records on seeds 50–59. Alternate partitions reconstruct and reuse exactly the same per-scene sampled spectra; they are not extra independently collected scenes. The completion pipeline separately audits regression predictions before statistical summaries. Its linear regression outputs remain unconstrained, including finite out-of-range predictions; values are not clipped to improve reported performance.

## Integrity and resuming

All builders reject an existing manifest/freeze. Queues retain finished checkpoints, restart an unfinished model from its original seed, and need explicit `--retry-failed` for recorded failures. Use the matching queue script with `status`, `pause`, `resume`, or `stop` and unchanged `--run`/`--runtime`. Resource settings affect scheduling, not experimental configurations.

Postprocessing refuses to overwrite existing audits/results. If interrupted, inspect the completed stages and invoke the remaining stage command directly; `complete_historical_study.py` shows those exact commands. Do not remove or rewrite frozen protocols, published bundles, or previous outcomes to force a rerun.

A full independently regenerated chain has not been retrained for this release. The release validates source parity, synthetic integrity guards, exact published-statistic reconstruction, full configuration generation, and actual-data partition reconstruction. Newly trained outcomes can vary with software/platform and must retain their own provenance.
