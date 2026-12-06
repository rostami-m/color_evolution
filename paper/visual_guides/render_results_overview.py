#!/usr/bin/env python3
"""Render a descriptive Results guide from separate size and mechanistic cohorts.

The default verifies retained published inputs. Explicit new-run inputs compute
the same available-case summaries from that run's records and check its own
aggregate tables, without reading published outcome tables or hashes. No
hypothesis tests are added, and the two cohorts are never pooled.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "vr-visual-guides-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
DARK = "#233247"
GRAY = "#64748B"
LIGHT = "#E2E8F0"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def finite(value):
    return value is not None and value != "" and np.isfinite(float(value))


def summarize(rows, metric, cohort, condition, mode):
    seeds = [int(row["seed"]) for row in rows]
    assert len(seeds) == len(set(seeds)), (condition, mode, "duplicate seeds")
    valid = [row for row in rows if finite(row[metric])]
    assert valid, (condition, mode, metric, "no finite observations")
    return dict(cohort=cohort, condition=condition, mode=mode, metric=metric,
                mean=float(np.mean([float(row[metric]) for row in valid])),
                n=len(valid), n_total=len(rows),
                finite_seeds=sorted(int(row["seed"]) for row in valid),
                undefined_seeds=sorted(int(row["seed"]) for row in rows if not finite(row[metric])))


def source_data(source, focused_source=None, mechanistic_source=None):
    fresh = focused_source is not None or mechanistic_source is not None
    if fresh and (focused_source is None or mechanistic_source is None):
        raise ValueError('Both --focused-source and --mechanistic-source are required for a new-run overview.')
    inputs = ["source_data/network_measurements.csv", "source_data/group_summary.csv",
              "source_data/original_model_records.jsonl.gz", "code/published_results/stages/E5b.json"]
    if fresh:
        focused_source = focused_source.resolve()
        if not (focused_source / 'network_measurements.csv').is_file():
            focused_source = focused_source / 'source_data'
        mechanistic_source = mechanistic_source.resolve()
        paths = [focused_source / 'network_measurements.csv', focused_source / 'group_summary.csv',
                 mechanistic_source / inputs[2], mechanistic_source / inputs[3]]
        hashes = {str(path): sha256(path) for path in paths}
    else:
        paths = [source / name for name in inputs]
        manifest = json.loads((source / "source_data/manifest.json").read_text())
        original_manifest = json.loads((source / "source_data/original_model_records_manifest.json").read_text())
        published_manifest = json.loads((source / "code/published_results/manifest.json").read_text())
        expected = {inputs[0]: manifest["source_files"][inputs[0]],
                    inputs[1]: manifest["source_files"][inputs[1]],
                    inputs[2]: original_manifest["export_sha256"],
                    inputs[3]: published_manifest["files"]["stages/E5b.json"]}
        hashes = {name: sha256(path) for name, path in zip(inputs, paths)}
        assert hashes == expected, "A retained scientific source differs from its manifest."
    networks = read_csv(paths[0])
    saved = read_csv(paths[1])
    summaries = []
    checks = []
    points = {}
    for size in (9, 15, 27):
        for mode in ("classify", "shuffled", "untrained"):
            condition = f"S0_p{size}_d1"
            rows = [r for r in networks if r["condition"] == condition and r["mode"] == mode]
            if not fresh:
                assert sorted(int(r["seed"]) for r in rows) == list(range(60, 80))
            elif not rows:
                raise ValueError(f'Missing new-run size records for {condition}/{mode}; complete all three sizes before rendering the overview.')
            metrics = ["accuracy"] if mode != "untrained" else []
            if size == 9 and mode in ("classify", "untrained"):
                metrics += ["amplitude_opponent_count", "continuous_D"]
            if mode == "classify":
                metrics += ["common9_local_BY", "reference_gray_native_local_BY"]
            for metric in metrics:
                cohort = 'size_comparison_S0_new_run' if fresh else 'size_comparison_S0_seeds60_79'
                summary = summarize(rows, metric, cohort, condition, mode)
                match = [r for r in saved if r["condition"] == condition and r["mode"] == mode and r["metric"] == metric]
                assert len(match) == 1, (condition, mode, metric)
                discrepancy = abs(summary["mean"] - float(match[0]["mean"]))
                assert discrepancy < 1e-12 and summary["n"] == int(match[0]["n"])
                checks.append(dict(condition=condition, mode=mode, metric=metric, discrepancy=discrepancy))
                points[(size, mode, metric)] = summary
                summaries.append(summary)

    conditions = {"p9_baseline", "p27_fixed", "p9_surround_neutral", "p27_surround_neutral"}
    original = {condition: [] for condition in conditions}
    with gzip.open(paths[2], "rt") as handle:
        for line in handle:
            row = json.loads(line)
            cfg = row["config"]
            condition = cfg["condition"]
            if row["mode"] == "regress" and condition in conditions and cfg["stage"] in ("E1", "E5b"):
                original[condition].append(dict(seed=row["seed"], r2=row["performance"]["test"]["r2"]))
    stage = json.loads(paths[3].read_text())
    for size, baseline in ((9, "p9_baseline"), (27, "p27_fixed")):
        for cue, condition in (("unknown", baseline), ("neutral", f"p{size}_surround_neutral")):
            rows = original[condition]
            if not fresh:
                assert sorted(int(r["seed"]) for r in rows) == list(range(30))
            elif not rows:
                raise ValueError(f'Missing new-run mechanistic records for {condition}/regress; complete the E1 and E5b reference controls first.')
            cohort = 'mechanistic_control_new_run' if fresh else 'mechanistic_control_seeds0_29'
            summary = summarize(rows, "r2", cohort, condition, "regress")
            match = [g for g in stage["groups"] if g["condition"] == condition and g["mode"] == "regress"]
            assert len(match) == 1
            retained = match[0]["performance"]["r2"]
            discrepancy = abs(summary["mean"] - retained["mean"])
            assert discrepancy < 1e-12 and summary["n"] == retained["n"]
            checks.append(dict(condition=condition, mode="regress", metric="r2", discrepancy=discrepancy))
            points[(size, cue, "r2")] = summary
            summaries.append(summary)
    return points, summaries, hashes, checks


def clean_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(GRAY)
    ax.tick_params(colors=DARK, length=3, pad=3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=LIGHT, linewidth=.65)


def count_label(points, keys):
    counts = [points[key]['n'] for key in keys]
    return f"finite n = {min(counts)}" + (f"–{max(counts)}" if len(set(counts)) > 1 else " per point")


def padded_range(values, fraction=.18):
    values = [float(value) for value in values if np.isfinite(value)]
    low, high = min(values), max(values)
    pad = max(high-low, max(abs(low), abs(high))*.1, .01) * fraction
    return low-pad, high+pad


def render(points, output, fresh=False):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.2,
                         "axes.labelsize": 10.2, "axes.labelcolor": DARK,
                         "text.color": DARK, "xtick.labelsize": 10,
                         "ytick.labelsize": 10, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "savefig.facecolor": "white"})
    fig = plt.figure(figsize=(7.1, 7.0), facecolor="white")
    def label(x, y, letter, title, subtitle):
        fig.text(x, y, letter, fontsize=13, weight="bold", color=BLUE, va="top")
        fig.text(x + .038, y, title, fontsize=11.4, weight="bold", va="top", linespacing=1.15)
        fig.text(x, y - .071, subtitle, fontsize=10, color=GRAY, va="top", linespacing=1.15)
    sizes = (9, 15, 27)
    if fresh:
        label(.045, .975, "A", "Category performance\nacross the three sizes",
              "S0 · " + count_label(points, [(s, m, 'accuracy') for s in sizes for m in ('classify', 'shuffled')]))
        label(.535, .975, "B", "Two opponent metrics\nfor compact 9 × 9 models",
              "S0 · " + count_label(points, [(9, m, t) for m in ('classify', 'untrained') for t in ('amplitude_opponent_count', 'continuous_D')]))
        label(.045, .510, "C", "Illuminant estimation\nwith two reference conditions",
              "Mechanistic · " + count_label(points, [(s, c, 'r2') for s in (9,27) for c in ('unknown', 'neutral')]))
        label(.535, .510, "D", "Contextual response\nunder two probe geometries",
              "S0 · " + count_label(points, [(s, 'classify', t) for s in sizes for t in ('common9_local_BY', 'reference_gray_native_local_BY')]))
    else:
        label(.045, .975, "A", "Category learning remains useful\nacross the three sizes", "Size comparison · S0 · n = 20 per point")
        label(.535, .975, "B", "Two opponent metrics answer\ndifferent questions", "Compact 9 × 9 · S0 · n = 20 per bar")
        label(.045, .510, "C", "A neutral reference improves\nilluminant estimation", "Mechanistic/control cohort · n = 30")
        label(.535, .510, "D", "Probe geometry changes the\nmean contextual response", "Size comparison · finite n = 19, 20, 19")
    x = np.arange(3)
    ax = fig.add_axes([.115, .660, .325, .190])
    clean_axes(ax)
    for mode, color, marker, name in (("classify", BLUE, "o", "Category training"),
                                      ("shuffled", GRAY, "s", "Shuffled labels")):
        y = [points[(s, mode, "accuracy")]["mean"] for s in sizes]
        ax.plot(x, y, color=color, marker=marker, markersize=5, lw=1.7, label=name)
        for xx, yy in zip(x, y):
            if fresh:
                ax.annotate(f'{yy:.3f}', (xx,yy), xytext=(0,6 if mode=='classify' else -14),
                            textcoords='offset points', ha='center', fontsize=10, color=color)
            else:
                ax.text(xx, yy + (.014 if mode == "classify" else -.033), f"{yy:.3f}", ha="center", fontsize=10, color=color)
        if not fresh:
            ax.text(1.0, .795 if mode == "classify" else .575, name, ha="center", color=color, fontsize=10)
    ax.axhline(.5, color=GRAY, linewidth=.8, linestyle=(0, (2, 2)))
    ax.set(xlim=(-.25, 2.25), ylim=(.40, .83), xticks=x, xticklabels=["9", "15", "27"],
           yticks=[.4, .5, .6, .7, .8], ylabel="Test category accuracy", xlabel="Training patch width (pixels)")
    if fresh:
        low, high = padded_range([.5] + [points[(s,m,'accuracy')]['mean'] for s in sizes for m in ('classify', 'shuffled')], .4)
        ax.set_ylim(min(low,.4), max(high,.83))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
        ax.legend(frameon=False, fontsize=8, loc='best', handlelength=1.4)

    for left, metric, title, ymax, ticks in ((.585, "amplitude_opponent_count", "Amplitude count", 4.2, [0, 2, 4]),
                                           (.817, "continuous_D", "Normalized D", .19, [0, .08, .16])):
        ax = fig.add_axes([left, .660, .14, .190])
        clean_axes(ax)
        vals = [points[(9, mode, metric)]["mean"] for mode in ("untrained", "classify")]
        if fresh:
            ymax=max(ymax, max(vals)*1.25)
        ax.bar([0, 1], vals, color=[GRAY, BLUE], width=.58)
        for xx, yy in enumerate(vals):
            ax.text(xx, yy + ymax * .045, f"{yy:.2f}" if metric == "amplitude_opponent_count" else f"{yy:.3f}", ha="center", fontsize=10)
        ax.set(ylim=(0, ymax), yticks=ticks, xticks=[0, 1], xticklabels=["Init.", "Trained"])
        ax.set_title(title, fontsize=10.2, pad=5)
        ax.tick_params(axis="x", labelrotation=25)
        if fresh:
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))

    ax = fig.add_axes([.115, .155, .325, .240])
    clean_axes(ax)
    for size, color, marker, offset in ((9, BLUE, "o", .055), (27, ORANGE, "s", -.18)):
        y = [points[(size, cue, "r2")]["mean"] for cue in ("unknown", "neutral")]
        ax.plot([0, 1], y, color=color, marker=marker, markersize=5, lw=1.7,
                linestyle="-" if size == 9 else "--", label=f"{size} × {size}")
        for xx, yy in zip([0, 1], y):
            if fresh:
                ax.annotate(f'{yy:.3f}', (xx,yy), xytext=(6 if xx==0 else -6,6 if size==9 else -14),
                            textcoords='offset points', ha='left' if xx==0 else 'right', fontsize=10, color=color)
            else:
                ax.text(xx + (.035 if xx == 0 else -.035), yy + offset, f"{yy:.3f}", ha="left" if xx == 0 else "right", color=color, fontsize=10)
    ax.axhline(0, color=GRAY, linewidth=.8, linestyle=(0, (2, 2)))
    ax.set(xlim=(-.15, 1.15), ylim=(-.75, 1.2), xticks=[0, 1], xticklabels=["Unknown\nsurround", "Neutral\nreference"],
           yticks=[-.5, 0, .5, 1], ylabel="Test temperature R²")
    ax.legend(frameon=False, loc="upper left", fontsize=10, handlelength=1.6, borderaxespad=.1)
    if fresh:
        ax.set_ylim(*padded_range([0,1] + [points[(s,c,'r2')]['mean'] for s in (9,27) for c in ('unknown','neutral')], .28))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))

    ax = fig.add_axes([.605, .155, .30, .240])
    clean_axes(ax)
    for metric, color, marker in (("common9_local_BY", BLUE, "o"), ("reference_gray_native_local_BY", ORANGE, "s")):
        y = [points[(s, "classify", metric)]["mean"] for s in sizes]
        ax.plot(x, y, color=color, marker=marker, markersize=5, lw=1.7,
                linestyle="-" if metric == "common9_local_BY" else "--",
                label='Common 9 × 9 probe' if metric == 'common9_local_BY' else 'Native-size probe')
    if not fresh:
        ax.text(1.1, .061, "Common 9 × 9 probe", color=BLUE, fontsize=10, ha="center")
        ax.text(1.1, .010, "Native-size probe", color=ORANGE, fontsize=10, ha="center")
    ax.set(xlim=(-.25, 2.25), ylim=(0, .071), xticks=x, xticklabels=["9", "15", "27"],
           yticks=[0, .02, .04, .06], ylabel="Signed local BY response", xlabel="Training patch width (pixels)")
    if fresh:
        ax.set_ylim(*padded_range([0] + [points[(s,'classify',t)]['mean'] for s in sizes for t in ('common9_local_BY','reference_gray_native_local_BY')], .3))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.legend(frameon=False, fontsize=8, loc='best', handlelength=1.4)
    fig.add_artist(FancyBboxPatch((.035, .018), .93, .055, transform=fig.transFigure,
                                boxstyle="round,pad=.009,rounding_size=.008", facecolor="#F1F5F9", edgecolor="none", zorder=-1))
    fig.text(.055, .058, "Descriptive seed means; the two cohorts remain separate.", fontsize=10, va="top")
    fig.text(.055, .035, "Positive BY denotes assimilation. Different endpoints measure different properties.", fontsize=10, va="top")
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "results_overview.pdf", metadata={"Title": "A visual guide to the new-run Results" if fresh else "A visual guide to the retained Results", "Creator": Path(__file__).name, "CreationDate": None, "ModDate": None})
    fig.savefig(output / "results_overview.png", dpi=220)
    plt.close(fig)


def main():
    script = Path(__file__).resolve()
    package_candidates = [candidate for ancestor in script.parents
                          for candidate in (ancestor / "reproducibility", ancestor)
                          if (candidate / "source_data/network_measurements.csv").is_file()]
    default_source = package_candidates[0] if package_candidates else script.parents[1] / "reproducibility"
    root = default_source.parent if default_source.name == "reproducibility" else default_source
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=default_source,
                        help="Retained package root, or its source_data directory")
    parser.add_argument('--focused-source', type=Path,
                        help='New focused-run analysis root or source_data directory. Requires --mechanistic-source; no published outcome table is read.')
    parser.add_argument('--mechanistic-source', type=Path,
                        help='Bundle exported by export_mechanistic_run.py. Requires --focused-source.')
    parser.add_argument("--output", type=Path, default=root / "paper/revision_figures")
    parser.add_argument("--validation", type=Path, default=root / "validation/visual_guides")
    args = parser.parse_args()
    fresh = args.focused_source is not None or args.mechanistic_source is not None
    if fresh and (args.focused_source is None or args.mechanistic_source is None):
        parser.error('Supply both --focused-source and --mechanistic-source for a new-run overview.')
    if (args.source / "network_measurements.csv").is_file():
        args.source = args.source.parent
    points, summaries, hashes, checks = source_data(args.source, args.focused_source, args.mechanistic_source)
    render(points, args.output, fresh=fresh)
    args.validation.mkdir(parents=True, exist_ok=True)
    metadata = {"kind": "descriptive_results_overview", "no_new_hypothesis_tests": True,
                "source_mode": "explicit_new_run" if fresh else "retained_published_data",
                "mean_comparison": "this run's aggregate tables" if fresh else "retained published aggregate tables",
                "inputs_sha256": hashes, "source_mean_checks": checks,
                "n_checks": len(checks), "maximum_mean_discrepancy": max(c["discrepancy"] for c in checks),
                "cohorts_pooled": False,
                "uncertainty": "No error bars; consult this run's separate inferential analyses." if fresh else "No error bars; see full Results for inferential analyses.",
                "means": summaries,
                "figure_sha256": {name: sha256(args.output / name) for name in ("results_overview.pdf", "results_overview.png")}}
    (args.validation / "results_overview_validation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.output / "results_overview_source.json").write_text(json.dumps({"source_hashes": hashes, "means": summaries}, indent=2) + "\n")
    with (args.output / "results_overview_source.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        for row in summaries:
            writer.writerow({k: ";".join(map(str, v)) if isinstance(v, list) else v for k, v in row.items()})
    print(json.dumps({"figure": str(args.output / "results_overview.pdf"), "source_checks_passed": len(checks),
                      "maximum_discrepancy": metadata["maximum_mean_discrepancy"]}))


if __name__ == "__main__":
    main()
