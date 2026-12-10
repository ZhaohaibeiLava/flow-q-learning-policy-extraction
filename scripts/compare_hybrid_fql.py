"""Compare paired mean-Q and min-Q evaluations of the same FQL checkpoint."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.ticker import PercentFormatter

from config import BOOTSTRAP_SEED, RESAMPLES
from scripts.analyze_results import csv_rows, plt, save
from scripts.bootstrap_hybrid_fql import BASELINE, METRICS, load_pairs
from src.evaluation import bootstrap

CONTRASTS = (
    ("min_vs_mean", "Min Q − Mean Q", "#6c4b99"),
    ("min_vs_original", "Min Q − Original", "#b45928"),
    ("mean_vs_original", "Mean Q − Original", "#126781"),
)


def plot_intervals(rows, counts, figures):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    x = np.arange(len(counts) - 1)
    for ax, metric, scale, label in zip(
        axes, METRICS, (1, 100), ("Episodic return difference", "Success rate difference (pp)"),
        strict=True,
    ):
        ax.axhline(0, color="0.4", ls="--", lw=1)
        for offset, (contrast, legend, color) in zip((-.19, 0, .19), CONTRASTS, strict=True):
            selected = [row for row in rows if row["contrast"] == contrast and row["metric"] == metric
                        and row["k"] != BASELINE]
            mean, lo, hi = (scale * np.array([row[key] for row in selected])
                            for key in ("mean", "lower", "upper"))
            ax.errorbar(x + offset, mean, [mean - lo, hi - mean],
                        fmt="o", ms=4, capsize=3, color=color, label=legend)
        ax.set_xticks(x, labels=counts[1:])
        ax.set(xlabel="Candidate count K", ylabel=label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    save(fig, figures, "paired_differences")


def plot_metrics(metrics, counts, figures):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for ax, metric, ylabel in zip(
        axes, ("episodic_return", "success_rate", "inference_mean_ms"),
        ("Mean episodic return", "Success rate", "Mean latency (ms / action)"),
        strict=True,
    ):
        for method, label, color in (("mean", "Hybrid FQL (mean Q)", "#126781"),
                                      ("min", "Conservative Hybrid FQL (min Q)", "#b45928")):
            values = [row[metric] for row in metrics if row["reduction"] == method]
            ax.plot(counts, values, "o-", color=color, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks(counts, labels=counts)
        ax.set(xlabel="Candidate count K", ylabel=ylabel)
        if metric == "success_rate":
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    save(fig, figures, "policy_comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mean_run")
    parser.add_argument("min_run")
    args = parser.parse_args()
    for name in (args.mean_run, args.min_run):
        if name in {"", ".", ".."} or Path(name).name != name:
            parser.error("Provide single directory names")
    source = Path("outputs/results")
    mean_path, min_path = source / args.mean_run, source / args.min_run
    mean, minimum = (json.loads((path / "summary.json").read_text())
                     for path in (mean_path, min_path))
    for key in ("checkpoint_sha256", "training_seed", "task", "upstream_commit", "seed", "counts",
                "environment_seeds", "episode_action_rng", "episodes_per_count",
                "evaluation_order", "warmup_actions_per_count", "latency_scope"):
        if mean[key] != minimum[key]:
            raise ValueError(f"Evaluations differ in {key}")
    if mean.get("critic_reduction", "mean") != "mean" or minimum["critic_reduction"] != "min":
        raise ValueError("Expected a mean-Q run followed by a min-Q run")
    counts = sorted(mean["counts"])
    seeds = sorted(mean["environment_seeds"])
    if counts[0] != BASELINE or len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Expected K=1 and at least two distinct paired seeds")
    a, b = (load_pairs(path, counts, seeds) for path in (mean_path, min_path))
    np.testing.assert_array_equal(a[BASELINE], b[BASELINE])
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(seeds), size=(RESAMPLES, len(seeds)))
    rows = []
    for count in counts:
        for (contrast, _, _), differences in zip(
            CONTRASTS, (b[count] - a[count], b[count] - a[BASELINE], a[count] - a[BASELINE]),
            strict=True,
        ):
            estimate, (lower, upper) = bootstrap(differences, draws)
            rows.extend(dict(k=count, contrast=contrast, metric=metric, n_pairs=len(seeds),
                             mean=estimate[i], lower=lower[i], upper=upper[i])
                        for i, metric in enumerate(METRICS))

    metrics = [dict(reduction=reduction, **{k: v for k, v in row.items() if k != "episodes"})
               for reduction, run in (("mean", mean), ("min", minimum))
               for row in sorted(run["results"], key=lambda row: row["k"])]
    run_id = f"{args.min_run}_comparison"
    results, figures = source / run_id, Path("outputs/figures") / run_id
    for directory in (results, figures):
        directory.mkdir(parents=True, exist_ok=True)
    csv_rows(results / "intervals.csv", rows)
    csv_rows(results / "metrics.csv", metrics)
    manifest = dict(mean_source=str(mean_path), min_source=str(min_path), task=mean["task"],
                    training_seed=mean["training_seed"], checkpoint_sha256=mean["checkpoint_sha256"],
                    evaluation_seeds=seeds, counts=counts, bootstrap_seed=BOOTSTRAP_SEED,
                    resamples=RESAMPLES, interval="pointwise 95% percentile", success_unit="proportion",
                    latency="descriptive, measured in separate evaluation sessions")
    (results / "config.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plot_intervals(rows, counts, figures)
    plot_metrics(metrics, counts, figures)
    print(f"Saved {len(rows)} contrasts from {len(seeds)} paired seeds to {results}")


if __name__ == "__main__":
    main()
