"""Build report assets after independently checking the committed benchmark."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "outputs/results"
MEAN = RESULTS / "hybrid_fql_cube_task5_seed0_1m"
MIN = RESULTS / "conservative_hybrid_fql_cube_task5_seed0_1m"
COMPARISON = RESULTS / "conservative_hybrid_fql_cube_task5_seed0_1m_comparison"
KS = (1, 2, 4, 8, 16, 32)
METRICS = ("episodic_return", "success")
BLUE, GOLD, GRAY = "#075781", "#A58A50", "#7894A5"


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_episodes(directory):
    rows = read(directory / "per_episode.csv")
    assert len(rows) == 600
    assert len({(int(row["k"]), int(row["seed"])) for row in rows}) == 600
    arrays = {}
    for count in KS:
        selected = sorted((row for row in rows if int(row["k"]) == count),
                          key=lambda row: int(row["seed"]))
        assert [int(row["seed"]) for row in selected] == list(range(100))
        arrays[count] = np.array([[float(row[key]) for key in METRICS] for row in selected])
        assert np.isfinite(arrays[count]).all()
        assert set(arrays[count][:, 1]) <= {0.0, 1.0}
    return rows, arrays


def main():
    generated, figures = HERE / "generated", HERE / "figures"
    generated.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    mean_rows, mean = load_episodes(MEAN)
    min_rows, minimum = load_episodes(MIN)
    summaries = [json.loads((path / "summary.json").read_text()) for path in (MEAN, MIN)]
    for key in ("checkpoint_sha256", "training_seed", "task", "upstream_commit", "seed",
                "counts", "environment_seeds", "episode_action_rng", "episodes_per_count",
                "evaluation_order", "warmup_actions_per_count", "latency_scope"):
        assert summaries[0][key] == summaries[1][key], key
    np.testing.assert_array_equal(mean[1], minimum[1])

    table_rows = read(COMPARISON / "metrics.csv")
    assert len(table_rows) == 12
    metrics = {}
    for row in table_rows:
        method, count = row["reduction"], int(row["k"])
        source_rows, array = (mean_rows, mean[count]) if method == "mean" else (min_rows, minimum[count])
        selected = [r for r in source_rows if int(r["k"]) == count]
        lengths = np.array([int(r["episode_length"]) for r in selected])
        latency = np.average([float(r["inference_mean_ms"]) for r in selected], weights=lengths)
        np.testing.assert_allclose(
            [float(row[k]) for k in ("episodic_return", "success_rate", "return_std", "inference_mean_ms")],
            [array[:, 0].mean(), array[:, 1].mean(), array[:, 0].std(ddof=1), latency],
            rtol=1e-12, atol=1e-12,
        )
        assert int(row["episodes_completed"]) == 100
        assert int(row["actions_timed"]) == int(lengths.sum())
        metrics[method, count] = row

    draws = np.random.default_rng(2026).integers(100, size=(10000, 100))
    interval_rows = read(COMPARISON / "intervals.csv")
    assert len(interval_rows) == 36
    estimates = {}
    for row in interval_rows:
        count, contrast, metric = int(row["k"]), row["contrast"], row["metric"]
        difference = {
            "min_vs_mean": minimum[count] - mean[count],
            "min_vs_original": minimum[count] - mean[1],
            "mean_vs_original": mean[count] - mean[1],
        }[contrast][:, METRICS.index(metric)]
        lower, upper = np.percentile(difference[draws].mean(axis=1), (2.5, 97.5))
        estimate = (float(difference.mean()), float(lower), float(upper))
        np.testing.assert_allclose(estimate, [float(row[k]) for k in ("mean", "lower", "upper")],
                                   rtol=1e-10, atol=1e-10)
        assert int(row["n_pairs"]) == 100
        estimates[count, contrast, metric] = estimate

    table = [r"\begin{tabular}{@{}rrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Return} & \multicolumn{2}{c}{Success (\%)} & \multicolumn{2}{c}{Latency (ms)} \\",
             r"$K$ & Mean Q & Min Q & Mean Q & Min Q & Mean Q & Min Q \\", r"\midrule"]
    for count in KS:
        a, b = metrics["mean", count], metrics["min", count]
        values = [f"${float(row['episodic_return']):.2f}$" for row in (a, b)]
        values += [f"{100 * float(row['success_rate']):.0f}" for row in (a, b)]
        values += [f"{float(row['inference_mean_ms']):.3f}" for row in (a, b)]
        table.append(f"{count} & " + " & ".join(values) + r" \\")
    table += [r"\bottomrule", r"\end{tabular}"]
    (generated / "benchmark_table.tex").write_text("\n".join(table) + "\n")

    macro_values, macro_lines = {}, []

    def add(name, values, precision=2, scale=1, signed=True):
        values = [float(v) * scale for v in values]
        number = lambda value: f"{value:+.{precision}f}" if signed else f"{value:.{precision}f}"
        macro_values[name] = values
        macro_lines.append("\\newcommand{\\" + name + "}{\\ensuremath{" + number(values[0]) + "}}")
        if len(values) == 3:
            macro_lines.append("\\newcommand{\\" + name + "CI}{$[" + number(values[1]) + r",\," + number(values[2]) + "]$}")

    for name, count, contrast, metric in (
        ("BenchmarkMeanTwoGain", 2, "mean_vs_original", "episodic_return"),
        ("BenchmarkMinTwoGain", 2, "min_vs_original", "episodic_return"),
        ("BenchmarkTwoMinMean", 2, "min_vs_mean", "episodic_return"),
        ("BenchmarkMeanThirtyTwoSuccess", 32, "mean_vs_original", "success"),
        ("BenchmarkMinThirtyTwoSuccess", 32, "min_vs_original", "success"),
        ("BenchmarkThirtyTwoMinMean", 32, "min_vs_mean", "episodic_return"),
        ("BenchmarkThirtyTwoMinMeanSuccess", 32, "min_vs_mean", "success"),
    ):
        add(name, estimates[count, contrast, metric], precision=0 if metric == "success" else 2,
            scale=100 if metric == "success" else 1)
    add("BenchmarkBaselineReturn", [metrics["mean", 1]["episodic_return"]], signed=False)
    add("BenchmarkBaselineSuccess", [metrics["mean", 1]["success_rate"]], precision=0, scale=100, signed=False)
    for method, label in (("mean", "Mean"), ("min", "Min")):
        for count, word in ((1, "One"), (2, "Two"), (32, "ThirtyTwo")):
            add(f"Benchmark{label}{word}Latency", [metrics[method, count]["inference_mean_ms"]],
                precision=3, signed=False)
    add("BenchmarkMeanTwoLatencyRatio", [float(metrics["mean", 2]["inference_mean_ms"]) /
        float(metrics["mean", 1]["inference_mean_ms"])], precision=1, signed=False)
    (generated / "benchmark_macros.tex").write_text("\n".join(macro_lines) + "\n")

    plt.rcParams.update({"font.size": 8.2, "axes.titlesize": 8.5, "legend.fontsize": 8,
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.05), layout="constrained")
    x = np.arange(5)
    for axis, metric, scale, ylabel in zip(
        axes, METRICS, (1, 100), ("Return difference", "Success difference (pp)"), strict=True
    ):
        axis.axhline(0, color=GRAY, ls="--", lw=0.9)
        for offset, contrast, label, color, marker in (
            (-0.09, "mean_vs_original", "Mean Q", BLUE, "o"),
            (0.09, "min_vs_original", "Min Q", GOLD, "s"),
        ):
            values = np.array([estimates[count, contrast, metric] for count in KS[1:]]) * scale
            axis.errorbar(x + offset, values[:, 0],
                          yerr=[values[:, 0] - values[:, 1], values[:, 2] - values[:, 0]],
                          fmt=marker, ms=3.5, capsize=3, color=color, label=label, lw=1.1)
        axis.set_xticks(x, labels=KS[1:])
        axis.set(xlabel="Candidate count $K$", ylabel=ylabel)
        axis.grid(axis="y", alpha=0.13)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    for suffix in ("pdf", "png"):
        fig.savefig(figures / f"benchmark_paired.{suffix}", dpi=200)
    plt.close(fig)

    sources = [path / name for path in (MEAN, MIN) for name in ("per_episode.csv", "summary.json")]
    sources += [COMPARISON / "metrics.csv", COMPARISON / "intervals.csv"]
    provenance = dict(
        task=summaries[0]["task"], training_seed=summaries[0]["training_seed"],
        checkpoint_sha256=summaries[0]["checkpoint_sha256"], upstream_commit=summaries[0]["upstream_commit"],
        sources=[dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in sources],
        checks=dict(episode_rows=1200, metric_rows=12, interval_rows=36,
                    identical_k1=True, shared_manifest=True, independent_recalculation="passed"),
        bootstrap=dict(resamples=10000, seed=2026, resampling_unit="paired evaluation seed",
                       interval="pointwise 95% percentile", multiple_comparison_adjustment=False),
        estimates={f"{k}:{c}:{m}": list(v) for (k, c, m), v in estimates.items()},
        macro_values=macro_values,
        versions=dict(numpy=np.__version__, matplotlib=matplotlib.__version__),
        scope="One task and one trained checkpoint; no training or trajectory replay performed.",
    )
    (generated / "benchmark_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance["checks"]))


if __name__ == "__main__":
    main()
