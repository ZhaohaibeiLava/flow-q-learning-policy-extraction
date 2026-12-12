"""Reconstruct discounted episodic returns from the existing Cube evaluations.

This is a report-only analysis. It loads no agent or environment and performs no
training, rollout, trajectory replay, or critic-value estimation.
"""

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
RUNS = {
    "mean": RESULTS / "hybrid_fql_cube_task5_seed0_1m",
    "min": RESULTS / "conservative_hybrid_fql_cube_task5_seed0_1m",
}
COMPARISON = RESULTS / "conservative_hybrid_fql_cube_task5_seed0_1m_comparison"
TRAINING_CONFIG = RESULTS / "fql_cube_task5_seed0_1m/config.json"
KS = (1, 2, 4, 8, 16, 32)
GAMMA = 0.99
CONTRASTS = ("min_vs_mean", "min_vs_original", "mean_vs_original")
OLD_METRICS = ("episodic_return", "success")
BLUE, GOLD, GRAY = "#075781", "#A58A50", "#7894A5"
PRIMARY_SOURCES = [
    {
        "url": "https://raw.githubusercontent.com/seohongpark/ogbench/v1.1.0/ogbench/manipspace/envs/cube_env.py",
        "version": "ogbench v1.1.0", "lines": [26, 27, 534, 552, 623, 630],
        "verified_behavior": "The single variant has one cube; single-task reward is successes minus cube count.",
    },
    {
        "url": "https://raw.githubusercontent.com/seohongpark/ogbench/v1.1.0/ogbench/manipspace/envs/manipspace_env.py",
        "version": "ogbench v1.1.0", "lines": [26, 39, 415, 424],
        "verified_behavior": "Goal termination defaults to true; the successful transition ends the episode and reports success.",
    },
    {
        "url": "https://raw.githubusercontent.com/seohongpark/ogbench/v1.1.0/ogbench/manipspace/__init__.py",
        "version": "ogbench v1.1.0", "lines": [171, 183],
        "verified_behavior": "Cube Single single-task environments have a 200-step TimeLimit.",
    },
    {
        "url": "https://raw.githubusercontent.com/seohongpark/ogbench/v1.1.0/ogbench/relabel_utils.py",
        "version": "ogbench v1.1.0", "lines": [34, 46, 78, 84],
        "verified_behavior": "Offline rewards and masks are relabeled from success at the stored current qpos; masks are one minus all-success, rather than evaluation TimeLimit flags.",
    },
    {
        "url": "https://raw.githubusercontent.com/seohongpark/fql/e8cd16eb490332924dfa2492097219f181765933/agents/fql.py",
        "version": "fql e8cd16eb490332924dfa2492097219f181765933", "lines": [21, 35],
        "verified_behavior": "The target is reward plus discount times mask times target Q at a next action from the original one-step policy.",
    },
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_record(path):
    return {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_episodes(directory):
    rows = read_csv(directory / "per_episode.csv")
    assert len(rows) == 600
    assert len({(int(row["k"]), int(row["seed"])) for row in rows}) == 600
    assert {int(row["k"]) for row in rows} == set(KS)
    arrays = {}
    failures = 0
    for count in KS:
        selected = sorted((row for row in rows if int(row["k"]) == count),
                          key=lambda row: int(row["seed"]))
        assert [int(row["seed"]) for row in selected] == list(range(100))
        assert [int(row["episode"]) for row in selected] == list(range(100))
        returns = np.array([float(row["episodic_return"]) for row in selected])
        success = np.array([int(row["success"]) for row in selected])
        lengths = np.array([int(row["episode_length"]) for row in selected])
        latencies = np.array([float(row["inference_mean_ms"]) for row in selected])
        assert np.isfinite(returns).all() and np.isfinite(latencies).all()
        assert set(success) <= {0, 1}
        assert ((lengths >= 1) & (lengths <= 200)).all()
        assert (latencies > 0).all()
        np.testing.assert_array_equal(returns, success - lengths)
        np.testing.assert_array_equal(lengths[success == 0], 200)
        failures += int((success == 0).sum())

        # Before success each reward is -1; the first successful transition has
        # reward 0 and terminates. Failures contain 200 rewards of -1.
        negative_steps = lengths - success
        discounted = -(1 - GAMMA ** negative_steps) / (1 - GAMMA)
        # Independent summation checks the geometric-series reconstruction.
        explicit = np.array([-np.power(GAMMA, np.arange(n)).sum() for n in negative_steps])
        np.testing.assert_allclose(discounted, explicit, rtol=0, atol=1e-12)
        arrays[count] = dict(episodic_return=returns, success=success,
                             episode_length=lengths, inference_mean_ms=latencies,
                             discounted_return=discounted)
    return arrays, failures


def paired_difference(arrays, count, contrast, metric):
    mean, minimum = arrays["mean"], arrays["min"]
    if contrast == "min_vs_mean":
        return minimum[count][metric] - mean[count][metric]
    if contrast == "min_vs_original":
        return minimum[count][metric] - mean[1][metric]
    if contrast == "mean_vs_original":
        return mean[count][metric] - mean[1][metric]
    raise ValueError(contrast)


def interval(difference, draws):
    lower, upper = np.percentile(difference[draws].mean(axis=1), (2.5, 97.5))
    return tuple(float(x) for x in (difference.mean(), lower, upper))


def verify_existing_assets(arrays, summaries, draws):
    """Recalculate all existing means and intervals used by the new table/plot."""
    old_provenance = json.loads((HERE / "generated/benchmark_provenance.json").read_text())
    for source in old_provenance["sources"]:
        assert sha256(ROOT / source["path"]) == source["sha256"], source["path"]
    assert old_provenance["checkpoint_sha256"] == summaries["mean"]["checkpoint_sha256"]
    assert old_provenance["bootstrap"]["resamples"] == 10000
    assert old_provenance["bootstrap"]["seed"] == 2026
    metrics = read_csv(COMPARISON / "metrics.csv")
    assert len(metrics) == 12
    assert len({(row["reduction"], int(row["k"])) for row in metrics}) == 12
    for row in metrics:
        data = arrays[row["reduction"]][int(row["k"])]
        recalculated = [data["episodic_return"].mean(), data["success"].mean(),
                        data["episodic_return"].std(ddof=1),
                        np.average(data["inference_mean_ms"], weights=data["episode_length"])]
        np.testing.assert_allclose(recalculated, [float(row[key]) for key in
            ("episodic_return", "success_rate", "return_std", "inference_mean_ms")],
            rtol=1e-12, atol=1e-12)
        assert int(row["episodes_completed"]) == 100
        assert int(row["actions_timed"]) == int(data["episode_length"].sum())
    old_estimates = {}
    old_intervals = read_csv(COMPARISON / "intervals.csv")
    assert len(old_intervals) == 36
    for row in old_intervals:
        count, contrast, metric = int(row["k"]), row["contrast"], row["metric"]
        assert count in KS and contrast in CONTRASTS and metric in OLD_METRICS
        estimate = interval(paired_difference(arrays, count, contrast, metric), draws)
        np.testing.assert_allclose(estimate, [float(row[key]) for key in ("mean", "lower", "upper")],
                                   rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(estimate, old_provenance["estimates"][f"{count}:{contrast}:{metric}"],
                                   rtol=1e-10, atol=1e-10)
        assert int(row["n_pairs"]) == 100
        old_estimates[count, contrast, metric] = estimate
    assert len(old_estimates) == 36
    return old_estimates


def make_table(path, metrics):
    lines = [r"\begingroup", r"\setlength{\tabcolsep}{4.5pt}",
             r"\begin{tabular}{@{}rrrrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Undiscounted return} & \multicolumn{2}{c}{Discounted return} & \multicolumn{2}{c}{Success (\%)} & \multicolumn{2}{c}{Latency (ms)} \\",
             r"$K$ & Mean Q & Min Q & Mean Q & Min Q & Mean Q & Min Q & Mean Q & Min Q \\",
             r"\midrule"]
    for count in KS:
        a, b = metrics["mean", count], metrics["min", count]
        values = [f"${row['episodic_return']:.2f}$" for row in (a, b)]
        values += [f"${row['discounted_return']:.2f}$" for row in (a, b)]
        values += [f"{100 * row['success_rate']:.0f}" for row in (a, b)]
        values += [f"{row['inference_mean_ms']:.3f}" for row in (a, b)]
        lines.append(f"{count} & " + " & ".join(values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\endgroup"]
    path.write_text("\n".join(lines) + "\n")


def make_macros(path, metrics, estimates):
    lines, values = [], {}

    def add(name, estimate, signed=False):
        estimate = [float(value) for value in estimate]
        fmt = lambda value: f"{value:+.2f}" if signed else f"{value:.2f}"
        values[name] = estimate
        lines.append("\\newcommand{\\" + name + "}{\\ensuremath{" + fmt(estimate[0]) + "}}")
        if len(estimate) == 3:
            lines.append("\\newcommand{\\" + name + "CI}{$[" + fmt(estimate[1]) + r",\," + fmt(estimate[2]) + "]$}")

    words = {1: "One", 2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen", 32: "ThirtyTwo"}
    add("DiscountedBaselineReturn", [metrics["mean", 1]["discounted_return"]])
    for count in KS:
        word = words[count]
        for method, label in (("mean", "Mean"), ("min", "Min")):
            add(f"Discounted{label}{word}Return", [metrics[method, count]["discounted_return"]])
            add(f"Discounted{label}{word}Gain", estimates[count, f"{method}_vs_original"], signed=True)
        add(f"Discounted{word}MinMean", estimates[count, "min_vs_mean"], signed=True)
    path.write_text("\n".join(lines) + "\n")
    return values


def make_figure(figures, old_estimates, estimates):
    plt.rcParams.update({"font.size": 8.0, "axes.titlesize": 8.2,
                         "axes.labelsize": 8.0, "xtick.labelsize": 8.0,
                         "ytick.labelsize": 8.0, "legend.fontsize": 8.0,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.18))
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.22, top=0.73, wspace=0.46)
    x = np.arange(5)
    panels = (("episodic_return", "Undiscounted return", "Difference", 1),
              ("discounted_return", "Discounted return", "Difference", 1),
              ("success", "Success", "Difference (pp)", 100))
    for axis, (metric, title, ylabel, scale) in zip(axes, panels, strict=True):
        axis.axhline(0, color=GRAY, ls="--", lw=0.8, zorder=1)
        for offset, contrast, label, color, marker in (
            (-0.10, "mean_vs_original", "Mean Q", BLUE, "o"),
            (0.10, "min_vs_original", "Min Q", GOLD, "s"),
        ):
            values = np.array([estimates[count, contrast] if metric == "discounted_return"
                               else old_estimates[count, contrast, metric] for count in KS[1:]]) * scale
            axis.errorbar(x + offset, values[:, 0],
                          yerr=[values[:, 0] - values[:, 1], values[:, 2] - values[:, 0]],
                          fmt=marker, ms=3.3, capsize=2.3, color=color, label=label,
                          lw=1.0, zorder=2)
        axis.set_xticks(x, labels=KS[1:])
        axis.set(xlabel="Candidate count $K$", ylabel=ylabel, title=title)
        axis.grid(axis="y", alpha=0.13)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.015),
               ncols=2, frameon=False, handletextpad=0.4, columnspacing=1.5)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for axis in axes:
        for label in (axis.title, axis.xaxis.label, axis.yaxis.label,
                      *axis.get_xticklabels(), *axis.get_yticklabels()):
            if label.get_visible() and label.get_text():
                bounds = label.get_window_extent(renderer)
                assert bounds.x0 >= 0 and bounds.x1 <= fig.bbox.width
                assert bounds.y0 >= 0 and bounds.y1 <= fig.bbox.height
    for suffix in ("pdf", "png"):
        metadata = {"CreationDate": None, "ModDate": None} if suffix == "pdf" else None
        fig.savefig(figures / f"benchmark_metrics.{suffix}", dpi=240, metadata=metadata)
    plt.close(fig)


def main():
    generated, figures = HERE / "generated", HERE / "figures"
    generated.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    summaries = {method: json.loads((run / "summary.json").read_text())
                 for method, run in RUNS.items()}
    shared_keys = ("checkpoint_sha256", "checkpoint_step", "training_seed", "task", "upstream_commit", "seed",
                   "counts", "environment_seeds", "episode_action_rng", "episodes_per_count",
                   "evaluation_order", "warmup_actions_per_count", "latency_scope", "agent_config")
    for key in shared_keys:
        assert summaries["mean"][key] == summaries["min"][key], key
    training = json.loads(TRAINING_CONFIG.read_text())
    assert training["versions"]["ogbench"] == "1.1.0"
    assert training["agent"]["discount"] == GAMMA
    assert training["agent"] == summaries["mean"]["agent_config"]
    assert training["upstream_commit"] == summaries["mean"]["upstream_commit"]
    assert summaries["mean"]["counts"] == list(KS)
    assert summaries["mean"]["environment_seeds"] == list(range(100))
    arrays, failure_counts = {}, {}
    for method, run in RUNS.items():
        arrays[method], failure_counts[method] = load_episodes(run)
    for key in ("episodic_return", "success", "episode_length", "discounted_return"):
        np.testing.assert_array_equal(arrays["mean"][1][key], arrays["min"][1][key])

    # Reuse exactly one resampling matrix across all counts, rules, and metrics.
    draws = np.random.default_rng(2026).integers(100, size=(10000, 100))
    old_estimates = verify_existing_assets(arrays, summaries, draws)
    estimates, interval_rows = {}, []
    for count in KS:
        for contrast in CONTRASTS:
            estimate = interval(paired_difference(arrays, count, contrast, "discounted_return"), draws)
            estimates[count, contrast] = estimate
            interval_rows.append(dict(k=count, contrast=contrast, metric="discounted_return", n_pairs=100,
                                      mean=estimate[0], lower=estimate[1], upper=estimate[2]))
    metric_rows, metrics = [], {}
    for method in RUNS:
        for count in KS:
            data = arrays[method][count]
            row = dict(reduction=method, k=count, episodes_completed=100, gamma=GAMMA,
                       discounted_return=float(data["discounted_return"].mean()),
                       discounted_return_std=float(data["discounted_return"].std(ddof=1)),
                       episodic_return=float(data["episodic_return"].mean()),
                       success_rate=float(data["success"].mean()),
                       mean_episode_length=float(data["episode_length"].mean()),
                       actions_timed=int(data["episode_length"].sum()),
                       inference_mean_ms=float(np.average(data["inference_mean_ms"], weights=data["episode_length"])))
            metric_rows.append(row)
            metrics[method, count] = row
    write_csv(generated / "discounted_metrics.csv", metric_rows)
    write_csv(generated / "discounted_intervals.csv", interval_rows)
    make_table(generated / "metric_table.tex", metrics)
    macro_values = make_macros(generated / "discounted_macros.tex", metrics, estimates)
    make_figure(figures, old_estimates, estimates)

    sources = [run / name for run in RUNS.values() for name in ("per_episode.csv", "summary.json")]
    sources += [TRAINING_CONFIG, COMPARISON / "metrics.csv", COMPARISON / "intervals.csv",
                HERE / "generated/benchmark_provenance.json", HERE / "build_benchmark_assets.py",
                ROOT / "scripts/evaluate_hybrid_fql.py"]
    outputs = [generated / name for name in ("discounted_metrics.csv", "discounted_intervals.csv",
                                            "discounted_macros.tex", "metric_table.tex")]
    outputs += [figures / f"benchmark_metrics.{suffix}" for suffix in ("pdf", "png")]
    provenance = dict(
        task=summaries["mean"]["task"], training_seed=summaries["mean"]["training_seed"],
        checkpoint_sha256=summaries["mean"]["checkpoint_sha256"],
        upstream_commit=summaries["mean"]["upstream_commit"],
        builder=file_record(Path(__file__).resolve()), sources=[file_record(path) for path in sources],
        primary_sources=PRIMARY_SOURCES,
        primary_source_verification="Tagged/pinned raw source was inspected on 2026-12-11; line numbers are one-based. Remote byte hashes were not recorded; local analysis inputs and outputs are SHA-256 pinned below.",
        reconstruction=dict(gamma=GAMMA, episode_length_symbol="L", success_symbol="s",
                            undiscounted_identity="R = s - L",
                            formula="G = sum(t=0..L-1) gamma**t * r_t = -(1 - gamma**(L-s)) / (1-gamma)",
                            reward_sequence="L-s rewards of -1, followed by a terminal reward of 0 if s=1",
                            failure_horizon=200, discount_origin="First observed transition has exponent zero",
                            time_limit="The sum ends at the recorded termination or 200-step truncation; no tail value is added."),
        checks=dict(episode_rows=1200, episodes_per_setting=100, settings=12,
                    paired_environment_seeds=list(range(100)),
                    return_equals_success_minus_length_rows=1200, failures_all_length_200=True,
                    failure_rows=sum(failure_counts.values()), failure_rows_by_rule=failure_counts,
                    identical_k1_outcomes=True, shared_manifest=True,
                    explicit_reward_sum_reconstruction="passed", existing_metric_rows_verified=12,
                    existing_interval_rows_verified=36, discounted_metric_rows=12,
                    discounted_interval_rows=18, independent_recalculation="passed"),
        bootstrap=dict(resamples=10000, seed=2026, rng="NumPy default_rng",
                       draw_call="default_rng(2026).integers(100, size=(10000, 100))",
                       index_matrix_sha256=hashlib.sha256(draws.astype("<i8", copy=False).tobytes()).hexdigest(),
                       index_matrix_hash_encoding="C-order little-endian int64",
                       shared_index_matrix=True, resampling_unit="paired evaluation seed (episode)",
                       conditioning="One fixed checkpoint and one training seed",
                       interval="pointwise 95% percentile", percentiles=[2.5, 97.5],
                       quantile_method="NumPy percentile default linear",
                       multiple_comparison_adjustment=False),
        estimates={f"{count}:{contrast}:discounted_return": list(value)
                   for (count, contrast), value in estimates.items()},
        macro_values=macro_values,
        figure=dict(size_inches=[5.5, 2.18], minimum_font_points=8,
                    contrasts=["mean_vs_original", "min_vs_original"], k_grid=list(KS[1:]),
                    error_bars="pointwise paired 95% percentile intervals", vector_pdf=True,
                    embedded_font_type=42),
        table=dict(normal_body_font_points=10, tabcolsep_points=4.5, font_scaling=False),
        outputs=[file_record(path) for path in outputs],
        provenance_self_hash="Excluded to avoid a circular hash; all other generated assets are hashed.",
        versions=dict(numpy=np.__version__, matplotlib=matplotlib.__version__),
        interpretation=("G is the truncated discounted rollout metric under each evaluated policy. It is not an exact critic value: "
                        "the trained critic target samples continuation actions from Original FQL, whereas Hybrid policies rerank at each step; "
                        "offline rewards/masks are relabeled from stored current qpos, whereas evaluation rewards follow the transition; "
                        "offline success masks and evaluation TimeLimit truncations also differ. Matching gamma alone does not identify metric alignment "
                        "or critic error as the cause of any performance change."),
        scope="Report-only reconstruction from existing 1200 episode records; no new training, rollout, or trajectory replay.",
    )
    (generated / "discounted_provenance.json").write_text(json.dumps(provenance, indent=2, allow_nan=False) + "\n")
    print(json.dumps(provenance["checks"]))
    for row in interval_rows:
        if row["k"] > 1:
            print(f"K={row['k']:2d} {row['contrast']:16s}: {row['mean']:+.6f} [{row['lower']:+.6f}, {row['upper']:+.6f}]")


if __name__ == "__main__":
    main()
