"""Estimate paired evaluation-seed contrasts for one fixed Hybrid FQL checkpoint."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from config import BOOTSTRAP_SEED, RESAMPLES
from scripts.analyze_results import csv_rows, plt, save
from src.evaluation import bootstrap

BASELINE = 1
METRICS = ("episodic_return", "success")


def load_pairs(source, counts, seeds):
    episodes = {count: {} for count in counts}
    with (source / "per_episode.csv").open() as handle:
        for row in csv.DictReader(handle):
            count, seed = int(row["k"]), int(row["seed"])
            values = tuple(float(row[metric]) for metric in METRICS)
            if count not in episodes or seed in episodes[count]:
                raise ValueError(f"Unexpected or duplicate observation for K={count}, seed={seed}")
            if not np.isfinite(values).all() or values[1] not in (0, 1):
                raise ValueError(f"Invalid outcome for K={count}, seed={seed}")
            episodes[count][seed] = values
    if any(set(by_seed) != set(seeds) for by_seed in episodes.values()):
        raise ValueError("Every K must have exactly the configured evaluation seeds")
    return {count: np.array([by_seed[seed] for seed in seeds])
            for count, by_seed in episodes.items()}


def plot(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), layout="constrained")
    for ax, metric, label, scale in zip(
        axes, METRICS, ("Mean episodic return difference", "Success rate difference (pp)"), (1, 100),
        strict=True,
    ):
        series = [row for row in rows if row["metric"] == metric and row["k"] != BASELINE]
        counts = [row["k"] for row in series]
        indices = np.arange(len(counts))
        estimates, lower, upper = (
            scale * np.array([row[key] for row in series]) for key in ("mean", "lower", "upper"))
        ax.axhline(0, color="0.45", ls="--", lw=1)
        ax.errorbar(indices, estimates, yerr=[estimates - lower, upper - estimates],
                    fmt="o", capsize=4, color="#126781")
        ax.set_xticks(indices, labels=counts)
        ax.set(xlabel="Candidate count K", ylabel=label)
    fig.suptitle("Paired differences vs. K=1 with pointwise 95% intervals")
    save(fig, output, "paired_performance_differences")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation_run_id", help="Run directory from evaluate_hybrid_fql")
    args = parser.parse_args()
    name = args.evaluation_run_id
    if name in {"", ".", ".."} or Path(name).name != name:
        parser.error("Provide a single directory name")
    source = Path("outputs/results") / name
    evaluation = json.loads((source / "summary.json").read_text())
    counts = sorted(evaluation["counts"])
    seeds = sorted(evaluation["environment_seeds"])
    if BASELINE not in counts or len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Requires K=1 and at least two unique paired seeds")
    episodes = load_pairs(source, counts, seeds)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(seeds), size=(RESAMPLES, len(seeds)))

    rows = []
    for count in counts:
        differences = episodes[count] - episodes[BASELINE]
        means, (lower, upper) = bootstrap(differences, draws)
        for i, metric in enumerate(METRICS):
            rows.append(dict(k=count, baseline_k=BASELINE, metric=metric, n_pairs=len(seeds),
                             mean=means[i], lower=lower[i], upper=upper[i]))

    run_id = f"{name}_bootstrap"
    results = Path("outputs/results") / run_id
    figures = Path("outputs/figures") / run_id
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    csv_rows(results / "intervals.csv", rows)
    manifest = dict(source=str(source / "per_episode.csv"), task=evaluation["task"],
                    training_seed=evaluation["training_seed"], checkpoint=evaluation["checkpoint"],
                    checkpoint_sha256=evaluation["checkpoint_sha256"], baseline_k=BASELINE,
                    counts=counts, environment_seeds=seeds, resamples=RESAMPLES,
                    bootstrap_seed=BOOTSTRAP_SEED, numpy_version=np.__version__,
                    interval_type="pointwise 95% percentile", resampling_unit="paired evaluation seed",
                    contrast="K minus K=1", success_unit="proportion")
    (results / "config.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plot(rows, figures)
    print(f"{len(seeds)} paired seeds, {RESAMPLES} resamples, results in {results}")


if __name__ == "__main__":
    main()
