"""Plot the Hybrid FQL candidate sweep from the evaluation metrics CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def save(fig, output, name):
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"{name}.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run_id", help="Evaluation run directory name")
    args = cli.parse_args()
    if args.run_id in {"", ".", ".."} or Path(args.run_id).name != args.run_id:
        cli.error("Provide a single directory name")
    with (Path("outputs/results") / args.run_id / "metrics.csv").open() as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: int(row["k"]))
    output = Path("outputs/figures") / args.run_id
    output.mkdir(parents=True, exist_ok=True)
    counts = [int(row["k"]) for row in rows]
    means = [float(row["episodic_return"]) for row in rows]
    latency = [float(row["inference_mean_ms"]) for row in rows]

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 11, "axes.grid": True, "grid.alpha": .22,
                         "axes.axisbelow": True})
    for values, ylabel, name in (
        (means, "Mean episodic return", "return_vs_k"),
        ([float(row["success_rate"]) for row in rows], "Success rate", "success_vs_k"),
        (latency, "Mean inference latency (ms / action)", "latency_vs_k"),
    ):
        fig, ax = plt.subplots(figsize=(5.8, 3.5), layout="constrained")
        ax.plot(counts, values, "o-", color="#126781", linewidth=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(counts, labels=counts)
        ax.set(xlabel="Candidate count K", ylabel=ylabel)
        if name == "success_vs_k":
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        save(fig, output, name)

    fig, ax = plt.subplots(figsize=(6.1, 3.8), layout="constrained")
    ax.plot(latency, means, color="#8da5ad", linewidth=1.3, zorder=1)
    ax.scatter(latency[0], means[0], color="#ac521f", label="Original FQL", zorder=2)
    if len(counts) > 1:
        ax.scatter(latency[1:], means[1:], color="#126781", label="Hybrid FQL", zorder=2)
    for count, x, y in zip(counts, latency, means, strict=True):
        ax.annotate(f"K={count}", (x, y), xytext=(4, 6), textcoords="offset points", fontsize=9)
    ax.margins(x=.13, y=.18)
    ax.set(xlabel="Mean inference latency (ms / action)", ylabel="Mean episodic return")
    ax.legend(loc="best", frameon=False)
    save(fig, output, "performance_efficiency")


if __name__ == "__main__":
    main()
