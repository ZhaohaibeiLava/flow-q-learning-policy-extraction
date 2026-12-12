"""Build supporting candidate-ranking evidence from published seed summaries."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "outputs/results/sensitivity"
COUNTS = (4, 32, 128)
METRICS = ("true_return", "coverage", "ranking")
SEEDS = tuple(range(1001, 1021))
RESAMPLES = 10000
BOOTSTRAP_SEED = 2026


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def select(row, count):
    return (row["method"] == "IFQL" and float(row["parameter"]) == count
            and row["family"] == "local" and float(row["strength"]) == 0.6)


def main():
    seed_path = SOURCE / "summary/per_seed.csv"
    interval_path = SOURCE / "summary/intervals.csv"
    config_path = SOURCE / "config.json"
    config = json.loads(config_path.read_text())
    assert config["seeds"] == list(SEEDS)
    assert config["resamples"] == RESAMPLES
    assert config["bootstrap_seed"] == BOOTSTRAP_SEED
    assert config["training"]["groups"] == 2000
    seed_rows, interval_rows = read(seed_path), read(interval_path)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(SEEDS), size=(RESAMPLES, len(SEEDS)))
    estimates = {}
    checked = 0
    for count in COUNTS:
        chosen = sorted((row for row in seed_rows if select(row, count)),
                        key=lambda row: int(row["seed"]))
        assert [int(row["seed"]) for row in chosen] == list(SEEDS)
        estimates[count] = {}
        for metric in METRICS:
            values = np.asarray([float(row[metric]) for row in chosen], dtype=float)
            assert np.isfinite(values).all()
            lower, upper = np.percentile(values[draws].mean(axis=1), [2.5, 97.5])
            actual = np.asarray([values.mean(), lower, upper])
            archived = [row for row in interval_rows if select(row, count)
                        and row["metric"] == metric]
            assert len(archived) == 1
            expected = np.asarray([float(archived[0][key])
                                   for key in ("mean", "lower", "upper")])
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
            estimates[count][metric] = dict(zip(("mean", "lower", "upper"),
                                                 map(float, actual)))
            checked += 1
    assert checked == 9
    assert estimates[4]["coverage"]["mean"] > estimates[128]["coverage"]["mean"]
    assert estimates[4]["ranking"]["mean"] < estimates[128]["ranking"]["mean"]

    generated = HERE / "generated"
    generated.mkdir(exist_ok=True)
    table = [r"\begin{tabular}{@{}rrrr@{}}", r"\toprule",
             r"$N$ & True return & Coverage loss & Ranking loss \\", r"\midrule"]
    for count in COUNTS:
        cells = [estimates[count][metric]["mean"] for metric in METRICS]
        table.append(f"{count} & " + " & ".join(f"{value:.4f}" for value in cells) + r" \\")
    table += [r"\bottomrule", r"\end{tabular}"]
    table_path = generated / "motivation_table.tex"
    table_path.write_text("\n".join(table) + "\n")

    words = {4: "Four", 32: "ThirtyTwo", 128: "OneTwentyEight"}
    suffixes = {"true_return": "Return", "coverage": "Coverage", "ranking": "Ranking"}
    macros = []
    for count in COUNTS:
        for metric in METRICS:
            stat = estimates[count][metric]
            name = "Motivation" + words[count] + suffixes[metric]
            macros.append("\\newcommand{\\" + name + "}{\\ensuremath{" + f"{stat['mean']:.4f}" + "}}")
            macros.append("\\newcommand{\\" + name + "CI}{$[" + f"{stat['lower']:.4f}" +
                          r",\," + f"{stat['upper']:.4f}" + "]$}")
    macro_path = generated / "motivation_macros.tex"
    macro_path.write_text("\n".join(macros) + "\n")

    provenance = {
        "date": "2026-12-11",
        "role": "Supporting motivation for Hybrid FQL; not a multi-step mechanism identification.",
        "condition": {"method": "IFQL", "critic_family": "local", "delta": 0.6,
                      "candidate_counts": list(COUNTS), "proposal_source": "frozen behavior flow"},
        "seeds": list(SEEDS), "evaluation_groups_per_state": 2000,
        "statistical_unit": "Independent seed; source rows average the three states equally.",
        "selected_seed_rows": len(COUNTS) * len(SEEDS),
        "independently_recomputed_interval_rows": checked,
        "resamples": RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
        "interval_type": "Pointwise 95% percentile interval for each mean.",
        "paired_candidate_count_contrasts_tested": False,
        "mean_difference_intervals_not_inferred_from_separate_intervals": True,
        "training_updates": 0,
        "estimates": estimates,
        "sources": [{"path": str(path.relative_to(ROOT)), "sha256": digest(path)}
                    for path in (seed_path, interval_path, config_path)],
        "builder_sha256": digest(Path(__file__)),
        "outputs": {path.name: digest(path) for path in (table_path, macro_path)},
    }
    target = generated / "motivation_provenance.json"
    target.write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"selected_seed_rows": 60, "independent_interval_checks": checked,
                      "table": str(table_path), "estimates": estimates}))


if __name__ == "__main__":
    main()
