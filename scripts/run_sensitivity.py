"""Extend the controlled alpha and candidate-count sweeps from a supplement run."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

import config as cfg
from scripts.analyze_results import LABELS, csv_rows, plt, save
from scripts.run_experiment import write_json
from src.bc_flow import VelocityField
from src.critic import make_critic
from src.environment import NUM_STATES
from src.evaluation import bootstrap, evaluate_actor, optimal_state_values
from src.fql import OneStepActor, teacher_batches, train_actor
from src.ifql import select_best


CONDITIONS = (("local", 0), *cfg.REPRESENTATIVE.items())


def load_model(model, path):
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval().requires_grad_(False)


def actor_returns(source, source_weights, results, weights, training, z, coefficients):
    streams = json.loads((source / "complete.json").read_text())["streams"]
    flow = load_model(VelocityField(training.hidden), source_weights / "flow.pt")
    distilled = OneStepActor(training.hidden)
    distilled.load_state_dict(torch.load(source_weights / "distilled.pt", weights_only=True))
    batches = teacher_batches(flow, training.guided_steps, training,
                              torch.Generator().manual_seed(streams[5]))
    states = torch.arange(NUM_STATES)[:, None]
    for alpha in cfg.SENSITIVITY_ALPHAS:
        baseline = None
        for family, strength in CONDITIONS:
            name = f"{family}_{strength:g}_a{alpha:g}_x1"
            archived = source / f"{name}.npz"
            if archived.is_file():
                with np.load(archived) as data:
                    values = torch.from_numpy(data["actor_true"])
            else:
                score = make_critic(family, strength, coefficients)
                actor, history = train_actor(distilled, batches, training, score, alpha)
                actions, values = evaluate_actor(actor, states, z[..., 0])
                torch.save(actor.state_dict(), weights / f"{name}.pt")
                np.savez_compressed(results / f"{name}.npz", actor=actions,
                                    actor_true=values, guided_loss=history)
            mean = values.double().mean().item()
            if strength == 0:
                baseline = mean
            yield dict(method="FQL", parameter=alpha, family=family, strength=strength,
                       true_return=mean, decrease=baseline - mean, coverage=None, ranking=None)


def candidate_returns(source, true_values):
    optimal = optimal_state_values()
    baseline_coverage = {}
    baseline = {}
    for family, strength in CONDITIONS:
        with np.load(source / f"{family}_{strength:g}_a{cfg.ALPHA:g}_x1.npz") as data:
            scores = torch.from_numpy(data["estimated"])
            previous_coverage = optimal
            for count in cfg.SENSITIVITY_COUNTS:
                winner, chosen, oracle = select_best(scores[..., :count], true_values[..., :count])
                coverage, ranking = optimal - oracle, oracle - chosen
                torch.testing.assert_close(coverage + ranking, optimal - chosen)
                if torch.any(coverage > previous_coverage):
                    raise ValueError("Coverage loss increased with candidate count")
                previous_coverage = coverage
                if count in (cfg.N_MAIN, cfg.N_MAX):
                    for key, actual in (("winner", winner), ("coverage", coverage), ("rank", ranking)):
                        torch.testing.assert_close(actual, torch.from_numpy(data[f"{key}_{count}"]))
                mean = chosen.double().mean().item()
                if strength == 0:
                    baseline[count] = mean
                    baseline_coverage[count] = coverage
                decrease = baseline[count] - mean
                torch.testing.assert_close(coverage, baseline_coverage[count])
                np.testing.assert_allclose(decrease, ranking.double().mean().item(), atol=1e-7)
                if count == 1:
                    torch.testing.assert_close(ranking, torch.zeros_like(ranking))
                yield dict(method="IFQL", parameter=count, family=family, strength=strength,
                           true_return=mean, decrease=decrease, coverage=coverage.mean().item(),
                           ranking=ranking.double().mean().item())


def intervals(rows, seeds):
    rng = np.random.default_rng(cfg.BOOTSTRAP_SEED)
    draws = rng.integers(len(seeds), size=(cfg.RESAMPLES, len(seeds)))
    grouped = {}
    for row in rows:
        key = tuple(row[k] for k in ("method", "parameter", "family", "strength"))
        grouped.setdefault(key, []).append(row)
    for (method, parameter, family, strength), group in grouped.items():
        if [row["seed"] for row in group] != list(seeds):
            raise ValueError("Incomplete or misordered seed pairing")
        for metric in ("true_return", "decrease", "coverage", "ranking"):
            if group[0][metric] is None:
                continue
            mean, (lower, upper) = bootstrap([row[metric] for row in group], draws)
            yield dict(method=method, parameter=parameter, family=family, strength=strength,
                       metric=metric, mean=mean, lower=lower, upper=upper)


def plot(rows, directory):
    labels = {"true_return": "Mean true return", "decrease": "Decrease from accurate critic",
              "coverage": "Coverage loss (all critic settings)", "ranking": "Ranking loss"}
    for method, scale, ticks, xlabel, metrics, name in (
        ("FQL", 10, cfg.SENSITIVITY_ALPHAS, "Distillation weight α",
         ("true_return", "decrease"), "alpha_sensitivity"),
        ("IFQL", 2, cfg.SENSITIVITY_COUNTS, "Candidate count N",
         ("true_return", "coverage", "ranking"), "n_sensitivity"),
    ):
        fig, axes = plt.subplots(1, len(metrics), figsize=(4.1 * len(metrics), 3.4), layout="constrained")
        for ax, metric in zip(axes, metrics):
            plotted_conditions = CONDITIONS[:1] if metric == "coverage" else CONDITIONS
            for family, strength in plotted_conditions:
                data = [row for row in rows if row["method"] == method and row["metric"] == metric
                        and (row["family"], row["strength"]) == (family, strength)]
                label = ("Accurate critic" if not strength else
                         f"{LABELS[family]} ({'δ' if family == 'local' else 'σ'}={strength:.2f})")
                x, y, lower, upper = ([row[key] for row in data]
                                     for key in ("parameter", "mean", "lower", "upper"))
                line, = ax.plot(x, y, "o-", label=label,
                                color="0.25" if metric == "coverage" else None)
                ax.fill_between(x, lower, upper, color=line.get_color(), alpha=.17)
            ax.set(xlabel=xlabel, ylabel=labels[metric])
            ax.set_xscale("log", base=scale)
            ax.set_xticks(ticks, labels=[f"{value:g}" for value in ticks])
        handles, legend_labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, legend_labels, loc="outside upper center", ncols=3, fontsize=8)
        save(fig, directory, name)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("outputs"))
    cli.add_argument("--run-id", default="sensitivity")
    cli.add_argument("--seed", type=int, choices=cfg.FORMAL, help="Run a single formal seed for validation")
    args = cli.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in {"", ".", "..", "supplement", "formal", "pilot", "smoke"}:
        cli.error("Use a separate run ID for the sensitivity experiment")
    torch.set_num_threads(1)
    types = ("results", "checkpoints", "figures")
    results, weights, figures = (args.output / kind / args.run_id for kind in types)
    source = args.output / "results" / "supplement"
    source_weights = args.output / "checkpoints" / "supplement"
    source_config = json.loads((source / "config.json").read_text())
    training = cfg.Training(**source_config["training"])
    seeds = (args.seed,) if args.seed is not None else cfg.FORMAL
    if source_config["seeds"] != list(cfg.FORMAL):
        raise ValueError("Supplement seed list differs from the formal seed list")
    manifest = dict(source=str(source), training=asdict(training), seeds=list(seeds),
                    conditions=[list(condition) for condition in CONDITIONS],
                    alphas=list(cfg.SENSITIVITY_ALPHAS), candidate_counts=list(cfg.SENSITIVITY_COUNTS),
                    bootstrap_seed=cfg.BOOTSTRAP_SEED, resamples=cfg.RESAMPLES,
                    torch=str(torch.__version__), numpy=np.__version__)
    for directory in (results, weights, figures, results / "summary"):
        directory.mkdir(parents=True, exist_ok=True)
    config_path = results / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != manifest:
        raise ValueError("Run configuration differs from saved manifest")
    write_json(config_path, manifest)
    rows = []
    for seed in seeds:
        name = f"seed_{seed}"
        seed_results, seed_weights = results / name, weights / name
        complete = seed_results / "complete.json"
        if complete.is_file():
            rows.extend(json.loads(complete.read_text()))
            print(f"Reused completed seed {seed}", flush=True)
            continue
        for directory in (seed_results, seed_weights):
            directory.mkdir(exist_ok=True)
        with np.load(source / name / "inputs.npz") as inputs:
            z = torch.from_numpy(inputs["z"])
            coefficients = inputs["coefficients"]
            true_values = torch.from_numpy(inputs["true_values"])
        candidate_rows = list(candidate_returns(source / name, true_values))
        fql_rows = actor_returns(source / name, source_weights / name, seed_results,
                                 seed_weights, training, z, coefficients)
        seed_rows = [dict(seed=seed, **row) for row in (*fql_rows, *candidate_rows)]
        write_json(complete, seed_rows)
        rows.extend(seed_rows)
        print(f"Completed seed {seed}: {len(seed_rows)} conditions", flush=True)
    csv_rows(results / "summary" / "per_seed.csv", rows)
    if len(seeds) > 1:
        summary = list(intervals(rows, seeds))
        csv_rows(results / "summary" / "intervals.csv", summary)
        plot(summary, figures)


if __name__ == "__main__":
    main()
