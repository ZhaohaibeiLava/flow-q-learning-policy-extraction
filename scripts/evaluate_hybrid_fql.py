"""Evaluate Original and Hybrid FQL from one trusted local official checkpoint."""

import argparse
import csv
from functools import partial
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter, perf_counter_ns


WARMUP_ACTIONS = 20


def check_policy(agent, observation, key, sample_action, score_candidates, counts, reduction):
    import numpy as np

    original = np.asarray(agent.sample_actions(observation, seed=key))
    np.testing.assert_array_equal(sample_action(agent, observation, key, 1), original)
    previous = original[None]
    for count in counts[1:]:
        actions, critics = (np.asarray(value) for value in score_candidates(agent, observation, key, count))
        assert actions.shape == (count, agent.config["action_dim"])
        assert critics.shape == (2, count)
        assert np.isfinite(actions).all() and np.isfinite(critics).all()
        assert (np.abs(actions) <= 1).all()
        np.testing.assert_allclose(actions[:len(previous)], previous, rtol=1e-5, atol=1e-6)
        scores = critics.min(axis=0) if reduction == "min" else critics.mean(axis=0)
        expected = actions[np.argmax(scores)]
        np.testing.assert_array_equal(sample_action(agent, observation, key, count), expected)
        previous = actions
    return {"k1_exact": True, "paired_candidate_prefix": True,
            "checked_counts": list(counts), f"{reduction}_q_argmax": True}


def evaluate_episode(agent, env, count, episode, base_seed, sample_action):
    import jax
    import numpy as np

    seed = base_seed + episode
    observation, _ = env.reset(seed=seed)
    rng = jax.random.fold_in(jax.random.PRNGKey(base_seed), episode)
    total = 0.
    latencies = []
    while True:
        rng, key = jax.random.split(rng)
        start = perf_counter_ns()
        action = np.asarray(sample_action(agent, observation, key, count))
        latencies.append((perf_counter_ns() - start) / 1_000_000)
        observation, reward, terminated, truncated, info = env.step(action.copy())
        total += float(reward)
        if terminated or truncated:
            if not np.isfinite(total):
                raise RuntimeError(f"Nonfinite episodic return at K={count}, seed={seed}")
            return (dict(k=count, episode=episode, seed=seed, episodic_return=total,
                         success=int(info["success"]), episode_length=len(latencies),
                         inference_mean_ms=float(np.mean(latencies))),
                    latencies)


def evaluate(agent, env, counts, episodes, seed, sample_action, reduction):
    import jax
    import numpy as np

    for count in counts:
        observation, _ = env.reset(seed=seed)
        for i in range(WARMUP_ACTIONS):
            key = jax.random.fold_in(jax.random.PRNGKey(seed), i)
            np.asarray(sample_action(agent, observation, key, count))

    rows = {count: [] for count in counts}
    latencies = {count: [] for count in counts}
    seconds = dict.fromkeys(counts, 0.)
    for episode in range(episodes):
        # Rotate the serial order to distribute temperature and background-load drift.
        offset = episode % len(counts)
        for count in counts[offset:] + counts[:offset]:
            start = perf_counter()
            row, samples = evaluate_episode(agent, env, count, episode, seed, sample_action)
            seconds[count] += perf_counter() - start
            rows[count].append(row)
            latencies[count].extend(samples)
        if (episode + 1) % 10 == 0 or episode + 1 == episodes:
            print(f"Completed {episode + 1}/{episodes} paired episodes per K", flush=True)

    method = "Conservative Hybrid FQL" if reduction == "min" else "Hybrid FQL"
    return [
        dict(k=count, method="Original FQL" if count == 1 else method,
             episodes_completed=episodes, evaluation_seconds=seconds[count],
             episodic_return=float(np.mean([row["episodic_return"] for row in rows[count]])),
             return_std=float(np.std([row["episodic_return"] for row in rows[count]], ddof=1))
             if episodes > 1 else None,
             success_rate=float(np.mean([row["success"] for row in rows[count]])),
             actions_timed=len(latencies[count]),
             inference_mean_ms=float(np.mean(latencies[count])),
             inference_median_ms=float(np.median(latencies[count])),
             inference_p95_ms=float(np.percentile(latencies[count], 95)), episodes=rows[count])
        for count in counts
    ]


def write_tables(output, results):
    for name, rows in (
        ("per_episode.csv", [row for result in results for row in result["episodes"]]),
        ("metrics.csv", [{k: v for k, v in result.items() if k != "episodes"} for result in results]),
    ):
        with (output / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)



def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--config", type=Path, required=True, help="Training config.json or smoke summary.json")
    cli.add_argument("--checkpoint", type=Path, required=True, help="Trusted local params_<step>.pkl")
    cli.add_argument("--run-id", required=True)
    cli.add_argument("--k", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    cli.add_argument("--reduction", choices=("mean", "min"), default="mean")
    cli.add_argument("--episodes", type=int, default=1)
    cli.add_argument("--seed", type=int, default=0)
    cli.add_argument("--check-policy", action="store_true", help="Validate all K on one reset observation")
    args = cli.parse_args()
    if args.episodes < 1 or not 0 <= args.seed <= 2**32 - args.episodes:
        cli.error("Provide a positive episode count and a valid 32-bit episode seed range")
    if args.run_id in {"", ".", ".."} or Path(args.run_id).name != args.run_id:
        cli.error("Provide a single directory name for --run-id")
    if (not args.checkpoint.is_file() or args.checkpoint.suffix != ".pkl" or
            not args.checkpoint.stem.startswith("params_") or not args.checkpoint.stem[7:].isdecimal()):
        cli.error("Provide an existing params_<step>.pkl checkpoint")

    start = perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    config = json.loads(args.config.read_text())
    with args.checkpoint.open('rb') as handle:
        checkpoint_sha256 = hashlib.file_digest(handle, 'sha256').hexdigest()
    revision = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"],
                                       text=True).strip()
    if revision != config["upstream_commit"]:
        cli.error("Official checkout revision differs from the checkpoint configuration")
    output = Path("outputs/results") / args.run_id
    if output.exists():
        cli.error("Choose a new run ID to preserve existing outputs")
    sys.path.insert(0, str(args.upstream.resolve()))

    import jax
    from ml_collections import ConfigDict
    import ogbench
    from agents.fql import FQLAgent
    from utils.flax_utils import restore_agent
    from src.hybrid_fql import CANDIDATE_COUNTS, sample_action, score_candidates

    if len(set(args.k)) != len(args.k) or not set(args.k).issubset(CANDIDATE_COUNTS):
        cli.error(f"Choose unique K values from {CANDIDATE_COUNTS}")
    settings = config["agent"] if "agent" in config else config["config"]
    env = ogbench.make_env_and_datasets(config["task"], env_only=True)
    try:
        observation, _ = env.reset(seed=args.seed)
        action = env.action_space.sample()
        template = FQLAgent.create(0, observation[None], action[None], ConfigDict(settings))
        step = int(args.checkpoint.stem[7:])
        agent = restore_agent(template, str(args.checkpoint.parent), step)
        policy = partial(sample_action, reduction=args.reduction)
        checks = (check_policy(agent, observation, jax.random.PRNGKey(args.seed),
                               policy, score_candidates, CANDIDATE_COUNTS, args.reduction)
                  if args.check_policy else None)
        results = evaluate(agent, env, args.k, args.episodes, args.seed, policy, args.reduction)
    finally:
        env.close()

    summary = dict(critic_reduction=args.reduction, task=config["task"], checkpoint=str(args.checkpoint), checkpoint_step=step,
                   training_config=str(args.config), upstream_commit=revision, jax_version=jax.__version__,
                   jax_devices=[str(device) for device in jax.devices()], seed=args.seed,
                   latency_unit="ms per action", latency_scope="warmed policy call through host action",
                   checkpoint_sha256=checkpoint_sha256, agent_config=settings,
                   training_seed=config["seed"], counts=args.k, episodes_per_count=args.episodes,
                   environment_seeds=list(range(args.seed, args.seed + args.episodes)),
                   episode_action_rng="fold_in(PRNGKey(seed), episode index), split each step",
                   evaluation_order="serial, rotate K order by episode index",
                   warmup_actions_per_count=WARMUP_ACTIONS, return_std_ddof=1,
                   platform=platform.platform(), python=platform.python_version(),
                   started_at=started_at, finished_at=datetime.now(timezone.utc).isoformat(),
                   elapsed_seconds=perf_counter() - start, policy_checks=checks, results=results)
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    write_tables(output, results)
    print(f"Saved results to {output} in {summary['elapsed_seconds']:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
