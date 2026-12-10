"""Run a bounded CPU integration check using the official FQL implementation."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter


TASKS = (
    "cube-single-play-singletask-task5-v0",
    "scene-play-singletask-task2-v0",
    "antmaze-large-navigate-singletask-task1-v0",
)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--dataset-dir", type=Path, default=Path("outputs/benchmark_data"))
    cli.add_argument("--run-id", default="fql_cube_cpu_smoke")
    args = cli.parse_args()
    if not (args.upstream / "agents" / "fql.py").is_file():
        cli.error("--upstream must point to a checkout of the official FQL repository")
    if Path(args.run_id).name != args.run_id or args.run_id in {"", ".", ".."}:
        cli.error("--run-id must be a single directory name")
    sys.path.insert(0, str(args.upstream.resolve()))

    import jax
    import numpy as np
    import ogbench
    from agents.fql import FQLAgent, get_config
    from envs.env_utils import EpisodeMonitor
    from utils.datasets import Dataset
    from utils.evaluation import evaluate
    from utils.flax_utils import restore_agent, save_agent

    if {device.platform for device in jax.devices()} != {"cpu"}:
        raise RuntimeError("Set JAX_PLATFORMS=cpu for the throughput check")
    results = Path("outputs/results") / args.run_id
    checkpoints = Path("outputs/checkpoints") / args.run_id
    results.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    if (results / "summary.json").exists() or (checkpoints / "params_301.pkl").exists():
        cli.error("Use a fresh run ID to preserve the existing smoke results")

    environments = {}
    for task in TASKS:
        candidate_env = ogbench.make_env_and_datasets(task, env_only=True)
        obs, _ = candidate_env.reset(seed=0)
        environments[task] = dict(observation_shape=obs.shape,
                                  action_shape=candidate_env.action_space.shape,
                                  max_episode_steps=candidate_env.spec.max_episode_steps)
        candidate_env.close()
    print(json.dumps(environments), flush=True)

    seed = 0
    np.random.seed(seed)
    task = TASKS[0]
    start = perf_counter()
    env, train, validation = ogbench.make_env_and_datasets(task, dataset_dir=str(args.dataset_dir))
    dataset_seconds = perf_counter() - start
    # Match the upstream environment adapter's action clipping.
    train["actions"] = np.clip(train["actions"], -1 + 1e-5, 1 - 1e-5)
    dataset = Dataset.create(**train)
    print(f"Loaded {dataset.size} train and {len(validation['actions'])} validation transitions", flush=True)

    config = get_config()
    config.alpha = 300.0
    example = dataset.sample(1)
    agent = FQLAgent.create(seed, example["observations"], example["actions"], config)
    start = perf_counter()
    agent, metrics = agent.update(dataset.sample(config.batch_size))
    jax.block_until_ready((agent, metrics))
    first_update_seconds = perf_counter() - start
    rate = []
    for block in range(3):
        start = perf_counter()
        for _ in range(100):
            agent, metrics = agent.update(dataset.sample(config.batch_size))
        jax.block_until_ready((agent, metrics))
        rate.append(100 / (perf_counter() - start))
        print(f"CPU block {block + 1}: {rate[-1]:.2f} updates/s", flush=True)

    metrics = {key: float(value) for key, value in metrics.items()}
    if not np.isfinite(list(metrics.values())).all():
        raise RuntimeError("Nonfinite training metrics")
    steps = 301
    save_agent(agent, str(checkpoints), steps)
    template = FQLAgent.create(seed, example["observations"], example["actions"], config)
    restored = restore_agent(template, str(checkpoints), steps)
    trained_state = jax.tree_util.tree_leaves(agent)
    restored_state = jax.tree_util.tree_leaves(restored)
    for original, recovered in zip(trained_state, restored_state, strict=True):
        np.testing.assert_array_equal(original, recovered)

    env = EpisodeMonitor(env, filter_regexes=[".*privileged.*", ".*proprio.*"])
    eval_stats, trajectories, eval_seconds = [], [], []
    obs, _ = env.reset(seed=seed)
    action_key = jax.random.PRNGKey(seed)
    np.testing.assert_array_equal(agent.sample_actions(obs, seed=action_key),
                                  restored.sample_actions(obs, seed=action_key))
    for policy in (agent, restored):
        env.reset(seed=seed)
        np.random.seed(seed)
        start = perf_counter()
        stats, episodes, _ = evaluate(policy, env, config, num_eval_episodes=5)
        eval_seconds.append(perf_counter() - start)
        eval_stats.append({key: float(value) for key, value in stats.items()})
        trajectories.append([episode["reward"] for episode in episodes])
    for stats, rewards in zip(eval_stats, trajectories, strict=True):
        np.testing.assert_allclose(stats["episode.return"], np.mean([sum(episode) for episode in rewards]))
    if trajectories[0] != trajectories[1]:
        raise RuntimeError("Checkpoint restoration changed paired evaluation rewards")
    env.close()

    summary = dict(task=task, seed=seed, steps=steps, config=config.to_dict(),
                   upstream_commit=subprocess.check_output(
                       ["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip(),
                   jax_devices=[str(device) for device in jax.devices()],
                   environments=environments, train_transitions=dataset.size,
                   validation_transitions=len(validation["actions"]), dataset_seconds=dataset_seconds,
                   first_update_seconds=first_update_seconds, updates_per_second=rate,
                   training_metrics=metrics, checkpoint=str(checkpoints / f"params_{steps}.pkl"),
                   checkpoint_equal=True, evaluation=eval_stats[0], restored_evaluation=eval_stats[1],
                   eval_seconds=eval_seconds, episode_returns=[sum(rewards) for rewards in trajectories[0]])
    (results / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: summary[key] for key in
                      ("first_update_seconds", "updates_per_second", "evaluation", "checkpoint_equal")}),
          flush=True)


if __name__ == "__main__":
    main()
