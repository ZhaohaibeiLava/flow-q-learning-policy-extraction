"""Launch the pinned Original FQL offline run with local logs and resumable state."""
import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import importlib.metadata as md
import json
import math
import os
from pathlib import Path
import pickle
import random
import shlex
import shutil
import signal
import subprocess
import sys
from time import perf_counter

TASK = "cube-single-play-singletask-task5-v0"
UPSTREAM = "e8cd16eb490332924dfa2492097219f181765933"
STEPS = 1_000_000
SAVE_EVERY = 100_000
EVAL_EVERY = 100_000
LOG_EVERY = 1000


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write(path, value, binary=False):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb" if binary else "w") as handle:
        if binary:
            pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def log_event(path, record):
    with path.open("a") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
        handle.flush()


def train(args, results, checkpoints):
    import flax
    import jax
    import numpy as np
    import ogbench
    import psutil
    from agents.fql import FQLAgent, get_config
    from envs.env_utils import EpisodeMonitor
    from utils.datasets import Dataset, ReplayBuffer
    from utils.evaluation import evaluate

    if {device.platform for device in jax.devices()} != {"cpu"}:
        raise RuntimeError("Expected a CPU-only JAX worker")

    stopping = False

    def request_stop(_signal, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    status = results / "status.json"
    progress = results / "progress.jsonl"
    state = dict(pid=os.getpid(), seed=args.seed, state="initializing", step=None)

    def report(**fields):
        state.update(fields, time=timestamp())
        atomic_write(status, state)
        log_event(progress, state)
        print(json.dumps(state, allow_nan=False), flush=True)

    report()

    try:
        dataset_dir = Path("outputs/benchmark_data")
        datasets = {}
        for name in ("cube-single-play-v0.npz", "cube-single-play-v0-val.npz"):
            with (dataset_dir / name).open("rb") as handle:
                datasets[name] = hashlib.file_digest(handle, "sha256").hexdigest()
        env, train_data, val = ogbench.make_env_and_datasets(TASK, dataset_dir=str(dataset_dir))
        env.close()
        evaluation_env = EpisodeMonitor(ogbench.make_env_and_datasets(TASK, env_only=True),
                                        filter_regexes=[".*privileged.*", ".*proprio.*"])
        evaluation_env.reset(seed=args.seed)
        for data in (train_data, val):
            data["actions"] = np.clip(data["actions"], -1 + 1e-5, 1 - 1e-5)
        dataset = ReplayBuffer.create_from_initial_dataset(train_data,
                                                          size=max(2_000_000, len(train_data["actions"]) + 1))
        validation = Dataset.create(**val)
        random.seed(args.seed)
        np.random.seed(args.seed)
        example = dataset.sample(1)
        config = get_config()
        config.alpha = 300.0
        if config.normalize_q_loss or config.q_agg != "mean" or config.batch_size != 256:
            raise RuntimeError("Unexpected upstream Original FQL defaults")
        agent = FQLAgent.create(args.seed, example["observations"], example["actions"], config)
        save_every = 10 if args.smoke else SAVE_EVERY
        eval_every = 10 if args.smoke else EVAL_EVERY
        eval_episodes = 2 if args.smoke else 50
        target = 20 if args.smoke else STEPS
        end = args.stop_at or target
        manifest = dict(task=TASK, seed=args.seed, updates=target, online_steps=0,
                        save_every=save_every, eval_every=eval_every, eval_episodes=eval_episodes,
                        log_every=1 if args.smoke else LOG_EVERY,
                        upstream_commit=UPSTREAM, agent=dict(agent.config), datasets_sha256=datasets,
                        backend="cpu", python=sys.version,
                        versions={name: md.version(name) for name in
                                  ("jax", "jaxlib", "flax", "optax", "ogbench", "gymnasium", "mujoco", "numpy")})
        # JSON normalizes tuple-valued agent settings for exact comparison on resume.
        manifest = json.loads(json.dumps(manifest))
        if args.match_config is not None:
            reference = json.loads(args.match_config.read_text())
            reference["seed"] = args.seed
            if reference != manifest:
                raise RuntimeError("Training configuration differs from the reference beyond seed")
        manifest_path = results / "config.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != manifest:
                raise RuntimeError("Saved run configuration differs from the requested configuration")
        else:
            atomic_write(manifest_path, manifest)

        step = 0
        latest = None
        if args.resume:
            latest = max(checkpoints.glob("params_*.pkl"), key=lambda p: int(p.stem.split("_")[1]))
            with latest.open("rb") as handle:
                saved = pickle.load(handle)
            agent = flax.serialization.from_state_dict(agent, saved["agent"])
            step = saved["step"]
            random.setstate(saved["python_rng"])
            np.random.set_state(saved["numpy_rng"])
            evaluation_env.unwrapped.np_random.bit_generator.state = saved["eval_rng"]
        if end <= step:
            raise RuntimeError(f"Run already reached requested stop step {end}")

        def save():
            nonlocal latest
            path = checkpoints / f"params_{step}.pkl"
            if path != latest:
                if path.exists():
                    raise FileExistsError(path)
                atomic_write(path, dict(step=step, agent=flax.serialization.to_state_dict(jax.device_get(agent)),
                                        python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                                        eval_rng=evaluation_env.unwrapped.np_random.bit_generator.state),
                             binary=True)
                latest = path

        start_step = step
        report(state="running", step=step, target=target, checkpoint=str(latest) if latest else None)
        training_seconds = 0.
        window_start = perf_counter()
        while step < end and not stopping:
            agent, info = agent.update(dataset.sample(config.batch_size))
            step += 1
            log_due = step == start_step + 1 or step % manifest["log_every"] == 0 or step == end
            eval_due = step == 1 or step % eval_every == 0
            if log_due or eval_due or step % save_every == 0 or stopping:
                jax.block_until_ready((agent, info))
                training_seconds += perf_counter() - window_start
                metrics = {key: float(value) for key, value in info.items()}
                if not all(map(math.isfinite, metrics.values())):
                    raise RuntimeError(f"Nonfinite training metrics at step {step}")
                if log_due:
                    if step % 5000 == 0:
                        _, validation_info = agent.total_loss(validation.sample(config.batch_size), grad_params=None)
                        validation_metrics = {key: float(value) for key, value in validation_info.items()}
                        if not all(map(math.isfinite, validation_metrics.values())):
                            raise RuntimeError(f"Nonfinite validation metrics at step {step}")
                        metrics.update({f"validation/{key}": value for key, value in validation_metrics.items()})
                    rate = (step - start_step) / training_seconds
                    remaining = (target - step) / rate
                    free_disk = shutil.disk_usage(checkpoints).free
                    if free_disk < 256 * 2**20:
                        raise RuntimeError("Less than 256 MiB free in checkpoint volume")
                    report(step=step, metrics=metrics, updates_per_second=rate,
                           eta_seconds=remaining,
                           eta_utc=(datetime.now(timezone.utc) + timedelta(seconds=remaining)).isoformat(timespec="seconds"),
                           rss_bytes=psutil.Process().memory_info().rss,
                           available_memory_bytes=psutil.virtual_memory().available, free_disk_bytes=free_disk)
                if eval_due:
                    stats, _, _ = evaluate(agent, evaluation_env, config, num_eval_episodes=eval_episodes)
                    log_event(results / "evaluation.jsonl", dict(step=step, time=timestamp(),
                              episodic_return=float(stats["episode.return"]),
                              success_rate=float(stats["success"]), episode_length=float(stats["episode.length"])))
                if step == 1 or step % save_every == 0:
                    save()
                    report(step=step, checkpoint=str(latest))
                window_start = perf_counter()

        jax.block_until_ready(agent)
        if step > start_step:
            if not all(math.isfinite(float(value)) for value in info.values()):
                raise RuntimeError(f"Nonfinite training metrics at step {step}")
            save()
        report(state="complete" if step == target else "paused", step=step,
               checkpoint=str(latest) if latest else None)
        evaluation_env.close()
    except BaseException as error:
        report(state="failed", error=repr(error))
        raise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--upstream", type=Path, required=True)
    cli.add_argument("--run-id", required=True)
    cli.add_argument("--seed", type=int, default=0, help="Training seed (default: 0)")
    cli.add_argument("--match-config", type=Path, help="Require a reference run config to match except for seed")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--stop-at", type=int, help="Limit a smoke run to an earlier step")
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.run_id in {"", ".", ".."} or Path(args.run_id).name != args.run_id:
        cli.error("--run-id must be a single directory name")
    if not 0 <= args.seed < 2**32:
        cli.error("--seed must be an unsigned 32-bit integer")
    if args.stop_at is not None and (not args.smoke or not 1 <= args.stop_at <= 20):
        cli.error("--stop-at is only for smoke steps 1–20")
    args.upstream = args.upstream.resolve()
    git = ["git", "-C", str(args.upstream)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != UPSTREAM:
        cli.error("Official FQL checkout does not match the pinned revision")
    if subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no"], text=True).strip():
        cli.error("Official FQL checkout has modified tracked files")

    results = Path("outputs/results") / args.run_id
    checkpoints = Path("outputs/checkpoints") / args.run_id
    if args.worker:
        sys.path.insert(0, str(args.upstream))
        with (results / "worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            train(args, results, checkpoints)
        return

    if args.resume:
        if not (results / "config.json").is_file() or not list(checkpoints.glob("params_*.pkl")):
            cli.error("Resume requires the original config and a saved checkpoint")
        if json.loads((results / "config.json").read_text())["seed"] != args.seed:
            cli.error("--seed must match the saved run configuration")
    else:
        if results.exists() or checkpoints.exists():
            cli.error("Run ID already exists. Choose a fresh ID or use --resume")
        results.mkdir(parents=True)
        checkpoints.mkdir(parents=True)
    cmd = ["/usr/bin/caffeinate", "-i", sys.executable, "-u", "-m",
           "scripts.train_original_fql", *sys.argv[1:], "--worker"]
    environment = dict(os.environ, JAX_PLATFORMS="cpu", WANDB_MODE="disabled")
    with (results / "train.log").open("a") as output:
        process = subprocess.Popen(cmd, env=environment, stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    record = dict(time=timestamp(), launch_pid=process.pid, seed=args.seed,
                  command=f"JAX_PLATFORMS=cpu WANDB_MODE=disabled {shlex.join(cmd)}",
                  cwd=str(Path.cwd()), results=str(results.resolve()),
                  checkpoints=str(checkpoints.resolve()), resume=args.resume)
    log_event(results / "launches.jsonl", record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
