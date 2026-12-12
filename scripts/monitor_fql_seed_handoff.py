"""Check the local Seed 1 run every ten minutes and launch Seed 2 once."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

from scripts.train_original_fql import STEPS, atomic_write, log_event, timestamp

SOURCE_ID = "fql_cube_task5_seed1_1m"
NEXT_ID = "fql_cube_task5_seed2_1m"
RESULTS = Path("outputs/results")
CHECKPOINTS = Path("outputs/checkpoints")
MONITOR = RESULTS / "fql_cube_task5_seed1_to_seed2_monitor"
INTERVAL = 600


def load_checkpoint(path):
    # These are trusted local artifacts from the project's trainer.
    with path.open("rb") as handle:
        checkpoint = pickle.load(handle)
        if handle.read(1):
            raise ValueError(f"Unexpected trailing data in {path}")
    return checkpoint


def validate_completion(status):
    import jax
    import numpy as np

    directory = CHECKPOINTS / SOURCE_ID
    final_path = directory / f"params_{STEPS}.pkl"
    if status["step"] != STEPS or Path(status["checkpoint"]).resolve() != final_path.resolve():
        raise ValueError("Completion status does not identify the final Seed 1 checkpoint")
    reference = load_checkpoint(directory / "params_1.pkl")
    final = load_checkpoint(final_path)
    required = {"step", "agent", "python_rng", "numpy_rng", "eval_rng"}
    if final.keys() != required or final["step"] != STEPS:
        raise ValueError("Final checkpoint has an unexpected schema or step")
    expected, expected_tree = jax.tree.flatten(reference["agent"])
    actual, actual_tree = jax.tree.flatten(final["agent"])
    if not actual or actual_tree != expected_tree:
        raise ValueError("Final agent state does not match the checkpoint structure")
    for before, after in zip(expected, actual):
        before, after = np.asarray(before), np.asarray(after)
        if after.shape != before.shape or after.dtype != before.dtype or not np.isfinite(after).all():
            raise ValueError("Final agent state has an invalid array")
    return final_path


def check_source():
    import psutil

    source = RESULTS / SOURCE_ID
    status = json.loads((source / "status.json").read_text())
    config = json.loads((source / "config.json").read_text())
    if config["seed"] != 1 or config["updates"] != STEPS or status["seed"] != 1:
        raise ValueError("Unexpected Seed 1 identity or training target")
    if status["state"] == "complete":
        return status
    if status["state"] not in {"initializing", "running"}:
        raise RuntimeError(f"Seed 1 {status['state']} at step {status['step']}: "
                           f"{status.get('error', 'see Seed 1 train.log')}")
    try:
        process = psutil.Process(status["pid"])
        command = process.cmdline()
        alive = (process.status() != psutil.STATUS_ZOMBIE and SOURCE_ID in command
                 and "scripts.train_original_fql" in command and "--worker" in command)
    except psutil.NoSuchProcess:
        alive = False
    if not alive:
        # The process may have written its terminal status after the first read.
        latest = json.loads((source / "status.json").read_text())
        if latest["state"] == "complete" and latest["seed"] == 1:
            return latest
        raise RuntimeError(f"Seed 1 worker exited at last recorded step {latest['step']}: "
                           f"{latest.get('error', 'no completion record; see Seed 1 train.log')}")
    return status


def monitor():
    with (MONITOR / "monitor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def report(state, **fields):
            record = dict(pid=os.getpid(), time=timestamp(), state=state, **fields)
            atomic_write(MONITOR / "status.json", record)
            log_event(MONITOR / "monitor.jsonl", record)

        try:
            while True:
                if (RESULTS / NEXT_ID).exists() or (CHECKPOINTS / NEXT_ID).exists():
                    report("seed2_output_exists", run_id=NEXT_ID)
                    return
                status = check_source()
                if status["state"] == "complete":
                    checkpoint = validate_completion(status)
                    report("starting_seed2", seed1_checkpoint=str(checkpoint), run_id=NEXT_ID)
                    command = [
                        sys.executable, "-m", "scripts.train_original_fql",
                        "--upstream", "outputs/upstream/fql", "--run-id", NEXT_ID,
                        "--seed", "2", "--match-config", str(RESULTS / SOURCE_ID / "config.json"),
                    ]
                    launch = subprocess.run(command, capture_output=True, text=True)
                    if launch.returncode:
                        raise RuntimeError(f"Seed 2 launcher failed: {launch.stderr.strip()}")
                    report("seed2_launched", launch_record=json.loads(launch.stdout))
                    return
                report("waiting", seed1_pid=status["pid"], seed1_step=status["step"],
                       seed1_state=status["state"], interval_seconds=INTERVAL)
                time.sleep(INTERVAL)
        except Exception as error:
            report("failed", error=str(error))
            raise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        monitor()
        return
    MONITOR.mkdir(parents=True, exist_ok=True)
    command = ["/usr/bin/caffeinate", "-i", sys.executable, "-u", "-m",
               "scripts.monitor_fql_seed_handoff", "--worker"]
    with (MONITOR / "monitor.log").open("a") as output:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True,
                                   env=dict(os.environ, JAX_PLATFORMS="cpu"))
    print(json.dumps(dict(launch_pid=process.pid, logs=str(MONITOR))))


if __name__ == "__main__":
    main()
