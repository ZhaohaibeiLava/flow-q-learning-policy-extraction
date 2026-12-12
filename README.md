# flow-q-learning-policy-extraction
Shared experiments on Flow Q-Learning and policy extraction.

## Available training seeds

Training seeds 0, 1, and 2 have completed 1M Original FQL updates and paired mean-Q/min-Q evaluations on Cube Single Task 5. Each scorer and candidate count uses 100 evaluation episodes per checkpoint. See the [three-seed results](EXPERIMENT_RESULTS.md) for per-seed outcomes and intervals.

The current PDF and discounted-return analysis still use seed 0. Incorporating all three training seeds into those report assets is pending. Their seed 0 conclusions should not be read as findings across training seeds.

## Hybrid FQL final report

The December 11 report studies post-training selection from a frozen FQL actor: how do candidate count and critic aggregation change return, success, and latency, and do conclusions depend on the return definition? One earlier coverage and ranking control supplies supporting context. The report retains the unchanged NeurIPS preprint format, a five-page body limit, and separate references.

- [Report PDF](output/pdf/Stats219_Final_Report.pdf)
- [LaTeX source](report/main.tex) and [self-contained Overleaf package](output/Stats219_Final_Report_Overleaf.zip)
- [Build instructions, evidence sources, and interpretation limits](report/README.md)

The current manuscript remains a one-task, seed 0 case study. Small searches improve return point estimates without improving success. Larger searches reduce success, but discounted-return point estimates remain above baseline. All direct same-K min-Q versus mean-Q intervals include zero for both returns and success. Lin et al. (2026) already study RL-trained-actor reranking and candidate-budget tradeoffs; the contribution here is the paired frozen-FQL deployment analysis with explicit metrics. The scalar control does not identify the cause of Cube outcomes.

## Stats 219 · Critic robustness and Hybrid FQL

This project first compares how FQL and IFQL respond to critic errors in a controlled single-step setting. It then evaluates Original FQL, Hybrid FQL (mean Q), and Conservative Hybrid FQL (min Q) on OGBench Cube Single Task 5. Within each training seed, all multi-step variants share its final Original FQL checkpoint. Best-of-K selection is applied only at inference time.

- [Experimental results and evidence](EXPERIMENT_RESULTS.md)
- [Current scope, artifact audit, and remaining work](PROJECT_STATUS.md)
- [Final report outline](REPORT_OUTLINE.md)
- [Handoff notes and development guidelines](AGENTS.md)

## Final report handoff

Start with the [report](report/README.md) and [outline](REPORT_OUTLINE.md) for the current narrative and metric definitions. The [discounted analysis builder](report/build_discounted_assets.py) reconstructs finite-episode discounted return from the same 1,200 records; it runs no training or rollouts. Its [12 metric rows](report/generated/discounted_metrics.csv), [18 additional paired intervals](report/generated/discounted_intervals.csv), and [provenance](report/generated/discounted_provenance.json) support the current table and three-panel figure. Matching the critic's discount does not make this sum an exact critic-value estimate because continuation and timeout conventions differ.

The main benchmark intervals use 100 paired evaluation episodes per setting from the fixed seed 0 checkpoint. The supporting coverage/ranking control uses 20 independent seeds. [Experimental results](EXPERIMENT_RESULTS.md) and [project status](PROJECT_STATUS.md) retain the broader experiment history and remaining work. Older mechanism assets and the former benchmark table and figure remain local historical files outside the current compilation bundle. The preceding delivery is in [the discounted-analysis archive](output/archive/2026-12-11-before-discounted-analysis/). Training and paired evaluation are complete for seeds 0, 1, and 2. The combined report analysis is pending; Q-normalization remains deferred.

The report is rebuilt from existing statistics and figures. Run `build_benchmark_assets.py` before `build_discounted_assets.py`; full build and validation commands are in [report/README.md](report/README.md). Retraining or reevaluating policies requires the dependencies, data, and checkpoints described below. Fetch the official FQL source separately and retain its [MIT license](https://github.com/seohongpark/fql/blob/e8cd16eb490332924dfa2492097219f181765933/LICENSE).

## Repository structure

| Path | Purpose |
| --- | --- |
| `src/` | Single-step environment, data, BC flow, FQL/IFQL, critics, evaluation, and multi-step Hybrid inference. |
| `scripts/` | Single-step training and analysis; multi-step smoke runs, full training, policy evaluation, plotting, and bootstrap analysis. |
| `tests/`, `config.py`, `environment.yml` | Single-step tests, shared hyperparameters, and the base Conda environment. |
| `outputs/upstream/fql/`, `outputs/benchmark_data/` | Pinned official source and OGBench training/validation NPZ files. |
| `outputs/{results,checkpoints,figures}/` | Raw data, summaries, model weights, and figures organized by run ID. |
| `docs/`, `Presentation_Materials/`, `output/` | Implementation history, presentation materials, and earlier project materials. |

## Reproduce the single-step experiments

Run from the project root with the existing Conda environment. Create it with `conda env create -f environment.yml` if needed. The commands below write fresh results under `outputs/reproduction/`.

```sh
export MPLCONFIGDIR="$PWD/outputs/.mpl"
conda run -n stats-219 python -m unittest discover -s tests -v
conda run -n stats-219 python -m scripts.run_experiment smoke --output outputs/reproduction
conda run -n stats-219 python -m scripts.run_experiment pilot --output outputs/reproduction
conda run -n stats-219 python -m scripts.analyze_results pilot --output outputs/reproduction
conda run -n stats-219 python -m scripts.run_experiment formal --output outputs/reproduction
conda run -n stats-219 python -m scripts.analyze_results formal --output outputs/reproduction
conda run -n stats-219 python -m scripts.run_experiment supplement --output outputs/reproduction
conda run -n stats-219 python -m scripts.analyze_results supplement --output outputs/reproduction
conda run -n stats-219 python -m scripts.check_results formal --output outputs/reproduction
conda run -n stats-219 python -m scripts.check_results supplement --output outputs/reproduction
```

Use `--output <directory>` consistently in the training and analysis commands for a separate run. A repeated run validates its saved configuration and skips completed seeds. Failures are recorded in the phase results directory. Fix the cause and rerun the same command. Resumed runs also reuse completed condition records within an interrupted seed. Experiments run serially with one Torch CPU thread.

The repository includes the formal and supplemental run configurations, per-seed summary tables, bootstrap intervals, the policy timing record, and the PDF figures cited in the experiment report. Run the commands above to regenerate the full figures, raw per-seed inputs and condition arrays, and model checkpoints. Checkpoints are CPU state dictionaries. Load `flow.pt` with `VelocityField(hidden)` and actor weights with `OneStepActor(hidden)`, then call `eval()`.

The presentation source and [results summary](Presentation_Materials/results_summary.md) are in `Presentation_Materials/`. Run `conda run -n stats-219 python -m scripts.plot_presentation` to regenerate the two slide-specific figures from the archived formal interval table.

The existing environment plot entry supports `conda run -n stats-219 python -m scripts.plot_environment --seed 0 --output-dir outputs/stage_a`. See [implementation plan](docs/implementation_plan.md) for interfaces and [progress](docs/progress.md) for verification.


The full alpha and N sweeps require the raw supplement archives and checkpoints under the same output root. Use a new run ID and point `--output outputs/reproduction` to the supplement run generated above:

```sh
conda run -n stats-219 python -m scripts.run_sensitivity --output outputs/reproduction --run-id sensitivity_reproduction
```

## Reproduce the multi-step experiments

Run from the project root in the same `stats-219` environment. The multi-step workflow was validated with Python 3.12.16 on macOS arm64 using an Apple M5 CPU. Install the versions below in addition to the single-step PyTorch dependencies in `environment.yml`. W&B is included for compatibility with the official source; project training writes local logs.

```sh
conda run -n stats-219 python -m pip install 'ogbench==1.1.0' 'gymnasium==0.29.1' 'mujoco==3.17.0' 'dm-control==1.0.50' 'jax==0.12.1' 'flax==0.12.12' 'distrax==0.1.9' 'ml_collections==1.1.0' 'wandb==0.19.11'
conda run -n stats-219 python -m pip check
```

The official source belongs in `outputs/upstream/fql`. If it is absent in a new workspace, clone it and check out the pinned commit. The two downloaded data files belong in `outputs/benchmark_data`; existing files are reused. On macOS, MuJoCo may require access to local graphics services.

```sh
git clone https://github.com/seohongpark/fql.git outputs/upstream/fql
git -C outputs/upstream/fql checkout --detach e8cd16eb490332924dfa2492097219f181765933
conda run -n stats-219 python -c 'from ogbench.utils import download_datasets; download_datasets(["cube-single-play-v0"], "outputs/benchmark_data")'
```

The following command starts a **full training reproduction**. Run it when a new training run is needed. It defaults to 1M updates and seed 0, using a separate process with `caffeinate -i`. To resume an interrupted run, keep the same run ID and add `--resume`. Training resumes from the latest complete checkpoint. Check the run's `status.json` first. To stop safely, send TERM to the worker PID recorded there.

```sh
conda run -n stats-219 python -m scripts.train_original_fql --upstream outputs/upstream/fql --run-id fql_cube_task5_seed0_reproduction
```

See [experimental results](EXPERIMENT_RESULTS.md) for the exact paths and commands for the existing 1M-update weights, mean/min-Q evaluations, paired analyses, and figures. The official checkout, large files, and many generated artifacts are excluded by the Git ignore rules. Preserve them separately or regenerate them when moving to a new workspace. To reproduce seed 1 or 2, pass `--seed 1` or `--seed 2` with a distinct run ID. Use `--match-config` to require a reference configuration to match except for the training seed. Resuming a run requires its original run ID and seed; see [project status](PROJECT_STATUS.md).
