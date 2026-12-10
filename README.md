# flow-q-learning-policy-extraction
Shared experiments on Flow Q-Learning and policy extraction.

## Stats 219 · Critic robustness and Hybrid FQL

项目先在可控单步环境比较 FQL 和 IFQL 的 critic 敏感性，再在 OGBench Cube Single Task 5 上对照 Original FQL、Hybrid FQL（mean Q）与 Conservative Hybrid FQL（min Q）。多步策略共用 Original FQL 的 checkpoint，best-of-K 只在推理阶段启用。

- [实验结果与证据](EXPERIMENT_RESULTS.md)
- [当前范围、产物审计与待办](PROJECT_STATUS.md)
- [Final Report 大纲](REPORT_OUTLINE.md)
- [交接与开发约束](AGENTS.md)

## Final Report 交接

先读 [报告大纲](REPORT_OUTLINE.md) 确定叙事与两种 Hybrid 的定义，再用 [正式实验结果](EXPERIMENT_RESULTS.md) 的逐种子或逐 episode CSV、配对区间和 PDF 图写结果。 [项目状态](PROJECT_STATUS.md) 记录证据边界与待办。Part A 的区间基于 20 个独立种子，Part B 的区间来自固定 Seed 0 checkpoint 上的 100 个配对 episodes。Original 的 Seeds 0、1、2 已训练完成，正式 Hybrid 对照仅完成 Seed 0。Q-normalization 暂缓。

仓库中的正式统计和图表可直接用于写作。重新训练或重新评估需要按下文取得依赖和数据，并生成相应 checkpoint。官方 FQL checkout 单独获取，保留其 MIT 许可证。 [上游许可证](https://github.com/seohongpark/fql/blob/e8cd16eb490332924dfa2492097219f181765933/LICENSE)

## 目录

| 路径 | 用途 |
| --- | --- |
| `src/` | 单步环境、数据、BC flow、FQL/IFQL、critic 与评估，以及多步 Hybrid 推理。 |
| `scripts/` | 单步训练和分析，以及多步环境短跑、正式训练、策略评估、绘图与 bootstrap。 |
| `tests/`、`config.py`、`environment.yml` | 单步测试、集中超参数和基础 Conda 环境。 |
| `outputs/upstream/fql/`、`outputs/benchmark_data/` | 固定的官方源码和 OGBench 训练/验证 NPZ。 |
| `outputs/{results,checkpoints,figures}/` | 依据 run ID 对应的原始数据、汇总、权重和图。 |
| `docs/`、`Presentation_Materials/`、`output/` | 实施历史、已有汇报及旧阶段材料。 |

## 单步实验复现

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

Add `--output <directory>` to both commands for a separate run. A repeated run validates its saved configuration and skips completed seeds. A failure is recorded under the phase results directory. Repair the cause and rerun the same command. New runs also reuse the completed condition records within an interrupted seed. The experiment runs serially with one Torch CPU thread.

The repository includes the formal and supplemental run configurations, per-seed summary tables, bootstrap intervals, the policy timing record, and the PDF figures cited in the experiment report. Run the commands above to regenerate the full figures, raw per-seed inputs and condition arrays, and model checkpoints. Checkpoints are CPU state dictionaries. Load `flow.pt` with `VelocityField(hidden)` and actor weights with `OneStepActor(hidden)`, then call `eval()`.

The presentation source and [results summary](Presentation_Materials/results_summary.md) are in `Presentation_Materials/`. Run `conda run -n stats-219 python -m scripts.plot_presentation` to regenerate the two slide-specific figures from the archived formal interval table.

The existing environment plot entry supports `conda run -n stats-219 python -m scripts.plot_environment --seed 0 --output-dir outputs/stage_a`. See [implementation plan](docs/implementation_plan.md) for interfaces and [progress](docs/progress.md) for verification.


完整 α、N 扫描需要同一个输出根目录中的 supplement 原始归档与 checkpoint。使用新 run ID 扫描，并用 `--output outputs/reproduction` 指向上文复跑出的 supplement：

```sh
conda run -n stats-219 python -m scripts.run_sensitivity --output outputs/reproduction --run-id sensitivity_reproduction
```

## 多步实验复现

在项目根目录使用同一个 `stats-219` 环境。已验证 Python 3.12.16、macOS arm64、Apple M5 CPU。下列版本补充 `environment.yml` 中的 PyTorch 单步依赖。W&B 版本保留用于兼容官方源码，项目训练写本地日志。

```sh
conda run -n stats-219 python -m pip install 'ogbench==1.1.0' 'gymnasium==0.29.1' 'mujoco==3.17.0' 'dm-control==1.0.50' 'jax==0.12.1' 'flax==0.12.12' 'distrax==0.1.9' 'ml_collections==1.1.0' 'wandb==0.19.11'
conda run -n stats-219 python -m pip check
```

已有源码位于 `outputs/upstream/fql`。在缺少 checkout 的新工作区，克隆并固定提交。下载的两个数据文件位于 `outputs/benchmark_data`，已有文件会被复用。macOS 上 MuJoCo 可能需要访问本机图形服务。

```sh
git clone https://github.com/seohongpark/fql.git outputs/upstream/fql
git -C outputs/upstream/fql checkout --detach e8cd16eb490332924dfa2492097219f181765933
conda run -n stats-219 python -c 'from ogbench.utils import download_datasets; download_datasets(["cube-single-play-v0"], "outputs/benchmark_data")'
```

以下是 **正式训练复现入口**，仅在需要新训练时执行。默认 1M 步、Seed 0，使用独立进程与 `caffeinate -i`。同一 run ID 的已中断训练用原命令加 `--resume`，从最新完整 checkpoint 恢复。先检查该运行的 `status.json`；安全停止使用其中的 worker PID 发送 TERM。

```sh
conda run -n stats-219 python -m scripts.train_original_fql --upstream outputs/upstream/fql --run-id fql_cube_task5_seed0_reproduction
```

现有 1M 权重、mean/min Q 正式评估、配对分析和图的精确路径与命令见 [实验结果](EXPERIMENT_RESULTS.md)。官方 checkout、大文件及大部分新结果在现有 Git 忽略范围内，换工作区时需另行保留或按命令重建。Seeds 1、2 已完成正式训练。使用 `--seed 1` 或 `--seed 2` 与独立 run ID 复现，恢复时保留原 run ID 和 seed。配置与定期评估见 [实验结果](EXPERIMENT_RESULTS.md)。
