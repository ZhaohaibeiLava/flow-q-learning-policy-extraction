# 项目状态与本地审计

## 2026-12-11 three-seed merge

The repository now includes completed Original FQL training and paired Hybrid evaluations for seeds 0, 1, and 2. Each seed has a distinct final checkpoint and 100 paired episodes per scorer and candidate count. The current LaTeX, PDF, and discounted analysis retain their seed 0 scope; joint analysis and a three-seed report revision are pending.

## 2026-12-11 report update

The final report studies metric-dependent post-training selection from Lezhi's frozen FQL checkpoint. It separates undiscounted return, reconstructed discounted episodic return, success, and latency. Small-search return point gains do not establish success gains; larger-K success losses do not automatically establish discounted-return losses. All direct same-K mean-Q versus min-Q performance intervals include zero. Lin et al. (2026) already study RL-trained-actor reranking and candidate-budget tradeoffs, so Q-trained proposals are not a novelty basis. The report retains the unmodified NeurIPS preprint style, a five-page body limit, and separate references.

The new analysis reconstructs finite-episode discounted return from the existing 1,200 records, producing 12 metric rows and 18 additional paired intervals without new training or rollouts. It uses the critic's discount but is not an exact critic-value estimate because continuation-policy and timeout conventions differ. The current manuscript retains only the supporting coverage/ranking control; older penalty, landscape, and fitted-critic assets remain historical. See [report/README.md](report/README.md) for rebuild commands, current assets, and validation. The preceding delivery is archived under `output/archive/2026-12-11-before-discounted-analysis/`. The local audit below records the December 9 experiment workspace and remains historical.

## 当前研究范围

- Part A 保留 FQL vs. IFQL 受控 critic robustness 比较、覆盖与排序损失分解、α 与 N 敏感性。
- Part B 的核心贡献是 **Hybrid FQL** 与 **Conservative Hybrid FQL**。两者在每个训练种子内使用同一个 Original FQL 一步 actor 生成候选，分别用双 critic 的 mean Q 和 min Q 选优。改变 K 只影响推理。
- 多步实验仅使用 `cube-single-play-singletask-task5-v0`。Q-Normalization 暂缓，官方开关关闭。不开展多步 critic perturbation 实验。Scene 和 AntMaze 留作候选筛选背景。
- Seeds 0、1、2 均已完成 1M Original FQL 训练及 mean-Q/min-Q 正式配对评估。每个 checkpoint 内，各评分方式的六个 K 分别使用 100 个 episodes。训练入口支持 `--seed`，恢复时校验种子，使用 `--match-config`可检查除种子之外的配置一致性。

## 证据与剩余工作

| 状态 | 结论或事项 |
| --- | --- |
| 已验证 · 受控实验 | 局部高估在较强扰动时造成 IFQL 排序损失陡增。FQL/IFQL 的绝对回报和相对各自基线的降幅可给出不同排序。α 与 N 的完整网格已完成。 |
| 已验证 · 实现 | K=1 直接调用官方策略，两次正式评估的 100 个 K=1 回报与成功标记一致。所有对照复用最终 checkpoint。 |
| 初步证据 · Seed 0 | Mean-Q K=2 提高回报点估计，区间含零。Min-Q K=2 相对 Original 的逐点回报区间高于零。较大 K 降低成功率；min Q 相比同 K mean Q 的点估计回升，但直接对照区间含零。 |
| 已完成 · Report | Hybrid FQL 主线报告已重写。区分受控实验独立种子与固定多步 checkpoint 的评估 episode，不把 episode-bootstrap 当作训练种子间的不确定性。 |
| 已完成 · 三个训练种子 | Seeds 0、1、2 的训练与配对评估均已上传。逐种子结果见 [实验结果](EXPERIMENT_RESULTS.md)。跨种子统计与报告整合待完成，不将所有 episodes 当作独立训练种子。 |
| 已移出范围 | Q-Normalization、多任务扩展、真实环境 critic perturbation。本实验工作区未执行 learned critic 扩展；报告引用的拟合 critic 对照来自单独的前期受控研究仓库。 |

## 项目审计与归档

下表描述原实验工作区的本地审计。团队仓库的交接版另收录正式证据，入口见 [README](README.md#final-report-handoff)。正式产物以运行配置、原始记录、checkpoint 和汇总为依据。没有移动、删除或覆盖实验产物。

| 分类 | 路径及保留依据 |
| --- | --- |
| 受控正式 | `outputs/{results,figures,checkpoints}/{formal,supplement,sensitivity}/`。formal 与 supplement 各 20 个 seeds、260 与 280 个条件 NPZ；sensitivity 有 20 个 seeds、120 份新增 actor NPZ、720 行结果和 114 条区间。分别保留已发布汇总、原始输入、预测及权重。 |
| 多步正式 | `outputs/results/fql_cube_task5_seed0_1m/` 的配置、启动记录、训练/评估日志和完成状态，以及匹配 checkpoint 目录内 11 份权重（第 1 步加每 100k）。两组 600 行正式评估分别在 `hybrid_fql_cube_task5_seed0_1m` 与 `conservative_hybrid_fql_cube_task5_seed0_1m`。派生统计在 `*_bootstrap` 与 `*_comparison`，图按同 run ID 存在 `outputs/figures/`。 |
| 正式依赖 | `outputs/benchmark_data/` 的训练与验证 NPZ 哈希匹配正式配置。 `outputs/upstream/fql/` 是固定提交 `e8cd16eb490332924dfa2492097219f181765933` 的干净 checkout。评估清单中的 checkpoint 哈希均匹配本地最终权重。 |
| Pilot 与回归材料 | `pilot`（3 seeds、39 条件）、`smoke`、`sensitivity_check`、`outputs/repro_check/`、`outputs/resume_check/`。多步验证包括 `fql_cube_cpu_smoke_verified`、`fql_original_{resume,continuous}_check` 和 `hybrid_fql_smoke`。短跑的第 301 步 checkpoint 仍供功能测试。 |
| 未完成的旧试跑 | `outputs/results/fql_cube_cpu_smoke/` 为空，对应 checkpoint 目录留有第 301 步文件。旧评估汇总读取错误键名，正式短跑证据使用 `fql_cube_cpu_smoke_verified`。 |
| 历史与兼容入口 | `output/step1/` 保存早期数据与图，`output/pdf/` 保存实施讲义。`environment.py` 与 `run_step1.py` 是仍可用的兼容入口。两份 `outputs/*training_source.tar.gz` 是旧源码快照。 `midterm/`、早期 Proposal、实施计划和排期保留历史背景。 |
| 副本与临时文件 | 在展示包、正式图、正式汇总和早期重跑的 CSV/PDF/PNG 范围内发现 25 组按 SHA-256 字节相同的副本，包括正式 intervals、mode mass 和候选损失图。保留展示包及 ZIP，规范源在 `outputs/`。`__pycache__`、`outputs/.mpl`、`.DS_Store`、`.Rhistory` 是缓存或本地辅助文件。 |
| 分发边界 | 团队交接版发布正式汇总、训练与评估记录、逐 episode 数据、配对区间和 PDF 图。原始数组、benchmark 数据、官方 checkout、权重以及 pilot 和短跑产物留在实验工作区。 |

## 已核对的差异与缺口

- 训练日志最后一轮是 50 episodes，88% / −91.60；正式策略对照中的 K=1 是另一组 100 个配对 episodes，85% / −97.95。报告引用正式策略对照时使用后者。
- 原报告中的「敏感性完成」指原定 E3 小网格；完整 A5–A6 的证据以 `sensitivity` 为准。旧排期的 Q-normalization 与训练待启动状态已过时。
- `environment.yml` 只包含受控栈，官方 JAX/OGBench 的运行依赖单独列于 [README](README.md)。上游 D4RL 兼容栈没有用于本项目。
- 多步 bootstrap 以评估种子为单位，未估计训练种子间方差。Mean Q 和 min Q 延迟在独立运行采集，只作描述性对照。现有延迟档保存汇总和逐 episode 平均值，没有逐 action 时间序列。
- 原始结果、运行命令、图和细粒度数值见 [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md)。流水验证历史见 [开发进度](docs/progress.md)。
