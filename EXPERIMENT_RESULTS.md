# Stats 219 · 正式实验结果

用于撰写 final report 的实验设计、数值结果、图表与复现来源。报告章节结构见 [Final Report 大纲](REPORT_OUTLINE.md)。GitHub 交接版提供正式 CSV、运行配置、训练与评估记录和 PDF 图。文中提到的 checkpoint、原始数组、短跑产物及 benchmark 数据路径对应原实验工作区。启动记录保留时间、参数与运行 ID，机器专用路径已改为相对路径或通用命令。

## A1–A4 · 单步 critic 鲁棒性主实验

**研究问题。** 在固定行为数据和配对输入下，区分 critic 误差如何影响训练阶段使用 Q 梯度的 FQL 与推理阶段进行候选排序的 IFQL。受控实验使用解析真实回报和人为扰动 critic，为多步实验提供机制动机。

**设计。** 三个等权状态、单步连续动作，每个种子每状态 1,000 个离线动作、2,000 个评估候选组。共享冻结的条件 BC flow，训练 6,000 步，Euler 20 步。一步 actor 蒸馏 2,500 步，Q-guided actor 1,200 步。正式主配置为 α=1、N=32，128 个潜变量候选的前 32 个用于 IFQL，FQL 使用首个潜变量。局部高估宽度 0.06，平滑误差使用 64 个 Fourier 特征、长度尺度 0.20。正式种子 1001–1020。各方法用自身准确 critic 回报计算降幅；对完整种子配对 bootstrap 10,000 次，报告逐点 95% 区间。

| 代表性设置 | FQL 真回报 | IFQL 真回报 | FQL 降幅 | IFQL 降幅 | IFQL − FQL 降幅 [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 准确 critic | 0.6601 | 0.9933 | 0 | 0 | 0 |
| 局部 δ=0.60 | 0.6474 | 0.5277 | 0.0127 | 0.4656 | 0.4529 [0.4500, 0.4559] |
| 平滑 σ=0.30 | 0.5946 | 0.8189 | 0.0654 | 0.1744 | 0.1089 [0.0614, 0.1576] |

**机制。** 覆盖损失是状态最优回报与候选组 oracle 的差，排序损失是 oracle 与 critic 所选动作回报的差。N 固定时，三种设置共享候选，覆盖损失约 0.0067。局部 δ=0.60 的排序损失达到 0.4656，平滑 σ=0.30 时为 0.1744，等于各自 IFQL 相对准确 critic 的降幅。局部 δ=0.40 时 IFQL 的平均降幅反而更小；平滑 σ=0.30 下 IFQL 仍有更高绝对回报，且 5/20 个种子的降幅比较方向与均值相反。结论限于这些已知扰动和固定回报面。

原定 E3 补充对照包括 α=0.3、3，N=128，以及平滑长度尺度由 0.20 降至 0.10。σ=0.30 时，后一个对照将平均绝对梯度误差从 1.2691 提至 2.0426，同时 FQL 和 IFQL 平均降幅分别从 0.0654、0.1744 缩至 0.0432、0.1305。详细结果与其它诊断见[原单步实验报告](experiment_report.md)。

**受控推理计时。** 独立 CPU 批量计时使用种子 1001、192 组、单线程和 7 次重复。中位批延迟 FQL 0.053 ms、IFQL N=32 为 18.71 ms、N=128 为 90.71 ms。该单位是整批，Part B 使用单状态每动作计时。 [计时配置和结果](outputs/results/formal/policy_benchmark.json)

**证据与复现。** [正式配置](outputs/results/formal/config.json) · [补充配置](outputs/results/supplement/config.json) · [主区间](outputs/results/formal/summary/intervals.csv) · [逐种子结果](outputs/results/formal/summary/per_seed.csv) · [补充区间](outputs/results/supplement/summary/intervals.csv) · [回报图](outputs/figures/formal/true_return.pdf) · [候选损失图](outputs/figures/formal/candidate_losses.pdf) · [配对降幅图](outputs/figures/formal/paired_difference.pdf)。原始输入、逐条件数组和权重分别在同名 `outputs/results/{formal,supplement}/seed_*/` 与 `outputs/checkpoints/{formal,supplement}/seed_*/`。使用 [README](README.md#reproduce-the-single-step-experiments) 的 CPU 命令复跑。

## A5–A6 · α 与 N 敏感性分析

### 实验与统计口径

- 运行 ID 为 `sensitivity`。沿用正式种子 1001–1020，三种设置为准确 critic、局部高估 δ=0.60、平滑随机误差 σ=0.30。每种子每状态使用 2,000 个评估组，先对组取均值，再等权平均三个状态。
- FQL 沿用冻结的 BC flow 和蒸馏初始化，在同一配对训练批次下训练各 α 的 Q-guided actor。补训 α=0.1、10 的三种设置，共 120 个 actor。α=0.3、1、3 使用已有补充归档。
- IFQL 从同一组 128 个候选中取长度为 N 的前缀，用对应设置的 critic 选优。各 N 共享候选顺序、真实回报与扰动。
- 表格为种子均值 [逐点 95% 置信区间]。对完整种子进行 10,000 次配对 bootstrap，分析随机种子为 2026。降幅等于同一 α 或 N 的准确 critic 回报减去受扰动回报，负值表示受扰动回报更高。

### A5 · FQL 蒸馏权重 α

| α | 准确 critic 回报 | 局部高估回报 | 局部高估降幅 | 平滑误差回报 | 平滑误差降幅 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 0.7208 [0.7105, 0.7327] | 0.6490 [0.6452, 0.6527] | 0.0718 [0.0632, 0.0818] | 0.6192 [0.5919, 0.6448] | 0.1016 [0.0722, 0.1351] |
| 0.3 | 0.6875 [0.6823, 0.6933] | 0.6490 [0.6452, 0.6529] | 0.0386 [0.0354, 0.0418] | 0.6056 [0.5810, 0.6269] | 0.0820 [0.0591, 0.1091] |
| 1 | 0.6601 [0.6560, 0.6642] | 0.6474 [0.6433, 0.6517] | 0.0127 [0.0111, 0.0142] | 0.5946 [0.5737, 0.6119] | 0.0654 [0.0471, 0.0878] |
| 3 | 0.6259 [0.6207, 0.6311] | 0.6370 [0.6320, 0.6421] | -0.0111 [-0.0131, -0.0090] | 0.5911 [0.5803, 0.6009] | 0.0347 [0.0232, 0.0479] |
| 10 | 0.5798 [0.5741, 0.5853] | 0.5958 [0.5901, 0.6012] | -0.0160 [-0.0171, -0.0149] | 0.5685 [0.5617, 0.5752] | 0.0113 [0.0050, 0.0181] |

随着 α 增大，两类误差下相对各自准确 critic 基线的平均降幅均缩小，准确 critic 下的绝对回报也从 0.7208（α=0.1）降至 0.5798（α=10）。平滑误差下，α=10 的降幅只有 0.0113，绝对回报为 0.5685，低于 α=0.1 的 0.6192。局部高估下，α=3、10 的降幅为负，比较基准随 α 改变。报告 §3.3 应同时呈现绝对回报和相对基线降幅。

**图 A5 图注。** 不同蒸馏权重下的 FQL 真实回报（左）与相对同 α 准确 critic 基线的回报降幅（右）。点为 20 个种子的均值，阴影为逐点 95% 配对 bootstrap 区间。

项目路径 `outputs/figures/sensitivity/alpha_sensitivity.pdf`。 [PDF](outputs/figures/sensitivity/alpha_sensitivity.pdf)

### A6 · IFQL 候选数 N

| N | 准确 critic 回报 | 局部高估回报 | 平滑误差回报 |
| ---: | ---: | ---: | ---: |
| 1 | 0.5292 [0.5232, 0.5352] | 0.5292 [0.5232, 0.5352] | 0.5292 [0.5232, 0.5352] |
| 4 | 0.8045 [0.7986, 0.8107] | 0.7029 [0.6995, 0.7064] | 0.7117 [0.6896, 0.7323] |
| 8 | 0.9142 [0.9097, 0.9188] | 0.6847 [0.6817, 0.6878] | 0.7802 [0.7463, 0.8123] |
| 16 | 0.9737 [0.9718, 0.9756] | 0.6041 [0.6008, 0.6075] | 0.8127 [0.7710, 0.8530] |
| 32 | 0.9933 [0.9928, 0.9938] | 0.5277 [0.5256, 0.5299] | 0.8189 [0.7733, 0.8639] |
| 64 | 0.9983 [0.9981, 0.9984] | 0.5017 [0.5013, 0.5020] | 0.8174 [0.7693, 0.8649] |
| 128 | 0.9996 [0.9995, 0.9996] | 0.4999 [0.4999, 0.4999] | 0.8146 [0.7635, 0.8648] |

| N | 覆盖损失（所有设置） | 局部高估排序损失 | 平滑误差排序损失 |
| ---: | ---: | ---: | ---: |
| 1 | 0.4708 [0.4648, 0.4768] | 0.0000 [0.0000, 0.0000] | 0.0000 [0.0000, 0.0000] |
| 4 | 0.1955 [0.1893, 0.2014] | 0.1016 [0.0982, 0.1051] | 0.0929 [0.0738, 0.1129] |
| 8 | 0.0858 [0.0812, 0.0903] | 0.2295 [0.2244, 0.2345] | 0.1339 [0.1024, 0.1664] |
| 16 | 0.0263 [0.0244, 0.0282] | 0.3696 [0.3649, 0.3741] | 0.1610 [0.1209, 0.2023] |
| 32 | 0.0067 [0.0062, 0.0072] | 0.4656 [0.4631, 0.4680] | 0.1744 [0.1293, 0.2200] |
| 64 | 0.0017 [0.0016, 0.0019] | 0.4966 [0.4962, 0.4970] | 0.1809 [0.1334, 0.2290] |
| 128 | 0.0004 [0.0004, 0.0005] | 0.4996 [0.4996, 0.4997] | 0.1850 [0.1348, 0.2361] |

覆盖损失为状态最优真实回报减去候选组内的最高真实回报。排序损失为该候选组内最高真实回报减去 critic 所选动作的真实回报。准确 critic 总能选中候选组内的最优动作，排序损失为零，因此受扰动时的排序损失也等于同 N 下相对准确 critic 的回报降幅。

准确 critic 下，N 越大，覆盖损失越低，真实回报从 N=1 的 0.5292 升至 N=128 的 0.9996。局部高估下，扫描中回报均值在 N=4 最高（0.7029）。从 N=4 增至 128，覆盖损失从 0.1955 降至 0.0004，排序损失从 0.1016 升至 0.4996，绝对回报降至 0.4999。平滑误差下，回报在 N=32 达到本次扫描的最高均值（0.8189），随后变化较小。逐点区间描述每个设置的均值不确定性。不同 N 是否有统计显著差异需要直接估计配对差值。

**图 A6 图注。** 各候选数下的 IFQL 真实回报、覆盖损失和排序损失。三种 critic 设置共享候选，因此覆盖损失共用一条曲线。点为 20 个种子的均值，阴影为逐点 95% 配对 bootstrap 区间。

项目路径 `outputs/figures/sensitivity/n_sensitivity.pdf`。 [PDF](outputs/figures/sensitivity/n_sensitivity.pdf)

### 数据、验证与复现

| 产物 | 项目路径 |
| --- | --- |
| 720 条逐种子结果 | [`outputs/results/sensitivity/summary/per_seed.csv`](outputs/results/sensitivity/summary/per_seed.csv) |
| 114 个逐点 95% 区间 | [`outputs/results/sensitivity/summary/intervals.csv`](outputs/results/sensitivity/summary/intervals.csv) |
| 运行配置 | [`outputs/results/sensitivity/config.json`](outputs/results/sensitivity/config.json) |
| 新增 actor 权重 | `outputs/checkpoints/sensitivity/`（本地） |
| 运行入口 | [`scripts/run_sensitivity.py`](scripts/run_sensitivity.py) |

全部 20 个种子的重叠网格与原补充归档一致。逐组核对了 N=32、128 的选优和损失，验证了 N=1 的排序损失为零、覆盖损失随 N 非增，以及覆盖损失与排序损失之和等于最优回报缺口。

从项目根目录运行，使用现有 supplement 原始归档和检查点。新运行 ID 会重新执行全量扫描。

```sh
MPLCONFIGDIR=/tmp/stats219-mpl conda run -n stats-219 python -m scripts.run_sensitivity --run-id sensitivity_reproduction
```

## Part B · 多步 benchmark 筛选与短跑

### 三个候选任务

以下为 OGBench 1.1.0 的 state-based 单任务版本。观测维度、动作维度及 episode 上限均在本机实例化核验。文件大小按 OGBench 官方服务器的压缩 NPZ 字节数换算为 MiB。训练和验证集的 1M/100k 是标准发布规格，Cube Single 的实际加载条数已核对。三项官方配置均使用 100 万次离线梯度更新，默认 batch size 为 256，每 10 万步评估 50 个 episodes。论文成绩是 800k、900k、1M 三次评估的成功率均值，再跨 8 个种子汇总，± 为标准差。 [FQL 原论文，Appendix B 与 Table 3](https://arxiv.org/pdf/2502.02538#page=14) · [官方复现命令](https://github.com/seohongpark/fql/tree/e8cd16eb490332924dfa2492097219f181765933#fql-on-state-based-ogbench-all-tasks) · [OGBench 数据说明](https://github.com/seohongpark/ogbench)

| 任务 | 训练 / 验证文件 | 观测 / 动作 | Episode 上限 | 官方步数与 FQL 配置 | FQL / IFQL / ReBRAC 成功率 | 难度与适用性 |
| --- | --- | ---: | ---: | --- | --- | --- |
| `cube-single-play-singletask-task5-v0` | 244.8 / 24.5 MiB | 28 / 5 | 200 | 1M，α=300，默认 Q 聚合 | 93±3% / 77±7% / 87±8% | 单立方体对角搬运，三个候选中评估最短。FQL 成功率接近上限，需同时看 episodic return 和成功率。 |
| `scene-play-singletask-task2-v0` | 254.7 / 25.6 MiB | 40 / 5 | 750 | 1M，α=300，默认 Q 聚合 | 76±9% / 0±0% / 50±13% | 涉及多对象的机械臂操作，FQL 有较大的改善空间，但策略学习和评估风险较高。 |
| `antmaze-large-navigate-singletask-task1-v0` | 231.6 / 23.2 MiB | 29 / 8 | 1,000 | 1M，α=10，`q_agg=min` | 80±8% / 24±17% / 91±10% | 稀疏奖励的长时程导航。下载文件最小，评估上限最长，动作维度也最高。 |

### Cube Single Task 5 · CPU 短跑

使用官方提交 `e8cd16eb490332924dfa2492097219f181765933` 的 FQL agent、评估和 checkpoint 接口。验证脚本直接调用这些接口，使用本地结果文件和独立的数据目录。配置为种子 0、α=300、batch 256、四层 512 单元、10 个 flow 积分步，Q-normalization 关闭。实际读取 1,000,000 条训练和 100,000 条验证 transition。

- 执行 301 次训练更新，最终训练指标均为有限值。首次更新含 JIT 编译耗时 0.94 秒。其后 3 个 100 步计时区间分别为 **60.67、60.16、64.21 次更新/秒**，合计 **61.63 次/秒**。每区间结束时等待 JAX 计算完成。计时包含采样和更新，评估与保存另计。
- 训练完成后用官方评估器跑 5 个 episodes。平均 episodic return −200，5 次全部到 200 步上限，成功率 0%。这组短跑成绩用于验证流程。官方训练与恢复接口的第一次检查在汇总阶段遇到指标键名差异，改用官方 `episode.return` 键后重跑并通过。
- 从新初始化的模板恢复第 301 步 checkpoint 后，训练状态的全部数组逐项相等。固定观测和随机键下采样动作一致，配对评估的 5 条逐步奖励序列也一致。
- 按短跑速度外推，100 万步约 4.5 小时。实际正式训练约 6 小时 51 分钟，长跑记录见下节。Hybrid 的不同 K 复用 Original 训练 checkpoint。

产物在 本地短跑摘要 `outputs/results/fql_cube_cpu_smoke_verified/summary.json`、第 301 步 checkpoint `outputs/checkpoints/fql_cube_cpu_smoke_verified/params_301.pkl`和[短跑脚本](scripts/benchmark_fql_smoke.py)。数据在 `outputs/benchmark_data/cube-single-play-v0{,-val}.npz`。从项目根目录执行，使用新运行 ID 可再跑一次 301 步。macOS 上 OGBench 初始化可能需要访问本机图形服务。

```sh
JAX_PLATFORMS=cpu conda run --no-capture-output -n stats-219 python -m scripts.benchmark_fql_smoke --upstream /tmp/stats219-official-fql --run-id fql_cube_cpu_smoke_reproduction
```

### GPU 与 Q-normalization（历史准备）

本机是 Apple M5 MacBook Air，10 核 CPU、10 核 Metal GPU、24 GB 统一内存。当前 JAX 实际只枚举 CPU，CUDA 不可用。PyTorch MPS 在允许访问本机图形服务时通过了张量操作验证。官方 FQL 使用 JAX，Apple JAX Metal 是实验插件，本次使用已验证的 CPU 后端。 [Apple JAX Metal 文档](https://developer.apple.com/metal/jax/) · [JAX 安装说明](https://docs.jax.dev/en/latest/installation.html)

Q-normalization 已从当前正式实验范围移出。官方配置 `normalize_q_loss` 默认关闭。设 \(q_i\) 为同一 batch 第 \(i\) 个、已裁剪的一步 actor 动作在两个 critic 上的平均分，则原 Q 损失为 \(-\mathrm{mean}_i(q_i)\)。启用后乘以 \(\operatorname{stopgrad}(1/\mathrm{mean}_i|q_i|)\)。分母不参与反传，源码没有 epsilon 或下限。该系数只乘 actor 的 Q 项，flow matching、α 加权的蒸馏项以及 critic 的 TD 目标按原公式计算。配置 `q_agg` 的 min/mean 用于 target critic 聚合，actor Q 项始终取两个 critic 的均值。 [官方 FQL 实现](https://github.com/seohongpark/fql/blob/e8cd16eb490332924dfa2492097219f181765933/agents/fql.py#L24-L79)

### 任务选择

最终选定 `cube-single-play-singletask-task5-v0`。200 步 episode 和低维连续控制让不同 K 的重复评估成本较低，官方 FQL 与 IFQL 已有可对照的论文成绩。Task 5 在同一单立方体数据集上比默认 Task 2 的 FQL 成功率低 4 个百分点，仍可能出现成功率天花板。应同时报告 episodic return、成功率和推理延迟。短跑验证了完整流程，为正式训练提供了起始估算。

### Original FQL · Seed 0 正式训练

**目标与配置。** 为推理策略对照训练共享 checkpoint。固定官方提交，Seed 0，Apple M5 CPU，1,000,000 次离线更新。α=300，batch 256，actor 与 critic 均为四层 512 单元，学习率 0.0003，γ=0.99，τ=0.005，10 个 flow 步，target critic 使用 mean，Q-normalization 关闭。使用 Cube Single 的 100 万条训练和 10 万条验证 transition。第 1 步及每 100,000 步保存完整状态与评估 50 个 episodes。

**完成情况。** 从洛杉矶时间 2026-12-09 10:21:54 到 17:12:58，约 6 小时 51 分钟，日志最终吞吐 40.65 步/秒。80 万、90 万、100 万步的回报分别为 −81.00、−123.94、−91.60，成功率为 96%、78%、88%。按论文取最后三个评估点，单种子平均成功率为 87.3%，平均回报 −98.85。训练日志只存这一协议的聚合结果，同一 1M checkpoint 在随后 100 个配对 episodes 下得到 Original 回报 −97.95、成功率 85%。两组数字使用不同的评估样本。跨训练种子的方差尚未估计。

[训练配置](outputs/results/fql_cube_task5_seed0_1m/config.json) · [训练指标](outputs/results/fql_cube_task5_seed0_1m/progress.jsonl) · [评估日志](outputs/results/fql_cube_task5_seed0_1m/evaluation.jsonl) · [启动与运行时刻](outputs/results/fql_cube_task5_seed0_1m/launches.jsonl) · [完成状态](outputs/results/fql_cube_task5_seed0_1m/status.json) · 本地最终 checkpoint `outputs/checkpoints/fql_cube_task5_seed0_1m/params_1000000.pkl`。启动和恢复见 [README](README.md#reproduce-the-multi-step-experiments)。

### Original FQL · Seed 1 和 Seed 2 正式训练

两次训练都从各自的随机初始化开始。三份运行清单仅 `seed` 不同。Seed 1 于 2026-12-10 04:54 完成，监控确认其最终 checkpoint 后于 04:59 启动 Seed 2，Seed 2 于 11:52 完成（洛杉矶时间）。两次新训练均保存了最终 1M checkpoint，权重保留在本地。

| Seed | 1M 回报 | 1M 成功率 | 最后三次平均回报 | 最后三次平均成功率 | 运行记录 |
| --- | ---: | ---: | ---: | ---: | --- |
| 0 | -91.60 | 88% | -98.85 | 87.3% | [配置](outputs/results/fql_cube_task5_seed0_1m/config.json) · [评估日志](outputs/results/fql_cube_task5_seed0_1m/evaluation.jsonl) · [完成状态](outputs/results/fql_cube_task5_seed0_1m/status.json) |
| 1 | -84.24 | 94% | -102.01 | 86.0% | [配置](outputs/results/fql_cube_task5_seed1_1m/config.json) · [评估日志](outputs/results/fql_cube_task5_seed1_1m/evaluation.jsonl) · [完成状态](outputs/results/fql_cube_task5_seed1_1m/status.json) |
| 2 | -130.74 | 64% | -112.53 | 82.7% | [配置](outputs/results/fql_cube_task5_seed2_1m/config.json) · [评估日志](outputs/results/fql_cube_task5_seed2_1m/evaluation.jsonl) · [完成状态](outputs/results/fql_cube_task5_seed2_1m/status.json) |

每个定期评估点使用 50 个 episodes。最后三次为 800k、900k、1M。表中结果描述 Original FQL 的定期训练评估。三套正式 Hybrid 策略对照见本页末尾的跨训练种子汇总。发布版启动记录使用通用 Python 命令和相对路径。

### Hybrid FQL 推理实现与功能测试

对每个状态，使用同一个训练好的 one-step actor 批量生成 K 个动作，裁剪到官方动作范围，然后用训练好的两个在线 critic 为候选动作打分。对每个候选取两路 Q 值的均值，执行均值最大的动作。支持 K=1、2、4、8、16、32。K=1 直接调用官方 `sample_actions`。K>1 的第一个 latent 使用同一官方随机键，其余使用派生键，使候选 noise 序列可按 K 取前缀。Conservative 评分使用同一批候选，见本页后续正式对照。 [策略实现](src/hybrid_fql.py)

统一评估入口加载同一可信本地 checkpoint，为各 K 使用相同的 episode reset seed 和逐步动作随机键。记录逐 episode 的 return 和 success，以及推理延迟的 mean、median、p95。计时从预热后的单状态策略调用到动作在主机可用，包括候选生成与重排，环境 step 和 JIT 预热在计时区间外。 [评估入口](scripts/evaluate_hybrid_fql.py)

使用第 301 步短跑 checkpoint 做 CPU 低优先级功能验证。六个 K 的候选形状、动作范围、候选前缀和 mean Q 选优均通过，K=1 与官方策略逐元素一致。另用 K=1、32 各跑一个真实 episode，均为 200 步、回报 −200、成功率 0。测试同时有后台训练，单次试跑的延迟仅用于验证采集流程。正式指标来自下文的 100-episode 对照。 本地测试记录 `outputs/results/hybrid_fql_smoke/summary.json`。

从项目根目录复跑这项轻量检查，使用独立运行 ID：

```sh
JAX_PLATFORMS=cpu nice -n 15 conda run --no-capture-output -n stats-219 \
  python -m scripts.evaluate_hybrid_fql --upstream outputs/upstream/fql \
  --config outputs/results/fql_cube_cpu_smoke_verified/summary.json \
  --checkpoint outputs/checkpoints/fql_cube_cpu_smoke_verified/params_301.pkl \
  --run-id hybrid_fql_smoke_reproduction --check-policy --k 1 32 --episodes 1
```

### Hybrid FQL 正式评估

使用 Original FQL seed 0 的最终 1,000,000 步 checkpoint，所有 K 共享冻结的 actor 和 critic 参数。任务为 Cube Single Task 5。每组 100 个 episodes，环境种子为 0–99，逐步动作随机键也按 episode 配对。串行评估，同一 episode 内轮换 K 的执行次序。回报标准差为样本标准差（ddof=1）。

本地 Apple M5 CPU 和 `stats-219`。每个 K 先运行 20 次推理并等待结果，再开始计时。延迟从单状态策略调用开始到主机拿到动作，包含实际候选生成、评分、选优和同步，在环境交互、JIT 编译和预热之外计时。整次评估用时 **86.8 秒**（洛杉矶时间 2026-12-09 20:12:05–20:13:32），包含加载 checkpoint、检查与预热。表中组别耗时为该组 episode 的累计 wall time。

| K | 平均 episodic return | 回报标准差 | 成功率 | 平均 / 中位 / P95 延迟（ms/action） | 评估耗时（s） |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | -97.95 | 54.30 | 85% | 0.161 / 0.149 / 0.212 | 9.10 |
| 2 | -87.68 | 59.59 | 84% | 0.680 / 0.644 / 0.903 | 12.46 |
| 4 | -93.68 | 68.23 | 74% | 0.686 / 0.651 / 0.899 | 13.00 |
| 8 | -101.04 | 73.65 | 65% | 0.717 / 0.683 / 0.933 | 14.32 |
| 16 | -103.36 | 76.08 | 62% | 0.755 / 0.723 / 0.988 | 14.90 |
| 32 | -111.21 | 78.33 | 57% | 0.853 / 0.813 / 1.091 | 17.04 |

K=2 的平均回报最高，比 K=1 高 10.27，成功率从 85% 变为 84%，平均推理延迟约为 K=1 的 4.2 倍。K=4 的平均回报仍高于 K=1，成功率降至 74%。K≥8 的平均回报和成功率均低于 K=1。以上为同一个训练种子的描述性比较，600 条逐 episode 记录保留了配对索引，可用于后续的配对 bootstrap。

| 产物 | 项目路径 |
| --- | --- |
| 逐 episode 原始数据 | [`outputs/results/hybrid_fql_cube_task5_seed0_1m/per_episode.csv`](outputs/results/hybrid_fql_cube_task5_seed0_1m/per_episode.csv) |
| 各 K 汇总 | [`outputs/results/hybrid_fql_cube_task5_seed0_1m/metrics.csv`](outputs/results/hybrid_fql_cube_task5_seed0_1m/metrics.csv) |
| 完整配置、checkpoint SHA-256、耗时与结果 | [`outputs/results/hybrid_fql_cube_task5_seed0_1m/summary.json`](outputs/results/hybrid_fql_cube_task5_seed0_1m/summary.json) |
| Return vs. K | [`outputs/figures/hybrid_fql_cube_task5_seed0_1m/return_vs_k.pdf`](outputs/figures/hybrid_fql_cube_task5_seed0_1m/return_vs_k.pdf) |
| Success rate vs. K | [`outputs/figures/hybrid_fql_cube_task5_seed0_1m/success_vs_k.pdf`](outputs/figures/hybrid_fql_cube_task5_seed0_1m/success_vs_k.pdf) |
| Latency vs. K | [`outputs/figures/hybrid_fql_cube_task5_seed0_1m/latency_vs_k.pdf`](outputs/figures/hybrid_fql_cube_task5_seed0_1m/latency_vs_k.pdf) |
| Performance–efficiency | [`outputs/figures/hybrid_fql_cube_task5_seed0_1m/performance_efficiency.pdf`](outputs/figures/hybrid_fql_cube_task5_seed0_1m/performance_efficiency.pdf) |

从项目根目录复跑，使用新运行 ID：

```sh
JAX_PLATFORMS=cpu conda run --no-capture-output -n stats-219 \
  python -m scripts.evaluate_hybrid_fql --upstream outputs/upstream/fql \
  --config outputs/results/fql_cube_task5_seed0_1m/config.json \
  --checkpoint outputs/checkpoints/fql_cube_task5_seed0_1m/params_1000000.pkl \
  --run-id hybrid_fql_cube_task5_seed0_1m_reproduction --k 1 2 4 8 16 32 \
  --episodes 100 --seed 0 --check-policy
MPLCONFIGDIR=/tmp/stats219-mpl conda run -n stats-219 python -m scripts.plot_hybrid_fql hybrid_fql_cube_task5_seed0_1m_reproduction
```

### Hybrid FQL 配对 bootstrap

以 K=1 为基线。对同一 evaluation seed，计算候选数 K 的指标减去 K=1 的对应指标。每次从 100 个配对种子中有放回地抽取 100 个，共 10,000 次，所有对比和指标共用抽样索引。NumPy 随机种子为 2026，区间取重采样差值均值的第 2.5 和 97.5 百分位。下表为差值均值 [逐点 95% 区间]，成功率以百分点计。

| K | 平均回报差 | 成功率差（百分点） |
| ---: | ---: | ---: |
| 2 | +10.27 [−0.86, +21.21] | −1 [−9, +7] |
| 4 | +4.27 [−8.47, +16.56] | −11 [−20, −2] |
| 8 | −3.09 [−16.66, +10.25] | −20 [−30, −11] |
| 16 | −5.41 [−19.69, +8.46] | −23 [−33, −13] |
| 32 | −13.26 [−28.89, +2.32] | −28 [−38, −18] |

K=2 的回报差点估计为正，区间仍包含零。成功率差也接近零。在 76 个两种策略都成功的配对 episode 中，K=2 平均多得 14.49 回报点。这是对共同成功子集的描述。另有 8 个种子仅 K=2 成功，9 个仅 K=1 成功。

K=4、8、16、32 的成功率差逐点区间均低于零，降幅随 K 增大而扩大。K≥8 的回报差点估计也为负，但所有 K 的回报差区间都包含零。较大 K 的退化在成功率上更清楚。区间描述固定 seed 0 checkpoint 下的 episode 变异，跨训练种子变异仍未估计。各区间未做多重比较校正。

- [统计结果 CSV](outputs/results/hybrid_fql_cube_task5_seed0_1m_bootstrap/intervals.csv) · [抽样配置](outputs/results/hybrid_fql_cube_task5_seed0_1m_bootstrap/config.json)
- [性能差异图 PDF](outputs/figures/hybrid_fql_cube_task5_seed0_1m_bootstrap/paired_performance_differences.pdf)
- [复现脚本](scripts/bootstrap_hybrid_fql.py)

从项目根目录复跑：

```sh
MPLCONFIGDIR=/tmp/stats219-mpl conda run -n stats-219 python -m scripts.bootstrap_hybrid_fql hybrid_fql_cube_task5_seed0_1m
```

### Conservative Hybrid FQL 正式评估

只将候选评分从两个在线 critics 的均值改为最小值。候选生成、裁剪、actor 和 critic 参数都沿用普通 Hybrid FQL。两组复用 Seed 0 最终 1M checkpoint，评估环境种子均为 0–99，逐 episode 的动作随机键按相同步号配对。策略选择不同动作后，实际访问的状态可以不同。K=1 直接调用官方策略，两次评估的 100 个回报和成功标记完全一致。

Min-Q 运行耗时 83.5 秒，覆盖 600 个 episodes。每种 K 预热 20 次，串行评估并按 episode 轮换执行次序，延迟排除预热、JIT 和环境交互。Mean Q 和 min Q 的延迟来自两次独立运行，适合描述量级。

| K | Mean Q 回报 | Min Q 回报 | Mean Q 成功率 | Min Q 成功率 | Mean / Min Q 平均延迟（ms/action） |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | −97.95 | −97.95 | 85% | 85% | 0.161 / 0.156 |
| 2 | −87.68 | −84.70 | 84% | 84% | 0.680 / 0.703 |
| 4 | −93.68 | −86.45 | 74% | 79% | 0.686 / 0.706 |
| 8 | −101.04 | −93.06 | 65% | 71% | 0.717 / 0.714 |
| 16 | −103.36 | −100.74 | 62% | 65% | 0.755 / 0.758 |
| 32 | −111.21 | −104.11 | 57% | 61% | 0.853 / 0.860 |

配对 bootstrap 以 evaluation seed 为重采样单位，使用 10,000 次重采样。三组对比分别为 min Q 对同 K mean Q、min Q 对 Original FQL、mean Q 对 Original FQL，共用随机种子 2026 生成的抽样索引。区间为逐点 95% percentile 区间，未做多重比较校正，只反映固定训练 checkpoint 下的 episode 变异。

- 大 K 下 min Q 的回报和成功率点估计均高于同 K mean Q。K=32 的回报差为 +7.10 [−2.46, +17.42]，成功率差为 +4 [−2, +11] 个百分点。各 K 的直接 min Q − mean Q 差值区间均包含零，缓解程度仍不确定。
- Min Q 的 K=8、16、32 成功率仍比 Original 低 14、20、24 个百分点，区间分别为 [−24, −5]、[−30, −10]、[−35, −13]。成功率的下降在 min Q 下仍存在。
- Min Q K=2 的回报为本次扫描最高。相对 Original，差值 +13.25 [+2.19, +23.80]，成功率差 −1 [−10, +7] 个百分点。相对同 K mean Q，回报差 +2.98 [−4.48, +10.45]。这组结果来自单个训练种子。

| 产物 | 项目路径 |
| --- | --- |
| Conservative 逐 episode | [`outputs/results/conservative_hybrid_fql_cube_task5_seed0_1m/per_episode.csv`](outputs/results/conservative_hybrid_fql_cube_task5_seed0_1m/per_episode.csv) |
| Conservative 完整配置与耗时 | [`outputs/results/conservative_hybrid_fql_cube_task5_seed0_1m/summary.json`](outputs/results/conservative_hybrid_fql_cube_task5_seed0_1m/summary.json) |
| 合并指标 | [`outputs/results/conservative_hybrid_fql_cube_task5_seed0_1m_comparison/metrics.csv`](outputs/results/conservative_hybrid_fql_cube_task5_seed0_1m_comparison/metrics.csv) |
| 三组配对区间 | [`outputs/results/conservative_hybrid_fql_cube_task5_seed0_1m_comparison/intervals.csv`](outputs/results/conservative_hybrid_fql_cube_task5_seed0_1m_comparison/intervals.csv) |
| 性能与延迟图 | [PDF](outputs/figures/conservative_hybrid_fql_cube_task5_seed0_1m_comparison/policy_comparison.pdf) |
| 配对差异与区间图 | [PDF](outputs/figures/conservative_hybrid_fql_cube_task5_seed0_1m_comparison/paired_differences.pdf) |

从项目根目录复跑，复用已归档的 mean Q 数据：

```sh
JAX_PLATFORMS=cpu conda run --no-capture-output -n stats-219 \
  python -m scripts.evaluate_hybrid_fql --upstream outputs/upstream/fql \
  --config outputs/results/fql_cube_task5_seed0_1m/config.json \
  --checkpoint outputs/checkpoints/fql_cube_task5_seed0_1m/params_1000000.pkl \
  --run-id conservative_hybrid_fql_reproduction --reduction min \
  --k 1 2 4 8 16 32 --episodes 100 --seed 0 --check-policy
MPLCONFIGDIR=/tmp/stats219-mpl conda run -n stats-219 \
  python -m scripts.compare_hybrid_fql hybrid_fql_cube_task5_seed0_1m conservative_hybrid_fql_reproduction
```

### Part B · 三个独立训练种子的正式配对评估

Seeds 0、1、2 各自使用 1M checkpoint。每个 checkpoint 下，两种评分各评估 K=1、2、4、8、16、32，每组 100 个配对 episodes，环境种子为 0–99。每个训练种子内，mean Q 和 min Q 的 100 条 K=1 回报及成功标记完全一致。三套区间分别对各自固定 checkpoint 的评估 episodes 重采样 10,000 次，各区间为逐点 95%。

| 训练 seed | Original K=1 | Mean Q K=2 | Min Q K=2 | Mean Q K=32 | Min Q K=32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | -97.95 / 85% | -87.68 / 84% | -84.70 / 84% | -111.21 / 57% | -104.11 / 61% |
| 1 | -94.66 / 84% | -99.52 / 74% | -100.96 / 79% | -136.75 / 40% | -136.74 / 40% |
| 2 | -145.31 / 53% | -97.20 / 84% | -107.29 / 76% | -116.92 / 53% | -109.31 / 59% |

表中单元格为平均回报 / 成功率。下表给出 K=2 的回报差和 K=32 的成功率差。

| 训练 seed | K | 指标 | Mean Q − Original | Min Q − Original | Min Q − Mean Q |
| --- | ---: | --- | ---: | ---: | ---: |
| 0 | 2 | 回报 | +10.27 [−0.86, +21.21] | +13.25 [+2.19, +23.80] | +2.98 [−4.48, +10.45] |
| 0 | 32 | 成功率（百分点） | −28.00 [−38.00, −18.00] | −24.00 [−35.00, −13.00] | +4.00 [−2.00, +11.00] |
| 1 | 2 | 回报 | −4.86 [−15.60, +5.30] | −6.30 [−17.05, +3.93] | −1.44 [−7.04, +3.42] |
| 1 | 32 | 成功率（百分点） | −44.00 [−54.00, −34.00] | −44.00 [−54.00, −34.00] | +0.00 [−6.00, +6.00] |
| 2 | 2 | 回报 | +48.11 [+35.39, +60.90] | +38.02 [+23.89, +51.96] | −10.09 [−16.78, −3.79] |
| 2 | 32 | 成功率（百分点） | +0.00 [−12.00, +11.00] | +6.00 [−6.00, +18.00] | +6.00 [+0.00, +12.00] |

- **小 K 的回报收益随训练种子变化。** K=2 两种评分在 Seed 0 和 Seed 2 的回报差点估计为正，在 Seed 1 为负且区间均含零。Seed 2 的两种 K=2 相对 Original 的回报区间均高于零。
- **K=32 的成功率在三个种子中都低于各自同评分的 K=2。** 这是逐种子点估计的比较。相对 Original，K=32 在 Seed 0、1 的成功率区间均低于零，Seed 2 的两个区间均包含零。
- **Min Q 的收益取决于 K 与训练种子。** K=32 的 min Q 相对 mean Q 回报点估计在三个 seed 中均为正，直接回报区间均含零。Seed 2 在 K=2 的方向相反，Min Q 比 Mean Q 少 10.09 回报点，区间为 [−16.78, −3.79]。各区间只反映对应固定 checkpoint 的 episode 变异，未做多重比较校正。


- Seed 0 · [mean Q episodes](outputs/results/hybrid_fql_cube_task5_seed0_1m/per_episode.csv) · [min Q episodes](outputs/results/conservative_hybrid_fql_cube_task5_seed0_1m/per_episode.csv) · [全 K 指标](outputs/results/conservative_hybrid_fql_cube_task5_seed0_1m_comparison/metrics.csv) · [配对区间](outputs/results/conservative_hybrid_fql_cube_task5_seed0_1m_comparison/intervals.csv) · [性能图](outputs/figures/conservative_hybrid_fql_cube_task5_seed0_1m_comparison/policy_comparison.pdf) · [配对差异图](outputs/figures/conservative_hybrid_fql_cube_task5_seed0_1m_comparison/paired_differences.pdf)
- Seed 1 · [mean Q episodes](outputs/results/hybrid_fql_cube_task5_seed1_1m/per_episode.csv) · [min Q episodes](outputs/results/conservative_hybrid_fql_cube_task5_seed1_1m/per_episode.csv) · [全 K 指标](outputs/results/conservative_hybrid_fql_cube_task5_seed1_1m_comparison/metrics.csv) · [配对区间](outputs/results/conservative_hybrid_fql_cube_task5_seed1_1m_comparison/intervals.csv) · [性能图](outputs/figures/conservative_hybrid_fql_cube_task5_seed1_1m_comparison/policy_comparison.pdf) · [配对差异图](outputs/figures/conservative_hybrid_fql_cube_task5_seed1_1m_comparison/paired_differences.pdf)
- Seed 2 · [mean Q episodes](outputs/results/hybrid_fql_cube_task5_seed2_1m/per_episode.csv) · [min Q episodes](outputs/results/conservative_hybrid_fql_cube_task5_seed2_1m/per_episode.csv) · [全 K 指标](outputs/results/conservative_hybrid_fql_cube_task5_seed2_1m_comparison/metrics.csv) · [配对区间](outputs/results/conservative_hybrid_fql_cube_task5_seed2_1m_comparison/intervals.csv) · [性能图](outputs/figures/conservative_hybrid_fql_cube_task5_seed2_1m_comparison/policy_comparison.pdf) · [配对差异图](outputs/figures/conservative_hybrid_fql_cube_task5_seed2_1m_comparison/paired_differences.pdf)

从项目根目录复跑 Seeds 1、2 的评估。以下命令用独立后缀保留原输出。已有 checkpoint 时只运行评估和分析。

```sh
export JAX_PLATFORMS=cpu MPLCONFIGDIR=/tmp/stats219-mpl
for seed in 1 2; do
  tag="cube_task5_seed${seed}_1m"
  mean="hybrid_fql_${tag}_reproduction"
  min="conservative_hybrid_fql_${tag}_reproduction"
  for reduction in mean min; do
    if [ "$reduction" = mean ]; then run="$mean"; else run="$min"; fi
    conda run --no-capture-output -n stats-219 python -m scripts.evaluate_hybrid_fql \
      --upstream outputs/upstream/fql --config "outputs/results/fql_${tag}/config.json" \
      --checkpoint "outputs/checkpoints/fql_${tag}/params_1000000.pkl" \
      --run-id "$run" --reduction "$reduction" --k 1 2 4 8 16 32 \
      --episodes 100 --seed 0 --check-policy
    conda run -n stats-219 python -m scripts.plot_hybrid_fql "$run"
  done
  conda run -n stats-219 python -m scripts.bootstrap_hybrid_fql "$mean"
  conda run -n stats-219 python -m scripts.compare_hybrid_fql "$mean" "$min"
done
```
