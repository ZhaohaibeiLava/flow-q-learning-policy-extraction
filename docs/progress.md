# 开发进度

## 2026-11-30 架构规划，待审核

- 阅读 Proposal 和 13 页 Implementation Guide，核对两类扰动公式、阶段顺序、配对与统计口径。
- 已有 `environment.py`、`run_step1.py`、`output/step1/` 的 seed 0 CSV 和 PNG。另有 `midterm/` 课程材料、`park25f.pdf` 和 `output/pdf/` 实施讲义。当前目录未检测到 Git 仓库。
- 本轮新增 `AGENTS.md`、`docs/implementation_plan.md`、`docs/progress.md`。已有实验脚本和项目产物均保留，复跑结果写在临时目录。

### 实际检查

从项目根目录运行：

```sh
run_dir=$(mktemp -d /tmp/stats219-review.XXXXXX)
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$run_dir/mpl" conda run -n stats-219 python run_step1.py --seed 0 --output-dir "$run_dir/step1"
cmp output/step1/behavior_seed_0.csv "$run_dir/step1/behavior_seed_0.csv"
```

命令通过。三个状态各 1,000 行，动作均在 [-2,2]。在 a=-0.9 时，s₁、s₂ 显示回报 1.000000、0.500000。CSV 与已有结果逐字节一致。复跑直方图中三个状态均在预期中心附近出现两峰。此次检查覆盖现有阶段 A 的 seed 0 路径，阶段验收仍由用户确认。

### 阶段清单

- [x] 交付项目级规范、架构与验收计划
- [x] 用户指定采用截图中的目录架构，规划已更新
- [x] 迁移阶段 A 文件并自动验收
- [x] B 条件 BC flow 与 20 步 Euler 采样
- [x] C 两类扰动及固定候选 best-of-N
- [x] D 纯蒸馏与 Q 指导 actor
- [x] E1 单种子计时、三个试跑种子验证及冻结配置
- [x] E2 二十个独立正式种子、配对统计和出图
- [x] E3 预设补充实验

训练预算、试跑和正式种子清单、诊断口径、bootstrap 设置与补充强度留待试跑阶段记录和冻结。B 及之后的模型、训练和统计尚未实现或测试。下一步见本页最新记录。

## 2026-12-01 按截图调整架构

- 更新三份规划文档，采用根目录配置、`src/` 核心模块、`scripts/` 入口与按类型归档的 `outputs/`。
- 本轮只修改 Markdown。现有 A 脚本与历史产物仍在原位置。已检查目标树、接口表和产物路径一致，且 Markdown 本地链接可解析；本轮未运行实验。
- 下一步在用户授权后迁移 A 的环境、数据和绘图代码，以已有 seed 0 CSV 及逐状态直方图复验。阶段 A 验收后再进入 B。

## 无人值守实现

已审查现有阶段 A、提案、讲义和规划。当前目录无 Git 元数据。已有环境成功导入 Torch、NumPy 和 Matplotlib。新任务授权自动通过各阶段验证后推进。

### 阶段 A–D 与 pilot 实际验收

- A：环境与数据模块已迁移，旧入口保留。新入口重跑 seed 0，CSV 与历史文件逐字节一致。
- B：条件速度场、线性流匹配、20 步 Euler、冻结教师及权重保存已实现。三个 pilot 的最大模式质量差分别为 5.25、4.55、3.80 个百分点。
- C：两类解析扰动和固定候选已实现；测试覆盖零扰动、局部峰、有限差分、傅里叶单点矩和 argmax 平分。
- D：同一纯蒸馏模型、配对批次、独立优化器；Q 项单独反传测试通过。三个 pilot 的蒸馏模式质量差均不超过 2.30 个百分点。
- E1：5 项单元测试通过。Smoke seed 91 两次运行的 14 个 NPZ 数组文件逐项值一致，所有非计时指标一致。三个 pilot（101–103）已完成并出图。冻结 flow/蒸馏/指导步数 6000/2500/1200，其他训练规格沿用讲义起点；正式种子 1001–1020。代表性扰动设为 δ=0.60、σ=0.30，命中定义为距次优中心 ≤w，近零梯度阈值 1e-5，配对 bootstrap 10,000 次，分析种子 2026。

- 恢复测试通过。在独立 smoke 运行模拟缺失最后一条条件完成记录，续跑保留先前条件与计时，复算最后条件得到相同非计时指标；完整运行再次启动时被跳过。
- 测试增至 6 项并全过，新增冻结教师、配对训练、原始 actor 权重和候选前缀验证。归档审计已核验 pilot 的 3 个 seed 与 39 个条件。

### E2 正式主实验

- 已完成正式种子 1001–1020，260 份主条件归档全部通过重算审计。无正式种子排除。
- 已保存 20 个种子的逐种子结果、配对 bootstrap 区间、主图和诊断图。命令见 README。
- E3 正在执行。补充结果与主结果使用同一个正式种子清单，单独归档。

### E3 补充实验与交付

- 20 个种子均完成 α=0.3/3、N=128 和 ℓ=0.10 的补充检查，逐种子数据和配对区间已保存。280 份补充条件归档通过审计，正式与补充图分别有 18 和 19 组 PNG/PDF。
- 已交付根目录 README、Conda 配置、冻结的运行清单、模型权重、实验日志和基于实际数据的报告。
- 主实验与预定补充条件均执行完成。可选拟合 critic 扩展留待后续。优先人工核对局部高估排序阈值的解释、平滑误差种子间异质性，以及报告中的绝对回报与自身基线降幅。

## 2026-12-01 汇报资料包

- 以正式和补充运行的配置、已存汇总、完成记录与现有实验报告为输入，交付 [英文汇报说明](../Presentation_Materials/results_summary.md)、5 张原图的 PNG/PDF、分运行归档的数据和 本地归档 `Presentation_Materials.zip`。
- 正式和补充运行各有 20 个已完成种子，分别覆盖 260、280 个种子与扰动条件组合。核对了已复制的 20 个源文件、英文说明中的相对链接和两张数字表。ZIP 的 21 个文件通过完整性检查。
- 从项目根目录复验压缩包可用 `unzip -tq Presentation_Materials.zip`。原图可用 `cmp outputs/figures/formal/true_return.png Presentation_Materials/figures/true_return.png` 复验，其他图表和数据的源路径见英文说明。
- 主实验和预定补充实验均已完成。资料包保留了较弱扰动下的相反结果、平滑误差的种子差异、单个种子的 BC 模式质量偏差，以及未运行的拟合 critic 扩展。本轮未重跑实验。

## 汇报图精简

- 从正式汇总 CSV 重绘真实回报和 IFQL 候选损失图，生成 `Presentation_Materials/figures/*_slides.pdf` 和对应的 PNG。回报图只保留 FQL 和 IFQL，损失图保留覆盖损失和排序损失。左右面板采用同一置信区间画法。
- 使用 `conda run -n stats-219 python scripts/plot_presentation.py` 成功生成两份单页 PDF 和两份 2160 × 828 PNG。

## 实验设计流程图

- 根据 Proposal §3–5 与实施计划整理[主实验 Mermaid 流程图](../Presentation_Materials/experiment_flow.md)，核对了两种方法使用扰动评分的时点、共享评估输入和真实回报汇总口径。实验结果沿用正式运行归档。

## 汇报第 12 页

- 在 `Presentation_Materials/main.tex` 中用三栏 Experimental Design 替换交接页，保留现有 Beamer 主题。两类扰动公式与 `src/critic.py` 一致，曲线标注为示意，页底给出评估层级。
- `tectonic -C Presentation_Materials/main.tex` 编译通过。已从包含动画覆盖页的 PDF 第 17 页渲染并检查 Beamer 第 12 页。编译器仍报告原有标题页和备份页的警告。

- 第 13 页真实回报图增加四个正式均值标注（局部 δ=0.60，平滑 σ=0.30），保留逐点 95% bootstrap 区间。复跑 `MPLCONFIGDIR=/tmp/stats219-mpl conda run -n stats-219 python scripts/plot_presentation.py` 通过，并检查 PNG 的标注和引线。

## Final presentation 英文演讲稿

- [演讲稿](../Presentation_Materials/final_presentation_script.md)覆盖实验设计、真实回报、配对降幅、候选损失及讨论。正文 444 词，含指图和翻页约 3 分 40 秒，实际时长待口头彩排确认。
- 按 `Presentation_Materials/results/{formal,supplement}/intervals.csv` 核对基线、两类误差的代表值及候选数比较。本轮沿用已归档结果。

## 2026-12-03 GitHub 首次发布

- 发布范围包含现阶段代码、测试、实验规格、复现说明和汇报源文件。正式和补充运行保留配置、逐种子汇总、区间及报告引用的 8 张 PDF 图。汇报说明和绘图脚本共用正式归档路径。
- 本地原始数组、检查点、试跑、日志、重复图表和打包副本已加入忽略规则。README 的复跑命令将新结果写入 `outputs/reproduction/`。
- 用 `conda run -n stats-219 python -m unittest discover -s tests -v` 验证，6 项测试通过。用 `conda run -n stats-219 python -m scripts.check_results formal` 和对应的 `supplement` 命令审计现有归档，两组各 20 个种子，分别通过 260 和 280 个条件归档。

## 2026-12-09 Final Report 计划

- 将报告大纲、实验清单和两天半排期整理为 [Final Report 实施方案](final_report_plan.md)。
- A1–A4 沿用已有结果。待完成事项包括 A5–A6 敏感性分析和多步 benchmark 验证，benchmark 任务与实际训练时长待试跑确认。

## 2026-12-09 Final Report A5–A6 完整敏感性扫描

- 沿用 supplement 的 20 个正式种子、冻结教师、蒸馏权重、配对训练批次与评估候选。A5 完成 α=0.1、0.3、1、3、10，新增训练 120 个 Q-guided actor。A6 完成 N=1、4、8、16、32、64、128，复用同一候选序列的前缀。两项扫描均包含准确 critic、局部 δ=0.60 和平滑 σ=0.30。
- [逐种子结果](../outputs/results/sensitivity/summary/per_seed.csv)共 720 行，[配对 bootstrap 汇总](../outputs/results/sensitivity/summary/intervals.csv)共 114 个逐点 95% 区间。[α 图](../outputs/figures/sensitivity/alpha_sensitivity.pdf)和 [N 图](../outputs/figures/sensitivity/n_sensitivity.pdf)同时提供 PNG。新增权重在 `outputs/checkpoints/sensitivity/`，运行清单与新增 actor 动作和损失历史在 `outputs/results/sensitivity/`。
- α 从 0.1 增到 10，准确 critic 下的真实回报从 0.7208 降至 0.5798，平滑误差下相对自身基线的降幅从 0.1016 缩至 0.0113。局部误差下，IFQL 扫描的平均回报在 N=4 时最高（0.7029），到 N=128 降为 0.4999。平滑误差下，均值在 N=32 达到 0.8189，之后变化较小。这些是代表性误差强度下的均值。
- 单种子试跑通过后完成全量运行。全部 20 个种子的旧网格回报和降幅与归档一致，N=32、128 的逐组选择和损失也通过核对。N=1 的排序损失为零，覆盖损失随 N 非增，两项损失之和匹配最优回报缺口。6 项单元测试和原实验入口的 smoke run 通过。
- A5–A6 已完成。多步 benchmark 验证仍待进行。

从项目根目录复跑，依赖已有的 supplement 原始归档和检查点。使用新运行 ID 可从头执行，默认 ID 会复用已完成种子并重新汇总。

```sh
MPLCONFIGDIR=/tmp/stats219-mpl conda run -n stats-219 python -m scripts.run_sensitivity --seed 1001 --run-id sensitivity_check
MPLCONFIGDIR=/tmp/stats219-mpl conda run -n stats-219 python -m scripts.run_sensitivity --run-id sensitivity_reproduction
conda run -n stats-219 python -m unittest discover -s tests -v
```

## Final Report 实验结果记录

- 新增 [Final Report 实验结果记录](../EXPERIMENT_RESULTS.md)，收录 A5–A6 完整网格、逐点 95% 区间、图注、项目相对路径和复跑命令，并索引 A1–A4 已有结果。表格直接从敏感性区间 CSV 生成，相对链接已检查。

## 2026-12-09 官方 FQL 与 OGBench CPU 环境准备

- 在现有 `stats-219`（Python 3.12.16，macOS arm64）安装官方 FQL 的 OGBench 路径依赖。已验证的直接版本为 OGBench 1.1.0、Gymnasium 0.29.1、MuJoCo 3.17.0、JAX 0.12.1、Flax 0.12.12、Distrax 0.1.9、ML Collections 1.1.0 和 W&B 0.19.11。解析得到 dm-control 1.0.50。W&B 钉在 0.19.11，因为新版不接受官方日志代码使用的 `start_method`。
- D4RL 兼容栈留待采用 D4RL 时配置。现有 NumPy 2.5.5 与 PyTorch 2.15.0 继续使用。官方 requirements 中的 MoviePy 在本次检查的源码里没有被导入。
- [官方 FQL](https://github.com/seohongpark/fql/tree/e8cd16eb490332924dfa2492097219f181765933)浅克隆到 `/tmp/stats219-official-fql`，提交 `e8cd16eb490332924dfa2492097219f181765933`。包含 FQL、IFQL、IQL、ReBRAC、SAC/RLPD 相关实现、训练和评估入口、日志与 checkpoint 保存恢复、OGBench 和 D4RL 的环境与离线数据适配，以及论文实验命令。仓库与 GitHub Releases 未发现预训练权重。
- 官方 FQL 一步策略一次采一个动作。源码已有 `normalize_q_loss`，默认关闭。启用时以停止梯度的平均绝对 Q 值倒数缩放 actor 的 Q 损失。
- `pip check` 无损坏依赖，现有单元测试通过。用 `JAX_PLATFORMS=cpu` 导入官方入口，并以 `env_only=True` 检查官方示例任务 `antmaze-large-navigate-singletask-v0`。允许访问本机图形服务后，MuJoCo reset 与单步交互成功，观测维度 29、动作维度 8、该步回报 −1.0。随机初始化的官方 FQL 在 CPU 上输出 8 维动作。OGBench 1.1.0 的 AntMaze 初始化会创建离屏渲染上下文，受限命令环境下曾卡在 macOS 图形服务。
- 尚未下载离线数据、确定正式任务或启动训练。默认训练入口配置了 W&B 在线日志，正式试跑前需明确使用本地日志。

从项目根目录可安装本次验证的直接依赖并检查：

```sh
conda run -n stats-219 python -m pip install 'ogbench==1.1.0' 'gymnasium==0.29.1' 'mujoco==3.17.0' 'dm-control==1.0.50' 'jax==0.12.1' 'flax==0.12.12' 'distrax==0.1.9' 'ml_collections==1.1.0' 'wandb==0.19.11'
conda run -n stats-219 python -m pip check
```

## 2026-12-09 Part B 候选任务与 CPU 短跑

- 根据 FQL 原论文 Table 3、官方训练命令、OGBench 文件大小和本机环境参数，比较 Cube Single Task 5、Scene Task 2 和 AntMaze Large Task 1。筛选结果及资源核对见 [Final Report 实验结果记录](../EXPERIMENT_RESULTS.md#part-b--多步-benchmark-筛选与短跑)。
- Cube Single Task 5 加载 100 万条训练和 10 万条验证 transition。官方 FQL 在 CPU 完成 301 次更新，复用官方评估与 checkpoint 工具验证 5 个真实 episodes 和恢复后逐步奖励一致。热身后吞吐 61.63 次/秒，折算 100 万步单配置约 4.5 小时。
- 推荐 Cube Single Task 5。当前 JAX 识别 CPU，PyTorch MPS 可用。已核对官方 Q-normalization 只缩放 actor 的 Q 项。正式训练尚未启动。

## 2026-12-09 Original FQL 正式训练

- 按已确认方案使用 Cube Single Task 5、seed 0、本地 CPU、`stats-219` 和 1,000,000 次离线更新。官方代码固定在 `outputs/upstream/fql` 的提交 `e8cd16eb490332924dfa2492097219f181765933`。沿用官方推荐 α=300 和其余模型默认值，Q-normalization 关闭。
- 新增 [启动入口](../scripts/train_original_fql.py)。独立会话以 `caffeinate -i` 持有防空闲休眠断言。使用本地日志，无 W&B 网络依赖。每 1,000 步记录当前 loss、吞吐、预计剩余时间和资源读数，每 5,000 步检查验证 loss。第 1 步和每 100,000 步评估 50 个 episodes 并写入独立评估日志。
- 第 1 步、每 100,000 步和安全暂停时保存原子 checkpoint，保存模型、目标网络、优化器、绝对步数、JAX、NumPy、Python 和评估环境随机状态。10 步恢复到 20 步与连续 20 步的 808 个训练及随机状态叶节点逐项一致。
- 运行 ID 为 `fql_cube_task5_seed0_1m`。记录位于 [启动命令与 PID](../outputs/results/fql_cube_task5_seed0_1m/launches.jsonl)、[当前状态](../outputs/results/fql_cube_task5_seed0_1m/status.json)、[配置](../outputs/results/fql_cube_task5_seed0_1m/config.json)、[训练日志](../outputs/results/fql_cube_task5_seed0_1m/train.log)和[评估日志](../outputs/results/fql_cube_task5_seed0_1m/evaluation.jsonl)。权重在 `outputs/checkpoints/fql_cube_task5_seed0_1m/`。

从项目根目录启动，新实验使用独立的运行 ID：

```sh
conda run -n stats-219 python -m scripts.train_original_fql --upstream outputs/upstream/fql --run-id fql_cube_task5_seed0_1m
```

暂停时向 `status.json` 中当前运行的 `pid` 发送 `TERM`，等状态变为 `paused` 后用原命令加 `--resume`。恢复从该运行最新的完整 checkpoint 继续，目标仍是绝对步数 1,000,000。

## 2026-12-09 Hybrid FQL 推理

- 新增 `src/hybrid_fql.py` 和 `scripts/evaluate_hybrid_fql.py`，基于官方 one-step actor 批量采样，按两路在线 critic 的 mean Q 选择候选。K=1 直接走官方策略。
- 使用短跑第 301 步 checkpoint 低优先级检查六种 K 的候选与选优，仅对 K=1、32 分别执行一个真实 episode。测试结果、评估口径和复跑命令已写入 [Final Report 实验结果记录](../EXPERIMENT_RESULTS.md#hybrid-fql-推理实现与功能测试)。正式训练进程继续运行。

## 2026-12-09 Original FQL 正式训练完成

- Lezhi 的本地 Part B 运行 `fql_cube_task5_seed0_1m` 于 17:12（洛杉矶时间）完成 OGBench Cube Single Task 5 的 1,000,000 次 CPU 更新，seed 0。最终 50 个评估回合的成功率为 88%，平均回报为 −91.60。已核对状态、评估日志和最终 checkpoint。
- 这次多步 benchmark 与同组成员提交至 GitHub 的单步惩罚项和训练预算实验是两组实验。Hybrid FQL 已做短跑权重的功能检查，正式 checkpoint 的 Hybrid 评估结果尚未记录。

## 2026-12-09 Hybrid FQL 正式评估

- Original FQL 已完成 100 万步。使用最终 checkpoint 固定参数，完成 K=1、2、4、8、16、32 各 100 个配对 episodes，运行耗时 86.8 秒。逐 episode CSV 的 600 行均通过环境种子、均值、样本标准差和成功率核对。
- 统一评估入口增加按 episode 轮换 K、同步预热与推理计时、逐 episode 导出和统计。出图入口生成四组 PDF/PNG。完整配置、数值、图表路径与复跑命令见 [Final Report 实验结果记录](../EXPERIMENT_RESULTS.md#hybrid-fql-正式评估)。

## Hybrid FQL 配对 bootstrap

- 基于正式评估的 100 个配对种子与 600 条 episode 记录，运行 10,000 次重采样。独立复核了全部 12 条差值与区间。统计表、图表与复跑命令见 [Final Report 实验结果记录](../EXPERIMENT_RESULTS.md#hybrid-fql-配对-bootstrap)。

## Conservative Hybrid FQL 扩展

- 在统一评估入口增加 min Q 评分，完成 Seed 0 最终 checkpoint 上的 600 个配对 episode。六个 K 的选优检查通过，K=1 与原运行逐 episode 一致。
- 新增 `scripts/compare_hybrid_fql.py`，输出三组 10,000 次配对 bootstrap 对照、合并指标和两组图。复现了既有 mean Q 对 Original 的全部区间，6 项项目测试通过。配置、结果及复现命令见 [Final Report 实验结果记录](../EXPERIMENT_RESULTS.md#conservative-hybrid-fql-正式评估)。

## 本地项目审计与文档归档

- 审计证据包括 formal / supplement 的 260 / 280 份条件归档、sensitivity 的 720 条逐种子结果与 120 份新权重、多步训练日志与 11 份 checkpoint、两次各 600 条 episode 结果与配对区间。核对 OGBench 文件和最终权重 SHA-256、两次评估的种子与 K=1 一致性、重叠 bootstrap 区间及根文档本地链接。
- `pip check` 与 6 项项目测试通过。规范入口为 [README](../README.md)、[项目状态](../PROJECT_STATUS.md)、[实验结果](../EXPERIMENT_RESULTS.md)、[报告大纲](../REPORT_OUTLINE.md) 和 [AGENTS](../AGENTS.md)。保留所有代码和实验产物的路径，本轮未训练。


## Final Report 团队交接

交接分支收录正式单步与多步证据、复现入口和更新后的 [报告大纲](../REPORT_OUTLINE.md)。本轮沿用已完成的 Seed 0 结果，未启动新实验。发布范围与本地依赖见 [README](../README.md#final-report-handoff)。

## 2026-12-10 合并前审查

- 依海贝要求审查 Lezhi 的交接分支。6 项单元测试、语法编译、13 条件 smoke 复现与数组审计通过。
- 独立重算 954 条单步区间，核对 1,560 条单步逐种子记录，以及 1,200 条多步 episode、12 行合并指标和 48 条多步区间，未发现数值差异。
- 在临时隔离的 JAX 0.12.1 环境中，用小型测试 agent 检查实际 Hybrid 代码，120 次动作选择、候选前缀、裁剪、两种评分和非法输入检查通过。
- 未发现阻止合并的问题。原实验代码和结果未改动；完整范围、命令和未重跑训练的边界见 [审查记录](branch_review_2026-12-10.md)。

## 2026-12-10 · Seeds 1 与 2 正式训练完成

两次训练均完成 100 万步。核对三个正式运行的配置仅 seed 不同，各自的 11 个定期评估点完整，最终 checkpoint 均已落盘。Seeds 1、2 的配置、日志、完成状态和复现入口纳入团队交接；权重保留在本地。正式 Hybrid 配对对照仍仅完成 Seed 0。

## 2026-12-10 · Seeds 1 与 2 正式 Hybrid 策略对照

复用两个最终 1M checkpoint，各运行 mean Q 与 min Q 的六个 K，评估种子 0–99，共新增 2,400 条逐 episode 记录。两种评分在各 checkpoint 下的 100 条 K=1 回报和成功标记一致。独立核对 checkpoint 哈希、逐 episode 汇总，并用固定 bootstrap 随机种子复算两套对照区间。逐种子汇总、正式图与可复跑命令见 [实验结果](../EXPERIMENT_RESULTS.md)。

## 2026-12-10 English README

- Rewrote all README prose, headings, navigation labels, and table descriptions in English. Preserved the experimental scope, shell commands, dependency versions, file paths, and outbound link destinations. Updated inbound README section links to match the English headings.
- Checked that the README contains no Chinese text and that all fenced shell commands and outbound link destinations match the previous version.

## 2026-12-11 Integrated final report

- Rewrote the English final report around extraction constraints, local optimization, and task performance. Integrated the audited objective-aligned controls, distance sweep, local geometry study A, fitted-critic study C, and Lezhi's Cube Task 5 benchmark.
- Preserved the official NeurIPS preprint style. The body has five pages; seven verified references occupy a separate page. Added two report-sized figures and retained the factorial and benchmark tables.
- Rechecked 49 controlled estimates, 12 factorial cells, threshold predictions and switching brackets. The benchmark asset builder independently recomputed 1,200 episode records, 12 metric rows and 36 comparison intervals. No training was run for the rewrite.
- Documented the scalar versus multidimensional distillation normalization, behavior-flow versus actor proposals, paired sampling units, single-training-seed scope, and the distinction between discounted critic values and undiscounted performance metrics.
- Source, build instructions, provenance, PDF, and Overleaf package are under `report/` and `output/`. Final compilation and layout checks are recorded in `report/generated/integrated_validation.json`.

## 2026-12-11 NeurIPS format and wording review

- Checked the official NeurIPS 2025 archive and two published NeurIPS papers. The existing style file matches the official file byte for byte.
- Restored the default preprint notice and template author layout. Removed manual font reductions from tables and captions, full-sentence bold emphasis, and page breaks before individual body sections.
- Revised lecture-style labels into short academic headings. Defined the teacher subgroup and ranking loss, explained the landscape intervention, added references to every table and figure, standardized leading zeros, and renamed figure panels (a)/(b).
- Preserved all numerical results and evidence limits. The previous PDF and Overleaf package remain archived under `output/archive/2026-12-11-before-neurips-review/`. Formatting evidence and final checks are saved with the report sources.

## 2026-12-11 Hybrid FQL mainline rewrite

- Rewrote the title, abstract, research question, contributions, methods, results, and discussion around Lezhi's Hybrid FQL deployment experiments. Earlier scalar controls now provide supporting motivation and mechanism context.
- Added a verified training/inference schematic and a compact behavior-flow candidate-count table. Checked 60 controlled seed-level rows and independently recomputed nine interval rows. Benchmark estimates and statistical claims received a separate consistency review.
- Distinguished actor-generated proposals from behavior-flow proposals, mean-Q from min-Q scoring, return from success, and within-checkpoint evaluation uncertainty from training-seed uncertainty. The report does not attribute Cube degradation to critic error or claim a reliable direct min-Q advantage.
- Preserved the unmodified NeurIPS 2025 preprint style. The final PDF has five body pages and one reference page, with all six pages rendered and visually inspected. The self-contained Overleaf ZIP compiled independently with matching text and compilation-input hashes. No new training or evaluation was run.
- Updated the report guide, outline, repository README, project status, validation record, PDF, and compilation ZIP. The preceding report remains in `output/archive/2026-12-11-before-hybrid-mainline/`. No GitHub push was performed for this rewrite.

## 2026-12-11 Metric-dependent report revision

- Reframed the research question and contributions around candidate count, critic aggregation, and metric-dependent deployment tradeoffs. The introduction no longer attributes stochastic actor outputs to incomplete optimization.
- Added discounted episodic return reconstructed from the existing episode lengths and success flags. The new builder verifies all 1,200 reward identities and produces 12 means and 18 paired intervals. A separate explicit geometric reward-sum calculation independently matches every new mean, standard deviation, and paired interval.
- Expanded the main table to both return definitions, success, and latency; replaced the two-panel benchmark plot with three paired-difference panels. All direct mean-Q versus min-Q intervals include zero across the three performance metrics. Discounted rollout return is explicitly separated from critic target values, continuation policies, reward timing, and timeout bootstrapping.
- Corrected the related-work positioning to acknowledge Lin et al.'s RL-trained actor reranking experiment. Compressed the controlled section to the behavior-flow coverage and ranking example, without claiming a Cube failure mechanism or an advantage over behavior-flow proposals.
- Preserved the official unmodified NeurIPS preprint style. The final document has five body pages and one reference page. All six pages were rendered and visually checked; fonts are embedded, citations resolve, and no overflow remains. The extracted 21-file Overleaf package compiled independently with identical text and compilation-input hashes. Final PDF and package hashes match the export manifest.
- Updated the LaTeX, PDF, Overleaf ZIP, analysis assets, report guide, outline, README, project status, reference checks, and validation records. Archived the preceding version under `output/archive/2026-12-11-before-discounted-analysis/`. No new training, environment rollouts, or GitHub push was performed.

## 2026-12-11 Discounted-analysis publication

- Prepared the current analysis builder, 12 discounted means, 18 paired intervals, figures, provenance and independent checks for the shared repository, together with the corresponding LaTeX, PDF, Overleaf package, and project documentation.
- Verified that all raw inputs required by the active builders are already tracked. Added explicit final-export exceptions and excluded local LaTeX intermediates, duplicate PDFs, and obsolete report assets from publication. Removed a stale temporary build path from the published validation metadata and refreshed the package hashes.
- The existing 1,200 episode records and original model-training code are unchanged. This publication introduces no training or environment rollout.

## 2026-12-11 Merge completed seed 1 and 2 experiments

- Integrated the two later commits on `codex/stats219-final-report`, including explicit training-seed support, the completed training records, and paired mean-Q/min-Q results for seeds 1 and 2.
- Independently checked 2,400 new episode rows, 24 summaries, and 96 interval rows. Configuration, checkpoint-manifest identity, pairing, and isolated seed/resume/monitor checks passed. Full checks and limits are recorded in [the merge review](seed_merge_review_2026-12-11.md).
- Resolved five documentation and ignore-rule conflicts while preserving the English README and both sides' progress records. Updated seed availability and reproduction instructions.
- Preserved the current seed 0 report and discounted assets byte for byte. Joint analysis and report integration of all three training seeds remain pending. No new training or policy evaluation was started for this merge.
