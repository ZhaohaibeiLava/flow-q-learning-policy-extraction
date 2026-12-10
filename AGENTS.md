# Stats 219 项目开发规范

- 用户当前指定的关卡决定本轮交付范围。Proposal §3–7 是实验规格，Implementation Guide §10–12 提供实施顺序、示例和验收参考。讲义中的手算样例、可复制指令和待定参数作为参考。
- 每关开工前说明输入、输出、拟改文件和检查办法。交付实际改动、可复跑命令、实际输出和待解决问题，更新 [开发进度](docs/progress.md)。默认经用户验收后推进；用户明确授权无人值守时，按已定验收标准自动推进。
- 使用已有 Conda 环境 `stats-219`，默认 CPU。从项目根目录运行 `conda run -n stats-219 python …`。沿用 Python、NumPy、PyTorch 和现有 Matplotlib。保留可用的入口和产物；新增目录和模块在对应关卡实际需要时创建。
- 保持 Proposal 的公式、实验参数和研究设计。需要改变已确定的接口或研究设计时，先说明原因、影响和拟议改法，征得用户同意。试跑待定参数按 [实施计划](docs/implementation_plan.md) 记录并在正式实验前冻结。
- 优先保证科学正确、可复现和可读。复用真实回报、状态编码、Euler 积分和配对输入的实现。遵守计划中的梯度边界、随机流及输出约定。验收依据是实验实现正确且结果可追查，研究假设的支持程度由正式结果决定。
- 核心实验代码放在 `src/`，执行入口放在 `scripts/`，自动化测试放在 `tests/`，集中配置放在根目录 `config.py`。新运行按 `outputs/results/`、`outputs/figures/` 和 `outputs/checkpoints/` 存放产物，用相同运行 ID 关联。

## 后续会话交接

- 优先阅读 [PROJECT_STATUS.md](PROJECT_STATUS.md)、[EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md)、[REPORT_OUTLINE.md](REPORT_OUTLINE.md) 和 [README.md](README.md)。旧排期、原单步报告和 [开发进度](docs/progress.md) 用于历史追溯。结果以运行清单、原始数据、日志和 checkpoint 为准。
- 当前多步范围只有 Cube Single Task 5，比较官方 Original FQL、mean-Q Hybrid 与 min-Q Conservative Hybrid。Q-normalization 关闭。Seeds 0、1、2 均已完成 Original FQL 训练，正式 Hybrid 策略对照仅完成 Seed 0。新训练使用授权的不同 run ID，并显式传入 `--seed`。
- 单步使用 PyTorch，多步复用 `outputs/upstream/fql` 的固定官方 JAX 提交。保持官方训练机制，扩展放在项目自身模块。复用同一 checkpoint 和配对评估种子，不将固定 checkpoint 的 episode-bootstrap 区间解释为训练种子间的不确定性。
- 保留本地正式数据和权重的原路径，避免打断恢复、哈希核验和引用。大部分新产物按现有 Git 忽略规则存于本地。区分实际已完成结果、短跑、历史计划与候选扩展。
