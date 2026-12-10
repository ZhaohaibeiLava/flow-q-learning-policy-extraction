# Final Report 大纲

暂定题目 **Hybrid Flow Q-Learning: Critic Robustness and Inference-Time Candidate Selection**

## 1. Introduction

从性能、鲁棒性和推理开销的取舍切入。提出两个问题。第一，critic 误差会怎样影响训练阶段的 Q 梯度和推理阶段的候选排序。第二，能否用 FQL 训练后的一步 actor 加少量搜索改善多步控制，以及 min Q 是否能缓解大 K 的退化。

## 2. Background

说明官方 FQL 的 BC flow、一步 actor 与 critic，以及 IFQL 用 BC flow 生成候选后排序的机制。明确 Part A 是解析单步对照，Part B 使用官方 JAX FQL。解释 α 与 N 的角色，与 Hybrid 的 K 分开使用。

## 3. Controlled Critic Robustness

- **设计**。共享行为数据和评估潜变量，介绍准确 critic、局部高估、平滑误差和 20 个配对训练种子。
- **回报与机制**。同时报告绝对回报和相对自身基线的降幅。用候选覆盖损失、排序损失解释局部误差下的突变，并保留平滑误差的异质性。
- **敏感性**。α 增大时相对降幅缩小，基线回报也改变。N 增大改善候选覆盖，排序误差可能抵消收益。此处的 IFQL 使用 BC flow 候选，为多步 Hybrid 设计提供动机。

## 4. Proposed Methods

设 (s) 是当前状态，冻结的一步 actor 为 (pi_	heta)，两个在线 critic 为 (Q_1,Q_2)。对 (K>1)，以标准高斯噪声生成动作 (a_i=operatorname{clip}(pi_	heta(s,z_i),-1,1))，并执行 (a_{i^*})，其中 (i^*=argmax_{1le ile K} S(s,a_i))。

- **Hybrid FQL** 使用 (S(s,a)=(Q_1(s,a)+Q_2(s,a))/2)。
- **Conservative Hybrid FQL** 使用 (S(s,a)=min{Q_1(s,a),Q_2(s,a)})。

(K=1) 直接调用官方 `sample_actions`。第一个 latent 使用官方随机键，其余使用派生键，使较小 K 的候选序列是较大 K 的前缀。所有 K 与两种评分方式复用同一个 Original FQL checkpoint，评分规则只在推理时使用。 [策略实现](src/hybrid_fql.py) · [评估入口](scripts/evaluate_hybrid_fql.py)

## 5. Multi-Step Benchmark

- **协议**。使用 Cube Single Task 5。Original FQL 训练 1M 更新，固定 checkpoint 比较 K=1、2、4、8、16、32；每组 100 个配对 episodes。三个独立训练种子均已完成 Original 训练和正式 Hybrid 配对对照。训练日志的 50-episode 定期评估单列。
- **回报与成功率**。先给描述性结果，随后给相同 K 的 min vs. mean 和两种策略相对 Original 的配对区间。按训练种子呈现小 K 的回报差、大 K 的成功率差及同 K 的 min Q 对照，区分可重复模式和随训练种子变化的结果。
- **推理开销**。给出预热后单动作延迟、return–latency 图与评估轮换协议。分开报告受控批量计时和多步单动作计时。不同评分方式的计时来自独立运行。

## 6. Discussion

讨论候选覆盖和 critic 评分之间的取舍。Part A 的解析误差证据能解释为何新增候选可能带来排序问题，Part B 的回报和成功率支持这一动机，当前证据没有识别多步退化的具体因果机制。说明单任务、训练种子有限、bootstrap 层级与多重比较限制。Q-normalization 和真实环境额外 critic 扰动留在范围说明，不列为完成的消融。

## 7. Conclusion

总结三套 checkpoint 下的小 K 回报与大 K 成功率，说明哪些方向重复。逐点区间仍只描述各固定 checkpoint 内的评估变异。定稿的表格、置信区间、图和数据路径取自 [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md)，范围和剩余事项取自 [PROJECT_STATUS.md](PROJECT_STATUS.md)。
