# 合并前审查记录 · 2026-12-10

审查对象是 Lezhi 上传的 `codex/stats219-final-report`，原提交为 `b62738e84f97acc6f5e4146f7689c126ee2e7531`。本次目标是检查已上传代码和结果，再通过 PR 合并到 `main`。

## 结论

没有发现阻止合并的代码正确性或结果一致性问题。实验实现、训练配置、统计表和解释保持原样。本次只补充审查记录和开发进度。

## 实际完成的检查

| 检查 | 实际结果 |
| --- | --- |
| 现有单元测试 | 6 项全部通过。 |
| Python 语法编译 | `src/`、`scripts/`、`tests/` 和根目录入口通过。 |
| 单步 smoke | Seed 91 的 13 个条件完成；原始数组、权重和候选选优审计通过；分析入口完成。 |
| 单步汇总 | 检查 1,560 条逐种子记录；独立重算 formal 280、supplement 560、sensitivity 114 条区间，共 954 条，未发现数值差异。 |
| 敏感性重叠设置 | 300 个与 supplement 重叠的设置一致；候选覆盖随 N 非增，N=1 的排序损失为零。 |
| 多步汇总 | 1,200 条 episode 记录、12 行合并指标、36 条方法对照区间和 12 条基线区间通过独立复算。 |
| 配对和清单 | 两次 K=1 的回报与成功标记完全一致；两种评分使用相同 checkpoint 哈希、训练配置和评估种子。CSV 与 summary 内嵌记录一致。 |
| 训练记录 | 最终状态为 1M 步完成；11 次定期评估及最后三次均值与当前结果文档一致。 |
| Hybrid JAX 运行 | 使用真实 JAX JIT 和小型测试 agent，完成 120 次动作选择检查，覆盖六个 K 和两种评分；33 个情形两种评分选出不同动作。候选前缀、裁剪、确定性和 NumPy 独立选优均通过；两个 `check_policy` 检查及 7 个非法输入检查通过。 |
| 上游接口 | 对照官方提交 `e8cd16eb490332924dfa2492097219f181765933` 检查采样随机键、动作裁剪和 checkpoint 恢复格式。 |

单步检查使用现有环境的 Torch 2.10.0、NumPy 2.4.4、Matplotlib 3.10.9。当前机器没有 `stats-219` 环境。Hybrid 运行检查在临时隔离环境中使用 JAX/JAXlib 0.12.1 和 NumPy 2.5.5，未改变现有环境依赖。测试 agent 验证实际策略函数的运行行为，不代表训练好的策略。

## 复查入口与证据边界

现有测试和轻量复现可从项目根目录运行，输出使用独立目录：

```sh
python -m unittest discover -s tests -v
python -m compileall -q src scripts tests config.py environment.py run_step1.py
python -m scripts.run_experiment smoke --output /tmp/stats219-review-smoke
python -m scripts.check_results smoke --output /tmp/stats219-review-smoke
MPLCONFIGDIR=/tmp/stats219-review-mpl python -m scripts.analyze_results smoke --output /tmp/stats219-review-smoke
```

统计来源为 `outputs/results/{formal,supplement,sensitivity}/summary/`，以及两种 Hybrid 的 `per_episode.csv`、`summary.json`、合并指标和 bootstrap 区间。独立复算按配对单位重采样 10,000 次，随机种子为 2026。

本次没有重新执行正式训练或 MuJoCo 轨迹。benchmark 数据、正式 checkpoint 和原始候选数组未随本次上传，无法仅凭该仓库独立重放原训练；取得这些文件或按 README 重建后才能进行端到端复现。

多步结果仍只涉及一个任务和训练种子 0。100 个配对 episodes 的区间描述固定 checkpoint 下的评估变异，不估计训练种子间方差。所有区间为逐点区间，未做多重比较校正。Min Q 相对同 K Mean Q 的直接差异区间均包含零。现有结果不识别多步退化的具体因果机制。
