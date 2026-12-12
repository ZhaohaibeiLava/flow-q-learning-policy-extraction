# Hybrid FQL final report outline

Scope update (2026-12-11): training seeds 0, 1, and 2 and their paired evaluations are now available in main. This outline describes the current seed 0 manuscript. Joint analysis and report integration of the additional seeds remain pending.

Title: **Hybrid Flow Q-Learning: Inference-Time Selection from a Trained Actor**

The manuscript follows Lezhi's frozen-checkpoint Hybrid FQL experiments and makes metric-dependent conclusions explicit. One earlier coverage and ranking control supplies supporting context.

## Research question

How do candidate count and critic aggregation change return, success, and latency at a fixed FQL checkpoint, and do the conclusions depend on the return definition?

## Contributions and scope

1. A frozen-checkpoint deployment comparison of Original FQL, mean-Q Hybrid FQL, and min-Q Conservative Hybrid FQL. All variants share the actor and critics; K=1 calls the original sampler.
2. A paired sweep that separates undiscounted return, reconstructed discounted episodic return, success, latency, and evaluation uncertainty.
3. Supporting coverage and ranking diagnostics that motivate search risks and delimit the interpretation of benchmark results.

Generic best-of-K search and minimum-of-two-critics scoring are established ideas. Lin et al. (2026) already study reranking of an RL-trained FM-IQL actor, candidate budgets, and cost. The contribution is a paired frozen-FQL deployment study with explicit metric definitions and evidence limits, not a new generic algorithm or a novelty claim based on Q-trained proposals.

## 1. Introduction

Explain FQL's one-step, Q-trained actor. Motivate post-training candidate selection without assuming incomplete actor optimization. State the metric-dependent research question and contributions. Distinguish actor-generated Hybrid proposals from IFQL's behavior-flow proposals while acknowledging Lin et al.'s RL-trained-actor reranking ablation.

## 2. Hybrid Flow Q-Learning

Show standard FQL training once, followed by frozen-weight deployment. Generate K candidate actions from the one-step actor. Rank by either the mean or minimum of the online critics.

Explain the exact identity: min Q equals mean Q minus half the absolute critic disagreement. This is not calibrated uncertainty or a guaranteed bound on true value.

Define K=1, nested candidate noise at a fixed state and key, and batched evaluation. Estimated-score monotonicity at one state does not imply monotonic trajectory performance.

## 3. Experimental protocol

Use Cube Single Task 5 and the final seed 0 checkpoint after 1M updates. Report the training configuration and six candidate counts. Use 100 paired episodes for each scoring rule and count.

Define undiscounted return R, discounted episodic return G at gamma 0.99, success, paired bootstrap intervals, and warmed inference timing. The verified rewards imply R = S - L and G = -(1 - 0.99^(L-S)) / (1 - 0.99). Reconstruct G from all 1,200 existing episode records without new rollouts. It is a finite-episode metric, not an exact critic-value estimate because continuation-policy and timeout conventions differ.

Separate evaluation seeds from training seeds. Use the paired K=1 baseline, not the periodic training-log average. Report pointwise intervals without multiplicity adjustment or held-out K selection.

## 4. Results

Present the nine-column all-K table: K plus mean-Q and min-Q values for R, G, success, and latency. The three-panel paired-difference figure separates R, G, and success.

- Small K: both K=2 R point estimates exceed the baseline. Only min-Q K=2 has an unadjusted pointwise R interval above zero. Success is 84%, compared with the baseline's 85%.
- Large K: success declines. Both K=32 R point estimates fall below baseline, with intervals containing zero. Success loss does not automatically establish discounted-return loss or critic-error exploitation.
- Return definitions: every tested K greater than one has a higher G point estimate than baseline. Min-Q G peaks at K=4, while R peaks at K=2. These descriptive grid maxima do not establish an optimal budget; averages do not isolate completion-speed effects because the successful episode sets differ.
- Scoring rule: min-Q point estimates exceed mean Q for both returns at K greater than one, but all direct same-K intervals for R, G, and success include zero.
- Cost: report mean policy latency. Small searches incur an initial scoring cost; latency grows less than proportionally with K under the measured batching protocol.

Do not claim a generally optimal K or attribute Cube degradation to critic error without additional diagnostics.

## 5. Supporting coverage and ranking control

Keep this section secondary and compact. Use N for behavior-flow candidate count, distinct from Hybrid K.

The 20-seed local-overestimation table shows lower coverage loss but higher ranking loss as N increases. These are descriptive countwise means.

Explain the coverage/ranking decomposition using known true values and a fixed analytic critic. The control neither tests twin-critic aggregation nor identifies a mechanism along Cube trajectories. Older penalty, landscape, and fitted-critic assets remain historical and are omitted from the current manuscript and compilation bundle.

## 6. Discussion and conclusion

Answer the main question conditionally: small searches improve return point estimates without increasing success; larger searches reduce success and increase cost, while discounted returns show a different pattern. Candidate budgets must be evaluated against explicit objectives. Conservative scoring remains inconclusive.

State the principal limits: one task, one training seed, unadjusted exploratory comparisons, no held-out K selection, continuation-policy and timeout differences from the critic target, and no trajectory-level true-value or critic-calibration diagnostics. No same-checkpoint actor-versus-behavior-flow ablation establishes an advantage over behavior proposals or complete IFQL.

Training seeds 0, 1, and 2 are complete and available for the next report revision. Their joint analysis has not yet been incorporated into the current manuscript. Additional tasks and mechanism diagnostics remain proposed work.

## Artifacts and sources

- Manuscript and build guide: [report/main.tex](report/main.tex), [report/README.md](report/README.md)
- PDF and compilation ZIP: [output/pdf/Stats219_Final_Report.pdf](output/pdf/Stats219_Final_Report.pdf), [output/Stats219_Final_Report_Overleaf.zip](output/Stats219_Final_Report_Overleaf.zip)
- Benchmark implementation: [src/hybrid_fql.py](src/hybrid_fql.py), [scripts/evaluate_hybrid_fql.py](scripts/evaluate_hybrid_fql.py)
- Results and scope: [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md), [PROJECT_STATUS.md](PROJECT_STATUS.md)
- Discounted analysis: [builder](report/build_discounted_assets.py), [metrics](report/generated/discounted_metrics.csv), [paired intervals](report/generated/discounted_intervals.csv), [provenance](report/generated/discounted_provenance.json)
- Previous delivered report: [discounted-analysis archive](output/archive/2026-12-11-before-discounted-analysis/)
