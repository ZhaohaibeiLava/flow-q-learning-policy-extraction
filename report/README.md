# Hybrid Flow Q-Learning final report

The December 11, 2026 revision studies post-training selection from a frozen FQL actor and makes the dependence on the evaluation metric explicit. One earlier coverage and ranking control supplies supporting context. The compiled report retains the unchanged NeurIPS 2025 preprint style, with five body pages and one reference page.

## Research question and contributions

How do candidate count and critic aggregation change return, success, and latency at a fixed FQL checkpoint, and do the conclusions depend on the return definition?

The report compares Original FQL, mean-Q Hybrid FQL, and min-Q Conservative Hybrid FQL using paired episodes. It reports undiscounted return, discounted episodic return, success, and inference cost separately. Lin et al. (2026) already rerank both behavior-trained proposals and an RL-trained FM-IQL actor, and study candidate budgets and cost. This report applies an existing operation to frozen FQL; Q-trained proposals are not a basis for a generic novelty claim.

Hybrid proposals come from the Q-trained one-step actor. The supporting scalar control uses behavior-flow proposals. There is no same-checkpoint actor-versus-behavior-flow proposal ablation or complete FQL-versus-IFQL comparison.

## Read and edit

- PDF: `../output/pdf/Stats219_Final_Report.pdf`
- Editable LaTeX: `main.tex`
- Self-contained Overleaf package: `../output/Stats219_Final_Report_Overleaf.zip`

Upload the ZIP to Overleaf, select `main.tex`, and compile with pdfLaTeX. The compilation bundle contains the style, references, current numeric macros and tables, two vector figures, and validation records. No Python environment, data, or checkpoints are required to compile it.

From this directory:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

From the repository root, validate and export after compilation:

```sh
conda run -n stats-219 python report/validate_report.py
conda run -n stats-219 python report/package_report.py
```

## Main evidence

The main benchmark inputs are the committed Seed 0 results under `../outputs/results/`, read at commit `d7f888d7b3e892fa5094faf8a143b2415c93dae1`. The actor and both critics share the final 1M-update checkpoint. Candidate counts are 1, 2, 4, 8, 16, and 32, with 100 paired episodes per scoring rule and count.

`build_benchmark_assets.py` verifies the original 1,200 episode records, 12 metric rows, and 36 return/success comparison intervals. Its numeric macros and `generated/benchmark_provenance.json` remain inputs to the current report analysis.

`build_discounted_assets.py` reconstructs discounted return from the same episode lengths and success flags. It produces 12 metric rows and 18 additional paired discounted-return intervals in `generated/discounted_metrics.csv` and `generated/discounted_intervals.csv`, plus `discounted_macros.tex` and `discounted_provenance.json`. The current nine-column `metric_table.tex` contains K and both scorers' undiscounted return, discounted return, success, and latency. `figures/benchmark_metrics.pdf` and `.png` show three paired-difference panels: undiscounted return, discounted return, and success. No new rollouts are used.

A separate calculation explicitly sums each episode's geometrically weighted rewards and independently checks all 12 discounted means and 18 paired intervals. Its input and checked-output hashes are in `generated/discounted_independent_check.json`.

`build_hybrid_schematic.py` draws the training/inference diagram from the verified implementation. It is an explanatory schematic, not a measured result. Source hashes are in `generated/hybrid_schematic_provenance.json`.

## Supporting coverage and ranking control

`build_controlled_motivation.py` reads the committed sensitivity results for local overestimation at delta 0.6 and candidate counts 4, 32, and 128. It checks 60 seed-level records and independently recomputes nine mean/interval rows. The table reports 20-seed means; no paired candidate-count significance test is inferred from separate intervals. See `generated/motivation_provenance.json`.

The control uses scalar actions, a known true reward, a fixed analytic critic, and behavior-flow proposals. It shows that better candidate coverage can coexist with worse critic ranking. It neither tests twin-critic aggregation nor identifies why success declines in Cube.

Older penalty, landscape, and fitted-critic summaries and their mechanism macros remain local historical assets. The old `generated/benchmark_table.tex` and `figures/benchmark_paired.pdf` also remain local. These legacy assets are excluded from the current manuscript and compilation bundle.

## Rebuild assets

With NumPy and Matplotlib available in the existing environment, run from the repository root. Build the original benchmark inputs before the discounted analysis:

```sh
conda run -n stats-219 python report/build_hybrid_schematic.py
conda run -n stats-219 python report/build_benchmark_assets.py
conda run -n stats-219 python report/build_discounted_assets.py
conda run -n stats-219 python report/build_controlled_motivation.py
```

Then compile, validate, and export as above. The Overleaf ZIP is a compilation bundle, not the full experiment archive. This revision uses existing episodes and runs no training or policy evaluation.

## Interpretation and validation

Small searches improve return point estimates without improving success. Larger K reduces success, but every tested K greater than one retains a discounted-return point estimate above Original FQL. Success loss therefore does not itself establish discounted-return loss or critic-error exploitation. All direct same-K min-Q versus mean-Q intervals include zero for both returns and success. The report establishes neither a generally optimal K nor a reliable conservative-scoring advantage.

For length L and terminal success S, the verified single-cube rewards give R = S - L and G = -(1 - 0.99^(L-S)) / (1 - 0.99). All 1,200 records satisfy the undiscounted identity. G is a finite-episode sum with the critic's discount, reconstructed from the same episodes. It is not an exact critic-value estimate: training uses original-actor continuation and can bootstrap at timeouts, while this metric ends at recorded evaluation termination.

Pointwise paired bootstrap intervals describe evaluation variability conditional on one task and one checkpoint. They do not measure training-seed variation, have no multiple-comparison adjustment, and were not followed by held-out K selection. No trajectory-level true values, critic-calibration measurements, or ranking-error mechanism were identified.

The style file matches the [official NeurIPS 2025 archive](https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip), SHA-256 `67a960f35da6fecb5a0ce0202fa400459f4c8bb6c294f1a3fdd82fbbd39244c2`. Fonts, margins, body size, and the default preprint notice are unchanged. Table captions appear above tables and use normal-size text. Structural headings provide the only deliberate bold emphasis. Format evidence and seven primary-source reference checks remain in `generated/neurips_format_review.json` and `generated/reference_verification.json`.

Final validation checks the body-page limit, separate references, complete dependencies, embedded fonts, unresolved citations, overflow, and visual layout. The extracted Overleaf bundle is compiled separately before delivery. See `generated/integrated_validation.json` for completed checks and final hashes.

The report preceding this discounted-return revision is archived under `../output/archive/2026-12-11-before-discounted-analysis/`.
