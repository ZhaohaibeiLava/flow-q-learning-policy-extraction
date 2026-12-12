# Seed 1 and 2 merge review

Source: `codex/stats219-final-report` at `2c13899bff2ec7ec7f56707f5053cebfab83fa8e`.
Target before merge: `main` at `5967268739943b3526bf8948d7f82754f7b6a135`.

## Result checks

- Independently recomputed all 2,400 new episode records and 24 seed/scorer/K summaries. Return means, sample standard deviations, success rates, episode counts, and action counts agree. The largest action-weighted latency difference is `3.33e-16` ms.
- Each setting contains 100 unique episode and environment seeds, 0 through 99. All 200 new K=1 mean/min pairs have identical returns, success indicators, and lengths.
- Independently recomputed 72 comparison interval rows and 24 mean-Q bootstrap rows with 10,000 paired resamples and RNG seed 2026. All 288 estimates and interval endpoints agree.
- Training configurations for seeds 0, 1, and 2 differ only in seed. Task, one-million-update budget, upstream commit, and dataset hashes match. Each training status records completion.
- Checkpoint hashes differ across training seeds and match between scorers within each seed. Actual weight files are not present in this clone, so these are manifest cross-checks rather than independent hashes of weight bytes. Per-action latency arrays are also unavailable; median and p95 are checked only for agreement between archived summaries.

## Code checks

- Reviewed seed propagation to Python, NumPy, FQL initialization, evaluation reset, manifests, status, and launch metadata.
- Isolated checks pass for seed bounds, resume-seed mismatch rejection, matched-seed forwarding, and reference-config forwarding.
- Reviewed and checked monitor process identity, source completion handling, explicit seed 2 launch arguments, and duplicate-output prevention.
- No training or background worker was started. The clone lacks the pinned upstream checkout, so a real JAX/OGBench resume was not rerun.

## Merge resolution and report scope

Resolved the five documentation/ignore conflicts by retaining the English README, current report instructions, and all new seed availability records. Preserved both sides' artifact ignore rules and historical progress entries.

The existing LaTeX, PDF, source ZIP, and discounted-return assets are unchanged and still analyze seed 0. The repository now contains three training seeds, but joint statistics and the three-seed manuscript revision remain pending. Individual episode-bootstrap intervals must not be interpreted as uncertainty across trained models.
