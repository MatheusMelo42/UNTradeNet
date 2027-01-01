# Historical notes on the preliminary pipeline

These notes refer to the preliminary report and exploratory scripts. The thesis uses separate code in `thesis/experiments/` and `src/regressions/thesis/`. See the [review](review/README.md) for the current estimates and [replication guide](review/replication.md) for the commands.

## Inconsistencies to resolve before writing results (found 2026-12-27)

Between `reports/preliminary_advisor_report.md`, `reports/tables/gravity_ppml_main.tex`, `config/analysis.yaml` and `README.md`:

1. Alignment measure: the report's PPML table uses VoteAlign (col. 3: 0.140); the current table file uses Agreement (col. 3: 0.226; config `political.column: agree_fp`). The table's note still describes VoteAlign.
2. Vote graph threshold: report and README say 90th percentile; config has `vote_edge_min_quantile: 0.0` (full graph).
3. NMI peak: the report text says 2023 (0.26); its own table shows 0.263 in 2018 and 0.238 in 2023.
4. Permutations: report text says 499 draws and p = 0.002; its table says 9,999 and p = 0.0001.

## Code review, 2026-12-27

Must fix before writing results:
- [ ] MRQAP p-values are invalid (`src/regressions/mrqap.py`). Permutations move missing
      pairs into the sample, the correlation becomes NaN and is never counted, so p is always
      1/(n_perm+1). Reproduced on synthetic noise: r = -0.003, p = 0.002 with 499 draws.
- [ ] MRQAP keeps only the upper triangle: one direction of each directed pair (alphabetical).
- [ ] No permutation test exists for the configured vote graph (`full`); only `q90` and `median`.

Decide:
- [ ] Vote graph rule. The full graph is about 80% dense, Louvain modularity about 0.05, 2-4 communities.
- [ ] Louvain resolution: mean cross NMI runs from 0.03 to 0.74. From 1.5 upward the vote
      network splits into about 100-180 communities.
- [ ] PPML uses heteroskedasticity-robust SEs; consider clustering by country pair.
- [ ] PPML drops zero trade flows (`ppml_ready` needs exports > 0).
- [ ] "Core UNGA" column has almost the same sample as the main one (346,433 vs 346,424).

Resolved: the current political variable is `agree_fp` (coefficient 0.226). 0.140 is the old
`vote_align` run.

`data/raw/` is not in this folder, so ingestion cannot be rerun from here.
