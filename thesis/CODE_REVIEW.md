# UNTradeNet code review, 27 December 2026

## Fixed (originals in thesis/review_backup/)

1. **MRQAP p-values were invalid** (`src/regressions/mrqap.py`). Permutation moved missing pairs into
   observed cells, the statistic became NaN, and p was always 1/(n_perm+1). The code also permuted y
   although it was described as double semi-partialing, and used only half of the directed pairs.
   It now follows Dekker, Krackhardt & Snijders (2007) on all ordered pairs.
   Synthetic check, 60 countries: rejection rate at 5% with no effect is 0.05 (complete data) and
   0.08 (25% missing), 100 draws each; a planted effect is detected.
2. **Lags took the wrong year** (`add_political_lags`). `shift()` counts rows, so a gap year in a dyad
   pulled an older value. Share of affected rows, 2012-2024, from raw BACI pair presence:
   lag 1: 6.6%, lag 2: 9.0%, lag 3: 9.8%. A test was added (tests/test_features.py).

Stored MRQAP and lagged PPML results predate both fixes and should not be quoted.

## Open: affects what the thesis can claim

3. **PPML standard errors** use `vcov="hetero"`. The usual practice is clustering by country pair.
4. **No pair fixed effects.** Only exporter-year and importer-year. The structural gravity standard
   (Yotov et al. 2016) adds pair effects to deal with endogeneity of the policy variable. It would
   drop distance, border and language, and may change the agreement coefficient a lot.
5. **Zero trade flows are absent** (BACI records positive flows only). One main argument for PPML is
   that it handles zeros (Santos Silva & Tenreyro 2006). Either square the panel or justify.
6. **Columns (1)-(2) cover only 2012-2021**: CEPII Gravity V202211 has no GDP after 2021
   (n = 251,940 in col. 2 against 346,424 in col. 3).
7. **Column (5) "Core UNGA" is the same sample as column (3)** (346,433 vs 346,424). Not a robustness check.
8. **Political measure.** Main variable is the agreement score `agree_fp`. Bailey, Strezhnev & Voeten
   (2017) argue ideal points separate preference change from agenda change better than dyadic
   similarity. At least report ideal-point distance next to it.
9. **Communities.** Louvain with one seed; `full` vote graph is very dense with low modularity; results
   depend strongly on resolution. Check Leiden (Traag et al. 2019) and several seeds; mention the
   resolution limit (Fortunato & Barthélemy 2007).
10. **NMI is not chance-corrected.** Add AMI (Vinh, Epps & Bailey 2010); ARI is already there in part.
11. **Permutation tests** exist only for the median and q90 vote graphs, not for the configured `full` one.

## Minor, to state or tidy

- UNGA "year" is session + 1945 (session opens in September), matched to calendar-year trade.
- The ideal-point dyad file disagrees with the country file (max 0.85 in the sample check); affects only
  the legacy VoteAlign.
- `gravity_join` is computed after the static fill, so it mislabels filled rows.
- If python-louvain is missing, partitions come out empty with no error.
- The trade graph averages the two directions, but a one-way link is not halved.
- The advisor report still describes VoteAlign and the q90 graph (see NOTES.md).

## Not reviewed
Plotting, Gephi export, EDA scripts and notebooks (presentation, not estimates). Nothing was run on the
real data: the parquet, PPML and Louvain packages are not available in Claude's environments.
