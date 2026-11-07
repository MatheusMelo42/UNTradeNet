# Lessons learned — UNTradeNet

Living reference for methodology, bugs, data gaps, and next steps. Append a dated section after each work session.

---

## Template (copy for new sessions)

```markdown
## YYYY-MM-DD — Session title
### Learned
### Decisions (methodology)
### Bugs / fixes
### Data gaps & workarounds
### Next steps
```

---

## 2026-11-02 — Planning (Phase 0)

### Learned
- Repo holds raw BACI HS22 (2022–2024), Voeten FP ideal points (1946–2025), CEPII Gravity (1948–2021).
- BACI `i,j` are numeric CEPII codes; ISO3 comes from `country_codes_*.csv`.
- Gravity merges should use `iso3_o` / `iso3_d`; `country_id_*` handles split states.

### Decisions (methodology)
- Primary UN measure: **IdealPointFP** from `IdealpointestimatesFP_2026FP.csv` (no speech/NLP).
- Target trade panel: **BACI HS17 (2017–2024)**; bootstrap **HS22 (2022–2024)** until HS17 is downloaded.
- Include **2025 UN** with documented break risk (`Un_dataset_description.txt`).
- BACI values stored in interim as **USD** (raw `v` × 1000).
- Temporal NMI (later): same network type only; Gephi timestamps ISO 8601.

### Bugs / fixes
- _(none yet)_

### Data gaps & workarounds
- Trade: no 2012–2021 or 2025 locally yet; longer panel deferred.
- Gravity ends 2021 → static dyadic controls for 2022+ trade years.
- Attached thesis/PDF notes not in repo; CEPII docs used for Gravity variables.

### Next steps
- Scaffold repository, run ingestion, EDA notebooks, log implementation findings below.

---

## 2026-11-02 — Phase 0–1 implementation

### Learned
- Full ingestion on bootstrap HS22 (2022–2024) completes in ~70s: **86,624** directed dyad-years, **226** exporters.
- Master merge: **82.8%** of trade dyads have `pol_dist`; **98.3%** have `distw_harmonic` (static Gravity fill when trade year &gt; 2021).
- **35** ISO3 in trade but not UNGA country-year; **2** in UNGA but not trade — see `reports/tables/iso3_crosswalk_report.csv`.
- Dyad QA sample (`metadata_unga.json`) shows some divergence vs recomputing from country-year FP (max abs diff ~0.59); primary merge uses official dyads file.

### Decisions (methodology)
- Interim BACI files named by revision (`baci_hs22_dyad_year.parquet`) to avoid silent overwrite when HS17 arrives.
- Vote dyads merged on sorted `(iso3_a, iso3_b)`; trade remains directed.
- EDA tables/figures generated via `notebooks/01–04` and `python scripts/run_eda.py` (**Plotly → `.html`** in `reports/figures/`).

### Bugs / fixes
- PowerShell: chain commands with `;`, not `&&`.
- Fixed symmetric vote-dyad groupby in `harmonize_dyads.py`.

### Data gaps & workarounds
- Awaiting **BACI HS17** under `data/raw/Trade Main/BACI_HS17_V202601/`.
- Missing `pol_dist` on trade dyads driven largely by territories / non-UN members in BACI.

### Next steps
- Re-run ingestion after HS17 download; then Phase 2 (`VoteAlign`, export-reliance weights).

---

## 2026-11-02 — Plotly + Kaleido thesis exports

### Learned
- `save_figure()` writes HTML always; PNG/PDF when `kaleido` is installed (`requirements-figures.txt`).
- Print quality controlled via `visualization.plotly.scale` in `config/analysis.yaml` (default `2`).

### Decisions (methodology)
- Use **PDF/PNG** from `reports/figures/` for bachelor thesis embeds; keep **HTML** for exploration.

### Bugs / fixes
- Kaleido failed on raw 3M-point `px.histogram` (Windows `OSError` on PNG write); gravity EDA now uses **50 pre-computed bins** for static export.

### Data gaps & workarounds
- _(unchanged)_

### Next steps
- Tune `width` / `height` / `scale` once thesis template (LaTeX vs Word) is fixed.

---

## 2026-11-02 — Expanded EDA (networks & regressions)

### Learned
- **QAP-ready** dyads: **71,725** / 86,624 (~83%) after `vote_align` + gravity controls; **189** countries (`reports/tables/eda_sample_summary.csv`).
- Trade Louvain preview: **6–7** communities/year; modularity ~**0.36** (symmetrized `(W_ij+W_ji)/2`).
- Vote Louvain: **median-threshold** graph → modularity ~**0.28–0.31**; **full** dyad graph → ~**0.07** (Phase 3 should pick primary rule).
- Directed trade **reciprocity** ~**90%** of observed dyads have a reverse edge in the same year.
- PPML lag preview: first trade year has no `VoteAlign` at t−1 (expected until panel lengthens).

### Decisions (methodology)
- Phase 2 formulas centralized in [`src/eda/weights.py`](src/eda/weights.py) (`trade_weight`, `vote_align`); migrate to `src/features/` later.
- Louvain on trade uses **undirected symmetrized export reliance** (matches `python-louvain`).
- BACI positive flows only → PPML describes **conditional on trade** (extensive margin).
- Analytical samples: `full_trade`, `qap_ready`, `ppml_ready`, `core_unga` in [`src/eda/samples.py`](src/eda/samples.py).

### Bugs / fixes
- Fixed typo in `samples.py` (`SAMPLE_IDS`); vote graph preview uses `iso3_a`/`iso3_b`.

### Data gaps & workarounds
- ~17% dyads lack UNGA alignment (territories); use `core_unga` for robustness narratives.

### Next steps
- Phase 2: promote `src/eda/weights.py` → `src/features/`; Phase 3 Louvain/NMI using same trade symmetrization and chosen vote graph rule.

---

## 2026-11-02 — Graph topology EDA (NetworkX extended)

### Learned
- Orchestrator `run_graph_topology_eda` writes **13** table bundles + Plotly figures under `reports/` and Gephi CSVs (`wtn_*`, `un_vote_*`) in `data/processed/gephi/`.
- Full run on bootstrap panel (~**4 min** locally): betweenness on ~189 nodes/year is feasible; temporal NMI uses trade–trade and vote–vote at τ ∈ {1,2,3} from config.
- `network_preview.network_summary_by_year` now delegates graph construction to [`src/eda/graph_topology.py`](src/eda/graph_topology.py) and Louvain to [`community_stability.louvain_partition`](src/eda/community_stability.py).

### Decisions (methodology)
- Extended topology tables merge legacy preview columns with `trade_topology_row` / vote metrics in `eda_topology_summary_extended.csv`.
- Gephi dynamic export validates **ISO 8601 year** (`YYYY`) on `TimeInterval`.
- H1/H2 EDA: modularity trend vs break year; ideal-point assortativity on symmetrized WTN vs mean `pol_dist` on trade edges.

### Bugs / fixes
- `hypothesis_eda.h1_modularity_trend`: missing closing parenthesis on `float(...)` (SyntaxError on import).
- `gephi_export.export_gephi_dynamic`: indentation in year loop (fixed earlier in same session).

### Data gaps & workarounds
- Short panel (2022–2024) limits temporal NMI interpretation; heatmaps use configured year subset.

### Next steps
- Phase 3: lock primary vote graph rule (median vs full); run NMI/QAP on lengthened HS17 panel when available.

---

## 2026-11-02 — Full BACI HS02 panel (2017–2024)

### Learned
- Stale **`baci_hs22_*`** interim files were overriding HS02 until `pick_baci_dyad_parquet(..., config)` preferred full analysis-year coverage; ingestion now deletes older `baci_hs*_*.parquet` after each BACI run.
- Graph topology EDA on **8 years** ~**11–12 min**; vote-graph eigenvector on disconnected median-threshold graphs required **per-component** iterative centrality (not `eigenvector_centrality_numpy` on full graph).

### Decisions (methodology)
- Until **HS17** is downloaded, **HS02 V202601** is the operational trade source (`coverage_incomplete: true` vs target HS17 in metadata).
- Analysis window is **`years.analysis_start`–`analysis_end`** in `config/analysis.yaml` (now **2002–2024** for full HS02).

### Bugs / fixes
- `harmonize` / EDA picked bootstrap HS22 when both HS22 and HS02 parquets existed → year-coverage-aware picker + stale parquet cleanup.
- `validate.py` regression after BACI try/except refactor (`unga_path` undefined).
- `graph_topology._eigenvector`: handle disconnected vote graphs and tiny components.

### Data gaps & workarounds
- HS02 product nomenclature ≠ thesis target HS17; swap folder when HS17 arrives and re-run ingestion.
- Gravity dyad-year ends **2021**; 2022–2024 trade uses static dyad controls where year-specific gravity is missing.

### Next steps
- Download **BACI HS17** when available; re-run `python -m src.data.run_ingestion` and EDA scripts.

---

## 2026-11-03 — HS02 full history (2002–2024)

### Learned
- **`years.analysis_start: 2002`** in config drives BACI year filter (not an HS02 data limit). Full ingest: **691,915** dyad-years in **~110s**; master **83.1%** `pol_dist`, **98.3%** `distw_harmonic`; **11,521** dyads use static gravity (mostly 2022–2024).
- Extended graph EDA on **23 years** ~**41 min** (53 tables, 23 figures).

### Decisions (methodology)
- EDA scripts read **`analysis_year_bounds(config)`** so figures track YAML, not hard-coded 2017.

### Next steps
- Optional: subset figures (e.g. post-2012) via notebook filters without changing the master panel.

---

## 2026-11-03 — Phases 2–8 inference pipeline

### Learned
- **`src/features/`** owns weights, samples, `build_feature_table` → `data/processed/dyad_features*.parquet`.
- **`src/models/`**: `analyze_topology` (cross-network NMI/ARI + temporal NMI), `monte_carlo_congruence` (label-shuffle test).
- **`src/regressions/`**: DSP-style MRQAP (partial correlation + matrix QAP), PPML via **`pyfixest`** (`fepois` + exporter/importer×year FEs).
- Primary inference **2012–2024**; robustness runner supports full panel, vote-full graph, `core_unga`, PPML lags. **HS sector splits deferred** (needs product-level ingest).

### Decisions (methodology)
- Orchestrator: `python scripts/run_inference.py`; Gephi from processed partitions: `python scripts/export_gephi.py`.
- Dev permutation counts: `inference.*.use_dev: true` in YAML.

### Next steps
- Run production permutations (`use_dev: false`) for thesis tables; optional `--robustness` pass overnight.




