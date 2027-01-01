# UNTradeNet

Data pipeline and network analysis for the bachelor's thesis on **structural fragmentation of global trade** and geopolitical alignment (World Trade Network vs. UNGA voting).

## Thesis results

Start with the [three research questions and the revised results](thesis/review/README.md).
The [page guide](thesis/review/revisions.md) connects corrections to the manuscript, sources and estimates.
The [replication guide](thesis/review/replication.md) covers the ten-partner networks, annual tests and gravity regressions.
It uses the checked-in interim files and writes to `data/processed/thesis_review/`.
The [LaTeX tables](thesis/review/tables/), [figures](thesis/review/figures/) and [estimates](thesis/review/results/) are available without running any code.

## Scope

- **Trade:** CEPII BACI bilateral flows (physical trade only).
- **Politics:** Erik Voeten UNGA ideal point estimates (`IdealPointFP`).
- **Controls:** CEPII Gravity (distance, contiguity, language).

See [cursor_instructions.md](cursor_instructions.md) for the full phase pipeline (networks, NMI, QAP, PPML, Gephi). **No UN speech / NLP.**

## Exploratory pipeline

The commands below cover the wider project, including earlier graph definitions and the preliminary report.
Ingestion rebuilds the interim data and requires the raw downloads.

```bash
pip install -r requirements.txt
python -m src.data.run_ingestion --config config/analysis.yaml
```

Trade CSVs are read **year-by-year in chunks** (see `ingestion.baci_chunk_size` / `baci_stage_per_year` in config). The pipeline auto-selects the best available BACI folder under `data/raw/Trade Main/` (HS17 → HS22 → HS02). With **`BACI_HS02_V202601`**, the default panel is **`years.analysis_start`–`analysis_end` (2002–2024)** in [`config/analysis.yaml`](config/analysis.yaml).

Exploratory notebooks are under `notebooks/` (`01–10`; inference in `10_inference_results.ipynb`).

Toggle formats and resolution in [`config/analysis.yaml`](config/analysis.yaml) → `visualization.plotly` (`scale: 2` is suitable for LaTeX/Word embeds).

**EDA scripts**

```bash
pip install -r requirements-figures.txt   # optional: PNG/PDF via Kaleido
python scripts/run_eda.py                 # source + merge health (fast)
python scripts/run_eda_extended.py        # networks/regression-design + graph topology EDA
python scripts/plot_network_figures.py    # force-layout WTN + vote network plots (2012/2024)
python -c "from pathlib import Path; from src.data.io_utils import load_config; from src.eda.run_graph_eda import run_graph_topology_eda; from src.visualization.plotly_eda import export_settings_from_config; c=load_config('config/analysis.yaml'); run_graph_topology_eda(c, export=export_settings_from_config(c))"
```

See notebook **`09_eda_graph_topology_stats.ipynb`** for WTN vs UN graph statistics (centrality, NMI, heatmaps, Gephi).

- **Interactive:** `reports/figures/*.html`
- **Thesis print:** `reports/figures/*.png` and `*.pdf` (when Kaleido is installed)

Shared Phase-2 formulas live in [`src/features/weights.py`](src/features/weights.py) (`trade_weight`, `vote_align`).

The exploratory configuration uses `agree_fp` and `vote_edge_min_quantile: 0.0`, keeping all non-missing dyads.
The thesis separately constructs the voting network from individual ballots and each country's ten closest partners.

## Inference pipeline (Phases 2–8)

Primary thesis sample: **`inference.primary_start`–`primary_end` (2012–2024)**. Full-panel robustness uses **2002–2024** (`inference.robustness_start`).

```bash
python scripts/run_inference.py --config config/analysis.yaml
python scripts/export_gephi.py
```

Gephi-ready files: **`data/processed/gephi/`** (dynamic CSV + `snapshot_YYYY/` folders with CSV and `.gexf`). A copy with import instructions lives in **`reports/gephi/GEPHI_IMPORT.md`** — open `snapshot_2024/wtn.gexf` in Gephi for a quick start.

Optional robustness (longer):

```bash
python scripts/run_inference.py --robustness full_panel,vote_full,core_unga,ppml_lags
```

Outputs land in **`data/processed/`**. The `temporal_nmi_*` files measure stability within each network. The `temporal_cross_nmi_*` files compare trade at *t* with votes at *t−τ*. The notebooks **`10_inference_results.ipynb`** and **`11_gravity_regression_table.ipynb`** summarise earlier results.

The original thesis regressions are preserved in `data/processed/thesis_regressions/`. The earlier PPML grid in `reports/tables/` belongs to the preliminary analysis. For the revised results, follow the [replication guide](thesis/review/replication.md).

**Advisor preliminary report (TCC-style PDF):** `python scripts/build_advisor_report.py` → [`reports/preliminary_advisor_report.pdf`](reports/preliminary_advisor_report.pdf) (includes the full six-column PPML table and methodology formulas).

Set `inference.monte_carlo.use_dev` / `inference.mrqap.use_dev` to `true` for fast permutation counts during development.


## Reference

- Methodology and session notes: [lessons_learned.md](lessons_learned.md)
- Analysis settings: [config/analysis.yaml](config/analysis.yaml)
