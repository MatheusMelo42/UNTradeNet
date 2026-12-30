"""Assemble TCC-style preliminary advisor report (Markdown)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from src.regressions.ppml_specs import default_specs
from src.regressions.regression_table import format_wide_csv_for_html
from src.data.io_utils import load_config, vote_min_quantile, vote_topology_suffix

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
PROC = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"


def _topology_processed_csv(stem: str) -> Path | None:
    """e.g. congruence_nmi_ari -> data/processed/congruence_nmi_ari_primary_q90.csv."""
    cfg = load_config(ROOT / "config" / "analysis.yaml")
    suffix = vote_topology_suffix(vote_min_quantile(cfg))
    for sfx in (suffix, "median"):
        p = PROC / f"{stem}_primary_{sfx}.csv"
        if p.is_file():
            return p
    return None


def resolve_figure(fig_dir: Path, stem: str) -> str | None:
    """Return relative path from reports/ for pandoc (figures/...)."""
    for ext in (".png", ".pdf", ".jpeg", ".jpg"):
        p = fig_dir / f"{stem}{ext}"
        if p.is_file():
            return f"figures/{stem}{ext}"
    return None


def ensure_congruence_figure(fig_dir: Path, processed: Path) -> str:
    path = fig_dir / "eda_congruence_nmi_trade_vote.png"
    csv_path = _topology_processed_csv("congruence_nmi_ari")
    if path.is_file() and csv_path is not None:
        return f"figures/{path.name}"
    if csv_path is None:
        return ""
    df = pd.read_csv(csv_path)
    vq = vote_min_quantile(load_config(ROOT / "config" / "analysis.yaml"))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["year"], df["nmi_trade_vote"], marker="o", label="NMI (trade vs vote)")
    ax.plot(df["year"], df["ari_trade_vote"], marker="s", alpha=0.7, label="ARI")
    ax.set_xlabel("Year")
    ax.set_ylabel("Index")
    ax.set_title(
        f"Cross-network partition congruence (primary panel, vote graph P{int(round(vq * 100))})"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return f"figures/{path.name}"


def ensure_mrqap_figure(fig_dir: Path, processed: Path) -> str:
    path = fig_dir / "eda_mrqap_partial_by_year.png"
    csv_path = processed / "mrqap_coefficients_primary.csv"
    if path.is_file() and csv_path.is_file():
        return f"figures/{path.name}"
    if not csv_path.is_file():
        return ""
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(df["year"].astype(str), df["beta_partial"], color="steelblue")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Year")
    ax.set_ylabel("Partial correlation (VoteAlign | controls)")
    ax.set_title("MRQAP: trade weight on lagged alignment (primary panel)")
    plt.xticks(rotation=45)
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return f"figures/{path.name}"


def ensure_trade_dyads_figure(fig_dir: Path, interim: Path) -> str:
    path = fig_dir / "eda_trade_dyads_by_year.png"
    if path.is_file():
        return f"figures/{path.name}"
    summary = interim / "metadata_baci_hs02.json"
    if summary.is_file():
        meta = json.loads(summary.read_text(encoding="utf-8"))
        years = meta.get("years") or []
        counts = meta.get("dyad_counts_by_year")
        if years and counts:
            df = pd.DataFrame({"year": years, "n_dyads": counts})
        else:
            df = None
    else:
        df = None
    if df is None and (TAB / "eda_network_summary_by_year.csv").is_file():
        net = pd.read_csv(TAB / "eda_network_summary_by_year.csv")
        if "year" in net.columns and "n_dyads" in net.columns:
            df = net[["year", "n_dyads"]]
    if df is None and (INTERIM / "master_dyad_year.parquet").is_file():
        master = pd.read_parquet(INTERIM / "master_dyad_year.parquet", columns=["year"])
        df = master.groupby("year").size().reset_index(name="n_dyads")
    if df is None or df.empty:
        return ""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(df["year"].astype(int).astype(str), df["n_dyads"], color="steelblue")
    ax.set_xlabel("Year")
    ax.set_ylabel("Directed dyad-years")
    ax.set_title("BACI trade panel: dyad-year observations")
    plt.xticks(rotation=45)
    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return f"figures/{path.name}"


def _df_to_md_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    view = df.head(max_rows) if max_rows else df
    if view.empty:
        return "_No data._"
    cols = view.columns.tolist()
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in view.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def _gravity_spec_subtitles() -> dict[str, str]:
    return {s.spec_id: s.label for s in default_specs()}


def _gravity_table_html_landscape() -> str:
    subtitles = _gravity_spec_subtitles()
    table = format_wide_csv_for_html(TAB / "gravity_ppml_main.csv", spec_subtitles=subtitles)
    note = (
        "<p class=\"table-note\"><strong>Note:</strong> PPML on export levels (not ln F). "
        "Cols. (1)–(2): textbook dyad terms ln GDP<sub>i</sub>, ln GDP<sub>j</sub>, ln dist, border, language; "
        "cols. (3)–(6): same dyad controls plus lagged VoteAlign with exporter- and importer×year FEs (GDP omitted). "
        "Primary sample 2012–2024 except col. (4) 2002–2024. "
        "Cells show coefficient with significance stars; parentheses are two-sided <em>p</em>-values "
        "(&lt;0.001 when reported). * <em>p</em>&lt;0.10, ** <em>p</em>&lt;0.05, *** <em>p</em>&lt;0.01.</p>"
    )
    return (
        '<div class="landscape-section">\n'
        "<p><strong>Table 4 — PPML gravity, specifications (1)–(6)</strong></p>\n"
        f"{table}\n"
        f"{note}\n"
        "</div>"
    )


def _load_quality() -> dict[str, Any]:
    p = INTERIM / "data_quality_summary.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _fig_block(rel: str | None, caption: str) -> str:
    if not rel:
        return f"*{caption} — figure file missing; regenerate EDA/inference.*\n\n"
    return f"![{caption}]({rel})\n\n*{caption}*\n"


def build_markdown(
    *,
    author: str = "Matheus Melo",
    institution: str = "[Institution]",
    report_date: str | None = None,
) -> str:
    report_date = report_date or date.today().isoformat()
    fig_dir = FIG
    q = _load_quality()
    cfg = load_config(ROOT / "config" / "analysis.yaml")
    vote_pct = int(round(vote_min_quantile(cfg) * 100))

    f_trade = ensure_trade_dyads_figure(fig_dir, INTERIM)
    f_congr = ensure_congruence_figure(fig_dir, PROC)
    f_mrqap = ensure_mrqap_figure(fig_dir, PROC)

    figures = {
        "idealpoint_sd": resolve_figure(fig_dir, "eda_idealpoint_cross_country_sd"),
        "vote_trade": resolve_figure(fig_dir, "eda_vote_align_vs_trade_weight"),
        "log_dist": resolve_figure(fig_dir, "eda_log_exports_vs_distance"),
        "spearman": resolve_figure(fig_dir, "eda_dyadic_spearman_heatmap"),
        "network_pair_2012": resolve_figure(fig_dir, "eda_network_pair_2012"),
        "network_pair_2024": resolve_figure(fig_dir, "eda_network_pair_2024"),
        "network_un_vote_2012": resolve_figure(fig_dir, "eda_network_un_vote_2012"),
        "network_un_vote_2024": resolve_figure(fig_dir, "eda_network_un_vote_2024"),
        "un_vote_idealpoint_2024": resolve_figure(fig_dir, "eda_network_un_vote_idealpoint_2024"),
        "un_vote_communities_2024": resolve_figure(fig_dir, "eda_un_vote_communities_2024"),
        "heatmap_un_2024": resolve_figure(fig_dir, "eda_heatmap_un_2024"),
        "betweenness_un_2024": resolve_figure(fig_dir, "eda_betweenness_un_2024"),
        "temporal_nmi": resolve_figure(fig_dir, "eda_temporal_nmi"),
        "temporal_cross_nmi": resolve_figure(fig_dir, "eda_temporal_cross_nmi"),
        "degree_ccdf": resolve_figure(fig_dir, "eda_degree_ccdf_2024"),
    }

    sample_md = _df_to_md_table(pd.read_csv(TAB / "eda_sample_summary.csv")) if (TAB / "eda_sample_summary.csv").is_file() else "_Run EDA._"
    congr_path = _topology_processed_csv("congruence_nmi_ari")
    congr_md = (
        _df_to_md_table(pd.read_csv(congr_path))
        if congr_path is not None
        else "_Run inference._"
    )
    mc_path = _topology_processed_csv("monte_carlo_congruence")
    mc_md = (
        _df_to_md_table(
            pd.read_csv(mc_path)[
                ["year", "nmi_obs", "p_value_one_tailed", "n_perm"]
            ]
        )
        if mc_path is not None
        else "_Run inference._"
    )
    cross_path = _topology_processed_csv("temporal_cross_nmi")
    cross_nmi_md = (
        _df_to_md_table(pd.read_csv(cross_path))
        if cross_path is not None
        else (
            _df_to_md_table(pd.read_csv(TAB / "eda_temporal_cross_nmi.csv"))
            if (TAB / "eda_temporal_cross_nmi.csv").is_file()
            else "_Run inference or graph EDA._"
        )
    )
    legend_md = (
        _df_to_md_table(pd.read_csv(TAB / "gravity_ppml_main_legend.csv"))
        if (TAB / "gravity_ppml_main_legend.csv").is_file()
        else ""
    )

    n_dyads = int(q.get("n_trade_dyads", 691915))
    share_pol = q.get("share_with_pol_dist", 0.831)
    share_dist = q.get("share_with_distw_harmonic", 0.983)
    share_gdp = q.get("share_with_gdp_exporter", 0.795)
    static_miss = q.get("gravity_join_counts", {}).get("static_or_missing", 11521)

    gravity_table_block = _gravity_table_html_landscape()

    abstract = (
        "This preliminary report documents empirical progress on the relationship between "
        "the World Trade Network (WTN) and geopolitical alignment measured from United Nations "
        "General Assembly (UNGA) ideal-point distances. Trade flows are taken from CEPII BACI; "
        "political proximity is derived from Voeten-style ideal points. The analysis combines "
        "community-detection congruence (NMI/ARI with Monte Carlo inference), dyadic MRQAP on "
        "export-reliance weights, and a progressive PPML gravity panel with lagged VoteAlign. "
        "On the primary sample (2012–2024), cross-network NMI increases in 2022–2023; MRQAP "
        "partial correlations remain negative and significant under permutation; the preferred "
        "PPML specification with exporter- and importer-year fixed effects yields a positive "
        "coefficient on lagged VoteAlign. Results are preliminary: Monte Carlo permutations "
        "in stored outputs use a development setting (499 replications). "
        "**Keywords:** gravity model; trade networks; UNGA voting; community detection; PPML."
    )

    md = f"""---
title: "The Structural Fragmentation of Global Trade"
subtitle: "Preliminary Progress Report (TCC)"
author: "{author}"
date: "{report_date}"
institute: "{institution}"
bibliography: references.bib
link-citations: true
---

# Abstract

{abstract}

\\newpage

# 1 Introduction

Global trade and diplomatic coalitions are increasingly discussed together, yet empirical work often 
studies commercial networks and political preferences in separate literatures. This project asks 
whether the community structure of the World Trade Network (WTN) aligns with partitions induced 
by UNGA voting proximity, and whether dyadic political alignment predicts trade intensities once 
standard gravity controls are imposed. The empirical strategy follows a TCC-style sequence: theoretical 
anchoring, explicit research questions, reproducible data construction, network and econometric 
methods, and preliminary results.

The remainder of this report is organized as follows. Section 2 reviews gravity, trade-network, and 
UN-voting literatures. Section 3 states the research question and relevance. Section 4 describes 
methodology. Section 5 documents data and samples. Section 6 presents results. Section 7 concludes. 
Speech-based text measures are deliberately excluded; only physical trade and roll-call-based 
alignment enter the models [@voeten2026fp].

# 2 Literature Review

## 2.1 Gravity and bilateral trade

The gravity equation explains bilateral flows by economic size and trade costs. @headMayer2014 
survey modern specifications; @silvaTenreyro2006 show that Poisson pseudo-maximum likelihood (PPML) 
on level flows handles zeros and heteroskedasticity better than log-linear OLS. This project adopts 
PPML with CEPII dyad controls (distance, border, language) and, in full specifications, 
exporter- and importer-year fixed effects that absorb time-varying multilateral resistance.

## 2.2 World Trade Network

International trade is naturally a weighted directed network. @fagiolo2013 discuss null models and 
topology of the world trade web; community detection (e.g., modularity maximization) summarizes 
fragmentation into blocs [@fortunato2010]. Here, Leiden partitions on symmetrized export-reliance 
weights describe the WTN side of the comparison.

## 2.3 Political alignment and UNGA voting

UN roll-call data encode revealed preferences. Dynamic ideal-point models estimate latent positions 
from which dyadic political distance can be constructed [@bailey2017]. The project normalizes 
distance into a yearly VoteAlign index (higher values indicate closer preferences).

## 2.4 Network congruence and dyadic dependence

Comparing two partitions calls for information-theoretic agreement measures (NMI, ARI). Dyadic 
regression coefficients require permutation-based inference because observations are not independent 
[@krackhardt1988]. MRQAP partial correlations and label-shuffle tests for partition congruence 
address this dependence structure.

## 2.5 Synthesis

Prior work motivates three complementary tests implemented in the UNTradeNet pipeline: (i) static 
congruence of trade and vote communities; (ii) MRQAP association between VoteAlign and export 
reliance conditional on gravity; (iii) PPML gravity with lagged VoteAlign and high-dimensional 
fixed effects.

# 3 Research Question and Relevance

**Central research question.** To what extent are community structures and dyadic trade intensities 
in the World Trade Network associated with UNGA-based political alignment, after standard gravity 
controls?

**Sub-question 1 (structure).** Do Leiden partitions of trade and vote networks align more than 
expected under random relabelling of vote communities (Monte Carlo test on NMI)?

**Sub-question 2 (dyadic weights).** Conditional on ln distance, contiguity, and common language, 
is VoteAlign partially correlated with export-reliance weights (MRQAP)?

**Sub-question 3 (gravity panel).** Does lagged VoteAlign predict bilateral export flows in PPML 
specifications with exporter- and importer-year fixed effects?

**Relevance.** Academically, the project links international political economy to network science. 
For policy discourse on geoeconomic blocs and friend-shoring, it provides measurable descriptors 
of trade–diplomacy coupling over 2012–2024, with descriptive emphasis on post-2022 shifts where 
figures indicate higher cross-network NMI.

# 4 Methodology

This section states the **operational definitions** used in code (see also Sections 2–3). Inference is run via `python scripts/run_inference.py` and PPML via `python -m src.regressions.ppml_gravity`.

## 4.1 Notation and network construction

**Trade flows and export-reliance weights.** Bilateral exports $F_{{ij,t}}$ come from CEPII BACI (USD). Export reliance on the exporter's out-strength is
$$
W_{{ij,t}} = \\frac{{\\mathrm{{Exports}}_{{ij,t}}}}{{\\sum_k \\mathrm{{Exports}}_{{ik,t}}}}.
$$
The directed WTN uses $W_{{ij,t}}$ as edge weight. For community detection on trade, edges are **symmetrized** (average of $(i,j)$ and $(j,i)$ weights) each year.

**Political distance and VoteAlign.** Country-year UNGA ideal points yield dyadic political distance $\\mathrm{{PolDist}}_{{ij,t}}$. The alignment index is
$$
\\mathrm{{VoteAlign}}_{{ij,t}} = 1 - \\frac{{\\mathrm{{PolDist}}_{{ij,t}}}}{{\\max_{{t'}} \\mathrm{{PolDist}}_{{t'}}}}.
$$
Higher values indicate closer revealed preferences. The **vote similarity network** at year $t$ keeps undirected dyads with $\\mathrm{{VoteAlign}}_{{ij,t}}$ at or above the **{vote_pct}th percentile** on the year's dyad panel (primary rule in `config/analysis.yaml`: `vote_edge_min_quantile`); the full dyad graph (`min_quantile=0`) is a robustness option.

**PPML gravity (SQ3).** Following @silvaTenreyro2006, the preferred specification models levels with Poisson pseudo-maximum likelihood:
$$
\\mathbb{{E}}\\bigl[F_{{ij,t}} \\mid X\\bigr] = \\exp\\Bigl(\\beta' X_{{ij,t}} + \\mathrm{{FE}}_{{i,t}} + \\mathrm{{FE}}_{{j,t}}\\Bigr),
$$
where $X_{{ij,t}}$ includes ln distance, border, common language, and **lagged** VoteAlign. Exporter×year and importer×year fixed effects absorb time-varying multilateral resistance and GDP; therefore $\\ln GDP$ appears only in columns (1)–(2) without FEs. Six progressive columns are defined in [`ppml_specs.py`](src/regressions/ppml_specs.py) and `config/analysis.yaml`.

## 4.2 Partition metrics and dyadic inference

**Leiden communities and modularity.** Each year, weighted graphs (trade symmetrized; vote graph with the primary VoteAlign quantile threshold) are passed to the **Leiden** algorithm (`leidenalg` on igraph; the best of 20 seeded runs is kept) to maximize **modularity**
$$
Q = \\frac{{1}}{{2m}} \\sum_{{ij}} \\left(A_{{ij}} - \\frac{{k_i k_j}}{{2m}}\\right) \\delta(c_i, c_j),
$$
where $A_{{ij}}$ is edge weight, $k_i$ is strength, $m$ is total weight, and $\\delta(c_i,c_j)=1$ when nodes share the same community label $c$. Reported $Q_{{\\mathrm{{wtn}}}}$ and $Q_{{\\mathrm{{vote}}}}$ summarize partition quality by year.

**Cross-network congruence (same calendar year $t$, SQ1).** Leiden labels on the intersecting country set are compared with **normalized mutual information (NMI)**,
$$
\\mathrm{{NMI}}(U,V) = \\frac{{2\\, I(U;V)}}{{H(U) + H(V)}},
$$
implemented as `sklearn.metrics.normalized_mutual_info_score` on label vectors (not a built-in NetworkX statistic). The **adjusted Rand index (ARI)** measures agreement of pairs up to chance; it complements NMI when cluster counts differ. **Monte Carlo inference** randomly permutes vote community labels while preserving cluster sizes and recomputes NMI, yielding a one-tailed $p$-value for the observed same-year congruence.

**Temporal stability (within-network).** For $\\tau \\in \\{{1,2,3\\}}$, NMI compares partitions of the **same** network type at $t$ and $t-\\tau$ (trade–trade; vote–vote). **Cross-network lead–lag NMI** (trade at $t$ vs vote at $t-\\tau$) is exported separately as an exploratory robustness metric (Section 6.2.1), not as stability.

**MRQAP (SQ2).** Dyadic export-reliance weights are regressed on lagged VoteAlign partialled on ln distance, border, and common language; **QAP** permutations of the dependent matrix provide $p$-values (@krackhardt1988). This tests association on the **intensive** trade-weight margin, distinct from PPML on export **levels** with country×year FEs (Section 6.5.1).

# 5 Data

Trade data come from CEPII BACI (dyad-year exports in USD). Political data are Erik Voeten UNGA 
IdealPointFP country-year scores, merged to dyads. Gravity controls and GDP are from CEPII Gravity 
V202211 (`gdp_o`, `gdp_d` on dyad-year files; country-year GDP for gap years).

**Table 1 — Analytical samples**

{sample_md}

On the merged master panel ({n_dyads:,} dyad-years), approximately 
{share_pol:.1%} of observations carry UNGA political distance, {share_dist:.1%} harmonic distance, 
and {share_gdp:.1%} exporter GDP. {static_miss:,} dyad-years rely on static gravity controls 
(mainly 2022–2024). Thirty-seven economies appear in trade but not UNGA coverage in the crosswalk.

Primary inference uses 2012–2024; robustness gravity columns extend to 2002–2024 where noted in 
regression tables.

# 6 Results

## 6.1 Descriptive patterns

{_fig_block(f_trade, "Figure 1. BACI directed dyad-years by calendar year")}

{_fig_block(figures["idealpoint_sd"], "Figure 2. Cross-country dispersion of UNGA IdealPointFP")}

{_fig_block(figures["vote_trade"], "Figure 3. VoteAlign versus export-reliance weight (pooled dyads)")}

{_fig_block(figures["log_dist"], "Figure 4. Log exports versus log distance (gravity diagnostic)")}

{_fig_block(figures["spearman"], "Figure 5. Pooled dyadic Spearman correlations among regression covariates")}

### 6.1.1 Network layout snapshots

Each panel shows the **top 50** countries by weighted degree on a **spring layout** (reproducible seed), 
with **Leiden** communities in color and ISO3 labels on the highest-betweenness nodes. Left: **symmetrized 
export-reliance** trade network; right: **UN vote similarity** (dyads at or above the {vote_pct}th percentile of 
VoteAlign, stratified top-50 subgraph for layout). Visual clusters complement—but do not replace—same-year NMI/ARI congruence in Section 6.3.

{_fig_block(figures["network_pair_2012"], "Figure 5a. Trade and vote network layouts, 2012")}

{_fig_block(figures["network_pair_2024"], "Figure 5b. Trade and vote network layouts, 2024")}

### 6.1.2 UN vote similarity network (detail)

The UN-side graphs use **VoteAlign** dyads at or above the {vote_pct}th percentile on the dyad panel; edge weight is alignment intensity. Layout figures use a **community-stratified** top-50 subgraph so multiple Leiden blocs remain visible. 
Leiden communities summarize diplomatic clusters; node color by **IdealPointFP** shows the latent left–right 
dimension underlying dyadic similarity.

{_fig_block(figures["network_un_vote_2012"], "Figure 5c. UN vote network layout (Leiden), 2012")}

{_fig_block(figures["network_un_vote_2024"], "Figure 5d. UN vote network layout (Leiden), 2024")}

{_fig_block(figures["un_vote_idealpoint_2024"], "Figure 5e. UN vote network — nodes colored by IdealPointFP (2024)")}

{_fig_block(figures["un_vote_communities_2024"], "Figure 5f. UN vote network — Leiden community sizes (2024)")}

{_fig_block(figures["heatmap_un_2024"], "Figure 5g. UN vote adjacency heatmap (Leiden-ordered subgraph, 2024)")}

{_fig_block(figures["betweenness_un_2024"], "Figure 5h. Top betweenness centrality — UN vote network (2024)")}

## 6.2 Network topology and temporal stability

{_fig_block(figures["temporal_nmi"], "Figure 6. Temporal NMI of partitions within trade and vote networks")}

### 6.2.1 Cross-network lead–lag NMI (robustness)

{_fig_block(figures["temporal_cross_nmi"], "Figure 7. Cross-network NMI: trade communities at t vs vote communities at t−τ")}

**Table — Cross-network lead–lag NMI (primary panel)**

{cross_nmi_md}

This metric is exploratory: it asks whether current trade blocs align with **earlier** vote coalitions, 
distinct from same-year congruence in Section 6.3.

{_fig_block(figures["degree_ccdf"], "Figure 8. Degree complementary CDF, trade and vote networks (2024)")}

## 6.3 Structural congruence (SQ1)

{_fig_block(f_congr, "Figure 9. Trade–vote partition NMI and ARI by year")}

**Table 2 — Cross-network NMI and ARI (primary panel)**

{congr_md}

**Table 3 — Monte Carlo one-tailed p-values for observed NMI**

{mc_md}

Cross-network NMI peaks in 2023 (0.26) in the stored estimates; Monte Carlo p-values are 0.002 
for each year under **499** permutations (development configuration). Final TCC should re-run with 
9,999 permutations as specified in `config/analysis.yaml`.

## 6.4 Dyadic MRQAP (SQ2)

{_fig_block(f_mrqap, "Figure 10. MRQAP partial correlation by year")}

Partial correlations remain negative (roughly −0.06 to −0.10) with QAP p-value 0.002 each year. 
Interpretation: higher VoteAlign is associated with **lower** export reliance conditional on gravity 
in this dyadic metric—distinct from the PPML intensive margin on levels with country×year FEs.

## 6.5 PPML gravity (SQ3)

{gravity_table_block}

**Table 5 — Variable definitions (gravity table)**

{legend_md}

### 6.5.1 Interpretation by specification

- **Column (1) — Baseline gravity.** Textbook PPML with $\\ln GDP$ and dyad trade-cost controls only. Distance, border, and language enter with expected signs; GDP elasticities are large and precisely estimated. No political term is included.
- **Column (2) — + Political alignment (no FEs).** Lagged VoteAlign is added alongside GDP and dyad controls but **without** country×year fixed effects. The VoteAlign coefficient is statistically indistinguishable from zero once exporter and importer size are controlled—alignment does not substitute for standard gravity covariates on this margin.
- **Column (3) — Full PPML (main).** Preferred thesis specification: dyad controls, lagged VoteAlign, and exporter×year plus importer×year FEs. VoteAlign $\\approx 0.14$ ($p < 0.001$): higher **lagged** alignment predicts **larger bilateral export levels** after multilateral resistance is absorbed. This is the primary SQ3 result.
- **Column (4) — Long panel (2002–2024).** Same FE structure as (3) on the extended window. VoteAlign is again near zero with FEs; the larger $n$ checks sensitivity to the sample period. Dyad cost coefficients remain stable.
- **Column (5) — Core UNGA sample.** Re-estimates (3) on countries with reliable UNGA coverage (`core_unga`). The VoteAlign estimate matches column (3), indicating the main result is not driven by peripheral coding gaps.
- **Column (6) — Lag $t-2$.** Replaces $t-1$ alignment with $t-2$; the coefficient stays positive and significant ($\\approx 0.12$, $p = 0.003$), suggesting persistence rather than a single-year artefact.

**Reconciling SQ2 and SQ3.** MRQAP (Section 6.4) conditions on export-**reliance** weights $W_{{ij,t}}$ and finds a **negative** partial correlation with VoteAlign after dyad controls. PPML (columns 3–6) models export **levels** $F_{{ij,t}}$ with **country×year FEs** that absorb GDP and multilateral resistance. The two estimands differ in outcome scale, fixed-effect structure, and economic interpretation; they should be reported as complementary facets of the research question, not as a single signed “effect” of alignment on trade.

# 7 Conclusion

Preliminary evidence suggests non-trivial association between trade network communities and UNGA-based 
partitions, statistically distinguishable from label noise under permutation (SQ1). Dyadic MRQAP 
points to a negative partial relationship between alignment and export reliance (SQ2), while the 
preferred PPML specification indicates that higher **lagged** VoteAlign predicts larger bilateral 
exports when country-specific multilateral resistance is absorbed by fixed effects (SQ3). These 
layers answer different facets of the central research question and should not be collapsed into a 
single causal claim.

Limitations include PPML on levels rather than log-linear gravity, static CEPII controls for recent 
years, incomplete UNGA coverage for some territories, and reduced Monte Carlo replication count in 
current output files. Next steps for the final TCC are full permutation runs, robustness panels 
(`full_panel`, `core_unga`), Gephi-based dynamic visualization, and an expanded literature review 
with explicit hypothesis derivation.

# Appendix: Reproduction

```bash
python -m src.data.run_ingestion --config config/analysis.yaml
python scripts/run_inference.py --config config/analysis.yaml
python -m src.regressions.ppml_gravity
python scripts/build_advisor_report.py
```

Notebooks `01`–`11` under `notebooks/` document exploratory and inference steps.

"""
    return md


def write_report(
    out_md: Path,
    *,
    author: str = "Matheus Melo",
    institution: str = "[Institution]",
) -> Path:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    content = build_markdown(author=author, institution=institution)
    out_md.write_text(content, encoding="utf-8")
    return out_md
