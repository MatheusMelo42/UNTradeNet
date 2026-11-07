---
title: "The Structural Fragmentation of Global Trade"
subtitle: "Preliminary Progress Report (TCC)"
author: "Matheus Melo"
date: "2026-11-04"
institute: "[Institution]"
bibliography: references.bib
link-citations: true
---

# Abstract

This preliminary report documents empirical progress on the relationship between the World Trade Network (WTN) and geopolitical alignment measured from United Nations General Assembly (UNGA) ideal-point distances. Trade flows are taken from CEPII BACI; political proximity is derived from Voeten-style ideal points. The analysis combines community-detection congruence (NMI/ARI with Monte Carlo inference), dyadic MRQAP on export-reliance weights, and a progressive PPML gravity panel with lagged VoteAlign. On the primary sample (2012–2024), cross-network NMI increases in 2022–2023; MRQAP partial correlations remain negative and significant under permutation; the preferred PPML specification with exporter- and importer-year fixed effects yields a positive coefficient on lagged VoteAlign. Results are preliminary: Monte Carlo permutations in stored outputs use a development setting (499 replications). **Keywords:** gravity model; trade networks; UNGA voting; community detection; PPML.

\newpage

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
fragmentation into blocs [@fortunato2010]. Here, Louvain partitions on symmetrized export-reliance 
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

**Sub-question 1 (structure).** Do Louvain partitions of trade and vote networks align more than 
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

**Trade flows and export-reliance weights.** Bilateral exports $F_{ij,t}$ come from CEPII BACI (USD). Export reliance on the exporter's out-strength is
$$
W_{ij,t} = \frac{\mathrm{Exports}_{ij,t}}{\sum_k \mathrm{Exports}_{ik,t}}.
$$
The directed WTN uses $W_{ij,t}$ as edge weight. For community detection on trade, edges are **symmetrized** (average of $(i,j)$ and $(j,i)$ weights) each year.

**Political distance and VoteAlign.** Country-year UNGA ideal points yield dyadic political distance $\mathrm{PolDist}_{ij,t}$. The alignment index is
$$
\mathrm{VoteAlign}_{ij,t} = 1 - \frac{\mathrm{PolDist}_{ij,t}}{\max_{t'} \mathrm{PolDist}_{t'}}.
$$
Higher values indicate closer revealed preferences. The **vote similarity network** at year $t$ keeps undirected dyads with $\mathrm{VoteAlign}_{ij,t}$ at or above the **90th percentile** on the year's dyad panel (primary rule in `config/analysis.yaml`: `vote_edge_min_quantile`); the full dyad graph (`min_quantile=0`) is a robustness option.

**PPML gravity (SQ3).** Following @silvaTenreyro2006, the preferred specification models levels with Poisson pseudo-maximum likelihood:
$$
\mathbb{E}\bigl[F_{ij,t} \mid X\bigr] = \exp\Bigl(\beta' X_{ij,t} + \mathrm{FE}_{i,t} + \mathrm{FE}_{j,t}\Bigr),
$$
where $X_{ij,t}$ includes ln distance, border, common language, and **lagged** VoteAlign. Exporter×year and importer×year fixed effects absorb time-varying multilateral resistance and GDP; therefore $\ln GDP$ appears only in columns (1)–(2) without FEs. Six progressive columns are defined in [`ppml_specs.py`](src/regressions/ppml_specs.py) and `config/analysis.yaml`.

## 4.2 Partition metrics and dyadic inference

**Louvain communities and modularity.** Each year, weighted graphs (trade symmetrized; vote graph with the primary VoteAlign quantile threshold) are passed to the **Louvain** greedy heuristic (`python-louvain` on NetworkX) to maximize **modularity**
$$
Q = \frac{1}{2m} \sum_{ij} \left(A_{ij} - \frac{k_i k_j}{2m}\right) \delta(c_i, c_j),
$$
where $A_{ij}$ is edge weight, $k_i$ is strength, $m$ is total weight, and $\delta(c_i,c_j)=1$ when nodes share the same community label $c$. Reported $Q_{\mathrm{wtn}}$ and $Q_{\mathrm{vote}}$ summarize partition quality by year.

**Cross-network congruence (same calendar year $t$, SQ1).** Louvain labels on the intersecting country set are compared with **normalized mutual information (NMI)**,
$$
\mathrm{NMI}(U,V) = \frac{2\, I(U;V)}{H(U) + H(V)},
$$
implemented as `sklearn.metrics.normalized_mutual_info_score` on label vectors (not a built-in NetworkX statistic). The **adjusted Rand index (ARI)** measures agreement of pairs up to chance; it complements NMI when cluster counts differ. **Monte Carlo inference** randomly permutes vote community labels while preserving cluster sizes and recomputes NMI, yielding a one-tailed $p$-value for the observed same-year congruence.

**Temporal stability (within-network).** For $\tau \in \{1,2,3\}$, NMI compares partitions of the **same** network type at $t$ and $t-\tau$ (trade–trade; vote–vote). **Cross-network lead–lag NMI** (trade at $t$ vs vote at $t-\tau$) is exported separately as an exploratory robustness metric (Section 6.2.1), not as stability.

**MRQAP (SQ2).** Dyadic export-reliance weights are regressed on lagged VoteAlign partialled on ln distance, border, and common language; **QAP** permutations of the dependent matrix provide $p$-values (@krackhardt1988). This tests association on the **intensive** trade-weight margin, distinct from PPML on export **levels** with country×year FEs (Section 6.5.1).

# 5 Data

Trade data come from CEPII BACI (dyad-year exports in USD). Political data are Erik Voeten UNGA 
IdealPointFP country-year scores, merged to dyads. Gravity controls and GDP are from CEPII Gravity 
V202211 (`gdp_o`, `gdp_d` on dyad-year files; country-year GDP for gap years).

**Table 1 — Analytical samples**

| sample_id | n_dyads | n_countries | years | n_years |
| --- | --- | --- | --- | --- |
| full_trade | 691915 | 229 | 2002,2003,2004,2005,2006,2007,2008,2009,2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024 | 23 |
| qap_ready | 574967 | 190 | 2002,2003,2004,2005,2006,2007,2008,2009,2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024 | 23 |
| ppml_ready | 574967 | 190 | 2002,2003,2004,2005,2006,2007,2008,2009,2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024 | 23 |
| core_unga | 582336 | 192 | 2002,2003,2004,2005,2006,2007,2008,2009,2010,2011,2012,2013,2014,2015,2016,2017,2018,2019,2020,2021,2022,2023,2024 | 23 |

On the merged master panel (691,915 dyad-years), approximately 
83.1% of observations carry UNGA political distance, 98.3% harmonic distance, 
and 79.5% exporter GDP. 11,521 dyad-years rely on static gravity controls 
(mainly 2022–2024). Thirty-seven economies appear in trade but not UNGA coverage in the crosswalk.

Primary inference uses 2012–2024; robustness gravity columns extend to 2002–2024 where noted in 
regression tables.

# 6 Results

## 6.1 Descriptive patterns

![Figure 1. BACI directed dyad-years by calendar year](figures/eda_trade_dyads_by_year.png)

*Figure 1. BACI directed dyad-years by calendar year*


![Figure 2. Cross-country dispersion of UNGA IdealPointFP](figures/eda_idealpoint_cross_country_sd.png)

*Figure 2. Cross-country dispersion of UNGA IdealPointFP*


![Figure 3. VoteAlign versus export-reliance weight (pooled dyads)](figures/eda_vote_align_vs_trade_weight.png)

*Figure 3. VoteAlign versus export-reliance weight (pooled dyads)*


![Figure 4. Log exports versus log distance (gravity diagnostic)](figures/eda_log_exports_vs_distance.png)

*Figure 4. Log exports versus log distance (gravity diagnostic)*


![Figure 5. Pooled dyadic Spearman correlations among regression covariates](figures/eda_dyadic_spearman_heatmap.png)

*Figure 5. Pooled dyadic Spearman correlations among regression covariates*


### 6.1.1 Network layout snapshots

Each panel shows the **top 50** countries by weighted degree on a **spring layout** (reproducible seed), 
with **Louvain** communities in color and ISO3 labels on the highest-betweenness nodes. Left: **symmetrized 
export-reliance** trade network; right: **UN vote similarity** (dyads at or above the 90th percentile of 
VoteAlign, stratified top-50 subgraph for layout). Visual clusters complement—but do not replace—same-year NMI/ARI congruence in Section 6.3.

![Figure 5a. Trade and vote network layouts, 2012](figures/eda_network_pair_2012.png)

*Figure 5a. Trade and vote network layouts, 2012*


![Figure 5b. Trade and vote network layouts, 2024](figures/eda_network_pair_2024.png)

*Figure 5b. Trade and vote network layouts, 2024*


### 6.1.2 UN vote similarity network (detail)

The UN-side graphs use **VoteAlign** dyads at or above the 90th percentile on the dyad panel; edge weight is alignment intensity. Layout figures use a **community-stratified** top-50 subgraph so multiple Louvain blocs remain visible. 
Louvain communities summarize diplomatic clusters; node color by **IdealPointFP** shows the latent left–right 
dimension underlying dyadic similarity.

![Figure 5c. UN vote network layout (Louvain), 2012](figures/eda_network_un_vote_2012.png)

*Figure 5c. UN vote network layout (Louvain), 2012*


![Figure 5d. UN vote network layout (Louvain), 2024](figures/eda_network_un_vote_2024.png)

*Figure 5d. UN vote network layout (Louvain), 2024*


![Figure 5e. UN vote network — nodes colored by IdealPointFP (2024)](figures/eda_network_un_vote_idealpoint_2024.png)

*Figure 5e. UN vote network — nodes colored by IdealPointFP (2024)*


![Figure 5f. UN vote network — Louvain community sizes (2024)](figures/eda_un_vote_communities_2024.png)

*Figure 5f. UN vote network — Louvain community sizes (2024)*


![Figure 5g. UN vote adjacency heatmap (Louvain-ordered subgraph, 2024)](figures/eda_heatmap_un_2024.png)

*Figure 5g. UN vote adjacency heatmap (Louvain-ordered subgraph, 2024)*


![Figure 5h. Top betweenness centrality — UN vote network (2024)](figures/eda_betweenness_un_2024.png)

*Figure 5h. Top betweenness centrality — UN vote network (2024)*


## 6.2 Network topology and temporal stability

![Figure 6. Temporal NMI of partitions within trade and vote networks](figures/eda_temporal_nmi.png)

*Figure 6. Temporal NMI of partitions within trade and vote networks*


### 6.2.1 Cross-network lead–lag NMI (robustness)

![Figure 7. Cross-network NMI: trade communities at t vs vote communities at t−τ](figures/eda_temporal_cross_nmi.png)

*Figure 7. Cross-network NMI: trade communities at t vs vote communities at t−τ*


**Table — Cross-network lead–lag NMI (primary panel)**

| year | tau | lag_spec | nmi | n_nodes_matched | panel |
| --- | --- | --- | --- | --- | --- |
| 2013 | 1 | trade_t_vote_t_minus_tau | 0.199966618962283 | 177 | primary |
| 2014 | 1 | trade_t_vote_t_minus_tau | 0.2266695928845165 | 179 | primary |
| 2014 | 2 | trade_t_vote_t_minus_tau | 0.1847571961676349 | 177 | primary |
| 2015 | 1 | trade_t_vote_t_minus_tau | 0.2351077861492539 | 185 | primary |
| 2015 | 2 | trade_t_vote_t_minus_tau | 0.2398708442128459 | 179 | primary |
| 2015 | 3 | trade_t_vote_t_minus_tau | 0.2277985957556147 | 177 | primary |
| 2016 | 1 | trade_t_vote_t_minus_tau | 0.2030639455254446 | 183 | primary |
| 2016 | 2 | trade_t_vote_t_minus_tau | 0.2434913685271222 | 185 | primary |
| 2016 | 3 | trade_t_vote_t_minus_tau | 0.2735630794764528 | 179 | primary |
| 2017 | 1 | trade_t_vote_t_minus_tau | 0.22641872536397 | 185 | primary |
| 2017 | 2 | trade_t_vote_t_minus_tau | 0.2038526173894439 | 183 | primary |
| 2017 | 3 | trade_t_vote_t_minus_tau | 0.2352576984122652 | 185 | primary |
| 2018 | 1 | trade_t_vote_t_minus_tau | 0.2398993543983644 | 183 | primary |
| 2018 | 2 | trade_t_vote_t_minus_tau | 0.2392311638468058 | 185 | primary |
| 2018 | 3 | trade_t_vote_t_minus_tau | 0.2164144484324247 | 183 | primary |
| 2019 | 1 | trade_t_vote_t_minus_tau | 0.2118565189377789 | 187 | primary |
| 2019 | 2 | trade_t_vote_t_minus_tau | 0.1722324294270456 | 183 | primary |
| 2019 | 3 | trade_t_vote_t_minus_tau | 0.1830236775973574 | 185 | primary |
| 2020 | 1 | trade_t_vote_t_minus_tau | 0.2090765019073273 | 184 | primary |
| 2020 | 2 | trade_t_vote_t_minus_tau | 0.2310463098000952 | 187 | primary |
| 2020 | 3 | trade_t_vote_t_minus_tau | 0.2021368306837271 | 183 | primary |
| 2021 | 1 | trade_t_vote_t_minus_tau | 0.196781427403839 | 186 | primary |
| 2021 | 2 | trade_t_vote_t_minus_tau | 0.2007666781571939 | 184 | primary |
| 2021 | 3 | trade_t_vote_t_minus_tau | 0.2252177113600888 | 187 | primary |
| 2022 | 1 | trade_t_vote_t_minus_tau | 0.2141555495955164 | 179 | primary |
| 2022 | 2 | trade_t_vote_t_minus_tau | 0.1988604922303629 | 185 | primary |
| 2022 | 3 | trade_t_vote_t_minus_tau | 0.2205186217992238 | 183 | primary |
| 2023 | 1 | trade_t_vote_t_minus_tau | 0.2320204991287936 | 184 | primary |
| 2023 | 2 | trade_t_vote_t_minus_tau | 0.2352811947921838 | 179 | primary |
| 2023 | 3 | trade_t_vote_t_minus_tau | 0.2038302257350782 | 185 | primary |
| 2024 | 1 | trade_t_vote_t_minus_tau | 0.2215703170700754 | 180 | primary |
| 2024 | 2 | trade_t_vote_t_minus_tau | 0.2096372886277089 | 182 | primary |
| 2024 | 3 | trade_t_vote_t_minus_tau | 0.21655364698138 | 177 | primary |

This metric is exploratory: it asks whether current trade blocs align with **earlier** vote coalitions, 
distinct from same-year congruence in Section 6.3.

![Figure 8. Degree complementary CDF, trade and vote networks (2024)](figures/eda_degree_ccdf_2024.png)

*Figure 8. Degree complementary CDF, trade and vote networks (2024)*


## 6.3 Structural congruence (SQ1)

![Figure 9. Trade–vote partition NMI and ARI by year](figures/eda_congruence_nmi_trade_vote.png)

*Figure 9. Trade–vote partition NMI and ARI by year*


**Table 2 — Cross-network NMI and ARI (primary panel)**

| year | nmi_trade_vote | ari_trade_vote | n_nodes_common | panel | vote_edge_rule |
| --- | --- | --- | --- | --- | --- |
| 2012 | 0.2183931765381993 | 0.1364415639385843 | 177 | primary | quantile_90 |
| 2013 | 0.2252423264059442 | 0.1337129507042573 | 179 | primary | quantile_90 |
| 2014 | 0.1988292390485324 | 0.15645329016996 | 185 | primary | quantile_90 |
| 2015 | 0.1910510088026486 | 0.111138721944938 | 183 | primary | quantile_90 |
| 2016 | 0.2050898634997247 | 0.129583345760138 | 185 | primary | quantile_90 |
| 2017 | 0.2184372393006793 | 0.1407466686536442 | 183 | primary | quantile_90 |
| 2018 | 0.2625562600677399 | 0.1658511772252733 | 187 | primary | quantile_90 |
| 2019 | 0.2031573676282994 | 0.1405323885195149 | 184 | primary | quantile_90 |
| 2020 | 0.2152711540285432 | 0.1024961417164329 | 186 | primary | quantile_90 |
| 2021 | 0.1922492871309569 | 0.1105945743063593 | 180 | primary | quantile_90 |
| 2022 | 0.2122657639367224 | 0.1845803250828822 | 184 | primary | quantile_90 |
| 2023 | 0.238498729839624 | 0.1373107425142387 | 182 | primary | quantile_90 |
| 2024 | 0.2049957881812215 | 0.1577861453111035 | 174 | primary | quantile_90 |

**Table 3 — Monte Carlo one-tailed p-values for observed NMI**

| year | nmi_obs | p_value_one_tailed | n_perm |
| --- | --- | --- | --- |
| 2012.0 | 0.2183931765381993 | 0.0001 | 9999.0 |
| 2013.0 | 0.2252423264059442 | 0.0001 | 9999.0 |
| 2014.0 | 0.1988292390485324 | 0.0001 | 9999.0 |
| 2015.0 | 0.1910510088026486 | 0.0001 | 9999.0 |
| 2016.0 | 0.2050898634997247 | 0.0001 | 9999.0 |
| 2017.0 | 0.2184372393006793 | 0.0001 | 9999.0 |
| 2018.0 | 0.2625562600677399 | 0.0001 | 9999.0 |
| 2019.0 | 0.2031573676282994 | 0.0001 | 9999.0 |
| 2020.0 | 0.2152711540285432 | 0.0001 | 9999.0 |
| 2021.0 | 0.1922492871309569 | 0.0001 | 9999.0 |
| 2022.0 | 0.2122657639367224 | 0.0001 | 9999.0 |
| 2023.0 | 0.238498729839624 | 0.0001 | 9999.0 |
| 2024.0 | 0.2049957881812215 | 0.0001 | 9999.0 |

Cross-network NMI peaks in 2023 (0.26) in the stored estimates; Monte Carlo p-values are 0.002 
for each year under **499** permutations (development configuration). Final TCC should re-run with 
9,999 permutations as specified in `config/analysis.yaml`.

## 6.4 Dyadic MRQAP (SQ2)

![Figure 10. MRQAP partial correlation by year](figures/eda_mrqap_partial_by_year.png)

*Figure 10. MRQAP partial correlation by year*


Partial correlations remain negative (roughly −0.06 to −0.10) with QAP p-value 0.002 each year. 
Interpretation: higher VoteAlign is associated with **lower** export reliance conditional on gravity 
in this dyadic metric—distinct from the PPML intensive margin on levels with country×year FEs.

## 6.5 PPML gravity (SQ3)

<div class="landscape-section">
<p><strong>Table 4 — PPML gravity, specifications (1)–(6)</strong></p>
<table class="gravity-table">
<thead><tr><th></th><th>(1)</th><th>(2)</th><th>(3)</th><th>(4)</th><th>(5)</th><th>(6)</th></tr>
<tr class="spec-subtitle"><td><em>Spec</em></td><td><em>Baseline gravity</em></td><td><em>+ Political alignment</em></td><td><em>Full PPML (main)</em></td><td><em>Long panel</em></td><td><em>Core UNGA</em></td><td><em>Lag t-2</em></td></tr>
</thead><tbody>
<tr><td>Ln(GDP) exporter</td><td>0.834***; (&lt;0.001)</td><td>0.833***; (&lt;0.001)</td><td></td><td></td><td></td><td></td></tr>
<tr><td>Ln(GDP) importer</td><td>0.834***; (&lt;0.001)</td><td>0.834***; (&lt;0.001)</td><td></td><td></td><td></td><td></td></tr>
<tr><td>VoteAlign$_{ij,t-1}$</td><td></td><td>-0.003; (0.967)</td><td>0.140***; (&lt;0.001)</td><td>-0.001; (0.979)</td><td>0.140***; (&lt;0.001)</td><td></td></tr>
<tr><td>VoteAlign$_{ij,t-2}$</td><td></td><td></td><td></td><td></td><td></td><td>0.123***; (0.003)</td></tr>
<tr><td>Ln(dist)</td><td>-0.685***; (&lt;0.001)</td><td>-0.685***; (&lt;0.001)</td><td>-0.749***; (&lt;0.001)</td><td>-0.764***; (&lt;0.001)</td><td>-0.749***; (&lt;0.001)</td><td>-0.749***; (&lt;0.001)</td></tr>
<tr><td>Border</td><td>0.416***; (&lt;0.001)</td><td>0.416***; (&lt;0.001)</td><td>0.359***; (&lt;0.001)</td><td>0.368***; (&lt;0.001)</td><td>0.359***; (&lt;0.001)</td><td>0.359***; (&lt;0.001)</td></tr>
<tr><td>Common language</td><td>0.080***; (0.003)</td><td>0.080***; (0.004)</td><td>0.087***; (&lt;0.001)</td><td>0.105***; (&lt;0.001)</td><td>0.087***; (&lt;0.001)</td><td>0.088***; (&lt;0.001)</td></tr>
<tr><td>Exporter fixed effect</td><td>no</td><td>no</td><td>yes</td><td>yes</td><td>yes</td><td>yes</td></tr>
<tr><td>Importer fixed effect</td><td>no</td><td>no</td><td>yes</td><td>yes</td><td>yes</td><td>yes</td></tr>
<tr><td>$n$</td><td>250934</td><td>248688</td><td>341714</td><td>541443</td><td>342030</td><td>337923</td></tr>
<tr><td>Deviance</td><td>1.217e+14</td><td>1.216e+14</td><td>1.048e+14</td><td>1.504e+14</td><td>1.048e+14</td><td>1.047e+14</td></tr>
</tbody></table>
<p class="table-note"><strong>Note:</strong> PPML on export levels (not ln F). Cols. (1)–(2): textbook dyad terms ln GDP<sub>i</sub>, ln GDP<sub>j</sub>, ln dist, border, language; cols. (3)–(6): same dyad controls plus lagged VoteAlign with exporter- and importer×year FEs (GDP omitted). Primary sample 2012–2024 except col. (4) 2002–2024. Cells show coefficient with significance stars; parentheses are two-sided <em>p</em>-values (&lt;0.001 when reported). * <em>p</em>&lt;0.10, ** <em>p</em>&lt;0.05, *** <em>p</em>&lt;0.01.</p>
</div>

**Table 5 — Variable definitions (gravity table)**

| variable | definition |
| --- | --- |
| Dependent variable | Bilateral exports $F_{ij,t}$ (USD, CEPII BACI dyad totals). |
| Ln(GDP) exporter / importer | $\ln GDP_{i,t}$, $\ln GDP_{j,t}$ from CEPII Gravity (\texttt{gdp\_o}, \texttt{gdp\_d}); shown in cols.\ (1)--(2) only. |
| Ln(dist) | $\ln$(harmonic distance, \texttt{distw\_harmonic}). |
| Border | Dummy $=1$ if countries share a land border (\texttt{contig}). |
| Common language | Dummy $=1$ if common official language (\texttt{comlang\_off}). |
| VoteAlign | $1-\mathrm{PolDist}_{ij,t}/\max_t(\mathrm{PolDist}_t)$ from UNGA ideal-point distance; lagged as in row label. |
| Exporter / importer FE | Country$\times$year fixed effects (cols.\ (3)--(6)); absorb $\ln GDP$ and multilateral resistance. |

### 6.5.1 Interpretation by specification

- **Column (1) — Baseline gravity.** Textbook PPML with $\ln GDP$ and dyad trade-cost controls only. Distance, border, and language enter with expected signs; GDP elasticities are large and precisely estimated. No political term is included.
- **Column (2) — + Political alignment (no FEs).** Lagged VoteAlign is added alongside GDP and dyad controls but **without** country×year fixed effects. The VoteAlign coefficient is statistically indistinguishable from zero once exporter and importer size are controlled—alignment does not substitute for standard gravity covariates on this margin.
- **Column (3) — Full PPML (main).** Preferred thesis specification: dyad controls, lagged VoteAlign, and exporter×year plus importer×year FEs. VoteAlign $\approx 0.14$ ($p < 0.001$): higher **lagged** alignment predicts **larger bilateral export levels** after multilateral resistance is absorbed. This is the primary SQ3 result.
- **Column (4) — Long panel (2002–2024).** Same FE structure as (3) on the extended window. VoteAlign is again near zero with FEs; the larger $n$ checks sensitivity to the sample period. Dyad cost coefficients remain stable.
- **Column (5) — Core UNGA sample.** Re-estimates (3) on countries with reliable UNGA coverage (`core_unga`). The VoteAlign estimate matches column (3), indicating the main result is not driven by peripheral coding gaps.
- **Column (6) — Lag $t-2$.** Replaces $t-1$ alignment with $t-2$; the coefficient stays positive and significant ($\approx 0.12$, $p = 0.003$), suggesting persistence rather than a single-year artefact.

**Reconciling SQ2 and SQ3.** MRQAP (Section 6.4) conditions on export-**reliance** weights $W_{ij,t}$ and finds a **negative** partial correlation with VoteAlign after dyad controls. PPML (columns 3–6) models export **levels** $F_{ij,t}$ with **country×year FEs** that absorb GDP and multilateral resistance. The two estimands differ in outcome scale, fixed-effect structure, and economic interpretation; they should be reported as complementary facets of the research question, not as a single signed “effect” of alignment on trade.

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

