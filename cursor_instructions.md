# Project Context: Global Trade & Geopolitics Thesis

This repository contains the data pipeline and network analysis code for a bachelor's thesis titled "The Structural Fragmentation of Global Trade". The project investigates the empirical relationship between the global trade network (World Trade Network - WTN) and geopolitical alignment using network science and statistical modeling.

## ⚠️ STRICT AI CONSTRAINTS & RULES

1. **NO NLP OR SPEECH ANALYSIS:** The original thesis proposal mentions Text-as-Data and NLP for UN speeches. **IGNORE THIS ENTIRELY.** Do not write any code for embeddings, sentence transformers, or speech alignment. Focus exclusively on Physical Trade Flows and UN General Assembly (UNGA) Voting Data. Remove any speech variables from all regression formulas.
2. **TEMPORAL NMI (two distinct uses):**
   - **Temporal stability (primary):** Calculate Normalized Mutual Information (NMI) only between *identical network types* across different years (e.g., `Trade Year t` vs. `Trade Year t-τ`, or `Voting Year t` vs. `Voting Year t-τ`). Do not treat this as cross-network analysis.
   - **Cross-network lead–lag (robustness, optional):** Separately export NMI comparing *different* network types across time (e.g., trade partition at year `t` vs. vote partition at year `t-τ`). Store in dedicated outputs (`temporal_cross_nmi_*`) so it is not confused with same-network stability. Same-calendar-year trade vs. vote congruence remains in `congruence_nmi_ari_*`.
3. **ISO 8601 TIMESTAMPS:** Any temporal data exported for dynamic network visualization (especially node lists and edge lists for Gephi) MUST have timestamps formatted strictly in ISO 8601 format (e.g., `YYYY-MM-DD` or `YYYY`). No exceptions.
4. **STYLE & LIBRARIES:** Use Python. Default to `pandas`, `numpy`, `networkx` for graph operations, `cdlib` or `python-louvain` for community detection, and `scikit-learn` for metrics (NMI/ARI). For advanced econometrics, use `netrd` or custom permutation scripts for QAP, and `pyfixest` for high-dimensional fixed effects Poisson regression (to mimic R's `fixest`).

---

## Directory Structure
Ensure all scripts respect this architecture:
```text
global-trade-geopolitics/
├── data/
│   ├── raw/          # CEPII BACI, Voeten UNGA, CEPII Gravity
│   ├── interim/      # Cleaned and merged dataframes
│   └── processed/    # Final adjacency matrices, NMI results, Gephi CSVs
├── notebooks/        # Exploratory analysis
├── src/
│   ├── data/         # Ingestion scripts (01_ingest.py)
│   ├── features/     # Feature engineering (02_build_networks.py)
│   ├── models/       # Modularity, Monte Carlo, NMI (03_analyze_topology.py)
│   ├── regressions/  # QAP and PPML Models (04_qap.py, 05_gravity.py)
│   └── visualization/# Gephi exports (06_export_gephi.py)
├── requirements.txt
└── README.md
```

---

## Step-by-Step Implementation Pipeline

As my AI assistant, you will help me build this repository sequentially. When I ask you to "start Phase X," follow these exact specifications:

### Phase 1: Data Ingestion (`src/data`)
*   **Trade Data:** Ingest CEPII BACI data (2012-2025). Aggregate bilateral export/import volumes to the country-dyad-year level if they are disaggregated.
*   **Voting Data:** Ingest Erik Voeten UNGA Voting Data (Ideal Point Coordinates $z_{i,t}$).
*   **Gravity Controls:** Ingest CEPII Gravity Database (distance, contiguity, common language).
*   **Standardization:** Ensure all country codes are unified to ISO 3166-1 alpha-3 (ISO3). Drop missing dyads.

### Phase 2: Feature Engineering & Network Weights (`src/features`)
Implement the following mathematical formulations carefully for every year $t$:
1.  **Trade Network Edge Weights (Directed):**
    Calculate the export reliance of country $i$ on country $j$:
    $$W_{ij,t} = \frac{Exports_{ij,t}}{\sum_{k} Exports_{ik,t}}$$
2.  **Voting-Based Alignment (Undirected):**
    Calculate political distance via Euclidean distance of dynamic ideal points:
    $$PolDist_{ij,t} = |z_{i,t} - z_{j,t}|$$
    Then, convert this to an alignment score:
    $$VoteAlign_{ij,t} = 1 - \frac{PolDist_{ij,t}}{\max(PolDist_{t})}$$
    *(Note: $\max(PolDist)$ is calculated per year to normalize the metric)*

### Phase 3: System-Level Topology & Community Detection (`src/models`)
For every year $t \in [2012, 2025]$:
1.  **Louvain Clustering:** Apply Louvain Modularity Maximization to partition countries into optimal clusters for:
    *   Trade Network ($C_{trade,t}$)
    *   Voting Network ($C_{vote,t}$) on an undirected graph that keeps dyads with **VoteAlign at or above the primary quantile** (`graphs.vote_edge_min_quantile`, default **0.9** = 90th percentile on the year's dyad panel; `0.0` = full graph for robustness).
2.  **Static Structural Congruence:** Calculate the Normalized Mutual Information (NMI) and Adjusted Rand Index (ARI) between $C_{trade,t}$ and $C_{vote,t}$.
3.  **Temporal Stability (Persistence):** Calculate NMI for $\tau \in \{1,2,3\}$:
    *   $NMI_{trade}(t, t-\tau)$
    *   $NMI_{vote}(t, t-\tau)$

### Phase 4: Hypothesis Testing / Monte Carlo (`src/models`)
To test if the trade community structure is statistically independent of geopolitical configurations ($H_0: NMI=0$):
1.  Implement a Monte Carlo Permutation Test with $K=9,999$ permutations.
2.  For each permutation $k$, randomly shuffle the country labels of the voting partition ($C_{vote,t}$) while preserving cluster sizes.
3.  Calculate $NMI^{(k)} = NMI(C_{trade,t}, C_{vote,t}^{(k)})$.
4.  Compute empirical one-tailed P-value: 
    $$p = \frac{1 + \sum_{k=1}^{K} \mathbb{I}(NMI^{(k)} \ge NMI_{obs,t})}{K + 1}$$

### Phase 5: Network Correlation / MRQAP (`src/regressions`)
Because dyadic trade and political values violate independence assumptions, standard OLS standard errors are biased. Implement Double Semi-Partialing Multiple Regression QAP (MRQAP) to regress the trade adjacency matrix on the political and control matrices.
$$TradeWeight_{t} = \beta_{0} + \beta_{1} VoteAlign_{t} + \beta_{2} G_{t}$$
*(Where $G_t$ represents the matrix of gravity controls)*
*   Randomly permute the rows and columns of the dependent matrix ($TradeWeight$) thousands of times to generate empirical distributions and unbiased p-values for the coefficients.

### Phase 6: Panel Gravity Modeling / PPML (`src/regressions`)
To examine the temporal relationship and control for country-specific omitted variables, estimate a gravity model using Poisson Pseudo-Maximum Likelihood (PPML) with multi-way fixed effects (use `pyfixest` in Python).
$$X_{ij,t} = \exp(\beta_{1} VoteAlign_{ij,t-1} + Z'_{ij}\gamma + \alpha_{i,t} + \theta_{j,t} + \eta_{ij,t})$$
Where:
*   $X_{ij,t}$: Volume of export flows from country $i$ to country $j$ in year $t$.
*   $VoteAlign_{ij,t-1}$: Lagged political variable (to mitigate immediate reverse causality).
*   $Z'_{ij}$: Vector of time-invariant dyadic controls (distance, language, border).
*   $\alpha_{i,t}$: Exporter-time fixed effect.
*   $\theta_{j,t}$: Importer-time fixed effect.
*   $\eta_{ij,t}$: Error term.

### Phase 7: Robustness Checks (`src/regressions`)
Include functionality in the modeling scripts to test:
1.  **Dynamic lag structures:** Test $t-2$ and $t-3$ for the `VoteAlign` variable.
2.  **Sub-sector splits:** Support splitting the trade network by HS code (e.g., high-tech vs. raw material trade) if sub-sector data is provided.

### Phase 8: Gephi Export Utility (`src/visualization`)
*   Create a script that takes the temporal graphs and exports `nodes.csv` and `edges.csv` for both Trade and Voting networks.
*   **Nodes CSV:** Must contain `Id`, `Label`, `TimeInterval` (ISO 8601), and `ModularityClass`.
*   **Edges CSV:** Must contain `Source`, `Target`, `Weight`, `Type` (Directed/Undirected), and `TimeInterval` (ISO 8601).

---
**Initial Prompt for Cursor Chat:**
"Read `CLAUDE.md` to understand the project constraints and pipeline. Let's begin by generating the `requirements.txt` and the Phase 1 script for data ingestion and ISO3 standardization. Please output the code."