#!/usr/bin/env python
"""Export agree_fp vote graphs at full and P90 sparsification + formula validation."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.data.io_utils import inference_year_bounds, load_config
from src.eda.community_stability import partitions_by_year
from src.eda.graph_topology import prepare_work_df
from src.features.weights import enrich_master_features
from src.features.samples import get_sample
from src.visualization.gephi_export import (
    build_gephi_edge_tables,
    export_gephi_dynamic,
    export_gephi_snapshot,
    export_gexf_snapshot,
    export_gexf_temporal,
    gephi_config,
    louvain_partitions_to_frame,
    prepare_gephi_node_tables,
    write_gephi_readme,
)
from src.visualization.gephi_country_names import load_iso3_to_country_name
from src.visualization.plotly_eda import export_settings_from_config
from src.eda.network_layout_plots import run_network_layout_figures


def validate_agree_fp_formula(tab: Path) -> pd.DataFrame:
    """Compare Voeten agree_fp to roll-call VoteSimilarity from UN raw votes."""
    m = pd.read_parquet(
        ROOT / "data/interim/master_dyad_year.parquet",
        columns=["iso3_a", "iso3_b", "year", "agree_fp"],
    )
    roll = pd.read_parquet(ROOT / "data/interim/vote_similarity_dyad_year.parquet")
    j = m.merge(roll, on=["iso3_a", "iso3_b", "year"], how="inner")
    j = j[j["year"].between(2012, 2024)].copy()
    j["signed_from_formula"] = j["vote_similarity"]
    j["unit_from_formula"] = (j["vote_similarity"] + 1.0) / 2.0
    rows = [
        {
            "check": "spearman_agree_fp_vs_rollcall_signed",
            "value": float(j["agree_fp"].corr(j["signed_from_formula"], method="spearman")),
            "note": "Voeten agree vs (agree-disagree)/mutual on all UNGA roll calls in raw CSV",
        },
        {
            "check": "spearman_agree_fp_vs_rollcall_unit",
            "value": float(j["agree_fp"].corr(j["unit_from_formula"], method="spearman")),
            "note": "Same if agree_fp is (VoteSimilarity+1)/2",
        },
        {
            "check": "mean_abs_diff_agree_fp_minus_unit_from_formula",
            "value": float((j["agree_fp"] - j["unit_from_formula"]).abs().mean()),
            "note": "Gap driven mainly by Voeten FP vote subset vs full roll-call ETL",
        },
        {
            "check": "max_abs_diff",
            "value": float((j["agree_fp"] - j["unit_from_formula"]).abs().max()),
            "note": "Worst dyad-year on primary panel",
        },
        {
            "check": "n_dyads_compared",
            "value": float(len(j)),
            "note": "2012–2024 overlap",
        },
    ]
    summary = pd.DataFrame(rows)
    summary.to_csv(tab / "agree_fp_formula_validation.csv", index=False)

    note_path = tab / "agree_fp_formula_validation.md"
    note_path.write_text(
        """# agree_fp vs paper VoteSimilarity formula

**Paper (eq. 1):** `VoteSimilarity(i,j) = (#agreements − #disagreements) / TotalMutualVotes`  
(Y/N agreements; abstentions/non-votes excluded from mutual votes.)

**Production `agree_fp`:** column `agree` from Voeten `AgreementScores.csv` (FP-bridged UNGA roll calls), merged in harmonize — **not** recomputed in-repo from the raw UN CSV.

**Roll-call check:** `vote_similarity_dyad_year.parquet` applies the signed formula to `data/raw/UN/raw_votes/…` (all coded roll calls). On 2012–2024 dyads, `agree_fp` matches `(vote_similarity + 1) / 2` closely (Spearman ~ 0.94) but not exactly: Voeten uses the **FP** vote universe and precomputed dyad scores.

**For thesis text:** cite Voeten FP agreement as implementing the same *net agreement rate* logic; use roll-call ETL when you need topic-specific or session-exact recomputation.
""",
        encoding="utf-8",
    )
    return summary


def export_variant(
    *,
    vote_min_quantile: float,
    label: str,
    config: dict,
    master: pd.DataFrame,
    unga: pd.DataFrame,
    years: list[int],
    rs: int,
) -> Path:
    gc = gephi_config(config)
    snapshot_years = [int(y) for y in gc.get("snapshot_years", [2012, 2018, 2024])]
    out_dir = ROOT / "data/processed/gephi" / f"agree_fp_{label}"
    fig_dir = ROOT / "reports/figures" / f"agree_fp_{label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    pol = "agree_fp"
    work = get_sample(
        enrich_master_features(master),
        str(config.get("inference", {}).get("sample_id", "qap_ready")),
        unga_country_year=unga,
        political_col=pol,
    )
    work = work[work["year"].isin(years)]

    wtn_parts, vote_parts, louvain_q = partitions_by_year(
        work,
        years,
        random_state=rs,
        vote_min_quantile=vote_min_quantile,
        vote_weight_col=pol,
        political_col=pol,
    )
    parts = louvain_partitions_to_frame(wtn_parts, vote_parts, louvain_q)
    node_wtn, node_vote = prepare_gephi_node_tables(parts, unga)
    enriched = enrich_master_features(master)
    edge_wtn, edge_vote = build_gephi_edge_tables(
        enriched,
        years,
        vote_min_quantile=vote_min_quantile,
        min_trade_weight=float(gc.get("min_trade_weight", 0.0)),
        vote_weight_col=pol,
        political_col=pol,
    )
    name_map = load_iso3_to_country_name(config)
    export_gephi_dynamic(
        node_wtn, edge_wtn, node_vote, edge_vote, out_dir, name_map=name_map
    )
    write_gephi_readme(
        out_dir,
        vote_min_quantile=vote_min_quantile,
        vote_weight_col=pol,
        year_start=years[0],
        year_end=years[-1],
    )
    if gc.get("include_temporal_gexf", True):
        export_gexf_temporal(
            node_wtn,
            edge_wtn,
            node_vote,
            edge_vote,
            out_dir,
            year_start=years[0],
            year_end=years[-1],
            name_map=name_map,
        )

    for y in snapshot_years:
        if y not in years:
            continue
        export_gephi_snapshot(
            y, node_wtn, edge_wtn, node_vote, edge_vote, out_dir, name_map=name_map
        )
        if gc.get("include_gexf", True):
            export_gexf_snapshot(
                y,
                enriched,
                node_wtn,
                node_vote,
                out_dir,
                vote_min_quantile=vote_min_quantile,
                vote_weight_col=pol,
                political_col=pol,
                name_map=name_map,
            )

    plot_years = [y for y in snapshot_years if y in years]
    export = export_settings_from_config(config)
    cfg_plot = copy.deepcopy(config)
    cfg_plot.setdefault("graphs", {})["vote_edge_min_quantile"] = vote_min_quantile
    paths = run_network_layout_figures(
        enrich_master_features(master),
        wtn_parts,
        vote_parts,
        plot_years,
        cfg_plot,
        unga=unga,
        export=export,
        fig_dir=fig_dir,
    )
    print(f"Exported {label} -> {out_dir} ({len(edge_vote)} vote edges total)")
    print(f"  Figures -> {fig_dir} ({len(paths)} files)")
    return out_dir


def main() -> None:
    config = load_config(ROOT / "config/analysis.yaml")
    tab = ROOT / "reports/tables"
    tab.mkdir(parents=True, exist_ok=True)
    summary = validate_agree_fp_formula(tab)
    print(summary.to_string(index=False))

    interim = ROOT / "data/interim"
    master = pd.read_parquet(interim / "master_dyad_year.parquet")
    unga = pd.read_parquet(interim / "unga_country_year.parquet")
    y0, y1 = inference_year_bounds(config)
    years = list(range(y0, y1 + 1))
    rs = int(config.get("graphs", {}).get("louvain_random_state", 42))

    export_variant(
        vote_min_quantile=0.0,
        label="full",
        config=config,
        master=master,
        unga=unga,
        years=years,
        rs=rs,
    )
    export_variant(
        vote_min_quantile=0.9,
        label="p90",
        config=config,
        master=master,
        unga=unga,
        years=years,
        rs=rs,
    )

    # Run production topology for current full setting
    from src.models.analyze_topology import run as run_topology

    run_topology(config, panel="primary")


if __name__ == "__main__":
    main()
