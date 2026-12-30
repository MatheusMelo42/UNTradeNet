"""Phase 3: Louvain partitions, congruence, temporal NMI → data/processed."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.io_utils import (
    ensure_dir,
    filter_years,
    inference_year_bounds,
    load_config,
    logger,
    political_column,
    resolve_path,
    robustness_year_bounds,
    setup_logging,
    timed_step,
    vote_edge_rule_label,
    vote_graph_weight_col,
    vote_min_quantile,
    vote_topology_suffix,
)
from src.eda.community_stability import partitions_by_year, temporal_nmi_same_network, temporal_nmi_cross_network
from src.eda.network_preview import network_summary_by_year
from src.features.samples import get_sample
from src.features.weights import enrich_master_features
from src.models.congruence import congruence_by_year


def _year_window(config: dict[str, Any], panel: str) -> tuple[int, int]:
    if panel == "full":
        return robustness_year_bounds(config)
    return inference_year_bounds(config)


def run(
    config: dict[str, Any] | None = None,
    *,
    panel: str = "primary",
    vote_rule: str | None = None,
    sample_id: str | None = None,
) -> dict[str, Path]:
    config = config or load_config("config/analysis.yaml")
    processed = ensure_dir(resolve_path(config, "processed"))
    interim = resolve_path(config, "interim")
    inf = config.get("inference", {})
    sample_id = sample_id or str(inf.get("sample_id", "qap_ready"))
    y0, y1 = _year_window(config, panel)
    vote_q = vote_min_quantile(config, vote_rule)
    vote_wcol = vote_graph_weight_col(config)
    pol_col = political_column(config)
    rs = int(config.get("graphs", {}).get("louvain_random_state", 42))
    taus = list(config.get("graphs", {}).get("temporal_nmi_tau", [1, 2, 3]))
    cross_taus = list(config.get("graphs", {}).get("temporal_cross_nmi_tau", taus))
    cross_bidir = bool(config.get("graphs", {}).get("cross_nmi_bidirectional", False))
    suffix = f"{panel}_{vote_topology_suffix(vote_q)}"

    master = enrich_master_features(pd.read_parquet(interim / "master_dyad_year.parquet"))
    unga = pd.read_parquet(interim / "unga_country_year.parquet")
    work = filter_years(master, y0, y1)
    work = get_sample(work, sample_id, unga_country_year=unga, political_col=pol_col)
    years = sorted(int(y) for y in work["year"].unique())

    wtn_parts, vote_parts, louvain_q = partitions_by_year(
        work,
        years,
        random_state=rs,
        vote_min_quantile=vote_q,
        vote_weight_col=vote_wcol,
    )

    part_rows: list[dict] = []
    for year in years:
        pw, pv = wtn_parts[year], vote_parts[year]
        nodes = sorted(set(pw.keys()) | set(pv.keys()))
        q_row = louvain_q[louvain_q["year"] == year]
        qw = float(q_row["Q_wtn"].iloc[0]) if len(q_row) else float("nan")
        qv = float(q_row["Q_un_primary"].iloc[0]) if len(q_row) else float("nan")
        for iso in nodes:
            part_rows.append(
                {
                    "iso3": iso,
                    "year": year,
                    "C_trade": pw.get(iso),
                    "C_vote": pv.get(iso),
                    "Q_wtn": qw,
                    "Q_vote": qv,
                }
            )

    parts_df = pd.DataFrame(part_rows)
    p_parts = processed / f"partitions_trade_vote_{suffix}.parquet"
    parts_df.to_parquet(p_parts, index=False)

    congruence = congruence_by_year(wtn_parts, vote_parts, years)
    congruence["panel"] = panel
    congruence["vote_edge_rule"] = vote_edge_rule_label(vote_q)
    p_cong = processed / f"congruence_nmi_ari_{suffix}.csv"
    congruence.to_csv(p_cong, index=False)

    nmi_trade = temporal_nmi_same_network(wtn_parts, years, taus, "wtn")
    nmi_vote = temporal_nmi_same_network(vote_parts, years, taus, "un_vote")
    temporal = pd.concat([nmi_trade, nmi_vote], ignore_index=True)
    temporal["panel"] = panel
    p_temp = processed / f"temporal_nmi_{suffix}.csv"
    temporal.to_csv(p_temp, index=False)

    cross_nmi = temporal_nmi_cross_network(
        wtn_parts, vote_parts, years, cross_taus, bidirectional=cross_bidir
    )
    cross_nmi["panel"] = panel
    p_cross = processed / f"temporal_cross_nmi_{suffix}.csv"
    cross_nmi.to_csv(p_cross, index=False)

    summary = network_summary_by_year(
        work,
        vote_min_quantile_primary=vote_q,
        include_full_vote_metrics=(vote_q > 0.0),
        vote_weight_col=vote_wcol,
        political_col=pol_col,
    )
    summary = summary.merge(congruence[["year", "nmi_trade_vote", "ari_trade_vote"]], on="year", how="left")
    summary["panel"] = panel
    p_sum = processed / f"network_summary_by_year_{suffix}.csv"
    summary.to_csv(p_sum, index=False)

    logger.info(
        "Topology %s: %d years, congruence → %s",
        suffix,
        len(years),
        p_cong.name,
    )
    return {
        "partitions": p_parts,
        "congruence": p_cong,
        "temporal_nmi": p_temp,
        "temporal_cross_nmi": p_cross,
        "network_summary": p_sum,
        "wtn_partitions": wtn_parts,
        "vote_partitions": vote_parts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 topology → processed/")
    parser.add_argument("--config", default="config/analysis.yaml")
    parser.add_argument("--panel", choices=["primary", "full"], default="primary")
    parser.add_argument("--vote-rule", choices=["median", "full"], default=None)
    args = parser.parse_args()
    setup_logging()
    with timed_step("analyze_topology"):
        run(load_config(args.config), panel=args.panel, vote_rule=args.vote_rule)


if __name__ == "__main__":
    main()
