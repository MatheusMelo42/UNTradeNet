"""Export similarity metric sensitivity tables (same logic as notebook 12)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.data.io_utils import inference_year_bounds, load_config, vote_min_quantile
from src.eda.graph_topology import prepare_work_df
from src.features.samples import get_sample
from src.features.vote_similarity_sensitivity import (
    add_pol_lag,
    add_signed_yearly_align,
    add_yearly_align_from_unit,
    congruence_by_metric,
    fit_ppml_main_spec,
    merge_agreement_scores,
    merge_dyad_similarity,
    nmi_quantile_sensitivity,
    ppml_quantile_sensitivity,
    quantile_rule_label,
    top_topic_l1_from_catalog,
    DEFAULT_VOTE_EDGE_QUANTILES,
)
from src.features.weights import enrich_master_features


def main() -> None:
    config = load_config("config/analysis.yaml")
    interim = Path("data/interim")
    tab = Path("reports/tables")
    tab.mkdir(parents=True, exist_ok=True)

    y0, y1 = inference_year_bounds(config)
    years = list(range(y0, y1 + 1))
    vote_q = vote_min_quantile(config)
    rs = int(config["graphs"]["louvain_random_state"])

    unga = pd.read_parquet(interim / "unga_country_year.parquet")
    master = enrich_master_features(pd.read_parquet(interim / "master_dyad_year.parquet"))
    master = merge_agreement_scores(master, unga, config)
    roll = pd.read_parquet(interim / "vote_similarity_dyad_year.parquet")
    master = merge_dyad_similarity(master, roll, "vote_similarity_align", out_col="rollcall_align")
    master = merge_dyad_similarity(master, roll, "vote_similarity", out_col="rollcall_signed")

    catalog = pd.read_parquet(interim / "un_vote_catalog.parquet")
    topic_dyad = pd.read_parquet(interim / "vote_similarity_dyad_year_topic_l1.parquet")
    top_topics = top_topic_l1_from_catalog(catalog, y0, y1, 6)
    pd.DataFrame({"topic_l1": top_topics, "rank": range(1, len(top_topics) + 1)}).to_csv(
        tab / "similarity_metric_topics_selected.csv", index=False
    )

    topic_cols: dict[str, str] = {}
    for topic in top_topics:
        slug = "topic_" + "".join(c if c.isalnum() else "_" for c in topic.lower())[:40].strip("_")
        sub = topic_dyad[topic_dyad["topic_l1"] == topic][
            ["iso3_a", "iso3_b", "year", "vote_similarity_align"]
        ]
        master = merge_dyad_similarity(master, sub, "vote_similarity_align", out_col=slug)
        topic_cols[topic] = slug

    master = add_yearly_align_from_unit(master, "agree_fp", "agree_yearly_align")
    master = add_signed_yearly_align(master, "rollcall_signed", "rollcall_signed_align")
    work = prepare_work_df(master)

    metrics: list[tuple[str, str]] = [
        ("vote_align", "vote_align"),
        ("agree_fp", "agree_fp"),
        ("agree_yearly_align", "agree_yearly_align"),
        ("rollcall_all", "rollcall_align"),
        ("rollcall_signed_align", "rollcall_signed_align"),
    ]
    for topic, col in topic_cols.items():
        metrics.append((f"rollcall_{col}", col))

    corr_rows = []
    for mid, col in metrics:
        if col not in work.columns or col == "vote_align":
            continue
        pair = work[["vote_align", col]].dropna()
        rho = float(pair["vote_align"].corr(pair[col], method="spearman")) if len(pair) >= 10 else np.nan
        corr_rows.append(
            {"metric_id": mid, "column": col, "spearman_vs_vote_align": rho, "n_pairs": len(pair)}
        )
    pd.DataFrame(corr_rows).to_csv(tab / "similarity_metric_correlation.csv", index=False)

    nmi_frames = []
    for mid, col in metrics:
        if col not in work.columns:
            continue
        sub = work.dropna(subset=[col])
        part = congruence_by_metric(sub, years, col, random_state=rs, min_quantile=vote_q)
        part["metric_id"] = mid
        part["vote_edge_min_quantile"] = vote_q
        part["quantile_rule"] = quantile_rule_label(vote_q)
        nmi_frames.append(part)
    nmi_by_year = pd.concat(nmi_frames, ignore_index=True)
    nmi_by_year.to_csv(tab / "similarity_metric_nmi_by_year.csv", index=False)
    (
        nmi_by_year.groupby("metric_id", as_index=False)
        .agg(
            mean_nmi=("nmi_trade_vote", "mean"),
            median_nmi=("nmi_trade_vote", "median"),
            mean_ari=("ari_trade_vote", "mean"),
        )
        .sort_values("mean_nmi", ascending=False)
        .to_csv(tab / "similarity_metric_nmi_summary.csv", index=False)
    )

    ppml = get_sample(master, "ppml_ready", unga_country_year=unga)
    ppml = ppml[ppml["year"].between(y0, y1)]
    ppml_rows = []
    for mid, col in metrics:
        if col not in ppml.columns:
            continue
        panel = add_pol_lag(ppml.dropna(subset=[col]), col, lag=1)
        stats = fit_ppml_main_spec(panel, col, lag=1)
        stats["metric_id"] = mid
        stats["column"] = col
        ppml_rows.append(stats)
    pd.DataFrame(ppml_rows).to_csv(tab / "similarity_metric_ppml_main.csv", index=False)

    core_metrics = [
        ("vote_align", "vote_align"),
        ("agree_fp", "agree_fp"),
        ("rollcall_all", "rollcall_align"),
    ]
    quantiles = list(DEFAULT_VOTE_EDGE_QUANTILES)
    nmi_q = nmi_quantile_sensitivity(work, years, core_metrics, quantiles, random_state=rs)
    nmi_q.to_csv(tab / "similarity_metric_nmi_by_quantile.csv", index=False)
    (
        nmi_q.groupby(["metric_id", "quantile_rule", "vote_edge_min_quantile"], as_index=False)
        .agg(mean_nmi=("nmi_trade_vote", "mean"), median_nmi=("nmi_trade_vote", "median"))
        .sort_values(["metric_id", "vote_edge_min_quantile"])
        .to_csv(tab / "similarity_metric_nmi_quantile_summary.csv", index=False)
    )
    ppml_q = ppml_quantile_sensitivity(ppml, core_metrics, quantiles, lag=1)
    ppml_q.to_csv(tab / "similarity_metric_ppml_by_quantile.csv", index=False)


if __name__ == "__main__":
    main()
