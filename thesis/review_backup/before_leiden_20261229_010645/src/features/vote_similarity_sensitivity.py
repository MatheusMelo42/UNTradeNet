"""Roll-call and agreement-based dyadic similarity merges for sensitivity analysis."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from src.data.io_utils import resolve_path
from src.eda.graph_topology import build_trade_symmetrized_graph
from src.eda.community_stability import louvain_partition
from src.models.congruence import cross_network_congruence

DEFAULT_VOTE_EDGE_QUANTILES: tuple[float, ...] = (0.0, 0.5, 0.75, 0.9)


def quantile_rule_label(min_quantile: float) -> str:
    if min_quantile <= 0.0:
        return "full"
    return f"P{int(round(min_quantile * 100))}"


def filter_panel_vote_quantile(
    df: pd.DataFrame,
    col: str,
    min_quantile: float,
) -> pd.DataFrame:
    """
    Keep directed dyads whose undirected (iso3_a, iso3_b, year) pair meets the same
    threshold rule as ``build_vote_graph_col`` (year-specific quantile on ``col``).
    ``min_quantile=0`` keeps all non-null dyads (full graph / full PPML panel).
    """
    sub = df.dropna(subset=[col])
    if min_quantile <= 0.0:
        return sub
    pairs = sub.drop_duplicates(subset=["iso3_a", "iso3_b", "year"])
    thr_by_year = pairs.groupby("year", observed=True)[col].quantile(min_quantile)
    pairs = pairs.copy()
    pairs["_thr"] = pairs["year"].map(thr_by_year)
    keep = pairs.loc[pairs[col] >= pairs["_thr"], ["iso3_a", "iso3_b", "year"]]
    return sub.merge(keep, on=["iso3_a", "iso3_b", "year"], how="inner")


def build_vote_graph_col(
    df: pd.DataFrame,
    year: int,
    weight_col: str,
    *,
    min_quantile: float = 0.9,
) -> nx.Graph:
    sub = df[(df["year"] == year) & df[weight_col].notna()].copy()
    if sub.empty:
        return nx.Graph()
    pairs = sub.drop_duplicates(subset=["iso3_a", "iso3_b"])
    if min_quantile > 0.0 and len(pairs):
        thr = float(pairs[weight_col].quantile(min_quantile))
        pairs = pairs[pairs[weight_col] >= thr]
    countries = sorted(set(pairs["iso3_a"]) | set(pairs["iso3_b"]))
    g = nx.Graph()
    g.add_nodes_from(countries)
    for _, r in pairs.iterrows():
        a, b = r["iso3_a"], r["iso3_b"]
        if a != b:
            g.add_edge(a, b, weight=float(r[weight_col]))
    return g


def merge_dyad_similarity(
    df: pd.DataFrame,
    sim: pd.DataFrame,
    value_col: str,
    *,
    out_col: str | None = None,
) -> pd.DataFrame:
    out_col = out_col or value_col
    slim = sim[["iso3_a", "iso3_b", "year", value_col]].drop_duplicates(
        subset=["iso3_a", "iso3_b", "year"]
    )
    merged = df.merge(slim, on=["iso3_a", "iso3_b", "year"], how="left")
    if out_col != value_col:
        merged = merged.rename(columns={value_col: out_col})
    return merged


def merge_agreement_scores(
    df: pd.DataFrame,
    unga_country_year: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    raw_dir = resolve_path(config, "raw_unga")
    path = raw_dir / "AgreementScores.csv"
    agree = pd.read_csv(path, usecols=["ccode1", "ccode2", "year", "agree"])
    cc_map = unga_country_year.drop_duplicates(subset=["year", "ccode"])[["year", "ccode", "iso3"]]
    m = agree.merge(cc_map, left_on=["year", "ccode1"], right_on=["year", "ccode"], how="inner")
    m = m.merge(
        cc_map.rename(columns={"iso3": "iso3_b", "ccode": "ccode_b"}),
        left_on=["year", "ccode2"],
        right_on=["year", "ccode_b"],
        how="inner",
    )
    a = np.minimum(m["iso3"].values, m["iso3_b"].values)
    b = np.maximum(m["iso3"].values, m["iso3_b"].values)
    m = m.assign(iso3_a=a, iso3_b=b)[["iso3_a", "iso3_b", "year", "agree"]]
    m = m.drop_duplicates(subset=["iso3_a", "iso3_b", "year"], keep="first")
    return merge_dyad_similarity(df, m, "agree", out_col="agree_fp")


def add_yearly_align_from_unit(df: pd.DataFrame, col: str, out_col: str) -> pd.DataFrame:
    """Map [0,1] agreement to alignment index using yearly max (parallel to VoteAlign scaling)."""
    out = df.copy()
    mx = out.groupby("year", observed=True)[col].transform("max")
    out[out_col] = out[col] / mx.replace(0, np.nan)
    return out


def add_signed_yearly_align(df: pd.DataFrame, signed_col: str, out_col: str) -> pd.DataFrame:
    out = df.copy()
    by = out.groupby("year", observed=True)[signed_col]
    lo = by.transform("min")
    hi = by.transform("max")
    span = (hi - lo).replace(0, np.nan)
    out[out_col] = 1.0 - (hi - out[signed_col]) / span
    return out


def add_pol_lag(df: pd.DataFrame, col: str, lag: int = 1) -> pd.DataFrame:
    out = df.sort_values(["iso3_exporter", "iso3_importer", "year"]).copy()
    out[f"{col}_lag{lag}"] = out.groupby(["iso3_exporter", "iso3_importer"], observed=True)[col].shift(lag)
    return out


def top_topic_l1_from_catalog(catalog: pd.DataFrame, y0: int, y1: int, k: int) -> list[str]:
    sub = catalog[catalog["calendar_year"].between(y0, y1)]
    counts: dict[str, int] = {}
    for tags in sub["topic_l1_tags"].fillna(""):
        for t in str(tags).split("|"):
            t = t.strip()
            if t:
                counts[t] = counts.get(t, 0) + 1
    ranked = sorted(counts.items(), key=lambda x: -x[1])
    return [t for t, _ in ranked[:k]]


def congruence_by_metric(
    work: pd.DataFrame,
    years: list[int],
    weight_col: str,
    *,
    random_state: int = 42,
    min_quantile: float = 0.9,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    trade_parts: dict[int, dict] = {}
    for year in years:
        g_trade = build_trade_symmetrized_graph(work, year)
        pw, _ = louvain_partition(g_trade, random_state=random_state)
        trade_parts[year] = pw
    for year in years:
        g_vote = build_vote_graph_col(work, year, weight_col, min_quantile=min_quantile)
        pv, _ = louvain_partition(g_vote, random_state=random_state)
        row = cross_network_congruence(trade_parts[year], pv, year)
        row["weight_col"] = weight_col
        row["vote_edge_min_quantile"] = min_quantile
        row["quantile_rule"] = quantile_rule_label(min_quantile)
        rows.append(row)
    return pd.DataFrame(rows)


def nmi_quantile_sensitivity(
    work: pd.DataFrame,
    years: list[int],
    metrics: list[tuple[str, str]],
    quantiles: tuple[float, ...] | list[float],
    *,
    random_state: int = 42,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for min_q in quantiles:
        for metric_id, col in metrics:
            if col not in work.columns:
                continue
            sub = work.dropna(subset=[col])
            part = congruence_by_metric(
                sub, years, col, random_state=random_state, min_quantile=float(min_q)
            )
            part["metric_id"] = metric_id
            frames.append(part)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def ppml_quantile_sensitivity(
    ppml: pd.DataFrame,
    metrics: list[tuple[str, str]],
    quantiles: tuple[float, ...] | list[float],
    *,
    lag: int = 1,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for min_q in quantiles:
        for metric_id, col in metrics:
            if col not in ppml.columns:
                continue
            base = filter_panel_vote_quantile(ppml, col, float(min_q))
            panel = add_pol_lag(base, col, lag=lag)
            stats = fit_ppml_main_spec(panel, col, lag=lag)
            stats.update(
                {
                    "metric_id": metric_id,
                    "column": col,
                    "vote_edge_min_quantile": float(min_q),
                    "quantile_rule": quantile_rule_label(float(min_q)),
                    "sample": "ppml_ready_quantile_subset",
                }
            )
            rows.append(stats)
    return pd.DataFrame(rows)


def fit_ppml_main_spec(df: pd.DataFrame, pol_col: str, lag: int = 1) -> dict[str, Any]:
    import pyfixest as pf

    lag_name = f"{pol_col}_lag{lag}"
    sub = df[df["exports_usd"] > 0].copy()
    sub["log_distw_harmonic"] = np.log(sub["distw_harmonic"].clip(lower=1.0))
    sub = sub.dropna(subset=["exports_usd", "log_distw_harmonic", "contig", "comlang_off", lag_name])
    if sub.empty:
        return {"coef": np.nan, "p_value": np.nan, "n_obs": 0, "deviance": np.nan}
    formula = (
        f"exports_usd ~ log_distw_harmonic + contig + comlang_off + {lag_name} "
        "| iso3_exporter^year + iso3_importer^year"
    )
    fit = pf.fepois(formula, data=sub, vcov="hetero")
    tidy = fit.tidy().reset_index()
    if "Coefficient" in tidy.columns:
        tidy = tidy.rename(columns={"Coefficient": "term"})
    elif "index" in tidy.columns:
        tidy = tidy.rename(columns={"index": "term"})
    row = tidy[tidy["term"] == lag_name]
    if row.empty:
        return {"coef": np.nan, "p_value": np.nan, "n_obs": int(len(sub)), "deviance": float(fit.deviance)}
    pcol = "Pr(>|t|)" if "Pr(>|t|)" in row.columns else "p_value"
    return {
        "coef": float(row["Estimate"].iloc[0]),
        "p_value": float(row[pcol].iloc[0]),
        "n_obs": int(len(sub)),
        "deviance": float(fit.deviance),
    }
