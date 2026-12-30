"""Phase 4: Monte Carlo test of trade–vote partition congruence."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score

from src.data.io_utils import (
    ensure_dir,
    load_config,
    logger,
    permutation_count,
    resolve_path,
    setup_logging,
    timed_step,
    vote_edge_rule_label,
    vote_min_quantile,
    vote_topology_suffix,
)
from src.eda.community_stability import _labels_on_intersection
from src.models.analyze_topology import run as run_topology
from src.models.congruence import cross_network_congruence


def _shuffle_partition_labels(part: dict[Any, int], rng: np.random.Generator) -> dict[Any, int]:
    """Randomly reassign community labels among nodes (preserves cluster sizes)."""
    nodes = list(part.keys())
    labels = [part[n] for n in nodes]
    shuffled = list(labels)
    rng.shuffle(shuffled)
    return dict(zip(nodes, shuffled))


def monte_carlo_year(
    trade_part: dict[Any, int],
    vote_part: dict[Any, int],
    year: int,
    *,
    n_perm: int,
    rng: np.random.Generator,
) -> dict[str, float | int]:
    obs = cross_network_congruence(trade_part, vote_part, year)
    nmi_obs = float(obs["nmi_trade_vote"])
    if np.isnan(nmi_obs) or obs["n_nodes_common"] == 0:
        return {
            "year": year,
            "nmi_obs": nmi_obs,
            "p_value_one_tailed": float("nan"),
            "n_perm": n_perm,
            "n_nodes_common": int(obs["n_nodes_common"]),
        }
    pair = _labels_on_intersection(trade_part, vote_part)
    assert pair is not None
    trade_labels, vote_labels = pair
    nodes = sorted(set(trade_part.keys()) & set(vote_part.keys()))
    vote_sub = {n: vote_part[n] for n in nodes}
    ge = 0
    for _ in range(n_perm):
        shuffled = _shuffle_partition_labels(vote_sub, rng)
        v = [shuffled[n] for n in nodes]
        nmi_k = normalized_mutual_info_score(trade_labels, v)
        if nmi_k >= nmi_obs:
            ge += 1
    p = (1 + ge) / (n_perm + 1)
    return {
        "year": year,
        "nmi_obs": nmi_obs,
        "p_value_one_tailed": p,
        "n_perm": n_perm,
        "n_nodes_common": len(nodes),
    }


def run(
    config: dict[str, Any] | None = None,
    *,
    panel: str = "primary",
    vote_rule: str | None = None,
    reuse_topology: bool = True,
) -> pd.DataFrame:
    config = config or load_config("config/analysis.yaml")
    processed = ensure_dir(resolve_path(config, "processed"))
    n_perm = permutation_count(config, "monte_carlo")
    rng = np.random.default_rng(int(config.get("graphs", {}).get("louvain_random_state", 42)))

    if reuse_topology:
        topo = run_topology(config, panel=panel, vote_rule=vote_rule)
    else:
        topo = run_topology(config, panel=panel, vote_rule=vote_rule)
    wtn_parts = topo["wtn_partitions"]
    vote_parts = topo["vote_partitions"]

    vote_q = vote_min_quantile(config, vote_rule)
    suffix = f"{panel}_{vote_topology_suffix(vote_q)}"
    years = sorted(wtn_parts.keys())
    rows = [
        monte_carlo_year(wtn_parts[y], vote_parts[y], y, n_perm=n_perm, rng=rng)
        for y in years
    ]
    out = pd.DataFrame(rows)
    out["panel"] = panel
    out["vote_edge_rule"] = vote_edge_rule_label(vote_q)
    path = processed / f"monte_carlo_congruence_{suffix}.csv"
    out.to_csv(path, index=False)
    logger.info("Monte Carlo → %s (K=%d, %d years)", path.name, n_perm, len(years))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 Monte Carlo congruence test")
    parser.add_argument("--config", default="config/analysis.yaml")
    parser.add_argument("--panel", choices=["primary", "full"], default="primary")
    parser.add_argument("--vote-rule", choices=["median", "full"], default=None)
    args = parser.parse_args()
    setup_logging()
    with timed_step("monte_carlo_congruence"):
        run(load_config(args.config), panel=args.panel, vote_rule=args.vote_rule)


if __name__ == "__main__":
    main()
