from __future__ import annotations

import json
import logging
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import yaml

import pandas as pd

logger = logging.getLogger("untradenet.data")

BACI_DYAD_REVISION_ORDER: tuple[str, ...] = ("hs17", "hs22", "hs02")


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_root(config: dict[str, Any]) -> Path:
    """Config paths are relative to repo root (parent of config/)."""
    return Path(__file__).resolve().parents[2]


def resolve_path(config: dict[str, Any], key: str) -> Path:
    rel = config["paths"][key]
    return project_root(config) / rel


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


@contextmanager
def timed_step(name: str) -> Iterator[None]:
    logger.info("Starting: %s", name)
    t0 = time.perf_counter()
    yield
    logger.info("Finished: %s (%.1fs)", name, time.perf_counter() - t0)


def analysis_year_end(config: dict[str, Any]) -> int:
    y_end = int(config["years"]["analysis_end"])
    if config.get("unga", {}).get("include_2025", False):
        y_end = max(y_end, 2025)
    return y_end


def analysis_year_bounds(config: dict[str, Any]) -> tuple[int, int]:
    return int(config["years"]["analysis_start"]), analysis_year_end(config)


def inference_year_bounds(config: dict[str, Any]) -> tuple[int, int]:
    inf = config.get("inference", {})
    y0 = int(inf.get("primary_start", config["years"]["analysis_start"]))
    y1 = int(inf.get("primary_end", config["years"]["analysis_end"]))
    return y0, y1


def robustness_year_bounds(config: dict[str, Any]) -> tuple[int, int]:
    inf = config.get("inference", {})
    y0 = int(inf.get("robustness_start", config["years"]["analysis_start"]))
    y1 = int(config["years"]["analysis_end"])
    return y0, y1


def filter_years(df: pd.DataFrame, y0: int, y1: int, *, column: str = "year") -> pd.DataFrame:
    return df[df[column].between(y0, y1)].copy()


def vote_min_quantile(config: dict[str, Any], vote_rule: str | None = None) -> float:
    """Minimum VoteAlign quantile for UN vote graph edges (0.0 = all dyads)."""
    if vote_rule == "full":
        return 0.0
    graphs = config.get("graphs", {})
    if "vote_edge_min_quantile" in graphs:
        return float(graphs["vote_edge_min_quantile"])
    if graphs.get("vote_edge_rule_primary", "median") == "full":
        return 0.0
    return 0.5


def vote_edge_rule_label(min_quantile: float) -> str:
    if min_quantile <= 0.0:
        return "full"
    if abs(min_quantile - 0.5) < 1e-9:
        return "median"
    pct = int(round(min_quantile * 100))
    return f"quantile_{pct}"


def vote_topology_suffix(min_quantile: float) -> str:
    """Filename token for processed outputs (e.g. primary_q90)."""
    if min_quantile <= 0.0:
        return "full"
    if abs(min_quantile - 0.5) < 1e-9:
        return "median"
    return f"q{int(round(min_quantile * 100))}"


def political_column(config: dict[str, Any]) -> str:
    """Dyadic political variable for PPML, MRQAP, and QAP-ready filters."""
    return str(config.get("inference", {}).get("political", {}).get("column", "vote_align"))


def vote_graph_weight_col(config: dict[str, Any]) -> str:
    """Edge weight column for UN vote similarity graphs (Louvain, NMI)."""
    graphs = config.get("graphs", {})
    key = graphs.get("vote_edge_weight_col")
    if key:
        return str(key)
    return political_column(config)


def permutation_count(config: dict[str, Any], section: str) -> int:
    block = config.get("inference", {}).get(section, {})
    if block.get("use_dev", False):
        return int(block.get("dev_permutations", 499))
    return int(block.get("permutations", 9999))


def year_range(config: dict[str, Any], *, bootstrap: bool) -> range:
    years = config["years"]
    if bootstrap:
        return range(years["bootstrap_start"], years["bootstrap_end"] + 1)
    return range(years["analysis_start"], years["analysis_end"] + 1)


def pick_baci_dyad_parquet(interim: Path, config: dict[str, Any] | None = None) -> Path:
    """Prefer revision order among files that cover the configured analysis years."""
    paths = list(interim.glob("baci_hs*_dyad_year.parquet"))
    if not paths:
        raise FileNotFoundError(f"No baci_hs*_dyad_year.parquet in {interim}")
    by_rev: dict[str, Path] = {}
    for p in paths:
        m = re.search(r"baci_(hs\d+)_dyad_year", p.name)
        if m:
            by_rev[m.group(1)] = p

    needed: set[int] | None = None
    if config is not None:
        needed = set(year_range(config, bootstrap=False))

    if needed:
        for rev in BACI_DYAD_REVISION_ORDER:
            if rev not in by_rev:
                continue
            p = by_rev[rev]
            years = set(pd.read_parquet(p, columns=["year"])["year"].astype(int).unique())
            if needed <= years:
                return p
        # Fall back to the file covering the most analysis years
        scored: list[tuple[int, str, Path]] = []
        for rev, p in by_rev.items():
            years = set(pd.read_parquet(p, columns=["year"])["year"].astype(int).unique())
            scored.append((len(years & needed), rev, p))
        scored.sort(key=lambda x: (-x[0], BACI_DYAD_REVISION_ORDER.index(x[1]) if x[1] in BACI_DYAD_REVISION_ORDER else 99))
        return scored[0][2]

    for rev in BACI_DYAD_REVISION_ORDER:
        if rev in by_rev:
            return by_rev[rev]
    return sorted(paths)[-1]
