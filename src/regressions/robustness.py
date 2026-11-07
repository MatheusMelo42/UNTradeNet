"""Phase 7: Robustness orchestration."""

from __future__ import annotations

import argparse
from typing import Any

import pandas as pd

from src.data.io_utils import load_config, logger, setup_logging, timed_step
from src.models.analyze_topology import run as run_topology
from src.models.monte_carlo_congruence import run as run_monte_carlo
from src.regressions.mrqap import run as run_mrqap
from src.regressions.ppml_gravity import run as run_ppml

ROBUSTNESS_CHECKS = ("full_panel", "vote_full", "core_unga", "ppml_lags")


def run_robustness(
    config: dict[str, Any],
    checks: list[str],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    if "full_panel" in checks:
        logger.info("Robustness: full panel 2002–2024")
        run_topology(config, panel="full")
        run_monte_carlo(config, panel="full")
        run_mrqap(config, panel="full")
        run_ppml(config, panel="full")
        results["full_panel"] = "ok"
    if "vote_full" in checks:
        logger.info("Robustness: vote graph full dyads")
        run_topology(config, panel="primary", vote_rule="full")
        run_monte_carlo(config, panel="primary", vote_rule="full")
        results["vote_full"] = "ok"
    if "core_unga" in checks:
        logger.info("Robustness: core_unga sample")
        run_mrqap(config, panel="primary", sample_id="core_unga")
        run_ppml(config, panel="primary", sample_id="core_unga")
        results["core_unga"] = "ok"
    if "ppml_lags" in checks:
        logger.info("Robustness: PPML lags 1–3 (primary panel)")
        run_ppml(config, panel="primary", lags=[1, 2, 3])
        results["ppml_lags"] = "ok"
    # HS sector splits deferred (requires product-level BACI ingest)
    results["hs_sectors"] = "deferred — needs optional HS-chapter ingest"
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 robustness checks")
    parser.add_argument("--config", default="config/analysis.yaml")
    parser.add_argument(
        "--robustness",
        default="full_panel,vote_full,core_unga,ppml_lags",
        help="Comma-separated checks",
    )
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)
    checks = [c.strip() for c in args.robustness.split(",") if c.strip()]
    with timed_step("robustness"):
        summary = run_robustness(config, checks)
    logger.info("Robustness summary: %s", summary)


if __name__ == "__main__":
    main()
