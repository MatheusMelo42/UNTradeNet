#!/usr/bin/env python
"""Run thesis inference pipeline (Phases 2–8 primary + optional robustness)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.io_utils import load_config, setup_logging, timed_step
from src.features.build_features import build_feature_table
from src.models.analyze_topology import run as run_topology
from src.models.monte_carlo_congruence import run as run_monte_carlo
from src.regressions.mrqap import run as run_mrqap
from src.regressions.ppml_gravity import run as run_ppml
from src.regressions.robustness import run_robustness


def main() -> None:
    parser = argparse.ArgumentParser(description="UNTradeNet inference pipeline")
    parser.add_argument("--config", default="config/analysis.yaml")
    parser.add_argument("--skip-ppml", action="store_true")
    parser.add_argument("--skip-monte-carlo", action="store_true")
    parser.add_argument(
        "--robustness",
        default="",
        help="Comma-separated robustness checks (full_panel,vote_full,core_unga,ppml_lags)",
    )
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)

    with timed_step("build_features"):
        build_feature_table(config)
    with timed_step("analyze_topology"):
        run_topology(config, panel="primary")
    if not args.skip_monte_carlo:
        with timed_step("monte_carlo"):
            run_monte_carlo(config, panel="primary")
    with timed_step("mrqap"):
        run_mrqap(config, panel="primary")
    if not args.skip_ppml:
        with timed_step("ppml"):
            run_ppml(config, panel="primary", export_table=True)
    if args.robustness.strip():
        checks = [c.strip() for c in args.robustness.split(",") if c.strip()]
        with timed_step("robustness"):
            run_robustness(config, checks)


if __name__ == "__main__":
    main()
