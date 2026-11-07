#!/usr/bin/env python
"""Export Gephi CSVs from processed partitions + interim trade (Phase 8)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.io_utils import load_config, setup_logging, vote_min_quantile, vote_topology_suffix
from src.visualization.gephi_export import run_gephi_export


def main() -> None:
    parser = argparse.ArgumentParser(description="Gephi export from processed partitions")
    parser.add_argument("--config", default="config/analysis.yaml")
    parser.add_argument(
        "--partitions",
        default=None,
        help="Filename under data/processed/ (default: partitions_trade_vote_primary_<quantile>.parquet)",
    )
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)
    partitions = args.partitions
    if partitions is None:
        suffix = vote_topology_suffix(vote_min_quantile(config))
        partitions = f"partitions_trade_vote_primary_{suffix}.parquet"
    paths = run_gephi_export(config, partitions_filename=partitions)
    print("Gephi export directory:", paths.get("wtn_nodes", Path(".")).parent)
    for key, path in sorted(paths.items()):
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
