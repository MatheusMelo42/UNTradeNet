#!/usr/bin/env python
"""Generate force-layout network figures (WTN + UN vote) for configured years."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.io_utils import load_config, setup_logging
from src.eda.network_layout_plots import run_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot trade and vote network layouts")
    parser.add_argument("--config", default="config/analysis.yaml")
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)
    paths = run_from_config(config)
    for name, path in sorted(paths.items()):
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
