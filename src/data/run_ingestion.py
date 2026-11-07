from __future__ import annotations

import argparse

from src.data import harmonize_dyads, ingest_baci, ingest_gravity, ingest_unga, ingest_un_votes, validate
from src.data.io_utils import load_config, setup_logging, timed_step


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 data ingestion")
    parser.add_argument(
        "--config",
        default="config/analysis.yaml",
        help="Path to analysis YAML",
    )
    parser.add_argument(
        "--skip-validate",
        action="store_true",
        help="Skip post-ingestion validation",
    )
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)

    with timed_step("ingest_baci"):
        ingest_baci.run(config)
    with timed_step("ingest_unga"):
        ingest_unga.run(config)
    with timed_step("ingest_un_votes"):
        ingest_un_votes.run(config)
    with timed_step("ingest_gravity"):
        ingest_gravity.run(config)
    with timed_step("harmonize_dyads"):
        harmonize_dyads.run(config)
    if not args.skip_validate:
        with timed_step("validate"):
            validate.run(config)


if __name__ == "__main__":
    main()
