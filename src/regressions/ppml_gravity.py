"""Phase 6: PPML gravity panel with exporter/importer-year FEs."""

from __future__ import annotations

import argparse
from typing import Any

import pandas as pd

from src.data.io_utils import load_config, setup_logging, timed_step
from src.regressions.ppml_specs import run_legacy_lags, run_spec_grid
from src.regressions.regression_table import export_gravity_table


def run_ppml_model(*args, **kwargs):  # noqa: ANN002, ANN003
    """Backward-compatible alias for tests importing run_ppml_model."""
    from src.regressions.ppml_specs import GravitySpec, fit_ppml_spec

    df = args[0] if args else kwargs["df"]
    lag = args[1] if len(args) > 1 else kwargs["lag"]
    fe_exporter_year = kwargs.get("fe_exporter_year", True)
    fe_importer_year = kwargs.get("fe_importer_year", True)
    spec = GravitySpec("legacy", "legacy", True, lag, fe_exporter_year, fe_importer_year)
    coef, _ = fit_ppml_spec(spec, df)
    if coef.empty:
        return coef
    out = coef.copy()
    out["lag"] = lag
    return out


def _prep_ppml(df: pd.DataFrame):  # noqa: ANN201 — re-export for tests
    from src.regressions.ppml_specs import _prep_ppml as prep

    return prep(df)


def run(
    config: dict[str, Any] | None = None,
    *,
    panel: str = "primary",
    sample_id: str = "ppml_ready",
    lags: list[int] | None = None,
    export_table: bool | None = None,
) -> pd.DataFrame:
    config = config or load_config("config/analysis.yaml")
    ppml_cfg = config.get("inference", {}).get("ppml", {})
    if export_table is None:
        export_table = bool(ppml_cfg.get("table_export", True))

    run_legacy_lags(config, panel=panel, sample_id=sample_id, lags=lags)
    long_coef, meta = run_spec_grid(config)
    if export_table:
        export_gravity_table(config, long_coef=long_coef, meta=meta)
    return long_coef


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 PPML gravity")
    parser.add_argument("--config", default="config/analysis.yaml")
    parser.add_argument("--panel", choices=["primary", "full"], default="primary")
    parser.add_argument("--no-table", action="store_true")
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config)
    with timed_step("ppml_gravity"):
        run_legacy_lags(config, panel=args.panel)
        long_coef, meta = run_spec_grid(config)
        if not args.no_table:
            export_gravity_table(config, long_coef=long_coef, meta=meta)


if __name__ == "__main__":
    main()
