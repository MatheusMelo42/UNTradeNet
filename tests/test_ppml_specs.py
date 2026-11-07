"""Tests for PPML gravity formulas and regression table formatting."""

from __future__ import annotations

import pandas as pd
import pytest

from src.regressions.ppml_specs import GravitySpec, build_formula, default_specs, specs_from_config
from src.regressions.regression_table import (
    build_wide_table,
    format_coef_cell,
    format_p_value,
    significance_stars,
)


def test_build_formula_baseline_no_vote_no_fe():
    spec = GravitySpec("(1)", "Baseline", False, 1, False, False, include_gdp=True)
    cfg = {"inference": {"political": {"column": "vote_align"}}}
    f = build_formula(spec, cfg)
    assert "vote_align" not in f
    assert "log_gdp_exporter" in f
    assert "log_distw_harmonic" in f
    assert f.endswith("| 1")


def test_build_formula_full_main_no_gdp():
    spec = GravitySpec("(3)", "Full", True, 1, True, True, include_gdp=False)
    cfg = {"inference": {"political": {"column": "agree_fp"}}}
    f = build_formula(spec, cfg)
    assert "agree_fp_lag1" in f
    assert "log_gdp_exporter" not in f
    assert "iso3_exporter^year" in f
    assert "iso3_importer^year" in f


def test_specs_from_config_uses_yaml():
    config = {
        "inference": {
            "ppml": {
                "specs": [
                    {"id": "(1)", "include_vote": False, "lag": 1, "fe_exporter_year": False, "fe_importer_year": False}
                ]
            }
        }
    }
    specs = specs_from_config(config)
    assert len(specs) == 1
    assert specs[0].spec_id == "(1)"
    assert specs[0].include_vote is False


def test_default_specs_six_columns():
    assert len(default_specs()) == 6


def test_significance_stars():
    assert significance_stars(0.005) == "***"
    assert significance_stars(0.03) == "**"
    assert significance_stars(0.08) == "*"
    assert significance_stars(0.5) == ""


def test_format_p_value():
    assert format_p_value(1e-10) == "<0.001"
    assert format_p_value(0.0) == "<0.001"
    assert format_p_value(0.03) == "0.030"


def test_format_coef_cell_two_lines():
    cell = format_coef_cell(0.140364, 0.000782, decimals=3)
    assert cell == "0.140***\n(<0.001)"
    cell2 = format_coef_cell(-0.749, 1e-15, decimals=3)
    assert "(<0.001)" in cell2


def test_build_wide_table_fe_and_n():
    long_coef = pd.DataFrame(
        [
            {
                "spec_id": "(1)",
                "term": "log_distw_harmonic",
                "Estimate": -0.5,
                "p_value": 0.01,
            },
            {
                "spec_id": "(3)",
                "term": "vote_align_lag1",
                "Estimate": 0.14,
                "p_value": 0.001,
            },
        ]
    )
    meta = pd.DataFrame(
        [
            {
                "spec_id": "(1)",
                "include_vote": False,
                "include_gdp": True,
                "lag": 1,
                "fe_exporter_year": False,
                "fe_importer_year": False,
                "n_obs": 100,
                "deviance": 1e6,
            },
            {
                "spec_id": "(3)",
                "include_vote": True,
                "include_gdp": False,
                "lag": 1,
                "fe_exporter_year": True,
                "fe_importer_year": True,
                "n_obs": 200,
                "deviance": 2e6,
            },
        ]
    )
    wide = build_wide_table(long_coef, meta)
    fe_exp = wide[wide["term"] == "fe_exporter"]
    assert fe_exp.iloc[0]["(1)"] == "no"
    assert fe_exp.iloc[0]["(3)"] == "yes"
    n_row = wide[wide["term"] == "n_obs"]
    assert n_row.iloc[0]["(3)"] == "200"


@pytest.mark.slow
def test_ppml_smoke_primary_main_spec():
    from src.data.io_utils import load_config
    from src.regressions.ppml_specs import _load_work_panel, fit_ppml_spec

    config = load_config("config/analysis.yaml")
    work = _load_work_panel(config, panel="primary", sample_id="ppml_ready", lags=[1])
    spec = GravitySpec("(3)", "Full", True, 1, True, True)
    coef, meta = fit_ppml_spec(spec, work, config)
    assert meta["n_obs"] > 1000
    assert "agree_fp_lag1" in coef["term"].values
