"""Compare PPML (spec 3) and MRQAP: legacy VoteAlign vs current agree_fp."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.data.io_utils import filter_years, inference_year_bounds, load_config
from src.features.samples import get_sample
from src.features.weights import add_political_lags, add_vote_align_lags, enrich_master_features
from src.regressions.mrqap import _prep_controls, mrqap_year
from src.regressions.ppml_specs import GravitySpec, _prep_ppml, fit_ppml_spec


def _load_master(lags: list[int], political_col: str) -> pd.DataFrame:
    interim = ROOT / "data" / "interim"
    master = enrich_master_features(pd.read_parquet(interim / "master_dyad_year.parquet"))
    master = add_vote_align_lags(master, lags)
    if political_col != "vote_align":
        master = add_political_lags(master, political_col, lags)
    return master


def main() -> None:
    config = load_config(ROOT / "config" / "analysis.yaml")
    tab = ROOT / "reports" / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    y0, y1 = inference_year_bounds(config)
    unga = pd.read_parquet(ROOT / "data" / "interim" / "unga_country_year.parquet")
    z_cols = list(config.get("inference", {}).get("mrqap", {}).get("controls", []))
    spec3 = GravitySpec("(3)", "Full PPML (main)", True, 1, True, True, include_gdp=False)

    scenarios = [
        ("legacy_vote_align", "vote_align", "Ideal-point VoteAlign (previous default)"),
        ("current_agree_fp", "agree_fp", "Voeten FP agree (production config)"),
    ]

    rows: list[dict] = []
    for sid, pol, note in scenarios:
        master = _load_master([1, 2, 3], pol)
        panel = filter_years(master, y0, y1)
        ppml = get_sample(_prep_ppml(panel), "ppml_ready", unga_country_year=unga, political_col=pol)
        qap = get_sample(_prep_controls(panel), "qap_ready", unga_country_year=unga, political_col=pol)

        cfg = load_config(ROOT / "config" / "analysis.yaml")
        cfg.setdefault("inference", {}).setdefault("political", {})["column"] = pol
        coef_df, meta = fit_ppml_spec(spec3, ppml, cfg)
        lag_term = f"{pol}_lag1"
        pol_row = coef_df[coef_df["term"] == lag_term]
        ppml_coef = float(pol_row["Estimate"].iloc[0]) if len(pol_row) else np.nan
        pcol = "Pr(>|t|)" if len(pol_row) and "Pr(>|t|)" in pol_row.columns else "p_value"
        ppml_p = float(pol_row[pcol].iloc[0]) if len(pol_row) else np.nan

        mrqap_df = pd.DataFrame(
            [
                mrqap_year(qap, int(y), z_cols, n_perm=499, rng=np.random.default_rng(42), x_col=pol)
                for y in sorted(qap["year"].unique())
            ]
        )
        rows.append(
            {
                "scenario_id": sid,
                "political_col": pol,
                "note": note,
                "ppml_term": lag_term,
                "ppml_coef": ppml_coef,
                "ppml_p_value": ppml_p,
                "ppml_n_obs": meta.get("n_obs"),
                "mrqap_mean_partial_r": float(mrqap_df["beta_partial"].mean()),
                "mrqap_median_partial_r": float(mrqap_df["beta_partial"].median()),
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(tab / "political_config_regression_comparison.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
