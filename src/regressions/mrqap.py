"""Phase 5: Double semi-partialing MRQAP (dyadic trade weight on vote + gravity).

Older specification, kept for comparison. The regressions reported in the thesis are in src/regressions/thesis/."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
import pandas as pd

from src.data.io_utils import (
    ensure_dir,
    filter_years,
    inference_year_bounds,
    load_config,
    logger,
    permutation_count,
    political_column,
    resolve_path,
    robustness_year_bounds,
    setup_logging,
    timed_step,
)
from src.features.samples import get_sample
from src.features.weights import enrich_master_features


def _prep_controls(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_distw_harmonic"] = np.log(out["distw_harmonic"].clip(lower=1.0))
    return out


def _countries_year(df: pd.DataFrame) -> list[str]:
    return sorted(set(df["iso3_exporter"]) | set(df["iso3_importer"]))


def _partial_corr(y: np.ndarray, x: np.ndarray, z: np.ndarray) -> float:
    if len(y) < 3:
        return float("nan")
    z_ = np.column_stack([np.ones(len(y)), z])
    ry = y - z_ @ np.linalg.lstsq(z_, y, rcond=None)[0]
    rx = x - z_ @ np.linalg.lstsq(z_, x, rcond=None)[0]
    if np.std(ry) == 0 or np.std(rx) == 0:
        return float("nan")
    return float(np.corrcoef(ry, rx)[0, 1])


def _t_stat(r: float, n_obs: int, n_controls: int) -> float:
    """Pivotal statistic for a partial correlation."""
    df = n_obs - n_controls - 2
    return r * np.sqrt(df / max(1.0 - r * r, 1e-15))


def _permute_matrix_values(y_mat: np.ndarray, perm: np.ndarray) -> np.ndarray:
    return y_mat[np.ix_(perm, perm)]


def mrqap_year(
    df: pd.DataFrame,
    year: int,
    z_cols: list[str],
    *,
    n_perm: int,
    rng: np.random.Generator,
    x_col: str = "vote_align",
) -> dict[str, Any]:
    sub = _prep_controls(df[df["year"] == year])
    countries = _countries_year(sub)
    n = len(countries)
    if n < 4:
        return {"year": year, "beta_partial": float("nan"), "p_value": float("nan"), "n_dyads": 0}
    idx = {c: i for i, c in enumerate(countries)}
    y_mat = np.full((n, n), np.nan)
    x_mat = np.full((n, n), np.nan)
    z_mats = {zc: np.full((n, n), np.nan) for zc in z_cols}
    for _, r in sub.iterrows():
        i, j = idx[r["iso3_exporter"]], idx[r["iso3_importer"]]
        if i == j:
            continue
        y_mat[i, j] = r["trade_weight"]
        x_mat[i, j] = r[x_col]
        for zc in z_cols:
            z_mats[zc][i, j] = r[zc]
    # All ordered pairs: the outcome (export reliance) is directed.
    valid = ~np.eye(n, dtype=bool)
    for arr in [y_mat, x_mat] + list(z_mats.values()):
        valid &= ~np.isnan(arr)
    y = y_mat[valid]
    x = x_mat[valid]
    z = np.column_stack([z_mats[zc][valid] for zc in z_cols])
    beta_obs = _partial_corr(y, x, z)
    if np.isnan(beta_obs):
        return {"year": year, "beta_partial": beta_obs, "p_value": float("nan"), "n_dyads": int(valid.sum())}

    # Double semi-partialing (Dekker, Krackhardt & Snijders 2007): residualise x on
    # the controls, permute those residuals by node, and re-estimate.
    z_ = np.column_stack([np.ones(len(x)), z])
    e_mat = np.full((n, n), np.nan)
    e_mat[valid] = x - z_ @ np.linalg.lstsq(z_, x, rcond=None)[0]
    t_obs = abs(_t_stat(beta_obs, len(y), z.shape[1]))
    ge = done = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        e_p = _permute_matrix_values(e_mat, perm)[valid]
        keep = ~np.isnan(e_p)  # permutation can move a missing pair onto an observed one
        b = _partial_corr(y[keep], e_p[keep], z[keep])
        if np.isnan(b):
            continue
        done += 1
        if abs(_t_stat(b, int(keep.sum()), z.shape[1])) >= t_obs:
            ge += 1
    p = (1 + ge) / (done + 1)
    return {"year": year, "beta_partial": beta_obs, "p_value": p, "n_dyads": int(valid.sum())}


def run(
    config: dict[str, Any] | None = None,
    *,
    panel: str = "primary",
    sample_id: str | None = None,
) -> pd.DataFrame:
    config = config or load_config("config/analysis.yaml")
    processed = ensure_dir(resolve_path(config, "processed"))
    interim = resolve_path(config, "interim")
    inf = config.get("inference", {})
    sample_id = sample_id or str(inf.get("sample_id", "qap_ready"))
    z_cols = list(inf.get("mrqap", {}).get("controls", ["log_distw_harmonic", "contig", "comlang_off"]))
    n_perm = permutation_count(config, "mrqap")
    rng = np.random.default_rng(42)

    y0, y1 = (robustness_year_bounds if panel == "full" else inference_year_bounds)(config)

    x_col = political_column(config)

    master = enrich_master_features(pd.read_parquet(interim / "master_dyad_year.parquet"))
    unga = pd.read_parquet(interim / "unga_country_year.parquet")
    work = get_sample(
        _prep_controls(filter_years(master, y0, y1)),
        sample_id,
        unga_country_year=unga,
        political_col=x_col,
    )
    years = sorted(int(y) for y in work["year"].unique())

    rows = [mrqap_year(work, y, z_cols, n_perm=n_perm, rng=rng, x_col=x_col) for y in years]
    coef = pd.DataFrame(rows)
    coef["panel"] = panel
    coef["sample_id"] = sample_id
    coef["x_col"] = x_col
    p_coef = processed / f"mrqap_coefficients_{panel}.csv"
    coef.to_csv(p_coef, index=False)
    pval = coef[["year", "p_value", "panel"]].rename(columns={"p_value": "p_value_two_tailed_abs"})
    p_pval = processed / f"mrqap_pvalues_{panel}.csv"
    pval.to_csv(p_pval, index=False)
    logger.info("MRQAP → %s (%d years, %d perm)", p_coef.name, len(years), n_perm)
    return coef


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 MRQAP")
    parser.add_argument("--config", default="config/analysis.yaml")
    parser.add_argument("--panel", choices=["primary", "full"], default="primary")
    args = parser.parse_args()
    setup_logging()
    with timed_step("mrqap"):
        run(load_config(args.config), panel=args.panel)


if __name__ == "__main__":
    main()
