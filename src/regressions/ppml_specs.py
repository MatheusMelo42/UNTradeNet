"""PPML gravity specifications and multi-column estimation grid.

Older specification, kept for comparison. The regressions reported in the thesis are in src/regressions/thesis/."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.data.io_utils import (
    ensure_dir,
    filter_years,
    inference_year_bounds,
    load_config,
    logger,
    political_column,
    resolve_path,
    robustness_year_bounds,
)
from src.features.samples import get_sample
from src.features.weights import add_political_lags, add_vote_align_lags, enrich_master_features

CONTROL_TERMS = ("log_distw_harmonic", "contig", "comlang_off")
GDP_LOG_TERMS = ("log_gdp_exporter", "log_gdp_importer")
GDP_FORMULA = "log_gdp_exporter + log_gdp_importer"
DYAD_CONTROLS_FORMULA = "log_distw_harmonic + contig + comlang_off"


@dataclass(frozen=True)
class GravitySpec:
    spec_id: str
    label: str
    include_vote: bool
    lag: int
    fe_exporter_year: bool
    fe_importer_year: bool
    panel: str = "primary"
    sample_id: str = "ppml_ready"
    include_gdp: bool | None = None

    def uses_gdp(self) -> bool:
        if self.include_gdp is not None:
            return self.include_gdp
        return not (self.fe_exporter_year or self.fe_importer_year)


def default_specs() -> list[GravitySpec]:
    """Progressive main table + robustness columns (plan default)."""
    return [
        GravitySpec("(1)", "Baseline gravity", False, 1, False, False, include_gdp=True),
        GravitySpec("(2)", "+ Political alignment", True, 1, False, False, include_gdp=True),
        GravitySpec("(3)", "Full PPML (main)", True, 1, True, True, include_gdp=False),
        GravitySpec("(4)", "Long panel", True, 1, True, True, panel="full", include_gdp=False),
        GravitySpec("(5)", "Core UNGA", True, 1, True, True, sample_id="core_unga", include_gdp=False),
        GravitySpec("(6)", "Lag t-2", True, 2, True, True, include_gdp=False),
    ]


def specs_from_config(config: dict[str, Any]) -> list[GravitySpec]:
    raw = config.get("inference", {}).get("ppml", {}).get("specs")
    if not raw:
        return default_specs()
    out: list[GravitySpec] = []
    for row in raw:
        fe_exp = bool(row.get("fe_exporter_year", True))
        fe_imp = bool(row.get("fe_importer_year", True))
        include_gdp_raw = row.get("include_gdp")
        include_gdp = None if include_gdp_raw is None else bool(include_gdp_raw)
        out.append(
            GravitySpec(
                spec_id=str(row["id"]),
                label=str(row.get("label", row["id"])),
                include_vote=bool(row.get("include_vote", True)),
                lag=int(row.get("lag", 1)),
                fe_exporter_year=fe_exp,
                fe_importer_year=fe_imp,
                panel=str(row.get("panel", "primary")),
                sample_id=str(row.get("sample_id", "ppml_ready")),
                include_gdp=include_gdp,
            )
        )
    return out


def build_formula(spec: GravitySpec, config: dict[str, Any]) -> str:
    rhs_parts: list[str] = []
    if spec.uses_gdp():
        rhs_parts.append(GDP_FORMULA)
    if spec.include_vote:
        pol = political_column(config)
        rhs_parts.append(f"{pol}_lag{spec.lag}")
    rhs_parts.append(DYAD_CONTROLS_FORMULA)
    rhs = " + ".join(rhs_parts)

    fe_parts: list[str] = []
    if spec.fe_exporter_year:
        fe_parts.append("iso3_exporter^year")
    if spec.fe_importer_year:
        fe_parts.append("iso3_importer^year")
    fe_str = " + ".join(fe_parts) if fe_parts else "1"
    return f"exports_usd ~ {rhs} | {fe_str}"


def _prep_ppml(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_distw_harmonic"] = np.log(out["distw_harmonic"].clip(lower=1.0))
    if "gdp_usd_exporter" in out.columns:
        out["log_gdp_exporter"] = np.log(out["gdp_usd_exporter"].clip(lower=1.0))
    if "gdp_usd_importer" in out.columns:
        out["log_gdp_importer"] = np.log(out["gdp_usd_importer"].clip(lower=1.0))
    return out.dropna(subset=["exports_usd", "log_distw_harmonic", "contig", "comlang_off"])


def _normalize_tidy(tidy: pd.DataFrame) -> pd.DataFrame:
    out = tidy.reset_index()
    if "Coefficient" in out.columns:
        out = out.rename(columns={"Coefficient": "term"})
    elif "index" in out.columns:
        out = out.rename(columns={"index": "term"})
    if "Pr(>|t|)" in out.columns:
        out = out.rename(columns={"Pr(>|t|)": "p_value"})
    return out


def fit_ppml_spec(
    spec: GravitySpec,
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Estimate one specification; returns coefficient rows and metadata."""
    import pyfixest as pf

    config = config or load_config("config/analysis.yaml")
    pol = political_column(config)
    sub = df[df["exports_usd"] > 0].copy()
    if spec.include_vote:
        lag_col = f"{pol}_lag{spec.lag}"
        if lag_col not in sub.columns:
            raise KeyError(lag_col)
        sub = sub.dropna(subset=[lag_col])
    if spec.uses_gdp():
        sub = sub.dropna(subset=list(GDP_LOG_TERMS))
    if sub.empty:
        return pd.DataFrame(), {"spec_id": spec.spec_id, "n_obs": 0}

    formula = build_formula(spec, config)
    fit = pf.fepois(formula, data=sub, vcov="hetero")
    coef = _normalize_tidy(fit.tidy())
    meta: dict[str, Any] = {
        "spec_id": spec.spec_id,
        "label": spec.label,
        "include_vote": spec.include_vote,
        "include_gdp": spec.uses_gdp(),
        "lag": spec.lag,
        "fe_exporter_year": spec.fe_exporter_year,
        "fe_importer_year": spec.fe_importer_year,
        "panel": spec.panel,
        "sample_id": spec.sample_id,
        "formula": formula,
        "n_obs": int(len(sub)),
        "deviance": float(getattr(fit, "deviance", np.nan)),
    }
    for col in (
        "spec_id",
        "label",
        "include_vote",
        "include_gdp",
        "lag",
        "fe_exporter_year",
        "fe_importer_year",
        "panel",
        "sample_id",
        "n_obs",
        "deviance",
    ):
        coef[col] = meta[col] if col != "label" else spec.label
    return coef, meta


def _year_bounds(config: dict[str, Any], panel: str) -> tuple[int, int]:
    if panel == "full":
        return robustness_year_bounds(config)
    return inference_year_bounds(config)


def _load_work_panel(
    config: dict[str, Any],
    *,
    panel: str,
    sample_id: str,
    lags: list[int],
) -> pd.DataFrame:
    interim = resolve_path(config, "interim")
    pol = political_column(config)
    master = enrich_master_features(pd.read_parquet(interim / "master_dyad_year.parquet"))
    master = add_vote_align_lags(master, lags)
    if pol != "vote_align":
        master = add_political_lags(master, pol, lags)
    unga = pd.read_parquet(interim / "unga_country_year.parquet")
    y0, y1 = _year_bounds(config, panel)
    return get_sample(
        _prep_ppml(filter_years(master, y0, y1)),
        sample_id,
        unga_country_year=unga,
        political_col=pol,
    )


def run_spec_grid(
    config: dict[str, Any] | None = None,
    *,
    specs: list[GravitySpec] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all specs; return (long coefficients, spec metadata)."""
    config = config or load_config("config/analysis.yaml")
    processed = ensure_dir(resolve_path(config, "processed"))
    specs = specs or specs_from_config(config)
    ppml_cfg = config.get("inference", {}).get("ppml", {})
    max_lag = max((s.lag for s in specs if s.include_vote), default=1)
    base_lags = list(ppml_cfg.get("lags", [1, 2, 3]))
    lags = sorted(set(base_lags) | {max_lag} | {s.lag for s in specs if s.include_vote})

    work_cache: dict[tuple[str, str], pd.DataFrame] = {}
    coef_frames: list[pd.DataFrame] = []
    meta_rows: list[dict[str, Any]] = []

    for spec in specs:
        key = (spec.panel, spec.sample_id)
        if key not in work_cache:
            work_cache[key] = _load_work_panel(config, panel=spec.panel, sample_id=spec.sample_id, lags=lags)
        try:
            coef, meta = fit_ppml_spec(spec, work_cache[key], config)
            if coef.empty:
                logger.warning("PPML spec %s returned no observations", spec.spec_id)
            else:
                coef_frames.append(coef)
            meta_rows.append(meta)
        except Exception as exc:
            logger.warning("PPML spec %s failed: %s", spec.spec_id, exc)
            meta_rows.append(
                {
                    "spec_id": spec.spec_id,
                    "label": spec.label,
                    "error": str(exc),
                    "n_obs": 0,
                }
            )

    long_coef = pd.concat(coef_frames, ignore_index=True) if coef_frames else pd.DataFrame()
    meta_df = pd.DataFrame(meta_rows)
    long_coef.to_csv(processed / "ppml_spec_grid.csv", index=False)
    meta_df.to_csv(processed / "ppml_spec_meta.csv", index=False)
    logger.info("PPML spec grid → ppml_spec_grid.csv (%d specs, %d coef rows)", len(specs), len(long_coef))
    return long_coef, meta_df


def run_legacy_lags(
    config: dict[str, Any] | None = None,
    *,
    panel: str = "primary",
    sample_id: str = "ppml_ready",
    lags: list[int] | None = None,
) -> pd.DataFrame:
    """Backward-compatible lag loop (full FE + vote always on)."""
    config = config or load_config("config/analysis.yaml")
    processed = ensure_dir(resolve_path(config, "processed"))
    ppml_cfg = config.get("inference", {}).get("ppml", {})
    lags = lags or list(ppml_cfg.get("lags", [1, 2, 3]))
    fe_exp = bool(ppml_cfg.get("fe_exporter_year", True))
    fe_imp = bool(ppml_cfg.get("fe_importer_year", True))

    work = _load_work_panel(config, panel=panel, sample_id=sample_id, lags=lags)
    frames: list[pd.DataFrame] = []
    for lag in lags:
        spec = GravitySpec(
            f"lag{lag}",
            f"Lag {lag}",
            True,
            lag,
            fe_exp,
            fe_imp,
            panel=panel,
            sample_id=sample_id,
        )
        try:
            coef, _ = fit_ppml_spec(spec, work, config)
            if not coef.empty:
                coef["lag"] = lag
                frames.append(coef)
        except Exception as exc:
            logger.warning("PPML lag %d failed: %s", lag, exc)

    if not frames:
        return pd.DataFrame()
    result = pd.concat(frames, ignore_index=True)
    result["panel"] = panel
    result.to_csv(processed / f"ppml_main_{panel}.csv", index=False)
    (processed / f"ppml_main_{panel}.txt").write_text(result.to_string(), encoding="utf-8")
    logger.info("PPML → ppml_main_%s.csv", panel)
    return result
