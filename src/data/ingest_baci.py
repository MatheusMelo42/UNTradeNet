from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.io_utils import (
    ensure_dir,
    load_config,
    logger,
    resolve_path,
    write_json,
    year_range,
)


def _baci_trade_files(baci_dir: Path) -> list[Path]:
    files = sorted(baci_dir.glob("BACI_HS*_Y*_V*.csv"))
    return [f for f in files if "country_codes" not in f.name and "product_codes" not in f.name]


def _detect_hs_revision(files: list[Path]) -> str:
    if not files:
        return "UNKNOWN"
    m = re.search(r"BACI_(HS\d+)_", files[0].name)
    return m.group(1) if m else "UNKNOWN"


def _revision_from_dir_name(dir_name: str) -> str | None:
    m = re.search(r"BACI_(HS\d+)_", dir_name)
    return m.group(1) if m else None


def _configured_baci_dirs(config: dict[str, Any]) -> list[tuple[str, Path]]:
    order = config.get("trade", {}).get("hs_revision_order", ["HS17", "HS22", "HS02"])
    paths_cfg = config.get("paths", {})
    out: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for rev in order:
        key = f"raw_baci_{rev.lower()}"
        if key not in paths_cfg:
            continue
        p = resolve_path(config, key)
        if p in seen or not p.is_dir():
            continue
        seen.add(p)
        out.append((rev.upper(), p))
    trade_main_key = "raw_baci_trade_main"
    if trade_main_key in paths_cfg:
        trade_main = resolve_path(config, trade_main_key)
        if trade_main.is_dir():
            for d in sorted(trade_main.glob("BACI_HS*")):
                if not d.is_dir() or d in seen:
                    continue
                rev = _revision_from_dir_name(d.name)
                if rev and _baci_trade_files(d):
                    seen.add(d)
                    out.append((rev.upper(), d))
    # De-duplicate by revision, keeping first (config order)
    deduped: list[tuple[str, Path]] = []
    seen_rev: set[str] = set()
    for rev, p in out:
        if rev in seen_rev:
            continue
        seen_rev.add(rev)
        deduped.append((rev, p))
    ordered: list[tuple[str, Path]] = []
    for rev in order:
        rev_u = rev.upper()
        for r, p in deduped:
            if r == rev_u:
                ordered.append((r, p))
                break
    return ordered


def _select_baci_dir(config: dict[str, Any]) -> tuple[Path, bool, str]:
    """Returns (directory, used_bootstrap, hs_revision)."""
    prefer_bootstrap = config["ingestion"].get("prefer_bootstrap_when_target_missing", False)
    target = config.get("trade", {}).get("hs_revision_target", "HS17").upper()
    candidates = _configured_baci_dirs(config)
    hs17_available = any(rev == "HS17" and _baci_trade_files(p) for rev, p in candidates)

    for rev, path in candidates:
        if not _baci_trade_files(path):
            continue
        used_bootstrap = (
            prefer_bootstrap
            and not hs17_available
            and rev == config.get("trade", {}).get("hs_revision_bootstrap", "HS22").upper()
        )
        return path, used_bootstrap, rev

    raise FileNotFoundError(
        "No BACI trade CSVs found under configured paths or data/raw/Trade Main/BACI_HS*"
    )


def _load_country_map(baci_dir: Path) -> pd.DataFrame:
    code_files = list(baci_dir.glob("country_codes_*.csv"))
    if not code_files:
        raise FileNotFoundError(f"No country_codes_*.csv in {baci_dir}")
    codes = pd.read_csv(code_files[0], dtype={"country_code": int})
    codes = codes.rename(
        columns={
            "country_code": "cepii_code",
            "country_iso3": "iso3",
        }
    )
    return codes[["cepii_code", "iso3"]].drop_duplicates("cepii_code")


def _aggregate_year_file(
    path: Path,
    code_map: pd.DataFrame,
    chunk_size: int,
    usd_multiplier: float,
) -> pd.DataFrame:
    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        path,
        usecols=["t", "i", "j", "v"],
        chunksize=chunk_size,
        dtype={"t": int, "i": int, "j": int, "v": float},
    ):
        chunk = chunk[chunk["i"] != chunk["j"]]
        chunk = chunk[chunk["v"] > 0]
        agg = chunk.groupby(["t", "i", "j"], as_index=False)["v"].sum()
        chunks.append(agg)
    if not chunks:
        return pd.DataFrame(columns=["year", "iso3_exporter", "iso3_importer", "exports_usd"])

    raw = pd.concat(chunks, ignore_index=True).groupby(["t", "i", "j"], as_index=False)["v"].sum()
    raw = raw.merge(code_map, left_on="i", right_on="cepii_code", how="left")
    raw = raw.merge(
        code_map,
        left_on="j",
        right_on="cepii_code",
        how="left",
        suffixes=("_exp", "_imp"),
    )
    raw = raw.dropna(subset=["iso3_exp", "iso3_imp"])
    raw = raw[raw["iso3_exp"] != raw["iso3_imp"]]
    out = pd.DataFrame(
        {
            "year": raw["t"].astype(int),
            "iso3_exporter": raw["iso3_exp"],
            "iso3_importer": raw["iso3_imp"],
            "exports_usd": raw["v"] * usd_multiplier,
        }
    )
    return out.groupby(["year", "iso3_exporter", "iso3_importer"], as_index=False)[
        "exports_usd"
    ].sum()


def _concat_staged_parquets(stage_paths: list[Path]) -> pd.DataFrame:
    if not stage_paths:
        return pd.DataFrame(columns=["year", "iso3_exporter", "iso3_importer", "exports_usd"])
    if len(stage_paths) == 1:
        return pd.read_parquet(stage_paths[0])
    return pd.concat((pd.read_parquet(p) for p in stage_paths), ignore_index=True)


def run(config: dict[str, Any]) -> dict[str, Any]:
    baci_dir, used_bootstrap, hs_revision = _select_baci_dir(config)
    trade_files = _baci_trade_files(baci_dir)
    if not trade_files:
        raise FileNotFoundError(f"No BACI trade CSVs in {baci_dir}")

    yr = year_range(config, bootstrap=used_bootstrap)
    chunk_size = int(config["ingestion"]["baci_chunk_size"])
    usd_mult = float(config["trade"]["value_thousand_usd_to_usd"])
    stage_per_year = bool(config["ingestion"].get("baci_stage_per_year", True))
    interim = ensure_dir(resolve_path(config, "interim"))
    target_rev = config.get("trade", {}).get("hs_revision_target", "HS17").upper()

    code_map = _load_country_map(baci_dir)
    staging = interim / ".baci_year_staging"
    if staging.exists():
        shutil.rmtree(staging)
    if stage_per_year:
        ensure_dir(staging)

    stage_paths: list[Path] = []
    parts: list[pd.DataFrame] = []

    for f in trade_files:
        year_in_name = re.search(r"_Y(\d{4})_", f.name)
        if year_in_name:
            y = int(year_in_name.group(1))
            if y not in yr:
                continue
        else:
            y = None
        logger.info("BACI aggregating %s (chunk_size=%d)", f.name, chunk_size)
        year_df = _aggregate_year_file(f, code_map, chunk_size, usd_mult)
        if year_df.empty:
            continue
        if stage_per_year:
            sp = staging / f"year_{y or f.stem}.parquet"
            year_df.to_parquet(sp, index=False)
            stage_paths.append(sp)
        else:
            parts.append(year_df)

    if stage_per_year:
        dyad = _concat_staged_parquets(stage_paths)
        shutil.rmtree(staging, ignore_errors=True)
    else:
        if not parts:
            raise ValueError(f"No BACI files matched years {yr.start}-{yr.stop} in {baci_dir}")
        dyad = pd.concat(parts, ignore_index=True)

    if dyad.empty:
        raise ValueError(f"No BACI dyads after aggregation for years {yr.start}-{yr.stop} in {baci_dir}")

    dyad = dyad.groupby(["year", "iso3_exporter", "iso3_importer"], as_index=False)[
        "exports_usd"
    ].sum()

    country_stats = dyad.groupby(["year", "iso3_exporter"], as_index=False).agg(
        total_exports_usd=("exports_usd", "sum"),
        n_import_partners=("iso3_importer", "nunique"),
    )

    suffix = hs_revision.lower()
    dyad_path = interim / f"baci_{suffix}_dyad_year.parquet"
    stats_path = interim / f"baci_{suffix}_country_year_stats.parquet"
    dyad.to_parquet(dyad_path, index=False)
    country_stats.to_parquet(stats_path, index=False)

    meta: dict[str, Any] = {
        "hs_revision": hs_revision,
        "hs_revision_target": target_rev,
        "source_dir": str(baci_dir),
        "used_bootstrap": used_bootstrap,
        "coverage_incomplete": hs_revision != target_rev,
        "years_requested": list(yr),
        "years_present": sorted(dyad["year"].unique().tolist()),
        "n_dyads": int(len(dyad)),
        "n_countries_exporter": int(dyad["iso3_exporter"].nunique()),
        "outputs": {
            "dyad_year": str(dyad_path.name),
            "country_year_stats": str(stats_path.name),
        },
    }
    write_json(interim / f"metadata_baci_{suffix}.json", meta)
    for stale in interim.glob("baci_hs*_dyad_year.parquet"):
        if stale.resolve() != dyad_path.resolve():
            stale.unlink()
            logger.info("Removed stale interim %s", stale.name)
    for stale in interim.glob("baci_hs*_country_year_stats.parquet"):
        if stale.resolve() != stats_path.resolve():
            stale.unlink()
    logger.info("Wrote %s (%d dyad-years)", dyad_path.name, len(dyad))
    return meta


if __name__ == "__main__":
    from src.data.io_utils import setup_logging

    setup_logging()
    run(load_config("config/analysis.yaml"))
