"""Construct the thesis samples. Lags are calendar keys, even across gaps in trade."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr

from src.features.samples import drop_primary_exclusions

KEYS = ["e", "m", "year"]
CONTROLS = ["distw_harmonic", "contig", "comlang_off"]
AGREEMENT = "data/raw/UN/dataverse_files/AgreementScores.Rdata"


def primary(frame):
    names = {"e": "iso3_exporter", "m": "iso3_importer"}
    return drop_primary_exclusions(frame.rename(columns=names)).rename(
        columns={v: k for k, v in names.items()})


def agreements(path, points):
    """Map COW codes in the source year, before shifting to the export year."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} is required for agreement lags. See thesis/review/README.md")
    scores, = pyreadr.read_r(str(path)).values()
    scores = scores.loc[scores.year.between(2002, 2024), ["ccode1", "ccode2", "year", "agree"]]
    codes = points[["iso3", "ccode", "year"]]
    for country, code in [("e", "ccode1"), ("m", "ccode2")]:
        lookup = codes.rename(columns={"ccode": code, "iso3": country})
        scores = scores.merge(lookup, on=[code, "year"], validate="many_to_one")
    scores = scores.loc[scores.e != scores.m, KEYS + ["agree"]].dropna()
    reverse = scores.rename(columns={"e": "m", "m": "e"})
    scores = pd.concat([scores, reverse], ignore_index=True)
    if not scores.agree.between(0, 1).all() or scores.groupby(KEYS).agree.nunique().gt(1).any():
        raise ValueError("Expected a symmetric agreement score in [0, 1] for each pair and year")
    return scores.drop_duplicates(KEYS).set_index(KEYS).agree


def calendar_agreement(records):
    """Half credit for an abstention versus yes/no on jointly cast adopted resolutions."""
    records = records.assign(x=records.ms_vote.map({"Y": 1.0, "A": 0.5, "N": 0.0}))
    scores = []
    for year, votes in records.groupby("calendar_year"):
        table = votes.pivot(index="iso3", columns="undl_id", values="x")
        x = table.to_numpy()
        valid = np.isfinite(x).astype(float)
        n = valid @ valid.T
        # Linear disagreement is half the number of cutoffs separating two votes.
        diff = np.zeros_like(n)
        for cutoff in (0.25, 0.75):
            one_way = (x < cutoff).astype(float) @ (x > cutoff).astype(float).T
            diff += 0.5 * (one_way + one_way.T)
        i, j = np.nonzero((n > 0) & ~np.eye(len(n), dtype=bool))
        scores.append(pd.DataFrame(dict(e=table.index[i], m=table.index[j], year=year,
                                        agree=1 - diff[i, j] / n[i, j])))
    return pd.concat(scores).set_index(KEYS).agree


def alternative_distances(interim):
    """The supplied dyad file is a different estimate from the country series."""
    d = pd.read_parquet(interim / "vote_dyad_year.parquet").rename(
        columns={"iso3_i": "e", "iso3_j": "m"})
    d = pd.concat([d, d.rename(columns={"e": "m", "m": "e"})])
    series = d.set_index(KEYS).pol_dist
    if not series.index.is_unique:
        raise ValueError("Expected one distance per directed dyad-year")
    return series


def point_distance(data, z, lag):
    """Absolute country gap, indexed by the vote year whether or not the pair traded."""
    year = data.year - lag
    exporter = z.reindex(pd.MultiIndex.from_arrays([data.e, year])).to_numpy()
    importer = z.reindex(pd.MultiIndex.from_arrays([data.m, year])).to_numpy()
    return np.abs(exporter - importer)


def features(data, points, agreement, calendar):
    data = data.copy()
    z = points.set_index(["iso3", "year"]).ideal_point_fp
    for lag in (0, 1, 2):
        year = data.year - lag
        keys = pd.MultiIndex.from_arrays([data.e, data.m, year])
        data[f"A{lag}"] = agreement.reindex(keys).to_numpy()
        if lag == 1:
            data["calendar1"] = calendar.reindex(keys).to_numpy()
        data[f"D{lag}"] = point_distance(data, z, lag)
    return data


def build(root, out, source=None):
    interim = root / "data/interim"
    data = pd.read_parquet(interim / "master_dyad_year.parquet").rename(columns={
        "iso3_exporter": "e", "iso3_importer": "m", "exports_usd": "v",
        "gdp_usd_exporter": "ge", "gdp_usd_importer": "gm",
    })
    points = pd.read_parquet(interim / "unga_country_year.parquet")
    agreement = agreements(source or root / AGREEMENT, points)
    calendar = calendar_agreement(pd.read_parquet(interim / "un_vote_records.parquet"))
    cols = [*KEYS, "v", *CONTROLS, "ge", "gm"]
    if "agree_fp" in data:
        cols.append("agree_fp")
    trade = data.loc[(data.v > 0) & (data.e != data.m), cols].copy()
    # Denominators include even partners with no UN vote or gravity coverage.
    trade["W"] = trade.v / trade.groupby(["e", "year"]).v.transform("sum")
    trade["imp"] = trade.groupby(["m", "year"]).v.transform("sum")
    trade = features(trade, points, agreement, calendar)
    alternative = alternative_distances(interim)
    lag_keys = pd.MultiIndex.from_arrays([trade.e, trade.m, trade.year - 1])
    trade["dyad1"] = alternative.reindex(lag_keys).to_numpy()
    if "agree_fp" in trade:
        if not np.allclose(trade.A0, trade.agree_fp, atol=1e-10, rtol=0, equal_nan=True):
            raise ValueError("AgreementScores does not match the version in master_dyad_year")
        trade = trade.drop(columns="agree_fp")

    # Potential directed pairs for zero-flow sensitivity and fixed-support MRQAP.
    frames = []
    for year in range(2012, 2025):
        t = trade.loc[trade.year == year]
        voters = points.loc[points.year == year - 1, "iso3"]
        countries = sorted((set(t.e) | set(t.m)) & set(voters))
        pairs = pd.MultiIndex.from_product([countries, countries, [year]], names=KEYS)
        frames.append(pairs.to_frame(index=False))
    grid = pd.concat(frames, ignore_index=True)
    grid = grid[grid.e != grid.m].merge(trade[KEYS + ["v", "W"]], on=KEYS, how="left", validate="1:1")
    grid = grid.merge(trade[["m", "year", "imp"]].drop_duplicates(), on=["m", "year"],
                      how="left", validate="m:1")
    grid["v"] = grid.v.fillna(0)  # W stays missing outside the positive-flow sample.
    static = pd.read_parquet(interim / "gravity_dyad_static.parquet").rename(
        columns={"iso3_o": "e", "iso3_d": "m"})
    grid = grid.merge(static[["e", "m", *CONTROLS]], on=["e", "m"], how="left", validate="m:1")
    # Use the year's population-weighted distances when available, as in the positive sample.
    annual = pd.read_parquet(interim / "gravity_dyad_year.parquet",
                             columns=["year", "iso3_o", "iso3_d", *CONTROLS])
    annual = annual.rename(columns={"iso3_o": "e", "iso3_d": "m"})
    grid = grid.merge(annual[annual.year >= 2012], on=KEYS, how="left", validate="1:1",
                      suffixes=("_static", ""))
    for col in CONTROLS:
        grid[col] = grid[col].fillna(grid.pop(f"{col}_static"))
    grid = features(grid, points, agreement, calendar)
    out.mkdir(exist_ok=True, parents=True)
    trade.to_parquet(out / "panel.parquet", index=False)
    grid.to_parquet(out / "square.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--agreement", type=Path)
    args = parser.parse_args()
    build(args.root, args.out, args.agreement)
