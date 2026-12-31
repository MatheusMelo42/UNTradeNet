"""Separate HS chapter 27 from the original BACI totals, retaining both trade directions."""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
KEYS = ["year", "iso3_exporter", "iso3_importer"]


def aggregate(file, codes, year, *, chunksize=500_000):
    """BACI HS02 values have three decimals in thousands of current US dollars."""
    parts = []
    for chunk in pd.read_csv(file, usecols=["t", "i", "j", "k", "v"], chunksize=chunksize):
        if not chunk.t.eq(year).all():
            raise ValueError(f"Unexpected year in the {year} file")
        trade = chunk.loc[chunk.v.gt(0) & chunk.i.ne(chunk.j)].copy()
        trade["iso3_exporter"] = trade.i.map(codes)
        trade["iso3_importer"] = trade.j.map(codes)
        if trade[KEYS[1:]].isna().any().any():
            raise ValueError("BACI country code missing from this release")
        trade["exports_usd"] = (1000 * trade.v).round().astype("int64")
        # Integer product codes still distinguish 027xxx (leading zero) from 27xxxx.
        trade["hs27_usd"] = trade.exports_usd.where(trade.k.between(270000, 279999), 0)
        trade = trade.loc[trade.iso3_exporter != trade.iso3_importer]
        parts.append(trade.groupby(KEYS[1:])[["exports_usd", "hs27_usd"]].sum())
    result = pd.concat(parts).groupby(level=[0, 1]).sum().reset_index()
    return result.assign(year=year)


def extract(archive, panel):
    """Require a dollar-for-dollar match before using the product split."""
    yearly = []
    with ZipFile(archive) as data:
        with data.open("country_codes_V202601.csv") as file:
            codes = pd.read_csv(file).set_index("country_code").country_iso3
        for year in sorted(panel.year.unique()):
            with data.open(f"BACI_HS02_Y{year}_V202601.csv") as file:
                yearly.append(aggregate(file, codes, year))
            print(f"{year}   {len(yearly[-1]):,} directed pairs", flush=True)
    totals = pd.concat(yearly).set_index(KEYS).sort_index()
    expected = panel.set_index(KEYS).exports_usd.sort_index()
    if not totals.index.equals(expected.index) or not np.allclose(
        totals.exports_usd, expected, atol=0.01, rtol=0
    ):
        raise ValueError("Re-aggregated BACI flows do not match the estimation panel")
    return totals.reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original BACI_HS02_V202601.zip")
    parser.add_argument("output", type=Path, help="Local parquet file for the sensitivity run")
    args = parser.parse_args()
    panel = pd.read_parquet(ROOT / "data/interim/master_dyad_year.parquet", columns=KEYS + ["exports_usd"])
    split = extract(args.archive, panel)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    split.to_parquet(args.output, index=False)
