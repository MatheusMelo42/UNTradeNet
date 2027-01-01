"""PPML estimates for the main and sensitivity tables. One fit per column."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .ppml_errors import estimate, identifiers
from .prep import CONTROLS, primary

GEOGRAPHY = ["ld", "contig", "comlang_off"]
COUNTRY_YEAR = ["ey", "my"]


def load(path):
    data = pd.read_parquet(path).dropna(subset=CONTROLS)
    data["v"] /= 1e6
    data["ld"] = np.log(data.distw_harmonic)
    if "ge" in data:
        data["lge"], data["lgm"] = np.log(data["ge"]), np.log(data["gm"])
    return identifiers(data)


def political_fits(frame, label="", variables=("D1", "A1")):
    for x in variables:
        yield f"fe {x} {label}".strip(), frame, [x, *GEOGRAPHY], COUNTRY_YEAR
        yield f"pair {x} {label}".strip(), frame, [x], [*COUNTRY_YEAR, "pair"]


def specifications(folder):
    panel = load(folder / "panel.parquet")
    full = panel[panel.year >= 2012]
    main = primary(full)
    # Hold coverage constant across columns 1 and 2. Keep the original,
    # larger GDP sample as a separate replication check.
    gdp = ["lge", "lgm"]
    matched = main.dropna(subset=["D1"])
    yield "gdp", main, [*gdp, *GEOGRAPHY], []
    yield "gdp matched", matched, [*gdp, *GEOGRAPHY], []
    yield "gdp D1", matched, [*gdp, "D1", *GEOGRAPHY], []
    yield from political_fits(main, variables=("D1", "A1", "D2", "A2", "calendar1", "dyad1"))
    yield from political_fits(main[main.year <= 2023], "to2023")
    yield from political_fits(main[main.year <= 2021], "to2021")
    for label, omit in [("noRUSUKR", ["RUS", "UKR"]), ("no4", ["RUS", "UKR", "CHN", "USA"])]:
        yield from political_fits(main[~main.e.isin(omit) & ~main.m.isin(omit)], label)
    yield from political_fits(full, "core")
    yield from political_fits(primary(panel[panel.year >= 2003]), "long")
    yield from political_fits(primary(load(folder / "square.parquet")), "zeros")
    # Pair effects absorb fixed geography, but the population weights can change.
    for x in ("D1", "A1"):
        yield f"pair {x} ld", main, [x, "ld"], [*COUNTRY_YEAR, "pair"]


def results(folder):
    frames = []
    for name, data, terms, effects in specifications(folder):
        est, _ = estimate(data, terms, effects)
        frames.append(est.assign(spec=name))
        print(name, int(est.n.iloc[0]), flush=True)
    return pd.concat(frames).reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    results(args.folder).to_csv(args.folder / "ppml.csv", index=False)
