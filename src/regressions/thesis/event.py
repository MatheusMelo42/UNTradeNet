"""Figure 12 and sensitivity checks for the relative change in the trade gradient."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from .ppml_errors import estimate, identifiers
from .prep import point_distance, primary

ROOT = Path(__file__).resolve().parents[3]
BIG = {"CHN", "USA", "RUS", "UKR"}
# The author selected this list after seeing the results. It is not a product filter.
FUEL = set("RUS IRN VEN SAU ARE KWT QAT IRQ OMN DZA LBY NGA AGO NOR KAZ AZE BHR TKM GAB GNQ COG BRN TTO ECU COL".split())


def load(root, hs27=None):
    folder = root / "data/interim"
    keys = ["iso3_exporter", "iso3_importer", "year"]
    data = pd.read_parquet(folder / "master_dyad_year.parquet", columns=keys + ["exports_usd"])
    if hs27:
        split = pd.read_parquet(hs27)
        data = data.merge(split, how="left", on=keys, validate="1:1", suffixes=("", "_check"))
        if not np.allclose(data.exports_usd, data.exports_usd_check, rtol=0, atol=0.01):
            raise ValueError("The HS27 split must come from the same BACI release")
        data["non27"] = (data.exports_usd_check - data.hs27_usd) / 1e6
    data = data.rename(columns=dict(iso3_exporter="e", iso3_importer="m", exports_usd="v"))
    data = data[(data.v > 0) & (data.e != data.m) & data.year.between(2003, 2024)]
    data = primary(data)
    gravity = pd.read_parquet(folder / "gravity_dyad_static.parquet")
    gravity = gravity.rename(columns=dict(iso3_o="e", iso3_d="m"))
    controls = ["distw_harmonic", "contig", "comlang_off"]
    data = data.merge(gravity[["e", "m", *controls]].dropna(), on=["e", "m"], validate="m:1")
    data["v"] /= 1e6
    data["ld"] = np.log(data.distw_harmonic)
    points = pd.read_parquet(folder / "unga_country_year.parquet")
    data["D1"] = point_distance(data, points.set_index(["iso3", "year"]).ideal_point_fp, 1)
    for name, start, end in [("Dbar", 2012, 2017), ("early", 2003, 2011)]:
        means = points[points.year.between(start, end)].groupby("iso3").ideal_point_fp.mean()
        data[name] = (data.e.map(means) - data.m.map(means)).abs()
    return data


def exclude(data, countries):
    return data[~data.e.isin(countries) & ~data.m.isin(countries)]


def design(data, model, *, distance_controls=False):
    """2017 is the reference. The linear spline is continuous at 2017."""
    data = identifiers(data)
    post = data.year >= 2018
    if model == "years":
        terms = []
        for year in sorted(data.year.unique()):
            if year != 2017:
                terms.append(f"B{year}")
                data[terms[-1]] = data.Dbar * (data.year == year)
    elif model in ("period", "moving", "joint"):
        data["Bp"] = data.Dbar * post
        terms = {"period": ["Bp"], "moving": ["D1"], "joint": ["Bp", "D1"]}[model]
    elif model in ("trend", "break"):
        terms = ["t", "tpost"]
        data["t"] = data.Dbar * (data.year - 2017)
        data["tpost"] = data.t * post
        if model == "break":
            # Let Bp measure the 2018 gap from the projected pre-2018 line.
            data["tpost"] = data.Dbar * (data.year - 2018) * post
            terms.append("Bp")
            data["Bp"] = data.Dbar * post
    else:
        raise ValueError(f"Unknown model {model}")
    if distance_controls:
        for year in sorted(data.year.unique()):
            if year != 2017:
                terms.append(f"g{year}")
                data[terms[-1]] = data.ld * (data.year == year)
    return data, terms


def fit_model(data, model, *, distance_controls=False):
    data, terms = design(data, model, distance_controls=distance_controls)
    result, _ = estimate(data, terms, ["ey", "my", "pair"])
    result = result.loc[~result.index.str.startswith("g")].copy()
    half = t.ppf(0.975, result.G - 1) * result.se_dyad
    result["low"] = result.b - half
    result["high"] = result.b + half
    return result


def zero_flows(window):
    """Fill gaps only while both endpoints are active in the relevant roles.

    With directed pair effects, pairs with no exports in *any* year would
    drop out of PPML. Construct only pairs that appear at least once.
    """
    active = window.dropna(subset=["Dbar"])
    pairs = active[["e", "m", "Dbar"]].drop_duplicates()
    years = pd.DataFrame({"year": sorted(active.year.unique())})
    grid = pairs.merge(years, how="cross")
    for role in ("e", "m"):
        grid = grid.merge(active[[role, "year"]].drop_duplicates(), on=[role, "year"], validate="m:1")
    keys = ["e", "m", "year"]
    grid = grid.merge(active[[*keys, "v"]], on=keys, how="left", validate="1:1")
    return grid.fillna({"v": 0})


def results(panel):
    window = panel[panel.year >= 2012]
    samples = {
        "base": window,
        "big": exclude(window, BIG),
        "to2023": window[window.year < 2024],
        "fuel": exclude(window, FUEL),
        "fuelbig": exclude(window, FUEL | BIG),
        "early": window.assign(Dbar=window.early),
        "dist": window,
        "zeros": zero_flows(window),
    }
    if "non27" in window:
        other = window[window.non27 > 0]
        samples["non27"] = other.assign(v=other.non27)
        samples["matched"] = other
    frames = []
    for sample, data in samples.items():
        for model in ["period", "trend"]:
            result = fit_model(data, model, distance_controls=sample == "dist")
            frames.append(result.assign(sample=sample, model=model))
    # Compare the two political measures on exactly the same support.
    common = window.dropna(subset=["D1", "Dbar"])
    for sample, data in [("shared", common), ("shared_no4", exclude(common, BIG))]:
        for model in ["period", "moving", "joint"]:
            frames.append(fit_model(data, model).assign(sample=sample, model=model))
    frames.append(fit_model(window, "break").assign(sample="base", model="break"))
    frames.append(fit_model(panel, "years").assign(sample="long", model="years"))
    return pd.concat(frames).reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Output CSV")
    parser.add_argument("--hs27", type=Path, help="Parquet produced by hs27.py")
    args = parser.parse_args()
    frame = results(load(ROOT, args.hs27))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(frame[["sample", "term", "b", "se_dyad", "p_dyad", "n"]].round(5).to_string(index=False))
