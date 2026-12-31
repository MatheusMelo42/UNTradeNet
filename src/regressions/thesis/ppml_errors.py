"""Inference for directional PPML with errors allowed to share either country."""

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy.stats import t


def identifiers(data):
    """Country codes are three characters. Reverse flows share up but not pair."""
    data = data.copy()
    data["ey"] = data.e + data.year.astype(str)
    data["my"] = data.m + data.year.astype(str)
    data["pair"] = data.e + data.m
    data["up"] = np.where(data.e < data.m, data.pair, data.m + data.e)
    return data


def dyad_covariance(scores, bread, exporters, importers):
    """Form the shared-country and uncorrected pair sandwiches.

    Summing scores at both endpoints counts rows involving the same unordered
    pair twice, including a pair in reverse. Subtract one copy of each pair.
    See Aronow, Samii & Assenova (2015), extended here to PPML scores.
    """
    s = pd.DataFrame(scores)
    e, m = np.asarray(exporters), np.asarray(importers)
    if len(e) != len(s) or len(m) != len(s) or (e == m).any():
        raise ValueError("Expected two distinct countries per score row")
    if pd.isna(e).any() or pd.isna(m).any():
        raise ValueError("Missing country in estimation sample")

    country = s.groupby(e).sum().add(s.groupby(m).sum(), fill_value=0).to_numpy()
    pair = s.groupby([np.where(e < m, e, m), np.where(e < m, m, e)]).sum().to_numpy()
    g = len(country)
    pair_meat = pair.T @ pair
    meat = country.T @ country - pair_meat
    return bread @ meat @ bread.T * g / (g - 1), bread @ pair_meat @ bread.T, g


def informative_rows(data, effects):
    """Iterate because removing singletons or all-zero groups can create others."""
    if effects:
        while True:
            before = len(data)
            for key in effects:
                group = data.groupby(key, observed=True).v
                data = data[(group.transform("size") > 1) & (group.transform("sum") > 0)]
            if len(data) == before:
                break
    return data.reset_index(drop=True)


def estimate(data, terms, effects):
    """Fit once. Use the scores after absorption of the weighted fixed effects."""
    data = informative_rows(data.dropna(subset=["v", *terms, *effects]), effects)
    formula = "v ~ " + " + ".join(terms)
    if effects:
        formula += " | " + " + ".join(effects)
    fit = pf.fepois(formula, data=data, vcov={"CRV1": "up"},
                    demeaner=pf.MapDemeaner(backend="rust"))
    if not fit.convergence:
        raise RuntimeError(f"PPML failed to converge for {formula}")
    scores = fit.sandwich.scores
    if len(scores) != len(data) or not fit.model_matrix.dependent.index.equals(data.index):
        raise ValueError("PPML changed the estimation sample. Check separation and missing data.")
    coef = fit.coef()
    if set(terms) - set(coef.index):
        raise ValueError(f"Collinear regressor in {formula}")
    cov, pair, g = dyad_covariance(scores, fit.sandwich.bread, data.e, data.m)
    if not np.isfinite(cov).all() or (cov.diagonal() <= 0).any():
        raise ValueError(f"Invalid shared-country variance for {formula}")
    se = np.sqrt(cov.diagonal())
    # Share of Poisson deviance explained relative to a constant-only mean.
    positive = data.loc[data.v > 0, "v"]
    null = 2 * (positive * np.log(positive / data.v.mean())).sum()
    out = pd.DataFrame({
        "b": coef,
        "se_pair_pkg": fit.se(),
        "se_pair": np.sqrt(pair.diagonal()),
        "se_dyad": se,
        "p_dyad": 2 * t.sf(np.abs(coef / se), g - 1),
        "G": g,
        "n": len(data),
        "r2": 1 - float(np.sum(fit.deviance)) / null,
    })
    return out.rename_axis("term"), fit
