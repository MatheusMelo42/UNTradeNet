"""Annual double semi-partialling QAP on a fixed set of observed flows."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .prep import primary


def partial_test(frame, x, controls, draws, seed):
    """Permute the residual *predictor* on the directed country grid.

    The outcome and both of its projections use the same positive-flow sample
    in every draw. A political score is often observed even if exports are not.
    Where even that score is missing, fix both endpoint labels so the missing
    pattern cannot move onto an observed cell. This restricts the reference
    distribution and is recorded alongside each estimate.
    """
    if draws < 1:
        raise ValueError("Use at least one permutation")
    countries = pd.Index(sorted(set(frame.e) | set(frame.m)))
    n = len(countries)
    if len(frame) != n * (n - 1) or frame.duplicated(["e", "m"]).any() or (frame.e == frame.m).any():
        raise ValueError("Expected a complete off-diagonal country grid")
    i, j = countries.get_indexer(frame.e), countries.get_indexer(frame.m)
    values = frame[x].to_numpy(dtype=float)
    z = np.column_stack([np.ones(len(frame)), frame[controls].to_numpy(dtype=float)])
    if not np.isfinite(z).all():
        raise ValueError("Missing controls in country grid")

    # First partialling on the grid. Re-projecting on the observed cells
    # below also recovers the ordinary sample partial r for the identity draw.
    valid = np.isfinite(values)
    coef = np.linalg.lstsq(z[valid], values[valid], rcond=None)[0]
    residuals = np.full((n, n), np.nan)
    residuals[i[valid], j[valid]] = values[valid] - z[valid] @ coef
    fixed = np.union1d(i[~valid], j[~valid])
    free = np.setdiff1d(np.arange(n), fixed)
    if len(free) < 2:
        raise ValueError("Too few countries with complete data to permute")

    observed = valid & (frame.v.to_numpy() > 0)
    i, j = i[observed], j[observed]
    z = z[observed]
    if np.linalg.matrix_rank(z) != z.shape[1]:
        raise ValueError("Linearly dependent controls")
    q, _ = np.linalg.qr(z)
    y = frame.W.to_numpy(dtype=float)[observed]
    ry = y - q @ (q.T @ y)
    if not np.isfinite(ry).all() or np.allclose(ry, 0):
        raise ValueError("Export shares are missing or have no residual variation")
    unit_y = ry / np.linalg.norm(ry)

    def correlation(order):
        e = residuals[order[i], order[j]]
        ex = e - q @ (q.T @ e)
        norm = np.linalg.norm(ex)
        if not np.isfinite(norm) or norm < 1e-12:
            raise ValueError("Undefined partial correlation")
        return (unit_y @ ex) / norm

    order = np.arange(n)
    r = correlation(order)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(draws):
        order[free] = rng.permutation(free)
        # With a fixed sample and number of controls, |t| increases in |r|.
        exceed += abs(correlation(order)) >= abs(r) - 1e-12
    return dict(r=r, p=(1 + exceed) / (draws + 1), n=len(y), countries=n,
                fixed=" ".join(countries[fixed]), draws=draws, exceed=exceed)


def annual(grid, year, draws):
    frame = primary(grid.loc[grid.year == year])
    frame["ld"] = np.log(frame.distw_harmonic)
    frame["ls"] = np.log(frame.imp)
    geography = ["ld", "contig", "comlang_off"]
    rows = []
    for x in ("D1", "A1", "calendar1"):
        for spec, controls in [("base", geography), ("size", [*geography, "ls"])]:
            result = partial_test(frame, x, controls, draws, 42 + year)
            rows.append(dict(year=year, x=x, spec=spec, **result))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("year", type=int)
    parser.add_argument("draws", type=int)
    args = parser.parse_args()
    grid = pd.read_parquet(args.folder / "square.parquet", filters=[("year", "=", args.year)])
    annual(grid, args.year, args.draws).to_csv(args.folder / f"mrqap_{args.year}.csv", index=False)
