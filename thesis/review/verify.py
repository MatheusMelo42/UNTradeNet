"""Compare a replication with the review and check the market size control."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.regressions.thesis.prep import primary

HERE = Path(__file__).resolve().parent


def importer_check(folder):
    """Re-estimate the 26 main partial correlations excluding each own flow from size."""
    grid = primary(pd.read_parquet(folder / "square.parquet"))
    table = pd.read_csv(folder / "mrqap.csv").query("spec == 'size'").set_index(["year", "x"])
    changes = []
    for year, obs in grid[grid.v > 0].groupby("year"):
        for x in ("D1", "A1"):
            d = obs.dropna(subset=[x])
            if (d.imp <= d.v).any():
                raise ValueError("Cannot take logs of imports net of the exporter")
            data = d[["W", x]].to_numpy()
            correlations = []
            for imports in (d.imp, d.imp - d.v):
                z = np.column_stack([np.ones(len(d)), np.log(d.distw_harmonic),
                                     d.contig, d.comlang_off, np.log(imports)])
                residuals = data - z @ np.linalg.lstsq(z, data, rcond=None)[0]
                correlations.append(np.corrcoef(residuals.T)[0, 1])
            np.testing.assert_allclose(correlations[0], table.loc[(year, x), "r"], atol=1e-10)
            changes.append(abs(correlations[1] - correlations[0]))
    print(f"Excluding the exporter's own flow changes {len(changes)} correlations "
          f"by at most {max(changes):.6f}.")


def verify(folder, *, products, previous):
    n_csv = n_tables = 0
    for source in sorted((HERE / "results").glob("*.csv")):
        if source.stem == "revisions" and not previous:
            continue
        expected = pd.read_csv(source)
        if source.stem == "event" and not products:
            expected = expected[~expected["sample"].isin(["matched", "non27"])].reset_index(drop=True)
        found = pd.read_csv(folder / source.name)
        pd.testing.assert_frame_equal(found, expected, check_exact=False,
                                      rtol=1e-6, atol=1e-8, obj=source.name)
        n_csv += 1
    for source in sorted((HERE / "tables").glob("*.tex")):
        # The table has two extra rows and a longer note with the product archive.
        if source.stem == "gradient" and not products:
            continue
        if source.read_text(encoding="utf-8") != (folder / source.name).read_text(encoding="utf-8"):
            raise ValueError(f"Table differs from review: {source.name}")
        n_tables += 1
    print(f"{n_csv} CSVs and {n_tables} LaTeX tables match the review.")
    importer_check(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("data/processed/thesis_review"))
    parser.add_argument("--products", action="store_true", help="Check the HS 27 rows and Table 22")
    parser.add_argument("--previous", action="store_true", help="Check the V202501 comparison")
    args = parser.parse_args()
    verify(args.folder, products=args.products, previous=args.previous)
