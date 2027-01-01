"""Small examples that check the estimands independently of the large source files."""

import io

import numpy as np
import pandas as pd
import pytest

from src.regressions.thesis.event import design, zero_flows
from src.regressions.thesis.hs27 import aggregate
from src.regressions.thesis.mrqap import partial_test
from src.regressions.thesis.ppml_errors import dyad_covariance, estimate, identifiers, informative_rows
from src.regressions.thesis.prep import calendar_agreement, features, primary
from src.regressions.thesis.tables import holm, number


def test_hs27_aggregation_keeps_directions_and_uses_dollars():
    f = io.StringIO("t,i,j,k,v\n2024,1,2,270900,1.001\n2024,1,2,027000,2\n"
                    "2024,2,1,271600,3.1\n2024,1,1,270900,100\n")
    data = aggregate(f, {1: "ONE", 2: "TWO"}, 2024, chunksize=1)
    assert data.exports_usd.tolist() == [3001, 3100]
    assert data.hs27_usd.tolist() == [1001, 3100]


def test_session_lags_do_not_require_trade_in_the_previous_year():
    ballots = pd.DataFrame(dict(calendar_year=2021, iso3=["A", "B"] * 3, undl_id=[1, 1, 2, 2, 3, 3],
                                ms_vote=["Y", "A", "Y", "N", "N", "X"]))
    agreement = calendar_agreement(ballots)
    assert agreement.loc[("A", "B", 2021)] == .25  # 1/2, 0, then missing
    panel = pd.DataFrame(dict(e=["B"], m=["A"], year=[2022]))
    points = pd.DataFrame(dict(iso3=["A", "B", "A", "B"], year=[2021, 2021, 2020, 2020],
                               ideal_point_fp=[-.5, .25, -.5, 1.5]))
    record = features(panel, points, agreement, agreement).iloc[0]
    assert record.A1 == record.calendar1 == .25
    assert record.D1 == .75 and record.D2 == 2 and np.isnan(record.D0)


def test_primary_exclusions_and_event_periods():
    d = pd.DataFrame(dict(e=["CIV", "A", "SCG", "A"], m=["A", "CIV", "B", "SRB"],
                          year=[2023, 2024, 2004, 2023]))
    assert primary(d).index.tolist() == [0]
    years = pd.DataFrame(dict(year=[2016, 2017, 2018, 2019], Dbar=2., D1=.5, ld=5., e="A", m="B"))
    trend, _ = design(years, "trend")
    np.testing.assert_array_equal(trend.tpost, [0, 0, 2, 4])
    jump, _ = design(years, "break")
    np.testing.assert_array_equal(jump.Bp, [0, 0, 2, 2])
    np.testing.assert_array_equal(jump.tpost, [0, 0, 0, 2])
    joint, terms = design(years, "joint")
    assert terms == ["Bp", "D1"]
    np.testing.assert_array_equal(joint.Bp, [0, 0, 2, 2])
    annual, terms = design(years, "years", distance_controls=True)
    assert "B2017" not in terms and "g2017" not in terms and "g2018" in terms
    np.testing.assert_array_equal(annual.g2018, [0, 0, 5, 0])


def test_zero_flows_require_active_exporter_and_importer():
    data = pd.DataFrame(dict(e=list("AACC"), m=list("BCBB"), year=[2018, 2019, 2019, 2020],
                             Dbar=1., v=7.))
    filled = zero_flows(data)
    assert filled[filled.v == 0][["e", "m", "year"]].values.tolist() == [["A", "B", 2019]]


def test_shared_country_covariance_equals_explicit_row_pairs():
    # A:B occurs twice, B:A reverses it, C:D is disjoint, and B:C connects both.
    e, m = list("AABCB"), list("BBADC")
    scores = np.array([[1, 2], [-2, 0], [4, -1], [2, 1], [-1, 3]])
    bread = np.array([[1, .2], [.2, .6]])
    shared, paired, g = dyad_covariance(scores, bread, e, m)
    endpoints = [set(pair) for pair in zip(e, m)]
    for cov, rule, scale in [(shared, lambda a, b: bool(a & b), 4 / 3),
                             (paired, lambda a, b: a == b, 1)]:
        mask = np.array([[rule(a, b) for b in endpoints] for a in endpoints])
        np.testing.assert_allclose(cov, scale * bread @ scores.T @ mask @ scores @ bread.T)
    assert g == 4


@pytest.mark.parametrize("country_shock", [True, False])
def test_absorbed_ppml_and_country_errors_match_full_dummy_model(country_shock):
    # Construct positive flows whose score is exactly zero at a known coefficient.
    # Full dummy columns and a row-by-row dependence matrix are feasible here.
    rng = np.random.default_rng(16)
    countries = list("ABCDEF")
    panel = pd.MultiIndex.from_product([countries, countries, range(2016, 2020)],
                                       names=["e", "m", "year"]).to_frame(index=False)
    d = identifiers(panel[panel.e != panel.m].copy())
    d["x"] = rng.normal(size=len(d))
    effects = ["ey", "my", "pair"]
    dummy = pd.get_dummies(d[effects], dtype=float).to_numpy()
    design = np.column_stack([d.x, dummy])
    mean = np.exp(.24 * d.x.to_numpy() + dummy @ rng.normal(0, .1, dummy.shape[1]))
    noise = rng.normal(0, .015, len(d))
    if country_shock:
        noise += .04 * d.x.to_numpy() * np.where(d.e.isin(["A", "B", "C"]), 1, -1)
    residual = noise - design @ np.linalg.lstsq(design, noise, rcond=None)[0]
    d["v"] = mean + residual
    assert d.v.min() > 0

    # The dummy columns are redundant, but the slope is identified.
    bread = np.linalg.pinv(design.T @ (mean[:, None] * design))
    influence = residual * (design @ bread[:, 0])
    endpoints = [set(pair) for pair in zip(d.e, d.m)]
    share = np.array([[bool(a & b) for b in endpoints] for a in endpoints])
    variance = (influence @ share @ influence) * 6 / 5
    if not country_shock:
        # With just six countries the dyadic estimate can be negative.
        # The implementation should stop instead of reporting an invalid error.
        assert variance < 0
        with pytest.raises(ValueError, match="Invalid shared-country variance"):
            estimate(d, ["x"], effects)
        return
    assert variance > 0
    result, _ = estimate(d, ["x"], effects)
    assert result.loc["x", "b"] == pytest.approx(.24, abs=1e-7)
    assert result.loc["x", "se_dyad"] == pytest.approx(np.sqrt(variance), rel=1e-6)


def test_recursive_singleton_and_zero_removal():
    data = pd.DataFrame(dict(pair=list("AABBCCDD"), time=[1, 2, 1, 2, 2, 3, 3, 3],
                             v=[1, 2, 3, 4, 5, 6, 0, 0]))
    kept = informative_rows(data, ["pair", "time"])
    assert kept.pair.tolist() == list("AABB")


def test_qap_holds_the_observed_flow_mask_fixed_and_reprojects():
    rng = np.random.default_rng(129)
    countries = np.array(list("ABCDEFG"))
    i, j = np.where(~np.eye(len(countries), dtype=bool))
    x, z, y = rng.normal(size=(3, len(i)))
    missing = (i == 0) & (j == 1)
    x[missing] = np.nan
    y[(i + 2 * j) % 5 == 0] = np.nan
    frame = pd.DataFrame(dict(e=countries[i], m=countries[j], x=x, z=z, W=y, v=np.isfinite(y)))
    result = partial_test(frame, "x", ["z"], draws=99, seed=77)
    assert result["fixed"] == "A B"
    observed = np.isfinite(x) & np.isfinite(y)
    assert result["n"] == observed.sum()
    # Independent least squares implementation with the same random draws.
    def residual(values, controls):
        q = np.column_stack([np.ones(len(controls)), controls])
        return values - q @ np.linalg.lstsq(q, values, rcond=None)[0]

    ry = residual(y[observed], z[observed])
    r = np.corrcoef(ry, residual(x[observed], z[observed]))[0, 1]
    assert result["r"] == pytest.approx(r)
    grid = np.full((7, 7), np.nan)
    grid[i[~missing], j[~missing]] = residual(x[~missing], z[~missing])
    rng = np.random.default_rng(77)
    hits = 0
    for _ in range(99):
        p = np.r_[0, 1, rng.permutation(np.arange(2, 7))]
        v = grid[p[i[observed]], p[j[observed]]]
        assert np.isfinite(v).all()
        hits += abs(np.corrcoef(ry, residual(v, z[observed]))[0, 1]) >= abs(r) - 1e-12
    assert result["p"] == (1 + hits) / 100
    with pytest.raises(ValueError, match="complete"):
        partial_test(frame.iloc[1:], "x", ["z"], 1, 77)


def test_print_rounding_does_not_change_small_positive_correlations():
    assert number(.0004) == number(-.0004) == "0.000"
    assert number(-.0009) == "-0.001"


def test_holm_preserves_order_and_enforces_monotonicity_with_ties():
    p = pd.Series([.02, .2, .01, .02, 1], index=list("ceabd"))
    np.testing.assert_allclose(holm(p), [.08, .4, .05, .08, 1])
