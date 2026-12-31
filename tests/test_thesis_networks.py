"""Independent checks on the voting score, graph construction and shuffle nulls."""

from itertools import permutations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (adjusted_mutual_info_score, cohen_kappa_score,
                             normalized_mutual_info_score)

from thesis.experiments.clusters import knn, paired_kappa, trade_intensity, vote_sims
from thesis.experiments.descriptives import adjusted_r2
from thesis.experiments.nmi_ari_appendix import (
    annual_scores, benchmark, shuffled_scores, shuffles,
)
from thesis.experiments.sensitivity import gravity_network, timing


def test_common_ballots_kappa_and_annual_margins_differ_with_absences():
    a = np.array([1., .5, 0, 1, 1, np.nan])
    b = np.array([1., 0, 0, 1, np.nan, 0])
    data = np.stack([a, b])
    agreement, annual, _ = vote_sims(data)
    paired = paired_kappa(data)
    assert agreement[0, 1] == .875
    common = np.isfinite(a + b)
    expected = cohen_kappa_score(a[common] * 2, b[common] * 2, weights="linear")
    assert paired[0, 1] == pytest.approx(expected)
    all_pairs = np.abs(a[np.isfinite(a), None] - b[None, np.isfinite(b)]).mean()
    assert annual[0, 1] == pytest.approx(1 - .125 / all_pairs)
    assert paired[0, 1] != pytest.approx(annual[0, 1])
    np.testing.assert_allclose(vote_sims(data[:, common])[1], paired_kappa(data[:, common]))


def test_identical_constant_voters_and_disjoint_ballots():
    data = np.array([[1., 1., np.nan], [1., 1., np.nan], [np.nan, np.nan, .5]])
    agreement, annual, _ = vote_sims(data)
    assert annual[0, 1] == 1  # paper's convention when the denominator is zero
    assert np.isnan(paired_kappa(data)).all()
    assert np.isnan(annual[0, 2]) and np.isnan(agreement[0, 2])


def test_union_of_neighbours_ties_missing_values_and_weight_shift():
    score = np.array([[0., .8, .8, np.nan], [.8, 0., .5, -.1],
                      [.8, .5, 0., .9], [np.nan, -.1, .9, 0.]])
    graph = knn(score, 1, include_ties=True)
    np.testing.assert_allclose(graph, graph.T)
    assert np.diag(graph).sum() == 0 and graph[0, 3] == 0
    assert graph[0, 2] == graph[1, 0] == pytest.approx(.9 + 1e-9)
    assert np.count_nonzero(graph) == 6
    with pytest.raises(ValueError):
        knn(score, 4)


def test_intensity_is_symmetric_and_invariant_to_the_currency_unit():
    f = np.array([[0, 2, 0], [3, 0, 7], [0, 0, 0]])
    r = trade_intensity(f)
    np.testing.assert_allclose(r, trade_intensity(1e-6 * f.T))
    assert r[0, 2] == -1
    assert r[0, 1] == pytest.approx(1 / 3)  # R = 5 / (5 * 12 / 24)


def test_gravity_similarity_compares_observed_and_fitted_trade_in_the_same_units():
    codes = np.array(list("ABCDEFGH"))
    i, j = np.where(~np.eye(len(codes), dtype=bool))
    rng = np.random.default_rng(18)
    gravity = pd.DataFrame(dict(e=codes[i], m=codes[j], distw_harmonic=rng.uniform(1, 1000, len(i)),
                                contig=rng.integers(2, size=len(i)), comlang_off=rng.integers(2, size=len(i))))
    # Make an error orthogonal to every regressor, so the fitted mean is
    # exactly one million dollars on every off-diagonal observation.
    design = np.column_stack([np.eye(len(codes))[i], np.eye(len(codes))[j],
                              np.log(gravity.distw_harmonic), gravity.contig, gravity.comlang_off])
    errors = rng.normal(size=len(i))
    errors -= design @ np.linalg.lstsq(design, errors, rcond=None)[0]
    flows = np.zeros((len(codes), len(codes)))
    flows[i, j] = (1 + errors / (2 * np.abs(errors).max())) * 1e6
    ratio = (flows + flows.T) / 2e6
    expected = (ratio - 1) / (ratio + 1)
    np.fill_diagonal(expected, 0)
    for scale in [1, 100]:
        actual = gravity_network(codes, flows * scale, gravity.set_index(["e", "m"]))
        np.testing.assert_allclose(actual, expected, atol=1e-7)


def test_shuffle_scores_match_sklearn_for_every_permutation():
    a = np.array([0, 0, 1, 1, 2])
    b = np.array([2, 0, 1, 0, 1])
    orders = np.array(list(permutations(range(len(a)))))
    nmi, ami = shuffled_scores(a, b, orders)
    expected = [adjusted_mutual_info_score(a, b[p]) for p in orders]
    np.testing.assert_allclose(ami, expected, atol=1e-12)
    expected = [normalized_mutual_info_score(a, b[p]) for p in orders]
    np.testing.assert_allclose(nmi, expected, atol=1e-12)


def test_restricted_shuffles_move_whole_histories_and_count_ties():
    regions = np.array(["a", "a", "a", "b", "b", "c"])
    years = [
        pd.DataFrame(dict(trade=[0, 1, 0, 1, 2, 2], vote=[1, 1, 2, 2, 2, 3])),
        pd.DataFrame(dict(trade=[2, 1, 3, 3, 1, 1], vote=[0, 4, 0, 4, 0, 2])),
    ]
    draws = shuffles(regions, 39, 42)
    null = []
    for p in draws:
        assert np.array_equal(regions[p], regions)
        null.append(np.mean([adjusted_mutual_info_score(t.trade, t.vote.iloc[p]) for t in years]))
    result = benchmark(years, range(6), regions, 39, 42)
    assert result["shuffled_ami"] == pytest.approx(np.mean(null))
    assert result["p"] == (1 + sum(v >= result["ami"] - 1e-12 for v in null)) / 40
    assert benchmark(years, range(6), np.arange(6), 19, 42)["p"] == 1


def test_adjacent_year_and_offset_comparisons_align_countries():
    prev = pd.DataFrame(dict(trade=[1, 1, 2, 2], vote=[1, 1, 2, 2]), index=list("ABCD"))
    new = pd.DataFrame(dict(trade=[2, 1, 1, 3], vote=[2, 1, 1, 3]), index=list("CBAE"))
    panels = {2012: prev, 2013: new}
    row = annual_scores(panels).iloc[1]
    assert row.vote_ami == pytest.approx(1) and row.trade_ami == pytest.approx(1)
    other = timing(panels, list("ABC")).query("offset != 0")
    np.testing.assert_allclose(other.ami, 1)
    assert other.n.eq(3).all()


def test_adjusted_r_squared_matches_an_indicator_regression():
    y = np.array([1, 3, 4, 5, 8, 9.])
    z = np.array([1, 1, 1, 2, 2, 2])
    x = pd.get_dummies(z, dtype=float).to_numpy()
    residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    assert adjusted_r2(y, z) == pytest.approx(1 - (residual @ residual / 4) / y.var(ddof=1))
