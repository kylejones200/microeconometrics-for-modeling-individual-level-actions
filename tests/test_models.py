"""Tests for the estimators: known values from the article's printed results."""

from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from microeconometrics.config import IVConfig
from microeconometrics.data import (
    build_censored_income_sample,
    build_panel_sample,
    build_wage_sample,
    simulate_iv_data,
    simulate_purchase_data,
)
from microeconometrics.models import (
    Tobit,
    compare_ols_and_iv,
    fit_censored_income_tobit,
    fit_panel_fixed_effects,
    fit_purchase_logit,
    fit_wage_ols,
)


def test_wage_ols_recovers_exact_line():
    # wages = -5 + 2.5 * education holds exactly in the article's sample.
    res = fit_wage_ols(build_wage_sample())
    assert res.params["const"] == pytest.approx(-5.0)
    assert res.params["education"] == pytest.approx(2.5)


def test_panel_fixed_effects_matches_article_output():
    res = fit_panel_fixed_effects(build_panel_sample())
    # Article's PanelOLS table: education 3.3333, std. err. 0.8819.
    assert res.params["education"] == pytest.approx(10 / 3, abs=1e-4)
    assert res.std_errors["education"] == pytest.approx(0.8819, abs=1e-4)


def test_iv_removes_ability_bias_and_ols_does_not():
    est = compare_ols_and_iv(simulate_iv_data())
    # Values printed by the article's code with seed 0: OLS 3.531, IV 2.470, truth 2.5.
    assert est["ols"] == pytest.approx(3.531, abs=1e-3)
    assert est["iv"] == pytest.approx(2.470, abs=1e-3)
    assert abs(est["iv"] - 2.5) < abs(est["ols"] - 2.5)


def test_iv_tracks_the_simulated_true_return():
    cfg = replace(IVConfig(), true_return_per_year=1.0, n_obs=5000, seed=3)
    est = compare_ols_and_iv(simulate_iv_data(cfg))
    assert est["iv"] == pytest.approx(1.0, abs=0.15)


def test_purchase_logit_matches_article_run():
    res = fit_purchase_logit(simulate_purchase_data())
    # Coefficients printed by the article's code with seed 1.
    np.testing.assert_allclose(
        res.params[["const", "price", "quality"]], [1.8511, -1.3016, 0.6242], atol=1e-4
    )
    assert res.mle_retvals["converged"]


def test_tobit_matches_article_run():
    res = fit_censored_income_tobit(build_censored_income_sample())
    # Article's Tobit table: const -61.0387, education 6.8564, log-likelihood -6.7949.
    assert np.asarray(res.params)[0] == pytest.approx(-61.0387, abs=1e-3)
    assert np.asarray(res.params)[1] == pytest.approx(6.8564, abs=1e-3)
    assert res.llf == pytest.approx(-6.7949, abs=1e-4)
    # log_sigma 0.5641 printed by the article's code, i.e. sigma = 1.7579.
    assert np.exp(np.asarray(res.params)[-1]) == pytest.approx(1.7579, abs=1e-3)


def test_tobit_loglike_matches_hand_computation():
    y = np.array([0.0, 2.0])
    X = np.array([[1.0, 0.0], [1.0, 1.0]])
    params = np.array([0.5, 1.0, np.log(2.0)])  # beta = (0.5, 1.0), sigma = 2
    expected = stats.norm.logcdf((0.0 - 0.5) / 2.0) + stats.norm.logpdf(2.0, loc=1.5, scale=2.0)
    assert Tobit(y, X).loglike(params) == pytest.approx(expected)
    # Raising the censoring point to 3 censors the second observation as well.
    expected_c3 = stats.norm.logcdf((3.0 - 0.5) / 2.0) + stats.norm.logcdf((3.0 - 1.5) / 2.0)
    assert Tobit(y, X, censoring_point=3.0).loglike(params) == pytest.approx(expected_c3)
