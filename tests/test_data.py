"""Tests for the article's datasets and simulators."""

from dataclasses import replace

import numpy as np

from microeconometrics.config import IVConfig, LogitConfig
from microeconometrics.data import (
    build_censored_income_sample,
    build_panel_sample,
    build_wage_sample,
    simulate_iv_data,
    simulate_purchase_data,
)


def test_hand_typed_samples_have_article_shapes():
    assert build_wage_sample().shape == (5, 2)
    panel = build_panel_sample()
    assert panel.shape == (6, 2)
    assert panel.index.names == ["entity", "time"]
    censored = build_censored_income_sample()
    assert (censored["income"] <= 0).sum() == 2  # two censored rows in the article's data


def test_simulate_iv_data_is_seeded_and_sized():
    a = simulate_iv_data()
    b = simulate_iv_data()
    assert a.shape == (2000, 3)
    assert list(a.columns) == ["education", "instrument", "wages"]
    np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())
    other = simulate_iv_data(replace(IVConfig(), seed=7, n_obs=50))
    assert len(other) == 50


def test_simulate_iv_instrument_is_relevant():
    df = simulate_iv_data()
    # The instrument shifts education by 1 year per unit, so the correlation is clearly positive.
    assert df["instrument"].corr(df["education"]) > 0.3


def test_simulate_purchase_data_ranges_and_binary_outcome():
    df = simulate_purchase_data()
    assert df.shape == (500, 3)
    assert df["price"].between(1, 5).all()
    assert df["quality"].between(1, 5).all()
    assert set(df["purchase"].unique()) <= {0, 1}
    small = simulate_purchase_data(replace(LogitConfig(), n_obs=20))
    assert len(small) == 20
