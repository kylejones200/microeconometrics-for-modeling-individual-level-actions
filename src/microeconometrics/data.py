"""Datasets used in the article: small hand-typed samples and seeded simulations."""

import numpy as np
import pandas as pd

from microeconometrics.config import IVConfig, LogitConfig

# Column names shared by the datasets and the model formulas.
EDUCATION = "education"  # years of schooling
WAGES = "wages"  # dollars per hour
INCOME = "income"  # dollars (thousands in the panel and Tobit samples)
ENTITY = "entity"  # panel unit identifier
TIME = "time"  # panel period index
INSTRUMENT = "instrument"  # excluded instrument for education
PRICE = "price"  # index points
QUALITY = "quality"  # index points
PURCHASE = "purchase"  # 1 if bought, else 0

# Linear Regression section: five people, wages rise exactly 2.5 per year of education.
WAGE_SAMPLE = {
    EDUCATION: [10, 12, 14, 16, 18],
    WAGES: [20, 25, 30, 35, 40],
}

# Panel Data Methods section: three entities observed in two periods.
PANEL_SAMPLE = {
    ENTITY: ["A", "A", "B", "B", "C", "C"],
    TIME: [1, 2, 1, 2, 1, 2],
    INCOME: [50, 55, 60, 62, 45, 48],
    EDUCATION: [10, 11, 12, 13, 9, 10],
}

# Limited Dependent Variables section: two incomes censored at zero.
CENSORED_INCOME_SAMPLE = {
    INCOME: [0, 0, 10, 15, 20],
    EDUCATION: [8, 9, 10, 11, 12],
}


def build_wage_sample() -> pd.DataFrame:
    """Build the education and wages sample from the Linear Regression section.

    Returns:
        DataFrame with ``education`` and ``wages`` columns, five rows.
    """
    return pd.DataFrame(WAGE_SAMPLE)


def build_panel_sample() -> pd.DataFrame:
    """Build the entity-time panel from the Panel Data Methods section.

    Returns:
        DataFrame indexed by (``entity``, ``time``) with ``income`` and ``education``.
    """
    return pd.DataFrame(PANEL_SAMPLE).set_index([ENTITY, TIME])


def build_censored_income_sample() -> pd.DataFrame:
    """Build the left-censored income sample from the Limited Dependent Variables section.

    Returns:
        DataFrame with ``income`` and ``education`` columns, five rows.
    """
    return pd.DataFrame(CENSORED_INCOME_SAMPLE)


def simulate_iv_data(config: IVConfig | None = None) -> pd.DataFrame:
    """Simulate wages where unobserved ability drives both education and wages.

    The instrument shifts education but is independent of ability, so it identifies
    the causal return to education while OLS is biased upward.

    Args:
        config: Simulation settings; defaults to the article's values.

    Returns:
        DataFrame with ``education``, ``instrument`` and ``wages`` columns. Ability is
        not included because it is unobserved.
    """
    cfg = config or IVConfig()
    rng = np.random.default_rng(cfg.seed)
    # Draw order matches the article so the seeded numbers reproduce exactly.
    ability = rng.normal(0, 1, cfg.n_obs)
    instrument = rng.normal(0, 1, cfg.n_obs)
    education = (
        cfg.education_base_years
        + cfg.instrument_effect_years * instrument
        + cfg.ability_education_effect_years * ability
        + rng.normal(0, cfg.education_noise_sd_years, cfg.n_obs)
    )
    wages = (
        cfg.wage_intercept
        + cfg.true_return_per_year * education
        + cfg.ability_wage_effect * ability
        + rng.normal(0, cfg.wage_noise_sd, cfg.n_obs)
    )
    return pd.DataFrame({EDUCATION: education, INSTRUMENT: instrument, WAGES: wages})


def simulate_purchase_data(config: LogitConfig | None = None) -> pd.DataFrame:
    """Simulate buy/not-buy decisions from a random-utility model with logistic shocks.

    Args:
        config: Simulation settings; defaults to the article's values.

    Returns:
        DataFrame with ``price``, ``quality`` and binary ``purchase`` columns.
    """
    cfg = config or LogitConfig()
    rng = np.random.default_rng(cfg.seed)
    price = rng.uniform(cfg.price_low, cfg.price_high, cfg.n_obs)
    quality = rng.uniform(cfg.quality_low, cfg.quality_high, cfg.n_obs)
    utility = (
        cfg.utility_intercept
        + cfg.price_coef * price
        + cfg.quality_coef * quality
        + rng.logistic(0, cfg.logistic_scale, cfg.n_obs)
    )
    return pd.DataFrame({PRICE: price, QUALITY: quality, PURCHASE: (utility > 0).astype(int)})
