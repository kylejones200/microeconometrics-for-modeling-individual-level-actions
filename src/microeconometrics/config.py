"""Run settings for the article's simulated examples.

Every default is the value used in the article's code, so ``python -m microeconometrics``
reproduces the article. Units: wages in dollars per hour, education in years, price and
quality in index points, utility in logit units.
"""

from dataclasses import dataclass, field
from pathlib import Path

# Repository layout: this file is src/microeconometrics/config.py, so the root is two up.
REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_LOG = REPO_ROOT / "output.log"  # copy of every reported line, rewritten each run


@dataclass(frozen=True)
class IVConfig:
    """Simulation and estimation settings for the instrumental-variables example.

    Attributes:
        seed: Seed for ``numpy.random.default_rng``.
        n_obs: Number of simulated individuals.
        education_base_years: Mean years of education when instrument and ability are zero.
        instrument_effect_years: Years of education added per unit of the instrument.
        ability_education_effect_years: Years of education added per unit of unobserved ability.
        education_noise_sd_years: Standard deviation of idiosyncratic education noise, in years.
        wage_intercept: Wage (dollars per hour) at zero education and zero ability.
        true_return_per_year: Causal wage gain (dollars per hour) per year of education.
        ability_wage_effect: Wage gain (dollars per hour) per unit of unobserved ability.
        wage_noise_sd: Standard deviation of wage noise, in dollars per hour.
    """

    seed: int = 0
    n_obs: int = 2000
    education_base_years: float = 12.0
    instrument_effect_years: float = 1.0
    ability_education_effect_years: float = 1.0
    education_noise_sd_years: float = 1.0
    wage_intercept: float = 5.0
    true_return_per_year: float = 2.5
    ability_wage_effect: float = 3.0
    wage_noise_sd: float = 2.0


@dataclass(frozen=True)
class LogitConfig:
    """Simulation settings for the purchase (Logit) example.

    Attributes:
        seed: Seed for ``numpy.random.default_rng``.
        n_obs: Number of simulated purchase decisions.
        price_low: Lower bound of the uniform price draw, in index points.
        price_high: Upper bound of the uniform price draw, in index points.
        quality_low: Lower bound of the uniform quality draw, in index points.
        quality_high: Upper bound of the uniform quality draw, in index points.
        utility_intercept: Baseline utility of buying, in logit units.
        price_coef: Utility change per index point of price, in logit units.
        quality_coef: Utility change per index point of quality, in logit units.
        logistic_scale: Scale of the logistic utility shock (1 gives a standard Logit).
    """

    seed: int = 1
    n_obs: int = 500
    price_low: float = 1.0
    price_high: float = 5.0
    quality_low: float = 1.0
    quality_high: float = 5.0
    utility_intercept: float = 1.0
    price_coef: float = -1.2
    quality_coef: float = 0.8
    logistic_scale: float = 1.0


@dataclass(frozen=True)
class TobitConfig:
    """Estimation settings for the Tobit maximum-likelihood example.

    Attributes:
        censoring_point: Left-censoring threshold of the outcome (income, in dollars);
            observations at or below it are treated as censored.
        maxiter: Maximum optimizer iterations for each fitting stage.
        sigma_floor: Small positive amount added to the OLS residual standard deviation
            before taking its log for the starting value, so the log is finite.
        warmup_method: ``statsmodels`` optimizer for the first, derivative-free stage.
        refine_method: ``statsmodels`` optimizer for the second stage, started from the first.
    """

    censoring_point: float = 0.0
    maxiter: int = 10000
    sigma_floor: float = 1e-3
    warmup_method: str = "nm"
    refine_method: str = "bfgs"


@dataclass(frozen=True)
class AnalysisConfig:
    """All settings for one end-to-end run of the article's examples.

    Attributes:
        iv: Instrumental-variables simulation settings.
        logit: Logit simulation settings.
        tobit: Tobit estimation settings.
    """

    iv: IVConfig = field(default_factory=IVConfig)
    logit: LogitConfig = field(default_factory=LogitConfig)
    tobit: TobitConfig = field(default_factory=TobitConfig)
