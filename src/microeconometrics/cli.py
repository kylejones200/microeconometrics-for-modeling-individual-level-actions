"""Command line entry point: run every example in the article and log its key numbers."""

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace

from microeconometrics.config import AnalysisConfig
from microeconometrics.data import (
    EDUCATION,
    PRICE,
    QUALITY,
    build_censored_income_sample,
    build_panel_sample,
    build_wage_sample,
    simulate_iv_data,
    simulate_purchase_data,
)
from microeconometrics.models import (
    LOG_SIGMA,
    compare_ols_and_iv,
    fit_censored_income_tobit,
    fit_iv_2sls,
    fit_panel_fixed_effects,
    fit_purchase_logit,
    fit_wage_ols,
)

CONSTANT = "const"  # name statsmodels gives the intercept column
ESTIMATE_DECIMALS = 4  # decimals shown for coefficients, as in the statsmodels summary tables
IV_DECIMALS = 3  # decimals in the article's "OLS: ...   IV: ..." line

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line options; every default is the article's value.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when None.

    Returns:
        Parsed options.
    """
    defaults = AnalysisConfig()
    parser = argparse.ArgumentParser(prog="microeconometrics", description=__doc__)
    parser.add_argument("--iv-seed", type=int, default=defaults.iv.seed)
    parser.add_argument("--iv-n-obs", type=int, default=defaults.iv.n_obs)
    parser.add_argument(
        "--true-return",
        type=float,
        default=defaults.iv.true_return_per_year,
        help="Simulated causal return to a year of education, dollars per hour.",
    )
    parser.add_argument("--logit-seed", type=int, default=defaults.logit.seed)
    parser.add_argument("--logit-n-obs", type=int, default=defaults.logit.n_obs)
    parser.add_argument(
        "--censoring-point",
        type=float,
        default=defaults.tobit.censoring_point,
        help="Tobit left-censoring threshold for income.",
    )
    parser.add_argument("--tobit-maxiter", type=int, default=defaults.tobit.maxiter)
    parser.add_argument(
        "--summaries", action="store_true", help="Also print each model's full summary table."
    )
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> AnalysisConfig:
    """Turn parsed options into an ``AnalysisConfig``.

    Args:
        args: Output of ``parse_args``.

    Returns:
        Configuration with command line overrides applied.
    """
    defaults = AnalysisConfig()
    return AnalysisConfig(
        iv=replace(
            defaults.iv,
            seed=args.iv_seed,
            n_obs=args.iv_n_obs,
            true_return_per_year=args.true_return,
        ),
        logit=replace(defaults.logit, seed=args.logit_seed, n_obs=args.logit_n_obs),
        tobit=replace(
            defaults.tobit, censoring_point=args.censoring_point, maxiter=args.tobit_maxiter
        ),
    )


def format_estimates(estimates: dict[str, float], decimals: int) -> str:
    """Format named estimates on one indented line, e.g. ``  OLS: 3.531   IV: 2.470``.

    Args:
        estimates: Parameter name to estimate.
        decimals: Digits after the decimal point.

    Returns:
        The formatted line.
    """
    return "  " + "   ".join(f"{name}: {value:.{decimals}f}" for name, value in estimates.items())


def run_analysis(config: AnalysisConfig, show_summaries: bool = False) -> dict[str, float]:
    """Fit every model in the article and log the headline numbers.

    Args:
        config: Settings for the simulated examples.
        show_summaries: Log each model's full summary table as the article does.

    Returns:
        Key estimates keyed by ``<section>_<parameter>``.
    """
    ols = fit_wage_ols(build_wage_sample())
    panel = fit_panel_fixed_effects(build_panel_sample())
    iv_df = simulate_iv_data(config.iv)
    iv = fit_iv_2sls(iv_df)
    ols_vs_iv = compare_ols_and_iv(iv_df)
    logit = fit_purchase_logit(simulate_purchase_data(config.logit))
    tobit = fit_censored_income_tobit(build_censored_income_sample(), config.tobit)

    if show_summaries:
        for result in (ols, panel, iv, logit, tobit):
            # statsmodels exposes summary() as a method, linearmodels as a property.
            summary = result.summary
            logger.info("%s", summary() if callable(summary) else summary)
            logger.info("")

    # GenericLikelihoodModel results hold params as a bare array; label them by name.
    tobit_params = dict(zip(tobit.model.exog_names, tobit.params, strict=True))
    numbers = {
        "ols_const": float(ols.params[CONSTANT]),
        "ols_education": float(ols.params[EDUCATION]),
        "panel_fe_education": float(panel.params[EDUCATION]),
        "iv_true_return": config.iv.true_return_per_year,
        "iv_ols_education": ols_vs_iv["ols"],
        "iv_2sls_education": ols_vs_iv["iv"],
        "logit_const": float(logit.params[CONSTANT]),
        "logit_price": float(logit.params[PRICE]),
        "logit_quality": float(logit.params[QUALITY]),
        "tobit_const": float(tobit_params[CONSTANT]),
        "tobit_education": float(tobit_params[EDUCATION]),
        "tobit_log_sigma": float(tobit_params[LOG_SIGMA]),
    }
    e, d = ESTIMATE_DECIMALS, IV_DECIMALS
    logger.info("Linear regression (wages on education)")
    logger.info(
        "%s",
        format_estimates({CONSTANT: numbers["ols_const"], EDUCATION: numbers["ols_education"]}, e),
    )
    logger.info("Panel fixed effects (income on education)")
    logger.info("%s", format_estimates({EDUCATION: numbers["panel_fe_education"]}, e))
    logger.info("Instrumental variables (simulated)")
    logger.info("  True return to education: %s", numbers["iv_true_return"])
    logger.info(
        "%s",
        format_estimates(
            {"OLS": numbers["iv_ols_education"], "IV": numbers["iv_2sls_education"]}, d
        ),
    )
    logger.info("Logit (purchase on price and quality, simulated)")
    logit_line = {
        CONSTANT: numbers["logit_const"],
        PRICE: numbers["logit_price"],
        QUALITY: numbers["logit_quality"],
    }
    logger.info("%s", format_estimates(logit_line, e))
    logger.info("Tobit (income left-censored, on education)")
    tobit_line = {
        CONSTANT: numbers["tobit_const"],
        EDUCATION: numbers["tobit_education"],
        LOG_SIGMA: numbers["tobit_log_sigma"],
    }
    logger.info("%s", format_estimates(tobit_line, e))
    return numbers


def main(argv: Sequence[str] | None = None) -> None:
    """Run the article's examples from the command line.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when None.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    args = parse_args(argv)
    run_analysis(build_config(args), show_summaries=args.summaries)


if __name__ == "__main__":
    main()
