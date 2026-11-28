"""Estimators from the article: OLS, panel fixed effects, IV-2SLS, Logit and Tobit."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS
from linearmodels.iv.results import IVResults
from linearmodels.panel import PanelOLS
from linearmodels.panel.results import PanelEffectsResults
from scipy import stats
from statsmodels.base.model import GenericLikelihoodModel, GenericLikelihoodModelResults
from statsmodels.discrete.discrete_model import BinaryResultsWrapper, Logit
from statsmodels.regression.linear_model import RegressionResultsWrapper

from microeconometrics.config import TobitConfig
from microeconometrics.data import (
    EDUCATION,
    INCOME,
    INSTRUMENT,
    PRICE,
    PURCHASE,
    QUALITY,
    WAGES,
)

# Name of the Tobit's extra parameter: the log of the latent error standard deviation.
LOG_SIGMA = "log_sigma"


def fit_wage_ols(df: pd.DataFrame) -> RegressionResultsWrapper:
    """Regress wages on education with an intercept (Linear Regression section).

    Args:
        df: Data with ``education`` and ``wages`` columns.

    Returns:
        Fitted ``statsmodels`` OLS results.
    """
    # statsmodels does not add an intercept on its own.
    X = sm.add_constant(df[EDUCATION])
    return sm.OLS(df[WAGES], X).fit()


def fit_panel_fixed_effects(df: pd.DataFrame) -> PanelEffectsResults:
    """Fit income on education with entity fixed effects (Panel Data Methods section).

    Args:
        df: Panel indexed by (entity, time) with ``income`` and ``education`` columns.

    Returns:
        Fitted ``linearmodels`` PanelOLS results.
    """
    formula = f"{INCOME} ~ {EDUCATION} + EntityEffects"
    return PanelOLS.from_formula(formula, data=df).fit()


def fit_iv_2sls(df: pd.DataFrame) -> IVResults:
    """Estimate the return to education by two-stage least squares.

    Args:
        df: Data with ``wages``, ``education`` and ``instrument`` columns.

    Returns:
        Fitted ``linearmodels`` IV2SLS results; education is instrumented by ``instrument``.
    """
    formula = f"{WAGES} ~ 1 + [{EDUCATION} ~ {INSTRUMENT}]"
    return IV2SLS.from_formula(formula, data=df).fit()


def compare_ols_and_iv(df: pd.DataFrame) -> dict[str, float]:
    """Estimate the return to education by OLS and by IV on the same data.

    Args:
        df: Data with ``wages``, ``education`` and ``instrument`` columns.

    Returns:
        Mapping with ``ols`` and ``iv`` education coefficients (dollars per hour per year).
    """
    ols = fit_wage_ols(df)
    iv = fit_iv_2sls(df)
    return {"ols": float(ols.params[EDUCATION]), "iv": float(iv.params[EDUCATION])}


def fit_purchase_logit(df: pd.DataFrame) -> BinaryResultsWrapper:
    """Fit a Logit of purchase on price and quality (Discrete Choice Models section).

    Args:
        df: Data with ``price``, ``quality`` and binary ``purchase`` columns.

    Returns:
        Fitted ``statsmodels`` Logit results.
    """
    X = sm.add_constant(df[[PRICE, QUALITY]])
    return Logit(df[PURCHASE], X).fit(disp=0)


class Tobit(GenericLikelihoodModel):
    """Tobit model for an outcome left-censored at ``censoring_point``.

    Parameters are the regression coefficients followed by ``log_sigma``; estimating the
    log keeps the error standard deviation positive without a constrained optimizer.
    """

    def __init__(self, endog, exog, censoring_point: float = TobitConfig.censoring_point, **kwds):
        """Create the model.

        Args:
            endog: Observed outcome.
            exog: Regressors, including a constant column if wanted.
            censoring_point: Outcomes at or below this value are censored.
            **kwds: Passed to ``GenericLikelihoodModel``.
        """
        super().__init__(endog, exog, extra_params_names=[LOG_SIGMA], **kwds)
        self.censoring_point = censoring_point

    def loglike(self, params: np.ndarray) -> float:
        """Return the Tobit log-likelihood.

        Args:
            params: Coefficients followed by ``log_sigma``.

        Returns:
            Sum over observations of the censored-normal log-density.
        """
        beta = params[:-1]
        sigma = np.exp(params[-1])
        xb = self.exog @ beta
        censored = self.endog <= self.censoring_point
        ll = np.where(
            censored,
            stats.norm.logcdf((self.censoring_point - xb) / sigma),
            stats.norm.logpdf(self.endog, loc=xb, scale=sigma),
        )
        return ll.sum()

    def fit(
        self,
        start_params=None,
        maxiter: int = TobitConfig.maxiter,
        sigma_floor: float = TobitConfig.sigma_floor,
        **kwds,
    ) -> GenericLikelihoodModelResults:
        """Maximise the likelihood, starting from OLS when no start values are given.

        Args:
            start_params: Initial coefficients and ``log_sigma``; OLS-based if None.
            maxiter: Maximum optimizer iterations.
            sigma_floor: Added to the OLS residual standard deviation so its log is finite.
            **kwds: Passed to ``GenericLikelihoodModel.fit`` (e.g. ``method``, ``disp``).

        Returns:
            Fitted likelihood-model results.
        """
        if start_params is None:
            ols = sm.OLS(self.endog, self.exog).fit()
            start_params = np.append(ols.params, np.log(ols.resid.std() + sigma_floor))
        return super().fit(start_params=start_params, maxiter=maxiter, **kwds)


def fit_censored_income_tobit(
    df: pd.DataFrame, config: TobitConfig | None = None
) -> GenericLikelihoodModelResults:
    """Fit income on education by Tobit (Limited Dependent Variables section).

    A derivative-free warm-up finds the basin, then a gradient method refines it and
    produces the Hessian-based standard errors, as in the article.

    Args:
        df: Data with ``income`` and ``education`` columns.
        config: Estimation settings; defaults to the article's values.

    Returns:
        Fitted Tobit results from the refinement stage.
    """
    cfg = config or TobitConfig()
    X = sm.add_constant(df[EDUCATION])
    y = df[INCOME]

    def build_model() -> Tobit:
        return Tobit(y, X, censoring_point=cfg.censoring_point)

    warmup = build_model().fit(
        method=cfg.warmup_method, maxiter=cfg.maxiter, sigma_floor=cfg.sigma_floor, disp=0
    )
    return build_model().fit(
        start_params=warmup.params, method=cfg.refine_method, maxiter=cfg.maxiter, disp=0
    )
