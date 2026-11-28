"""Parity: the article's published code fences and the package give the same numbers."""

import contextlib
import io
import re
from pathlib import Path

import numpy as np
import pytest

from microeconometrics.cli import run_analysis
from microeconometrics.config import AnalysisConfig

ARTICLE = Path(__file__).resolve().parents[1] / "article.md"


@pytest.fixture(scope="module")
def article_namespace() -> dict:
    """Execute every python fence of article.md in one namespace, as a reader would."""
    blocks = re.findall(r"```python\n(.*?)```", ARTICLE.read_text(encoding="utf-8"), re.S)
    namespace: dict = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for block in blocks:
            exec(block, namespace)  # noqa: S102 - trusted, repo-local article code
            # Each section rebinds generic names (model, res, df); keep what we compare.
            if "IV2SLS" in block:
                namespace["iv_res"] = namespace["res"]
                namespace["iv_ols"] = namespace["ols"]
            if "Logit(" in block:
                namespace["logit_model"] = namespace["model"]
    return namespace


@pytest.fixture(scope="module")
def package_numbers() -> dict[str, float]:
    with contextlib.redirect_stdout(io.StringIO()):
        return run_analysis(AnalysisConfig())


def test_article_has_five_code_fences():
    assert len(re.findall(r"```python\n", ARTICLE.read_text(encoding="utf-8"))) == 5


def test_iv_parity(article_namespace, package_numbers):
    assert package_numbers["iv_2sls_education"] == pytest.approx(
        article_namespace["iv_res"].params["education"], rel=1e-10
    )
    assert package_numbers["iv_ols_education"] == pytest.approx(
        article_namespace["iv_ols"].params["education"], rel=1e-10
    )


def test_logit_parity(article_namespace, package_numbers):
    params = article_namespace["logit_model"].params
    assert package_numbers["logit_price"] == pytest.approx(params["price"], rel=1e-8)
    assert package_numbers["logit_quality"] == pytest.approx(params["quality"], rel=1e-8)


def test_tobit_parity(article_namespace, package_numbers):
    params = article_namespace["model"].params  # last fence rebinds model to the Tobit fit
    assert package_numbers["tobit_education"] == pytest.approx(np.asarray(params)[1], rel=1e-6)
    assert package_numbers["tobit_log_sigma"] == pytest.approx(np.asarray(params)[-1], rel=1e-6)
