"""Tests for the command line entry point."""

import logging

from microeconometrics.cli import build_config, main, parse_args


def test_cli_logs_key_numbers(caplog):
    caplog.set_level(logging.INFO)
    main([])
    out = caplog.text
    # Lines the article's IV block prints with seed 0.
    assert "True return to education: 2.5" in out
    assert "OLS: 3.531   IV: 2.470" in out


def test_cli_overrides_reach_config():
    cfg = build_config(
        parse_args(["--iv-seed", "5", "--logit-n-obs", "50", "--tobit-maxiter", "9"])
    )
    assert cfg.iv.seed == 5
    assert cfg.logit.n_obs == 50
    assert cfg.tobit.maxiter == 9


def test_cli_summaries_log_every_model_table(caplog):
    caplog.set_level(logging.INFO)
    main(["--summaries"])
    out = caplog.text
    for title in (
        "OLS Regression Results",
        "PanelOLS Estimation Summary",
        "IV-2SLS Estimation Summary",
        "Logit Regression Results",
        "Tobit Results",
    ):
        assert title in out
