"""Tests for the command line entry point."""

import logging

from microeconometrics.cli import build_config, main, parse_args


def test_cli_logs_key_numbers(caplog, tmp_path):
    caplog.set_level(logging.INFO)
    main(["--output-log", str(tmp_path / "output.log")])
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


def test_cli_summaries_log_every_model_table(caplog, tmp_path):
    caplog.set_level(logging.INFO)
    main(["--summaries", "--output-log", str(tmp_path / "output.log")])
    out = caplog.text
    for title in (
        "OLS Regression Results",
        "PanelOLS Estimation Summary",
        "IV-2SLS Estimation Summary",
        "Logit Regression Results",
        "Tobit Results",
    ):
        assert title in out


def test_cli_writes_reported_lines_to_output_log(caplog, tmp_path):
    caplog.set_level(logging.INFO)
    output_log = tmp_path / "logs" / "output.log"
    main(["--output-log", str(output_log)])
    text = output_log.read_text(encoding="utf-8")
    assert "Instrumental variables (simulated)" in text
    assert "True return to education: 2.5" in text
    assert "OLS: 3.531   IV: 2.470" in text
    assert text == "".join(f"{record.getMessage()}\n" for record in caplog.records)
