"""Tests for Person 4 (src/dashboard_and_plots.py): figure generation and live DP queries."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dashboard_and_plots import (  # noqa: E402
    FIGURES,
    LIVE_QUERY_IDS,
    generate_all_figures,
    live_query_draws,
    load_results,
    main,
)
from dp_queries import PUBLIC_BOUNDS, generate_synthetic_framingham  # noqa: E402

RESULTS_DIR = PROJECT_ROOT / "results"


@pytest.fixture(scope="module")
def results():
    return load_results(RESULTS_DIR)


@pytest.fixture(scope="module")
def sample_df():
    return generate_synthetic_framingham(n_records=3658, seed=42)


def test_load_results_has_all_team_outputs(results):
    assert set(results) == {"baseline", "dp_stats", "dp_ml"}
    assert results["baseline"]["metadata"]["clean_rows"] == results["dp_stats"]["metadata"]["n_records"]


def test_load_results_names_owner_of_missing_file(tmp_path):
    shutil.copy(RESULTS_DIR / "baseline.json", tmp_path)
    shutil.copy(RESULTS_DIR / "dp_ml.json", tmp_path)
    with pytest.raises(FileNotFoundError, match="Person 2"):
        load_results(tmp_path)


def test_generate_all_figures_writes_every_figure(results, tmp_path):
    written = generate_all_figures(results, tmp_path, formats=("png",))
    assert sorted(p.name for p in written) == sorted(f"{name}.png" for name, _, _ in FIGURES)
    assert all(p.stat().st_size > 10_000 for p in written)


def test_cli_writes_png_and_pdf(tmp_path):
    assert main(["--results-dir", str(RESULTS_DIR), "--figures-dir", str(tmp_path)]) == 0
    assert len(list(tmp_path.glob("*.png"))) == len(FIGURES)
    assert len(list(tmp_path.glob("*.pdf"))) == len(FIGURES)


@pytest.mark.parametrize("query_id", LIVE_QUERY_IDS)
@pytest.mark.parametrize("mechanism", ["laplace", "gaussian"])
def test_live_query_draws_shape_and_bounds(sample_df, query_id, mechanism):
    true_value, draws = live_query_draws(
        sample_df, query_id, epsilon=1.0, mechanism=mechanism, num_draws=200, rng=np.random.default_rng(0)
    )
    assert draws.shape == (200,)
    assert np.all(np.isfinite(draws))
    if query_id == "chd_count":
        assert true_value == float((sample_df["TenYearCHD"] == 1).sum())
        assert np.all(draws >= 0)


def test_live_query_true_value_uses_public_bounds(sample_df):
    lo, hi = PUBLIC_BOUNDS["totChol"]
    expected = float(np.clip(sample_df["totChol"].to_numpy(dtype=float), lo, hi).mean())
    true_value, _ = live_query_draws(sample_df, "mean_cholesterol", 1.0, "laplace")
    assert true_value == pytest.approx(expected)


def test_live_query_error_shrinks_as_epsilon_grows(sample_df):
    def mae(epsilon):
        true_value, draws = live_query_draws(
            sample_df, "mean_age_chd", epsilon, "laplace", num_draws=500, rng=np.random.default_rng(1)
        )
        return np.abs(draws - true_value).mean()

    assert mae(0.1) > 5 * mae(10.0)


def test_live_query_rejects_unknown_query(sample_df):
    with pytest.raises(KeyError):
        live_query_draws(sample_df, "not_a_query", 1.0, "laplace")
