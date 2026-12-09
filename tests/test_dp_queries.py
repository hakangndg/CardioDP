"""Unit and statistical privacy-property tests for Person 2 (src/dp_queries.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dp_queries import (  # noqa: E402
    AGE_HISTOGRAM_LABELS,
    PUBLIC_BOUNDS,
    BudgetExhaustedError,
    PrivacyBudgetAccountant,
    compute_composition_curves,
    dp_age_histogram,
    dp_bounded_mean,
    dp_count,
    dp_subset_mean,
    generate_synthetic_framingham,
    run_dp_experiments,
)


@pytest.fixture(scope="module")
def sample_df():
    return generate_synthetic_framingham(n_records=3658, seed=42)


def test_bounded_mean_stays_within_public_bounds(sample_df):
    rng = np.random.default_rng(7)
    ages = sample_df["age"].to_numpy()
    for mech in ("laplace", "gaussian"):
        for _ in range(30):
            est = dp_bounded_mean(ages, PUBLIC_BOUNDS["age"], epsilon=0.1, mechanism=mech, rng=rng)
            assert PUBLIC_BOUNDS["age"][0] <= est <= PUBLIC_BOUNDS["age"][1]


def test_subset_mean_stays_within_public_bounds_and_converges(sample_df):
    rng = np.random.default_rng(11)
    ages = sample_df["age"].to_numpy()
    mask = sample_df["TenYearCHD"].to_numpy() == 1
    raw_mean = float(np.mean(ages[mask]))

    low_eps_err = np.mean(
        [abs(dp_subset_mean(ages, mask, PUBLIC_BOUNDS["age"], 0.2, "laplace", 0.0, rng) - raw_mean) for _ in range(60)]
    )
    high_eps_err = np.mean(
        [abs(dp_subset_mean(ages, mask, PUBLIC_BOUNDS["age"], 5.0, "laplace", 0.0, rng) - raw_mean) for _ in range(60)]
    )
    assert high_eps_err < low_eps_err


def test_dp_count_and_histogram_non_negative(sample_df):
    rng = np.random.default_rng(13)
    mask = sample_df["TenYearCHD"].to_numpy() == 1
    assert dp_count(mask, epsilon=0.1, mechanism="laplace", rng=rng) >= 0.0

    hist = dp_age_histogram(sample_df["age"].to_numpy(), epsilon=0.5, mechanism="gaussian", rng=rng)
    assert len(hist) == len(AGE_HISTOGRAM_LABELS)
    assert np.all(hist >= 0.0)


def test_privacy_accountant_sequential_parallel_and_blocking():
    acct = PrivacyBudgetAccountant(max_epsilon=2.0, max_delta=1e-3)

    # Sequential query: 1.0 spent
    val1 = acct.execute("q1", "laplace", 1.0, 0.0, lambda: 42.0, composition="sequential")
    assert val1 == 42.0
    assert acct.spent_epsilon == pytest.approx(1.0)

    # Parallel group: two queries on disjoint partitions cost max(0.8, 0.8) = 0.8 total
    acct.execute("q2_a", "laplace", 0.8, 0.0, lambda: 10.0, composition="parallel", parallel_group="sex")
    acct.execute("q2_b", "laplace", 0.8, 0.0, lambda: 20.0, composition="parallel", parallel_group="sex")
    assert acct.spent_epsilon == pytest.approx(1.8)

    # Next query (0.5) exceeds remaining 0.2 -> must raise and NOT execute query_fn
    called = {"flag": False}

    def forbidden_query():
        called["flag"] = True
        return 99.0

    with pytest.raises(BudgetExhaustedError):
        acct.execute("q3_blocked", "laplace", 0.5, 0.0, forbidden_query, raise_on_exceed=True)

    assert called["flag"] is False
    assert acct.spent_epsilon == pytest.approx(1.8)
    assert acct.log[-1].status == "blocked"


def test_composition_curves_ordering():
    curves = compute_composition_curves(
        per_query_epsilon=0.1,
        per_query_delta=1e-5,
        target_delta_prime=1e-4,
        query_counts=(1, 10, 50),
    )
    # At k=50, Moments/RDP < Advanced < Basic (matches Abadi et al., Fig. 2 qualitative behavior)
    assert curves["rdp_gaussian_epsilon"][-1] < curves["advanced_composition_epsilon"][-1]
    assert curves["advanced_composition_epsilon"][-1] < curves["basic_composition_epsilon"][-1]


def test_end_to_end_schema_and_utility_trend(sample_df, tmp_path):
    results = run_dp_experiments(sample_df, is_synthetic=True, num_trials=30, seed=42)

    # JSON serializable & matches SCHEMA.md top-level keys
    out_file = tmp_path / "dp_stats.json"
    out_file.write_text(json.dumps(results), encoding="utf-8")
    loaded = json.loads(out_file.read_text(encoding="utf-8"))

    for key in ("metadata", "scalar_queries", "histogram_query", "delta_sensitivity", "budget_accountant"):
        assert key in loaded

    assert loaded["metadata"]["is_synthetic"] is True
    assert loaded["metadata"]["n_records"] == 3658

    # Utility check: MAE at eps=10.0 must be strictly lower than MAE at eps=0.1
    for qid in ("mean_age_all", "mean_age_chd", "chd_prevalence", "mean_cholesterol", "mean_sys_bp"):
        for mech in ("laplace", "gaussian"):
            rows = loaded["scalar_queries"][qid]["mechanisms"][mech]
            assert rows[-1]["mae"] < rows[0]["mae"], f"Expected MAE decrease for {qid}/{mech}"

    # Budget filter demo must block over-budget queries
    assert loaded["budget_accountant"]["filter_demo"]["blocked_queries_count"] == 2
