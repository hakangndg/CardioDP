"""Unit and schema-contract tests for Person 1 (src/baseline_and_attack.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from baseline_and_attack import (  # noqa: E402
    AGE_HISTOGRAM_LABELS,
    REQUIRED_COLUMNS,
    analyze_qid_uniqueness,
    compute_raw_statistics,
    generate_synthetic_framingham,
    load_and_clean_data,
    main,
    run_baseline_pipeline,
    run_linkage_attack,
)


@pytest.fixture(scope="module")
def sample_df():
    return generate_synthetic_framingham(n_records=3658, seed=42)


def test_load_and_clean_drops_missing_rows(tmp_path):
    csv_file = tmp_path / "mini.csv"
    df = pd.DataFrame(
        {
            "male": [1, 0, 1],
            "age": [50, None, 60],
            "totChol": [220, 230, 240],
            "sysBP": [130, 120, 140],
            "BMI": [25.0, 24.0, 27.0],
            "glucose": [80, 85, 90],
            "TenYearCHD": [1, 0, 0],
        }
    )
    df.to_csv(csv_file, index=False)

    clean_df, raw_rows, is_synthetic = load_and_clean_data(csv_path=csv_file)
    assert raw_rows == 3
    assert len(clean_df) == 2
    assert is_synthetic is False
    assert clean_df.isna().sum().sum() == 0


def test_raw_statistics_and_histogram_sum(sample_df):
    stats = compute_raw_statistics(sample_df)

    expected_keys = {
        "mean_age_all",
        "mean_age_chd",
        "chd_prevalence",
        "chd_count",
        "mean_cholesterol",
        "mean_sys_bp",
        "age_histogram",
    }
    assert expected_keys.issubset(stats.keys())
    assert 0.0 < stats["chd_prevalence"] < 1.0
    assert stats["chd_count"] == int((sample_df["TenYearCHD"] == 1).sum())
    assert stats["age_histogram"]["bins"] == list(AGE_HISTOGRAM_LABELS)
    assert sum(stats["age_histogram"]["counts"]) == len(sample_df)


def test_k_anonymity_buckets_sum_to_total_records(sample_df):
    attack = run_linkage_attack(sample_df)
    k_dist = attack["k_anonymity_distribution"]

    total_bucketed = k_dist["k_eq_1"] + k_dist["k_2_to_4"] + k_dist["k_ge_5"]
    assert total_bucketed == len(sample_df)
    assert attack["unique_records_count"] == k_dist["k_eq_1"]
    assert 0.0 <= attack["unique_records_pct"] <= 100.0


def test_progressive_qid_risk_is_monotonically_non_decreasing(sample_df):
    attack = run_linkage_attack(sample_df)
    pcts = [entry["unique_pct"] for entry in attack["progressive_qid_risk"]]

    assert len(pcts) == 4
    for prev, curr in zip(pcts, pcts[1:]):
        assert curr >= prev


def test_synthetic_k_anonymity_known_values():
    df = pd.DataFrame(
        {
            "male": [1, 1, 0, 0, 0, 0, 0, 1],
            "age": [40, 40, 50, 50, 50, 50, 50, 65],
            "totChol": [200, 200, 210, 210, 210, 210, 210, 300],
            "sysBP": [120, 120, 130, 130, 130, 130, 130, 180],
            "BMI": [25.0] * 8,
            "glucose": [85.0] * 8,
            "TenYearCHD": [0, 1, 0, 0, 0, 0, 0, 1],
        }
    )
    res = analyze_qid_uniqueness(df, ["age", "male", "sysBP", "totChol"])
    # 1 unique record (age 65), 2 records with k=2 (age 40), 5 records with k=5 (age 50)
    assert res["k_anonymity_distribution"] == {"k_eq_1": 1, "k_2_to_4": 2, "k_ge_5": 5}
    assert res["unique_records_count"] == 1
    assert res["unique_records_pct"] == pytest.approx(12.5)


def test_end_to_end_schema_and_cli(tmp_path):
    out_file = tmp_path / "baseline.json"
    exit_code = main(["--synthetic", "--output", str(out_file)])
    assert exit_code == 0
    assert out_file.exists()

    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    for key in ("metadata", "raw_statistics", "linkage_attack"):
        assert key in loaded

    assert loaded["metadata"]["dataset"] == "framingham"
    assert loaded["metadata"]["is_synthetic"] is True
    assert loaded["metadata"]["columns"] == list(REQUIRED_COLUMNS)


def test_real_dataset_matches_dp_stats_ground_truth():
    csv_path = PROJECT_ROOT / "data" / "framingham.csv"
    dp_stats_path = PROJECT_ROOT / "results" / "dp_stats.json"
    if not csv_path.exists() or not dp_stats_path.exists():
        pytest.skip("Real dataset or dp_stats.json not present.")

    clean_df, raw_rows, is_synthetic = load_and_clean_data(csv_path=csv_path)
    baseline = run_baseline_pipeline(clean_df, raw_rows=raw_rows, is_synthetic=is_synthetic)
    dp_stats = json.loads(dp_stats_path.read_text(encoding="utf-8"))

    assert baseline["metadata"]["clean_rows"] == dp_stats["metadata"]["n_records"]
    for qid in (
        "mean_age_all",
        "mean_age_chd",
        "chd_prevalence",
        "chd_count",
        "mean_cholesterol",
        "mean_sys_bp",
    ):
        assert baseline["raw_statistics"][qid] == pytest.approx(
            dp_stats["scalar_queries"][qid]["raw_value"], rel=1e-5
        )
    assert (
        baseline["raw_statistics"]["age_histogram"]["counts"]
        == dp_stats["histogram_query"]["raw_counts"]
    )
