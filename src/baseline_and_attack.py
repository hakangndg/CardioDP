"""Person 1 — Data Cleaning, Raw Baseline Statistics & Linkage Attack Demo.

Implements the deterministic preprocessing contract defined in SCHEMA.md,
computes exact unprotected (raw) baseline statistics on the Framingham Heart
Study dataset, and demonstrates why naive de-identification (removing names/IDs)
fails via k-anonymity analysis and a progressive quasi-identifier Linkage /
Re-identification Attack simulation.

Usage:
    python3 src/baseline_and_attack.py --data data/framingham.csv --output results/baseline.json
    python3 src/baseline_and_attack.py --synthetic --output results/baseline.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Shared Constants (must match SCHEMA.md and src/dp_queries.py)
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS: Tuple[str, ...] = (
    "male",
    "age",
    "totChol",
    "sysBP",
    "BMI",
    "glucose",
    "TenYearCHD",
)

AGE_HISTOGRAM_LABELS: Tuple[str, ...] = ("30-39", "40-49", "50-59", "60-69", "70+")
# Disjoint buckets: (-inf, 40), [40, 50), [50, 60), [60, 70), [70, +inf)
AGE_HISTOGRAM_EDGES: Tuple[float, ...] = (-np.inf, 40.0, 50.0, 60.0, 70.0, np.inf)

DEFAULT_QUASI_IDENTIFIERS: Tuple[str, ...] = ("age", "male", "sysBP", "totChol")
PROGRESSIVE_QID_LEVELS: Tuple[Tuple[str, ...], ...] = (
    ("age",),
    ("age", "male"),
    ("age", "male", "sysBP"),
    ("age", "male", "sysBP", "totChol"),
)

DEFAULT_SEED: int = 42


# ---------------------------------------------------------------------------
# Data Loading & Deterministic Cleaning
# ---------------------------------------------------------------------------


def generate_synthetic_framingham(
    n_records: int = 3658, seed: int = DEFAULT_SEED
) -> pd.DataFrame:
    """Generate a synthetic Framingham-like DataFrame for offline testing."""
    rng = np.random.default_rng(seed)

    male = rng.binomial(1, 0.44, size=n_records)
    age = np.clip(np.round(rng.normal(49.6, 8.5, size=n_records)), 32, 70).astype(float)
    education = rng.choice([1.0, 2.0, 3.0, 4.0], size=n_records, p=[0.42, 0.30, 0.16, 0.12])
    current_smoker = rng.binomial(1, 0.49, size=n_records)
    cigs_per_day = np.where(
        current_smoker == 1,
        np.clip(np.round(rng.normal(18.0, 10.0, size=n_records)), 1, 60),
        0.0,
    )
    bp_meds = rng.binomial(1, 0.03, size=n_records).astype(float)
    prevalent_stroke = rng.binomial(1, 0.006, size=n_records)
    tot_chol = np.clip(np.round(rng.normal(236.8, 44.1, size=n_records)), 113, 550)
    sys_bp = np.clip(
        np.round(108.0 + 0.50 * age + rng.normal(0.0, 19.5, size=n_records), 1),
        85.0,
        250.0,
    )
    dia_bp = np.clip(
        np.round(0.62 * sys_bp + rng.normal(1.0, 7.5, size=n_records), 1),
        50.0,
        140.0,
    )
    prevalent_hyp = (sys_bp >= 140.0).astype(int)
    bmi = np.clip(np.round(rng.normal(25.8, 4.05, size=n_records), 2), 16.0, 52.0)
    heart_rate = np.clip(np.round(rng.normal(75.7, 11.9, size=n_records)), 45.0, 140.0)
    diabetes = rng.binomial(1, 0.027, size=n_records)
    glucose = np.where(
        diabetes == 1,
        np.clip(np.round(rng.normal(165.0, 60.0, size=n_records)), 80.0, 380.0),
        np.clip(np.round(rng.normal(79.5, 12.0, size=n_records)), 45.0, 160.0),
    )

    logit = (
        -5.65
        + 0.068 * age
        + 0.48 * male
        + 0.014 * (sys_bp - 130.0)
        + 0.003 * (tot_chol - 235.0)
        + 0.015 * cigs_per_day
        + 0.65 * diabetes
    )
    prob_chd = 1.0 / (1.0 + np.exp(-logit))
    ten_year_chd = rng.binomial(1, prob_chd)

    return pd.DataFrame(
        {
            "male": male,
            "age": age,
            "education": education,
            "currentSmoker": current_smoker,
            "cigsPerDay": cigs_per_day,
            "BPMeds": bp_meds,
            "prevalentStroke": prevalent_stroke,
            "prevalentHyp": prevalent_hyp,
            "diabetes": diabetes,
            "totChol": tot_chol,
            "sysBP": sys_bp,
            "diaBP": dia_bp,
            "BMI": bmi,
            "heartRate": heart_rate,
            "glucose": glucose,
            "TenYearCHD": ten_year_chd,
        }
    )


def load_and_clean_data(
    csv_path: Optional[Path] = None,
    use_synthetic: bool = False,
    seed: int = DEFAULT_SEED,
) -> Tuple[pd.DataFrame, int, bool]:
    """Load Framingham CSV and apply the shared SCHEMA.md record-independent cleaning rule.

    Cleaning rule:
        df = pd.read_csv(csv_path).dropna().reset_index(drop=True)

    Returns:
        (clean_df, raw_rows, is_synthetic)
    """
    if use_synthetic:
        df = generate_synthetic_framingham(seed=seed)
        return df, int(len(df)), True

    if csv_path is None or not Path(csv_path).exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Place framingham.csv in data/framingham.csv "
            "or run with --synthetic for testing."
        )

    raw_df = pd.read_csv(csv_path)
    raw_rows = int(len(raw_df))

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset at '{csv_path}' is missing required columns: {missing_cols}"
        )

    clean_df = raw_df.dropna().reset_index(drop=True)
    return clean_df, raw_rows, False


# ---------------------------------------------------------------------------
# Raw (Unprotected) Baseline Statistics
# ---------------------------------------------------------------------------


def compute_raw_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute exact unprotected baseline statistics matching SCHEMA.md query IDs."""
    if df.empty:
        raise ValueError("Cannot compute baseline statistics on an empty DataFrame.")

    age = df["age"].to_numpy(dtype=float)
    chol = df["totChol"].to_numpy(dtype=float)
    sys_bp = df["sysBP"].to_numpy(dtype=float)
    chd = df["TenYearCHD"].to_numpy(dtype=float)
    chd_mask = chd == 1.0

    chd_count = int(np.sum(chd_mask))
    if chd_count == 0:
        raise ValueError("Dataset has zero CHD-positive records (TenYearCHD == 1).")

    hist_counts, _ = np.histogram(age, bins=AGE_HISTOGRAM_EDGES)

    return {
        "mean_age_all": round(float(np.mean(age)), 6),
        "mean_age_chd": round(float(np.mean(age[chd_mask])), 6),
        "chd_prevalence": round(float(np.mean(chd)), 6),
        "chd_count": chd_count,
        "mean_cholesterol": round(float(np.mean(chol)), 6),
        "mean_sys_bp": round(float(np.mean(sys_bp)), 6),
        "age_histogram": {
            "bins": list(AGE_HISTOGRAM_LABELS),
            "counts": [int(c) for c in hist_counts],
        },
    }


# ---------------------------------------------------------------------------
# Linkage / Re-identification Attack & k-Anonymity Analysis
# ---------------------------------------------------------------------------


def analyze_qid_uniqueness(df: pd.DataFrame, qids: Sequence[str]) -> Dict[str, Any]:
    """Measure equivalence-class sizes (k-anonymity) for a set of quasi-identifiers."""
    if not qids:
        raise ValueError("quasi-identifiers list must not be empty.")
    missing = [col for col in qids if col not in df.columns]
    if missing:
        raise ValueError(f"Quasi-identifier columns not found in DataFrame: {missing}")

    n_total = len(df)
    if n_total == 0:
        raise ValueError("Cannot run linkage attack on an empty DataFrame.")

    # Each row's equivalence class size k under the selected quasi-identifiers
    group_sizes = df.groupby(list(qids), dropna=False)[qids[0]].transform("size")

    k_eq_1 = int((group_sizes == 1).sum())
    k_2_to_4 = int(((group_sizes >= 2) & (group_sizes <= 4)).sum())
    k_ge_5 = int((group_sizes >= 5).sum())

    return {
        "unique_records_count": k_eq_1,
        "unique_records_pct": round((k_eq_1 / n_total) * 100.0, 2),
        "k_anonymity_distribution": {
            "k_eq_1": k_eq_1,
            "k_2_to_4": k_2_to_4,
            "k_ge_5": k_ge_5,
        },
        "unique_mask": (group_sizes == 1).to_numpy(dtype=bool),
    }


def run_linkage_attack(
    df: pd.DataFrame,
    quasi_identifiers: Sequence[str] = DEFAULT_QUASI_IDENTIFIERS,
    progressive_levels: Sequence[Sequence[str]] = PROGRESSIVE_QID_LEVELS,
    num_sample_records: int = 5,
) -> Dict[str, Any]:
    """Simulate a Linkage / Re-identification Attack on a de-identified dataset.

    Demonstrates that even when explicit identifiers (names, national IDs) are
    removed, combining a few clinical/demographic quasi-identifiers uniquely
    singles out the vast majority of patients and exposes their sensitive
    `TenYearCHD` diagnosis.
    """
    full_stats = analyze_qid_uniqueness(df, quasi_identifiers)
    unique_mask = full_stats["unique_mask"]

    # Progressive risk as an adversary gains additional auxiliary attributes
    progressive_qid_risk: List[Dict[str, Any]] = []
    for level in progressive_levels:
        level_stats = analyze_qid_uniqueness(df, level)
        progressive_qid_risk.append(
            {
                "qids": list(level),
                "unique_count": level_stats["unique_records_count"],
                "unique_pct": level_stats["unique_records_pct"],
            }
        )

    # Sensitive attribute (TenYearCHD) exposure among uniquely re-identified patients
    chd_total = int((df["TenYearCHD"] == 1).sum())
    chd_unique = int(((df["TenYearCHD"] == 1) & unique_mask).sum())
    chd_reidentified_pct = round((chd_unique / chd_total) * 100.0, 2) if chd_total > 0 else 0.0

    # Deterministic sample of uniquely identifiable CHD-positive records for live demo
    vulnerable_chd_df = df.loc[unique_mask & (df["TenYearCHD"] == 1)]
    sample_rows = vulnerable_chd_df.head(num_sample_records)
    sample_vulnerable_records: List[Dict[str, Any]] = []
    for idx, row in sample_rows.iterrows():
        sample_vulnerable_records.append(
            {
                "record_index": int(idx),
                "age": int(row["age"]),
                "male": int(row["male"]),
                "sysBP": float(row["sysBP"]),
                "totChol": float(row["totChol"]),
                "exposed_TenYearCHD": int(row["TenYearCHD"]),
            }
        )

    return {
        "quasi_identifiers": list(quasi_identifiers),
        "unique_records_count": full_stats["unique_records_count"],
        "unique_records_pct": full_stats["unique_records_pct"],
        "k_anonymity_distribution": full_stats["k_anonymity_distribution"],
        "progressive_qid_risk": progressive_qid_risk,
        "chd_patients_reidentified_count": chd_unique,
        "chd_patients_reidentified_pct": chd_reidentified_pct,
        "sample_vulnerable_records": sample_vulnerable_records,
    }


# ---------------------------------------------------------------------------
# End-to-End Pipeline & CLI
# ---------------------------------------------------------------------------


def run_baseline_pipeline(
    df: pd.DataFrame,
    raw_rows: int,
    is_synthetic: bool = False,
) -> Dict[str, Any]:
    """Run full Person 1 baseline statistics and linkage attack analysis."""
    raw_statistics = compute_raw_statistics(df)
    linkage_attack = run_linkage_attack(df)

    return {
        "metadata": {
            "dataset": "framingham",
            "is_synthetic": bool(is_synthetic),
            "raw_rows": int(raw_rows),
            "clean_rows": int(len(df)),
            "dropped_rows": int(raw_rows - len(df)),
            "columns": list(REQUIRED_COLUMNS),
        },
        "raw_statistics": raw_statistics,
        "linkage_attack": linkage_attack,
    }


def _print_summary(results: Dict[str, Any]) -> None:
    meta = results["metadata"]
    stats = results["raw_statistics"]
    attack = results["linkage_attack"]

    print("=" * 68)
    print("CardioDP — Person 1: Baseline Statistics & Linkage Attack Summary")
    print("=" * 68)
    print(
        f"Dataset        : {meta['dataset']} "
        f"({'synthetic' if meta['is_synthetic'] else 'real CSV'})"
    )
    print(
        f"Rows           : {meta['raw_rows']} raw -> {meta['clean_rows']} clean "
        f"({meta['dropped_rows']} dropped via dropna)"
    )
    print("-" * 68)
    print("Raw (Unprotected) Baseline Statistics:")
    print(f"  Mean Age (All)         : {stats['mean_age_all']:.2f} years")
    print(f"  Mean Age (CHD = 1)     : {stats['mean_age_chd']:.2f} years")
    print(
        f"  10-Year CHD Prevalence : {stats['chd_prevalence'] * 100:.2f}% "
        f"({stats['chd_count']} patients)"
    )
    print(f"  Mean Total Cholesterol : {stats['mean_cholesterol']:.2f} mg/dL")
    print(f"  Mean Systolic BP       : {stats['mean_sys_bp']:.2f} mmHg")
    hist = stats["age_histogram"]
    hist_str = ", ".join(f"{b}: {c}" for b, c in zip(hist["bins"], hist["counts"]))
    print(f"  Age Histogram          : {hist_str}")
    print("-" * 68)
    print("Linkage / Re-identification Attack (De-identified Data):")
    print(f"  Quasi-Identifiers      : {', '.join(attack['quasi_identifiers'])}")
    print(
        f"  Unique Patients (k=1)  : {attack['unique_records_count']} / {meta['clean_rows']} "
        f"({attack['unique_records_pct']:.2f}%)"
    )
    k_dist = attack["k_anonymity_distribution"]
    print(
        f"  k-Anonymity Buckets    : k=1: {k_dist['k_eq_1']}, "
        f"k=2..4: {k_dist['k_2_to_4']}, k>=5: {k_dist['k_ge_5']}"
    )
    print(
        f"  CHD Patients Exposed   : {attack['chd_patients_reidentified_count']} / "
        f"{stats['chd_count']} ({attack['chd_patients_reidentified_pct']:.2f}%)"
    )
    print("  Progressive QID Risk:")
    for item in attack["progressive_qid_risk"]:
        qids_label = " + ".join(item["qids"])
        print(f"    [{qids_label:<28}] -> {item['unique_pct']:6.2f}% unique")
    print("=" * 68)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Person 1: Framingham data cleaning, raw baseline stats & linkage attack demo."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/framingham.csv"),
        help="Path to raw Framingham Heart Study CSV (default: data/framingham.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/baseline.json"),
        help="Path to write JSON output (default: results/baseline.json).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use built-in synthetic Framingham dataset instead of reading CSV.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for synthetic dataset fallback (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    clean_df, raw_rows, is_synthetic = load_and_clean_data(
        csv_path=args.data,
        use_synthetic=args.synthetic,
        seed=args.seed,
    )
    results = run_baseline_pipeline(clean_df, raw_rows=raw_rows, is_synthetic=is_synthetic)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    _print_summary(results)
    print(f"Saved baseline results to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
