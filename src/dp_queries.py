"""Person 2 — Statistical Differential Privacy Queries & Privacy Budget Accountant.

Implements Laplace (pure epsilon-DP) and Analytic Gaussian ((epsilon, delta)-DP)
statistical queries over the Framingham Heart Study dataset using IBM's
`diffprivlib`, runs Monte Carlo privacy-utility evaluations, and tracks
accumulated privacy loss using a Privacy Budget Accountant inspired by
Abadi et al. (CCS 2016) and McSherry (SIGMOD 2009).

Usage:
    python3 src/dp_queries.py --data data/framingham.csv --output results/dp_stats.json
    python3 src/dp_queries.py --synthetic --output results/dp_stats.json
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from diffprivlib.mechanisms import GaussianAnalytic, Laplace

# ---------------------------------------------------------------------------
# Shared Constants (must match SCHEMA.md)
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

# Public, data-independent medical domain bounds (never inferred from dataset min/max)
PUBLIC_BOUNDS: Dict[str, Tuple[float, float]] = {
    "age": (20.0, 90.0),
    "totChol": (100.0, 600.0),
    "sysBP": (80.0, 260.0),
    "BMI": (15.0, 55.0),
    "glucose": (40.0, 400.0),
    "TenYearCHD": (0.0, 1.0),
}

DEFAULT_EPSILONS: Tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)
DEFAULT_DELTA: float = 1e-4  # Strictly < 1/N for Framingham (N ≈ 3658 => 1/N ≈ 2.73e-4)
DEFAULT_DELTA_SWEEP: Tuple[float, ...] = (1e-5, 1e-4, 1e-3)
DEFAULT_NUM_TRIALS: int = 100
DEFAULT_SEED: int = 42

AGE_HISTOGRAM_LABELS: Tuple[str, ...] = ("30-39", "40-49", "50-59", "60-69", "70+")
# Bin edges mapping every age into exactly one disjoint bucket:
# (-inf, 40), [40, 50), [50, 60), [60, 70), [70, +inf)
AGE_HISTOGRAM_EDGES: Tuple[float, ...] = (-np.inf, 40.0, 50.0, 60.0, 70.0, np.inf)


# ---------------------------------------------------------------------------
# Data Loading & Synthetic Fallback
# ---------------------------------------------------------------------------


def generate_synthetic_framingham(
    n_records: int = 3658, seed: int = DEFAULT_SEED
) -> pd.DataFrame:
    """Generate a realistic Framingham-like dataset for testing before CSV download.

    Distributions approximate the cleaned Framingham Heart Study dataset
    (mean age ~49.6, CHD prevalence ~15.2%, CHD mean age ~54.3, totChol ~237,
    sysBP ~132) so downstream plotting and tests reflect realistic scales.
    """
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

    # Logistic risk model tuned to yield ~15.2% TenYearCHD prevalence and ~54.3 mean CHD age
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


def load_framingham_data(
    csv_path: Optional[Path] = None,
    use_synthetic: bool = False,
    seed: int = DEFAULT_SEED,
) -> Tuple[pd.DataFrame, bool]:
    """Load and deterministically clean Framingham CSV using the shared SCHEMA.md rule.

    Returns:
        (clean_df, is_synthetic)
    """
    if use_synthetic:
        return generate_synthetic_framingham(seed=seed), True

    if csv_path is None or not Path(csv_path).exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Download framingham.csv from Kaggle "
            "and place it in data/framingham.csv, or run with --synthetic for testing."
        )

    df = pd.read_csv(csv_path).dropna().reset_index(drop=True)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset at '{csv_path}' is missing required columns: {missing_cols}"
        )
    return df, False


# ---------------------------------------------------------------------------
# DP Mechanism Helpers (IBM diffprivlib)
# ---------------------------------------------------------------------------


def _build_mechanism(
    mechanism_name: str,
    epsilon: float,
    sensitivity: float,
    delta: float,
    rng_seed: int,
):
    """Instantiate a calibrated IBM diffprivlib noise mechanism."""
    if epsilon <= 0:
        raise ValueError(f"epsilon must be > 0, got {epsilon}")
    if sensitivity < 0:
        raise ValueError(f"sensitivity must be >= 0, got {sensitivity}")

    if mechanism_name == "laplace":
        return Laplace(
            epsilon=float(epsilon),
            delta=0.0,
            sensitivity=float(sensitivity),
            random_state=int(rng_seed),
        )
    if mechanism_name == "gaussian":
        if not (0.0 < delta < 1.0):
            raise ValueError(f"Gaussian mechanism requires 0 < delta < 1, got {delta}")
        # Analytic Gaussian (Balle & Wang, ICML 2018) is valid for ALL epsilon > 0,
        # unlike the classical bound in Abadi et al. Sec. 2.1 which requires epsilon < 1.
        return GaussianAnalytic(
            epsilon=float(epsilon),
            delta=float(delta),
            sensitivity=float(sensitivity),
            random_state=int(rng_seed),
        )
    raise ValueError(f"Unsupported mechanism: {mechanism_name!r}")


def _next_seed(rng: np.random.Generator) -> int:
    return int(rng.integers(0, 2**31 - 1))


# ---------------------------------------------------------------------------
# Differentially Private Query Primitives
# ---------------------------------------------------------------------------


def dp_bounded_mean_trials(
    values: np.ndarray,
    bounds: Tuple[float, float],
    epsilon: float,
    mechanism: str = "laplace",
    delta: float = DEFAULT_DELTA,
    num_trials: int = 1,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Run `num_trials` independent DP bounded mean draws, calibrating mechanism once."""
    if rng is None:
        rng = np.random.default_rng()
    lower, upper = bounds
    clipped = np.clip(np.asarray(values, dtype=float), lower, upper)
    n = len(clipped)
    if n == 0:
        raise ValueError("Cannot compute DP mean on empty array.")

    true_mean = float(np.mean(clipped))
    sensitivity = (upper - lower) / float(n)
    mech = _build_mechanism(
        mechanism_name=mechanism,
        epsilon=epsilon,
        sensitivity=sensitivity,
        delta=delta,
        rng_seed=_next_seed(rng),
    )
    return np.array(
        [float(np.clip(mech.randomise(true_mean), lower, upper)) for _ in range(num_trials)],
        dtype=float,
    )


def dp_bounded_mean(
    values: np.ndarray,
    bounds: Tuple[float, float],
    epsilon: float,
    mechanism: str = "laplace",
    delta: float = DEFAULT_DELTA,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Compute a DP mean over a known-size vector using public domain bounds.

    Sensitivity under bounded (substitute-one) DP: (upper - lower) / N.
    Output is clipped to [lower, upper] via DP post-processing immunity.
    """
    return float(
        dp_bounded_mean_trials(values, bounds, epsilon, mechanism, delta, 1, rng)[0]
    )


def dp_count_trials(
    mask: np.ndarray,
    epsilon: float,
    mechanism: str = "laplace",
    delta: float = DEFAULT_DELTA,
    num_trials: int = 1,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Run `num_trials` independent DP count draws (sensitivity = 1.0)."""
    if rng is None:
        rng = np.random.default_rng()
    true_count = float(np.sum(np.asarray(mask, dtype=bool)))
    mech = _build_mechanism(
        mechanism_name=mechanism,
        epsilon=epsilon,
        sensitivity=1.0,
        delta=delta,
        rng_seed=_next_seed(rng),
    )
    return np.array(
        [max(0.0, float(mech.randomise(true_count))) for _ in range(num_trials)],
        dtype=float,
    )


def dp_count(
    mask: np.ndarray,
    epsilon: float,
    mechanism: str = "laplace",
    delta: float = DEFAULT_DELTA,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Compute a DP count over a boolean predicate (sensitivity = 1.0)."""
    return float(dp_count_trials(mask, epsilon, mechanism, delta, 1, rng)[0])


def dp_subset_mean_trials(
    values: np.ndarray,
    mask: np.ndarray,
    bounds: Tuple[float, float],
    epsilon: float,
    mechanism: str = "laplace",
    delta: float = DEFAULT_DELTA,
    num_trials: int = 1,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Run `num_trials` independent DP subset mean draws, calibrating mechanisms once."""
    if rng is None:
        rng = np.random.default_rng()
    lower, upper = bounds
    midpoint = 0.5 * (lower + upper)
    half_width = 0.5 * (upper - lower)

    mask_bool = np.asarray(mask, dtype=bool)
    subset_vals = np.clip(np.asarray(values, dtype=float)[mask_bool], lower, upper)
    true_centered_sum = float(np.sum(subset_vals - midpoint))
    true_count = float(len(subset_vals))

    eps_half = 0.5 * float(epsilon)
    delta_half = 0.5 * float(delta) if mechanism == "gaussian" else 0.0

    sum_mech = _build_mechanism(
        mechanism_name=mechanism,
        epsilon=eps_half,
        sensitivity=half_width,
        delta=delta_half,
        rng_seed=_next_seed(rng),
    )
    count_mech = _build_mechanism(
        mechanism_name=mechanism,
        epsilon=eps_half,
        sensitivity=1.0,
        delta=delta_half,
        rng_seed=_next_seed(rng),
    )

    out = np.empty(num_trials, dtype=float)
    for i in range(num_trials):
        noisy_centered_sum = float(sum_mech.randomise(true_centered_sum))
        noisy_count = max(1.0, float(count_mech.randomise(true_count)))
        out[i] = float(np.clip(midpoint + (noisy_centered_sum / noisy_count), lower, upper))
    return out


def dp_subset_mean(
    values: np.ndarray,
    mask: np.ndarray,
    bounds: Tuple[float, float],
    epsilon: float,
    mechanism: str = "laplace",
    delta: float = DEFAULT_DELTA,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Compute a DP mean on a private subset (e.g., age of CHD patients).

    Because the subset size N_sub is data-dependent, dividing by the true N_sub
    would leak information. Instead, we:
      1. Center values around the public midpoint m = (L + U) / 2 so each record's
         add/remove contribution is bounded by half-width (U - L) / 2.
      2. Split the query budget equally: (eps/2, delta/2) for the centered DP sum
         and (eps/2, delta/2) for the DP subset count.
      3. Reconstruct m + noisy_centered_sum / max(noisy_count, 1.0) and clip to [L, U].
    By sequential composition + post-processing, the full query satisfies (eps, delta)-DP.
    """
    return float(
        dp_subset_mean_trials(values, mask, bounds, epsilon, mechanism, delta, 1, rng)[0]
    )


def dp_age_histogram_trials(
    ages: np.ndarray,
    epsilon: float,
    mechanism: str = "laplace",
    delta: float = DEFAULT_DELTA,
    num_trials: int = 1,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Run `num_trials` independent 5-bin DP age histograms (Parallel Composition)."""
    if rng is None:
        rng = np.random.default_rng()
    raw_counts, _ = np.histogram(np.asarray(ages, dtype=float), bins=AGE_HISTOGRAM_EDGES)
    mech = _build_mechanism(
        mechanism_name=mechanism,
        epsilon=epsilon,
        sensitivity=1.0,
        delta=delta,
        rng_seed=_next_seed(rng),
    )
    out = np.empty((num_trials, len(raw_counts)), dtype=float)
    for t in range(num_trials):
        for idx, count in enumerate(raw_counts):
            out[t, idx] = max(0.0, float(mech.randomise(float(count))))
    return out


def dp_age_histogram(
    ages: np.ndarray,
    epsilon: float,
    mechanism: str = "laplace",
    delta: float = DEFAULT_DELTA,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Compute a 5-bin DP age histogram exploiting Parallel Composition.

    Under add/remove adjacency (Abadi et al., 2016, Section 2.1), each patient
    belongs to exactly one disjoint age bucket, so each bin has sensitivity 1
    and the overall histogram consumes only (epsilon, delta) total privacy budget
    rather than (5 * epsilon, 5 * delta).
    """
    return dp_age_histogram_trials(ages, epsilon, mechanism, delta, 1, rng)[0]


# ---------------------------------------------------------------------------
# Privacy Budget Accountant (Abadi et al., 2016 + McSherry, 2009)
# ---------------------------------------------------------------------------


class BudgetExhaustedError(RuntimeError):
    """Raised when a requested query would exceed the global privacy budget."""


@dataclass
class QueryAuditEntry:
    step: int
    query_name: str
    mechanism: str
    composition: str
    epsilon_cost: float
    delta_cost: float
    cumulative_epsilon: float
    cumulative_delta: float
    status: str  # "executed" or "blocked"
    dp_result: Optional[float]


class PrivacyBudgetAccountant:
    """Privacy Filter & Odometer enforcing a global (epsilon, delta) budget.

    Mirrors the `within_limit(eps, delta)` pattern from Abadi et al. (2016, Fig. 1)
    and supports sequential composition (additive) as well as parallel composition
    (disjoint partition queries grouped under a single max-cost partition).
    """

    def __init__(self, max_epsilon: float, max_delta: float = 1e-3) -> None:
        if max_epsilon <= 0:
            raise ValueError("max_epsilon must be > 0.")
        if max_delta < 0:
            raise ValueError("max_delta must be >= 0.")
        self.max_epsilon = float(max_epsilon)
        self.max_delta = float(max_delta)
        self.spent_epsilon: float = 0.0
        self.spent_delta: float = 0.0
        self.log: List[QueryAuditEntry] = []
        self._parallel_groups: Dict[str, Tuple[float, float]] = {}

    def remaining_budget(self) -> Tuple[float, float]:
        return (
            max(0.0, self.max_epsilon - self.spent_epsilon),
            max(0.0, self.max_delta - self.spent_delta),
        )

    def _projected_spend(
        self,
        epsilon_cost: float,
        delta_cost: float,
        composition: str,
        parallel_group: Optional[str],
    ) -> Tuple[float, float]:
        if composition == "sequential":
            return (
                self.spent_epsilon + epsilon_cost,
                self.spent_delta + delta_cost,
            )
        if composition == "parallel":
            group_key = parallel_group or f"group_{len(self.log) + 1}"
            prev_eps, prev_delta = self._parallel_groups.get(group_key, (0.0, 0.0))
            added_eps = max(0.0, epsilon_cost - prev_eps)
            added_delta = max(0.0, delta_cost - prev_delta)
            return (
                self.spent_epsilon + added_eps,
                self.spent_delta + added_delta,
            )
        raise ValueError(f"Unknown composition mode: {composition!r}")

    def execute(
        self,
        query_name: str,
        mechanism: str,
        epsilon_cost: float,
        delta_cost: float,
        query_fn: Callable[[], float],
        composition: str = "sequential",
        parallel_group: Optional[str] = None,
        raise_on_exceed: bool = True,
    ) -> Optional[float]:
        """Run a DP query if within budget; otherwise block it before accessing data."""
        proj_eps, proj_delta = self._projected_spend(
            epsilon_cost, delta_cost, composition, parallel_group
        )
        step = len(self.log) + 1

        if proj_eps > self.max_epsilon + 1e-12 or proj_delta > self.max_delta + 1e-12:
            self.log.append(
                QueryAuditEntry(
                    step=step,
                    query_name=query_name,
                    mechanism=mechanism,
                    composition=composition,
                    epsilon_cost=float(epsilon_cost),
                    delta_cost=float(delta_cost),
                    cumulative_epsilon=round(self.spent_epsilon, 6),
                    cumulative_delta=round(self.spent_delta, 10),
                    status="blocked",
                    dp_result=None,
                )
            )
            if raise_on_exceed:
                raise BudgetExhaustedError(
                    f"Query '{query_name}' (eps={epsilon_cost}, delta={delta_cost}) "
                    f"blocked: projected ({proj_eps:.4f}, {proj_delta:.2e}) exceeds "
                    f"limit ({self.max_epsilon:.4f}, {self.max_delta:.2e})."
                )
            return None

        # Charge budget BEFORE accessing private data (Abadi et al., Fig. 1 pattern)
        self.spent_epsilon = proj_eps
        self.spent_delta = proj_delta
        if composition == "parallel":
            group_key = parallel_group or f"group_{step}"
            prev_eps, prev_delta = self._parallel_groups.get(group_key, (0.0, 0.0))
            self._parallel_groups[group_key] = (
                max(prev_eps, epsilon_cost),
                max(prev_delta, delta_cost),
            )

        result = float(query_fn())
        self.log.append(
            QueryAuditEntry(
                step=step,
                query_name=query_name,
                mechanism=mechanism,
                composition=composition,
                epsilon_cost=float(epsilon_cost),
                delta_cost=float(delta_cost),
                cumulative_epsilon=round(self.spent_epsilon, 6),
                cumulative_delta=round(self.spent_delta, 10),
                status="executed",
                dp_result=round(result, 6),
            )
        )
        return result


# ---------------------------------------------------------------------------
# Composition Theorem Calculations (Basic vs. Advanced vs. Moments/RDP)
# ---------------------------------------------------------------------------


def compute_composition_curves(
    per_query_epsilon: float = 0.1,
    per_query_delta: float = 1e-5,
    target_delta_prime: float = 1e-4,
    query_counts: Sequence[int] = (1, 5, 10, 15, 20, 30, 40, 50),
) -> Dict[str, Any]:
    """Compare cumulative epsilon growth across 3 accounting methods (cf. Paper Fig. 2).

    1. Basic Composition: eps_total = k * eps_0
    2. Advanced (Strong) Composition (Dwork et al., 2010):
       eps_adv = min(k * eps_0, sqrt(2 k ln(1/delta')) * eps_0 + k * eps_0 * (exp(eps_0) - 1))
    3. Moments / Rényi DP Accountant for Gaussian Mechanism (Abadi et al., Theorem 2):
       Calibrate Gaussian sigma for a single (eps_0, delta_0) query via Analytic Gaussian,
       compose Gaussian log-moments linearly across k queries, and apply the optimal
       tail bound: eps_moments(k, delta_total) = k/(2*sigma^2) + sqrt(2*k*ln(1/delta_total))/sigma.
    """
    # Extract calibrated Gaussian noise scale sigma for a unit-sensitivity (eps_0, delta_0) query
    gauss = GaussianAnalytic(
        epsilon=float(per_query_epsilon),
        delta=float(per_query_delta),
        sensitivity=1.0,
    )
    sigma = float(gauss._scale)

    basic_eps: List[float] = []
    adv_eps: List[float] = []
    rdp_eps: List[float] = []

    for k in query_counts:
        eps_basic = k * per_query_epsilon
        eps_adv_raw = math.sqrt(
            2.0 * k * math.log(1.0 / target_delta_prime)
        ) * per_query_epsilon + k * per_query_epsilon * (
            math.exp(per_query_epsilon) - 1.0
        )
        eps_adv = min(eps_basic, eps_adv_raw)

        # Total failure probability target matching advanced composition: k * delta_0 + delta'
        delta_total = min(0.5, k * per_query_delta + target_delta_prime)
        eps_moments = (k / (2.0 * sigma * sigma)) + (
            math.sqrt(2.0 * k * math.log(1.0 / delta_total)) / sigma
        )
        eps_rdp = min(eps_basic, eps_moments)

        basic_eps.append(round(eps_basic, 4))
        adv_eps.append(round(eps_adv, 4))
        rdp_eps.append(round(eps_rdp, 4))

    return {
        "per_query_epsilon": per_query_epsilon,
        "per_query_delta": per_query_delta,
        "target_delta_prime": target_delta_prime,
        "calibrated_gaussian_sigma": round(sigma, 4),
        "num_queries": [int(k) for k in query_counts],
        "basic_composition_epsilon": basic_eps,
        "advanced_composition_epsilon": adv_eps,
        "rdp_gaussian_epsilon": rdp_eps,
    }


# ---------------------------------------------------------------------------
# Full Experiment Runner
# ---------------------------------------------------------------------------


def _summarize_trials(
    raw_value: float,
    estimates: np.ndarray,
    epsilon: float,
    delta: float,
) -> Dict[str, Any]:
    errors = estimates - raw_value
    abs_errors = np.abs(errors)
    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    rel_err_pct = (mae / abs(raw_value) * 100.0) if raw_value != 0 else 0.0
    return {
        "epsilon": float(epsilon),
        "delta": float(delta),
        "mean_estimate": round(float(np.mean(estimates)), 6),
        "median_estimate": round(float(np.median(estimates)), 6),
        "std": round(float(np.std(estimates, ddof=1)) if len(estimates) > 1 else 0.0, 6),
        "mae": round(mae, 6),
        "rmse": round(rmse, 6),
        "relative_error_pct": round(rel_err_pct, 4),
        "p05": round(float(np.percentile(estimates, 5)), 6),
        "p95": round(float(np.percentile(estimates, 95)), 6),
        "sample_dp_value": round(float(estimates[0]), 6),
    }


def run_dp_experiments(
    df: pd.DataFrame,
    is_synthetic: bool = False,
    epsilons: Sequence[float] = DEFAULT_EPSILONS,
    default_delta: float = DEFAULT_DELTA,
    delta_sweep: Sequence[float] = DEFAULT_DELTA_SWEEP,
    num_trials: int = DEFAULT_NUM_TRIALS,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Run all statistical DP evaluations, delta sweep, and accountant demos."""
    rng = np.random.default_rng(seed)
    n_records = int(len(df))

    age = df["age"].to_numpy(dtype=float)
    chol = df["totChol"].to_numpy(dtype=float)
    sys_bp = df["sysBP"].to_numpy(dtype=float)
    chd = df["TenYearCHD"].to_numpy(dtype=float)
    chd_mask = chd == 1.0

    # Exact unclipped ground truths (matches Person 1 baseline.json; MAE includes clipping bias + DP noise)
    raw_mean_age_all = float(np.mean(age))
    raw_mean_age_chd = float(np.mean(age[chd_mask]))
    raw_chd_prevalence = float(np.mean(chd))
    raw_chd_count = float(np.sum(chd_mask))
    raw_mean_chol = float(np.mean(chol))
    raw_mean_sys_bp = float(np.mean(sys_bp))

    query_specs: Dict[str, Dict[str, Any]] = {
        "mean_age_all": {
            "label": "Mean Age (All Patients)",
            "unit": "years",
            "raw_value": raw_mean_age_all,
            "sensitivity_note": "Bounded mean sensitivity (90 - 20) / N using public bounds [20, 90].",
            "fn_trials": lambda eps, mech, dlt, nt, r: dp_bounded_mean_trials(
                age, PUBLIC_BOUNDS["age"], eps, mech, dlt, nt, r
            ),
        },
        "mean_age_chd": {
            "label": "Mean Age (CHD Patients, TenYearCHD=1)",
            "unit": "years",
            "raw_value": raw_mean_age_chd,
            "sensitivity_note": (
                "Private subset mean via midpoint-centered DP sum (sens=35) / DP count (sens=1), "
                "splitting budget equally (eps/2, delta/2) each."
            ),
            "fn_trials": lambda eps, mech, dlt, nt, r: dp_subset_mean_trials(
                age, chd_mask, PUBLIC_BOUNDS["age"], eps, mech, dlt, nt, r
            ),
        },
        "chd_prevalence": {
            "label": "10-Year CHD Prevalence Rate",
            "unit": "proportion",
            "raw_value": raw_chd_prevalence,
            "sensitivity_note": "Bounded binary mean sensitivity 1 / N using bounds [0, 1].",
            "fn_trials": lambda eps, mech, dlt, nt, r: dp_bounded_mean_trials(
                chd, PUBLIC_BOUNDS["TenYearCHD"], eps, mech, dlt, nt, r
            ),
        },
        "chd_count": {
            "label": "10-Year CHD Patient Count",
            "unit": "patients",
            "raw_value": raw_chd_count,
            "sensitivity_note": "Counting query with sensitivity S_f = 1.",
            "fn_trials": lambda eps, mech, dlt, nt, r: dp_count_trials(
                chd_mask, eps, mech, dlt, nt, r
            ),
        },
        "mean_cholesterol": {
            "label": "Mean Total Cholesterol",
            "unit": "mg/dL",
            "raw_value": raw_mean_chol,
            "sensitivity_note": "Bounded mean sensitivity (600 - 100) / N using public bounds [100, 600].",
            "fn_trials": lambda eps, mech, dlt, nt, r: dp_bounded_mean_trials(
                chol, PUBLIC_BOUNDS["totChol"], eps, mech, dlt, nt, r
            ),
        },
        "mean_sys_bp": {
            "label": "Mean Systolic Blood Pressure",
            "unit": "mmHg",
            "raw_value": raw_mean_sys_bp,
            "sensitivity_note": "Bounded mean sensitivity (260 - 80) / N using public bounds [80, 260].",
            "fn_trials": lambda eps, mech, dlt, nt, r: dp_bounded_mean_trials(
                sys_bp, PUBLIC_BOUNDS["sysBP"], eps, mech, dlt, nt, r
            ),
        },
    }

    # 1. Scalar queries: Monte Carlo evaluation across epsilons & mechanisms
    scalar_results: Dict[str, Any] = {}
    for qid, spec in query_specs.items():
        mech_out: Dict[str, List[Dict[str, Any]]] = {"laplace": [], "gaussian": []}
        for mech_name in ("laplace", "gaussian"):
            delta_val = 0.0 if mech_name == "laplace" else float(default_delta)
            for eps in epsilons:
                estimates = spec["fn_trials"](
                    float(eps), mech_name, delta_val, num_trials, rng
                )
                mech_out[mech_name].append(
                    _summarize_trials(spec["raw_value"], estimates, float(eps), delta_val)
                )
        scalar_results[qid] = {
            "label": spec["label"],
            "unit": spec["unit"],
            "raw_value": round(spec["raw_value"], 6),
            "sensitivity_note": spec["sensitivity_note"],
            "mechanisms": mech_out,
        }

    # 2. Age Histogram query (Parallel Composition)
    raw_hist_counts, _ = np.histogram(age, bins=AGE_HISTOGRAM_EDGES)
    raw_hist_float = raw_hist_counts.astype(float)
    hist_mechanisms: Dict[str, List[Dict[str, Any]]] = {"laplace": [], "gaussian": []}
    for mech_name in ("laplace", "gaussian"):
        delta_val = 0.0 if mech_name == "laplace" else float(default_delta)
        for eps in epsilons:
            trial_hists = dp_age_histogram_trials(
                age, float(eps), mech_name, delta_val, num_trials, rng
            )
            diffs = trial_hists - raw_hist_float[None, :]
            l1_errors = np.sum(np.abs(diffs), axis=1)
            bin_mae = float(np.mean(np.abs(diffs)))
            bin_rmse = float(np.sqrt(np.mean(diffs ** 2)))
            hist_mechanisms[mech_name].append(
                {
                    "epsilon": float(eps),
                    "delta": float(delta_val),
                    "mean_l1_error": round(float(np.mean(l1_errors)), 4),
                    "mean_bin_mae": round(bin_mae, 4),
                    "mean_bin_rmse": round(bin_rmse, 4),
                    "sample_dp_counts": [round(float(v), 2) for v in trial_hists[0]],
                }
            )

    histogram_result = {
        "label": "Age Distribution Histogram (Parallel Composition)",
        "bins": list(AGE_HISTOGRAM_LABELS),
        "raw_counts": [int(c) for c in raw_hist_counts],
        "composition_type": "parallel",
        "mechanisms": hist_mechanisms,
    }

    # 3. Delta sensitivity analysis for Gaussian mechanism (analogous to Paper Fig. 4)
    delta_eval_epsilons = [0.5, 1.0, 2.0]
    delta_rows: List[Dict[str, Any]] = []
    for eps in delta_eval_epsilons:
        for dlt in delta_sweep:
            estimates = dp_subset_mean_trials(
                age, chd_mask, PUBLIC_BOUNDS["age"], eps, "gaussian", float(dlt), num_trials, rng
            )
            summary = _summarize_trials(raw_mean_age_chd, estimates, eps, float(dlt))
            delta_rows.append(
                {
                    "epsilon": float(eps),
                    "delta": float(dlt),
                    "mae": summary["mae"],
                    "rmse": summary["rmse"],
                    "std": summary["std"],
                }
            )

    # 4. Privacy Budget Accountant Filter Demo (sequential + parallel + budget exhaustion)
    accountant = PrivacyBudgetAccountant(max_epsilon=5.0, max_delta=1e-3)
    planned_session: List[Tuple[str, str, float, float, str, Optional[str], Callable[[], float]]] = [
        (
            "mean_age_all",
            "laplace",
            1.0,
            0.0,
            "sequential",
            None,
            lambda: dp_bounded_mean(age, PUBLIC_BOUNDS["age"], 1.0, "laplace", 0.0, rng),
        ),
        (
            "mean_age_chd",
            "gaussian",
            1.0,
            default_delta,
            "sequential",
            None,
            lambda: dp_subset_mean(
                age, chd_mask, PUBLIC_BOUNDS["age"], 1.0, "gaussian", default_delta, rng
            ),
        ),
        (
            "chd_prevalence",
            "laplace",
            0.5,
            0.0,
            "sequential",
            None,
            lambda: dp_bounded_mean(chd, PUBLIC_BOUNDS["TenYearCHD"], 0.5, "laplace", 0.0, rng),
        ),
        # Parallel composition example: two disjoint sex groups share one epsilon=1.0 budget
        (
            "mean_chol_male",
            "laplace",
            1.0,
            0.0,
            "parallel",
            "sex_partition",
            lambda: dp_subset_mean(
                chol, df["male"].to_numpy() == 1, PUBLIC_BOUNDS["totChol"], 1.0, "laplace", 0.0, rng
            ),
        ),
        (
            "mean_chol_female",
            "laplace",
            1.0,
            0.0,
            "parallel",
            "sex_partition",
            lambda: dp_subset_mean(
                chol, df["male"].to_numpy() == 0, PUBLIC_BOUNDS["totChol"], 1.0, "laplace", 0.0, rng
            ),
        ),
        (
            "mean_sys_bp",
            "gaussian",
            1.0,
            default_delta,
            "sequential",
            None,
            lambda: dp_bounded_mean(
                sys_bp, PUBLIC_BOUNDS["sysBP"], 1.0, "gaussian", default_delta, rng
            ),
        ),
        # These next two queries exceed the remaining 0.5 budget and must be blocked
        (
            "chd_count_over_budget",
            "laplace",
            1.0,
            0.0,
            "sequential",
            None,
            lambda: dp_count(chd_mask, 1.0, "laplace", 0.0, rng),
        ),
        (
            "mean_cholesterol_over_budget",
            "gaussian",
            0.8,
            default_delta,
            "sequential",
            None,
            lambda: dp_bounded_mean(
                chol, PUBLIC_BOUNDS["totChol"], 0.8, "gaussian", default_delta, rng
            ),
        ),
    ]

    for qname, mech_name, qeps, qdlt, comp, pgroup, qfn in planned_session:
        accountant.execute(
            query_name=qname,
            mechanism=mech_name,
            epsilon_cost=qeps,
            delta_cost=qdlt,
            query_fn=qfn,
            composition=comp,
            parallel_group=pgroup,
            raise_on_exceed=False,
        )

    blocked_count = sum(1 for entry in accountant.log if entry.status == "blocked")
    composition_curves = compute_composition_curves(
        per_query_epsilon=0.1,
        per_query_delta=1e-5,
        target_delta_prime=default_delta,
    )

    return {
        "metadata": {
            "dataset": "framingham",
            "is_synthetic": bool(is_synthetic),
            "n_records": n_records,
            "epsilons": [float(e) for e in epsilons],
            "default_delta": float(default_delta),
            "delta_sweep": [float(d) for d in delta_sweep],
            "num_trials": int(num_trials),
            "random_seed": int(seed),
            "bounds": {k: [float(v[0]), float(v[1])] for k, v in PUBLIC_BOUNDS.items()},
        },
        "scalar_queries": scalar_results,
        "histogram_query": histogram_result,
        "delta_sensitivity": {
            "query_id": "mean_age_chd",
            "epsilons": delta_eval_epsilons,
            "results": delta_rows,
        },
        "budget_accountant": {
            "filter_demo": {
                "budget_limit_epsilon": accountant.max_epsilon,
                "budget_limit_delta": accountant.max_delta,
                "total_spent_epsilon_basic": round(accountant.spent_epsilon, 6),
                "total_spent_delta": round(accountant.spent_delta, 10),
                "blocked_queries_count": blocked_count,
                "query_log": [asdict(entry) for entry in accountant.log],
            },
            "composition_comparison": composition_curves,
        },
    }


def _print_console_summary(results: Dict[str, Any]) -> None:
    meta = results["metadata"]
    tag = "SYNTHETIC FALLBACK" if meta["is_synthetic"] else "REAL FRAMINGHAM CSV"
    print(f"\n=== DP Statistical Queries Summary ({tag}, N={meta['n_records']}) ===")
    print(f"Trials/point: {meta['num_trials']} | Default delta: {meta['default_delta']}")
    print("-" * 78)
    print(f"{'Query':<22} {'Raw':>10} | {'Lap MAE(e=1)':>13} | {'Gau MAE(e=1)':>13}")
    print("-" * 78)
    for qid, qdata in results["scalar_queries"].items():
        lap_e1 = next(
            (r for r in qdata["mechanisms"]["laplace"] if math.isclose(r["epsilon"], 1.0)),
            qdata["mechanisms"]["laplace"][0],
        )
        gau_e1 = next(
            (r for r in qdata["mechanisms"]["gaussian"] if math.isclose(r["epsilon"], 1.0)),
            qdata["mechanisms"]["gaussian"][0],
        )
        print(
            f"{qid:<22} {qdata['raw_value']:>10.3f} | "
            f"{lap_e1['mae']:>13.4f} | {gau_e1['mae']:>13.4f}"
        )
    acct = results["budget_accountant"]["filter_demo"]
    print("-" * 78)
    print(
        f"Budget Filter Demo: spent eps={acct['total_spent_epsilon_basic']}/"
        f"{acct['budget_limit_epsilon']}, blocked={acct['blocked_queries_count']} queries."
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Differential Privacy statistical queries (Person 2)."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/framingham.csv"),
        help="Path to Framingham Heart Study CSV (default: data/framingham.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/dp_stats.json"),
        help="Path to write JSON output matching SCHEMA.md (default: results/dp_stats.json).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use built-in realistic synthetic Framingham data (for testing before CSV download).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_NUM_TRIALS,
        help=f"Monte Carlo trials per (query, mechanism, epsilon) (default: {DEFAULT_NUM_TRIALS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for reproducibility (default: {DEFAULT_SEED}).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    df, is_synthetic = load_framingham_data(
        csv_path=args.data,
        use_synthetic=args.synthetic,
        seed=args.seed,
    )
    results = run_dp_experiments(
        df=df,
        is_synthetic=is_synthetic,
        num_trials=args.trials,
        seed=args.seed,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    _print_console_summary(results)
    print(f"Saved JSON report to: {args.output}\n")


if __name__ == "__main__":
    main()
