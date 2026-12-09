"""Person 3 — Baseline vs. Differentially Private (DP-SGD) Heart-Disease Model.

Direct implementation of Abadi et al., "Deep Learning with Differential Privacy"
(CCS 2016) on the Framingham Heart Study dataset:

  * A small MLP predicts `TenYearCHD` (10-year coronary heart disease risk).
  * Baseline: the same MLP trained with ordinary (non-private) mini-batch SGD.
  * DP-SGD (Algorithm 1 of the paper) via PyTorch + Opacus:
      - Poisson-sampled "lots" with sampling ratio q = L / N,
      - per-example gradient clipping to L2 norm C,
      - Gaussian noise N(0, sigma^2 C^2 I) added to the summed clipped gradients,
      - privacy loss tracked with the Moments Accountant (Renyi-DP accountant).
  * Epsilon sweep: for each target epsilon, sigma is calibrated so the accountant
    reports epsilon <= target after the fixed number of epochs (delta = 1e-4 < 1/N).
  * Accountant comparison (paper Section 3.1 / Fig. 2 style): for one fixed sigma,
    total epsilon vs. epochs under the Strong Composition Theorem vs. the
    Moments (RDP) Accountant.
  * Hyper-parameter effects (paper Section 5.2 / Fig. 4 style): clipping norm C and
    lot size L at a fixed privacy budget.

Every privacy-relevant preprocessing step is data-independent:
  * rows are cleaned with the shared SCHEMA.md rule (`dropna`, record-independent),
  * features are scaled to [-1, 1] around the midpoint of PUBLIC medical domain
    bounds (never with private min/max/mean/std), so scaling leaks nothing,
  * hard predictions flag the top 15% predicted-risk patients (15% = public CHD
    prior), a screening rule that is identical for every model and not tuned.
    (A class-weighted loss is avoided on purpose: per-example clipping in DP-SGD
    caps every example's gradient at C, which silently cancels class weights.)

Usage:
    python3 src/dp_ml_model.py --data data/framingham.csv --output results/dp_ml.json
    python3 src/dp_ml_model.py --synthetic --output results/dp_ml.json
    python3 src/dp_ml_model.py --quick            # fast smoke run (few epochs/seeds)
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier

# Opacus emits informational warnings (secure RNG, functorch hooks) on every run.
warnings.filterwarnings("ignore", module="opacus")
warnings.filterwarnings("ignore", message=".*Secure RNG turned off.*")
warnings.filterwarnings("ignore", message=".*full_backward_hook.*")

# ---------------------------------------------------------------------------
# Shared Constants (must match SCHEMA.md)
# ---------------------------------------------------------------------------

TARGET_COLUMN: str = "TenYearCHD"

FEATURE_COLUMNS: Tuple[str, ...] = (
    "male",
    "age",
    "education",
    "currentSmoker",
    "cigsPerDay",
    "BPMeds",
    "prevalentStroke",
    "prevalentHyp",
    "diabetes",
    "totChol",
    "sysBP",
    "diaBP",
    "BMI",
    "heartRate",
    "glucose",
)

# Public, data-independent feature domains used for scaling to [-1, 1].
# The first five continuous bounds are identical to SCHEMA.md; the remaining
# ones are standard clinical ranges chosen without looking at the dataset.
PUBLIC_FEATURE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "male": (0.0, 1.0),
    "age": (20.0, 90.0),  # SCHEMA.md
    "education": (1.0, 4.0),  # 4 ordinal education levels
    "currentSmoker": (0.0, 1.0),
    "cigsPerDay": (0.0, 80.0),
    "BPMeds": (0.0, 1.0),
    "prevalentStroke": (0.0, 1.0),
    "prevalentHyp": (0.0, 1.0),
    "diabetes": (0.0, 1.0),
    "totChol": (100.0, 600.0),  # SCHEMA.md
    "sysBP": (80.0, 260.0),  # SCHEMA.md
    "diaBP": (40.0, 150.0),
    "BMI": (15.0, 55.0),  # SCHEMA.md
    "heartRate": (40.0, 150.0),
    "glucose": (40.0, 400.0),  # SCHEMA.md
}

DEFAULT_EPSILONS: Tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 5.0, 10.0)  # SCHEMA.md sweep
DEFAULT_DELTA: float = 1e-4  # SCHEMA.md; strictly < 1/N_train (1/2926 ≈ 3.4e-4)
DEFAULT_SEED: int = 42
TEST_SIZE: float = 0.2  # 3658 clean rows -> 2926 train / 732 test

# Training hyper-parameters (shared by baseline and DP models for a fair comparison)
DEFAULT_EPOCHS: int = 20
DEFAULT_LOT_SIZE: int = 256  # expected lot size L -> sampling ratio q = L / N ≈ 0.087
DEFAULT_CLIPPING_NORM: float = 1.0  # C
DEFAULT_LR: float = 0.1
DEFAULT_MOMENTUM: float = 0.9
DEFAULT_HIDDEN: Tuple[int, ...] = (32, 16)
DEFAULT_NUM_SEEDS: int = 5  # repeated training runs per configuration (mean ± std)

# Public prior for 10-year CHD prevalence (~15%, widely reported for Framingham).
# Hard predictions use a screening rule: flag the top PUBLIC_CHD_PRIOR fraction of
# test patients by predicted risk. With 15% positives a fixed 0.5 threshold almost
# never predicts CHD, and a fixed probability threshold behaves differently for
# baseline vs. noisy DP models (different calibration), which makes accuracy/F1
# comparisons misleading. The rank-based rule depends only on each model's risk
# ranking and is never tuned on the data.
PUBLIC_CHD_PRIOR: float = 0.15

# Accountant comparison curve (SCHEMA.md `accountant_epochs_curve`)
DEFAULT_CURVE_EPOCHS: Tuple[int, ...] = (1, 5, 10, 20, 40, 60)
CURVE_REFERENCE_EPSILON: float = 1.0  # sigma chosen so RDP gives eps=1.0 after DEFAULT_EPOCHS

# Hyper-parameter effect sweeps (paper Section 5.2) at a fixed privacy budget
HPARAM_SWEEP_EPSILON: float = 2.0
CLIPPING_NORM_SWEEP: Tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 5.0)
LOT_SIZE_SWEEP: Tuple[int, ...] = (32, 64, 128, 256, 512)
HPARAM_SWEEP_SEEDS: int = 3


# ---------------------------------------------------------------------------
# Data Loading & Preprocessing
# ---------------------------------------------------------------------------


def load_framingham_data(
    csv_path: Optional[Path] = None,
    use_synthetic: bool = False,
    seed: int = DEFAULT_SEED,
) -> Tuple[pd.DataFrame, bool, int]:
    """Load and clean Framingham with the shared SCHEMA.md rule.

    Returns:
        (clean_df, is_synthetic, raw_rows)
    """
    if use_synthetic:
        # Reuse Person 2's realistic synthetic generator so all modules agree.
        from dp_queries import generate_synthetic_framingham  # noqa: WPS433

        df = generate_synthetic_framingham(seed=seed)
        return df.dropna().reset_index(drop=True), True, len(df)

    if csv_path is None or not Path(csv_path).exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Place framingham.csv in data/ "
            "or run with --synthetic for testing."
        )

    raw = pd.read_csv(csv_path)
    df = raw.dropna().reset_index(drop=True)  # SCHEMA.md deterministic cleaning rule
    missing = [c for c in (*FEATURE_COLUMNS, TARGET_COLUMN) if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset at '{csv_path}' is missing required columns: {missing}")
    return df, False, len(raw)


def scale_features_public(df: pd.DataFrame) -> np.ndarray:
    """Scale features to [-1, 1] using PUBLIC bounds (data-independent).

    x' = (clip(x, L, U) - (L + U) / 2) / ((U - L) / 2). Centering around the public
    midpoint matters a lot for DP-SGD: with all-positive [0, 1] inputs the noisy
    optimisation barely moved (validation AUC ~0.60 vs ~0.72 when centered).
    Because the transformation does not depend on the private data, it consumes
    no privacy budget.
    """
    cols = []
    for col in FEATURE_COLUMNS:
        lower, upper = PUBLIC_FEATURE_BOUNDS[col]
        vals = np.clip(df[col].to_numpy(dtype=float), lower, upper)
        mid, half = 0.5 * (lower + upper), 0.5 * (upper - lower)
        cols.append((vals - mid) / half)
    return np.stack(cols, axis=1).astype(np.float32)


def train_test_split_framingham(
    df: pd.DataFrame, seed: int = DEFAULT_SEED
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic stratified 80/20 split -> (X_train, X_test, y_train, y_test)."""
    X = scale_features_public(df)
    y = df[TARGET_COLUMN].to_numpy(dtype=np.float32)
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=seed, stratify=y)


# ---------------------------------------------------------------------------
# Model, Training & Evaluation
# ---------------------------------------------------------------------------


class CHDNet(nn.Module):
    """Small fully-connected network (Opacus-compatible: Linear + ReLU only)."""

    def __init__(self, n_features: int, hidden: Optional[Sequence[int]] = None) -> None:
        super().__init__()
        hidden = DEFAULT_HIDDEN if hidden is None else hidden
        layers: List[nn.Module] = []
        prev = n_features
        for width in hidden:
            layers += [nn.Linear(prev, width), nn.ReLU()]
            prev = width
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        return self.net(x).squeeze(-1)


def _set_seed(seed: int) -> torch.Generator:
    np.random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def evaluate_model(model: nn.Module, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    """Accuracy / F1-macro / ROC-AUC (+ balanced accuracy) on the held-out test set.

    Hard predictions flag the top PUBLIC_CHD_PRIOR fraction of patients by predicted
    risk; ROC-AUC is threshold-free and is the most informative metric here.
    Note: a classifier that always predicts "no CHD" reaches ~0.848 accuracy.
    """
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_test))
        probs = torch.sigmoid(logits).numpy()
    if not np.all(np.isfinite(probs)):
        probs = np.nan_to_num(probs, nan=0.5)
    threshold = float(np.quantile(probs, 1.0 - PUBLIC_CHD_PRIOR))
    preds = (probs >= threshold).astype(int)
    y_true = y_test.astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "f1_macro": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
    }


def _make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, gen: torch.Generator) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen)


def _train_loop(model, optimizer, loader, epochs: int) -> None:
    criterion = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            if len(xb) == 0:  # Poisson sampling can produce an empty lot
                continue
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()


def train_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = DEFAULT_EPOCHS,
    lot_size: int = DEFAULT_LOT_SIZE,
    lr: float = DEFAULT_LR,
    seed: int = DEFAULT_SEED,
) -> Dict[str, float]:
    """Non-private reference model: identical architecture/optimizer, no clipping, no noise."""
    gen = _set_seed(seed)
    model = CHDNet(X_train.shape[1])
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=DEFAULT_MOMENTUM)
    _train_loop(model, optimizer, _make_loader(X_train, y_train, lot_size, gen), epochs)
    return evaluate_model(model, X_test, y_test)


def train_dp_sgd(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    target_epsilon: float,
    delta: float = DEFAULT_DELTA,
    epochs: int = DEFAULT_EPOCHS,
    lot_size: int = DEFAULT_LOT_SIZE,
    clipping_norm: float = DEFAULT_CLIPPING_NORM,
    lr: float = DEFAULT_LR,
    seed: int = DEFAULT_SEED,
) -> Dict[str, float]:
    """Train with DP-SGD (Abadi et al., Algorithm 1) via Opacus.

    Opacus calibrates the noise multiplier sigma so that, after `epochs` passes
    with Poisson sampling rate q = lot_size / N, the RDP (moments) accountant
    reports epsilon <= target_epsilon at the given delta.
    """
    if target_epsilon <= 0:
        raise ValueError(f"target_epsilon must be > 0, got {target_epsilon}")
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must be in (0, 1), got {delta}")

    gen = _set_seed(seed)
    model = CHDNet(X_train.shape[1])
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=DEFAULT_MOMENTUM)
    loader = _make_loader(X_train, y_train, lot_size, gen)

    engine = PrivacyEngine(accountant="rdp")
    model, optimizer, loader = engine.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=loader,
        target_epsilon=float(target_epsilon),
        target_delta=float(delta),
        epochs=int(epochs),
        max_grad_norm=float(clipping_norm),
        poisson_sampling=True,
    )
    _train_loop(model, optimizer, loader, epochs)
    metrics = evaluate_model(model, X_test, y_test)
    metrics["achieved_epsilon"] = float(engine.get_epsilon(delta))
    metrics["noise_multiplier_sigma"] = float(optimizer.noise_multiplier)
    return metrics


# ---------------------------------------------------------------------------
# Privacy Accounting: Strong Composition vs. Moments (RDP) Accountant
# ---------------------------------------------------------------------------


def _gaussian_delta(eps: float, z: float) -> float:
    """Exact delta(eps) of a Gaussian mechanism with noise multiplier z (sensitivity 1).

    Analytic Gaussian characterisation (Balle & Wang, ICML 2018) — valid for all eps,
    unlike the classical sigma >= sqrt(2 ln(1.25/delta)) / eps bound (eps < 1 only).
    """
    return float(norm.cdf(0.5 / z - eps * z) - math.exp(eps) * norm.cdf(-0.5 / z - eps * z))


def gaussian_epsilon(z: float, delta: float) -> float:
    """Smallest eps such that a Gaussian mechanism with multiplier z is (eps, delta)-DP."""
    lo, hi = 0.0, 1.0
    while _gaussian_delta(hi, z) > delta:
        hi *= 2.0
        if hi > 1e6:
            return float("inf")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _gaussian_delta(mid, z) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def strong_composition_epsilon(
    noise_multiplier: float, sample_rate: float, steps: int, delta: float
) -> float:
    """Total epsilon of DP-SGD under the Strong Composition Theorem (Dwork et al., 2010).

    This is the "previous" accounting method Abadi et al. compare against:
      1. each noisy step is (eps0, delta0)-DP w.r.t. the lot (exact Gaussian bound),
      2. privacy amplification by sampling with rate q gives
         (log(1 + q (e^eps0 - 1)), q * delta0)-DP w.r.t. the full dataset,
      3. T-fold strong composition gives
         eps = sqrt(2 T ln(1/delta')) * e + T * e * (e^e - 1),  delta = T q delta0 + delta'.
    The total delta budget is split between delta' and T q delta0; the best split
    over a fixed grid is reported (giving strong composition its tightest result).
    """
    if steps <= 0:
        return 0.0
    best = float("inf")
    for frac in np.linspace(0.05, 0.95, 19):
        delta_prime = frac * delta
        delta0 = (1.0 - frac) * delta / (steps * sample_rate)
        if delta0 >= 1.0:
            continue
        eps0 = gaussian_epsilon(noise_multiplier, delta0)
        eps_step = math.log1p(sample_rate * math.expm1(eps0))
        total = (
            math.sqrt(2.0 * steps * math.log(1.0 / delta_prime)) * eps_step
            + steps * eps_step * math.expm1(eps_step)
        )
        best = min(best, total)
    return float(best)


def moments_accountant_epsilon(
    noise_multiplier: float, sample_rate: float, steps: int, delta: float
) -> float:
    """Total epsilon of DP-SGD under the Moments Accountant (Renyi-DP formulation)."""
    if steps <= 0:
        return 0.0
    acc = RDPAccountant()
    acc.history = [(float(noise_multiplier), float(sample_rate), int(steps))]
    return float(acc.get_epsilon(delta=float(delta)))


def compute_accountant_curve(
    n_train: int,
    lot_size: int = DEFAULT_LOT_SIZE,
    delta: float = DEFAULT_DELTA,
    epochs_list: Sequence[int] = DEFAULT_CURVE_EPOCHS,
    reference_epsilon: float = CURVE_REFERENCE_EPSILON,
    reference_epochs: int = DEFAULT_EPOCHS,
) -> Dict[str, Any]:
    """Epsilon vs. epochs for one fixed sigma under both accountants (paper Fig. 2 idea)."""
    sample_rate = lot_size / float(n_train)
    sigma = float(
        get_noise_multiplier(
            target_epsilon=reference_epsilon,
            target_delta=delta,
            sample_rate=sample_rate,
            epochs=reference_epochs,
            accountant="rdp",
        )
    )
    strong, moments = [], []
    for ep in epochs_list:
        steps = int(ep / sample_rate)  # same step count Opacus uses for `epochs`
        strong.append(round(strong_composition_epsilon(sigma, sample_rate, steps, delta), 4))
        moments.append(round(moments_accountant_epsilon(sigma, sample_rate, steps, delta), 4))
    return {
        "epochs": [int(e) for e in epochs_list],
        "strong_composition_eps": strong,
        "moments_rdp_eps": moments,
        "noise_multiplier_sigma": round(sigma, 4),
        "sample_rate_q": round(sample_rate, 6),
        "lot_size": int(lot_size),
        "delta": float(delta),
        "note": (
            f"Fixed sigma calibrated so the moments (RDP) accountant gives "
            f"eps={reference_epsilon} after {reference_epochs} epochs."
        ),
    }


# ---------------------------------------------------------------------------
# Experiment Runner
# ---------------------------------------------------------------------------


def _mean_std(rows: List[Dict[str, float]], key: str) -> Tuple[float, float]:
    vals = np.array([r[key] for r in rows], dtype=float)
    return float(np.mean(vals)), float(np.std(vals))


def _aggregate(rows: List[Dict[str, float]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key in ("accuracy", "f1_macro", "roc_auc", "balanced_accuracy"):
        mean, std = _mean_std(rows, key)
        out[key] = round(mean, 4)
        out[f"{key}_std"] = round(std, 4)
    return out


def run_dp_ml_experiments(
    df: pd.DataFrame,
    is_synthetic: bool,
    raw_rows: int,
    epsilons: Sequence[float] = DEFAULT_EPSILONS,
    delta: float = DEFAULT_DELTA,
    epochs: int = DEFAULT_EPOCHS,
    num_seeds: int = DEFAULT_NUM_SEEDS,
    seed: int = DEFAULT_SEED,
    run_hparam_sweeps: bool = True,
    hparam_seeds: int = HPARAM_SWEEP_SEEDS,
    curve_epochs: Sequence[int] = DEFAULT_CURVE_EPOCHS,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run baseline + DP-SGD sweep + accountant curve and return a SCHEMA.md dict."""
    X_train, X_test, y_train, y_test = train_test_split_framingham(df, seed=seed)
    n_train = len(X_train)
    if delta >= 1.0 / n_train:
        raise ValueError(f"delta={delta} must be < 1/N_train = {1.0 / n_train:.2e}")
    seeds = [seed + i for i in range(num_seeds)]

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    t0 = time.time()
    log(f"[Person 3] train={n_train}, test={len(X_test)}, seeds={seeds}")

    # 1) Non-private baseline
    base_rows = [train_baseline(X_train, y_train, X_test, y_test, epochs=epochs, seed=s) for s in seeds]
    baseline = _aggregate(base_rows)
    log(f"  baseline  acc={baseline['accuracy']:.3f}  f1={baseline['f1_macro']:.3f}  auc={baseline['roc_auc']:.3f}")

    # 2) DP-SGD epsilon sweep
    dp_models: List[Dict[str, Any]] = []
    for eps in epsilons:
        rows = [
            train_dp_sgd(X_train, y_train, X_test, y_test, target_epsilon=eps, delta=delta, epochs=epochs, seed=s)
            for s in seeds
        ]
        agg = _aggregate(rows)
        entry = {
            "target_epsilon": float(eps),
            "achieved_epsilon": round(max(r["achieved_epsilon"] for r in rows), 4),
            "delta": float(delta),
            "noise_multiplier_sigma": round(rows[0]["noise_multiplier_sigma"], 4),
            "epochs": int(epochs),
            **agg,
        }
        dp_models.append(entry)
        log(
            f"  DP eps={eps:<5} sigma={entry['noise_multiplier_sigma']:.3f}  "
            f"acc={entry['accuracy']:.3f}  f1={entry['f1_macro']:.3f}  auc={entry['roc_auc']:.3f}"
        )

    # 3) Strong composition vs. moments accountant
    curve = compute_accountant_curve(n_train=n_train, delta=delta, epochs_list=curve_epochs, reference_epochs=epochs)
    log(f"  accountant curve: strong={curve['strong_composition_eps']} moments={curve['moments_rdp_eps']}")

    results: Dict[str, Any] = {
        "metadata": {
            "dataset": "framingham",
            "is_synthetic": bool(is_synthetic),
            "model": "MLP (DP-SGD via Opacus)",
            "train_rows": int(n_train),
            "test_rows": int(len(X_test)),
            "delta": float(delta),
            "clipping_norm_C": float(DEFAULT_CLIPPING_NORM),
            # --- additional fields (ignored safely by consumers that only read SCHEMA keys) ---
            "raw_rows": int(raw_rows),
            "clean_rows": int(len(df)),
            "architecture": f"{len(FEATURE_COLUMNS)}-" + "-".join(str(h) for h in DEFAULT_HIDDEN) + "-1 (ReLU)",
            "features": list(FEATURE_COLUMNS),
            "feature_scaling": "[-1, 1] around midpoint of public, data-independent domain bounds",
            "optimizer": f"SGD(lr={DEFAULT_LR}, momentum={DEFAULT_MOMENTUM})",
            "epochs": int(epochs),
            "lot_size_L": int(DEFAULT_LOT_SIZE),
            "sample_rate_q": round(DEFAULT_LOT_SIZE / n_train, 6),
            "sampling": "Poisson",
            "accountant": "Moments accountant (Renyi DP, Opacus RDPAccountant)",
            "num_seeds": int(num_seeds),
            "random_seed": int(seed),
            "test_positive_rate": round(float(np.mean(y_test)), 4),
            "majority_class_accuracy": round(float(1.0 - np.mean(y_test)), 4),
            "decision_rule": f"flag top {PUBLIC_CHD_PRIOR:.0%} predicted risk as CHD (public prior, not tuned)",
            "hyperparameter_selection": "small grid on a validation split carved from the training set (test set untouched)",
            "reference": "Abadi et al., Deep Learning with Differential Privacy, CCS 2016",
        },
        "baseline_model": baseline,
        "dp_models": dp_models,
        "accountant_epochs_curve": curve,
    }

    # 4) Hyper-parameter effects at fixed epsilon (paper Section 5.2)
    if run_hparam_sweeps:
        hp_seeds = [seed + i for i in range(hparam_seeds)]
        clip_rows = []
        for c in CLIPPING_NORM_SWEEP:
            rows = [
                train_dp_sgd(X_train, y_train, X_test, y_test, HPARAM_SWEEP_EPSILON, delta, epochs, clipping_norm=c, seed=s)
                for s in hp_seeds
            ]
            clip_rows.append({"clipping_norm_C": float(c), **_aggregate(rows)})
        lot_rows = []
        for lot in LOT_SIZE_SWEEP:
            rows = [
                train_dp_sgd(X_train, y_train, X_test, y_test, HPARAM_SWEEP_EPSILON, delta, epochs, lot_size=lot, seed=s)
                for s in hp_seeds
            ]
            lot_rows.append(
                {"lot_size_L": int(lot), "noise_multiplier_sigma": round(rows[0]["noise_multiplier_sigma"], 4), **_aggregate(rows)}
            )
        results["hyperparameter_effects"] = {
            "target_epsilon": float(HPARAM_SWEEP_EPSILON),
            "delta": float(delta),
            "epochs": int(epochs),
            "num_seeds": int(hparam_seeds),
            "clipping_norm": clip_rows,
            "lot_size": lot_rows,
        }
        log("  hyper-parameter sweeps done")

    results["metadata"]["runtime_seconds"] = round(time.time() - t0, 1)
    return results


def _print_console_summary(results: Dict[str, Any]) -> None:
    meta = results["metadata"]
    base = results["baseline_model"]
    print("\n" + "=" * 72)
    print(f"Person 3 — DP-SGD on Framingham  (synthetic={meta['is_synthetic']})")
    print(f"train={meta['train_rows']}  test={meta['test_rows']}  delta={meta['delta']}  C={meta['clipping_norm_C']}")
    print(f"Majority-class accuracy (always 'no CHD'): {meta['majority_class_accuracy']:.3f}   rule: {meta['decision_rule']}")
    print("-" * 72)
    print(f"{'model':<18}{'sigma':>8}{'eps':>8}{'acc':>8}{'F1':>8}{'AUC':>8}{'bal.acc':>9}")
    print(f"{'baseline (no DP)':<18}{'-':>8}{'inf':>8}{base['accuracy']:>8.3f}{base['f1_macro']:>8.3f}"
          f"{base['roc_auc']:>8.3f}{base['balanced_accuracy']:>9.3f}")
    for m in results["dp_models"]:
        print(f"{'DP-SGD':<18}{m['noise_multiplier_sigma']:>8.3f}{m['achieved_epsilon']:>8.3f}{m['accuracy']:>8.3f}"
              f"{m['f1_macro']:>8.3f}{m['roc_auc']:>8.3f}{m['balanced_accuracy']:>9.3f}")
    c = results["accountant_epochs_curve"]
    print("-" * 72)
    print(f"Accountant comparison (sigma={c['noise_multiplier_sigma']}, q={c['sample_rate_q']}):")
    for ep, s, m in zip(c["epochs"], c["strong_composition_eps"], c["moments_rdp_eps"]):
        print(f"  epochs={ep:<4} strong composition eps={s:<9} moments accountant eps={m}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description="Person 3 — Baseline vs. DP-SGD model (Abadi et al., 2016)")
    p.add_argument("--data", type=Path, default=root / "data" / "framingham.csv")
    p.add_argument("--output", type=Path, default=root / "results" / "dp_ml.json")
    p.add_argument("--synthetic", action="store_true", help="Use Person 2's synthetic Framingham generator")
    p.add_argument("--epsilons", type=float, nargs="+", default=list(DEFAULT_EPSILONS))
    p.add_argument("--delta", type=float, default=DEFAULT_DELTA)
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--seeds", type=int, default=DEFAULT_NUM_SEEDS, help="Training runs per configuration")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--no-hparam-sweeps", action="store_true", help="Skip clipping-norm / lot-size sweeps")
    p.add_argument("--quick", action="store_true", help="Fast smoke run: 3 epochs, 1 seed, no sweeps")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))  # allow `from dp_queries import ...`
    args = parse_args(argv)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    df, is_synthetic, raw_rows = load_framingham_data(args.data, use_synthetic=args.synthetic, seed=args.seed)
    epochs, seeds, sweeps = args.epochs, args.seeds, not args.no_hparam_sweeps
    if args.quick:
        epochs, seeds, sweeps = 3, 1, False

    results = run_dp_ml_experiments(
        df,
        is_synthetic=is_synthetic,
        raw_rows=raw_rows,
        epsilons=args.epsilons,
        delta=args.delta,
        epochs=epochs,
        num_seeds=seeds,
        seed=args.seed,
        run_hparam_sweeps=sweeps,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    _print_console_summary(results)
    print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
