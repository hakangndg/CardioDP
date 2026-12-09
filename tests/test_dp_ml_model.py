"""Unit and privacy-accounting tests for Person 3 (src/dp_ml_model.py)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dp_ml_model import (  # noqa: E402
    FEATURE_COLUMNS,
    PUBLIC_FEATURE_BOUNDS,
    _gaussian_delta,
    compute_accountant_curve,
    gaussian_epsilon,
    load_framingham_data,
    moments_accountant_epsilon,
    run_dp_ml_experiments,
    scale_features_public,
    strong_composition_epsilon,
    train_dp_sgd,
    train_test_split_framingham,
)

REAL_CSV = PROJECT_ROOT / "data" / "framingham.csv"


@pytest.fixture(scope="module")
def data():
    if REAL_CSV.exists():
        df, is_synth, raw = load_framingham_data(REAL_CSV)
    else:
        df, is_synth, raw = load_framingham_data(use_synthetic=True)
    return df, is_synth, raw


# ---------------------------------------------------------------- preprocessing


def test_schema_cleaning_and_split_sizes(data):
    df, is_synth, _ = data
    X_tr, X_te, y_tr, y_te = train_test_split_framingham(df)
    assert len(X_tr) + len(X_te) == len(df)
    if not is_synth:
        assert len(df) == 3658  # SCHEMA.md
        assert (len(X_tr), len(X_te)) == (2926, 732)  # SCHEMA.md dp_ml.json metadata
    # stratified: class balance preserved within 1 percentage point
    assert abs(y_tr.mean() - y_te.mean()) < 0.01


def test_public_scaling_is_bounded_and_data_independent(data):
    df, _, _ = data
    X = scale_features_public(df)
    assert X.shape == (len(df), len(FEATURE_COLUMNS))
    assert X.min() >= -1.0 - 1e-6 and X.max() <= 1.0 + 1e-6
    # Changing one patient must not change any other patient's scaled features.
    df2 = df.copy()
    df2.loc[0, "age"] = 89.0
    df2.loc[0, "glucose"] = 395.0
    X2 = scale_features_public(df2)
    assert np.array_equal(X[1:], X2[1:])


def test_out_of_domain_values_are_clipped():
    row = {c: [PUBLIC_FEATURE_BOUNDS[c][1] * 10 + 1] for c in FEATURE_COLUMNS}
    X = scale_features_public(pd.DataFrame(row))
    assert np.allclose(X, 1.0)


# ---------------------------------------------------------- privacy accounting


@pytest.mark.parametrize("z,delta", [(0.8, 1e-5), (1.5, 1e-4), (4.0, 1e-6)])
def test_gaussian_epsilon_inverts_exact_delta(z, delta):
    eps = gaussian_epsilon(z, delta)
    assert eps > 0
    assert _gaussian_delta(eps, z) <= delta * (1 + 1e-6)
    assert _gaussian_delta(eps * 0.98, z) > delta  # tight, not a loose upper bound


def test_paper_example_moments_much_tighter_than_strong_composition():
    """Abadi et al. Sec. 3.1: q=0.01, sigma=4, delta=1e-5, T=10000 steps.

    Paper reports eps≈9.34 (strong composition) vs eps≈1.26 (moments accountant).
    Our RDP accountant is at least as tight as the paper's moments bound, and the
    strong-composition bound stays far larger (an order of magnitude).
    """
    moments = moments_accountant_epsilon(4.0, 0.01, 10_000, 1e-5)
    strong = strong_composition_epsilon(4.0, 0.01, 10_000, 1e-5)
    assert moments <= 1.26 + 1e-6
    assert strong > 9.0
    assert strong / moments > 5.0


def test_accountant_curve_monotone_and_ordered(data):
    df, _, _ = data
    n_train = len(train_test_split_framingham(df)[0])
    curve = compute_accountant_curve(n_train=n_train)
    s, m = curve["strong_composition_eps"], curve["moments_rdp_eps"]
    assert len(s) == len(m) == len(curve["epochs"])
    assert all(b > a for a, b in zip(s, s[1:]))
    assert all(b > a for a, b in zip(m, m[1:]))
    assert all(si > mi for si, mi in zip(s, m))
    # sigma was calibrated so the moments accountant gives eps≈1 at 20 epochs
    i20 = curve["epochs"].index(20)
    assert m[i20] == pytest.approx(1.0, abs=0.05)


# ------------------------------------------------------------------- DP-SGD


def test_dp_sgd_respects_target_epsilon_and_noise_ordering(data):
    df, _, _ = data
    X_tr, X_te, y_tr, y_te = train_test_split_framingham(df)
    small = train_dp_sgd(X_tr, y_tr, X_te, y_te, target_epsilon=0.5, epochs=2, seed=0)
    large = train_dp_sgd(X_tr, y_tr, X_te, y_te, target_epsilon=5.0, epochs=2, seed=0)
    for res, target in ((small, 0.5), (large, 5.0)):
        assert res["achieved_epsilon"] <= target * 1.01
        assert 0.0 <= res["roc_auc"] <= 1.0
    # smaller epsilon (stronger privacy) requires more noise
    assert small["noise_multiplier_sigma"] > large["noise_multiplier_sigma"]


def test_invalid_privacy_parameters_rejected(data):
    df, _, _ = data
    X_tr, X_te, y_tr, y_te = train_test_split_framingham(df)
    with pytest.raises(ValueError):
        train_dp_sgd(X_tr, y_tr, X_te, y_te, target_epsilon=0.0, epochs=1)
    with pytest.raises(ValueError):
        train_dp_sgd(X_tr, y_tr, X_te, y_te, target_epsilon=1.0, delta=1.5, epochs=1)
    with pytest.raises(ValueError):
        run_dp_ml_experiments(df, False, len(df), epsilons=[1.0], delta=1e-2, epochs=1, num_seeds=1,
                              run_hparam_sweeps=False, verbose=False)


# ------------------------------------------------------------- JSON contract


def test_output_matches_schema_contract(data, tmp_path):
    df, is_synth, raw = data
    res = run_dp_ml_experiments(
        df, is_synth, raw, epsilons=[0.5, 2.0], epochs=2, num_seeds=1,
        run_hparam_sweeps=False, curve_epochs=[1, 5], verbose=False,
    )
    out = tmp_path / "dp_ml.json"
    out.write_text(json.dumps(res))
    loaded = json.loads(out.read_text())

    meta_keys = {"dataset", "is_synthetic", "model", "train_rows", "test_rows", "delta", "clipping_norm_C"}
    assert meta_keys <= set(loaded["metadata"])
    assert loaded["metadata"]["dataset"] == "framingham"
    assert {"accuracy", "f1_macro", "roc_auc"} <= set(loaded["baseline_model"])
    dp_keys = {"target_epsilon", "achieved_epsilon", "delta", "noise_multiplier_sigma",
               "epochs", "accuracy", "f1_macro", "roc_auc"}
    assert [m["target_epsilon"] for m in loaded["dp_models"]] == [0.5, 2.0]
    for m in loaded["dp_models"]:
        assert dp_keys <= set(m)
        assert all(isinstance(m[k], (int, float)) and math.isfinite(m[k]) for k in dp_keys)
    curve = loaded["accountant_epochs_curve"]
    assert {"epochs", "strong_composition_eps", "moments_rdp_eps"} <= set(curve)


def test_committed_results_file_is_valid_if_present():
    path = PROJECT_ROOT / "results" / "dp_ml.json"
    if not path.exists():
        pytest.skip("results/dp_ml.json not generated yet")
    res = json.loads(path.read_text())
    assert res["metadata"]["delta"] < 1.0 / res["metadata"]["train_rows"]
    for m in res["dp_models"]:
        assert m["achieved_epsilon"] <= m["target_epsilon"] * 1.01
