# Project Data & JSON Output Contract (`SCHEMA.md`)

This document is the single source of truth for all 4 team members. Following this contract guarantees that Person 4's plots and live dashboard work seamlessly when real JSON outputs replace mock data.

---

## 1. Dataset & Shared Preprocessing Contract

- **File path:** `data/framingham.csv`
- **Dataset:** Framingham Heart Study (16 columns):
  `male, age, education, currentSmoker, cigsPerDay, BPMeds, prevalentStroke, prevalentHyp, diabetes, totChol, sysBP, diaBP, BMI, heartRate, glucose, TenYearCHD`
- **Target column:** `TenYearCHD` (`0` = No 10-year CHD, `1` = 10-year CHD)
- **Deterministic cleaning rule (MUST be identical across Persons 1, 2, 3):**
  ```python
  import pandas as pd
  df = pd.read_csv("data/framingham.csv").dropna().reset_index(drop=True)
  ```
  *Why `dropna()` instead of median imputation?* Dropping incomplete rows is a **record-independent filter**, preserving adjacent-database semantics for Differential Privacy without leaking dataset-level medians during preprocessing. On the standard 4,240-row `framingham.csv`, this yields **3,658 complete patient records**.

### Public Data-Independent Domain Bounds (for DP Sensitivity)
DP mechanisms **must not** read `min()`/`max()` from the private dataset. All DP statistical queries clip values to these fixed medical domain bounds:

| Column | Lower Bound | Upper Bound | Unit |
| --- | ---: | ---: | --- |
| `age` | `20.0` | `90.0` | years |
| `totChol` | `100.0` | `600.0` | mg/dL |
| `sysBP` | `80.0` | `260.0` | mmHg |
| `BMI` | `15.0` | `55.0` | kg/m² |
| `glucose` | `40.0` | `400.0` | mg/dL |
| `TenYearCHD` | `0.0` | `1.0` | binary |

### Shared Statistical Query IDs (Persons 1, 2, 4)
1. `mean_age_all`: Mean age across all patients (`age`).
2. `mean_age_chd`: Mean age among patients with `TenYearCHD == 1` (proposal core example).
3. `chd_prevalence`: Fraction of patients with `TenYearCHD == 1` (in `[0, 1]`).
4. `chd_count`: Total count of patients with `TenYearCHD == 1`.
5. `mean_cholesterol`: Mean total cholesterol (`totChol`).
6. `mean_sys_bp`: Mean systolic blood pressure (`sysBP`).
7. `age_histogram`: Patient counts across 5 disjoint age bins: `["30-39", "40-49", "50-59", "60-69", "70+"]`.

### Standard Privacy Parameters
- **Epsilon sweep:** `[0.1, 0.5, 1.0, 2.0, 5.0, 10.0]`
- **Default delta:** `1e-4` (strictly `< 1/N` as required by Abadi et al., 2016, Section 2.1, since `1/3658 ≈ 2.73e-4`; also swept across `[1e-5, 1e-4, 1e-3]` for sensitivity analysis).

---

## 2. `results/baseline.json` (Person 1)

```json
{
  "metadata": {
    "dataset": "framingham",
    "is_synthetic": false,
    "raw_rows": 4240,
    "clean_rows": 3658,
    "columns": ["male", "age", "totChol", "sysBP", "BMI", "glucose", "TenYearCHD"]
  },
  "raw_statistics": {
    "mean_age_all": 49.55,
    "mean_age_chd": 54.27,
    "chd_prevalence": 0.1523,
    "chd_count": 557,
    "mean_cholesterol": 236.85,
    "mean_sys_bp": 132.37,
    "age_histogram": {
      "bins": ["30-39", "40-49", "50-59", "60-69", "70+"],
      "counts": [470, 1412, 1185, 581, 10]
    }
  },
  "linkage_attack": {
    "quasi_identifiers": ["age", "male", "sysBP", "totChol"],
    "unique_records_count": 3120,
    "unique_records_pct": 85.29,
    "k_anonymity_distribution": {
      "k_eq_1": 3120,
      "k_2_to_4": 480,
      "k_ge_5": 58
    },
    "progressive_qid_risk": [
      {"qids": ["age"], "unique_pct": 0.1},
      {"qids": ["age", "male"], "unique_pct": 0.4},
      {"qids": ["age", "male", "sysBP"], "unique_pct": 38.2},
      {"qids": ["age", "male", "sysBP", "totChol"], "unique_pct": 85.3}
    ]
  }
}
```

---

## 3. `results/dp_stats.json` (Person 2)

```json
{
  "metadata": {
    "dataset": "framingham",
    "is_synthetic": false,
    "n_records": 3658,
    "epsilons": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
    "default_delta": 0.0001,
    "delta_sweep": [1e-05, 0.0001, 0.001],
    "num_trials": 100,
    "random_seed": 42,
    "bounds": {
      "age": [20.0, 90.0],
      "totChol": [100.0, 600.0],
      "sysBP": [80.0, 260.0],
      "BMI": [15.0, 55.0],
      "glucose": [40.0, 400.0],
      "TenYearCHD": [0.0, 1.0]
    }
  },
  "scalar_queries": {
    "mean_age_all": {
      "label": "Mean Age (All Patients)",
      "unit": "years",
      "raw_value": 49.55,
      "sensitivity_note": "Bounded mean sensitivity (U - L) / N using public bounds [20, 90]",
      "mechanisms": {
        "laplace": [
          {
            "epsilon": 0.1,
            "delta": 0.0,
            "mean_estimate": 49.54,
            "median_estimate": 49.56,
            "std": 0.27,
            "mae": 0.19,
            "rmse": 0.27,
            "relative_error_pct": 0.38,
            "p05": 49.09,
            "p95": 49.98,
            "sample_dp_value": 49.71
          }
        ],
        "gaussian": [
          {
            "epsilon": 0.1,
            "delta": 0.0001,
            "mean_estimate": 49.56,
            "median_estimate": 49.55,
            "std": 0.65,
            "mae": 0.51,
            "rmse": 0.65,
            "relative_error_pct": 1.03,
            "p05": 48.50,
            "p95": 50.61,
            "sample_dp_value": 49.12
          }
        ]
      }
    }
  },
  "histogram_query": {
    "label": "Age Distribution Histogram (Parallel Composition)",
    "bins": ["30-39", "40-49", "50-59", "60-69", "70+"],
    "raw_counts": [470, 1412, 1185, 581, 10],
    "composition_type": "parallel",
    "mechanisms": {
      "laplace": [
        {
          "epsilon": 0.1,
          "delta": 0.0,
          "mean_l1_error": 48.2,
          "mean_bin_mae": 9.64,
          "mean_bin_rmse": 13.8,
          "sample_dp_counts": [462.1, 1421.4, 1179.0, 588.3, 4.2]
        }
      ],
      "gaussian": [
        {
          "epsilon": 0.1,
          "delta": 0.0001,
          "mean_l1_error": 120.5,
          "mean_bin_mae": 24.1,
          "mean_bin_rmse": 31.2,
          "sample_dp_counts": [445.0, 1438.2, 1201.7, 560.1, 19.4]
        }
      ]
    }
  },
  "delta_sensitivity": {
    "query_id": "mean_age_chd",
    "epsilons": [0.5, 1.0, 2.0],
    "results": [
      {"epsilon": 0.5, "delta": 1e-05, "mae": 1.45, "rmse": 1.82},
      {"epsilon": 0.5, "delta": 0.0001, "mae": 1.28, "rmse": 1.61}
    ]
  },
  "budget_accountant": {
    "filter_demo": {
      "budget_limit_epsilon": 5.0,
      "budget_limit_delta": 0.001,
      "total_spent_epsilon_basic": 4.5,
      "total_spent_delta": 0.0002,
      "blocked_queries_count": 2,
      "query_log": [
        {
          "step": 1,
          "query_name": "mean_age_all",
          "mechanism": "laplace",
          "composition": "sequential",
          "epsilon_cost": 1.0,
          "delta_cost": 0.0,
          "cumulative_epsilon": 1.0,
          "cumulative_delta": 0.0,
          "status": "executed",
          "dp_result": 49.57
        }
      ]
    },
    "composition_comparison": {
      "per_query_epsilon": 0.1,
      "per_query_delta": 1e-05,
      "target_delta_prime": 0.0001,
      "num_queries": [1, 5, 10, 20, 30, 40, 50],
      "basic_composition_epsilon": [0.1, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0],
      "advanced_composition_epsilon": [0.1, 0.5, 1.0, 2.0, 2.75, 3.32, 3.85],
      "rdp_gaussian_epsilon": [0.1, 0.24, 0.35, 0.52, 0.65, 0.77, 0.87]
    }
  }
}
```

---

## 4. `results/dp_ml.json` (Person 3 — Abadi et al., 2016)

```json
{
  "metadata": {
    "dataset": "framingham",
    "is_synthetic": false,
    "model": "MLP (DP-SGD via Opacus)",
    "train_rows": 2926,
    "test_rows": 732,
    "delta": 0.0001,
    "clipping_norm_C": 1.0
  },
  "baseline_model": {
    "accuracy": 0.855,
    "f1_macro": 0.61,
    "roc_auc": 0.735
  },
  "dp_models": [
    {
      "target_epsilon": 0.5,
      "achieved_epsilon": 0.49,
      "delta": 0.0001,
      "noise_multiplier_sigma": 4.2,
      "epochs": 20,
      "accuracy": 0.821,
      "f1_macro": 0.52,
      "roc_auc": 0.65
    }
  ],
  "accountant_epochs_curve": {
    "epochs": [1, 5, 10, 20, 40, 60],
    "strong_composition_eps": [0.4, 1.2, 2.1, 3.9, 7.2, 10.5],
    "moments_rdp_eps": [0.15, 0.42, 0.68, 1.15, 1.92, 2.61]
  }
}
```
