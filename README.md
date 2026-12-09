# CardioDP — Privacy-Preserving Healthcare Analytics using Differential Privacy

Course project demonstrating practical **Differential Privacy (DP)** on clinical healthcare records (Framingham Heart Study), bridging statistical query mechanisms (Laplace & Analytic Gaussian), privacy budget accounting, linkage attack risk, and DP-SGD modeling (inspired by *Abadi et al., CCS 2016 — Deep Learning with Differential Privacy*).

---

## 1. Repository Layout & Ownership (Zero Merge Conflicts)

Each team member works strictly on their own module and writes a single JSON output following [`SCHEMA.md`](./SCHEMA.md).

```text
CardioDP/
├── data/
│   └── framingham.csv             # Fixed dataset (nobody modifies this file)
├── results/                       # JSON outputs matching SCHEMA.md
│   ├── baseline.json              # Person 1 output
│   ├── dp_stats.json              # Person 2 output
│   └── dp_ml.json                 # Person 3 output
├── src/
│   ├── baseline_and_attack.py     # Person 1 — Data cleaning, raw stats & linkage attack
│   ├── dp_queries.py              # Person 2 — Laplace/Gaussian DP queries & budget accountant
│   ├── dp_ml_model.py             # Person 3 — Baseline vs. DP-SGD model (Abadi et al.)
│   └── dashboard_and_plots.py     # Person 4 — Paper-style figures & Streamlit live demo
├── tests/
│   └── test_dp_queries.py         # Person 2 unit & privacy property tests
├── SCHEMA.md                      # Shared data preprocessing & JSON contract
├── requirements.txt
└── README.md
```

| Member | Branch | Owned Code File | Output JSON |
| --- | --- | --- | --- |
| **Person 1** | `feat/baseline` | `src/baseline_and_attack.py` | `results/baseline.json` |
| **Person 2** | `feat/dp-stats` | `src/dp_queries.py` | `results/dp_stats.json` |
| **Person 3** | `feat/dp-ml` | `src/dp_ml_model.py` | `results/dp_ml.json` |
| **Person 4** | `feat/dashboard` | `src/dashboard_and_plots.py` | Plots + Live Demo UI |

---

## 2. Dataset Setup (`data/framingham.csv`)

We use the public **Framingham Heart Study** dataset (~4,240 unique patient records, 16 columns, target `TenYearCHD`).

1. Download `framingham.csv` from Kaggle:
   - Search Kaggle for `dileep070/heart-disease-prediction-using-logistic-regression` (or `aasheesh200/framingham-heart-study-dataset`).
2. Save the file directly to `data/framingham.csv`.
3. **Never edit `data/framingham.csv` in place.** All modules apply the exact same deterministic row-level cleaning rule documented in [`SCHEMA.md`](./SCHEMA.md):
   ```python
   df = pd.read_csv("data/framingham.csv").dropna().reset_index(drop=True)
   ```

---

## 3. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Running Person 2's Module (`dp_queries.py`)

```bash
# Run on real Framingham CSV (once placed in data/framingham.csv)
python3 src/dp_queries.py --data data/framingham.csv --output results/dp_stats.json

# Or run with a built-in realistic synthetic Framingham fallback for quick testing
python3 src/dp_queries.py --synthetic --output results/dp_stats.json

# Run automated tests
pytest -v
```

---

## 4. Git Workflow (Zero-Conflict Rule)

1. Pull latest `main` before starting: `git checkout main && git pull`.
2. Create your assigned feature branch: e.g. `git checkout -b feat/dp-stats`.
3. Only modify your own file under `src/`, your own test file under `tests/`, and your own output under `results/`.
4. Validate your output against [`SCHEMA.md`](./SCHEMA.md), then open a PR to `main`.
