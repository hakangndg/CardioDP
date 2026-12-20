"""Person 4 — Paper-style figures & Streamlit live demo for CardioDP.

Consumes the JSON contracts written by Persons 1-3 (see SCHEMA.md):

  * results/baseline.json  — raw statistics and linkage-attack risk (Person 1)
  * results/dp_stats.json  — Laplace / Analytic Gaussian query utility and budget accounting (Person 2)
  * results/dp_ml.json     — baseline vs. DP-SGD model, moments accountant (Person 3)

Two entry points:

  * Figures (matplotlib, 300 dpi PNG + vector PDF for the report):
        python3 src/dashboard_and_plots.py
        python3 src/dashboard_and_plots.py --results-dir results --figures-dir results/figures
  * Live demo (Streamlit): runs Person 2's DP mechanisms on the cleaned Framingham data
    in real time, so the audience can move epsilon and watch accuracy and privacy trade off.
        streamlit run src/dashboard_and_plots.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from dp_queries import (  # noqa: E402
    AGE_HISTOGRAM_EDGES,
    DEFAULT_DELTA,
    PUBLIC_BOUNDS,
    PrivacyBudgetAccountant,
    dp_age_histogram_trials,
    dp_bounded_mean_trials,
    dp_count_trials,
    dp_subset_mean_trials,
    load_framingham_data,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_FIGURES_DIR = DEFAULT_RESULTS_DIR / "figures"
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "framingham.csv"

RESULT_FILES: Dict[str, Tuple[str, str]] = {
    "baseline": ("baseline.json", "Person 1 (src/baseline_and_attack.py)"),
    "dp_stats": ("dp_stats.json", "Person 2 (src/dp_queries.py)"),
    "dp_ml": ("dp_ml.json", "Person 3 (src/dp_ml_model.py)"),
}

# Scalar SCHEMA.md queries that are plain bounded means over one column
BOUNDED_MEAN_COLUMNS: Dict[str, str] = {
    "mean_age_all": "age",
    "chd_prevalence": "TenYearCHD",
    "mean_cholesterol": "totChol",
    "mean_sys_bp": "sysBP",
}
LIVE_QUERY_IDS: Tuple[str, ...] = (
    "mean_age_all",
    "mean_age_chd",
    "chd_prevalence",
    "chd_count",
    "mean_cholesterol",
    "mean_sys_bp",
)

# Okabe-Ito colour-blind-safe palette
MECH_COLORS = {"laplace": "#0072B2", "gaussian": "#D55E00"}
MECH_LABELS = {"laplace": "Laplace (ε-DP)", "gaussian": "Analytic Gaussian ((ε, δ)-DP)"}
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
TRUE_COLOR = "#555555"

PAPER_RC = {
    "font.family": "serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.4,
    "lines.markersize": 4,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_results(results_dir: Path = DEFAULT_RESULTS_DIR) -> Dict[str, Dict[str, Any]]:
    """Load the three team JSON outputs keyed as 'baseline', 'dp_stats', 'dp_ml'."""
    results = {}
    for key, (filename, owner) in RESULT_FILES.items():
        path = Path(results_dir) / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing '{path}'. Generate it by running {owner}.")
        results[key] = json.loads(path.read_text(encoding="utf-8"))
    return results


# ---------------------------------------------------------------------------
# Paper-style figures
# ---------------------------------------------------------------------------


def _epsilon_axis(ax, label: bool = True) -> None:
    ax.set_xscale("log")
    if label:
        ax.set_xlabel("Privacy budget ε (log scale)")


def plot_linkage_attack(baseline: Dict[str, Any]) -> Figure:
    attack = baseline["linkage_attack"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6))

    steps = attack["progressive_qid_risk"]
    labels = [steps[0]["qids"][0]] + ["+ " + s["qids"][-1] for s in steps[1:]]
    bars = ax1.bar(labels, [s["unique_pct"] for s in steps], color=PALETTE[1])
    ax1.bar_label(bars, fmt="%.1f%%", fontsize=7, padding=2)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Uniquely identifiable records (%)")
    ax1.set_xlabel("Quasi-identifiers known to the attacker (cumulative)")
    ax1.set_title("(a) Re-identification risk grows with each attribute")

    k = attack["k_anonymity_distribution"]
    bars = ax2.bar(
        ["k = 1\n(unique)", "2 ≤ k ≤ 4", "k ≥ 5"],
        [k["k_eq_1"], k["k_2_to_4"], k["k_ge_5"]],
        color=[PALETTE[1], PALETTE[4], PALETTE[2]],
    )
    ax2.bar_label(bars, fontsize=7, padding=2)
    ax2.set_ylabel("Number of patient records")
    ax2.set_title(f"(b) k-anonymity on {{{', '.join(attack['quasi_identifiers'])}}}")
    ax2.margins(y=0.15)
    fig.tight_layout()
    return fig


def plot_query_utility(dp_stats: Dict[str, Any]) -> Figure:
    """DP estimate (mean of trials) with 5th-95th percentile band vs. epsilon, per query."""
    queries = dp_stats["scalar_queries"]
    n_trials = dp_stats["metadata"]["num_trials"]
    fig, axes = plt.subplots(2, 3, figsize=(7.8, 4.6))
    for ax, query in zip(axes.flat, queries.values()):
        for mech, rows in query["mechanisms"].items():
            eps = [r["epsilon"] for r in rows]
            ax.plot(eps, [r["mean_estimate"] for r in rows], marker="o",
                    color=MECH_COLORS[mech], label=MECH_LABELS[mech])
            ax.fill_between(eps, [r["p05"] for r in rows], [r["p95"] for r in rows],
                            color=MECH_COLORS[mech], alpha=0.18, linewidth=0)
        ax.axhline(query["raw_value"], color=TRUE_COLOR, ls="--", lw=0.9, label="True (non-private) value")
        _epsilon_axis(ax, label=False)
        ax.set_title(query["label"].replace(", TenYearCHD=1", ""), fontsize=7.5)
        ax.set_ylabel(query["unit"])
    for ax in axes[1]:
        ax.set_xlabel("Privacy budget ε (log scale)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"DP query releases: mean and 5th-95th percentile band over {n_trials} trials", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def plot_relative_error(dp_stats: Dict[str, Any]) -> Figure:
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    for color, query in zip(PALETTE, dp_stats["scalar_queries"].values()):
        for mech, style in (("laplace", "-"), ("gaussian", "--")):
            rows = query["mechanisms"][mech]
            ax.plot([r["epsilon"] for r in rows], [r["relative_error_pct"] for r in rows],
                    ls=style, marker="o", color=color,
                    label=query["label"] if mech == "laplace" else None)
    ax.plot([], [], color="black", ls="-", label="Laplace")
    ax.plot([], [], color="black", ls="--", label="Analytic Gaussian")
    _epsilon_axis(ax)
    ax.set_yscale("log")
    ax.set_ylabel("Relative error (%, log scale)")
    ax.set_title("Privacy-utility trade-off of statistical queries")
    ax.legend(fontsize=6, ncol=1, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout()
    return fig


def plot_dp_histogram(dp_stats: Dict[str, Any]) -> Figure:
    hist = dp_stats["histogram_query"]
    laplace = {r["epsilon"]: r for r in hist["mechanisms"]["laplace"]}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7))

    x = np.arange(len(hist["bins"]))
    width = 0.27
    ax1.bar(x - width, hist["raw_counts"], width, color=TRUE_COLOR, label="True counts")
    ax1.bar(x, laplace[0.1]["sample_dp_counts"], width, color=PALETTE[1], label="DP release, ε = 0.1")
    ax1.bar(x + width, laplace[1.0]["sample_dp_counts"], width, color=PALETTE[0], label="DP release, ε = 1.0")
    ax1.set_xticks(x, hist["bins"])
    ax1.set_yscale("log")
    ax1.set_ylim(0.3, 1e5)
    ax1.set_xlabel("Age group (years)")
    ax1.set_ylabel("Patients (log scale)")
    ax1.set_title("(a) Laplace age histogram: small cells suffer most")
    ax1.legend(frameon=False, loc="upper right")

    for mech, rows in hist["mechanisms"].items():
        ax2.plot([r["epsilon"] for r in rows], [r["mean_l1_error"] for r in rows],
                 marker="o", color=MECH_COLORS[mech], label=MECH_LABELS[mech])
    _epsilon_axis(ax2)
    ax2.set_yscale("log")
    ax2.set_ylabel("Mean L1 error (patients, log scale)")
    ax2.set_title("(b) Histogram error (parallel composition)")
    ax2.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_composition(dp_stats: Dict[str, Any]) -> Figure:
    comp = dp_stats["budget_accountant"]["composition_comparison"]
    k = comp["num_queries"]
    fig, ax = plt.subplots(figsize=(4.0, 2.9))
    ax.plot(k, comp["basic_composition_epsilon"], marker="o", color=PALETTE[1], label="Basic (sequential) composition")
    ax.plot(k, comp["advanced_composition_epsilon"], marker="s", color=PALETTE[4], label="Advanced composition")
    ax.plot(k, comp["rdp_gaussian_epsilon"], marker="^", color=PALETTE[0], label="Rényi DP (Gaussian)")
    ax.set_xlabel("Number of queries k")
    ax.set_ylabel("Total privacy loss ε")
    ax.set_title(f"Composition of k queries (ε = {comp['per_query_epsilon']}, "
                 f"δ = {comp['per_query_delta']:g} each; δ' = {comp['target_delta_prime']:g})")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_delta_sensitivity(dp_stats: Dict[str, Any]) -> Figure:
    sens = dp_stats["delta_sensitivity"]
    df = pd.DataFrame(sens["results"])
    fig, ax = plt.subplots(figsize=(4.0, 2.9))
    for color, (eps, group) in zip(PALETTE, df.groupby("epsilon")):
        ax.plot(group["delta"], group["rmse"], marker="o", color=color, label=f"ε = {eps:g}")
    ax.set_xscale("log")
    ax.set_xlabel("δ (log scale)")
    ax.set_ylabel("RMSE (years)")
    query_label = dp_stats["scalar_queries"][sens["query_id"]]["label"]
    ax.set_title(f"Gaussian mechanism: effect of δ on\n{query_label}")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_budget_filter(dp_stats: Dict[str, Any]) -> Figure:
    demo = dp_stats["budget_accountant"]["filter_demo"]
    log = demo["query_log"]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    for entry in log:
        ax.bar(entry["step"], entry["cumulative_epsilon"], color=PALETTE[2], width=0.6)
        if entry["status"] == "blocked":
            ax.bar(entry["step"], entry["epsilon_cost"], bottom=entry["cumulative_epsilon"], width=0.6,
                   color="white", edgecolor=PALETTE[1], hatch="///")
    ax.axhline(demo["budget_limit_epsilon"], color=PALETTE[1], ls="--", lw=1)
    ax.bar(0, 0, color=PALETTE[2], label="ε spent (executed)")
    ax.bar(0, 0, color="white", edgecolor=PALETTE[1], hatch="///", label="Requested ε (blocked)")
    ax.plot([], [], color=PALETTE[1], ls="--", label=f"Budget limit ε = {demo['budget_limit_epsilon']:g}")
    ax.set_xticks(
        [e["step"] for e in log],
        [f"{e['query_name']}\n({e['mechanism']}{', ∥' if e['composition'] == 'parallel' else ''})" for e in log],
        rotation=35, ha="right", fontsize=6,
    )
    ax.set_xlim(0.4, len(log) + 0.6)
    ax.set_ylabel("Cumulative ε")
    ax.set_title("Privacy budget filter: queries are blocked before touching the data")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return fig


def plot_ml_tradeoff(dp_ml: Dict[str, Any]) -> Figure:
    base = dp_ml["baseline_model"]
    models = dp_ml["dp_models"]
    eps = [m["achieved_epsilon"] for m in models]
    metrics = (("roc_auc", "ROC-AUC"), ("balanced_accuracy", "Balanced accuracy"), ("f1_macro", "Macro F1"))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, (key, label) in zip(axes, metrics):
        ax.errorbar(eps, [m[key] for m in models], yerr=[m[f"{key}_std"] for m in models],
                    marker="o", capsize=2.5, color=PALETTE[0], label="DP-SGD")
        ax.axhline(base[key], color=TRUE_COLOR, ls="--", lw=1, label="Non-private baseline")
        ax.axhspan(base[key] - base[f"{key}_std"], base[key] + base[f"{key}_std"], color=TRUE_COLOR, alpha=0.12)
        if key != "f1_macro":
            ax.axhline(0.5, color=PALETTE[1], ls=":", lw=0.9, label="Chance")
        _epsilon_axis(ax)
        ax.set_title(label)
    axes[0].legend(frameon=False, loc="lower right")
    meta = dp_ml["metadata"]
    fig.suptitle(f"DP-SGD on Framingham (δ = {meta['delta']:g}, C = {meta['clipping_norm_C']}, "
                 f"{meta['epochs']} epochs, mean ± std over {meta['num_seeds']} seeds)", fontsize=9)
    fig.tight_layout()
    return fig


def plot_moments_accountant(dp_ml: Dict[str, Any]) -> Figure:
    curve = dp_ml["accountant_epochs_curve"]
    fig, ax = plt.subplots(figsize=(4.0, 2.9))
    ax.plot(curve["epochs"], curve["strong_composition_eps"], marker="s", color=PALETTE[1], label="Strong composition")
    ax.plot(curve["epochs"], curve["moments_rdp_eps"], marker="o", color=PALETTE[0], label="Moments accountant (RDP)")
    ax.set_xlabel("Epochs")
    ax.set_ylabel("ε spent")
    ax.set_title(f"Privacy loss during training (σ = {curve['noise_multiplier_sigma']:.3g}, "
                 f"q = {curve['sample_rate_q']:.3f}, δ = {curve['delta']:g})")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_hyperparameters(dp_ml: Dict[str, Any]) -> Figure:
    hp = dp_ml["hyperparameter_effects"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for ax, rows, key, xlabel, base in (
        (ax1, hp["clipping_norm"], "clipping_norm_C", "Clipping norm C", 10),
        (ax2, hp["lot_size"], "lot_size_L", "Lot size L", 2),
    ):
        ax.errorbar([r[key] for r in rows], [r["roc_auc"] for r in rows],
                    yerr=[r["roc_auc_std"] for r in rows], marker="o", capsize=2.5, color=PALETTE[0])
        ax.set_xscale("log", base=base)
        ax.set_xticks([r[key] for r in rows], [f"{r[key]:g}" for r in rows])
        ax.minorticks_off()
        ax.set_xlabel(xlabel)
        ax.set_ylabel("ROC-AUC")
    ax1.set_title("(a) Effect of clipping norm")
    ax2.set_title("(b) Effect of lot size")
    fig.suptitle(f"DP-SGD hyper-parameters at fixed ε = {hp['target_epsilon']:g}, δ = {hp['delta']:g}", fontsize=9)
    fig.tight_layout()
    return fig


FIGURES: Tuple[Tuple[str, Callable[[Dict[str, Any]], Figure], str], ...] = (
    ("fig1_linkage_attack", plot_linkage_attack, "baseline"),
    ("fig2_query_utility", plot_query_utility, "dp_stats"),
    ("fig3_relative_error", plot_relative_error, "dp_stats"),
    ("fig4_dp_histogram", plot_dp_histogram, "dp_stats"),
    ("fig5_composition", plot_composition, "dp_stats"),
    ("fig6_delta_sensitivity", plot_delta_sensitivity, "dp_stats"),
    ("fig7_budget_filter", plot_budget_filter, "dp_stats"),
    ("fig8_ml_tradeoff", plot_ml_tradeoff, "dp_ml"),
    ("fig9_moments_accountant", plot_moments_accountant, "dp_ml"),
    ("fig10_dpsgd_hyperparameters", plot_hyperparameters, "dp_ml"),
)


def make_figure(name: str, results: Dict[str, Dict[str, Any]]) -> Figure:
    for fig_name, plot_fn, source in FIGURES:
        if fig_name == name:
            with plt.rc_context(PAPER_RC):
                return plot_fn(results[source])
    raise KeyError(f"Unknown figure: {name!r}")


def generate_all_figures(
    results: Dict[str, Dict[str, Any]],
    out_dir: Path = DEFAULT_FIGURES_DIR,
    formats: Sequence[str] = ("png", "pdf"),
) -> List[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, _, _ in FIGURES:
        fig = make_figure(name, results)
        with plt.rc_context(PAPER_RC):
            for fmt in formats:
                path = out_dir / f"{name}.{fmt}"
                fig.savefig(path, dpi=300)
                written.append(path)
        plt.close(fig)
    return written


# ---------------------------------------------------------------------------
# Live DP queries (Person 2 mechanisms on the cleaned data)
# ---------------------------------------------------------------------------


def live_query_draws(
    df: pd.DataFrame,
    query_id: str,
    epsilon: float,
    mechanism: str,
    delta: float = DEFAULT_DELTA,
    num_draws: int = 1,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[float, np.ndarray]:
    """Return (true value, `num_draws` independent DP releases) for a scalar SCHEMA.md query."""
    chd = df["TenYearCHD"].to_numpy() == 1
    if query_id == "chd_count":
        return float(chd.sum()), dp_count_trials(chd, epsilon, mechanism, delta, num_draws, rng)
    if query_id == "mean_age_chd":
        bounds = PUBLIC_BOUNDS["age"]
        ages = df["age"].to_numpy(dtype=float)
        true_value = float(np.clip(ages[chd], *bounds).mean())
        return true_value, dp_subset_mean_trials(ages, chd, bounds, epsilon, mechanism, delta, num_draws, rng)

    column = BOUNDED_MEAN_COLUMNS[query_id]
    bounds = PUBLIC_BOUNDS[column]
    values = df[column].to_numpy(dtype=float)
    true_value = float(np.clip(values, *bounds).mean())
    return true_value, dp_bounded_mean_trials(values, bounds, epsilon, mechanism, delta, num_draws, rng)


# ---------------------------------------------------------------------------
# Streamlit dashboard
# ---------------------------------------------------------------------------


def run_dashboard() -> None:
    import plotly.graph_objects as go
    import streamlit as st

    st.set_page_config(page_title="CardioDP — Differential Privacy Live Demo", layout="wide")
    results = st.cache_data(load_results)(DEFAULT_RESULTS_DIR)
    use_synthetic = not DEFAULT_DATA_PATH.exists()
    df, is_synthetic = st.cache_data(load_framingham_data)(DEFAULT_DATA_PATH, use_synthetic=use_synthetic)
    query_labels = {qid: q["label"] for qid, q in results["dp_stats"]["scalar_queries"].items()}
    query_units = {qid: q["unit"] for qid, q in results["dp_stats"]["scalar_queries"].items()}
    epsilon_options = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
    delta_options = [1e-5, 1e-4, 1e-3]

    def show(fig: Figure) -> None:
        st.pyplot(fig, width="content")
        plt.close(fig)

    st.title("CardioDP — Privacy-Preserving Healthcare Analytics")
    st.caption(
        f"Framingham Heart Study · {len(df):,} cleaned patient records"
        + (" · SYNTHETIC fallback data (data/framingham.csv not found)" if is_synthetic else "")
    )

    tab_attack, tab_live, tab_budget, tab_utility, tab_ml = st.tabs(
        ["1 · Linkage attack", "2 · Live DP query", "3 · Privacy budget", "4 · Query utility", "5 · DP-SGD model"]
    )

    with tab_attack:
        attack = results["baseline"]["linkage_attack"]
        st.subheader("Why anonymisation alone is not enough")
        st.write(
            "Names were removed, but an attacker who knows a few ordinary facts about a patient "
            f"({', '.join(attack['quasi_identifiers'])}) can still single that patient out "
            "and read their 10-year CHD outcome."
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Records unique on these attributes", f"{attack['unique_records_pct']:.2f}%")
        c2.metric("CHD patients re-identified",
                  f"{attack['chd_patients_reidentified_count']} ({attack['chd_patients_reidentified_pct']:.1f}%)")
        c3.metric("Records with k ≥ 5", f"{attack['k_anonymity_distribution']['k_ge_5']}")
        show(make_figure("fig1_linkage_attack", results))
        st.markdown("**Examples of exposed records**")
        st.dataframe(pd.DataFrame(attack["sample_vulnerable_records"]), hide_index=True)

    with tab_live:
        st.subheader("Ask a question, get a differentially private answer")
        c1, c2 = st.columns([1, 2])
        with c1:
            query_id = st.selectbox("Query", LIVE_QUERY_IDS + ("age_histogram",),
                                    format_func=lambda q: query_labels.get(q, "Age Distribution Histogram"))
            mechanism = st.radio("Mechanism", ("laplace", "gaussian"), format_func=MECH_LABELS.get)
            epsilon = st.select_slider("Privacy budget ε (smaller = more private)", epsilon_options, value=1.0)
            delta = st.select_slider("δ (Gaussian only)", delta_options, value=DEFAULT_DELTA,
                                     format_func=lambda d: f"{d:g}", disabled=mechanism == "laplace")
            if st.button("Release a new answer"):
                st.session_state.live_seed = st.session_state.get("live_seed", 0) + 1
        rng = np.random.default_rng(st.session_state.get("live_seed", 0))

        with c2:
            if query_id == "age_histogram":
                raw_counts, _ = np.histogram(df["age"].to_numpy(dtype=float), bins=AGE_HISTOGRAM_EDGES)
                draws = dp_age_histogram_trials(df["age"].to_numpy(dtype=float), epsilon, mechanism, delta, 500, rng)
                bins = results["dp_stats"]["histogram_query"]["bins"]
                fig = go.Figure([
                    go.Bar(name="True counts", x=bins, y=raw_counts, marker_color=TRUE_COLOR),
                    go.Bar(name="DP release", x=bins, y=draws[0], marker_color=MECH_COLORS[mechanism],
                           error_y=dict(type="data", array=draws.std(axis=0))),
                ])
                fig.update_layout(barmode="group", yaxis_title="Patients", height=420,
                                  title="Error bars: noise std over 500 releases")
                st.plotly_chart(fig, width="stretch")
                st.metric("Mean L1 error over 500 releases",
                          f"{np.abs(draws - raw_counts).sum(axis=1).mean():.1f} patients")
            else:
                true_value, draws = live_query_draws(df, query_id, epsilon, mechanism, delta, 1000, rng)
                unit = query_units[query_id]
                m1, m2, m3 = st.columns(3)
                m1.metric("True answer (never released)", f"{true_value:.4g} {unit}")
                m2.metric("DP answer released", f"{draws[0]:.4g} {unit}", f"{draws[0] - true_value:+.3g}",
                          delta_color="off")
                m3.metric("Typical error (MAE)", f"{np.abs(draws - true_value).mean():.3g} {unit}")
                fig = go.Figure(go.Histogram(x=draws, nbinsx=60, marker_color=MECH_COLORS[mechanism],
                                             name="DP releases"))
                fig.add_vline(x=true_value, line_dash="dash", line_color="black", annotation_text="true value")
                fig.update_layout(height=380, xaxis_title=unit, yaxis_title="Releases", showlegend=False,
                                  title="What 1,000 independent releases would look like")
                st.plotly_chart(fig, width="stretch")

    with tab_budget:
        st.subheader("A privacy budget filter in action")
        st.write("Every query spends part of a fixed budget. Once it would be exceeded, "
                 "the accountant blocks the query before it touches the data.")
        c1, c2, c3 = st.columns(3)
        limit_eps = c1.number_input("Total ε budget", min_value=0.5, max_value=20.0, value=5.0, step=0.5)
        limit_delta = c2.select_slider("Total δ budget", delta_options, value=1e-3, format_func=lambda d: f"{d:g}")
        c3.write("")
        reset = c3.button("Reset budget")
        limits = (float(limit_eps), float(limit_delta))
        if reset or st.session_state.get("budget_limits") != limits:
            st.session_state.accountant = PrivacyBudgetAccountant(*limits)
            st.session_state.budget_limits = limits
            st.session_state.budget_rng = np.random.default_rng()
        accountant: PrivacyBudgetAccountant = st.session_state.accountant

        with st.form("budget_query"):
            f1, f2, f3 = st.columns(3)
            q_id = f1.selectbox("Query", LIVE_QUERY_IDS, format_func=query_labels.get)
            q_mech = f2.radio("Mechanism", ("laplace", "gaussian"), format_func=MECH_LABELS.get, horizontal=True)
            q_eps = f3.number_input("ε for this query", min_value=0.05, max_value=10.0, value=1.0, step=0.05)
            submitted = st.form_submit_button("Run query")
        if submitted:
            q_delta = DEFAULT_DELTA if q_mech == "gaussian" else 0.0
            rng = st.session_state.budget_rng
            answer = accountant.execute(
                q_id, q_mech, float(q_eps), q_delta,
                lambda: live_query_draws(df, q_id, float(q_eps), q_mech, DEFAULT_DELTA, 1, rng)[1][0],
                raise_on_exceed=False,
            )
            if answer is None:
                st.error(f"Blocked: {query_labels[q_id]} at ε = {q_eps:g} would exceed the budget.")
            else:
                st.success(f"{query_labels[q_id]} = {answer:.4g} {query_units[q_id]}")

        remaining_eps, remaining_delta = accountant.remaining_budget()
        st.progress(min(1.0, accountant.spent_epsilon / accountant.max_epsilon),
                    text=f"ε spent {accountant.spent_epsilon:.2f} / {accountant.max_epsilon:g} · "
                         f"δ spent {accountant.spent_delta:g} / {accountant.max_delta:g} · "
                         f"ε remaining {remaining_eps:.2f}")
        if accountant.log:
            st.dataframe(pd.DataFrame([asdict(e) for e in accountant.log]), hide_index=True)
        with st.expander("Pre-computed scripted run (Person 2)"):
            show(make_figure("fig7_budget_filter", results))

    with tab_utility:
        st.subheader("Privacy-utility trade-off of statistical queries")
        show(make_figure("fig2_query_utility", results))
        show(make_figure("fig3_relative_error", results))
        show(make_figure("fig4_dp_histogram", results))
        c1, c2 = st.columns(2)
        with c1:
            show(make_figure("fig5_composition", results))
        with c2:
            show(make_figure("fig6_delta_sensitivity", results))

    with tab_ml:
        st.subheader("Training a heart-disease model with DP-SGD (Abadi et al., 2016)")
        base = results["dp_ml"]["baseline_model"]
        models = {m["target_epsilon"]: m for m in results["dp_ml"]["dp_models"]}
        target = st.select_slider("Target ε for DP-SGD", list(models), value=1.0 if 1.0 in models else list(models)[0])
        chosen = models[target]
        m1, m2, m3 = st.columns(3)
        for col, key, label in ((m1, "roc_auc", "ROC-AUC"), (m2, "balanced_accuracy", "Balanced accuracy"),
                                (m3, "f1_macro", "Macro F1")):
            col.metric(f"{label} (ε = {chosen['achieved_epsilon']:.3g})", f"{chosen[key]:.3f}",
                       f"{chosen[key] - base[key]:+.3f} vs. non-private {base[key]:.3f}")
        st.caption(f"Noise multiplier σ = {chosen['noise_multiplier_sigma']:.3g}, {chosen['epochs']} epochs, "
                   f"δ = {chosen['delta']:g}")
        show(make_figure("fig8_ml_tradeoff", results))
        c1, c2 = st.columns(2)
        with c1:
            show(make_figure("fig9_moments_accountant", results))
        with c2:
            show(make_figure("fig10_dpsgd_hyperparameters", results))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Person 4 — Generate paper-style figures from the CardioDP result JSONs. "
                    "For the live demo run: streamlit run src/dashboard_and_plots.py"
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"], choices=["png", "pdf", "svg"])
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    written = generate_all_figures(load_results(args.results_dir), args.figures_dir, args.formats)
    print(f"Wrote {len(written)} figure files to {args.figures_dir}")
    for path in written:
        print(f"  {path.name}")
    return 0


def _running_in_streamlit() -> bool:
    try:
        from streamlit.runtime import exists
    except ImportError:
        return False
    return exists()


if __name__ == "__main__":
    if _running_in_streamlit():
        run_dashboard()
    else:
        raise SystemExit(main())
