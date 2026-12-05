#!/usr/bin/env python3
"""Analyze results/experiments.db and export 300 DPI Spanish figures, LaTeX tables, and summary_report.md."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy import stats

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.db import get_connection
from src.m1_ingest import load_config
from src.m4_evaluator import TagMetrics, aggregate_metrics

# Okabe-Ito colorblind-safe palette
OKABE_ITO = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#7F7F7F",
}

CONFIG_ORDER = [
    ("Qwen2.5-3B-Instruct", "free", "3B Libre"),
    ("Qwen2.5-3B-Instruct", "gbnf", "3B GBNF"),
    ("Qwen2.5-7B-Instruct", "free", "7B Libre"),
    ("Qwen2.5-7B-Instruct", "gbnf", "7B GBNF"),
]

LOGSOURCE_CATEGORIES = [
    "process_creation",
    "registry_event",
    "file_event",
    "powershell",
    "network_connection",
    "dns_query",
    "webserver",
    "otra/ninguna",
]


def setup_matplotlib_style() -> None:
    """Configure clean academic serif styling."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "grid.color": "#CCCCCC",
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def escape_latex(text: str) -> str:
    """Escape LaTeX special characters."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out = str(text)
    for k, v in replacements.items():
        out = out.replace(k, v)
    return out


def compute_iqr(series: pd.Series) -> Tuple[float, float, float, float]:
    """Return (median, q25, q75, iqr)."""
    if series.empty:
        return 0.0, 0.0, 0.0, 0.0
    q25 = float(series.quantile(0.25))
    med = float(series.quantile(0.50))
    q75 = float(series.quantile(0.75))
    return med, q25, q75, q75 - q25


def aggregate_df_metrics(df: pd.DataFrame, prefix: str) -> Dict[str, float]:
    """Aggregate exact_ or parent_ metrics from a runs_main slice."""
    items = [
        TagMetrics(
            tp=int(row[f"{prefix}_tp"]),
            fp=int(row[f"{prefix}_fp"]),
            fn=int(row[f"{prefix}_fn"]),
            precision=float(row[f"{prefix}_precision"]),
            recall=float(row[f"{prefix}_recall"]),
            f1=float(row[f"{prefix}_f1"]),
        )
        for _, row in df.iterrows()
    ]
    return aggregate_metrics(items)


def mcnemar_exact_pvalue(a_ok: np.ndarray, b_ok: np.ndarray) -> Tuple[int, int, float]:
    """Exact two-sided McNemar test on paired binary outcomes."""
    b_01 = int(np.sum((a_ok == 0) & (b_ok == 1)))
    b_10 = int(np.sum((a_ok == 1) & (b_ok == 0)))
    n_disc = b_01 + b_10
    if n_disc == 0:
        return b_01, b_10, 1.0
    pval = float(
        stats.binomtest(min(b_01, b_10), n=n_disc, p=0.5, alternative="two-sided").pvalue
    )
    return b_01, b_10, pval


def safe_wilcoxon(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Paired Wilcoxon signed-rank test handling zero-difference edge cases."""
    diff = x - y
    if len(diff) == 0 or np.allclose(diff, 0.0):
        return 0.0, 1.0
    res = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def load_tables(db_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with get_connection(db_path) as conn:
        cases_df = pd.read_sql_query("SELECT * FROM cases ORDER BY case_id", conn)
        main_df = pd.read_sql_query(
            """
            SELECT r.*, c.source, c.token_count, c.ground_truth_tags, c.clean_text
            FROM runs_main r
            JOIN cases c ON r.case_id = c.case_id
            ORDER BY r.model, r.mode, r.case_id
            """,
            conn,
        )
        stab_df = pd.read_sql_query(
            "SELECT * FROM runs_stability ORDER BY model, mode, case_id, repeat_idx",
            conn,
        )
        ablation_df = pd.read_sql_query(
            "SELECT * FROM runs_ablation ORDER BY case_id, attempt_k",
            conn,
        )
    return cases_df, main_df, stab_df, ablation_df


# ---------------------------------------------------------------------------
# Figure Generators (Spanish labels, 300 DPI, serif font, no text overlap)
# ---------------------------------------------------------------------------


def plot_fig4_1_experimental_grid(
    cases_df: pd.DataFrame,
    main_df: pd.DataFrame,
    stab_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Visual grid of executed runs across Block 1, Block 2, and Ablation."""
    fig, axes = plt.subplots(
        1, 3, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [4.2, 2.8, 1.5]}
    )
    case_ids = list(cases_df["case_id"])
    case_idx = {cid: i for i, cid in enumerate(case_ids)}

    # Panel 1: Main benchmark (4 configs x 100 cases)
    mat_main = np.full((len(CONFIG_ORDER), len(case_ids)), np.nan)
    for row_i, (model, mode, _) in enumerate(CONFIG_ORDER):
        sub = main_df[(main_df["model"] == model) & (main_df["mode"] == mode)]
        for _, r in sub.iterrows():
            if r["case_id"] in case_idx:
                mat_main[row_i, case_idx[r["case_id"]]] = int(r["is_compilable"])

    cmap_bin = matplotlib.colors.ListedColormap([OKABE_ITO["vermilion"], OKABE_ITO["green"]])
    cmap_bin.set_bad(color="#E8E8E8")
    axes[0].imshow(mat_main, aspect="auto", cmap=cmap_bin, vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_yticks(range(len(CONFIG_ORDER)))
    axes[0].set_yticklabels([c[2] for c in CONFIG_ORDER])
    axes[0].set_xlabel("Índice de caso del benchmark (1-100)")
    axes[0].set_title(f"Bloque 1: Principal ({len(main_df)} corridas)", fontsize=10)
    axes[0].grid(False)

    # Panel 2: Stability runs (4 configs x 60 slots)
    stab_cases = sorted(stab_df["case_id"].unique()) if not stab_df.empty else []
    slots = [(cid, rep) for cid in stab_cases for rep in (1, 2, 3)]
    slot_idx = {s: i for i, s in enumerate(slots)}
    mat_stab = np.full((len(CONFIG_ORDER), max(len(slots), 1)), np.nan)
    for row_i, (model, mode, _) in enumerate(CONFIG_ORDER):
        sub = stab_df[(stab_df["model"] == model) & (stab_df["mode"] == mode)]
        for _, r in sub.iterrows():
            key = (r["case_id"], int(r["repeat_idx"]))
            if key in slot_idx:
                mat_stab[row_i, slot_idx[key]] = int(r["is_compilable"])
    axes[1].imshow(mat_stab, aspect="auto", cmap=cmap_bin, vmin=0, vmax=1, interpolation="nearest")
    axes[1].set_yticks(range(len(CONFIG_ORDER)))
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("Medición de estabilidad (20 casos x 3 rep.)")
    axes[1].set_title(f"Bloque 2: Estabilidad ({len(stab_df)} corridas)", fontsize=10)
    axes[1].grid(False)

    # Panel 3: Ablation retries (failed 7B-free cases x K=1, K=2)
    ab_cases = sorted(ablation_df["case_id"].unique()) if not ablation_df.empty else []
    mat_ab = np.full((max(len(ab_cases), 1), 2), np.nan)
    for row_i, cid in enumerate(ab_cases):
        sub = ablation_df[ablation_df["case_id"] == cid]
        for _, r in sub.iterrows():
            k_col = int(r["attempt_k"]) - 1
            if 0 <= k_col < 2:
                mat_ab[row_i, k_col] = int(r["recovered"])
    axes[2].imshow(mat_ab, aspect="auto", cmap=cmap_bin, vmin=0, vmax=1, interpolation="nearest")
    axes[2].set_xticks([0, 1])
    axes[2].set_xticklabels(["K=1", "K=2"])
    axes[2].set_ylabel("Casos fallidos (7B Libre)")
    axes[2].set_title(f"Ablación ({len(ablation_df)} reintentos)", fontsize=10)
    axes[2].grid(False)

    legend_handles = [
        Patch(facecolor=OKABE_ITO["green"], label="Compilable / Recuperado"),
        Patch(facecolor=OKABE_ITO["vermilion"], label="Fallo de validación"),
        Patch(facecolor="#E8E8E8", label="No requerido / Detenido"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.04),
    )

    total_runs = len(main_df) + len(stab_df) + len(ablation_df)
    gbnf_cr = (
        100.0 * main_df[main_df["mode"] == "gbnf"]["is_compilable"].mean()
        if not main_df[main_df["mode"] == "gbnf"].empty
        else 0.0
    )
    fig.suptitle(
        "Matriz de ejecución experimental persistida en SQLite\n"
        f"{total_runs} inferencias reales ejecutadas; GBNF alcanzó {gbnf_cr:.1f} % de compilabilidad en el Bloque 1",
        fontsize=11.5,
        y=1.04,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4_3_syntax_cascade(main_df: pd.DataFrame, out_path: Path) -> None:
    """Stacked bar chart of 3-stage validation cascade outcomes."""
    labels = []
    p_comp, p_pysigma, p_schema, p_yaml = [], [], [], []
    for model, mode, short in CONFIG_ORDER:
        sub = main_df[(main_df["model"] == model) & (main_df["mode"] == mode)]
        n = max(len(sub), 1)
        labels.append(short)
        p_comp.append(100.0 * (sub["failed_stage"] == "none").sum() / n)
        p_pysigma.append(100.0 * (sub["failed_stage"] == "pysigma").sum() / n)
        p_schema.append(100.0 * (sub["failed_stage"] == "schema").sum() / n)
        p_yaml.append(100.0 * (sub["failed_stage"] == "yaml").sum() / n)

    x = np.arange(len(labels))
    width = 0.56
    fig, ax = plt.subplots(figsize=(8.8, 5.1))

    ax.bar(x, p_comp, width, label="Compilable (CR)", color=OKABE_ITO["green"])
    ax.bar(x, p_pysigma, width, bottom=p_comp, label="Fallo en pySigma", color=OKABE_ITO["orange"])
    bot2 = np.array(p_comp) + np.array(p_pysigma)
    ax.bar(x, p_schema, width, bottom=bot2, label="Fallo de esquema", color=OKABE_ITO["sky"])
    bot3 = bot2 + np.array(p_schema)
    ax.bar(x, p_yaml, width, bottom=bot3, label="Fallo en PyYAML", color=OKABE_ITO["vermilion"])

    for i in range(len(labels)):
        segments = [
            (0.0, p_comp[i], "white"),
            (p_comp[i], p_pysigma[i], "#111111"),
            (bot2[i], p_schema[i], "#111111"),
            (bot3[i], p_yaml[i], "white"),
        ]
        for start, val, color in segments:
            if val >= 7.0:
                ax.text(
                    x[i],
                    start + val / 2.0,
                    f"{val:.1f} %",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                    color=color,
                )
        ax.text(
            x[i],
            102.0,
            f"CR = {p_comp[i]:.1f} %",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#222222",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Proporción de reglas (%)")
    ax.set_ylim(0, 114)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=4, frameon=False)

    free_min = min(p_comp[0], p_comp[2])
    gbnf_min = min(p_comp[1], p_comp[3])
    ax.set_title(
        "Resultados de la cascada de validación determinista por configuración\n"
        f"GBNF elimina los fallos estructurales (CR mínima {gbnf_min:.1f} %) frente al modo libre (CR mínima {free_min:.1f} %)",
        pad=14,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4_4_semantic_prf1(main_df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar chart of Exact Micro Precision, Recall, and F1."""
    labels = []
    prec_vals, rec_vals, f1_vals = [], [], []
    for model, mode, short in CONFIG_ORDER:
        sub = main_df[(main_df["model"] == model) & (main_df["mode"] == mode)]
        agg = aggregate_df_metrics(sub, "exact")
        labels.append(short)
        prec_vals.append(100.0 * agg["micro_precision"])
        rec_vals.append(100.0 * agg["micro_recall"])
        f1_vals.append(100.0 * agg["micro_f1"])

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.8, 5.0))

    r1 = ax.bar(x - w, prec_vals, w, label="Precisión (Exacta)", color=OKABE_ITO["blue"])
    r2 = ax.bar(x, rec_vals, w, label="Exhaustividad / Recall (Exacta)", color=OKABE_ITO["orange"])
    r3 = ax.bar(x + w, f1_vals, w, label="F1-Score (Exacta)", color=OKABE_ITO["green"])

    max_val = max(prec_vals + rec_vals + f1_vals, default=10.0)
    y_top = max(max_val * 1.45, 12.0)
    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + y_top * 0.025,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    best_idx = int(np.argmax(f1_vals))
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Puntuación micro-promediada (%)")
    ax.set_ylim(0, y_top)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, frameon=False)
    ax.set_title(
        "Desempeño semántico MITRE ATT&CK (coincidencia exacta) por configuración\n"
        f"{labels[best_idx]} lidera con {f1_vals[best_idx]:.1f} % de F1 micro exacto en los 100 casos CTI",
        pad=12,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4_5_exact_vs_parent(main_df: pd.DataFrame, out_path: Path) -> None:
    """Contrast of Exact F1 vs Parent F1 across TRAM2 and AnnoCTR."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9), sharey=True)
    corpora = [("tram2", "TRAM2 (conjunto cerrado, n=60)"), ("annoctr", "AnnoCTR (conjunto abierto, n=40)")]
    w = 0.34
    max_y = 0.0
    deltas = []

    for ax, (src, title) in zip(axes, corpora):
        labels, ex_vals, pa_vals = [], [], []
        for model, mode, short in CONFIG_ORDER:
            sub = main_df[
                (main_df["model"] == model)
                & (main_df["mode"] == mode)
                & (main_df["source"] == src)
            ]
            ex = 100.0 * aggregate_df_metrics(sub, "exact")["micro_f1"]
            pa = 100.0 * aggregate_df_metrics(sub, "parent")["micro_f1"]
            labels.append(short)
            ex_vals.append(ex)
            pa_vals.append(pa)
            deltas.append(pa - ex)
            max_y = max(max_y, ex, pa)

        x = np.arange(len(labels))
        b1 = ax.bar(x - w / 2, ex_vals, w, label="F1 Exacto (técnica / subtécnica)", color=OKABE_ITO["blue"])
        b2 = ax.bar(x + w / 2, pa_vals, w, label="F1 Técnica padre", color=OKABE_ITO["purple"])

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.5,
                    f"{h:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(title, fontsize=10)

    axes[0].set_ylabel("F1-Score micro-promediado (%)")
    axes[0].set_ylim(0, max(max_y * 1.35, 24.0))
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, leg_labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04)
    )

    avg_gain = float(np.mean(deltas)) if deltas else 0.0
    fig.suptitle(
        "Contraste de F1 Exacto frente a Técnica Padre por corpus\n"
        f"Agregar subtécnicas al nivel padre incrementa en promedio +{avg_gain:.1f} puntos de F1",
        fontsize=11.5,
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4_6_logsource_heatmap(main_df: pd.DataFrame, out_path: Path) -> None:
    """Heatmap of generated logsource categories across configurations."""
    known_cats = set(LOGSOURCE_CATEGORIES[:-1])
    rows = []
    col_labels = []
    for model, mode, short in CONFIG_ORDER:
        col_labels.append(short)
        sub = main_df[(main_df["model"] == model) & (main_df["mode"] == mode)]
        n = max(len(sub), 1)
        counts = {cat: 0 for cat in LOGSOURCE_CATEGORIES}
        for val in sub["logsource_category"]:
            cat = str(val).strip().lower() if pd.notna(val) and str(val).strip() else "otra/ninguna"
            if cat in known_cats:
                counts[cat] += 1
            else:
                counts["otra/ninguna"] += 1
        rows.append([100.0 * counts[c] / n for c in LOGSOURCE_CATEGORIES])

    mat = pd.DataFrame(rows, index=col_labels, columns=LOGSOURCE_CATEGORIES).T
    fig, ax = plt.subplots(figsize=(8.8, 5.3))
    sns.heatmap(
        mat,
        annot=True,
        fmt=".1f",
        cmap="viridis",
        linewidths=0.5,
        cbar_kws={"label": "Proporción de reglas generadas (%)"},
        ax=ax,
    )
    ax.grid(False)
    ax.set_xlabel("Configuración")
    ax.set_ylabel("Categoría logsource de Sigma")
    top_cat = mat.mean(axis=1).idxmax()
    top_pct = mat.mean(axis=1).max()
    ax.set_title(
        "Distribución de categorías logsource generadas por configuración (%)\n"
        f"La categoría '{top_cat}' predomina con una media de {top_pct:.1f} % entre configuraciones",
        pad=12,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4_7_operational_latency(
    stab_df: pd.DataFrame, main_df: pd.DataFrame, out_path: Path
) -> None:
    """Dual panel: TTFT (ms) and TPOT (ms/token) median + IQR with GBNF overhead %."""
    src_df = stab_df if not stab_df.empty else main_df
    source_label = "240 corridas de estabilidad" if not stab_df.empty else "corridas principales"

    labels, ttft_med, ttft_lo, ttft_hi = [], [], [], []
    tpot_med, tpot_lo, tpot_hi = [], [], []
    stats_map: Dict[Tuple[str, str], Tuple[float, float]] = {}

    for model, mode, short in CONFIG_ORDER:
        sub = src_df[(src_df["model"] == model) & (src_df["mode"] == mode)]
        m1, q25_1, q75_1, _ = compute_iqr(sub["ttft_ms"])
        m2, q25_2, q75_2, _ = compute_iqr(sub["tpot_ms"])
        labels.append(short)
        ttft_med.append(m1)
        ttft_lo.append(max(m1 - q25_1, 0.0))
        ttft_hi.append(max(q75_1 - m1, 0.0))
        tpot_med.append(m2)
        tpot_lo.append(max(m2 - q25_2, 0.0))
        tpot_hi.append(max(q75_2 - m2, 0.0))
        stats_map[(model, mode)] = (m1, m2)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9))
    x = np.arange(len(labels))
    colors = [OKABE_ITO["sky"], OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["vermilion"]]

    bars1 = axes[0].bar(
        x,
        ttft_med,
        yerr=[ttft_lo, ttft_hi],
        capsize=4,
        color=colors,
        width=0.55,
        error_kw={"lw": 1.2},
    )
    for i, bar in enumerate(bars1):
        top = ttft_med[i] + ttft_hi[i]
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            top + max(ttft_med + [1.0]) * 0.04,
            f"{ttft_med[i]:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("TTFT (ms, mediana e IQR)")
    axes[0].set_ylim(0, max([m + h for m, h in zip(ttft_med, ttft_hi)] + [10]) * 1.24)
    axes[0].set_title("Tiempo al primer token (TTFT)", fontsize=10)

    bars2 = axes[1].bar(
        x,
        tpot_med,
        yerr=[tpot_lo, tpot_hi],
        capsize=4,
        color=colors,
        width=0.55,
        error_kw={"lw": 1.2},
    )
    for i, bar in enumerate(bars2):
        top = tpot_med[i] + tpot_hi[i]
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            top + max(tpot_med + [1.0]) * 0.04,
            f"{tpot_med[i]:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("TPOT (ms/token, mediana e IQR)")
    axes[1].set_ylim(0, max([m + h for m, h in zip(tpot_med, tpot_hi)] + [5]) * 1.24)
    axes[1].set_title("Tiempo por token de salida (TPOT)", fontsize=10)

    def pct_diff(base: float, guided: float) -> float:
        return ((guided - base) / base) * 100.0 if base > 0 else 0.0

    oh_3b = pct_diff(
        stats_map[("Qwen2.5-3B-Instruct", "free")][1],
        stats_map[("Qwen2.5-3B-Instruct", "gbnf")][1],
    )
    oh_7b = pct_diff(
        stats_map[("Qwen2.5-7B-Instruct", "free")][1],
        stats_map[("Qwen2.5-7B-Instruct", "gbnf")][1],
    )
    fig.suptitle(
        f"Perfil de latencia operacional ({source_label}, mediana e IQR)\n"
        f"Sobrecosto de TPOT con GBNF frente al modo libre: {oh_3b:+.1f} % (3B) y {oh_7b:+.1f} % (7B)",
        fontsize=11.5,
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4_8_pareto_tradeoff(
    main_df: pd.DataFrame, stab_df: pd.DataFrame, out_path: Path
) -> None:
    """Scatter plot: Median Latency (X) vs Compilability Rate (Y), size ~ F1."""
    lat_src = stab_df if not stab_df.empty else main_df
    fig, ax = plt.subplots(figsize=(9.6, 5.5))
    colors = [OKABE_ITO["sky"], OKABE_ITO["blue"], OKABE_ITO["orange"], OKABE_ITO["green"]]

    pts = []
    for idx, (model, mode, short) in enumerate(CONFIG_ORDER):
        sub_m = main_df[(main_df["model"] == model) & (main_df["mode"] == mode)]
        sub_l = lat_src[(lat_src["model"] == model) & (lat_src["mode"] == mode)]
        cr = 100.0 * sub_m["is_compilable"].mean() if not sub_m.empty else 0.0
        f1 = 100.0 * aggregate_df_metrics(sub_m, "exact")["micro_f1"]
        med_lat = float(sub_l["total_latency_s"].median()) if not sub_l.empty else 0.0
        pts.append((short, med_lat, cr, f1))

        size = 80.0 + f1 * 42.0
        ax.scatter(
            med_lat,
            cr,
            s=size,
            color=colors[idx],
            edgecolors="#222222",
            linewidth=1.2,
            alpha=0.92,
            zorder=4,
        )

    max_x = max([p[1] for p in pts] + [1.0])
    ax.set_xlim(0, max(max_x * 1.32, 14.8))
    ax.set_ylim(-10, 118)

    label_positions = {
        "3B Libre": (4.6, 10.0),
        "3B GBNF": (0.6, 104.0),
        "7B Libre": (0.6, 66.0),
        "7B GBNF": (8.6, 66.0),
    }

    for short, med_lat, cr, f1 in pts:
        tx, ty = label_positions.get(short, (med_lat + 0.5, cr + 5.0))
        ax.annotate(
            f"{short}\n(CR={cr:.1f} %, F1={f1:.1f} %, {med_lat:.2f} s)",
            xy=(med_lat, cr),
            xytext=(tx, ty),
            textcoords="data",
            ha="left",
            va="center",
            fontsize=8.3,
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#BBBBBB", "alpha": 0.95},
            arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 0.9, "shrinkA": 2, "shrinkB": 7},
            zorder=5,
        )

    gbnf_crs = [p[2] for p in pts if "GBNF" in p[0]]
    lo_cr, hi_cr = (min(gbnf_crs), max(gbnf_crs)) if gbnf_crs else (0.0, 0.0)
    if abs(hi_cr - lo_cr) < 0.05:
        subtitle = f"Las configuraciones GBNF dominan la frontera superior con {hi_cr:.1f} % de compilabilidad"
    else:
        subtitle = (
            f"Las configuraciones GBNF dominan la frontera superior "
            f"({lo_cr:.1f} %–{hi_cr:.1f} % de compilabilidad)"
        )

    ax.set_xlabel("Latencia mediana extremo a extremo (s)")
    ax.set_ylabel("Tasa de compilabilidad CR (%)")
    ax.set_title(
        "Frontera de compromiso: latencia frente a compilabilidad (tamaño proporcional a F1)\n"
        + subtitle,
        pad=12,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fig4_9_ablation_retries(
    main_df: pd.DataFrame, ablation_df: pd.DataFrame, out_path: Path
) -> None:
    """Dual panel comparing 7B-free K=0/1/2 retries vs 7B-GBNF single-pass."""
    m7_free = main_df[
        (main_df["model"] == "Qwen2.5-7B-Instruct") & (main_df["mode"] == "free")
    ]
    m7_gbnf = main_df[
        (main_df["model"] == "Qwen2.5-7B-Instruct") & (main_df["mode"] == "gbnf")
    ]
    n_total = max(len(m7_free), 1)
    k0_ok = int(m7_free["is_compilable"].sum())

    k1_rec = set(
        ablation_df[(ablation_df["attempt_k"] == 1) & (ablation_df["recovered"] == 1)]["case_id"]
    )
    k2_rec = set(
        ablation_df[(ablation_df["attempt_k"] == 2) & (ablation_df["recovered"] == 1)]["case_id"]
    )
    cr_k0 = 100.0 * k0_ok / n_total
    cr_k1 = 100.0 * (k0_ok + len(k1_rec)) / n_total
    cr_k2 = 100.0 * (k0_ok + len(k1_rec | k2_rec)) / n_total
    cr_gbnf = 100.0 * m7_gbnf["is_compilable"].mean() if not m7_gbnf.empty else 0.0

    k1_map = (
        ablation_df[ablation_df["attempt_k"] == 1]
        .set_index("case_id")["cumulative_latency_s"]
        .to_dict()
    )
    k2_map = (
        ablation_df[ablation_df["attempt_k"] == 2]
        .set_index("case_id")["cumulative_latency_s"]
        .to_dict()
    )

    lat_k0 = float(m7_free["total_latency_s"].mean()) if not m7_free.empty else 0.0
    lat_k1_list, lat_k2_list = [], []
    for _, row in m7_free.iterrows():
        cid = row["case_id"]
        base_lat = float(row["total_latency_s"])
        if int(row["is_compilable"]) == 1:
            lat_k1_list.append(base_lat)
            lat_k2_list.append(base_lat)
        else:
            l1 = float(k1_map.get(cid, base_lat))
            lat_k1_list.append(l1)
            lat_k2_list.append(float(k2_map.get(cid, l1)))

    lat_k1 = float(np.mean(lat_k1_list)) if lat_k1_list else 0.0
    lat_k2 = float(np.mean(lat_k2_list)) if lat_k2_list else 0.0
    lat_gbnf = float(m7_gbnf["total_latency_s"].mean()) if not m7_gbnf.empty else 0.0

    labels = ["7B Libre\n(K=0)", "7B Libre\n(+K=1)", "7B Libre\n(+K=2)", "7B GBNF\n(1 paso)"]
    crs = [cr_k0, cr_k1, cr_k2, cr_gbnf]
    lats = [lat_k0, lat_k1, lat_k2, lat_gbnf]
    colors = [OKABE_ITO["vermilion"], OKABE_ITO["orange"], OKABE_ITO["sky"], OKABE_ITO["green"]]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9))
    x = np.arange(len(labels))

    b1 = axes[0].bar(x, crs, width=0.55, color=colors)
    for bar, val in zip(b1, crs):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 1.8,
            f"{val:.1f} %",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Tasa de compilabilidad acumulada (%)")
    axes[0].set_ylim(0, 115)
    axes[0].set_title("Tasa de recuperación acumulada", fontsize=10)

    b2 = axes[1].bar(x, lats, width=0.55, color=colors)
    for bar, val in zip(b2, lats):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(lats + [1.0]) * 0.03,
            f"{val:.2f} s",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Latencia acumulada media por caso (s)")
    axes[1].set_ylim(0, max(lats + [1.0]) * 1.24)
    axes[1].set_title("Latencia acumulada media", fontsize=10)

    fig.suptitle(
        "Ablación de reintentos en Qwen2.5-7B-Instruct (Modo libre con retroalimentación vs. GBNF)\n"
        f"Tras K=2 reintentos ({cr_k2:.1f} % CR, {lat_k2:.2f} s), GBNF alcanza {cr_gbnf:.1f} % CR en {lat_gbnf:.2f} s",
        fontsize=11.2,
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# LaTeX Table Generators (Spanish captions/headers, tabularx, \small, \,\%)
# ---------------------------------------------------------------------------


def write_tab4_1_dataset_summary(cases_df: pd.DataFrame, out_path: Path) -> Dict[str, Any]:
    rows = []
    stats_out: Dict[str, Any] = {}
    for label, mask in [
        ("TRAM2 (conjunto cerrado)", cases_df["source"] == "tram2"),
        ("AnnoCTR (conjunto abierto)", cases_df["source"] == "annoctr"),
        ("Total del benchmark", pd.Series(True, index=cases_df.index)),
    ]:
        sub = cases_df[mask]
        all_tags = [t for raw in sub["ground_truth_tags"] for t in json.loads(raw)]
        unique_tags = set(all_tags)
        mean_tok = float(sub["token_count"].mean()) if not sub.empty else 0.0
        med_tok = float(sub["token_count"].median()) if not sub.empty else 0.0
        rows.append(
            f"{escape_latex(label)} & {len(sub)} & {len(all_tags)} & "
            f"{len(unique_tags)} & {mean_tok:.1f} & {med_tok:.1f} \\\\"
        )
        stats_out[label] = {
            "cases": len(sub),
            "tag_instances": len(all_tags),
            "unique_techniques": len(unique_tags),
            "mean_tokens": mean_tok,
            "median_tokens": med_tok,
        }

    tex = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\small\n"
        "\\caption[Caracterización del corpus curado]{Caracterización del corpus CTI real curado (100 casos de prueba estratificados entre TRAM2 y AnnoCTR). Elaboración propia.}\n"
        "\\label{tab:dataset_summary}\n"
        "\\renewcommand{\\arraystretch}{1.25}\n"
        "\\begin{tabularx}{\\textwidth}{>{\\raggedright\\arraybackslash}X r r r r r}\n"
        "\\hline\n"
        "\\textbf{Subconjunto del corpus} & \\textbf{Casos} & \\textbf{Etiquetas ATT\\&CK} & "
        "\\textbf{Técnicas únicas} & \\textbf{Tokens prom.} & \\textbf{Tokens med.} \\\\\n"
        "\\hline\n"
        + "\n".join(rows[:-1])
        + "\n\\hline\n"
        + rows[-1]
        + "\n\\hline\n"
        "\\end{tabularx}\n"
        "\\end{table}\n"
    )
    out_path.write_text(tex, encoding="utf-8")
    return stats_out


def write_tab4_2_syntax_results(main_df: pd.DataFrame, out_path: Path) -> List[Dict[str, Any]]:
    rows = []
    summary = []
    for model, mode, short in CONFIG_ORDER:
        sub = main_df[(main_df["model"] == model) & (main_df["mode"] == mode)]
        n = max(len(sub), 1)
        cr = 100.0 * sub["is_compilable"].sum() / n
        yaml_p = 100.0 * sub["yaml_valid"].sum() / n
        schema_p = 100.0 * sub["schema_valid"].sum() / n
        pysigma_p = 100.0 * sub["pysigma_valid"].sum() / n
        schema_acc = 100.0 * sub["schema_score"].mean() if not sub.empty else 0.0
        fence_fail = (
            100.0 * ((sub["yaml_valid"] == 0) & (sub["had_markdown_fences"] == 1)).sum() / n
        )
        yaml_no_fence_fail = (
            100.0 * ((sub["yaml_valid"] == 0) & (sub["had_markdown_fences"] == 0)).sum() / n
        )
        rows.append(
            f"{escape_latex(short)} & {cr:.1f}\\,\\% & {yaml_p:.1f}\\,\\% & {schema_p:.1f}\\,\\% & "
            f"{pysigma_p:.1f}\\,\\% & {schema_acc:.1f}\\,\\% & {fence_fail:.1f}\\,\\% & {yaml_no_fence_fail:.1f}\\,\\% \\\\"
        )
        summary.append(
            {
                "config": short,
                "model": model,
                "mode": mode,
                "n": len(sub),
                "cr": cr,
                "yaml_pct": yaml_p,
                "schema_pct": schema_p,
                "pysigma_pct": pysigma_p,
                "schema_acc": schema_acc,
                "fence_fail_pct": fence_fail,
                "yaml_no_fence_fail_pct": yaml_no_fence_fail,
            }
        )

    tex = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\small\n"
        "\\caption[Resultados sintácticos y de compilabilidad]{Resultados de la cascada de validación determinista por configuración (Bloque 1, n=100 por configuración). Elaboración propia.}\n"
        "\\label{tab:syntax_results}\n"
        "\\renewcommand{\\arraystretch}{1.25}\n"
        "\\begin{tabularx}{\\textwidth}{>{\\raggedright\\arraybackslash}X r r r r r r r}\n"
        "\\hline\n"
        "\\textbf{Configuración} & \\textbf{CR} & \\textbf{PyYAML} & \\textbf{Esquema} & "
        "\\textbf{pySigma} & \\textbf{Prec. Esq.} & \\textbf{Cercas MD} & \\textbf{YAML s/cercas} \\\\\n"
        "\\hline\n"
        + "\n".join(rows)
        + "\n\\hline\n"
        "\\end{tabularx}\n"
        "\\end{table}\n"
    )
    out_path.write_text(tex, encoding="utf-8")
    return summary


def write_tab4_3_semantic_results(main_df: pd.DataFrame, out_path: Path) -> List[Dict[str, Any]]:
    rows = []
    summary = []
    for corpus_label, src_filter in [("TRAM2", "tram2"), ("AnnoCTR", "annoctr"), ("Global", None)]:
        for model, mode, short in CONFIG_ORDER:
            sub = main_df[(main_df["model"] == model) & (main_df["mode"] == mode)]
            if src_filter is not None:
                sub = sub[sub["source"] == src_filter]
            ex = aggregate_df_metrics(sub, "exact")
            pa = aggregate_df_metrics(sub, "parent")
            rows.append(
                f"{escape_latex(corpus_label)} & {escape_latex(short)} & "
                f"{100*ex['micro_precision']:.1f}\\,\\% & {100*ex['micro_recall']:.1f}\\,\\% & {100*ex['micro_f1']:.1f}\\,\\% & "
                f"{100*pa['micro_precision']:.1f}\\,\\% & {100*pa['micro_recall']:.1f}\\,\\% & {100*pa['micro_f1']:.1f}\\,\\% \\\\"
            )
            summary.append(
                {
                    "corpus": corpus_label,
                    "config": short,
                    "exact_p": 100 * ex["micro_precision"],
                    "exact_r": 100 * ex["micro_recall"],
                    "exact_f1": 100 * ex["micro_f1"],
                    "exact_macro_f1": 100 * ex["macro_f1"],
                    "parent_p": 100 * pa["micro_precision"],
                    "parent_r": 100 * pa["micro_recall"],
                    "parent_f1": 100 * pa["micro_f1"],
                    "parent_macro_f1": 100 * pa["macro_f1"],
                }
            )
        if corpus_label != "Global":
            rows.append("\\hline")

    tex = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\small\n"
        "\\caption[Resultados semánticos MITRE ATT\\&CK]{Precisión, exhaustividad (Recall) y F1 micro-promediados de etiquetas MITRE ATT\\&CK desagregados por corpus y granularidad. Elaboración propia.}\n"
        "\\label{tab:semantic_results}\n"
        "\\renewcommand{\\arraystretch}{1.25}\n"
        "\\begin{tabularx}{\\textwidth}{>{\\raggedright\\arraybackslash}X >{\\raggedright\\arraybackslash}X r r r r r r}\n"
        "\\hline\n"
        "\\textbf{Corpus} & \\textbf{Configuración} & \\textbf{P Ex.} & \\textbf{R Ex.} & \\textbf{F1 Ex.} & "
        "\\textbf{P Padre} & \\textbf{R Padre} & \\textbf{F1 Padre} \\\\\n"
        "\\hline\n"
        + "\n".join(rows)
        + "\n\\hline\n"
        "\\end{tabularx}\n"
        "\\end{table}\n"
    )
    out_path.write_text(tex, encoding="utf-8")
    return summary


def write_tab4_4_operational_results(
    stab_df: pd.DataFrame, main_df: pd.DataFrame, out_path: Path
) -> List[Dict[str, Any]]:
    src_df = stab_df if not stab_df.empty else main_df
    rows = []
    summary = []
    base_lat: Dict[str, float] = {}

    for model, mode, short in CONFIG_ORDER:
        sub = src_df[(src_df["model"] == model) & (src_df["mode"] == mode)]
        ttft_m, _, _, ttft_iqr = compute_iqr(sub["ttft_ms"])
        tpot_m, _, _, tpot_iqr = compute_iqr(sub["tpot_ms"])
        tps_m, _, _, tps_iqr = compute_iqr(sub["throughput_tps"])
        lat_m, _, _, lat_iqr = compute_iqr(sub["total_latency_s"])
        if mode == "free":
            base_lat[model] = lat_m
            oh_str = "--"
            oh_val = 0.0
        else:
            b = base_lat.get(model, 0.0)
            oh_val = ((lat_m - b) / b) * 100.0 if b > 0 else 0.0
            oh_str = f"{oh_val:+.1f}\\,\\%"
        rows.append(
            f"{escape_latex(short)} & {ttft_m:.1f} ({ttft_iqr:.1f}) & "
            f"{tpot_m:.1f} ({tpot_iqr:.1f}) & {tps_m:.1f} ({tps_iqr:.1f}) & "
            f"{lat_m:.2f} ({lat_iqr:.2f}) & {oh_str} \\\\"
        )
        summary.append(
            {
                "config": short,
                "ttft_med": ttft_m,
                "ttft_iqr": ttft_iqr,
                "tpot_med": tpot_m,
                "tpot_iqr": tpot_iqr,
                "tps_med": tps_m,
                "tps_iqr": tps_iqr,
                "lat_med": lat_m,
                "lat_iqr": lat_iqr,
                "overhead_pct": oh_val if mode == "gbnf" else None,
            }
        )

    tex = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\small\n"
        "\\caption[Métricas operacionales de inferencia]{Desempeño operacional reportado como Mediana (IQR) a partir de las 240 corridas de estabilidad del Bloque 2 y sobrecosto neto de GBNF. Elaboración propia.}\n"
        "\\label{tab:operational_results}\n"
        "\\renewcommand{\\arraystretch}{1.25}\n"
        "\\begin{tabularx}{\\textwidth}{>{\\raggedright\\arraybackslash}X r r r r r}\n"
        "\\hline\n"
        "\\textbf{Configuración} & \\textbf{TTFT (ms)} & \\textbf{TPOT (ms/t)} & "
        "\\textbf{Rendimiento (t/s)} & \\textbf{Latencia (s)} & \\textbf{Sobrecosto GBNF} \\\\\n"
        "\\hline\n"
        + "\n".join(rows)
        + "\n\\hline\n"
        "\\end{tabularx}\n"
        "\\end{table}\n"
    )
    out_path.write_text(tex, encoding="utf-8")
    return summary


def write_tab4_5_ablation_results(
    main_df: pd.DataFrame, ablation_df: pd.DataFrame, out_path: Path
) -> Dict[str, Any]:
    m7_free = main_df[
        (main_df["model"] == "Qwen2.5-7B-Instruct") & (main_df["mode"] == "free")
    ]
    m7_gbnf = main_df[
        (main_df["model"] == "Qwen2.5-7B-Instruct") & (main_df["mode"] == "gbnf")
    ]
    n_total = max(len(m7_free), 1)
    n_failed_k0 = int((m7_free["is_compilable"] == 0).sum())
    k0_ok = n_total - n_failed_k0

    a1 = ablation_df[ablation_df["attempt_k"] == 1]
    a2 = ablation_df[ablation_df["attempt_k"] == 2]
    rec_k1 = int((a1["recovered"] == 1).sum())
    rec_k2 = int((a2["recovered"] == 1).sum())
    persistent_fail = max(n_failed_k0 - rec_k1 - rec_k2, 0)

    extra_tok_k1 = int((a1["input_tokens"] + a1["output_tokens"]).sum()) if not a1.empty else 0
    extra_tok_k2 = int((a2["input_tokens"] + a2["output_tokens"]).sum()) if not a2.empty else 0

    k1_map = a1.set_index("case_id")["cumulative_latency_s"].to_dict() if not a1.empty else {}
    k2_map = a2.set_index("case_id")["cumulative_latency_s"].to_dict() if not a2.empty else {}

    l0 = float(m7_free["total_latency_s"].mean()) if not m7_free.empty else 0.0
    l1_vals, l2_vals = [], []
    for _, row in m7_free.iterrows():
        cid = row["case_id"]
        b = float(row["total_latency_s"])
        if int(row["is_compilable"]) == 1:
            l1_vals.append(b)
            l2_vals.append(b)
        else:
            v1 = float(k1_map.get(cid, b))
            l1_vals.append(v1)
            l2_vals.append(float(k2_map.get(cid, v1)))
    l1 = float(np.mean(l1_vals)) if l1_vals else 0.0
    l2 = float(np.mean(l2_vals)) if l2_vals else 0.0
    l_gbnf = float(m7_gbnf["total_latency_s"].mean()) if not m7_gbnf.empty else 0.0
    cr_gbnf = 100.0 * m7_gbnf["is_compilable"].mean() if not m7_gbnf.empty else 0.0

    rows = [
        f"7B Libre (K=0 línea base) & {k0_ok}/{n_total} ({100*k0_ok/n_total:.1f}\\,\\%) & {n_failed_k0} & 0 & {l0:.2f} \\\\",
        f"7B Libre (+K=1 reintento) & {k0_ok+rec_k1}/{n_total} ({100*(k0_ok+rec_k1)/n_total:.1f}\\,\\%) & {max(n_failed_k0-rec_k1,0)} & {extra_tok_k1:,} & {l1:.2f} \\\\",
        f"7B Libre (+K=2 reintentos) & {k0_ok+rec_k1+rec_k2}/{n_total} ({100*(k0_ok+rec_k1+rec_k2)/n_total:.1f}\\,\\%) & {persistent_fail} & {extra_tok_k1+extra_tok_k2:,} & {l2:.2f} \\\\",
        "\\hline",
        f"7B GBNF (un solo paso) & {int(m7_gbnf['is_compilable'].sum())}/{max(len(m7_gbnf),1)} ({cr_gbnf:.1f}\\,\\%) & {int((m7_gbnf['is_compilable']==0).sum())} & 0 & {l_gbnf:.2f} \\\\",
    ]

    tex = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\small\n"
        "\\caption[Ablación de reintentos en Qwen2.5-7B-Instruct]{Estudio de ablación en Qwen2.5-7B-Instruct comparando reintentos secuenciales con retroalimentación de errores (K=1, K=2) frente a decodificación guiada GBNF en un solo paso. Elaboración propia.}\n"
        "\\label{tab:ablation_results}\n"
        "\\renewcommand{\\arraystretch}{1.25}\n"
        "\\begin{tabularx}{\\textwidth}{>{\\raggedright\\arraybackslash}X r r r r}\n"
        "\\hline\n"
        "\\textbf{Estrategia} & \\textbf{Compilables (CR)} & \\textbf{Fallos persist.} & "
        "\\textbf{Tokens extra} & \\textbf{Latencia acum. (s)} \\\\\n"
        "\\hline\n"
        + "\n".join(rows)
        + "\n\\hline\n"
        "\\end{tabularx}\n"
        "\\end{table}\n"
    )
    out_path.write_text(tex, encoding="utf-8")

    return {
        "n_total": n_total,
        "failed_k0": n_failed_k0,
        "recovered_k1": rec_k1,
        "recovered_k2": rec_k2,
        "persistent_fail": persistent_fail,
        "extra_tokens_total": extra_tok_k1 + extra_tok_k2,
        "mean_lat_k0": l0,
        "mean_lat_k1": l1,
        "mean_lat_k2": l2,
        "mean_lat_gbnf": l_gbnf,
        "cr_gbnf": cr_gbnf,
    }


# ---------------------------------------------------------------------------
# Qualitative Case Extraction (Guaranteed 3 Distinct case_id values)
# ---------------------------------------------------------------------------


def select_qualitative_cases(main_df: pd.DataFrame) -> Dict[str, Optional[Dict[str, Any]]]:
    """Extract 3 distinct real qualitative cases from SQLite for Chapter 4 discussion."""
    used_case_ids: Set[str] = set()

    gbnf_7b = main_df[
        (main_df["model"] == "Qwen2.5-7B-Instruct") & (main_df["mode"] == "gbnf")
    ]
    free_7b = main_df[
        (main_df["model"] == "Qwen2.5-7B-Instruct") & (main_df["mode"] == "free")
    ]
    merged_7b = gbnf_7b.merge(free_7b, on="case_id", suffixes=("_gbnf", "_free"))

    # Case 1: Complete hit where GBNF compiles to Lucene and matches exact TTPs.
    hits = gbnf_7b[(gbnf_7b["is_compilable"] == 1) & (gbnf_7b["exact_f1"] > 0)].sort_values(
        by=["exact_f1", "exact_tp", "case_id"], ascending=[False, False, True]
    )
    case_hit = hits.iloc[0].to_dict() if not hits.empty else None
    if case_hit is not None:
        used_case_ids.add(str(case_hit["case_id"]))

    # Case 2: Typical free-mode failure resolved cleanly by GBNF on a DIFFERENT case_id.
    resolved = merged_7b[
        (~merged_7b["case_id"].isin(used_case_ids))
        & (merged_7b["is_compilable_free"] == 0)
        & (merged_7b["is_compilable_gbnf"] == 1)
    ].sort_values(
        by=["had_markdown_fences_free", "exact_f1_gbnf", "case_id"],
        ascending=[False, False, True],
    )
    if resolved.empty:
        gbnf_3b = main_df[
            (main_df["model"] == "Qwen2.5-3B-Instruct") & (main_df["mode"] == "gbnf")
        ]
        free_3b = main_df[
            (main_df["model"] == "Qwen2.5-3B-Instruct") & (main_df["mode"] == "free")
        ]
        merged_3b = gbnf_3b.merge(free_3b, on="case_id", suffixes=("_gbnf", "_free"))
        resolved = merged_3b[
            (~merged_3b["case_id"].isin(used_case_ids))
            & (merged_3b["is_compilable_free"] == 0)
            & (merged_3b["is_compilable_gbnf"] == 1)
        ].sort_values(
            by=["had_markdown_fences_free", "exact_f1_gbnf", "case_id"],
            ascending=[False, False, True],
        )
    case_resolved = resolved.iloc[0].to_dict() if not resolved.empty else None
    if case_resolved is not None:
        used_case_ids.add(str(case_resolved["case_id"]))

    # Case 3: Fine-grained technique vs sub-technique confusion on a THIRD distinct case_id.
    conf = main_df[
        (~main_df["case_id"].isin(used_case_ids))
        & (main_df["is_compilable"] == 1)
        & (main_df["parent_f1"] > main_df["exact_f1"])
    ].sort_values(by=["parent_f1", "exact_f1", "case_id"], ascending=[False, True, True])
    case_confusion = conf.iloc[0].to_dict() if not conf.empty else None

    return {
        "complete_hit": case_hit,
        "free_failure_resolved": case_resolved,
        "subtechnique_confusion": case_confusion,
    }


def write_summary_report(
    out_path: Path,
    dataset_stats: Dict[str, Any],
    syntax_summary: List[Dict[str, Any]],
    semantic_summary: List[Dict[str, Any]],
    operational_summary: List[Dict[str, Any]],
    ablation_summary: Dict[str, Any],
    main_df: pd.DataFrame,
    stab_df: pd.DataFrame,
    qualitative: Dict[str, Optional[Dict[str, Any]]],
) -> None:
    """Write complete Markdown report with exact figures, statistical tests, and 3 distinct real cases."""
    lines: List[str] = []
    lines.append("# Experimental Results Summary Report")
    lines.append("")
    lines.append("## 1. Curated Benchmark Dataset")
    lines.append("| Split | Cases | ATT&CK Tags | Unique Techniques | Mean Tokens | Median Tokens |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for label, s in dataset_stats.items():
        lines.append(
            f"| {label} | {s['cases']} | {s['tag_instances']} | {s['unique_techniques']} | "
            f"{s['mean_tokens']:.1f} | {s['median_tokens']:.1f} |"
        )

    lines.append("")
    lines.append("## 2. Syntactic and Compilation Cascade (Block 1)")
    lines.append(
        "| Configuration | N | CR (%) | PyYAML (%) | Schema (%) | pySigma (%) | "
        "Schema Acc. (%) | Markdown Fence Fail (%) | YAML Fail Without Fences (%) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in syntax_summary:
        lines.append(
            f"| {s['config']} | {s['n']} | {s['cr']:.1f} | {s['yaml_pct']:.1f} | "
            f"{s['schema_pct']:.1f} | {s['pysigma_pct']:.1f} | {s['schema_acc']:.1f} | "
            f"{s['fence_fail_pct']:.1f} | {s['yaml_no_fence_fail_pct']:.1f} |"
        )

    lines.append("")
    lines.append("## 3. Semantic MITRE ATT&CK Performance")
    lines.append(
        "| Corpus | Configuration | Exact P (%) | Exact R (%) | Exact Micro-F1 (%) | "
        "Exact Macro-F1 (%) | Parent Micro-F1 (%) | Parent Macro-F1 (%) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for s in semantic_summary:
        lines.append(
            f"| {s['corpus']} | {s['config']} | {s['exact_p']:.1f} | {s['exact_r']:.1f} | "
            f"{s['exact_f1']:.1f} | {s['exact_macro_f1']:.1f} | {s['parent_f1']:.1f} | {s['parent_macro_f1']:.1f} |"
        )

    lines.append("")
    lines.append("## 4. Operational Telemetry (Median and IQR)")
    lines.append("| Configuration | TTFT ms (IQR) | TPOT ms/tok (IQR) | Throughput t/s (IQR) | Latency s (IQR) | GBNF Overhead (%) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for s in operational_summary:
        oh = f"{s['overhead_pct']:+.1f}%" if s["overhead_pct"] is not None else "--"
        lines.append(
            f"| {s['config']} | {s['ttft_med']:.1f} ({s['ttft_iqr']:.1f}) | "
            f"{s['tpot_med']:.1f} ({s['tpot_iqr']:.1f}) | {s['tps_med']:.1f} ({s['tps_iqr']:.1f}) | "
            f"{s['lat_med']:.2f} ({s['lat_iqr']:.2f}) | {oh} |"
        )

    lines.append("")
    lines.append("## 5. Non-Parametric Statistical Tests (Free vs. GBNF)")
    for model_name in ("Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct"):
        f_df = main_df[(main_df["model"] == model_name) & (main_df["mode"] == "free")].sort_values("case_id")
        g_df = main_df[(main_df["model"] == model_name) & (main_df["mode"] == "gbnf")].sort_values("case_id")
        paired = f_df.merge(g_df, on="case_id", suffixes=("_free", "_gbnf"))
        if paired.empty:
            continue
        b01, b10, p_mcn = mcnemar_exact_pvalue(
            paired["is_compilable_free"].to_numpy(),
            paired["is_compilable_gbnf"].to_numpy(),
        )
        w_f1, p_f1 = safe_wilcoxon(
            paired["exact_f1_free"].to_numpy(),
            paired["exact_f1_gbnf"].to_numpy(),
        )
        lines.append(f"### {model_name}")
        lines.append(
            f"- **McNemar exact test (Compilability):** free=0/gbnf=1: {b01}, "
            f"free=1/gbnf=0: {b10}, two-sided p = {p_mcn:.6g}"
        )
        lines.append(
            f"- **Wilcoxon signed-rank test (Case-level Exact F1):** W = {w_f1:.2f}, p = {p_f1:.6g}"
        )
        if not stab_df.empty:
            sf = stab_df[(stab_df["model"] == model_name) & (stab_df["mode"] == "free")].sort_values(
                ["case_id", "repeat_idx"]
            )
            sg = stab_df[(stab_df["model"] == model_name) & (stab_df["mode"] == "gbnf")].sort_values(
                ["case_id", "repeat_idx"]
            )
            sp = sf.merge(sg, on=["case_id", "repeat_idx"], suffixes=("_free", "_gbnf"))
            if not sp.empty:
                w_lat, p_lat = safe_wilcoxon(
                    sp["total_latency_s_free"].to_numpy(),
                    sp["total_latency_s_gbnf"].to_numpy(),
                )
                lines.append(
                    f"- **Wilcoxon signed-rank test (Stability Latency, n={len(sp)}):** W = {w_lat:.2f}, p = {p_lat:.6g}"
                )

    lines.append("")
    lines.append("## 6. Retry Ablation Summary (Qwen2.5-7B-Instruct)")
    lines.append(f"- Initial failed cases (K=0): {ablation_summary['failed_k0']} / {ablation_summary['n_total']}")
    lines.append(f"- Recovered at K=1: {ablation_summary['recovered_k1']}")
    lines.append(f"- Recovered at K=2: {ablation_summary['recovered_k2']}")
    lines.append(f"- Persistent failures after K=2: {ablation_summary['persistent_fail']}")
    lines.append(f"- Extra retry tokens consumed: {ablation_summary['extra_tokens_total']:,}")
    lines.append(
        f"- Mean cumulative latency: K=0 {ablation_summary['mean_lat_k0']:.2f}s, "
        f"K=1 {ablation_summary['mean_lat_k1']:.2f}s, K=2 {ablation_summary['mean_lat_k2']:.2f}s "
        f"vs. Single-pass GBNF {ablation_summary['mean_lat_gbnf']:.2f}s (CR={ablation_summary['cr_gbnf']:.1f}%)"
    )

    lines.append("")
    lines.append("## 7. Qualitative Case Studies (3 Distinct Cases Extracted from SQLite)")

    lines.append("### Case 1: Complete Compilation and ATT&CK Match (GBNF)")
    c1 = qualitative.get("complete_hit")
    if c1:
        lines.append(
            f"- **Case ID:** `{c1['case_id']}` (Source: `{c1['source']}`, Model: `{c1['model']}`, Mode: `{c1['mode']}`)"
        )
        lines.append(f"- **Ground Truth Tags:** `{c1['ground_truth_tags']}`")
        lines.append(f"- **Predicted Tags:** `{c1['pred_tags']}` (Exact F1 = {c1['exact_f1']:.2f})")
        lines.append("- **Generated Sigma Rule:**")
        lines.append("```yaml")
        lines.append(str(c1["raw_output"]).strip())
        lines.append("```")
        lines.append("- **Transpiled Lucene Query:**")
        lines.append("```text")
        lines.append(str(c1["compiled_query"]).strip())
        lines.append("```")
    else:
        lines.append("No matching case found in database.")

    lines.append("")
    lines.append("### Case 2: Free-Mode Failure Resolved by GBNF")
    c2 = qualitative.get("free_failure_resolved")
    if c2:
        lines.append(
            f"- **Case ID:** `{c2['case_id']}` (Source: `{c2['source_gbnf']}`, Model: `{c2['model_gbnf']}`)"
        )
        lines.append(
            f"- **Free-Mode Failure Stage:** `{c2['failed_stage_free']}` "
            f"(had_markdown_fences={bool(c2['had_markdown_fences_free'])})"
        )
        lines.append(f"- **Free-Mode Error:** `{c2['error_message_free']}`")
        lines.append("- **Free-Mode Raw Output (truncated to 600 chars):**")
        lines.append("```text")
        lines.append(str(c2["raw_output_free"]).strip()[:600])
        lines.append("```")
        lines.append("- **GBNF Compilable Output:**")
        lines.append("```yaml")
        lines.append(str(c2["raw_output_gbnf"]).strip())
        lines.append("```")
        lines.append("- **GBNF Compiled Lucene Query:**")
        lines.append("```text")
        lines.append(str(c2["compiled_query_gbnf"]).strip())
        lines.append("```")
    else:
        lines.append("No distinct free-mode failure case found in database.")

    lines.append("")
    lines.append("### Case 3: Technique vs. Sub-Technique Granularity Confusion")
    c3 = qualitative.get("subtechnique_confusion")
    if c3:
        lines.append(
            f"- **Case ID:** `{c3['case_id']}` (Source: `{c3['source']}`, Model: `{c3['model']}`, Mode: `{c3['mode']}`)"
        )
        lines.append(f"- **Ground Truth Tags:** `{c3['ground_truth_tags']}`")
        lines.append(f"- **Predicted Tags:** `{c3['pred_tags']}`")
        lines.append(
            f"- **Scores:** Exact F1 = {c3['exact_f1']:.2f} vs. Parent F1 = {c3['parent_f1']:.2f}"
        )
        lines.append("- **CTI Excerpt:**")
        lines.append("```text")
        lines.append(str(c3["clean_text"]).strip()[:500])
        lines.append("```")
    else:
        lines.append("No distinct sub-technique confusion case found in database.")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    cfg = load_config(ROOT_DIR / "config.yaml")
    db_path = ROOT_DIR / cfg["paths"]["db_path"]
    figures_dir = ROOT_DIR / cfg["paths"]["figures_dir"]
    tables_dir = ROOT_DIR / cfg["paths"]["tables_dir"]
    summary_path = ROOT_DIR / cfg["paths"]["summary_report"]

    if not db_path.is_file():
        print(f"[analyze] Database not found at {db_path}. Run 03_run_benchmark.py first.", file=sys.stderr)
        return 1

    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    setup_matplotlib_style()

    cases_df, main_df, stab_df, ablation_df = load_tables(db_path)
    if main_df.empty:
        print("[analyze] No main runs found in SQLite. Run 03_run_benchmark.py first.", file=sys.stderr)
        return 1

    print(
        f"[analyze] Loaded cases={len(cases_df)}, main={len(main_df)}, "
        f"stability={len(stab_df)}, ablation={len(ablation_df)}"
    )

    plot_fig4_1_experimental_grid(cases_df, main_df, stab_df, ablation_df, figures_dir / "fig4_1_experimental_grid.png")
    plot_fig4_3_syntax_cascade(main_df, figures_dir / "fig4_3_syntax_cascade.png")
    plot_fig4_4_semantic_prf1(main_df, figures_dir / "fig4_4_semantic_prf1.png")
    plot_fig4_5_exact_vs_parent(main_df, figures_dir / "fig4_5_exact_vs_parent.png")
    plot_fig4_6_logsource_heatmap(main_df, figures_dir / "fig4_6_logsource_heatmap.png")
    plot_fig4_7_operational_latency(stab_df, main_df, figures_dir / "fig4_7_operational_latency.png")
    plot_fig4_8_pareto_tradeoff(main_df, stab_df, figures_dir / "fig4_8_pareto_tradeoff.png")
    plot_fig4_9_ablation_retries(main_df, ablation_df, figures_dir / "fig4_9_ablation_retries.png")
    print(f"[analyze] Saved 8 figures to {figures_dir}")

    dataset_stats = write_tab4_1_dataset_summary(cases_df, tables_dir / "tab4_1_dataset_summary.tex")
    syntax_summary = write_tab4_2_syntax_results(main_df, tables_dir / "tab4_2_syntax_results.tex")
    semantic_summary = write_tab4_3_semantic_results(main_df, tables_dir / "tab4_3_semantic_results.tex")
    operational_summary = write_tab4_4_operational_results(stab_df, main_df, tables_dir / "tab4_4_operational_results.tex")
    ablation_summary = write_tab4_5_ablation_results(main_df, ablation_df, tables_dir / "tab4_5_ablation_results.tex")
    print(f"[analyze] Saved 5 LaTeX tables to {tables_dir}")

    qualitative = select_qualitative_cases(main_df)
    write_summary_report(
        summary_path,
        dataset_stats,
        syntax_summary,
        semantic_summary,
        operational_summary,
        ablation_summary,
        main_df,
        stab_df,
        qualitative,
    )
    print(f"[analyze] Saved summary report to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
