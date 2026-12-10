"""
scripts/tv4_eval_and_plot_9x9.py — TV4: Pipeline Đánh giá & Xuất 4 Biểu đồ 300 DPI (Sudoku 9x9)
===============================================================================================
Đọc trực tiếp kết quả thực nghiệm 9x9 theo đúng Data Contract:
  - TV3: `final_inference_9x9.pkl`, `ablation_9x9.pkl`
  - TV1: `baseline_csp_9x9_results.npz` (tùy chọn kèm `baseline_csp_9x9_histories.pkl`)

Xuất tự động:
  1. `final_metrics_9x9.json` (đã kiểm định không NaN/Inf)
  2. `final_tables_9x9.md` + in bảng Markdown chuẩn dán thẳng vào Báo cáo cuối kỳ
  3. Trọn bộ 4 biểu đồ 300 DPI (`.png` và `.pdf`):
     - `fig1_accuracy_comparison.png/.pdf`
     - `fig2_easy_to_hard.png/.pdf`
     - `fig3_margin_vs_accuracy.png/.pdf`
     - `fig4_ablation_study.png/.pdf`

Cách dùng:
  # Chạy dry-run kiểm thử end-to-end với file mock .pkl/.npz đúng schema TV3 & TV1:
  python scripts/tv4_eval_and_plot_9x9.py --dry_run --output_dir /tmp/tv4_dry_run

  # Chạy đánh giá thật tại Task #14:
  python scripts/tv4_eval_and_plot_9x9.py \\
      --inference_pkl results/final_inference_9x9.pkl \\
      --ablation_pkl results/ablation_9x9.pkl \\
      --csp_npz results/baseline_csp_9x9_results.npz \\
      --output_dir results
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

# Đảm bảo import được `src.metrics` bất kể chạy từ thư mục nào
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.metrics import (
    FINAL_9X9_METHOD_ORDER,
    _extract_metric_pair,
    _safe_json_serialize,
    check_9x9_scientific_criteria,
    check_input_target_sync,
    evaluate_ablation_9x9,
    evaluate_csp_9x9_results,
    evaluate_final_inference_9x9,
    evaluate_predictions,
)


DEEP_METHODS = [
    ("arm", "TinyARM"),
    ("mdm_random", "MDM Random"),
    ("mdm_top_prob", "MDM Top-Prob"),
    ("mdm_margin", "MDM Margin"),
]


def _fmt_mean_std(metrics_dict: Dict[str, Any], key: str, fallback: Optional[str] = None, decimals: int = 2, show_std: bool = True) -> str:
    """Định dạng an toàn `mean ± std` (không NaN; ẩn `± 0.00` cho phương pháp tất định)."""
    mean_v, std_v = _extract_metric_pair(metrics_dict, key, fallback)
    mean_v = 0.0 if not np.isfinite(mean_v) else float(mean_v)
    std_v = 0.0 if not np.isfinite(std_v) else float(std_v)
    if show_std:
        return f"{mean_v:.{decimals}f} ± {std_v:.{decimals}f}"
    return f"{mean_v:.{decimals}f}"


def _merge_methods(csp_split: Dict[str, Any], inf_split: Dict[str, Any]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    merged.update(inf_split or {})
    merged.update(csp_split or {})
    return merged


def _save_fig(fig: plt.Figure, save_prefix: str) -> Dict[str, str]:
    os.makedirs(os.path.dirname(os.path.abspath(save_prefix)), exist_ok=True)
    png_path = f"{save_prefix}.png"
    pdf_path = f"{save_prefix}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"png": png_path, "pdf": pdf_path}


# ===========================================================================
# 1. Xuất 4 biểu đồ chuẩn học thuật (300 DPI — PNG & PDF)
# ===========================================================================

def plot_fig1_accuracy_comparison(
    standard_metrics: Dict[str, Dict[str, Any]],
    save_prefix: str,
) -> Dict[str, str]:
    """Fig 1: So sánh Board Accuracy & Valid Solution Rate (kèm error bar std) của 7 phương pháp."""
    labels, b_means, b_stds, v_means, v_stds = [], [], [], [], []
    for key, label, _ in FINAL_9X9_METHOD_ORDER:
        if key not in standard_metrics:
            continue
        bm, bs = _extract_metric_pair(standard_metrics[key], "board_accuracy_pct", as_percentage=True)
        vm, vs = _extract_metric_pair(standard_metrics[key], "valid_solution_rate_pct", as_percentage=True)
        labels.append(label)
        b_means.append(bm)
        b_stds.append(bs)
        v_means.append(vm)
        v_stds.append(vs)

    if not labels:
        raise ValueError("Không có dữ liệu phương pháp nào cho fig1_accuracy_comparison.")

    fig, ax = plt.subplots(figsize=(12, 5.6))
    x = np.arange(len(labels))
    w = 0.36

    bars_b = ax.bar(
        x - w / 2, b_means, yerr=b_stds, capsize=4, width=w,
        color="#2980b9", edgecolor="black", linewidth=0.8, alpha=0.92,
        label="Exact Board Accuracy (%)",
    )
    bars_v = ax.bar(
        x + w / 2, v_means, yerr=v_stds, capsize=4, width=w,
        color="#27ae60", edgecolor="black", linewidth=0.8, alpha=0.88,
        label="Valid Solution Rate (%)",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=10, fontweight="bold")
    ax.set_ylabel("Tỷ lệ (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Hình 1: Board Accuracy & Valid Solution Rate của 7 phương pháp trên Sudoku 9×9 Standard",
        fontsize=12.5, fontweight="bold", pad=12,
    )
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=10, frameon=True)

    for bars, errs in ((bars_b, b_stds), (bars_v, v_stds)):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            txt = f"{h:.1f}%" if err == 0 else f"{h:.1f}%\n±{err:.1f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + err + 1.4,
                txt,
                ha="center", va="bottom", fontsize=7.8, fontweight="bold",
            )

    plt.tight_layout()
    return _save_fig(fig, save_prefix)


def plot_fig2_easy_to_hard(
    standard_metrics: Dict[str, Dict[str, Any]],
    hard_metrics: Dict[str, Dict[str, Any]],
    save_prefix: str,
) -> Dict[str, str]:
    """Fig 2: Đối sánh suy giảm hiệu năng từ 9x9 Standard sang 9x9 Hard (nhấn mạnh MDM Margin vs. ARM)."""
    labels, std_m, std_s, hard_m, hard_s = [], [], [], [], []
    for key, label, _ in FINAL_9X9_METHOD_ORDER:
        if key in standard_metrics or key in hard_metrics:
            sm, ss = _extract_metric_pair(standard_metrics.get(key, {}), "board_accuracy_pct", as_percentage=True)
            hm, hs = _extract_metric_pair(hard_metrics.get(key, {}), "board_accuracy_pct", as_percentage=True)
            labels.append(label)
            std_m.append(sm)
            std_s.append(ss)
            hard_m.append(hm)
            hard_s.append(hs)

    if not labels:
        raise ValueError("Không có dữ liệu phương pháp nào cho fig2_easy_to_hard.")

    fig, ax = plt.subplots(figsize=(12, 5.8))
    x = np.arange(len(labels))
    w = 0.36

    b_std = ax.bar(
        x - w / 2, std_m, yerr=std_s, capsize=4, width=w,
        color="#3498db", edgecolor="black", linewidth=0.8, alpha=0.92,
        label="Standard 9×9 (In-distribution)",
    )
    b_hard = ax.bar(
        x + w / 2, hard_m, yerr=hard_s, capsize=4, width=w,
        color="#e67e22", edgecolor="black", linewidth=0.8, alpha=0.92,
        label="Hard 9×9 (Easy-to-Hard)",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=10, fontweight="bold")
    ax.set_ylabel("Exact Board Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Hình 2: Tổng quát hóa Easy-to-Hard — So sánh Sudoku 9×9 Standard vs. Hard",
        fontsize=12.5, fontweight="bold", pad=12,
    )
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=10, frameon=True)

    for idx, (bs_bar, bh_bar) in enumerate(zip(b_std, b_hard)):
        hs_val = bs_bar.get_height()
        hh_val = bh_bar.get_height()
        ax.text(
            bs_bar.get_x() + bs_bar.get_width() / 2.0,
            hs_val + std_s[idx] + 1.3,
            f"{hs_val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold",
        )
        ax.text(
            bh_bar.get_x() + bh_bar.get_width() / 2.0,
            hh_val + hard_s[idx] + 1.3,
            f"{hh_val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold",
        )
        delta = hh_val - hs_val
        top_y = max(hs_val + std_s[idx], hh_val + hard_s[idx]) + 7.2
        if abs(delta) < 1e-6:
            badge_color = "#1e8449" if hs_val >= 50.0 else "#64748b"
        else:
            badge_color = "#c0392b" if delta < -25 else "#7f8c8d"
        ax.text(
            x[idx], min(top_y, 112.5),
            f"Δ={delta:+.1f}%",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=badge_color,
        )

    plt.tight_layout()
    return _save_fig(fig, save_prefix)


def plot_fig3_margin_vs_accuracy(
    margin_bins_data: Dict[str, Any],
    std_inf_agg: Dict[str, Dict[str, Any]],
    save_prefix: str,
) -> Dict[str, str]:
    """Fig 3: 2 panel — Calibration theo 5 khoảng Margin (trái) & High (>=0.5) vs Low (<0.2) Margin (phải)."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # Panel trái: 5 bins của MDM Margin
    bin_labels = margin_bins_data.get("bin_labels", margin_bins_data.get("bins", ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]))
    accs = margin_bins_data.get("bin_accuracies_pct", [0.0] * len(bin_labels))
    counts = margin_bins_data.get("bin_counts", [0] * len(bin_labels))

    x_l = np.arange(len(bin_labels))
    bar_colors = ["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#27ae60"][:len(bin_labels)]
    bars_l = ax_l.bar(x_l, accs, width=0.55, color=bar_colors, edgecolor="black", linewidth=0.8, alpha=0.9, label="Cell Accuracy (%)")
    ax_l.plot(x_l, accs, color="#1a5276", marker="o", linewidth=2.2, markersize=7, label="Calibration Trend")
    ax_l.set_xticks(x_l)
    ax_l.set_xticklabels(bin_labels, fontsize=9.5, fontweight="bold")
    ax_l.set_xlabel("Khoảng Raw Margin |p(top-1) - p(top-2)|", fontsize=10.5, fontweight="bold")
    ax_l.set_ylabel("Cell Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax_l.set_title("Độ chính xác từng ô theo 5 khoảng Margin (MDM Margin)", fontsize=11.5, fontweight="bold")
    ax_l.set_ylim(0, 115)
    ax_l.grid(axis="y", linestyle="--", alpha=0.4)
    ax_l.legend(loc="upper left", fontsize=9.5)

    for b_idx, (b, cnt) in enumerate(zip(bars_l, counts)):
        h = b.get_height()
        cx = b.get_x() + b.get_width() / 2.0
        if b_idx < len(accs) - 1 and (accs[b_idx + 1] - h) > 20.0:
            ax_l.annotate(
                f"{h:.1f}%\n(n={cnt})",
                (cx, h),
                xytext=(-14, 10),
                textcoords="offset points",
                ha="right", va="bottom", fontsize=8, fontweight="bold",
            )
        else:
            ax_l.text(
                cx, h + 4.8,
                f"{h:.1f}%\n(n={cnt})", ha="center", va="bottom", fontsize=8, fontweight="bold",
            )

    # Panel phải: High Margin (>= 0.5) vs Low Margin (< 0.2) trên các phương pháp học sâu
    m_labels, hi_m, hi_s, lo_m, lo_s = [], [], [], [], []
    for m_key, m_lbl in DEEP_METHODS:
        if m_key not in std_inf_agg:
            continue
        hm, hs = _extract_metric_pair(std_inf_agg[m_key], "high_margin_cell_acc_pct", as_percentage=True)
        lm, ls = _extract_metric_pair(std_inf_agg[m_key], "low_margin_cell_acc_pct", as_percentage=True)
        m_labels.append(m_lbl)
        hi_m.append(hm)
        hi_s.append(hs)
        lo_m.append(lm)
        lo_s.append(ls)

    x_r = np.arange(len(m_labels))
    w = 0.35
    if m_labels:
        b_hi = ax_r.bar(
            x_r - w / 2, hi_m, yerr=hi_s, capsize=4, width=w,
            color="#27ae60", edgecolor="black", linewidth=0.8, alpha=0.92,
            label="High Margin (≥ 0.5)",
        )
        b_lo = ax_r.bar(
            x_r + w / 2, lo_m, yerr=lo_s, capsize=4, width=w,
            color="#e74c3c", edgecolor="black", linewidth=0.8, alpha=0.88,
            label="Low Margin (< 0.2)",
        )
        for bars, errs in ((b_hi, hi_s), (b_lo, lo_s)):
            for b, e in zip(bars, errs):
                h = b.get_height()
                ax_r.text(
                    b.get_x() + b.get_width() / 2.0, h + e + 1.5,
                    f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold",
                )
        ax_r.set_xticks(x_r)
        ax_r.set_xticklabels(m_labels, fontsize=9.5, fontweight="bold")

    ax_r.set_ylabel("Cell Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax_r.set_title("Đối sánh High Margin (≥ 0.5) vs. Low Margin (< 0.2)", fontsize=11.5, fontweight="bold")
    ax_r.set_ylim(0, 124)
    ax_r.grid(axis="y", linestyle="--", alpha=0.4)
    ax_r.legend(loc="upper center", ncol=2, fontsize=9.2, frameon=True)

    plt.suptitle(
        "Hình 3: Phân tích tương quan Probability Margin vs. Cell Accuracy trên Sudoku 9×9",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    return _save_fig(fig, save_prefix)


def plot_fig4_ablation_study(
    ablation_summary: Dict[str, Any],
    save_prefix: str,
) -> Dict[str, str]:
    """Fig 4: Biểu đồ 2 panel khảo sát `gumbel_scale` (trái) và `steps` (phải) của MDM Margin."""
    by_gumbel = ablation_summary.get("by_gumbel_scale", {})
    by_steps = ablation_summary.get("by_steps", {})
    if not by_gumbel and not by_steps:
        raise ValueError("Không có dữ liệu ablation cho fig4_ablation_study.")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    palette = {
        "mdm_margin": ("MDM Margin (Standard 9×9)", "#27ae60", "o"),
        "MDM Margin (Standard)": ("MDM Margin (Standard 9×9)", "#27ae60", "o"),
        "MDM Margin (Hard)": ("MDM Margin (Hard 9×9)", "#e67e22", "s"),
        "mdm_top_prob": ("MDM Top-Prob", "#2980b9", "^"),
        "mdm_random": ("MDM Random", "#e74c3c", "D"),
    }

    for m_key, param_map in by_gumbel.items():
        lbl, col, mk = palette.get(m_key, (m_key, "#34495e", "o"))
        xs = sorted(param_map.keys())
        ys = [_extract_metric_pair(param_map[x], "board_accuracy_pct", as_percentage=True)[0] for x in xs]
        es = [_extract_metric_pair(param_map[x], "board_accuracy_pct", as_percentage=True)[1] for x in xs]
        ax_l.errorbar(xs, ys, yerr=es, marker=mk, linewidth=2.2, markersize=7, capsize=4, color=col, label=lbl)
        for xv, yv in zip(xs, ys):
            ax_l.annotate(f"{yv:.1f}%", (xv, yv), textcoords="offset points", xytext=(6, 6), ha="left", fontsize=8, fontweight="bold")

    all_gs_xs = [float(x) for pm in by_gumbel.values() for x in pm.keys()]
    if all_gs_xs:
        x_span = max(all_gs_xs) - min(all_gs_xs)
        pad_l = max(0.025, x_span * 0.06)
        pad_r = max(0.065, x_span * 0.14)
        ax_l.set_xlim(min(all_gs_xs) - pad_l, max(all_gs_xs) + pad_r)
    ax_l.set_title("Ảnh hưởng của Gumbel Noise Scale (steps = 50)", fontsize=11.5, fontweight="bold")
    ax_l.set_xlabel("gumbel_scale (γ)", fontsize=10.5, fontweight="bold")
    ax_l.set_ylabel("Board Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax_l.set_ylim(0, 110)
    ax_l.grid(True, linestyle="--", alpha=0.4)
    if by_gumbel:
        ax_l.legend(fontsize=9.5, loc="best")

    for m_key, param_map in by_steps.items():
        lbl, col, mk = palette.get(m_key, (m_key, "#34495e", "o"))
        xs = sorted(param_map.keys())
        ys = [_extract_metric_pair(param_map[x], "board_accuracy_pct", as_percentage=True)[0] for x in xs]
        es = [_extract_metric_pair(param_map[x], "board_accuracy_pct", as_percentage=True)[1] for x in xs]
        ax_r.errorbar(xs, ys, yerr=es, marker=mk, linewidth=2.2, markersize=7, capsize=4, color=col, label=lbl)
        for xv, yv in zip(xs, ys):
            ax_r.annotate(f"{yv:.1f}%", (xv, yv), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, fontweight="bold")

    step_gs_vals = sorted({
        float(r["gumbel_scale"])
        for r in ablation_summary.get("runs", [])
        if r.get("axis") == "steps" and r.get("gumbel_scale") is not None
    })
    steps_gs_label = f"{step_gs_vals[0]:.1f}" if len(step_gs_vals) == 1 else "0.0"
    ax_r.set_title(f"Ảnh hưởng của số bước giải mã (gumbel_scale = {steps_gs_label})", fontsize=11.5, fontweight="bold")
    ax_r.set_xlabel("Số bước lấy mẫu (steps)", fontsize=10.5, fontweight="bold")
    ax_r.set_ylabel("Board Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax_r.set_ylim(0, 110)
    ax_r.grid(True, linestyle="--", alpha=0.4)
    if by_steps:
        ax_r.legend(fontsize=9.5, loc="best")

    plt.suptitle(
        "Hình 4: Ablation Study — Độ nhạy của MDM Margin theo gumbel_scale và steps trên Sudoku 9×9",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    return _save_fig(fig, save_prefix)


# ===========================================================================
# 2. Định dạng 3 Bảng Markdown chuẩn dán thẳng vào Báo cáo cuối kỳ
# ===========================================================================

def build_report_markdown_tables(
    std_merged: Dict[str, Dict[str, Any]],
    hard_merged: Dict[str, Dict[str, Any]],
    inf_eval: Dict[str, Any],
    ablation_eval: Optional[Dict[str, Any]] = None,
) -> str:
    """Sinh 3 bảng Markdown khớp cấu trúc `docs/draft_report_tv4.md` để dán thẳng vào báo cáo."""
    deep_keys = {"arm", "mdm_random", "mdm_top_prob", "mdm_margin"}
    lines: List[str] = [
        "# BẢNG SỐ LIỆU ĐÁNH GIÁ TỰ ĐỘNG — SUDOKU 9×9 (TV4)",
        "",
        f"*Xuất tự động lúc {time.strftime('%Y-%m-%d %H:%M:%S')} bởi `scripts/tv4_eval_and_plot_9x9.py`*",
        "",
        "## Bảng 1a. Đối sánh 7 phương pháp trên Sudoku 9×9 Standard",
        "",
        "| Phương pháp | Board Acc (%) | Valid Rate (%) | Cell Acc (%) | Blank Cell Acc (%) | Avg. Violations | Thời gian TB (s/bảng) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for key, label, _ in FINAL_9X9_METHOD_ORDER:
        if key not in std_merged:
            continue
        d = std_merged[key]
        is_deep = key in deep_keys
        lines.append(
            f"| **{label}** | {_fmt_mean_std(d, 'board_accuracy_pct', show_std=is_deep)} | "
            f"{_fmt_mean_std(d, 'valid_solution_rate_pct', show_std=is_deep)} | "
            f"{_fmt_mean_std(d, 'cell_accuracy_pct', show_std=is_deep)} | "
            f"{_fmt_mean_std(d, 'blank_cell_accuracy_pct', 'cell_accuracy_pct', show_std=is_deep)} | "
            f"{_fmt_mean_std(d, 'avg_constraint_violations', show_std=is_deep)} | "
            f"{_fmt_mean_std(d, 'solve_time_per_board', decimals=4, show_std=False)} |"
        )

    lines.extend([
        "",
        "## Bảng 1b. Đối sánh 7 phương pháp trên Sudoku 9×9 Hard (Easy-to-Hard)",
        "",
        "| Phương pháp | Board Acc (%) | Δ Std→Hard | Valid Rate (%) | Cell Acc (%) | Blank Cell Acc (%) | Avg. Violations | Thời gian TB (s/bảng) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for key, label, _ in FINAL_9X9_METHOD_ORDER:
        if key not in hard_merged:
            continue
        d = hard_merged[key]
        is_deep = key in deep_keys
        std_b = _extract_metric_pair(std_merged.get(key, {}), "board_accuracy_pct", as_percentage=True)[0]
        hard_b = _extract_metric_pair(d, "board_accuracy_pct", as_percentage=True)[0]
        delta_str = f"{hard_b - std_b:+.2f}"
        lines.append(
            f"| **{label}** | {_fmt_mean_std(d, 'board_accuracy_pct', show_std=is_deep)} | {delta_str} | "
            f"{_fmt_mean_std(d, 'valid_solution_rate_pct', show_std=is_deep)} | "
            f"{_fmt_mean_std(d, 'cell_accuracy_pct', show_std=is_deep)} | "
            f"{_fmt_mean_std(d, 'blank_cell_accuracy_pct', 'cell_accuracy_pct', show_std=is_deep)} | "
            f"{_fmt_mean_std(d, 'avg_constraint_violations', show_std=is_deep)} | "
            f"{_fmt_mean_std(d, 'solve_time_per_board', decimals=4, show_std=False)} |"
        )

    lines.extend([
        "",
        "## Bảng 2. Phân tích độ chính xác theo ngưỡng Margin (High ≥ 0.5 vs. Low < 0.2)",
        "",
        "| Tập test | Phương pháp | High Margin (≥0.5) Acc (%) | Số ô High TB | Low Margin (<0.2) Acc (%) | Số ô Low TB | Δ High-Low | Mean Margin |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for split_key, split_label in (("standard", "Standard 9×9"), ("hard", "Hard 9×9")):
        agg_split = inf_eval.get("by_split", {}).get(split_key, {}).get("aggregated", {})
        for m_key, m_lbl in DEEP_METHODS:
            if m_key not in agg_split:
                continue
            d = agg_split[m_key]
            hi_m, _ = _extract_metric_pair(d, "high_margin_cell_acc_pct", as_percentage=True)
            lo_m, _ = _extract_metric_pair(d, "low_margin_cell_acc_pct", as_percentage=True)
            hi_n, _ = _extract_metric_pair(d, "high_margin_total")
            lo_n, _ = _extract_metric_pair(d, "low_margin_total")
            mean_m, _ = _extract_metric_pair(d, "mean_margin")
            lines.append(
                f"| {split_label} | **{m_lbl}** | "
                f"{_fmt_mean_std(d, 'high_margin_cell_acc_pct', show_std=True)} | {hi_n:.1f} | "
                f"{_fmt_mean_std(d, 'low_margin_cell_acc_pct', show_std=True)} | {lo_n:.1f} | "
                f"{hi_m - lo_m:+.2f} | {mean_m:.4f} |"
            )

    if ablation_eval and ablation_eval.get("runs"):
        lines.extend([
            "",
            "## Bảng 3. Tổng hợp Ablation Study (`gumbel_scale` và `steps`)",
            "",
            "| Tập test | Trục khảo sát | Phương pháp | gumbel_scale | steps | Board Acc (%) | Valid Rate (%) | Blank Cell Acc (%) | Violations TB | Time (s/bảng) |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for run in ablation_eval["runs"]:
            lines.append(
                f"| {run.get('split', 'standard')} | {run.get('axis') or '-'} | {run['method']} | "
                f"{run['gumbel_scale']} | {run['steps']} | "
                f"{run['board_accuracy_pct']:.2f} | {run['valid_solution_rate_pct']:.2f} | "
                f"{run['blank_cell_accuracy_pct']:.2f} | {run['avg_constraint_violations']:.2f} | "
                f"{run.get('solve_time_per_board', 0.0):.4f} |"
            )

    lines.append("")
    return "\n".join(lines)


# ===========================================================================
# 3. Pipeline chính & Sinh mock đúng 100% schema TV3 / TV1 cho Dry-run
# ===========================================================================

def create_schema_exact_mock_files(mock_dir: str, num_samples: int = 20, seed: int = 42) -> Dict[str, str]:
    """Sinh 3 file mock trên đĩa đúng chính xác schema của TV1 & TV3 (`src/inference.py`, `scripts/tv1_run_csp_9x9.py`)."""
    os.makedirs(mock_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    base_9x9 = np.array([
        [5, 3, 4, 6, 7, 8, 9, 1, 2],
        [6, 7, 2, 1, 9, 5, 3, 4, 8],
        [1, 9, 8, 3, 4, 2, 5, 6, 7],
        [8, 5, 9, 7, 6, 1, 4, 2, 3],
        [4, 2, 6, 8, 5, 3, 7, 9, 1],
        [7, 1, 3, 9, 2, 4, 8, 5, 6],
        [9, 6, 1, 5, 3, 7, 2, 8, 4],
        [2, 8, 7, 4, 1, 9, 6, 3, 5],
        [3, 4, 5, 2, 8, 6, 1, 7, 9],
    ], dtype=np.int64).flatten()

    def _make_split(num_masks: int) -> Tuple[np.ndarray, np.ndarray]:
        targets = np.tile(base_9x9, (num_samples, 1))
        inputs = targets.copy()
        for i in range(num_samples):
            idx = rng.choice(81, size=num_masks, replace=False)
            inputs[i, idx] = 0
        return inputs, targets

    std_in, std_tg = _make_split(56)
    hard_in, hard_tg = _make_split(57)

    def _sim_predictions(targets: np.ndarray, inputs: np.ndarray, solve_ratio: float, cell_err_prob: float):
        preds = targets.copy()
        histories: List[List[Dict[str, Any]]] = []
        n_solve = int(round(len(targets) * solve_ratio))
        for i in range(len(targets)):
            blank_pos = np.where(inputs[i] == 0)[0]
            if i >= n_solve:
                for p in blank_pos:
                    if rng.random() < cell_err_prob:
                        preds[i, p] = int((preds[i, p] % 9) + 1)
            board = inputs[i].copy()
            h_list: List[Dict[str, Any]] = []
            for step_idx, pos in enumerate(blank_pos, start=1):
                val = int(preds[i, pos])
                is_right = val == int(targets[i, pos])
                margin = float(rng.uniform(0.55, 0.98) if is_right else rng.uniform(0.01, 0.30))
                board[pos] = val
                h_list.append({
                    "step": step_idx,
                    "unmasked_indices": [int(pos)],
                    "values": [val],
                    "margins": [round(margin, 4)],
                    "board_state": board.copy(),
                })
            histories.append(h_list)
        return preds, histories

    # 1. Mock `baseline_csp_9x9_results.npz` (khớp scripts/tv1_run_csp_9x9.py)
    ac3_std = std_in.copy()
    ac3_std[: max(1, num_samples // 20)] = std_tg[: max(1, num_samples // 20)]
    ac3_hard = hard_in.copy()

    csp_npz_path = os.path.join(mock_dir, "baseline_csp_9x9_results.npz")
    np.savez_compressed(
        csp_npz_path,
        standard_inputs=std_in,
        standard_targets=std_tg,
        standard_preds_backtracking=std_tg.copy(),
        standard_preds_mrv=std_tg.copy(),
        standard_preds_ac3=ac3_std,
        standard_solve_times=np.array([0.045, 0.008, 0.002], dtype=np.float64),
        hard_inputs=hard_in,
        hard_targets=hard_tg,
        hard_preds_backtracking=hard_tg.copy(),
        hard_preds_mrv=hard_tg.copy(),
        hard_preds_ac3=ac3_hard,
        hard_solve_times=np.array([0.320, 0.025, 0.003], dtype=np.float64),
    )

    # 2. Mock `final_inference_9x9.pkl` (khớp src/inference.py -> run_final_9x9_experiment)
    inf_payload: Dict[str, Any] = {}
    ratios_cfg = {
        "standard": {"arm": 0.65, "mdm_random": 0.10, "mdm_top_prob": 0.25, "mdm_margin": 0.85},
        "hard": {"arm": 0.25, "mdm_random": 0.05, "mdm_top_prob": 0.15, "mdm_margin": 0.55},
    }
    for split_name, (inp, tgt) in (("standard", (std_in, std_tg)), ("hard", (hard_in, hard_tg))):
        split_dict: Dict[str, Any] = {
            "inputs": inp,
            "targets": tgt,
            "arm": {},
            "mdm_random": {},
            "mdm_top_prob": {},
            "mdm_margin": {},
        }
        for m_key, base_sr in ratios_cfg[split_name].items():
            for s in (42, 123, 999):
                jitter = 0.0 if m_key == "arm" else float(rng.uniform(-0.04, 0.04))
                sr = float(np.clip(base_sr + jitter, 0.0, 1.0))
                preds, hists = _sim_predictions(tgt, inp, sr, cell_err_prob=0.32)
                total_time = float(rng.uniform(0.05, 0.12) * num_samples)
                split_dict[m_key][s] = {
                    "preds": preds,
                    "histories": hists,
                    "inputs": inp,
                    "targets": tgt,
                    "times": [total_time / num_samples] * num_samples,
                    "solve_time": round(total_time, 4),
                    "time_sec": round(total_time, 4),
                }
        inf_payload[split_name] = split_dict

    inf_pkl_path = os.path.join(mock_dir, "final_inference_9x9.pkl")
    with open(inf_pkl_path, "wb") as f:
        pickle.dump(inf_payload, f)

    # 3. Mock `ablation_9x9.pkl` (khớp src/inference.py -> run_ablation_9x9)
    ablation_payload: Dict[str, Any] = {}
    runs_list: List[Dict[str, Any]] = []
    for split_name, (inp, tgt, base_sr) in (
        ("standard", (std_in, std_tg, 0.85)),
        ("hard", (hard_in, hard_tg, 0.55)),
    ):
        method_lbl = "mdm_margin" if split_name == "standard" else "MDM Margin (Hard)"
        split_res: Dict[str, Any] = {"inputs": inp, "targets": tgt, "gumbel_scale": {}, "steps": {}}

        for gs in (0.0, 0.1, 0.2, 0.5):
            sr = float(np.clip(base_sr - 0.18 * abs(gs - 0.2), 0.0, 1.0))
            preds, hists = _sim_predictions(tgt, inp, sr, cell_err_prob=0.30)
            st_sec = round(0.08 * num_samples, 4)
            split_res["gumbel_scale"][gs] = {"preds": preds, "histories": hists, "solve_time": st_sec}
            runs_list.append({
                "method": method_lbl,
                "split": split_name,
                "axis": "gumbel_scale",
                "gumbel_scale": float(gs),
                "steps": 50,
                "sampling_mode": "multinomial",
                "preds": preds,
                "targets": tgt,
                "inputs": inp,
                "histories": hists,
                "solve_time": st_sec,
                "time_sec": st_sec,
            })

        for st in (10, 20, 50):
            sr = float(np.clip(base_sr * ((st / 50.0) ** 0.45), 0.0, 1.0))
            preds, hists = _sim_predictions(tgt, inp, sr, cell_err_prob=0.30)
            st_sec = round(0.08 * (st / 50.0) * num_samples, 4)
            split_res["steps"][st] = {"preds": preds, "histories": hists, "solve_time": st_sec}
            runs_list.append({
                "method": method_lbl,
                "split": split_name,
                "axis": "steps",
                "gumbel_scale": 0.5,
                "steps": int(st),
                "sampling_mode": "multinomial",
                "preds": preds,
                "targets": tgt,
                "inputs": inp,
                "histories": hists,
                "solve_time": st_sec,
                "time_sec": st_sec,
            })

        ablation_payload[split_name] = split_res

    ablation_payload["runs"] = runs_list
    abl_pkl_path = os.path.join(mock_dir, "ablation_9x9.pkl")
    with open(abl_pkl_path, "wb") as f:
        pickle.dump(ablation_payload, f)

    return {
        "csp_npz": csp_npz_path,
        "inference_pkl": inf_pkl_path,
        "ablation_pkl": abl_pkl_path,
    }


def run_edge_case_checks() -> None:
    """Kiểm định các trường hợp biên: 1 seed, nhóm high/low margin rỗng, thiếu khóa phụ -> 0 KeyError/NaN."""
    base = np.array([
        5, 3, 4, 6, 7, 8, 9, 1, 2,
        6, 7, 2, 1, 9, 5, 3, 4, 8,
        1, 9, 8, 3, 4, 2, 5, 6, 7,
        8, 5, 9, 7, 6, 1, 4, 2, 3,
        4, 2, 6, 8, 5, 3, 7, 9, 1,
        7, 1, 3, 9, 2, 4, 8, 5, 6,
        9, 6, 1, 5, 3, 7, 2, 8, 4,
        2, 8, 7, 4, 1, 9, 6, 3, 5,
        3, 4, 5, 2, 8, 6, 1, 7, 9,
    ], dtype=np.int64)
    inp = base.copy()
    inp[[0, 1, 2]] = 0
    targets = np.tile(base, (2, 1))
    inputs = np.tile(inp, (2, 1))

    # Trường hợp 1: tất cả margin nằm ở khoảng giữa [0.3, 0.35] -> high_margin và low_margin đều RỖNG
    mid_hist = [[{
        "step": 1,
        "unmasked_indices": [0, 1, 2],
        "values": [int(base[0]), int(base[1]), int(base[2])],
        "margins": [0.32, 0.33, 0.34],
        "board_state": base.copy(),
    }] for _ in range(2)]
    res_empty_buckets = evaluate_predictions(
        preds_2d=targets.copy(),
        targets_2d=targets,
        histories=mid_hist,
        inputs_2d=inputs,
        n_size=9, box_r=3, box_c=3,
    )
    assert res_empty_buckets["high_margin_cell_acc_pct"] == 0.0
    assert res_empty_buckets["low_margin_cell_acc_pct"] == 0.0
    assert all(np.isfinite(v) for v in res_empty_buckets.values() if isinstance(v, (int, float)))

    # Trường hợp 2: chỉ có 1 seed và chỉ lưu inputs/targets ở cấp split
    one_seed_inf = {
        "standard": {
            "inputs": inputs,
            "targets": targets,
            "mdm_margin": {
                42: {"preds": targets.copy(), "histories": mid_hist, "solve_time": 0.2},
            },
        }
    }
    eval_1seed = evaluate_final_inference_9x9(one_seed_inf, splits=("standard",))
    agg = eval_1seed["by_split"]["standard"]["aggregated"]["mdm_margin"]
    assert agg["board_accuracy_pct_mean"] == 100.0
    assert agg["board_accuracy_pct_std"] == 0.0
    assert np.isfinite(agg["high_margin_cell_acc_pct_std"])

    # Trường hợp 3: ablation_9x9 không có khóa 'runs' mà chỉ có dict lồng theo split
    nested_ablation = {
        "standard": {
            "inputs": inputs,
            "targets": targets,
            "gumbel_scale": {0.0: {"preds": targets.copy(), "solve_time": 0.1}},
            "steps": {10: {"preds": targets.copy(), "solve_time": 0.05}},
        }
    }
    eval_nested = evaluate_ablation_9x9(nested_ablation)
    assert len(eval_nested["runs"]) == 2
    assert 0.0 in eval_nested["by_gumbel_scale"]["mdm_margin"]
    assert 10 in eval_nested["by_steps"]["mdm_margin"]

    # Trường hợp 4: schema khóa alias cũ của TV3 ('random', 'top_prob', 'margin') -> tự chuẩn hóa về 'mdm_*'
    alias_inf = {
        "standard": {
            "inputs": inputs,
            "targets": targets,
            "margin": {
                42: {"preds": targets.copy(), "histories": mid_hist, "solve_time": 0.2},
            },
        }
    }
    eval_alias = evaluate_final_inference_9x9(alias_inf, splits=("standard",))
    assert "mdm_margin" in eval_alias["by_split"]["standard"]["aggregated"]
    assert "mdm_margin" in eval_alias["margin_bins"]["standard"]


def run_evaluation_and_plotting(
    inference_pkl: str,
    ablation_pkl: Optional[str],
    csp_npz: Optional[str],
    csp_histories_pkl: Optional[str],
    output_dir: str,
) -> Dict[str, Any]:
    """Chạy đầy đủ pipeline đánh giá 9x9, xuất `final_metrics_9x9.json`, bảng Markdown và 4 biểu đồ 300 DPI."""
    os.makedirs(output_dir, exist_ok=True)

    csp_eval = (
        evaluate_csp_9x9_results(csp_npz, histories_source=csp_histories_pkl, n_size=9, box_r=3, box_c=3)
        if csp_npz and os.path.isfile(csp_npz)
        else {}
    )
    sync_status = (
        check_input_target_sync(csp_npz, inference_pkl)
        if csp_npz and os.path.isfile(csp_npz)
        else {"standard": None, "hard": None}
    )
    inf_eval = evaluate_final_inference_9x9(inference_pkl, n_size=9, box_r=3, box_c=3)
    ablation_eval = (
        evaluate_ablation_9x9(ablation_pkl, n_size=9, box_r=3, box_c=3)
        if ablation_pkl and os.path.isfile(ablation_pkl)
        else None
    )
    criteria = check_9x9_scientific_criteria(csp_eval, inf_eval)

    std_inf_agg = inf_eval.get("by_split", {}).get("standard", {}).get("aggregated", {})
    hard_inf_agg = inf_eval.get("by_split", {}).get("hard", {}).get("aggregated", {})
    std_merged = _merge_methods(csp_eval.get("standard", {}), std_inf_agg)
    hard_merged = _merge_methods(csp_eval.get("hard", {}), hard_inf_agg)

    # Xuất trọn bộ 4 biểu đồ 300 DPI (cả .png và .pdf)
    fig1 = plot_fig1_accuracy_comparison(
        std_merged, save_prefix=os.path.join(output_dir, "fig1_accuracy_comparison")
    )
    fig2 = plot_fig2_easy_to_hard(
        std_merged, hard_merged, save_prefix=os.path.join(output_dir, "fig2_easy_to_hard")
    )
    std_bins = inf_eval.get("margin_bins", {}).get("standard", {})
    target_bins = std_bins.get("mdm_margin") or std_bins.get("margin")
    if not target_bins:
        raise ValueError(
            f"Không tìm thấy dữ liệu margin_bins cho 'mdm_margin'/'margin' (các khóa hiện có: {list(std_bins.keys())})."
        )
    fig3 = plot_fig3_margin_vs_accuracy(
        target_bins, std_inf_agg, save_prefix=os.path.join(output_dir, "fig3_margin_vs_accuracy")
    )
    fig4 = (
        plot_fig4_ablation_study(ablation_eval, save_prefix=os.path.join(output_dir, "fig4_ablation_study"))
        if ablation_eval
        else {}
    )

    # Xuất bảng Markdown & in ra stdout
    tables_md = build_report_markdown_tables(std_merged, hard_merged, inf_eval, ablation_eval)
    tables_path = os.path.join(output_dir, "final_tables_9x9.md")
    with open(tables_path, "w", encoding="utf-8") as f:
        f.write(tables_md)

    # Xuất JSON chuẩn (kiểm định nghiêm ngặt không NaN/Infinity)
    payload = _safe_json_serialize({
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_size": 9,
        "input_target_sync": sync_status,
        "scientific_criteria": criteria,
        "standard": std_merged,
        "hard": hard_merged,
        "margin_bins": inf_eval.get("margin_bins", {}),
        "ablation": ablation_eval,
        "figures": {
            "fig1_accuracy_comparison": fig1,
            "fig2_easy_to_hard": fig2,
            "fig3_margin_vs_accuracy": fig3,
            "fig4_ablation_study": fig4,
        },
        "tables_markdown": tables_path,
    })
    json_str = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    json_path = os.path.join(output_dir, "final_metrics_9x9.json")
    with open(json_path, "w", encoding="utf-8") as f:
        f.write(json_str)

    # Kiểm tra lại JSON đọc lên không chứa NaN/Inf
    def _reject_nan(val: str) -> None:
        raise ValueError(f"Phát hiện hằng số JSON không hợp lệ: {val}")
    json.loads(json_str, parse_constant=_reject_nan)

    print(tables_md)
    print(f"[OK] JSON metrics : {json_path}")
    print(f"[OK] Markdown tbl : {tables_path}")
    print(f"[OK] Input sync   : {sync_status}")
    print(f"[OK] Criteria     : {criteria['criterion_1_margin_gt_top_prob_gt_random']}, "
          f"{criteria['criterion_2_margin_gt_arm']}, "
          f"{criteria['criterion_3_easy_to_hard_generalization']}, "
          f"{criteria['criterion_4_high_margin_gt_low_margin']}")

    return {
        "json_path": json_path,
        "tables_path": tables_path,
        "figures": {
            "fig1_accuracy_comparison": fig1,
            "fig2_easy_to_hard": fig2,
            "fig3_margin_vs_accuracy": fig3,
            "fig4_ablation_study": fig4,
        },
        "sync_status": sync_status,
        "criteria": criteria,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TV4: Đánh giá & Xuất 4 biểu đồ 300 DPI Sudoku 9x9")
    parser.add_argument("--inference_pkl", type=str, default="results/final_inference_9x9.pkl")
    parser.add_argument("--ablation_pkl", type=str, default="results/ablation_9x9.pkl")
    parser.add_argument("--csp_npz", type=str, default="results/baseline_csp_9x9_results.npz")
    parser.add_argument("--csp_histories_pkl", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--dry_run", action="store_true", help="Chạy thử end-to-end với file mock .pkl/.npz trên thư mục tạm")
    parser.add_argument("--num_mock_samples", type=int, default=20, help="Số bảng mock mỗi tập khi chạy --dry_run")
    args = parser.parse_args()

    if args.dry_run:
        run_edge_case_checks()
        print("[OK] Vượt qua toàn bộ kiểm định biên (1 seed, high/low margin rỗng, nested schema).")
        with tempfile.TemporaryDirectory(prefix="tv4_mock_9x9_") as mock_dir:
            mock_files = create_schema_exact_mock_files(mock_dir, num_samples=args.num_mock_samples)
            out_dir = args.output_dir
            if out_dir == "results":
                out_dir = os.path.join(tempfile.gettempdir(), "tv4_dry_run_9x9")
            result = run_evaluation_and_plotting(
                inference_pkl=mock_files["inference_pkl"],
                ablation_pkl=mock_files["ablation_pkl"],
                csp_npz=mock_files["csp_npz"],
                csp_histories_pkl=None,
                output_dir=out_dir,
            )
            for name, paths in result["figures"].items():
                assert os.path.isfile(paths["png"]), f"Thiếu {name}.png"
                assert os.path.isfile(paths["pdf"]), f"Thiếu {name}.pdf"
            print(f"[OK] Dry-run hoàn tất 100%! Đã xác minh đủ JSON + 4 cặp biểu đồ PNG/PDF 300 DPI tại: {out_dir}")
    else:
        run_evaluation_and_plotting(
            inference_pkl=args.inference_pkl,
            ablation_pkl=args.ablation_pkl if os.path.isfile(args.ablation_pkl) else None,
            csp_npz=args.csp_npz if os.path.isfile(args.csp_npz) else None,
            csp_histories_pkl=args.csp_histories_pkl,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
