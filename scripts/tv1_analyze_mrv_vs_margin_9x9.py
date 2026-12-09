# File: scripts/tv1_analyze_mrv_vs_margin_9x9.py
# Phụ trách: TV1 — Task #13: Đối sánh CSP MRV+FC vs. MDM Top Probability Margin (9x9)

import argparse
import json
import os
import pickle
import sys
import time
import numpy as np
from scipy.stats import kendalltau, spearmanr

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_csp import solve_csp
from src.interfaces import validate_step_history
from src.metrics import count_sudoku_violations


def find_gold_pkl(custom_path: str = None) -> str:
    """Tự tìm đúng 1 vị trí file gold_demo_samples_9x9.pkl trong thư mục gốc."""
    if custom_path:
        if not os.path.exists(custom_path):
            raise FileNotFoundError(f"Không tìm thấy file tại: {custom_path}")
        return custom_path

    candidates = [
        os.path.join(PROJECT_ROOT, "results", "gold_demo_samples_9x9.pkl"),
        os.path.join(PROJECT_ROOT, "data", "gold_demo_samples_9x9.pkl"),
        os.path.join(PROJECT_ROOT, "gold_demo_samples_9x9.pkl"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        "Chưa thấy file gold_demo_samples_9x9.pkl trong results\\ hoặc data\\ của repo!"
    )


def extract_sample_fields(sample: dict, idx_fallback: int):
    """Đọc linh hoạt các trường từ sample của TV3 và giữ nguyên 100% khóa gốc."""
    sample_id = sample.get("sample_id", sample.get("sample_idx", f"gold_{idx_fallback}"))
    split = str(sample.get("split", "unknown"))

    quiz_raw = sample.get("quiz", sample.get("quiz_1d", sample.get("input")))
    target_raw = sample.get("target", sample.get("solution", sample.get("target_1d")))
    if quiz_raw is None or target_raw is None:
        raise KeyError(
            f"Mẫu {sample_id} thiếu quiz/target. Các khóa hiện có của TV3: {list(sample.keys())}"
        )

    quiz = np.asarray(quiz_raw, dtype=np.int64)
    target = np.asarray(target_raw, dtype=np.int64)

    hist_margin = None
    if "margin" in sample and isinstance(sample["margin"], dict) and "history" in sample["margin"]:
        hist_margin = sample["margin"]["history"]
    elif "mdm_margin" in sample and isinstance(sample["mdm_margin"], dict) and "history" in sample["mdm_margin"]:
        hist_margin = sample["mdm_margin"]["history"]
    elif "histories" in sample and isinstance(sample["histories"], dict):
        hist_margin = sample["histories"].get("mdm_margin") or sample["histories"].get("margin")
    elif "margin_history" in sample:
        hist_margin = sample["margin_history"]

    if hist_margin is None:
        raise KeyError(
            f"Mẫu {sample_id} không tìm thấy history của MDM Margin. Các khóa hiện có: {list(sample.keys())}"
        )

    return sample_id, split, quiz, target, hist_margin


def verify_mrv_contract(
    quiz: np.ndarray, pred_mrv: np.ndarray, target: np.ndarray, hist_mrv: list, seq_len: int = 81
) -> int:
    """Kiểm định 3 điều kiện Data Contract v2 cho đầu ra của solve_csp(..., method='mrv')."""
    assert isinstance(pred_mrv, np.ndarray) and pred_mrv.shape == (seq_len,), "pred_mrv sai shape (81,)!"
    assert pred_mrv.dtype == np.int64, f"pred_mrv phải là int64, nhận được {pred_mrv.dtype}!"
    assert np.all(pred_mrv > 0), "Bảng giải MRV vẫn còn ô trống (0)!"
    assert np.array_equal(pred_mrv[quiz != 0], quiz[quiz != 0]), "MRV làm sửa đổi ô đề bài!"
    assert np.array_equal(pred_mrv, target), "MRV giải không khớp 100% với target!"

    violations = count_sudoku_violations(pred_mrv, n_size=9, box_r=3, box_c=3)
    assert violations == 0, f"Bảng giải MRV vi phạm {violations} ràng buộc Sudoku!"
    assert validate_step_history(hist_mrv, seq_len=seq_len) is True, "hist_mrv sai chuẩn validate_step_history!"

    if len(hist_mrv) > 1:
        obj_ids = [id(step["board_state"]) for step in hist_mrv]
        assert len(set(obj_ids)) == len(obj_ids), "board_state giữa các bước bị trùng object!"
        assert not np.shares_memory(hist_mrv[0]["board_state"], hist_mrv[-1]["board_state"]), (
            "board_state chia sẻ bộ nhớ (thiếu .copy())!"
        )

    for step in hist_mrv:
        for m in step["margins"]:
            m_val = float(m)
            assert 0.0 < m_val <= 1.0 + 1e-6, f"Giá trị margin của MRV nằm ngoài (0, 1]: {m_val}"

    return int(violations)


def compute_full_sequence_comparison(quiz: np.ndarray, hist_mrv: list, hist_margin: list) -> dict:
    """Đối sánh định lượng trọn chuỗi toàn bộ các ô trống (tuyệt đối không cắt [:5])."""
    empty_indices = np.where(quiz == 0)[0]
    empty_set = set(int(i) for i in empty_indices)
    num_empty = len(empty_indices)
    assert num_empty > 0, "Bảng đề bài không có ô trống!"

    mrv_rank_map = {}
    mrv_margin_map = {}
    for step_order, step_info in enumerate(hist_mrv, start=1):
        for idx, m in zip(step_info["unmasked_indices"], step_info["margins"]):
            idx_int = int(idx)
            if idx_int in empty_set:
                mrv_rank_map[idx_int] = step_order
                mrv_margin_map[idx_int] = float(m)

    margin_rank_map = {}
    margin_val_map = {}
    ordered_margin_cells = []
    seen_margin = set()

    for step_order, step_info in enumerate(hist_margin, start=1):
        pairs = list(zip(step_info["unmasked_indices"], step_info["margins"]))
        pairs_sorted = sorted(pairs, key=lambda x: float(x[1]), reverse=True)
        for idx, m in pairs_sorted:
            idx_int = int(idx)
            if idx_int in empty_set:
                margin_rank_map[idx_int] = step_order
                margin_val_map[idx_int] = float(m)
                if idx_int not in seen_margin:
                    seen_margin.add(idx_int)
                    ordered_margin_cells.append(idx_int)

    assert not (empty_set - set(mrv_rank_map.keys())), "hist_mrv chưa mở kín toàn bộ ô trống!"
    assert not (empty_set - set(margin_rank_map.keys())), "hist_margin chưa mở kín toàn bộ ô trống!"

    ordered_mrv_cells = sorted(
        list(empty_set),
        key=lambda idx: (mrv_rank_map[idx], -mrv_margin_map[idx]),
    )

    ranks_mrv = np.array([mrv_rank_map[int(i)] for i in empty_indices], dtype=np.float64)
    ranks_margin = np.array([margin_rank_map[int(i)] for i in empty_indices], dtype=np.float64)

    rho, p_val = spearmanr(ranks_mrv, ranks_margin)
    tau, _ = kendalltau(ranks_mrv, ranks_margin)
    assert not np.isnan(rho) and not np.isnan(tau), "Phát sinh NaN khi tính Spearman/Kendall!"

    topk_overlaps = {}
    for k in [5, 10, 15, 20]:
        k_eff = min(k, num_empty)
        overlap_pct = (
            len(set(ordered_mrv_cells[:k_eff]) & set(ordered_margin_cells[:k_eff])) / float(k_eff)
        ) * 100.0
        topk_overlaps[f"top{k}_overlap_pct"] = float(overlap_pct)

    single_cand_cells = [idx for idx in empty_set if abs(mrv_margin_map[idx] - 1.0) <= 1e-5]
    if len(single_cand_cells) > 0:
        high_conf_matches = sum(1 for idx in single_cand_cells if margin_val_map[idx] >= 0.5)
        single_vs_high = (high_conf_matches / float(len(single_cand_cells))) * 100.0
    else:
        single_vs_high = 0.0

    return {
        "num_empty": int(num_empty),
        "num_single_cand_mrv": int(len(single_cand_cells)),
        "mrv_steps": int(len(hist_mrv)),
        "margin_steps": int(len(hist_margin)),
        "comparison_contract": {
            "spearman_rho": float(rho),
            "spearman_p": float(p_val),
            "kendall_tau": float(tau),
            "top10_overlap_pct": float(topk_overlaps["top10_overlap_pct"]),
            "single_cand_vs_high_margin_pct": float(single_vs_high),
        },
        "topk_extra": topk_overlaps,
    }


def run_smoke_test(pkl_path: str, original_keys_per_sample: list):
    """Tự kiểm thử bắt buộc 4 mục trước khi bàn giao cho TV5."""
    with open(pkl_path, "rb") as f:
        reloaded = pickle.load(f)

    samples = reloaded["samples"] if isinstance(reloaded, dict) and "samples" in reloaded else reloaded
    assert 3 <= len(samples) <= 5, f"Số lượng mẫu phải từ 3 đến 5, hiện có: {len(samples)}"

    for i, s in enumerate(samples):
        assert original_keys_per_sample[i].issubset(set(s.keys())), f"Mẫu {i} bị mất khóa gốc của TV3!"
        assert s["mrv"]["correct"] is True and s["mrv"]["violations"] == 0
        assert validate_step_history(s["mrv"]["history"], seq_len=81) is True
        assert all(not np.isnan(float(v)) for v in s["comparison"].values())

    s0 = samples[0]
    _, _, quiz0, _, hist_margin0 = extract_sample_fields(s0, 0)
    import src.visualizer as viz

    if hasattr(viz, "render_side_by_side_history"):
        viz.render_side_by_side_history(quiz0, s0["mrv"]["history"], hist_margin0, n_size=9, delay=0)
        print("[SMOKE TEST OK] Đã chạy thử render_side_by_side_history(..., delay=0) thành công!")
    elif hasattr(viz, "render_side_by_side_html"):
        html_str = viz.render_side_by_side_html(
            quiz0, s0["mrv"]["history"], hist_margin0, 0, "CSP - MRV", "MDM - Margin", n_size=9
        )
        assert isinstance(html_str, str) and len(html_str) > 0
        print("[SMOKE TEST OK] Đã chạy thử render_side_by_side_html(...) thành công!")
    else:
        viz_funcs = [fn for fn in dir(viz) if "render" in fn]
        print(f"[SMOKE TEST INFO] Dữ liệu đạt chuẩn 100%. Các hàm hiện có trong visualizer.py: {viz_funcs}")


def main():
    parser = argparse.ArgumentParser(description="TV1 Task #13: CSP MRV vs MDM Margin 9x9")
    parser.add_argument("--input_pkl", type=str, default=None, help="Đường dẫn tới gold_demo_samples_9x9.pkl")
    args = parser.parse_args()

    pkl_path = find_gold_pkl(args.input_pkl)
    results_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)

    print(f"[TV1] Đang đọc Gold Samples tại: {pkl_path}")
    with open(pkl_path, "rb") as f:
        raw_payload = pickle.load(f)

    if isinstance(raw_payload, dict) and "samples" in raw_payload:
        samples = raw_payload["samples"]
    elif isinstance(raw_payload, list):
        samples = raw_payload
    else:
        raise TypeError(f"Cấu trúc pkl lạ ({type(raw_payload)}). Hãy chụp màn hình gửi kiểm tra!")

    print(f"[TV1] Số mẫu: {len(samples)} | Khóa của mẫu 0: {list(samples[0].keys())}")
    original_keys = [set(s.keys()) for s in samples]
    case_study_rows = []

    for idx, sample in enumerate(samples):
        sample_id, split, quiz, target, hist_margin = extract_sample_fields(sample, idx)

        t0 = time.perf_counter()
        pred_mrv, hist_mrv = solve_csp(quiz, method="mrv", n_size=9)
        elapsed = time.perf_counter() - t0

        violations = verify_mrv_contract(quiz, pred_mrv, target, hist_mrv, seq_len=81)
        metrics_info = compute_full_sequence_comparison(quiz, hist_mrv, hist_margin)
        comp_contract = metrics_info["comparison_contract"]

        sample["mrv"] = {
            "pred": pred_mrv,
            "history": hist_mrv,
            "time_sec": float(elapsed),
            "correct": True,
            "violations": int(violations),
        }
        sample["comparison"] = comp_contract

        case_study_rows.append({
            "sample_id": sample_id,
            "split": split,
            "num_empty": metrics_info["num_empty"],
            "mrv_steps": metrics_info["mrv_steps"],
            "margin_steps": metrics_info["margin_steps"],
            "mrv_time_sec": round(float(elapsed), 5),
            "num_single_cand_mrv": metrics_info["num_single_cand_mrv"],
            **comp_contract,
            **metrics_info["topk_extra"],
        })

    # Cập nhật trực tiếp tại đúng file gold_demo_samples_9x9.pkl gốc
    with open(pkl_path, "wb") as f:
        pickle.dump(raw_payload, f)
    print(f"[TV1] Đã cập nhật bản chốt cuối trực tiếp vào: {pkl_path}")

    metric_keys = [
        "spearman_rho",
        "kendall_tau",
        "top10_overlap_pct",
        "single_cand_vs_high_margin_pct",
    ]
    summary_stats = {}
    for k in metric_keys:
        vals = [r[k] for r in case_study_rows]
        summary_stats[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        summary_stats[f"{k}_std"] = round(float(np.std(vals)), 4)

    json_out_path = os.path.join(results_dir, "mrv_vs_margin_9x9.json")
    with open(json_out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_gold_samples": len(case_study_rows),
                "summary_mean_std": summary_stats,
                "per_sample_cases": case_study_rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    md_lines = [
        "| sample_id | split | num_empty | MRV steps | Margin steps | Spearman rho | Kendall tau | Top-10 Overlap (%) | Single-Cand vs High-Margin (%) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in case_study_rows:
        md_lines.append(
            f"| {r['sample_id']} | {r['split']} | {r['num_empty']} | {r['mrv_steps']} | {r['margin_steps']} | "
            f"{r['spearman_rho']:.4f} | {r['kendall_tau']:.4f} | {r['top10_overlap_pct']:.1f}% | "
            f"{r['single_cand_vs_high_margin_pct']:.2f}% |"
        )
    md_lines.append(
        f"| **MEAN ± STD** | **all** | **{np.mean([r['num_empty'] for r in case_study_rows]):.1f}** | "
        f"**{np.mean([r['mrv_steps'] for r in case_study_rows]):.1f}** | "
        f"**{np.mean([r['margin_steps'] for r in case_study_rows]):.1f}** | "
        f"**{summary_stats['spearman_rho_mean']:.4f} ± {summary_stats['spearman_rho_std']:.4f}** | "
        f"**{summary_stats['kendall_tau_mean']:.4f} ± {summary_stats['kendall_tau_std']:.4f}** | "
        f"**{summary_stats['top10_overlap_pct_mean']:.1f}% ± {summary_stats['top10_overlap_pct_std']:.1f}%** | "
        f"**{summary_stats['single_cand_vs_high_margin_pct_mean']:.2f}% ± {summary_stats['single_cand_vs_high_margin_pct_std']:.2f}%** |"
    )
    md_table = "\n".join(md_lines)

    md_out_path = os.path.join(results_dir, "mrv_vs_margin_9x9.md")
    with open(md_out_path, "w", encoding="utf-8") as f:
        f.write(md_table + "\n")

    print(f"\n[TV1] Đã xuất JSON báo cáo: {json_out_path}")
    print(f"[TV1] Đã xuất Markdown báo cáo: {md_out_path}\n")
    print(md_table)

    run_smoke_test(pkl_path, original_keys)
    print("\n[TV1 PASS] Hoàn tất 100% Task #13!")


if __name__ == "__main__":
    main()