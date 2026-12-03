# File: scripts/tv1_run_csp_9x9.py
import os
import sys
import time
import pickle
import numpy as np

sys.path.append(os.path.abspath("."))
from src.data_csp import solve_csp
from src.interfaces import validate_step_history

DATA_DIR = "data"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_suite(npz_path: str, label: str):
    data = np.load(npz_path)
    inputs = data["quizzes"].astype(np.int64)
    targets = data["solutions"].astype(np.int64)

    preds_dict = {}
    times_dict = {}
    hists_dict = {}

    for method in ["backtracking", "mrv", "ac3"]:
        print(f"\n[{label.upper()}] Đang chạy {method} trên {len(inputs)} bảng 9x9...")
        preds = np.zeros_like(inputs, dtype=np.int64)
        hists = []
        t0 = time.perf_counter()

        for i, q in enumerate(inputs):
            pred, hist = solve_csp(q, method=method, n_size=9)
            assert validate_step_history(hist, seq_len=81), (
                f"Sai Data Contract ở {label}/{method} mẫu {i}!"
            )
            preds[i] = pred
            # Nếu bảng có quá 300 bước (chủ yếu ở backtracking), giữ 150 bước đầu + 150 bước cuối để tránh tràn RAM
            if len(hist) > 300:
                hist = hist[:150] + hist[-150:]
            hists.append(hist)

            if (i + 1) % 100 == 0 or (i + 1) == len(inputs):
                print(f"  Đã xử lý {i + 1}/{len(inputs)} bảng...")

        elapsed = time.perf_counter() - t0
        avg_time = elapsed / len(inputs)
        exact_acc = np.mean(np.all(preds == targets, axis=1)) * 100.0
        unsolved = int(np.sum(np.any(preds == 0, axis=1)))
        print(
            f"  -> Xong {method}: Exact Board Acc = {exact_acc:.2f}% | "
            f"Chưa giải xong/Timeout = {unsolved} | "
            f"Tổng: {elapsed:.2f}s ({avg_time:.4f}s/bảng)"
        )

        preds_dict[method] = preds
        times_dict[method] = float(avg_time)
        hists_dict[method] = hists

    return inputs, targets, preds_dict, times_dict, hists_dict


def main():
    std_in, std_tg, std_preds, std_times, std_hists = run_suite(
        os.path.join(DATA_DIR, "test_9x9_standard.npz"), "standard"
    )
    hard_in, hard_tg, hard_preds, hard_times, hard_hists = run_suite(
        os.path.join(DATA_DIR, "test_9x9_hard.npz"), "hard"
    )

    npz_out = os.path.join(RESULTS_DIR, "baseline_csp_9x9_results.npz")
    np.savez_compressed(
        npz_out,
        std_inputs=std_in,
        std_targets=std_tg,
        std_preds_backtracking=std_preds["backtracking"],
        std_preds_mrv=std_preds["mrv"],
        std_preds_ac3=std_preds["ac3"],
        std_times_backtracking=std_times["backtracking"],
        std_times_mrv=std_times["mrv"],
        std_times_ac3=std_times["ac3"],
        hard_inputs=hard_in,
        hard_targets=hard_tg,
        hard_preds_backtracking=hard_preds["backtracking"],
        hard_preds_mrv=hard_preds["mrv"],
        hard_preds_ac3=hard_preds["ac3"],
        hard_times_backtracking=hard_times["backtracking"],
        hard_times_mrv=hard_times["mrv"],
        hard_times_ac3=hard_times["ac3"],
    )

    pkl_out = os.path.join(RESULTS_DIR, "baseline_csp_9x9_histories.pkl")
    with open(pkl_out, "wb") as f:
        pickle.dump({"standard": std_hists, "hard": hard_hists}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\n=> HOÀN TẤT TASK 7! Đã xuất:\n   - {npz_out}\n   - {pkl_out}")


if __name__ == "__main__":
    main()