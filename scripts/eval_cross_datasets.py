#!/usr/bin/env python3
"""
scripts/eval_cross_datasets.py — Pipeline Suy luận Zero-Shot, CSP & Đánh giá Đa Bộ Dữ liệu (Sudoku 9x9)
=======================================================================================================
Phục vụ Giai đoạn 2–3 (Mốc nâng cấp 9.5 điểm — Tasks T05, T06, T07, T08, T09):
  - Task T05 (`--stage mdm`)     : Chạy suy luận Zero-Shot TinyMDM (`mdm_9x9_best.pt`) trên 3 bộ mới
                                   (Kaggle, SATNet, Extreme) x 3 chiến lược x 3 seeds, kiểm định
                                   100% Data Contract v2 và xuất `results/cross_dataset_mdm_results.pkl`.
  - Task T06 (`--stage arm`)     : [Placeholder cho T06] Chạy suy luận Zero-Shot TinyARM (`arm_9x9_best.pt`).
  - Task T07 (`--stage csp`)     : [Placeholder cho T07] Chạy 3 giải thuật CSP (Backtracking, MRV, AC-3).
  - Task T08 (`--stage metrics`) : [Placeholder cho T08] Chấm điểm 5 thước đo chuẩn + xuất JSON/bảng.
  - Task T09 (`--stage plot`)    : [Placeholder cho T09] Vẽ biểu đồ 300 DPI `fig5_cross_dataset.png/.pdf`.

Tuân thủ nghiêm ngặt quy chuẩn T01 (Anti-Regression):
  - 100% Zero-Shot (`retrain_allowed == false`), không dùng DummyMDM hay dữ liệu giả lập.
  - Không sửa mã nguồn lõi trong `src/` và không ghi đè kết quả Radcliffe cũ.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import json
import os
import pickle
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import torch


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


DATASET_FILENAMES: Dict[str, str] = {
    "kaggle": "test_kaggle_500.npz",
    "satnet": "test_satnet_500.npz",
    "extreme": "test_extreme.npz",
}


# ===========================================================================
# 1. Tiện ích chung: Seed, Thiết bị, Dò đường dẫn & Cổng kiểm định Data Contract v2
# ===========================================================================

def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def set_all_seeds(seed: int, device: str) -> None:
    """Khóa đầy đủ toàn bộ bộ sinh số ngẫu nhiên trước mỗi lượt (dataset, strategy, seed)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> Tuple[str, str]:
    """Xác định thiết bị chạy thực tế (`cuda` hoặc `cpu`) và chuỗi mô tả phần cứng."""
    if device_arg == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev = device_arg

    if dev.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("Đã yêu cầu `--device cuda` nhưng hệ thống không phát hiện CUDA GPU!")
        gpu_name = torch.cuda.get_device_name(0)
        return dev, f"CUDA GPU ({gpu_name})"
    return "cpu", "CPU"


def resolve_mdm_checkpoint(cli_path: Optional[str]) -> str:
    """Tự động dò checkpoint `mdm_9x9_best.pt` theo đúng thứ tự ưu tiên Local / Google Colab Drive."""
    candidates: List[str] = []
    if cli_path:
        candidates.append(cli_path)
    else:
        candidates.extend([
            "checkpoints/mdm_9x9_best.pt",
            "data/mdm_9x9_best.pt",
            "/content/drive/MyDrive/Project Intro AI nhóm 3/checkpoints/mdm_9x9_best.pt",
            "/content/drive/MyDrive/Project Intro AI nhóm 3/data/mdm_9x9_best.pt",
        ])

    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand

    raise FileNotFoundError(
        "LỖI: Không tìm thấy checkpoint thật `mdm_9x9_best.pt`!\n"
        f"  Các đường dẫn đã tìm: {candidates}\n"
        "  Tuyệt đối KHÔNG dùng DummyMDM. Vui lòng tải `mdm_9x9_best.pt` hoặc truyền `--ckpt-path <duong_dan>`."
    )


def resolve_dataset_npz(data_dir: str, ds_key: str) -> str:
    """Định vị tệp `.npz` của 1 trong 3 tập mới; báo lỗi ngay nếu thiếu."""
    if ds_key not in DATASET_FILENAMES:
        raise ValueError(f"Tên tập dữ liệu không hợp lệ: `{ds_key}`. Hỗ trợ: {list(DATASET_FILENAMES.keys())}")
    fname = DATASET_FILENAMES[ds_key]
    candidates = [
        os.path.join(data_dir, fname),
        os.path.join("data", fname),
        os.path.join("/content/drive/MyDrive/Project Intro AI nhóm 3/data", fname),
    ]
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(
        f"LỖI: Không tìm thấy tệp dữ liệu `{fname}` cho tập `{ds_key}`!\n"
        f"  Các đường dẫn đã tìm: {candidates}\n"
        "  Vui lòng chạy Task T04 (`python scripts/prepare_cross_datasets.py --stage all`) hoặc truyền `--data-dir`."
    )


def atomic_pickle_dump(obj: Any, dest_path: str) -> None:
    """Lưu tệp `.pkl` an toàn qua tệp tạm `.tmp` để tránh hỏng file nếu Colab ngắt giữa chừng."""
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    tmp_path = dest_path + ".tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, dest_path)


def validate_board_and_history_gate(
    quiz_1d: np.ndarray,
    pred_1d: np.ndarray,
    hist: List[Dict[str, Any]],
    dataset_name: str,
    strategy: str,
    seed: int,
    board_idx: int,
) -> None:
    """Cổng kiểm định Data Contract v2 bắt buộc trên TỪNG BẢNG giải xong."""
    from src.interfaces import validate_step_history

    tag = f"(dataset={dataset_name}, strategy={strategy}, seed={seed}, board_idx={board_idx})"

    if not isinstance(pred_1d, np.ndarray):
        raise AssertionError(f"[GATE FAIL] {tag}: pred_1d không phải np.ndarray (nhận {type(pred_1d)}).")
    if pred_1d.shape != (81,):
        raise AssertionError(f"[GATE FAIL] {tag}: pred_1d.shape={pred_1d.shape}, kỳ vọng (81,).")
    if pred_1d.dtype != np.int64:
        raise AssertionError(f"[GATE FAIL] {tag}: pred_1d.dtype={pred_1d.dtype}, kỳ vọng int64.")
    if not bool(np.all(pred_1d > 0)) or not bool(np.all(pred_1d <= 9)):
        raise AssertionError(
            f"[GATE FAIL] {tag}: pred_1d còn ô trống 0 hoặc ngoài miền [1, 9] "
            f"(min={int(pred_1d.min())}, max={int(pred_1d.max())})."
        )

    given_mask = quiz_1d != 0
    if not bool(np.all(pred_1d[given_mask] == quiz_1d[given_mask])):
        raise AssertionError(f"[GATE FAIL] {tag}: pred_1d làm biến đổi ô đề bài cho sẵn!")

    # Gọi validate_step_history (tắt print lặp 10k lần, chỉ in chi tiết nếu lỗi)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok = validate_step_history(hist, seq_len=81)
    if not ok:
        raise AssertionError(
            f"[GATE FAIL] {tag}: validate_step_history(hist, seq_len=81) trả về False!\n{buf.getvalue()}"
        )

    # Đảm bảo board_state là mảng NumPy CPU độc lập, không giữ tensor PyTorch/GPU
    for s_idx, entry in enumerate(hist):
        bs = entry.get("board_state")
        if not isinstance(bs, np.ndarray) or isinstance(bs, torch.Tensor):
            raise AssertionError(
                f"[GATE FAIL] {tag} step={s_idx + 1}: board_state phải là np.ndarray CPU, nhận {type(bs)}."
            )
        if bs.dtype != np.int64:
            entry["board_state"] = np.asarray(bs, dtype=np.int64).copy()


def _synchronize_if_cuda(device: str) -> None:
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize()


# ===========================================================================
# 2. Giai đoạn `mdm` (Task T05) — Suy luận Zero-Shot TinyMDM trên 3 tập mới
# ===========================================================================

def run_stage_mdm(args: argparse.Namespace, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Thực thi hoàn chỉnh Task T05 (`--stage mdm`):
    Chạy ma trận `3 tập mới × 3 chiến lược × 3 seeds` trên `mdm_9x9_best.pt` với tham số khóa cứng T01.
    """
    from src.data_csp import load_pilot_data
    from src.inference import _batched_adaptive_decode, adaptive_decode
    from src.models import load_pretrained_mdm

    inf_cfg = cfg["inference_params"]
    strategies: List[str] = list(cfg["methods_matrix"]["mdm_strategies"])
    seeds: List[int] = [int(s) for s in inf_cfg["seeds"]]
    steps: int = int(inf_cfg["steps"])
    gumbel_scale: float = float(inf_cfg["gumbel_scale"])
    sampling_mode: str = str(inf_cfg["sampling_mode"])

    # Khóa cứng đúng chuẩn T01
    assert strategies == ["random", "top_prob", "margin"], f"Chiến lược MDM lệch chuẩn T01: {strategies}"
    assert seeds == [42, 123, 999], f"Danh sách seeds lệch chuẩn T01: {seeds}"
    assert steps == 50 and gumbel_scale == 0.0 and sampling_mode == "multinomial", (
        f"Tham số suy luận lệch chuẩn T01: steps={steps}, gumbel_scale={gumbel_scale}, sampling_mode={sampling_mode}"
    )

    device, device_desc = resolve_device(args.device)
    ckpt_path = resolve_mdm_checkpoint(args.ckpt_path)

    is_smoke = args.max_samples is not None and int(args.max_samples) > 0
    os.makedirs(args.out_dir, exist_ok=True)
    out_filename = "smoke_test_cross_dataset_mdm.pkl" if is_smoke else "cross_dataset_mdm_results.pkl"
    out_pkl_path = os.path.join(args.out_dir, out_filename)

    batch_size = int(args.batch_size)
    if batch_size <= 0:
        batch_size = 128 if device.startswith("cuda") else 32

    print("\n" + "=" * 90)
    mode_banner = f"SMOKE-TEST (max_samples={args.max_samples})" if is_smoke else "FULL ZERO-SHOT EVALUATION (100%)"
    print(f"TASK T05 — STAGE: MDM | {mode_banner}")
    print("=" * 90)

    # 1. Nạp & xác thực checkpoint TinyMDM thật
    print(f"[1/4] Đang nạp checkpoint TinyMDM từ: {ckpt_path}", flush=True)
    model = load_pretrained_mdm(ckpt_path=ckpt_path, device=device, vocab_size=10, seq_len=81)
    model.eval()
    num_params = int(sum(p.numel() for p in model.parameters()))
    print(
        f"      [OK] TinyMDM sẵn sàng | Tham số = {num_params:,} ({num_params / 1e6:.2f}M) | "
        f"seq_len = {model.seq_len} | vocab_size = {model.vocab_size} | Thiết bị = {device_desc}",
        flush=True,
    )
    print(
        f"      Thông số khóa T01: steps={steps}, gumbel_scale={gumbel_scale}, "
        f"sampling_mode='{sampling_mode}', seeds={seeds}, batch_size={batch_size}",
        flush=True,
    )

    # 2. Kiểm tra đầy đủ tệp dữ liệu trước khi chạy (fail-fast nếu thiếu bất kỳ tập nào)
    selected_datasets: List[str] = list(args.datasets)
    dataset_paths: Dict[str, str] = {}
    print(f"\n[2/4] Kiểm tra tệp dữ liệu cho các tập: {selected_datasets}", flush=True)
    for ds_key in selected_datasets:
        ds_p = resolve_dataset_npz(args.data_dir, ds_key)
        dataset_paths[ds_key] = ds_p
        print(f"      - {ds_key:<8} -> {ds_p}", flush=True)

    # 3. Khởi tạo hoặc khôi phục từ tệp `.pkl` hiện có nếu bật `--resume`
    results_payload: Dict[str, Any] = {
        "metadata": {
            "protocol_version": cfg.get("protocol_version", "v1.0-zero-shot-cross-dataset"),
            "checkpoint": os.path.basename(ckpt_path),
            "checkpoint_path": ckpt_path,
            "num_params": num_params,
            "gumbel_scale": gumbel_scale,
            "steps": steps,
            "sampling_mode": sampling_mode,
            "seeds": seeds,
            "strategies": strategies,
            "device": device_desc,
            "smoke_test_max_samples": int(args.max_samples) if is_smoke else None,
            "updated_at_utc": utc_now_iso(),
            "validation_passed": False,
        },
        "datasets": {},
    }

    if args.resume and os.path.isfile(out_pkl_path):
        try:
            with open(out_pkl_path, "rb") as f:
                loaded_prev = pickle.load(f)
            if isinstance(loaded_prev, dict) and isinstance(loaded_prev.get("datasets"), dict):
                results_payload["datasets"] = loaded_prev["datasets"]
                print(
                    f"\n[RESUME] Đã nạp tiến độ tạm từ `{out_pkl_path}` "
                    f"(các tập hiện có: {list(results_payload['datasets'].keys())}).",
                    flush=True,
                )
        except Exception as exc:
            print(f"\n[RESUME] Cảnh báo không đọc được file tạm cũ ({exc}) — khởi tạo mới.", flush=True)

    # 4. Chạy ma trận suy luận `datasets × strategies × seeds`
    print("\n[3/4] Bắt đầu chạy ma trận suy luận Zero-Shot TinyMDM...", flush=True)
    total_runs = len(selected_datasets) * len(strategies) * len(seeds)
    run_counter = 0

    for ds_key in selected_datasets:
        quizzes_all, targets_all = load_pilot_data(dataset_paths[ds_key])
        if is_smoke:
            n_take = min(int(args.max_samples), len(quizzes_all))
            quizzes = np.ascontiguousarray(quizzes_all[:n_take], dtype=np.int64)
            targets = np.ascontiguousarray(targets_all[:n_take], dtype=np.int64)
        else:
            quizzes = np.ascontiguousarray(quizzes_all, dtype=np.int64)
            targets = np.ascontiguousarray(targets_all, dtype=np.int64)

        m_boards = int(len(quizzes))
        print(f"\n{'#' * 80}")
        print(f"TẬP DỮ LIỆU: {ds_key.upper()} | M = {m_boards} bảng | File: {dataset_paths[ds_key]}")
        print(f"{'#' * 80}", flush=True)

        ds_entry = results_payload["datasets"].get(ds_key)
        if (
            not isinstance(ds_entry, dict)
            or ds_entry.get("inputs") is None
            or len(ds_entry["inputs"]) != m_boards
            or not np.array_equal(ds_entry["inputs"], quizzes)
        ):
            ds_entry = {
                "inputs": quizzes,
                "targets": targets,
                "random": {},
                "top_prob": {},
                "margin": {},
            }
            results_payload["datasets"][ds_key] = ds_entry

        for strat in strategies:
            if strat not in ds_entry or not isinstance(ds_entry[strat], dict):
                ds_entry[strat] = {}

            for seed in seeds:
                run_counter += 1

                # Kiểm tra resume cho cụm (dataset, strategy, seed)
                existing_run = ds_entry[strat].get(seed)
                if (
                    args.resume
                    and isinstance(existing_run, dict)
                    and isinstance(existing_run.get("preds"), np.ndarray)
                    and existing_run["preds"].shape == (m_boards, 81)
                    and isinstance(existing_run.get("histories"), list)
                    and len(existing_run["histories"]) == m_boards
                ):
                    b_acc_cached = float(np.mean(np.all(existing_run["preds"] == targets, axis=1)) * 100.0)
                    print(
                        f"  [{run_counter:2d}/{total_runs}] [RESUME SKIP] {ds_key}/{strat}/seed={seed} | "
                        f"Board Acc={b_acc_cached:6.2f}% | Time={existing_run['solve_time']:.4f}s/bảng",
                        flush=True,
                    )
                    continue

                set_all_seeds(seed, device)
                _synchronize_if_cuda(device)
                t0 = time.perf_counter()

                with torch.no_grad():
                    if batch_size == 1:
                        preds_list: List[np.ndarray] = []
                        histories_list: List[List[Dict[str, Any]]] = []
                        for b_idx in range(m_boards):
                            p_1d, h_list = adaptive_decode(
                                model=model,
                                quiz_1d=quizzes[b_idx],
                                strategy=strat,
                                steps=steps,
                                gumbel_scale=gumbel_scale,
                                device=device,
                                sampling_mode=sampling_mode,
                            )
                            preds_list.append(np.asarray(p_1d, dtype=np.int64))
                            histories_list.append(h_list)
                        preds_2d = np.stack(preds_list, axis=0).astype(np.int64)
                    else:
                        preds_2d, histories_list = _batched_adaptive_decode(
                            model=model,
                            quizzes_2d=quizzes,
                            strategy=strat,
                            steps=steps,
                            gumbel_scale=gumbel_scale,
                            device=device,
                            sampling_mode=sampling_mode,
                            batch_size=batch_size,
                        )
                        preds_2d = np.ascontiguousarray(preds_2d, dtype=np.int64)

                _synchronize_if_cuda(device)
                total_time = float(time.perf_counter() - t0)
                solve_time_per_board = float(total_time / m_boards) if m_boards > 0 else 0.0

                # Cổng kiểm định Data Contract v2 bắt buộc trên TỪNG BẢNG (100% mẫu)
                assert len(histories_list) == m_boards, (
                    f"Số lượng histories ({len(histories_list)}) != số bảng ({m_boards})!"
                )
                for b_idx in range(m_boards):
                    validate_board_and_history_gate(
                        quiz_1d=quizzes[b_idx],
                        pred_1d=preds_2d[b_idx],
                        hist=histories_list[b_idx],
                        dataset_name=ds_key,
                        strategy=strat,
                        seed=seed,
                        board_idx=b_idx,
                    )

                board_acc = float(np.mean(np.all(preds_2d == targets, axis=1)) * 100.0)
                cell_acc = float(np.mean(preds_2d == targets) * 100.0)

                ds_entry[strat][seed] = {
                    "preds": preds_2d,
                    "histories": histories_list,
                    "solve_time": round(solve_time_per_board, 6),
                    "total_time": round(total_time, 4),
                }

                # Lưu tạm an toàn ngay sau từng cụm (dataset, strategy, seed) để hỗ trợ --resume
                results_payload["metadata"]["updated_at_utc"] = utc_now_iso()
                atomic_pickle_dump(results_payload, out_pkl_path)

                print(
                    f"  [{run_counter:2d}/{total_runs}] [GATE PASS 100%] {ds_key}/{strat:<8}/seed={seed:3d} | "
                    f"Board Acc={board_acc:6.2f}% | Cell Acc={cell_acc:6.2f}% | "
                    f"Total={total_time:6.2f}s ({solve_time_per_board:.4f}s/bảng)",
                    flush=True,
                )

    # Đánh dấu hoàn tất & xác thực lần cuối
    results_payload["metadata"]["validation_passed"] = True
    results_payload["metadata"]["updated_at_utc"] = utc_now_iso()
    atomic_pickle_dump(results_payload, out_pkl_path)

    # 5. In bảng tóm tắt sơ bộ Exact Board Accuracy (%) & thời gian TB/bảng (mean ± std qua 3 seeds)
    print("\n" + "=" * 90)
    print(f"[4/4] TÓM TẮT SƠ BỘ ZERO-SHOT TinyMDM ({mode_banner}) — MEAN ± STD QUA 3 SEEDS {seeds}")
    print("=" * 90)
    print(
        f"{'Dataset':<10} | {'M':>4} | {'Strategy':<10} | {'Exact Board Acc (%)':>22} | {'Avg Time (s/bảng)':>20}"
    )
    print("-" * 90)

    for ds_key in selected_datasets:
        ds_entry = results_payload["datasets"][ds_key]
        targets = ds_entry["targets"]
        m_boards = len(targets)
        for strat in strategies:
            accs = []
            times = []
            for seed in seeds:
                run_obj = ds_entry[strat][seed]
                accs.append(float(np.mean(np.all(run_obj["preds"] == targets, axis=1)) * 100.0))
                times.append(float(run_obj["solve_time"]))
            acc_mean, acc_std = float(np.mean(accs)), float(np.std(accs))
            t_mean, t_std = float(np.mean(times)), float(np.std(times))
            print(
                f"{ds_key:<10} | {m_boards:>4} | {strat:<10} | "
                f"{acc_mean:8.2f} ± {acc_std:<8.2f}    | {t_mean:8.4f} ± {t_std:<8.4f}"
            )

    print("-" * 90)
    fsize = os.path.getsize(out_pkl_path)
    print(f"[OK] Đã lưu kết quả tại: {out_pkl_path} ({fsize:,} bytes) | validation_passed = True")
    print("=" * 90)
    return results_payload


# ===========================================================================
# 3. Giai đoạn `arm` (Task T06) — TinyARM + Contrast Baselines (Gumbel 0.5 & Entropy)
# ===========================================================================

def resolve_arm_checkpoint(cli_path: Optional[str]) -> str:
    """Tự động dò checkpoint `arm_9x9_best.pt` theo đúng thứ tự ưu tiên Local / Google Colab Drive."""
    candidates: List[str] = []
    if cli_path:
        candidates.append(cli_path)
    else:
        candidates.extend([
            "checkpoints/arm_9x9_best.pt",
            "data/arm_9x9_best.pt",
            "/content/drive/MyDrive/Project Intro AI nhóm 3/checkpoints/arm_9x9_best.pt",
            "/content/drive/MyDrive/Project Intro AI nhóm 3/data/arm_9x9_best.pt",
        ])

    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand

    raise FileNotFoundError(
        "LỖI: Không tìm thấy checkpoint thật `arm_9x9_best.pt`!\n"
        f"  Các đường dẫn đã tìm: {candidates}\n"
        "  Tuyệt đối KHÔNG dùng Dummy model. Vui lòng tải `arm_9x9_best.pt` hoặc truyền `--arm-ckpt-path <duong_dan>`."
    )


@torch.no_grad()
def mdm_entropy_decode(
    model: torch.nn.Module,
    quiz_1d: np.ndarray,
    steps: int = 50,
    gumbel_scale: float = 0.0,
    device: str = "cpu",
    sampling_mode: str = "multinomial",
    eps: float = 1e-10,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Giải mã MDM bằng tiêu chí Shannon Entropy thấp nhất (-H(p_i)) cho 1 bảng (Data Contract v2).

    Đối chiếu trực tiếp với baseline Entropy của Mohamud et al. (ICLR 2026) mà KHÔNG sửa `src/inference.py`.
    Giữ nguyên lịch trình `compute_k_unmask(..., schedule='linear')`, `sampling_mode='multinomial'`
    và ghi `margins` là `raw_margin = top1_prob - top2_prob` đúng Data Contract v2.
    """
    from src.inference import compute_k_unmask, sample_gumbel

    if sampling_mode not in ("argmax", "multinomial"):
        raise ValueError(f"sampling_mode không hợp lệ: '{sampling_mode}'.")

    model.eval()
    model = model.to(device)

    x_t = torch.tensor(quiz_1d, dtype=torch.long, device=device).unsqueeze(0)  # (1, L)
    initial_masks = int((x_t[0] == 0).sum().item())
    step_history: List[Dict[str, Any]] = []

    if initial_masks == 0:
        return quiz_1d.copy().astype(np.int64), step_history

    actual_steps = min(steps, initial_masks)
    n_size = int(np.sqrt(x_t.shape[1]))

    for step_idx in range(actual_steps):
        mask_positions = torch.where(x_t[0] == 0)[0]
        num_masked = len(mask_positions)
        if num_masked == 0:
            break

        logits_1d = model(x_t)[0].clone()  # (L, vocab_size)
        logits_1d[:, 0] = -1e9
        if logits_1d.shape[-1] > n_size + 1:
            logits_1d[:, n_size + 1 :] = -1e9

        probs = torch.softmax(logits_1d, dim=-1)  # (L, vocab_size)
        top2_vals, top2_idx = torch.topk(probs, k=2, dim=-1)
        pred_tokens = top2_idx[:, 0]
        raw_margins = top2_vals[:, 0] - top2_vals[:, 1]

        # Shannon Entropy trên các chữ số hợp lệ 1..N: H(p_i) = -sum_{c=1..N} p_{i,c} log(p_{i,c} + eps)
        digit_probs = probs[:, 1 : n_size + 1]
        entropy = -(digit_probs * torch.log(digit_probs + eps)).sum(dim=-1)  # (L,)
        scores = -entropy[mask_positions]  # Ưu tiên ô có entropy thấp nhất (-H lớn nhất)
        if gumbel_scale > 0.0:
            scores = scores + gumbel_scale * sample_gumbel(scores.shape, device=device, eps=eps)

        k = compute_k_unmask(
            num_masked=num_masked,
            step_idx=step_idx,
            actual_steps=actual_steps,
            schedule="linear",
        )
        k = min(k, num_masked)

        topk_rel = torch.topk(scores, k=k).indices
        chosen_indices = mask_positions[topk_rel]
        if sampling_mode == "multinomial":
            chosen_values = torch.multinomial(probs[chosen_indices], num_samples=1).squeeze(-1)
        else:
            chosen_values = pred_tokens[chosen_indices]
        chosen_margins = raw_margins[chosen_indices]

        x_t[0, chosen_indices] = chosen_values
        step_history.append({
            "step": int(len(step_history) + 1),
            "unmasked_indices": chosen_indices.cpu().tolist(),
            "values": chosen_values.cpu().tolist(),
            "margins": [round(float(m), 4) for m in chosen_margins.cpu().tolist()],
            "board_state": x_t[0].cpu().numpy().copy().astype(np.int64),
        })

    return x_t[0].cpu().numpy().astype(np.int64), step_history


@torch.no_grad()
def _batched_mdm_entropy_decode(
    model: torch.nn.Module,
    quizzes_2d: np.ndarray,
    steps: int = 50,
    gumbel_scale: float = 0.0,
    device: str = "cpu",
    sampling_mode: str = "multinomial",
    batch_size: int = 128,
    eps: float = 1e-10,
) -> Tuple[np.ndarray, List[List[Dict[str, Any]]]]:
    """Phiên bản mini-batch của `mdm_entropy_decode` để tăng tốc trên GPU/CPU."""
    from src.inference import compute_k_unmask, sample_gumbel

    model.eval()
    model = model.to(device)

    total_samples, seq_len = quizzes_2d.shape
    n_size = int(np.sqrt(seq_len))
    all_preds: List[np.ndarray] = []
    all_histories: List[List[Dict[str, Any]]] = []

    for start in range(0, total_samples, batch_size):
        chunk = quizzes_2d[start : start + batch_size]
        bsz = len(chunk)
        x_t = torch.tensor(chunk, dtype=torch.long, device=device)
        initial_masks = (x_t == 0).sum(dim=1).tolist()
        actual_steps_list = [min(steps, m) if m > 0 else 0 for m in initial_masks]
        max_steps = max(actual_steps_list) if bsz > 0 else 0
        chunk_histories: List[List[Dict[str, Any]]] = [[] for _ in range(bsz)]

        for step_idx in range(max_steps):
            active_indices = [
                b for b in range(bsz)
                if step_idx < actual_steps_list[b] and (x_t[b] == 0).any().item()
            ]
            if not active_indices:
                break

            logits = model(x_t).clone()
            logits[:, :, 0] = -1e9
            if logits.shape[-1] > n_size + 1:
                logits[:, :, n_size + 1 :] = -1e9

            probs = torch.softmax(logits, dim=-1)
            top2_vals, top2_idx = torch.topk(probs, k=2, dim=-1)
            pred_tokens = top2_idx[:, :, 0]
            raw_margins = top2_vals[:, :, 0] - top2_vals[:, :, 1]

            digit_probs = probs[:, :, 1 : n_size + 1]
            entropy = -(digit_probs * torch.log(digit_probs + eps)).sum(dim=-1)  # (B, L)

            for b in active_indices:
                mask_positions = torch.where(x_t[b] == 0)[0]
                num_masked = len(mask_positions)
                if num_masked == 0:
                    continue

                scores = -entropy[b, mask_positions]
                if gumbel_scale > 0.0:
                    scores = scores + gumbel_scale * sample_gumbel(scores.shape, device=device, eps=eps)

                k = compute_k_unmask(
                    num_masked=num_masked,
                    step_idx=step_idx,
                    actual_steps=actual_steps_list[b],
                    schedule="linear",
                )
                k = min(k, num_masked)

                topk_rel = torch.topk(scores, k=k).indices
                chosen_indices = mask_positions[topk_rel]
                if sampling_mode == "multinomial":
                    chosen_values = torch.multinomial(probs[b, chosen_indices], num_samples=1).squeeze(-1)
                else:
                    chosen_values = pred_tokens[b, chosen_indices]
                chosen_margins = raw_margins[b, chosen_indices]

                x_t[b, chosen_indices] = chosen_values
                chunk_histories[b].append({
                    "step": int(len(chunk_histories[b]) + 1),
                    "unmasked_indices": chosen_indices.cpu().tolist(),
                    "values": chosen_values.cpu().tolist(),
                    "margins": [round(float(m), 4) for m in chosen_margins.cpu().tolist()],
                    "board_state": x_t[b].cpu().numpy().copy().astype(np.int64),
                })

        all_preds.append(x_t.cpu().numpy().astype(np.int64))
        all_histories.extend(chunk_histories)

    preds_2d = np.concatenate(all_preds, axis=0) if all_preds else np.empty((0, seq_len), dtype=np.int64)
    return preds_2d, all_histories


def run_stage_arm(args: argparse.Namespace, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Thực thi hoàn chỉnh Task T06 (`--stage arm`):
    Chạy Zero-Shot `TinyARM` (`arm_9x9_best.pt`) và tùy chọn 2 chiến lược đối chiếu yếu hơn
    (`mdm_margin_gumbel_0.5`, `mdm_entropy` trên `mdm_9x9_best.pt`) qua 3 bộ mới × 3 seeds.
    Xuất riêng vào `results/cross_dataset_arm_contrast_results.pkl` (hoặc `smoke_test_cross_dataset_arm.pkl`).
    """
    from src.data_csp import load_pilot_data
    from src.inference import (
        _batched_adaptive_decode,
        _batched_arm_decode,
        adaptive_decode,
        arm_decode,
    )
    from src.metrics import count_sudoku_violations
    from src.models import load_pretrained_arm, load_pretrained_mdm

    inf_cfg = cfg["inference_params"]
    seeds: List[int] = [int(s) for s in inf_cfg["seeds"]]
    steps: int = int(inf_cfg["steps"])
    mdm_sampling_mode: str = str(inf_cfg["sampling_mode"])
    arm_sampling_mode: str = str(inf_cfg.get("arm_sampling_mode", "argmax"))

    assert seeds == [42, 123, 999], f"Danh sách seeds lệch chuẩn T01: {seeds}"
    assert steps == 50 and mdm_sampling_mode == "multinomial", (
        f"Tham số suy luận lệch chuẩn T01: steps={steps}, sampling_mode={mdm_sampling_mode}"
    )

    include_contrast = bool(args.include_contrast)
    methods_to_run: List[str] = ["tiny_arm"]
    if include_contrast:
        methods_to_run.extend(["mdm_margin_gumbel_0.5", "mdm_entropy"])

    device, device_desc = resolve_device(args.device)
    arm_ckpt_path = resolve_arm_checkpoint(args.arm_ckpt_path)
    mdm_ckpt_path: Optional[str] = resolve_mdm_checkpoint(args.ckpt_path) if include_contrast else None

    is_smoke = args.max_samples is not None and int(args.max_samples) > 0
    os.makedirs(args.out_dir, exist_ok=True)
    out_filename = "smoke_test_cross_dataset_arm.pkl" if is_smoke else "cross_dataset_arm_contrast_results.pkl"
    out_pkl_path = os.path.join(args.out_dir, out_filename)

    batch_size = int(args.batch_size)
    if batch_size <= 0:
        batch_size = 128 if device.startswith("cuda") else 32

    print("\n" + "=" * 96)
    mode_banner = f"SMOKE-TEST (max_samples={args.max_samples})" if is_smoke else "FULL ZERO-SHOT EVALUATION (100%)"
    print(f"TASK T06 — STAGE: ARM & CONTRAST BASELINES | {mode_banner}")
    print("=" * 96)

    # 1. Nạp & xác thực checkpoint TinyARM (và TinyMDM nếu bật contrast)
    print(f"[1/4] Đang nạp checkpoint TinyARM từ: {arm_ckpt_path}", flush=True)
    arm_model = load_pretrained_arm(ckpt_path=arm_ckpt_path, device=device, vocab_size=10, seq_len=81)
    arm_model.eval()
    arm_num_params = int(sum(p.numel() for p in arm_model.parameters()))
    arm_prefix_len = int(arm_model.pos_embedding.shape[1]) if hasattr(arm_model, "pos_embedding") else 162
    print(
        f"      [OK] TinyARM sẵn sàng | Tham số = {arm_num_params:,} ({arm_num_params / 1e6:.2f}M) | "
        f"seq_len = {arm_prefix_len} (2x{arm_model.seq_len}) | vocab_size = {arm_model.vocab_size} | "
        f"arm_sampling_mode = '{arm_sampling_mode}' | Thiết bị = {device_desc}",
        flush=True,
    )

    mdm_model = None
    mdm_num_params = None
    if include_contrast:
        assert mdm_ckpt_path is not None
        print(f"      Đang nạp checkpoint TinyMDM (cho Contrast) từ: {mdm_ckpt_path}", flush=True)
        mdm_model = load_pretrained_mdm(ckpt_path=mdm_ckpt_path, device=device, vocab_size=10, seq_len=81)
        mdm_model.eval()
        mdm_num_params = int(sum(p.numel() for p in mdm_model.parameters()))
        print(
            f"      [OK] TinyMDM sẵn sàng | Tham số = {mdm_num_params:,} ({mdm_num_params / 1e6:.2f}M) | "
            f"methods = {methods_to_run} | batch_size = {batch_size}",
            flush=True,
        )

    # 2. Kiểm tra đầy đủ tệp dữ liệu trước khi chạy
    selected_datasets: List[str] = list(args.datasets)
    dataset_paths: Dict[str, str] = {}
    print(f"\n[2/4] Kiểm tra tệp dữ liệu cho các tập: {selected_datasets}", flush=True)
    for ds_key in selected_datasets:
        ds_p = resolve_dataset_npz(args.data_dir, ds_key)
        dataset_paths[ds_key] = ds_p
        print(f"      - {ds_key:<8} -> {ds_p}", flush=True)

    # 3. Khởi tạo hoặc khôi phục từ tệp `.pkl` nếu bật `--resume`
    results_payload: Dict[str, Any] = {
        "metadata": {
            "protocol_version": cfg.get("protocol_version", "v1.0-zero-shot-cross-dataset"),
            "arm_checkpoint": os.path.basename(arm_ckpt_path),
            "arm_checkpoint_path": arm_ckpt_path,
            "arm_num_params": arm_num_params,
            "arm_seq_len": arm_prefix_len,
            "arm_sampling_mode": arm_sampling_mode,
            "include_contrast": include_contrast,
            "mdm_checkpoint": os.path.basename(mdm_ckpt_path) if mdm_ckpt_path else None,
            "mdm_num_params": mdm_num_params,
            "steps": steps,
            "mdm_sampling_mode": mdm_sampling_mode,
            "seeds": seeds,
            "methods": methods_to_run,
            "device": device_desc,
            "smoke_test_max_samples": int(args.max_samples) if is_smoke else None,
            "updated_at_utc": utc_now_iso(),
            "validation_passed": False,
        },
        "datasets": {},
    }

    if args.resume and os.path.isfile(out_pkl_path):
        try:
            with open(out_pkl_path, "rb") as f:
                loaded_prev = pickle.load(f)
            if isinstance(loaded_prev, dict) and isinstance(loaded_prev.get("datasets"), dict):
                results_payload["datasets"] = loaded_prev["datasets"]
                print(
                    f"\n[RESUME] Đã nạp tiến độ tạm từ `{out_pkl_path}` "
                    f"(các tập hiện có: {list(results_payload['datasets'].keys())}).",
                    flush=True,
                )
        except Exception as exc:
            print(f"\n[RESUME] Cảnh báo không đọc được file tạm cũ ({exc}) — khởi tạo mới.", flush=True)

    # 4. Chạy ma trận suy luận `datasets × methods × seeds`
    print("\n[3/4] Bắt đầu chạy ma trận suy luận Zero-Shot TinyARM & Contrast Baselines...", flush=True)
    total_runs = len(selected_datasets) * len(methods_to_run) * len(seeds)
    run_counter = 0

    for ds_key in selected_datasets:
        quizzes_all, targets_all = load_pilot_data(dataset_paths[ds_key])
        if is_smoke:
            n_take = min(int(args.max_samples), len(quizzes_all))
            quizzes = np.ascontiguousarray(quizzes_all[:n_take], dtype=np.int64)
            targets = np.ascontiguousarray(targets_all[:n_take], dtype=np.int64)
        else:
            quizzes = np.ascontiguousarray(quizzes_all, dtype=np.int64)
            targets = np.ascontiguousarray(targets_all, dtype=np.int64)

        m_boards = int(len(quizzes))
        print(f"\n{'#' * 84}")
        print(f"TẬP DỮ LIỆU: {ds_key.upper()} | M = {m_boards} bảng | File: {dataset_paths[ds_key]}")
        print(f"{'#' * 84}", flush=True)

        ds_entry = results_payload["datasets"].get(ds_key)
        if (
            not isinstance(ds_entry, dict)
            or ds_entry.get("inputs") is None
            or len(ds_entry["inputs"]) != m_boards
            or not np.array_equal(ds_entry["inputs"], quizzes)
        ):
            ds_entry = {
                "inputs": quizzes,
                "targets": targets,
            }
            for m_name in methods_to_run:
                ds_entry[m_name] = {}
            results_payload["datasets"][ds_key] = ds_entry

        for method_name in methods_to_run:
            if method_name not in ds_entry or not isinstance(ds_entry[method_name], dict):
                ds_entry[method_name] = {}

            arm_det_cache: Optional[Tuple[np.ndarray, List[List[Dict[str, Any]]], float]] = None

            for seed in seeds:
                run_counter += 1

                existing_run = ds_entry[method_name].get(seed)
                if (
                    args.resume
                    and isinstance(existing_run, dict)
                    and isinstance(existing_run.get("preds"), np.ndarray)
                    and existing_run["preds"].shape == (m_boards, 81)
                    and isinstance(existing_run.get("histories"), list)
                    and len(existing_run["histories"]) == m_boards
                ):
                    b_acc_cached = float(np.mean(np.all(existing_run["preds"] == targets, axis=1)) * 100.0)
                    print(
                        f"  [{run_counter:2d}/{total_runs}] [RESUME SKIP] {ds_key}/{method_name:<21}/seed={seed:3d} | "
                        f"Board Acc={b_acc_cached:6.2f}% | Time={existing_run['solve_time']:.4f}s/bảng",
                        flush=True,
                    )
                    if method_name == "tiny_arm" and arm_sampling_mode == "argmax" and arm_det_cache is None:
                        arm_det_cache = (
                            existing_run["preds"],
                            existing_run["histories"],
                            float(existing_run["total_time"]),
                        )
                    continue

                set_all_seeds(seed, device)

                if method_name == "tiny_arm":
                    if arm_sampling_mode == "argmax" and arm_det_cache is not None:
                        preds_2d, histories_list, total_time = arm_det_cache
                    else:
                        _synchronize_if_cuda(device)
                        t0 = time.perf_counter()
                        with torch.no_grad():
                            if batch_size == 1:
                                p_list, h_list = [], []
                                for b_idx in range(m_boards):
                                    p_1d, h_1d = arm_decode(
                                        model=arm_model,
                                        quiz_1d=quizzes[b_idx],
                                        device=device,
                                        sampling_mode=arm_sampling_mode,
                                    )
                                    p_list.append(np.asarray(p_1d, dtype=np.int64))
                                    h_list.append(h_1d)
                                preds_2d = np.stack(p_list, axis=0).astype(np.int64)
                                histories_list = h_list
                            else:
                                preds_2d, histories_list = _batched_arm_decode(
                                    model=arm_model,
                                    quizzes_2d=quizzes,
                                    device=device,
                                    sampling_mode=arm_sampling_mode,
                                    batch_size=batch_size,
                                )
                                preds_2d = np.ascontiguousarray(preds_2d, dtype=np.int64)
                        _synchronize_if_cuda(device)
                        total_time = float(time.perf_counter() - t0)
                        if arm_sampling_mode == "argmax":
                            arm_det_cache = (preds_2d, histories_list, total_time)

                elif method_name == "mdm_margin_gumbel_0.5":
                    assert mdm_model is not None
                    _synchronize_if_cuda(device)
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        if batch_size == 1:
                            p_list, h_list = [], []
                            for b_idx in range(m_boards):
                                p_1d, h_1d = adaptive_decode(
                                    model=mdm_model,
                                    quiz_1d=quizzes[b_idx],
                                    strategy="margin",
                                    steps=steps,
                                    gumbel_scale=0.5,
                                    device=device,
                                    sampling_mode=mdm_sampling_mode,
                                )
                                p_list.append(np.asarray(p_1d, dtype=np.int64))
                                h_list.append(h_1d)
                            preds_2d = np.stack(p_list, axis=0).astype(np.int64)
                            histories_list = h_list
                        else:
                            preds_2d, histories_list = _batched_adaptive_decode(
                                model=mdm_model,
                                quizzes_2d=quizzes,
                                strategy="margin",
                                steps=steps,
                                gumbel_scale=0.5,
                                device=device,
                                sampling_mode=mdm_sampling_mode,
                                batch_size=batch_size,
                            )
                            preds_2d = np.ascontiguousarray(preds_2d, dtype=np.int64)
                    _synchronize_if_cuda(device)
                    total_time = float(time.perf_counter() - t0)

                elif method_name == "mdm_entropy":
                    assert mdm_model is not None
                    _synchronize_if_cuda(device)
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        if batch_size == 1:
                            p_list, h_list = [], []
                            for b_idx in range(m_boards):
                                p_1d, h_1d = mdm_entropy_decode(
                                    model=mdm_model,
                                    quiz_1d=quizzes[b_idx],
                                    steps=steps,
                                    gumbel_scale=0.0,
                                    device=device,
                                    sampling_mode=mdm_sampling_mode,
                                )
                                p_list.append(np.asarray(p_1d, dtype=np.int64))
                                h_list.append(h_1d)
                            preds_2d = np.stack(p_list, axis=0).astype(np.int64)
                            histories_list = h_list
                        else:
                            preds_2d, histories_list = _batched_mdm_entropy_decode(
                                model=mdm_model,
                                quizzes_2d=quizzes,
                                steps=steps,
                                gumbel_scale=0.0,
                                device=device,
                                sampling_mode=mdm_sampling_mode,
                                batch_size=batch_size,
                            )
                            preds_2d = np.ascontiguousarray(preds_2d, dtype=np.int64)
                    _synchronize_if_cuda(device)
                    total_time = float(time.perf_counter() - t0)

                else:
                    raise ValueError(f"Phương pháp không hỗ trợ trong stage arm: {method_name}")

                solve_time_per_board = float(total_time / m_boards) if m_boards > 0 else 0.0

                # Cổng kiểm định Data Contract v2 trên 100% từng bảng
                assert len(histories_list) == m_boards, (
                    f"Số lượng histories ({len(histories_list)}) != số bảng ({m_boards})!"
                )
                for b_idx in range(m_boards):
                    validate_board_and_history_gate(
                        quiz_1d=quizzes[b_idx],
                        pred_1d=preds_2d[b_idx],
                        hist=histories_list[b_idx],
                        dataset_name=ds_key,
                        strategy=method_name,
                        seed=seed,
                        board_idx=b_idx,
                    )

                board_acc = float(np.mean(np.all(preds_2d == targets, axis=1)) * 100.0)
                avg_viol = float(
                    np.mean([count_sudoku_violations(preds_2d[i], n_size=9, box_r=3, box_c=3) for i in range(m_boards)])
                )

                ds_entry[method_name][seed] = {
                    "preds": preds_2d,
                    "histories": histories_list,
                    "solve_time": round(solve_time_per_board, 6),
                    "total_time": round(total_time, 4),
                }

                results_payload["metadata"]["updated_at_utc"] = utc_now_iso()
                atomic_pickle_dump(results_payload, out_pkl_path)

                print(
                    f"  [{run_counter:2d}/{total_runs}] [GATE PASS 100%] {ds_key}/{method_name:<21}/seed={seed:3d} | "
                    f"Board Acc={board_acc:6.2f}% | Avg Viol={avg_viol:5.2f} | "
                    f"Total={total_time:6.2f}s ({solve_time_per_board:.4f}s/bảng)",
                    flush=True,
                )

    results_payload["metadata"]["validation_passed"] = True
    results_payload["metadata"]["updated_at_utc"] = utc_now_iso()
    atomic_pickle_dump(results_payload, out_pkl_path)

    # 5. Bảng tóm tắt nhanh: Board Acc Mean ± Std (%), Avg Violations, Time/Board
    print("\n" + "=" * 104)
    print(f"[4/4] TÓM TẮT SƠ BỘ ZERO-SHOT TinyARM & CONTRAST ({mode_banner}) — MEAN ± STD QUA 3 SEEDS {seeds}")
    print("=" * 104)
    print(
        f"{'Dataset':<9} | {'M':>4} | {'Method':<22} | {'Board Acc (%)':>19} | "
        f"{'Avg Violations':>17} | {'Time/Board (s)':>17}"
    )
    print("-" * 104)

    for ds_key in selected_datasets:
        ds_entry = results_payload["datasets"][ds_key]
        targets = ds_entry["targets"]
        m_boards = len(targets)
        for method_name in methods_to_run:
            accs, viols, times = [], [], []
            for seed in seeds:
                run_obj = ds_entry[method_name][seed]
                p2d = run_obj["preds"]
                accs.append(float(np.mean(np.all(p2d == targets, axis=1)) * 100.0))
                viols.append(
                    float(np.mean([count_sudoku_violations(p2d[i], n_size=9, box_r=3, box_c=3) for i in range(m_boards)]))
                )
                times.append(float(run_obj["solve_time"]))
            print(
                f"{ds_key:<9} | {m_boards:>4} | {method_name:<22} | "
                f"{float(np.mean(accs)):7.2f} ± {float(np.std(accs)):<7.2f}  | "
                f"{float(np.mean(viols)):6.2f} ± {float(np.std(viols)):<6.2f}  | "
                f"{float(np.mean(times)):7.4f} ± {float(np.std(times)):<6.4f}"
            )

    print("-" * 104)
    fsize = os.path.getsize(out_pkl_path)
    print(f"[OK] Đã lưu kết quả tại: {out_pkl_path} ({fsize:,} bytes) | validation_passed = True")
    print("=" * 104)
    return results_payload


# ===========================================================================
# 4. Các giai đoạn khung / Placeholder sạch cho Tasks T07, T08, T09
# ===========================================================================


def run_stage_csp(args: argparse.Namespace, cfg: Dict[str, Any]) -> None:
    """[Placeholder cho Task T07] Chạy 3 giải thuật CSP (`backtracking`, `mrv`, `ac3`) trên 3 bộ mới."""
    print(
        "[PLACEHOLDER — TASK T07] Stage `csp` sẽ được cài đặt tại Task T07 để chạy `solve_csp` "
        "và xuất `results/cross_dataset_csp_results.npz`."
    )


def run_stage_metrics(args: argparse.Namespace, cfg: Dict[str, Any]) -> None:
    """[Placeholder cho Task T08] Chấm điểm 5 thước đo chuẩn + tổng hợp `results/cross_dataset_metrics.json`."""
    print(
        "[PLACEHOLDER — TASK T08] Stage `metrics` sẽ được cài đặt tại Task T08 để gọi `evaluate_predictions()` "
        "và xuất `results/cross_dataset_metrics.json`."
    )


def run_stage_plot(args: argparse.Namespace, cfg: Dict[str, Any]) -> None:
    """[Placeholder cho Task T09] Vẽ biểu đồ đối sánh 300 DPI `results/fig5_cross_dataset.png/.pdf`."""
    print(
        "[PLACEHOLDER — TASK T09] Stage `plot` sẽ được cài đặt tại Task T09 để vẽ `fig5_cross_dataset.png/.pdf`."
    )


# ===========================================================================
# 4. CLI & Điểm vào chính
# ===========================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="T05–T09: Đánh giá Zero-Shot Cross-Dataset (TinyMDM, TinyARM, CSP, Metrics & Figure 5)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/zero_shot_eval_config.json",
        help="Đường dẫn tới file cấu hình khóa cứng từ T01.",
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=["mdm", "arm", "csp", "metrics", "plot", "all"],
        default="mdm",
        help="Giai đoạn thực thi: mdm (T05) | arm (T06) | csp (T07) | metrics (T08) | plot (T09) | all.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Thư mục chứa 3 tệp test_kaggle_500.npz, test_satnet_500.npz, test_extreme.npz.",
    )
    parser.add_argument(
        "--ckpt-path",
        type=str,
        default=None,
        help="Đường dẫn tùy chọn tới checkpoint `mdm_9x9_best.pt` (tự dò checkpoints/, data/, Colab Drive nếu bỏ trống).",
    )
    parser.add_argument(
        "--arm-ckpt-path",
        type=str,
        default=None,
        help="Đường dẫn tùy chọn tới checkpoint `arm_9x9_best.pt` (tự dò checkpoints/, data/, Colab Drive nếu bỏ trống).",
    )
    parser.add_argument(
        "--include-contrast",
        dest="include_contrast",
        action="store_true",
        default=True,
        help="Chạy kèm 2 chiến lược đối chiếu yếu hơn (`mdm_margin_gumbel_0.5`, `mdm_entropy`) trong `--stage arm` (mặc định: bật).",
    )
    parser.add_argument(
        "--no-contrast",
        dest="include_contrast",
        action="store_false",
        help="Chỉ chạy riêng `TinyARM` trong `--stage arm`, bỏ qua 2 chiến lược đối chiếu.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results",
        help="Thư mục lưu kết quả đầu ra (mặc định: results).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Thiết bị suy luận: 'auto' (ưu tiên CUDA GPU nếu có), 'cuda' hoặc 'cpu'.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["kaggle", "satnet", "extreme"],
        default=["kaggle", "satnet", "extreme"],
        help="Danh sách tập dữ liệu cần chạy (mặc định: kaggle satnet extreme).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Số mẫu tối đa mỗi tập cho chế độ smoke-test (lưu riêng ra smoke_test_cross_dataset_mdm.pkl).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Mini-batch size cho suy luận (0 = tự chọn 128 trên CUDA / 32 trên CPU; 1 = chạy tuần tự adaptive_decode).",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bật/tắt chế độ lưu tạm & tiếp tục sau từng cụm (dataset, strategy, seed) (mặc định: --resume).",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    if not os.path.isfile(args.config):
        raise FileNotFoundError(
            f"Không tìm thấy file cấu hình T01 tại `{args.config}`. Hãy kiểm tra lại Task T01."
        )
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if cfg.get("retrain_allowed", True) is not False:
        raise ValueError("Vi phạm quy chuẩn T01: `retrain_allowed` phải là `false`!")

    if args.stage in ("mdm", "all"):
        run_stage_mdm(args, cfg)
    if args.stage in ("arm", "all"):
        run_stage_arm(args, cfg)
    if args.stage in ("csp", "all"):
        run_stage_csp(args, cfg)
    if args.stage in ("metrics", "all"):
        run_stage_metrics(args, cfg)
    if args.stage in ("plot", "all"):
        run_stage_plot(args, cfg)


if __name__ == "__main__":
    main()
