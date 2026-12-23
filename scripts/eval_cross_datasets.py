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
# 4. Giai đoạn `csp` (Task T07) — 3 Baseline CSP Cổ điển trên 3 Tập Mới
# ===========================================================================

def _trim_and_validate_csp_history(
    quiz_1d: np.ndarray,
    pred_1d: np.ndarray,
    hist: List[Dict[str, Any]],
    dataset_name: str,
    method: str,
    board_idx: int,
    max_keep: int = 300,
) -> List[Dict[str, Any]]:
    """Kiểm định Data Contract v2 cho đầu ra CSP (rút gọn nếu > max_keep bước giống TV1)."""
    from src.interfaces import validate_step_history

    tag = f"(dataset={dataset_name}, method={method}, board_idx={board_idx})"

    if not isinstance(pred_1d, np.ndarray) or pred_1d.shape != (81,):
        raise AssertionError(f"[CSP GATE FAIL] {tag}: pred_1d phải có shape (81,), nhận {getattr(pred_1d, 'shape', type(pred_1d))}.")
    if pred_1d.dtype != np.int64:
        raise AssertionError(f"[CSP GATE FAIL] {tag}: pred_1d.dtype={pred_1d.dtype}, kỳ vọng int64.")
    if int(pred_1d.min()) < 0 or int(pred_1d.max()) > 9:
        raise AssertionError(f"[CSP GATE FAIL] {tag}: pred_1d có giá trị ngoài [0, 9].")

    given_mask = quiz_1d != 0
    if not bool(np.all(pred_1d[given_mask] == quiz_1d[given_mask])):
        raise AssertionError(f"[CSP GATE FAIL] {tag}: pred_1d làm biến đổi ô đề bài cho sẵn!")

    if len(hist) > max_keep:
        half = max_keep // 2
        trimmed = hist[:half] + hist[-(max_keep - half) :]
        hist = [dict(entry) for entry in trimmed]
        for idx_s, entry in enumerate(hist, start=1):
            entry["step"] = int(idx_s)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok = validate_step_history(hist, seq_len=81)
    if not ok:
        raise AssertionError(
            f"[CSP GATE FAIL] {tag}: validate_step_history(hist, seq_len=81) trả về False!\n{buf.getvalue()}"
        )
    return hist


def _save_csp_outputs_atomic(
    npz_path: str,
    pkl_path: str,
    selected_datasets: List[str],
    csp_methods: List[str],
    npz_payload: Dict[str, Any],
    pkl_payload: Dict[str, Any],
) -> None:
    """Lưu nguyên tử cả `.npz` lẫn `.pkl` để bảo toàn tiến độ `--resume`."""
    os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)
    save_dict: Dict[str, Any] = {
        "datasets": np.array(selected_datasets),
        "methods": np.array(csp_methods),
    }
    save_dict.update(npz_payload)

    # np.savez_compressed yêu cầu đuôi .npz nếu truyền đường dẫn string -> mở file handle để atomic replace
    tmp_npz = npz_path + ".tmp"
    with open(tmp_npz, "wb") as f_npz:
        np.savez_compressed(f_npz, **save_dict)
    os.replace(tmp_npz, npz_path)

    atomic_pickle_dump(pkl_payload, pkl_path)


def verify_cross_file_sync(
    out_dir: str,
    csp_npz_path: str,
    selected_datasets: List[str],
) -> None:
    """Kiểm tra đồng bộ chéo giữa T05 (MDM), T06 (ARM + Contrast) và T07 (CSP)."""
    mdm_pkl = os.path.join(out_dir, "cross_dataset_mdm_results.pkl")
    arm_pkl = os.path.join(out_dir, "cross_dataset_arm_contrast_results.pkl")

    print("\n" + "=" * 102)
    print("KIỂM TRA ĐỒNG BỘ CHÉO MA TRẬN 7 PHƯƠNG PHÁP LÕI + 2 CONTRAST (CROSS-FILE SYNC CHECK: T05 / T06 / T07)")
    print("=" * 102)

    csp_data = np.load(csp_npz_path)

    has_mdm = os.path.isfile(mdm_pkl)
    has_arm = os.path.isfile(arm_pkl)
    mdm_obj = None
    arm_obj = None

    if has_mdm:
        with open(mdm_pkl, "rb") as f:
            mdm_obj = pickle.load(f)
        print(f"  [FOUND] T05 MDM  : {mdm_pkl} ({os.path.getsize(mdm_pkl):,} bytes)")
    else:
        print(f"  [INFO]  Chưa thấy file T05 tại `{mdm_pkl}` — bỏ qua đối chiếu T05.")

    if has_arm:
        with open(arm_pkl, "rb") as f:
            arm_obj = pickle.load(f)
        print(f"  [FOUND] T06 ARM  : {arm_pkl} ({os.path.getsize(arm_pkl):,} bytes)")
    else:
        print(f"  [INFO]  Chưa thấy file T06 tại `{arm_pkl}` — bỏ qua đối chiếu T06.")

    print(f"  [FOUND] T07 CSP  : {csp_npz_path} ({os.path.getsize(csp_npz_path):,} bytes)")

    core_7_methods = [
        "tiny_arm",
        "mdm_random",
        "mdm_top_prob",
        "mdm_margin",
        "csp_backtracking",
        "csp_mrv",
        "csp_ac3",
    ]
    contrast_2_methods = ["mdm_margin_gumbel_0.5", "mdm_entropy"]

    all_passed = True
    for ds_key in selected_datasets:
        csp_in = csp_data[f"{ds_key}_inputs"]
        csp_tg = csp_data[f"{ds_key}_targets"]
        present_methods: List[str] = []

        for m in ("backtracking", "mrv", "ac3"):
            if f"{ds_key}_preds_{m}" in csp_data:
                present_methods.append(f"csp_{m}")

        if mdm_obj is not None:
            ds_m = mdm_obj["datasets"][ds_key]
            assert np.array_equal(ds_m["inputs"], csp_in), f"LỆCH `inputs` giữa T05 và T07 trên `{ds_key}`!"
            assert np.array_equal(ds_m["targets"], csp_tg), f"LỆCH `targets` giữa T05 và T07 trên `{ds_key}`!"
            for strat in ("random", "top_prob", "margin"):
                if strat in ds_m and set(ds_m[strat].keys()) >= {42, 123, 999}:
                    present_methods.append(f"mdm_{strat}")

        if arm_obj is not None:
            ds_a = arm_obj["datasets"][ds_key]
            assert np.array_equal(ds_a["inputs"], csp_in), f"LỆCH `inputs` giữa T06 và T07 trên `{ds_key}`!"
            assert np.array_equal(ds_a["targets"], csp_tg), f"LỆCH `targets` giữa T06 và T07 trên `{ds_key}`!"
            if "tiny_arm" in ds_a and set(ds_a["tiny_arm"].keys()) >= {42, 123, 999}:
                present_methods.append("tiny_arm")
            for c_m in contrast_2_methods:
                if c_m in ds_a and set(ds_a[c_m].keys()) >= {42, 123, 999}:
                    present_methods.append(c_m)

        missing_core = [m for m in core_7_methods if m not in present_methods]
        missing_contrast = [m for m in contrast_2_methods if m not in present_methods]

        if has_mdm and has_arm:
            if missing_core or missing_contrast:
                all_passed = False
                print(
                    f"  [WARN] `{ds_key}` (M={len(csp_in)}): thiếu core={missing_core}, thiếu contrast={missing_contrast}"
                )
            else:
                print(
                    f"  [PASS] `{ds_key:<7}` (M={len(csp_in):3d}): inputs/targets khớp 100% (T05=T06=T07) | "
                    f"Đủ 7/7 phương pháp lõi + 2/2 contrast!"
                )
        else:
            print(
                f"  [PARTIAL] `{ds_key:<7}` (M={len(csp_in):3d}): hiện có {len(present_methods)} phương pháp ({present_methods})"
            )

    if has_mdm and has_arm and all_passed:
        print("-" * 102)
        print("[PASS] ĐỒNG BỘ CHÉO 100% T05 + T06 + T07 — ĐỦ MA TRẬN 7 PHƯƠNG PHÁP LÕI + 2 CONTRAST SẴN SÀNG CHO T08!")
    print("=" * 102)


def run_stage_csp(args: argparse.Namespace, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Thực thi hoàn chỉnh Task T07 (`--stage csp`):
    Chạy 3 thuật toán CSP cổ điển (`backtracking`, `mrv`, `ac3`) trên 3 bộ mới (`kaggle`, `satnet`, `extreme`),
    khẳng định MRV đạt 100.00% Exact Board Acc & 0.00 violations, xuất `.npz` + `.pkl` và kiểm tra đồng bộ chéo.
    """
    from src.data_csp import load_pilot_data, solve_csp
    from src.metrics import count_sudoku_violations, is_valid_solution

    csp_methods: List[str] = list(cfg["methods_matrix"]["csp_methods"])
    assert csp_methods == ["backtracking", "mrv", "ac3"], f"CSP methods lệch chuẩn T01: {csp_methods}"

    is_smoke = args.max_samples is not None and int(args.max_samples) > 0
    os.makedirs(args.out_dir, exist_ok=True)

    npz_filename = "smoke_test_cross_dataset_csp.npz" if is_smoke else "cross_dataset_csp_results.npz"
    pkl_filename = "smoke_test_cross_dataset_csp.pkl" if is_smoke else "cross_dataset_csp_histories.pkl"
    out_npz_path = os.path.join(args.out_dir, npz_filename)
    out_pkl_path = os.path.join(args.out_dir, pkl_filename)

    selected_datasets: List[str] = list(args.datasets)

    print("\n" + "=" * 102)
    mode_banner = f"SMOKE-TEST (max_samples={args.max_samples})" if is_smoke else "FULL EVALUATION (100%)"
    print(f"TASK T07 — STAGE: CSP BASELINES (Backtracking, MRV + FC, AC-3) | {mode_banner}")
    print("=" * 102)

    # 1. Kiểm tra đủ 3 tệp dữ liệu (fail-fast)
    dataset_paths: Dict[str, str] = {}
    print(f"[1/4] Kiểm tra tệp dữ liệu cho các tập: {selected_datasets}", flush=True)
    for ds_key in selected_datasets:
        ds_p = resolve_dataset_npz(args.data_dir, ds_key)
        dataset_paths[ds_key] = ds_p
        print(f"      - {ds_key:<8} -> {ds_p}", flush=True)

    # 2. Nạp tiến độ tạm nếu bật `--resume`
    npz_payload: Dict[str, Any] = {}
    pkl_payload: Dict[str, Any] = {
        "metadata": {
            "protocol_version": cfg.get("protocol_version", "v1.0-zero-shot-cross-dataset"),
            "methods": csp_methods,
            "n_size": 9,
            "max_history_keep": 300,
            "smoke_test_max_samples": int(args.max_samples) if is_smoke else None,
            "updated_at_utc": utc_now_iso(),
            "validation_passed": False,
        },
        "datasets": {},
    }

    if args.resume and os.path.isfile(out_npz_path) and os.path.isfile(out_pkl_path):
        try:
            prev_npz = np.load(out_npz_path)
            for k in prev_npz.files:
                if k not in ("datasets", "methods"):
                    npz_payload[k] = prev_npz[k]
            with open(out_pkl_path, "rb") as f:
                prev_pkl = pickle.load(f)
            if isinstance(prev_pkl, dict) and isinstance(prev_pkl.get("datasets"), dict):
                pkl_payload["datasets"] = prev_pkl["datasets"]
            print(
                f"\n[RESUME] Đã nạp tiến độ tạm từ `{out_npz_path}` & `{out_pkl_path}`.",
                flush=True,
            )
        except Exception as exc:
            print(f"\n[RESUME] Cảnh báo không đọc được file tạm cũ ({exc}) — khởi tạo mới.", flush=True)
            npz_payload = {}
            pkl_payload["datasets"] = {}

    # 3. Chạy lần lượt 3 tập × 3 thuật toán CSP
    print("\n[2/4] Bắt đầu chạy 3 thuật toán CSP cổ điển (`backtracking`, `mrv`, `ac3`)...", flush=True)
    summary_rows: List[Dict[str, Any]] = []

    for ds_key in selected_datasets:
        quizzes_all, targets_all = load_pilot_data(dataset_paths[ds_key])
        assert quizzes_all.ndim == 2 and quizzes_all.shape[1] == 81 and quizzes_all.dtype == np.int64
        assert targets_all.shape == quizzes_all.shape and targets_all.dtype == np.int64

        if is_smoke:
            n_take = min(int(args.max_samples), len(quizzes_all))
            quizzes = np.ascontiguousarray(quizzes_all[:n_take], dtype=np.int64)
            targets = np.ascontiguousarray(targets_all[:n_take], dtype=np.int64)
        else:
            quizzes = np.ascontiguousarray(quizzes_all, dtype=np.int64)
            targets = np.ascontiguousarray(targets_all, dtype=np.int64)

        m_boards = int(len(quizzes))
        print(f"\n{'#' * 88}")
        print(f"TẬP DỮ LIỆU: {ds_key.upper()} | M = {m_boards} bảng (giữ đúng thứ tự gốc, không shuffle)")
        print(f"{'#' * 88}", flush=True)

        # Kiểm tra nếu tập dữ liệu thay đổi kích thước so với cache cũ -> reset cache cho tập này
        cached_in = npz_payload.get(f"{ds_key}_inputs")
        if cached_in is None or cached_in.shape != quizzes.shape or not np.array_equal(cached_in, quizzes):
            npz_payload[f"{ds_key}_inputs"] = quizzes
            npz_payload[f"{ds_key}_targets"] = targets
            for m in csp_methods:
                npz_payload.pop(f"{ds_key}_preds_{m}", None)
                npz_payload.pop(f"{ds_key}_steps_{m}", None)
            npz_payload[f"{ds_key}_solve_times"] = np.zeros(len(csp_methods), dtype=np.float64)
            pkl_payload["datasets"][ds_key] = {}

        if ds_key not in pkl_payload["datasets"] or not isinstance(pkl_payload["datasets"][ds_key], dict):
            pkl_payload["datasets"][ds_key] = {}

        solve_times_vec = np.asarray(
            npz_payload.get(f"{ds_key}_solve_times", np.zeros(len(csp_methods), dtype=np.float64)),
            dtype=np.float64,
        )
        if solve_times_vec.shape != (len(csp_methods),):
            solve_times_vec = np.zeros(len(csp_methods), dtype=np.float64)

        for m_idx, method in enumerate(csp_methods):
            preds_key = f"{ds_key}_preds_{method}"
            steps_key = f"{ds_key}_steps_{method}"
            hist_cached = pkl_payload["datasets"][ds_key].get(method)

            if (
                args.resume
                and preds_key in npz_payload
                and isinstance(npz_payload[preds_key], np.ndarray)
                and npz_payload[preds_key].shape == (m_boards, 81)
                and isinstance(hist_cached, dict)
                and isinstance(hist_cached.get("histories"), list)
                and len(hist_cached["histories"]) == m_boards
            ):
                preds_arr = npz_payload[preds_key]
                avg_time = float(hist_cached["solve_time"])
                solve_times_vec[m_idx] = avg_time
                print(
                    f"  [RESUME SKIP] {ds_key}/{method:<12} | M={m_boards} | Avg Time={avg_time:.4f}s/bảng",
                    flush=True,
                )
            else:
                print(f"\n  >>> Chạy CSP `{method}` trên `{ds_key}` ({m_boards} bảng)...", flush=True)
                preds_arr = np.zeros((m_boards, 81), dtype=np.int64)
                steps_arr = np.zeros(m_boards, dtype=np.int64)
                histories_list: List[List[Dict[str, Any]]] = []

                t0 = time.perf_counter()
                for i in range(m_boards):
                    q_1d = quizzes[i]
                    pred_1d, hist = solve_csp(q_1d, method=method, n_size=9)
                    pred_1d = np.asarray(pred_1d, dtype=np.int64).reshape(81)
                    steps_arr[i] = int(len(hist))

                    valid_hist = _trim_and_validate_csp_history(
                        quiz_1d=q_1d,
                        pred_1d=pred_1d,
                        hist=hist,
                        dataset_name=ds_key,
                        method=method,
                        board_idx=i,
                        max_keep=300,
                    )
                    preds_arr[i] = pred_1d
                    histories_list.append(valid_hist)

                    if (i + 1) % 50 == 0 or (i + 1) == m_boards:
                        elapsed_now = time.perf_counter() - t0
                        rate = (i + 1) / max(elapsed_now, 1e-6)
                        print(
                            f"      ... {ds_key}/{method}: {i + 1:3d}/{m_boards} bảng "
                            f"({elapsed_now:6.2f}s, {rate:6.1f} bảng/s)",
                            flush=True,
                        )

                total_time = float(time.perf_counter() - t0)
                avg_time = float(total_time / m_boards) if m_boards > 0 else 0.0
                solve_times_vec[m_idx] = avg_time

                npz_payload[preds_key] = preds_arr
                npz_payload[steps_key] = steps_arr
                npz_payload[f"{ds_key}_solve_times"] = solve_times_vec.copy()

                pkl_payload["datasets"][ds_key][method] = {
                    "histories": histories_list,
                    "solve_time": round(avg_time, 6),
                    "total_time": round(total_time, 4),
                }
                pkl_payload["metadata"]["updated_at_utc"] = utc_now_iso()

                _save_csp_outputs_atomic(
                    npz_path=out_npz_path,
                    pkl_path=out_pkl_path,
                    selected_datasets=selected_datasets,
                    csp_methods=csp_methods,
                    npz_payload=npz_payload,
                    pkl_payload=pkl_payload,
                )

            # Tính thống kê & kiểm định tiêu chí cứng cho MRV + FC
            exact_matches = np.all(preds_arr == targets, axis=1)
            board_acc_pct = float(np.mean(exact_matches) * 100.0)
            valid_sol_pct = float(
                np.mean([
                    1.0 if is_valid_solution(preds_arr[i], input_1d=quizzes[i], n_size=9, box_r=3, box_c=3) else 0.0
                    for i in range(m_boards)
                ])
                * 100.0
            )
            viols_list = [
                count_sudoku_violations(preds_arr[i], n_size=9, box_r=3, box_c=3) for i in range(m_boards)
            ]
            avg_viol = float(np.mean(viols_list))
            unsolved_cnt = int(np.sum(np.any(preds_arr == 0, axis=1)))

            if method == "mrv":
                bad_indices = [
                    i for i in range(m_boards)
                    if (not bool(exact_matches[i])) or viols_list[i] != 0 or bool(np.any(preds_arr[i] == 0))
                ]
                assert len(bad_indices) == 0, (
                    f"[MRV HARD GATE FAIL] Trên tập `{ds_key}`, MRV+FC không đạt 100% Exact Board Acc / 0 violations! "
                    f"Các chỉ số bảng lỗi: {bad_indices[:20]} (tổng {len(bad_indices)} bảng)."
                )
                print(
                    f"  [MRV HARD GATE PASS] `{ds_key}`: Exact Board Acc = 100.00% ({m_boards}/{m_boards}), "
                    f"Avg Violations = 0.00, Unsolved = 0.",
                    flush=True,
                )

            summary_rows.append({
                "dataset": ds_key,
                "method": method,
                "num_samples": m_boards,
                "board_acc_pct": board_acc_pct,
                "valid_sol_pct": valid_sol_pct,
                "avg_violations": avg_viol,
                "unsolved_count": unsolved_cnt,
                "avg_time_sec": float(solve_times_vec[m_idx]),
            })

    # Lưu bản hoàn thiện cuối cùng với validation_passed = True
    pkl_payload["metadata"]["validation_passed"] = True
    pkl_payload["metadata"]["updated_at_utc"] = utc_now_iso()
    _save_csp_outputs_atomic(
        npz_path=out_npz_path,
        pkl_path=out_pkl_path,
        selected_datasets=selected_datasets,
        csp_methods=csp_methods,
        npz_payload=npz_payload,
        pkl_payload=pkl_payload,
    )

    # 4. In bảng tóm tắt đầy đủ cho 3 tập × 3 thuật toán CSP
    print("\n" + "=" * 102)
    print(f"[3/4] BẢNG TÓM TẮT 3 THUẬT TOÁN CSP CỔ ĐIỂN TRÊN 3 BỘ MỚI ({mode_banner})")
    print("=" * 102)
    print(
        f"{'Dataset':<9} | {'Method':<13} | {'Samples':>7} | {'Board Acc (%)':>13} | "
        f"{'Valid Sol (%)':>13} | {'Avg Viol':>8} | {'Avg Time/Board (s)':>18}"
    )
    print("-" * 102)
    for row in summary_rows:
        print(
            f"{row['dataset']:<9} | {row['method']:<13} | {row['num_samples']:>7d} | "
            f"{row['board_acc_pct']:>12.2f}% | {row['valid_sol_pct']:>12.2f}% | "
            f"{row['avg_violations']:>8.2f} | {row['avg_time_sec']:>18.5f}"
        )
    print("-" * 102)
    print(f"[OK] Đã lưu File 1 (.npz): {out_npz_path} ({os.path.getsize(out_npz_path):,} bytes)")
    print(f"[OK] Đã lưu File 2 (.pkl): {out_pkl_path} ({os.path.getsize(out_pkl_path):,} bytes)")
    print("=" * 102)

    # 5. Kiểm tra đồng bộ chéo với T05 & T06 (chỉ chạy ở chế độ FULL)
    if not is_smoke:
        print("\n[4/4] Chạy kiểm tra đồng bộ chéo với T05 & T06...")
        verify_cross_file_sync(
            out_dir=args.out_dir,
            csp_npz_path=out_npz_path,
            selected_datasets=selected_datasets,
        )

    return {"npz_path": out_npz_path, "pkl_path": out_pkl_path, "summary": summary_rows}


# ===========================================================================
# 5. Giai đoạn `metrics` (Task T08) — Chấm 5 Thước đo & Xuất Bảng 5 Bộ Dữ liệu
# ===========================================================================

DATASET_ORDER_5: List[str] = [
    "kaggle",
    "satnet",
    "radcliffe_standard",
    "radcliffe_hard",
    "extreme",
]

DATASET_DISPLAY_META: Dict[str, Dict[str, Any]] = {
    "kaggle": {
        "display_name": "Kaggle 1M",
        "short_label": "Kaggle (500)",
        "regime": "Zero-Shot (New)",
    },
    "satnet": {
        "display_name": "SATNet 9×9",
        "short_label": "SATNet (500)",
        "regime": "Zero-Shot (New)",
    },
    "radcliffe_standard": {
        "display_name": "Radcliffe Standard",
        "short_label": "Radcliffe Std (500)",
        "regime": "In-Distribution (Read-Only)",
    },
    "radcliffe_hard": {
        "display_name": "Radcliffe Hard",
        "short_label": "Radcliffe Hard (500)",
        "regime": "Easy-to-Hard (Read-Only)",
    },
    "extreme": {
        "display_name": "Extreme",
        "short_label": "Extreme (170)",
        "regime": "Zero-Shot Stress Test (New)",
    },
}

METHOD_ORDER_9: List[Tuple[str, str, str]] = [
    ("mdm_margin", "TinyMDM — Top Prob. Margin (g=0.0)", "deep_core"),
    ("mdm_top_prob", "TinyMDM — Top Probability (g=0.0)", "deep_core"),
    ("mdm_random", "TinyMDM — Random", "deep_core"),
    ("tiny_arm", "TinyARM (Left-to-Right)", "deep_core"),
    ("csp_mrv", "CSP — MRV + Forward Checking", "csp_core"),
    ("csp_backtracking", "CSP — Backtracking", "csp_core"),
    ("csp_ac3", "CSP — AC-3 (No Backtrack)", "csp_core"),
    ("mdm_margin_gumbel_0.5", "TinyMDM — Margin + Gumbel 0.5 [Contrast]", "deep_contrast"),
    ("mdm_entropy", "TinyMDM — Min Shannon Entropy [Contrast]", "deep_contrast"),
]


def _sanitize_json_obj(obj: Any) -> Any:
    """Đảm bảo 100% không tồn tại NaN/Infinity hay kiểu NumPy thô trước khi ghi JSON chuẩn."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [_sanitize_json_obj(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(x) for x in obj]
    return obj


def _agg_seed_metric(per_seed_vals: Dict[int, Optional[float]]) -> Dict[str, Any]:
    """Tổng hợp `mean`, `std` (`ddof=0`) và `per_seed` an toàn với giá trị `None` (n=0)."""
    valid = [float(v) for v in per_seed_vals.values() if v is not None and np.isfinite(float(v))]
    per_seed_clean = {
        str(s): (float(v) if (v is not None and np.isfinite(float(v))) else None)
        for s, v in per_seed_vals.items()
    }
    if not valid:
        return {"mean": None, "std": None, "per_seed": per_seed_clean}
    return {
        "mean": float(np.mean(valid)),
        "std": float(np.std(valid, ddof=0)) if len(valid) > 1 else 0.0,
        "per_seed": per_seed_clean,
    }


def _det_metric(val: Optional[float]) -> Dict[str, Any]:
    """Đóng gói chuẩn metric cho phương pháp tất định (CSP)."""
    if val is None or not np.isfinite(float(val)):
        return {"mean": None, "std": None, "value": None}
    fval = float(val)
    return {"mean": fval, "std": 0.0, "value": fval}


def _extract_radcliffe_method_metrics(raw_m: Dict[str, Any], is_deep: bool) -> Dict[str, Any]:
    """Trích xuất chính xác số liệu từ `results/final_metrics_9x9.json` (không làm tròn thủ công)."""
    def _pair(key: str) -> Tuple[Optional[float], Optional[float]]:
        if key not in raw_m:
            return None, None
        val = raw_m[key]
        if isinstance(val, dict):
            m = val.get("mean")
            s = val.get("std", 0.0)
            return (float(m) if m is not None else None), (float(s) if s is not None else 0.0)
        if val is None:
            return None, None
        return float(val), 0.0

    def _pack(key: str, allow_null_if_csp: bool = False) -> Dict[str, Any]:
        if allow_null_if_csp and not is_deep:
            return {"mean": None, "std": None, "value": None}
        m, s = _pair(key)
        if is_deep:
            return {"mean": m, "std": s}
        return _det_metric(m)

    low_cnt_m, _ = _pair("low_margin_total")
    high_cnt_m, _ = _pair("high_margin_total")

    out: Dict[str, Any] = {
        "is_deterministic": not is_deep,
        "num_seeds": int(raw_m.get("num_seeds", 3)) if is_deep else 1,
        "board_accuracy_pct": _pack("board_accuracy_pct"),
        "valid_solution_rate_pct": _pack("valid_solution_rate_pct"),
        "cell_accuracy_pct": _pack("cell_accuracy_pct"),
        "blank_cell_accuracy_pct": _pack("blank_cell_accuracy_pct"),
        "avg_constraint_violations": _pack("avg_constraint_violations"),
        "high_margin_cell_acc_pct": (
            {"mean": None, "std": None}
            if (is_deep and (high_cnt_m is None or high_cnt_m <= 0))
            else _pack("high_margin_cell_acc_pct", allow_null_if_csp=True)
        ),
        "low_margin_cell_acc_pct": (
            {"mean": None, "std": None}
            if (is_deep and (low_cnt_m is None or low_cnt_m <= 0))
            else _pack("low_margin_cell_acc_pct", allow_null_if_csp=True)
        ),
        "high_margin_count": _pack("high_margin_total", allow_null_if_csp=True),
        "low_margin_count": _pack("low_margin_total", allow_null_if_csp=True),
        "mean_margin": _pack("mean_margin", allow_null_if_csp=True),
        "solve_time_sec": _pack("solve_time_per_board"),
    }
    return out


def _fmt_metric_cell(metric_obj: Optional[Dict[str, Any]], is_det: bool, decimals: int = 2, na_label: str = "—") -> str:
    if not isinstance(metric_obj, dict) or metric_obj.get("mean") is None:
        return na_label
    m = float(metric_obj["mean"])
    s = float(metric_obj.get("std") or 0.0)
    if is_det:
        return f"{m:.{decimals}f}"
    return f"{m:.{decimals}f} ± {s:.{decimals}f}"


def _render_t08_summary_markdown(payload: Dict[str, Any]) -> Tuple[str, str, str]:
    """Sinh đầy đủ 4 bảng Markdown cho `docs/T08_CROSS_DATASET_SUMMARY.md` và trả về (full_md, table1_md, table4_md)."""
    datasets = payload["datasets"]
    meta = payload["metadata"]
    checks = payload["sanity_checks"]

    # --- BẢNG 1: Master 5-Dataset Board Accuracy (%) ---
    t1_lines: List[str] = [
        "## Bảng 1: Master 5-Dataset Exact Board Accuracy (%) — Trục Độ khó Tăng dần",
        "",
        "| Phương pháp | Kaggle (500)<br>*(Zero-Shot)* | SATNet (500)<br>*(Zero-Shot)* | Radcliffe Std (500)<br>*(In-Dist)* | Radcliffe Hard (500)<br>*(Easy-to-Hard)* | Extreme (170)<br>*(Zero-Shot Stress)* |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m_key, m_label, m_group in METHOD_ORDER_9:
        is_det = m_group == "csp_core"
        row_cells = [f"**{m_label}**" if m_key in ("mdm_margin", "csp_mrv") else m_label]
        for ds_key in DATASET_ORDER_5:
            m_obj = datasets[ds_key]["methods"].get(m_key)
            if m_obj is None:
                row_cells.append("—")
            else:
                cell_str = _fmt_metric_cell(m_obj["board_accuracy_pct"], is_det=is_det, decimals=2)
                if m_key == "mdm_margin":
                    cell_str = f"**{cell_str}**"
                row_cells.append(cell_str)
        t1_lines.append("| " + " | ".join(row_cells) + " |")
    table1_md = "\n".join(t1_lines)

    # --- BẢNG 2: Chi tiết đủ 5 thước đo + Time cho 3 bộ dữ liệu mới ---
    t2_lines: List[str] = [
        "## Bảng 2: Chi tiết Đầy đủ 5 Thước đo & Thời gian trên 3 Bộ Dữ liệu Mới",
    ]
    for ds_key in ("kaggle", "satnet", "extreme"):
        ds_info = datasets[ds_key]
        t2_lines.extend([
            "",
            f"### 2.{('kaggle', 'satnet', 'extreme').index(ds_key) + 1}. {ds_info['display_name']} ($M = {ds_info['num_samples']}$ bảng — {ds_info['regime']})",
            "",
            "| Phương pháp | Board Acc (%) | Valid Sol (%) | Cell Acc (%) | Blank Cell Acc (%) | Avg Violations | Time (s/bảng) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for m_key, m_label, m_group in METHOD_ORDER_9:
            m_obj = ds_info["methods"].get(m_key)
            if m_obj is None:
                continue
            is_det = m_group == "csp_core"
            t2_lines.append(
                f"| {m_label} | "
                f"{_fmt_metric_cell(m_obj['board_accuracy_pct'], is_det, 2)} | "
                f"{_fmt_metric_cell(m_obj['valid_solution_rate_pct'], is_det, 2)} | "
                f"{_fmt_metric_cell(m_obj['cell_accuracy_pct'], is_det, 2)} | "
                f"{_fmt_metric_cell(m_obj['blank_cell_accuracy_pct'], is_det, 2)} | "
                f"{_fmt_metric_cell(m_obj['avg_constraint_violations'], is_det, 2)} | "
                f"{_fmt_metric_cell(m_obj['solve_time_sec'], is_det, 4)} |"
            )

    # --- BẢNG 3: Hiệu chuẩn Margin trên 3 bộ mới ---
    t3_lines: List[str] = [
        "## Bảng 3: Hiệu chuẩn Độ tự tin Margin (High Margin $\\ge 0.5$ vs. Low Margin $< 0.2$) trên 3 Bộ Mới",
        "",
        "| Bộ dữ liệu | Mô hình / Chiến lược | High Margin ($\\ge 0.5$) Acc (%) *(n TB)* | Low Margin ($< 0.2$) Acc (%) *(n TB)* | Delta (High − Low, %) | Mean Margin |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    deep_methods = [m for m in METHOD_ORDER_9 if m[2] != "csp_core"]
    for ds_key in ("kaggle", "satnet", "extreme"):
        ds_info = datasets[ds_key]
        for m_key, m_label, _ in deep_methods:
            m_obj = ds_info["methods"].get(m_key)
            if m_obj is None:
                continue
            hi_acc = m_obj["high_margin_cell_acc_pct"]
            lo_acc = m_obj["low_margin_cell_acc_pct"]
            hi_n = m_obj["high_margin_count"].get("mean")
            lo_n = m_obj["low_margin_count"].get("mean")

            if hi_acc.get("mean") is None or (hi_n is not None and hi_n == 0):
                hi_str = "N/A (n=0)"
            else:
                hi_str = f"{_fmt_metric_cell(hi_acc, False, 2)} *(n={hi_n:.0f})*"

            if lo_acc.get("mean") is None or (lo_n is not None and lo_n == 0):
                lo_str = "N/A (n=0)"
            else:
                lo_str = f"{_fmt_metric_cell(lo_acc, False, 2)} *(n={lo_n:.1f})*"

            if hi_acc.get("mean") is not None and lo_acc.get("mean") is not None:
                delta_str = f"+{hi_acc['mean'] - lo_acc['mean']:.2f}" if hi_acc["mean"] >= lo_acc["mean"] else f"{hi_acc['mean'] - lo_acc['mean']:.2f}"
            else:
                delta_str = "N/A (n=0)"

            mm_str = _fmt_metric_cell(m_obj["mean_margin"], False, 4)
            t3_lines.append(
                f"| {ds_info['display_name']} | {m_label} | {hi_str} | {lo_str} | {delta_str} | {mm_str} |"
            )

    # --- BẢNG 4: Kết quả kiểm định hợp lý T08 ---
    t4_lines: List[str] = [
        "## Bảng 4: Kết quả Kiểm định Hợp lý Tự động (T08 Sanity & Acceptance Checks)",
        "",
        "| # | Tiêu chí kiểm định | Trạng thái | Chi tiết đối chứng |",
        "| :---: | :--- | :---: | :--- |",
    ]
    for idx_c, c_item in enumerate(checks["items"], start=1):
        t4_lines.append(
            f"| {idx_c} | {c_item['name']} | **`{c_item['status']}`** | {c_item['detail']} |"
        )
    table4_md = "\n".join(t4_lines)

    hw = meta["hardware_notes"]
    full_lines: List[str] = [
        "# T08 — TỔNG HỢP ĐÁNH GIÁ ZERO-SHOT ĐA BỘ DỮ LIỆU (5 BỘ SUDOKU 9×9)",
        "",
        f"- **Phiên bản giao thức:** `{meta['protocol_version']}`",
        f"- **Thời điểm tổng hợp (UTC):** `{meta['updated_at_utc']}`",
        f"- **Số seeds học sâu:** `{meta['seeds']}` (tính `mean ± std` với `ddof=0`)",
        f"- **Tệp JSON máy đọc (phục vụ T09):** `{meta['metrics_out_path']}`",
        f"- **Ghi chú phần cứng thời gian chạy (minh bạch — không cộng gộp):**",
        f"  - T05 TinyMDM (3 bộ mới): `{hw['t05_mdm_device']}`",
        f"  - T06 TinyARM & Contrast (3 bộ mới): `{hw['t06_arm_contrast_device']}`",
        f"  - T07 CSP Baselines (3 bộ mới): `{hw['t07_csp_device']}`",
        f"  - Radcliffe Standard & Hard (cũ — chỉ đọc từ `final_metrics_9x9.json`): `{hw['radcliffe_legacy_note']}`",
        "",
        "---",
        "",
        table1_md,
        "",
        "---",
        "",
        "\n".join(t2_lines),
        "",
        "---",
        "",
        "\n".join(t3_lines),
        "",
        "---",
        "",
        table4_md,
        "",
    ]
    return "\n".join(full_lines), table1_md, table4_md


def run_stage_metrics(args: argparse.Namespace, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Thực thi hoàn chỉnh Task T08 (`--stage metrics`):
    1. Nạp & kiểm định đồng bộ 100% giữa T05, T06, T07 và đọc chỉ-đọc `results/final_metrics_9x9.json`.
    2. Chấm đủ 5 thước đo chuẩn + `solve_time_sec` bằng `evaluate_predictions()` từ `src/metrics.py`.
    3. Ghép cấu trúc 5 bộ dữ liệu theo trục độ khó tăng dần: Kaggle -> SATNet -> Radcliffe Std -> Radcliffe Hard -> Extreme.
    4. Chạy 6 kiểm định hợp lý tự động (`sanity_checks`) và xuất `results/cross_dataset_metrics.json` + `docs/T08_CROSS_DATASET_SUMMARY.md`.
    """
    from src.metrics import evaluate_predictions

    seeds: List[int] = [int(s) for s in cfg["inference_params"]["seeds"]]
    thr_high = float(cfg["metrics_contract"]["margin_thresholds"]["threshold_high"])
    thr_low = float(cfg["metrics_contract"]["margin_thresholds"]["threshold_low"])

    mdm_pkl_path = os.path.join(args.out_dir, "cross_dataset_mdm_results.pkl")
    arm_pkl_path = os.path.join(args.out_dir, "cross_dataset_arm_contrast_results.pkl")
    csp_npz_path = os.path.join(args.out_dir, "cross_dataset_csp_results.npz")
    csp_pkl_path = os.path.join(args.out_dir, "cross_dataset_csp_histories.pkl")
    rad_json_path = args.radcliffe_metrics_json

    print("\n" + "=" * 102)
    print("TASK T08 — STAGE: METRICS (CHẤM 5 THƯỚC ĐO & TỔNG HỢP 5 BỘ DỮ LIỆU SUDOKU 9×9)")
    print("=" * 102)

    # 1. Nạp & kiểm tra đủ 4 nguồn đầu vào (fail-fast nếu thiếu)
    for label, fpath, hint in [
        ("T05 MDM (.pkl)", mdm_pkl_path, "Chạy `--stage mdm` (T05)"),
        ("T06 ARM+Contrast (.pkl)", arm_pkl_path, "Chạy `--stage arm` (T06)"),
        ("T07 CSP (.npz)", csp_npz_path, "Chạy `--stage csp` (T07)"),
        ("T07 CSP histories (.pkl)", csp_pkl_path, "Chạy `--stage csp` (T07)"),
        ("Radcliffe 9x9 metrics (.json)", rad_json_path, "Truyền `--radcliffe-metrics-json <path>`"),
    ]:
        if not os.path.isfile(fpath):
            raise FileNotFoundError(
                f"LỖI: Không tìm thấy nguồn `{label}` tại `{fpath}`! Hướng dẫn: {hint}."
            )

    print("[1/5] Đang nạp 4 nguồn dữ liệu thực nghiệm (T05, T06, T07 & Radcliffe cũ)...", flush=True)
    with open(mdm_pkl_path, "rb") as f:
        mdm_data = pickle.load(f)
    with open(arm_pkl_path, "rb") as f:
        arm_data = pickle.load(f)
    csp_npz = np.load(csp_npz_path)
    with open(csp_pkl_path, "rb") as f:
        csp_hist_data = pickle.load(f)
    with open(rad_json_path, "r", encoding="utf-8") as f:
        rad_metrics_raw = json.load(f)

    # Cross-File Sync Gate: xác nhận inputs & targets khớp 100% giữa T05, T06, T07
    new_ds_keys = ["kaggle", "satnet", "extreme"]
    for ds_key in new_ds_keys:
        m_in = mdm_data["datasets"][ds_key]["inputs"]
        m_tg = mdm_data["datasets"][ds_key]["targets"]
        a_in = arm_data["datasets"][ds_key]["inputs"]
        a_tg = arm_data["datasets"][ds_key]["targets"]
        c_in = csp_npz[f"{ds_key}_inputs"]
        c_tg = csp_npz[f"{ds_key}_targets"]

        assert np.array_equal(m_in, a_in) and np.array_equal(m_in, c_in), (
            f"[SYNC FAIL] `inputs` của `{ds_key}` không khớp giữa T05, T06 và T07!"
        )
        assert np.array_equal(m_tg, a_tg) and np.array_equal(m_tg, c_tg), (
            f"[SYNC FAIL] `targets` của `{ds_key}` không khớp giữa T05, T06 và T07!"
        )
        print(f"      [SYNC PASS] `{ds_key:<7}` (M={len(m_in):3d}): inputs & targets khớp 100% (T05 == T06 == T07).", flush=True)

    # 2. Chấm đủ 5 thước đo bằng `evaluate_predictions()` từ `src/metrics.py` cho 3 tập mới
    print("\n[2/5] Chấm 5 thước đo chuẩn bằng `src.metrics.evaluate_predictions()` cho 3 bộ mới...", flush=True)
    datasets_out: Dict[str, Any] = {}
    valid_eq_board_diffs: List[Tuple[str, str, str, float]] = []

    def _eval_deep_method(
        ds_key: str,
        method_key: str,
        seed_runs: Dict[int, Dict[str, Any]],
        inputs_2d: np.ndarray,
        targets_2d: np.ndarray,
    ) -> Dict[str, Any]:
        per_seed_raw: Dict[str, Dict[int, Optional[float]]] = {
            "board_accuracy_pct": {},
            "valid_solution_rate_pct": {},
            "cell_accuracy_pct": {},
            "blank_cell_accuracy_pct": {},
            "avg_constraint_violations": {},
            "high_margin_cell_acc_pct": {},
            "low_margin_cell_acc_pct": {},
            "high_margin_count": {},
            "low_margin_count": {},
            "mean_margin": {},
            "solve_time_sec": {},
        }

        for seed in seeds:
            run_obj = seed_runs[seed]
            preds_2d = np.asarray(run_obj["preds"], dtype=np.int64)
            histories = run_obj["histories"]
            solve_t = float(run_obj["solve_time"])

            m_res = evaluate_predictions(
                preds_2d=preds_2d,
                targets_2d=targets_2d,
                histories=histories,
                n_size=9,
                box_r=3,
                box_c=3,
                threshold_high=thr_high,
                threshold_low=thr_low,
                inputs_2d=inputs_2d,
            )

            b_acc = float(m_res["board_accuracy_pct"])
            v_acc = float(m_res["valid_solution_rate_pct"])
            valid_eq_board_diffs.append((ds_key, method_key, f"seed={seed}", abs(v_acc - b_acc)))

            hi_cnt = int(m_res.get("high_margin_total", 0))
            lo_cnt = int(m_res.get("low_margin_total", 0))

            per_seed_raw["board_accuracy_pct"][seed] = b_acc
            per_seed_raw["valid_solution_rate_pct"][seed] = v_acc
            per_seed_raw["cell_accuracy_pct"][seed] = float(m_res["cell_accuracy_pct"])
            per_seed_raw["blank_cell_accuracy_pct"][seed] = float(m_res["blank_cell_accuracy_pct"])
            per_seed_raw["avg_constraint_violations"][seed] = float(m_res["avg_constraint_violations"])
            per_seed_raw["high_margin_count"][seed] = float(hi_cnt)
            per_seed_raw["low_margin_count"][seed] = float(lo_cnt)
            per_seed_raw["high_margin_cell_acc_pct"][seed] = (
                float(m_res["high_margin_cell_acc_pct"]) if hi_cnt > 0 else None
            )
            per_seed_raw["low_margin_cell_acc_pct"][seed] = (
                float(m_res["low_margin_cell_acc_pct"]) if lo_cnt > 0 else None
            )
            per_seed_raw["mean_margin"][seed] = float(m_res["mean_margin"])
            per_seed_raw["solve_time_sec"][seed] = solve_t

        out_m: Dict[str, Any] = {
            "is_deterministic": False,
            "num_seeds": len(seeds),
        }
        for k, s_map in per_seed_raw.items():
            out_m[k] = _agg_seed_metric(s_map)
        return out_m

    for ds_key in new_ds_keys:
        inputs_2d = csp_npz[f"{ds_key}_inputs"].astype(np.int64)
        targets_2d = csp_npz[f"{ds_key}_targets"].astype(np.int64)
        m_boards = int(len(inputs_2d))
        methods_dict: Dict[str, Any] = {}

        # 2a. TinyMDM 3 chiến lược từ T05
        mdm_ds = mdm_data["datasets"][ds_key]
        for strat, canon_k in [("random", "mdm_random"), ("top_prob", "mdm_top_prob"), ("margin", "mdm_margin")]:
            methods_dict[canon_k] = _eval_deep_method(ds_key, canon_k, mdm_ds[strat], inputs_2d, targets_2d)

        # 2b. TinyARM + 2 chiến lược đối chiếu từ T06
        arm_ds = arm_data["datasets"][ds_key]
        methods_dict["tiny_arm"] = _eval_deep_method(ds_key, "tiny_arm", arm_ds["tiny_arm"], inputs_2d, targets_2d)
        for c_key in ("mdm_margin_gumbel_0.5", "mdm_entropy"):
            if c_key in arm_ds and isinstance(arm_ds[c_key], dict) and len(arm_ds[c_key]) > 0:
                methods_dict[c_key] = _eval_deep_method(ds_key, c_key, arm_ds[c_key], inputs_2d, targets_2d)

        # 2c. 3 thuật toán CSP từ T07
        solve_times_vec = csp_npz[f"{ds_key}_solve_times"]
        csp_ds_hists = csp_hist_data["datasets"][ds_key]
        for idx_c, csp_m in enumerate(["backtracking", "mrv", "ac3"]):
            canon_csp = f"csp_{csp_m}"
            preds_2d = csp_npz[f"{ds_key}_preds_{csp_m}"].astype(np.int64)
            hists = csp_ds_hists[csp_m]["histories"]
            t_per_board = float(solve_times_vec[idx_c])

            m_res = evaluate_predictions(
                preds_2d=preds_2d,
                targets_2d=targets_2d,
                histories=hists,
                n_size=9,
                box_r=3,
                box_c=3,
                threshold_high=thr_high,
                threshold_low=thr_low,
                inputs_2d=inputs_2d,
            )
            b_acc = float(m_res["board_accuracy_pct"])
            v_acc = float(m_res["valid_solution_rate_pct"])
            valid_eq_board_diffs.append((ds_key, canon_csp, "det", abs(v_acc - b_acc)))

            methods_dict[canon_csp] = {
                "is_deterministic": True,
                "num_seeds": 1,
                "board_accuracy_pct": _det_metric(b_acc),
                "valid_solution_rate_pct": _det_metric(v_acc),
                "cell_accuracy_pct": _det_metric(float(m_res["cell_accuracy_pct"])),
                "blank_cell_accuracy_pct": _det_metric(float(m_res["blank_cell_accuracy_pct"])),
                "avg_constraint_violations": _det_metric(float(m_res["avg_constraint_violations"])),
                "high_margin_cell_acc_pct": _det_metric(None),
                "low_margin_cell_acc_pct": _det_metric(None),
                "high_margin_count": _det_metric(None),
                "low_margin_count": _det_metric(None),
                "mean_margin": _det_metric(None),
                "solve_time_sec": _det_metric(t_per_board),
            }

        datasets_out[ds_key] = {
            "dataset_id": ds_key,
            "display_name": DATASET_DISPLAY_META[ds_key]["display_name"],
            "short_label": DATASET_DISPLAY_META[ds_key]["short_label"],
            "regime": DATASET_DISPLAY_META[ds_key]["regime"],
            "num_samples": m_boards,
            "methods": methods_dict,
        }
        print(f"      [OK] Đã chấm xong 9 phương pháp cho `{ds_key}` (M={m_boards}).", flush=True)

    # 3. Ghép 2 tập Radcliffe cũ (chỉ đọc từ `results/final_metrics_9x9.json`)
    print("\n[3/5] Đang trích xuất số liệu chuẩn Radcliffe Standard & Hard từ `final_metrics_9x9.json`...", flush=True)
    rad_method_map = [
        ("arm", "tiny_arm", True),
        ("mdm_random", "mdm_random", True),
        ("mdm_top_prob", "mdm_top_prob", True),
        ("mdm_margin", "mdm_margin", True),
        ("backtracking", "csp_backtracking", False),
        ("mrv", "csp_mrv", False),
        ("ac3", "csp_ac3", False),
    ]
    for rad_src_key, canon_ds_key in [("standard", "radcliffe_standard"), ("hard", "radcliffe_hard")]:
        src_split = rad_metrics_raw[rad_src_key]
        m_dict: Dict[str, Any] = {}
        for old_k, new_k, is_deep in rad_method_map:
            if old_k in src_split:
                m_dict[new_k] = _extract_radcliffe_method_metrics(src_split[old_k], is_deep=is_deep)
        n_samp = int(round(float(src_split["mrv"].get("num_samples", 500))))
        datasets_out[canon_ds_key] = {
            "dataset_id": canon_ds_key,
            "display_name": DATASET_DISPLAY_META[canon_ds_key]["display_name"],
            "short_label": DATASET_DISPLAY_META[canon_ds_key]["short_label"],
            "regime": DATASET_DISPLAY_META[canon_ds_key]["regime"],
            "num_samples": n_samp,
            "methods": m_dict,
        }

    # Sắp xếp dict `datasets` đúng thứ tự trục độ khó tăng dần
    ordered_datasets: Dict[str, Any] = {k: datasets_out[k] for k in DATASET_ORDER_5}

    # 4. Chạy 6 tiêu chí kiểm định hợp lý tự động (Sanity & Acceptance Checks)
    print("\n[4/5] Chạy 6 tiêu chí kiểm định hợp lý tự động...", flush=True)
    check_items: List[Dict[str, Any]] = []

    # Check 1: csp_mrv == 100.00% Board Acc & 0.00 violations trên cả 5 bộ
    mrv_bad = []
    for ds_key in DATASET_ORDER_5:
        mrv_m = ordered_datasets[ds_key]["methods"]["csp_mrv"]
        b = mrv_m["board_accuracy_pct"]["mean"]
        v = mrv_m["avg_constraint_violations"]["mean"]
        if abs(b - 100.0) > 1e-6 or abs(v) > 1e-6:
            mrv_bad.append(f"{ds_key}(acc={b:.2f}%,viol={v:.2f})")
    check_items.append({
        "id": "check_1_csp_mrv_100pct_all_5_datasets",
        "name": "CSP MRV+FC đạt 100.00% Board Acc & 0.00 vi phạm trên cả 5 bộ",
        "status": "PASS" if not mrv_bad else "WARNING",
        "detail": "5/5 bộ đạt 100.00% & 0.00 vi phạm" if not mrv_bad else f"Lệch tại: {', '.join(mrv_bad)}",
    })

    # Check 2: valid_solution_rate_pct == board_accuracy_pct trên 3 bộ mới (100% đơn nghiệm)
    bad_v_eq_b = [x for x in valid_eq_board_diffs if x[3] >= 1e-6]
    max_diff_vb = max((x[3] for x in valid_eq_board_diffs), default=0.0)
    check_items.append({
        "id": "check_2_valid_eq_board_on_3_new_datasets",
        "name": "Trên 3 bộ mới (100% đơn nghiệm), Valid Sol Rate == Board Acc (sai số < 1e-6)",
        "status": "PASS" if not bad_v_eq_b else "WARNING",
        "detail": (
            f"Khớp 100% trên tất cả {len(valid_eq_board_diffs)} lượt chấm (max_diff={max_diff_vb:.2e})"
            if not bad_v_eq_b
            else f"Có {len(bad_v_eq_b)} lượt lệch (ví dụ: {bad_v_eq_b[:3]})"
        ),
    })

    # Check 3: mdm_margin dẫn đầu / vượt trội so với mdm_random và tiny_arm trên cả 5 bộ
    c3_details = []
    c3_ok = True
    for ds_key in DATASET_ORDER_5:
        ms = ordered_datasets[ds_key]["methods"]
        mg = ms["mdm_margin"]["board_accuracy_pct"]["mean"]
        rd = ms["mdm_random"]["board_accuracy_pct"]["mean"]
        ar = ms["tiny_arm"]["board_accuracy_pct"]["mean"]
        if mg + 1e-6 < rd or mg + 1e-6 < ar:
            c3_ok = False
        c3_details.append(f"{ds_key}: M={mg:.2f}% vs R={rd:.2f}%, ARM={ar:.2f}%")
    check_items.append({
        "id": "check_3_mdm_margin_beats_random_and_arm_all_5_datasets",
        "name": "MDM Margin vượt trội / dẫn đầu so với MDM Random và TinyARM trên cả 5 bộ",
        "status": "PASS" if c3_ok else "WARNING",
        "detail": "; ".join(c3_details),
    })

    # Check 4: Hiệu ứng nhiễu Gumbel 0.5 vs 0.0 trên 3 bộ mới
    c4_parts = []
    c4_any_drop = False
    c4_all_le = True
    for ds_key in new_ds_keys:
        ms = ordered_datasets[ds_key]["methods"]
        if "mdm_margin_gumbel_0.5" in ms:
            g0 = ms["mdm_margin"]["board_accuracy_pct"]["mean"]
            g5 = ms["mdm_margin_gumbel_0.5"]["board_accuracy_pct"]["mean"]
            delta = g5 - g0
            if delta < -1e-6:
                c4_any_drop = True
            if g5 > g0 + 1e-6:
                c4_all_le = False
            c4_parts.append(f"{ds_key}: g=0.0 ({g0:.2f}%) → g=0.5 ({g5:.2f}%, Δ={delta:+.2f}%)")
    check_items.append({
        "id": "check_4_gumbel_05_degradation_vs_gumbel_00",
        "name": "Hiệu ứng nhiễu Gumbel (g=0.5 vs g=0.0) trên 3 bộ mới",
        "status": "PASS" if (c4_all_le and c4_any_drop) else "WARNING",
        "detail": "; ".join(c4_parts) if c4_parts else "Không có dữ liệu mdm_margin_gumbel_0.5",
    })

    # Check 5: Hiệu chuẩn độ tự tin High Margin (>=0.5) > Low Margin (<0.2) khi có cả 2 nhóm
    cal_tested = 0
    cal_failed = []
    for ds_key in new_ds_keys:
        for m_key, _, m_group in METHOD_ORDER_9:
            if m_group == "csp_core":
                continue
            m_obj = ordered_datasets[ds_key]["methods"].get(m_key)
            if not m_obj:
                continue
            hi_v = m_obj["high_margin_cell_acc_pct"]["mean"]
            lo_v = m_obj["low_margin_cell_acc_pct"]["mean"]
            if hi_v is not None and lo_v is not None:
                cal_tested += 1
                if hi_v <= lo_v:
                    cal_failed.append(f"{ds_key}/{m_key}(H={hi_v:.2f}<=L={lo_v:.2f})")
    check_items.append({
        "id": "check_5_margin_calibration_high_gt_low",
        "name": "Hiệu chuẩn độ tự tin: High Margin (>=0.5) Acc > Low Margin (<0.2) Acc",
        "status": "PASS" if (cal_tested > 0 and not cal_failed) else "WARNING",
        "detail": (
            f"Đúng trên {cal_tested}/{cal_tested} cặp (dataset, model) có đủ cả 2 nhóm High & Low Margin"
            if not cal_failed
            else f"Có {len(cal_failed)}/{cal_tested} cặp không thỏa: {', '.join(cal_failed)}"
        ),
    })

    # Check 6: Khớp 100% mốc Radcliffe Standard (96.27 ± 0.47%) & Hard (45.67 ± 0.25%) với final_metrics_9x9.json
    std_m = ordered_datasets["radcliffe_standard"]["methods"]["mdm_margin"]["board_accuracy_pct"]
    hard_m = ordered_datasets["radcliffe_hard"]["methods"]["mdm_margin"]["board_accuracy_pct"]
    ref_std_m = float(rad_metrics_raw["standard"]["mdm_margin"]["board_accuracy_pct"]["mean"])
    ref_std_s = float(rad_metrics_raw["standard"]["mdm_margin"]["board_accuracy_pct"]["std"])
    ref_hard_m = float(rad_metrics_raw["hard"]["mdm_margin"]["board_accuracy_pct"]["mean"])
    ref_hard_s = float(rad_metrics_raw["hard"]["mdm_margin"]["board_accuracy_pct"]["std"])
    c6_ok = (
        abs(std_m["mean"] - ref_std_m) < 1e-12
        and abs(std_m["std"] - ref_std_s) < 1e-12
        and abs(hard_m["mean"] - ref_hard_m) < 1e-12
        and abs(hard_m["std"] - ref_hard_s) < 1e-12
        and f"{std_m['mean']:.2f} ± {std_m['std']:.2f}" == "96.27 ± 0.47"
        and f"{hard_m['mean']:.2f} ± {hard_m['std']:.2f}" == "45.67 ± 0.25"
    )
    check_items.append({
        "id": "check_6_radcliffe_reference_exact_match",
        "name": "Khớp 100% mốc Radcliffe Standard (96.27 ± 0.47%) & Hard (45.67 ± 0.25%)",
        "status": "PASS" if c6_ok else "WARNING",
        "detail": (
            f"Std={std_m['mean']:.2f} ± {std_m['std']:.2f}% | "
            f"Hard={hard_m['mean']:.2f} ± {hard_m['std']:.2f}% (trích nguyên bản từ {rad_json_path})"
        ),
    })

    all_checks_pass = all(c["status"] == "PASS" for c in check_items)

    # 5. Đóng gói JSON chuẩn (strict no NaN/Inf) & xuất Markdown 4 bảng
    payload: Dict[str, Any] = _sanitize_json_obj({
        "metadata": {
            "protocol_version": cfg.get("protocol_version", "v1.0-zero-shot-cross-dataset"),
            "stage": "metrics",
            "updated_at_utc": utc_now_iso(),
            "seeds": seeds,
            "std_ddof": 0,
            "margin_thresholds": {"high": thr_high, "low": thr_low},
            "metrics_out_path": args.metrics_out.replace("\\", "/"),
            "summary_md_path": args.summary_md.replace("\\", "/"),
            "sources": {
                "t05_mdm_pkl": mdm_pkl_path.replace("\\", "/"),
                "t06_arm_contrast_pkl": arm_pkl_path.replace("\\", "/"),
                "t07_csp_npz": csp_npz_path.replace("\\", "/"),
                "t07_csp_histories_pkl": csp_pkl_path.replace("\\", "/"),
                "radcliffe_readonly_json": rad_json_path.replace("\\", "/"),
            },
            "hardware_notes": {
                "t05_mdm_device": mdm_data.get("metadata", {}).get("device", "Unknown"),
                "t06_arm_contrast_device": arm_data.get("metadata", {}).get("device", "Unknown"),
                "t07_csp_device": "Local CPU (Deterministic Python CSP Solver)",
                "radcliffe_legacy_note": "Colab GPU (Radcliffe 9x9 baseline run; timestamps/hardware kept separate, not merged)",
            },
        },
        "dataset_order": DATASET_ORDER_5,
        "method_order": [m[0] for m in METHOD_ORDER_9],
        "datasets": ordered_datasets,
        "sanity_checks": {
            "all_passed": all_checks_pass,
            "items": check_items,
        },
    })

    os.makedirs(os.path.dirname(os.path.abspath(args.metrics_out)), exist_ok=True)
    tmp_json = args.metrics_out + ".tmp"
    with open(tmp_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    os.replace(tmp_json, args.metrics_out)

    full_md, table1_md, table4_md = _render_t08_summary_markdown(payload)
    os.makedirs(os.path.dirname(os.path.abspath(args.summary_md)), exist_ok=True)
    tmp_md = args.summary_md + ".tmp"
    with open(tmp_md, "w", encoding="utf-8", newline="\n") as f:
        f.write(full_md)
    os.replace(tmp_md, args.summary_md)

    print(f"\n[5/5] [OK] Đã xuất JSON chuẩn (strict no NaN/Inf): {args.metrics_out} ({os.path.getsize(args.metrics_out):,} bytes)")
    print(f"      [OK] Đã xuất Báo cáo 4 bảng Markdown       : {args.summary_md} ({os.path.getsize(args.summary_md):,} bytes)")
    print("\n" + "=" * 102)
    print(table1_md)
    print("\n" + "=" * 102)
    print(table4_md)
    print("=" * 102)
    return payload


# ===========================================================================
# ===========================================================================
# 6. Giai đoạn `plot` (Task T09) — Vẽ Biểu đồ `fig5_cross_dataset` Chuẩn 300 DPI
# ===========================================================================

FIG5_METHODS_7: List[Tuple[str, str, str, bool]] = [
    # (method_key_in_t08_json, display_label, hex_color_from_fig1_fig4, is_csp)
    ("tiny_arm", "TinyARM (L2R)", "#9b59b6", False),
    ("mdm_random", "TinyMDM — Random", "#e74c3c", False),
    ("mdm_top_prob", "TinyMDM — Top Prob", "#f39c12", False),
    ("mdm_margin", "TinyMDM — Margin", "#27ae60", False),
    ("csp_backtracking", "CSP — Backtracking", "#7f8c8d", True),
    ("csp_mrv", "CSP — MRV + FC", "#2980b9", True),
    ("csp_ac3", "CSP — AC-3", "#16a085", True),
]

FIG5_XLABEL_TEMPLATES: Dict[str, Tuple[str, str]] = {
    "kaggle": ("Kaggle 1M", "Zero-Shot"),
    "satnet": ("SATNet 9×9", "Zero-Shot"),
    "radcliffe_standard": ("Radcliffe Standard", "In-dist"),
    "radcliffe_hard": ("Radcliffe Hard", "Easy-to-Hard"),
    "extreme": ("Extreme", "Stress Test"),
}


def run_stage_plot(args: argparse.Namespace, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Thực thi hoàn chỉnh Task T09 (`--stage plot`):
    Đọc động số liệu từ `results/cross_dataset_metrics.json` và xuất biểu đồ
    `results/fig5_cross_dataset.png` (300 DPI) + `results/fig5_cross_dataset.pdf`.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics_path = args.metrics_in
    if not os.path.isfile(metrics_path):
        raise FileNotFoundError(
            f"LỖI: Không tìm thấy tệp JSON tổng hợp của T08 tại `{metrics_path}`! "
            "Hãy chạy `python scripts/eval_cross_datasets.py --stage metrics` trước."
        )

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics_data = json.load(f)

    ds_order: List[str] = list(metrics_data.get("dataset_order", DATASET_ORDER_5))
    datasets = metrics_data["datasets"]
    meta = metrics_data.get("metadata", {})
    seeds = meta.get("seeds", [42, 123, 999])
    dpi = int(args.dpi)

    print("\n" + "=" * 96)
    print(f"TASK T09 — STAGE: PLOT (XUẤT BIỂU ĐỒ `fig5_cross_dataset` CHUẨN {dpi} DPI)")
    print("=" * 96)
    print(f"[1/3] Đã nạp số liệu động từ: {metrics_path}", flush=True)

    # Cấu hình Matplotlib hỗ trợ Unicode chuẩn học thuật
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "hatch.linewidth": 0.6,
    })

    n_groups = len(ds_order)
    n_methods = len(FIG5_METHODS_7)
    group_spacing = 1.18
    bar_width = 0.118
    group_centers = np.arange(n_groups, dtype=np.float64) * group_spacing

    fig, ax = plt.subplots(figsize=(15.4, 6.9), facecolor="white")
    ax.set_facecolor("white")

    plotted_values: Dict[str, Dict[str, Tuple[float, float]]] = {}

    for m_idx, (m_key, m_label, color_hex, is_csp) in enumerate(FIG5_METHODS_7):
        offset = (m_idx - (n_methods - 1) / 2.0) * bar_width
        x_pos = group_centers + offset

        means: List[float] = []
        stds: List[float] = []
        for ds_key in ds_order:
            m_entry = datasets[ds_key]["methods"][m_key]
            b_obj = m_entry["board_accuracy_pct"]
            mean_val = float(b_obj["mean"])
            std_val = float(b_obj.get("std") or 0.0)
            means.append(mean_val)
            stds.append(0.0 if is_csp else std_val)
            plotted_values.setdefault(ds_key, {})[m_key] = (mean_val, std_val)

        is_ours = m_key == "mdm_margin"
        edge_col = "#0e4d29" if is_ours else ("#2c3e50" if is_csp else "#2c3e50")
        lw = 1.55 if is_ours else (0.75 if is_csp else 0.7)
        hatch_pat = "//" if is_csp else None
        alpha_val = 0.98 if is_ours else (0.86 if is_csp else 0.92)
        z_ord = 4 if is_ours else 3

        bars = ax.bar(
            x_pos,
            means,
            width=bar_width * 0.92,
            color=color_hex,
            edgecolor=edge_col,
            linewidth=lw,
            hatch=hatch_pat,
            alpha=alpha_val,
            label=m_label,
            zorder=z_ord,
        )

        # Chỉ vẽ thanh sai số ± std cho các mô hình học sâu (không vẽ error bar rỗng cho CSP)
        if not is_csp:
            ax.errorbar(
                x_pos,
                means,
                yerr=stds,
                fmt="none",
                ecolor="#1f2937",
                elinewidth=1.05,
                capsize=2.5,
                capthick=1.0,
                zorder=5,
            )

        # Nhãn giá trị xoay dọc 90° trên đầu từng cột — đảm bảo Zero Overlap 100%
        for bar, mean_v, std_v in zip(bars, means, stds):
            y_text = mean_v + (std_v if not is_csp else 0.0) + 1.6
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_text,
                f"{mean_v:.1f}",
                rotation=90,
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if is_ours else "normal",
                color="#0e4d29" if is_ours else "#1f2937",
                zorder=6,
            )

    # Kẻ vách phân tách mờ giữa 5 nhóm bộ dữ liệu
    for g_idx in range(n_groups - 1):
        mid_x = (group_centers[g_idx] + group_centers[g_idx + 1]) / 2.0
        ax.axvline(mid_x, color="#cbd5e1", linestyle="--", linewidth=1.0, alpha=0.85, zorder=1)

    # Nhãn trục hoành động đọc trực tiếp `num_samples` từ JSON
    x_labels = []
    m_summary_parts = []
    for ds_key in ds_order:
        m_cnt = int(datasets[ds_key]["num_samples"])
        title_ds, tag_ds = FIG5_XLABEL_TEMPLATES.get(ds_key, (datasets[ds_key]["display_name"], ""))
        x_labels.append(f"{title_ds}\n(M={m_cnt}, {tag_ds})")
        m_summary_parts.append(f"{title_ds} M={m_cnt}")

    ax.set_xticks(group_centers)
    ax.set_xticklabels(x_labels, fontsize=10.2, fontweight="bold", color="#111827")
    ax.tick_params(axis="x", pad=6)

    # Trục tung cố định [0, 20, 40, 60, 80, 100] và ylim(0, 117)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=10.0, color="#1f2937")
    ax.set_ylim(0, 117.5)
    ax.set_xlim(group_centers[0] - 0.56, group_centers[-1] + 0.56)
    ax.set_ylabel("Exact Board Accuracy (%)", fontsize=11.5, fontweight="bold", color="#111827", labelpad=8)

    # Lưới ngang mờ & tắt khung trên/phải
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#64748b", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")

    # Legend ngang gọn gàng phía trên khung đồ thị (2 hàng cân đối, không che cột)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=4,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=9.3,
        columnspacing=1.4,
        handlelength=1.8,
        handletextpad=0.6,
    )

    # Tiêu đề chính sắc nét phía trên Legend
    fig.suptitle(
        "Figure 5: Zero-Shot Cross-Dataset Generalization Across 5 Sudoku 9×9 Benchmarks (Easy → Extreme)",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=0.995,
    )

    # Dòng ghi chú kỹ thuật dưới chân biểu đồ
    footer_note = (
        f"Zero-Shot Protocol (no retraining): TinyMDM (mdm_9x9_best.pt, 4.76M params; gumbel_scale=0.0, steps=50, multinomial) "
        f"& TinyARM (arm_9x9_best.pt, 4.79M; argmax) — mean ± std over 3 seeds {seeds}; hatched bars denote deterministic CSP solvers.\n"
        f"Benchmarks ({', '.join(m_summary_parts)}) | Verified: 0% data leakage vs. Radcliffe Train (100k) & 100% unique solutions."
    )
    fig.text(
        0.5,
        -0.015,
        footer_note,
        ha="center",
        va="top",
        fontsize=8.3,
        color="#475569",
        linespacing=1.45,
    )

    plt.tight_layout(rect=[0.0, 0.03, 1.0, 0.90])

    out_prefix = args.fig_out_prefix
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)
    png_path = f"{out_prefix}.png"
    pdf_path = f"{out_prefix}.pdf"

    print(f"[2/3] Đang xuất biểu đồ 300 DPI tới `{png_path}` & `{pdf_path}`...", flush=True)
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    fig.savefig(pdf_path, dpi=dpi, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)

    png_size = os.path.getsize(png_path)
    pdf_size = os.path.getsize(pdf_path)
    print(f"[3/3] [OK] Đã xuất: {png_path} ({png_size:,} bytes)", flush=True)
    print(f"      [OK] Đã xuất: {pdf_path} ({pdf_size:,} bytes)", flush=True)
    print("=" * 96)

    return {
        "png_path": png_path,
        "pdf_path": pdf_path,
        "plotted_values": plotted_values,
    }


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
        "--radcliffe-metrics-json",
        type=str,
        default="results/final_metrics_9x9.json",
        help="Đường dẫn chỉ-đọc tới kết quả Radcliffe 9x9 chính thức (mặc định: results/final_metrics_9x9.json).",
    )
    parser.add_argument(
        "--metrics-out",
        type=str,
        default="results/cross_dataset_metrics.json",
        help="Đường dẫn xuất file JSON tổng hợp 5 bộ dữ liệu của T08 (mặc định: results/cross_dataset_metrics.json).",
    )
    parser.add_argument(
        "--summary-md",
        type=str,
        default="docs/T08_CROSS_DATASET_SUMMARY.md",
        help="Đường dẫn xuất báo cáo 4 bảng Markdown của T08 (mặc định: docs/T08_CROSS_DATASET_SUMMARY.md).",
    )
    parser.add_argument(
        "--metrics-in",
        type=str,
        default="results/cross_dataset_metrics.json",
        help="Đường dẫn tệp JSON đầu vào cho `--stage plot` (mặc định: results/cross_dataset_metrics.json).",
    )
    parser.add_argument(
        "--fig-out-prefix",
        type=str,
        default="results/fig5_cross_dataset",
        help="Tiền tố đường dẫn xuất biểu đồ PNG & PDF (mặc định: results/fig5_cross_dataset).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Độ phân giải DPI xuất ảnh biểu đồ (mặc định: 300).",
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
        if args.stage == "all" and args.metrics_out != "results/cross_dataset_metrics.json" and args.metrics_in == "results/cross_dataset_metrics.json":
            args.metrics_in = args.metrics_out
        run_stage_plot(args, cfg)


if __name__ == "__main__":
    main()
