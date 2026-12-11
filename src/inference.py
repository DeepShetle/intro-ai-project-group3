"""
src/inference.py – TV3: Adaptive Decoding Strategies for Masked Diffusion Models
================================================================================
Dựa trên bài báo ICML 2025:
"Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions"

File chịu trách nhiệm:
  1. sample_gumbel: Sinh nhiễu Gumbel chuẩn để tạo tính ngẫu nhiên khám phá.
  2. compute_k_unmask: Lịch trình tính số ô K cần mở khóa mỗi bước (Phụ lục D.1.2).
  3. adaptive_decode: Vòng lặp giải mã thích ứng ngược (reverse sampling) với 3 chiến lược:
     - "random": Mở ngẫu nhiên (Vanilla MDM baseline).
     - "top_prob": Mở theo xác suất lớn nhất (max prob).
     - "margin": Mở theo hiệu số Top-1 trừ Top-2 (Top prob margin + Gumbel noise).
  4. run_inference_on_dataset: Chạy suy luận hàng loạt trên tập test để khớp với TV4.
  5. load_pretrained_mdm: Nạp checkpoint mô hình TinyMDM (hoặc gọi từ src.models).
  6. run_task15_experiment: Thực thi toàn diện Task 15 (xuất kết quả Task 17, Task 20/21).
"""

from __future__ import annotations

import sys
try:
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if sys.stderr and hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import os
import time
import pickle
import argparse
import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, List, Dict, Optional


def sample_gumbel(
    shape: torch.Size | tuple | list,
    device: torch.device | str = "cpu",
    eps: float = 1e-10,
) -> torch.Tensor:
    """Sinh nhiễu phân phối Gumbel chuẩn: -log(-log(U + eps) + eps).

    Parameters
    ----------
    shape : torch.Size | tuple | list
        Kích thước tensor nhiễu cần sinh.
    device : torch.device | str
        Thiết bị ('cpu' hoặc 'cuda').
    eps : float
        Hằng số nhỏ chống tràn số/log(0).

    Returns
    -------
    gumbel_noise : torch.Tensor
        Tensor nhiễu Gumbel cùng shape và device.
    """
    U = torch.rand(shape, device=device)
    return -torch.log(-torch.log(U + eps) + eps)


def compute_k_unmask(
    num_masked: int,
    step_idx: int,
    actual_steps: int,
    schedule: str = "linear",
) -> int:
    """Tính số lượng token K cần mở khóa tại bước hiện tại theo Phụ lục D.1.2.

    Với lịch trình linear:
      remaining_steps = actual_steps - step_idx
      K = max(1, round(num_masked / remaining_steps))
    Đảm bảo mở hết toàn bộ ô còn lại ở bước cuối cùng và không bao giờ vượt quá num_masked.

    Parameters
    ----------
    num_masked : int
        Số ô còn đang bị che [MASK] (giá trị 0) hiện tại.
    step_idx : int
        Chỉ số bước lặp hiện tại (0-indexed: 0, 1, ..., actual_steps - 1).
    actual_steps : int
        Tổng số bước suy luận thực tế.
    schedule : str
        Lịch trình mở ô ('linear').

    Returns
    -------
    k : int
        Số lượng ô cần unmask tại bước này.
    """
    if num_masked <= 0:
        return 0

    remaining_steps = actual_steps - step_idx
    # Bước cuối cùng hoặc chỉ còn 1 bước -> mở hết tất cả các ô còn lại
    if remaining_steps <= 1:
        return int(num_masked)

    if schedule == "linear":
        k = max(1, int(round(num_masked / remaining_steps)))
    else:
        k = max(1, int(round(num_masked / remaining_steps)))

    return int(min(k, num_masked))


@torch.no_grad()
def adaptive_decode(
    model: nn.Module,
    quiz_1d: np.ndarray,
    strategy: str = "margin",
    steps: int = 50,
    gumbel_scale: float = 0.0,
    device: str = "cpu",
    sampling_mode: str = "multinomial",
) -> Tuple[np.ndarray, List[Dict]]:
    """Giải mã thích ứng bảng Sudoku bằng Masked Diffusion Model (MDM).

    Quy trình:
      1. Đặt model ở chế độ eval() và no_grad().
      2. Xác định các ô bị che (0 = [MASK]). Tính số bước thực tế actual_steps.
      3. Lặp qua từng bước:
         - Đưa x_t qua model lấy logits, gán logits[:, 0] = -1e9 để triệt tiêu token [MASK].
         - Ép logits của các chữ số vượt quá n_size (nếu có) về -1e9.
         - Tính xác suất softmax và lấy Top-2 xác suất cao nhất.
         - Tính điểm chọn vị trí (scores) CHỈ trên các ô đang bị che theo strategy:
             + 'random'   : rand()
             + 'top_prob' : top1_prob + gumbel_noise
             + 'margin'   : (top1_prob - top2_prob) + gumbel_noise
         - Chọn K ô có điểm cao nhất, lấy giá trị dự đoán theo sampling_mode
           ('argmax' hoặc 'multinomial') và cập nhật vào x_t.
         - Ghi nhận vào step_history với đúng 5 khóa chuẩn của Data Contract.

    Parameters
    ----------
    model : nn.Module
        Mô hình MDM đã huấn luyện (hoặc DummyMDM để test).
    quiz_1d : np.ndarray, shape (L,), dtype int64
        Bảng đề 1D (0 = [MASK], 1..N = giá trị đã cho).
    strategy : str
        Chiến lược chọn thứ tự mở ô: 'random', 'top_prob', 'margin'.
    steps : int
        Số bước giải mã tối đa (mặc định 50).
    gumbel_scale : float
        Hệ số nhiễu Gumbel (mặc định 0.0 — cấu hình tối ưu trên 9x9; tham chiếu 0.5 theo Phụ lục D.2 của paper).
    device : str
        Thiết bị thực thi ('cpu' hoặc 'cuda').
    sampling_mode : str
        Chế độ lấy mẫu token tại các ô được chọn: 'argmax' hoặc 'multinomial'.

    Returns
    -------
    pred_board_1d : np.ndarray, shape (L,), dtype int64
        Bảng kết quả sau khi giải xong (không còn ô 0).
    step_history : List[Dict]
        Lịch sử từng bước giải. Mỗi phần tử có đúng 5 khóa:
          - 'step'            : int
          - 'unmasked_indices': List[int]
          - 'values'          : List[int]
          - 'margins'         : List[float] (raw margins trước khi cộng Gumbel)
          - 'board_state'     : np.ndarray shape (L,)
    """
    if sampling_mode not in ("argmax", "multinomial"):
        raise ValueError(
            f"sampling_mode không hợp lệ: '{sampling_mode}'. "
            f"Chỉ hỗ trợ 'argmax' hoặc 'multinomial'."
        )

    model.eval()
    model = model.to(device)

    # Khởi tạo tensor trạng thái x_t từ quiz_1d
    x_t = torch.tensor(quiz_1d, dtype=torch.long, device=device).unsqueeze(0)  # shape (1, L)
    initial_masks = int((x_t[0] == 0).sum().item())

    step_history: List[Dict] = []

    # Nếu bảng không có ô nào bị che, trả về ngay
    if initial_masks == 0:
        return quiz_1d.copy().astype(np.int64), step_history

    # Số bước thực tế: tối đa là số ô bị che
    actual_steps = min(steps, initial_masks) if initial_masks > 0 else 1
    n_size = int(np.sqrt(x_t.shape[1]))

    for step_idx in range(actual_steps):
        # 1. Tìm vị trí các ô đang bị che [MASK] (giá trị 0)
        mask_positions = torch.where(x_t[0] == 0)[0]
        num_masked = len(mask_positions)
        if num_masked == 0:
            break

        # 2. Forward pass lấy logits
        logits = model(x_t)  # shape (1, L, vocab_size)
        logits_1d = logits[0].clone()  # shape (L, vocab_size)

        # Ép logits của token [MASK] (id = 0) về cực âm lớn để không bao giờ dự đoán lại [MASK]
        logits_1d[:, 0] = -1e9
        # Nếu model có vocab_size lớn hơn n_size + 1 (ví dụ model vocab=10 cho Sudoku 6x6),
        # ép logits các chữ số vượt quá n_size về -1e9 để đảm bảo miền giá trị hợp lệ 1..N
        if logits_1d.shape[-1] > n_size + 1:
            logits_1d[:, n_size + 1:] = -1e9

        # Tính xác suất phân phối qua softmax
        probs = torch.softmax(logits_1d, dim=-1)  # shape (L, vocab_size)

        # 3. Lấy Top-2 xác suất cao nhất tại mỗi vị trí
        top2_vals, top2_idx = torch.topk(probs, k=2, dim=-1)  # shapes (L, 2)
        top1_prob = top2_vals[:, 0]        # shape (L,)
        top2_prob = top2_vals[:, 1]        # shape (L,)
        pred_tokens = top2_idx[:, 0]       # shape (L,)
        raw_margins = top1_prob - top2_prob  # shape (L,)

        # 4. Tính điểm chọn vị trí (scores) CHỈ trên các ô đang bị che
        if strategy == "random":
            scores = torch.rand(num_masked, device=device)
        elif strategy == "top_prob":
            scores = top1_prob[mask_positions]
            if gumbel_scale > 0:
                scores = scores + gumbel_scale * sample_gumbel(scores.shape, device=device, eps=1e-10)
        elif strategy == "margin":
            scores = raw_margins[mask_positions]
            if gumbel_scale > 0:
                scores = scores + gumbel_scale * sample_gumbel(scores.shape, device=device, eps=1e-10)
        else:
            raise ValueError(
                f"Chiến lược không hợp lệ: '{strategy}'. "
                f"Các chiến lược được hỗ trợ: 'random', 'top_prob', 'margin'."
            )

        # 5. Xác định số lượng ô K cần mở khóa ở bước này
        k = compute_k_unmask(
            num_masked=num_masked,
            step_idx=step_idx,
            actual_steps=actual_steps,
            schedule="linear",
        )
        k = min(k, num_masked)

        # 6. Chọn K vị trí có score cao nhất trong mask_positions
        topk_rel_indices = torch.topk(scores, k=k).indices
        chosen_indices = mask_positions[topk_rel_indices]
        if sampling_mode == "multinomial":
            # Bước b của paper ICML 2025: x_s^i ~ p_theta(x^i | x_t)
            chosen_values = torch.multinomial(probs[chosen_indices], num_samples=1).squeeze(-1)
        else:
            chosen_values = pred_tokens[chosen_indices]
        # Chú ý: lưu raw_margins (trước khi cộng nhiễu Gumbel) theo Hợp đồng Dữ liệu
        chosen_margins = raw_margins[chosen_indices]

        # 7. Cập nhật giá trị dự đoán vào x_t
        x_t[0, chosen_indices] = chosen_values

        # 8. Ghi lại lịch sử bước giải (đúng 5 khóa chuẩn, step bắt đầu từ 1)
        step_history.append({
            "step": int(len(step_history) + 1),
            "unmasked_indices": chosen_indices.cpu().tolist(),
            "values": chosen_values.cpu().tolist(),
            "margins": [round(float(m), 4) for m in chosen_margins.cpu().tolist()],
            "board_state": x_t[0].cpu().numpy().copy().astype(np.int64),
        })

    pred_board_1d = x_t[0].cpu().numpy().astype(np.int64)
    return pred_board_1d, step_history


@torch.no_grad()
def arm_decode(
    model: nn.Module,
    quiz_1d: np.ndarray,
    device: str = "cpu",
    sampling_mode: str = "argmax",
) -> Tuple[np.ndarray, List[Dict]]:
    """Giải mã tuần tự từ trái sang phải cho mô hình Autoregressive (TinyARM).

    Duyệt từng vị trí pos từ 0 -> L-1. Bỏ qua các ô đã có sẵn giá trị (!= 0).
    Với mỗi ô đang bị che (0 = [MASK]), chạy model lấy phân phối xác suất tại pos,
    chọn giá trị theo sampling_mode ('argmax' hoặc 'multinomial') và ghi nhận
    vào step_history theo đúng chuẩn Data Contract 5 khóa.

    Parameters
    ----------
    model : nn.Module
        Mô hình TinyARM (hoặc DummyMDM để test).
    quiz_1d : np.ndarray, shape (L,), dtype int64
        Bảng đề 1D (0 = [MASK], 1..N = giá trị đã cho).
    device : str
        Thiết bị thực thi ('cpu' hoặc 'cuda').
    sampling_mode : str
        Chế độ lấy mẫu: 'argmax' hoặc 'multinomial'.

    Returns
    -------
    pred_board_1d : np.ndarray, shape (L,), dtype int64
        Bảng kết quả sau khi giải xong (không còn ô 0).
    step_history : List[Dict]
        Lịch sử từng bước giải chuẩn 5 khóa.
    """
    if sampling_mode not in ("argmax", "multinomial"):
        raise ValueError(
            f"sampling_mode không hợp lệ: '{sampling_mode}'. "
            f"Chỉ hỗ trợ 'argmax' hoặc 'multinomial'."
        )

    model.eval()
    model = model.to(device)

    x_t = torch.tensor(quiz_1d, dtype=torch.long, device=device).unsqueeze(0)  # shape (1, L)
    seq_len = int(x_t.shape[1])
    n_size = int(np.sqrt(seq_len))
    step_history: List[Dict] = []

    # TinyARM được train trên chuỗi ghép [quiz, solution] độ dài 2 * seq_len
    is_prefix_arm = (
        hasattr(model, "pos_embedding")
        and getattr(model, "pos_embedding").shape[1] >= 2 * seq_len
    )

    if is_prefix_arm:
        seq = x_t.clone()
        board = x_t[0].clone()
        for pos in range(seq_len):
            if board[pos].item() != 0:
                seq = torch.cat([seq, board[pos].view(1, 1)], dim=1)
                continue

            pos_logits = model(seq)[0, -1, :].clone()
            pos_logits[0] = -1e9
            if pos_logits.shape[0] > n_size + 1:
                pos_logits[n_size + 1:] = -1e9

            pos_probs = torch.softmax(pos_logits, dim=-1)
            top2_vals, top2_idx = torch.topk(pos_probs, k=2, dim=-1)
            raw_margin = float((top2_vals[0] - top2_vals[1]).item())

            if sampling_mode == "multinomial":
                val = int(torch.multinomial(pos_probs, num_samples=1).item())
            else:
                val = int(top2_idx[0].item())

            board[pos] = val
            seq = torch.cat([seq, torch.tensor([[val]], dtype=torch.long, device=device)], dim=1)

            step_history.append({
                "step": int(len(step_history) + 1),
                "unmasked_indices": [int(pos)],
                "values": [int(val)],
                "margins": [round(float(raw_margin), 4)],
                "board_state": board.cpu().numpy().copy().astype(np.int64),
            })

        pred_board_1d = board.cpu().numpy().astype(np.int64)
        return pred_board_1d, step_history

    for pos in range(seq_len):
        if x_t[0, pos].item() != 0:
            continue

        logits = model(x_t)[0].clone()  # shape (L, vocab_size)
        logits[:, 0] = -1e9
        if logits.shape[-1] > n_size + 1:
            logits[:, n_size + 1:] = -1e9

        probs = torch.softmax(logits, dim=-1)
        pos_probs = probs[pos]

        top2_vals, top2_idx = torch.topk(pos_probs, k=2, dim=-1)
        raw_margin = float((top2_vals[0] - top2_vals[1]).item())

        if sampling_mode == "multinomial":
            val = int(torch.multinomial(pos_probs, num_samples=1).item())
        else:
            val = int(top2_idx[0].item())

        x_t[0, pos] = val

        step_history.append({
            "step": int(len(step_history) + 1),
            "unmasked_indices": [int(pos)],
            "values": [int(val)],
            "margins": [round(float(raw_margin), 4)],
            "board_state": x_t[0].cpu().numpy().copy().astype(np.int64),
        })

    pred_board_1d = x_t[0].cpu().numpy().astype(np.int64)
    return pred_board_1d, step_history


def run_inference_on_dataset(
    model: nn.Module,
    quizzes_2d: np.ndarray,
    strategy: str = "margin",
    steps: int = 50,
    gumbel_scale: float = 0.0,
    device: str = "cpu",
    sampling_mode: str = "multinomial",
) -> Tuple[np.ndarray, List[List[Dict]]]:
    """Chạy suy luận adaptive decoding trên một tập đề bài Sudoku (Batch/Dataset).

    Hàm phục vụ Ngày 2: Đầu ra khớp trực tiếp với evaluate_predictions(...) của TV4.

    Parameters
    ----------
    model : nn.Module
        Mô hình MDM (hoặc DummyMDM).
    quizzes_2d : np.ndarray, shape (Num_samples, L), dtype int64
        Mảng 2D chứa các bảng đề Sudoku.
    strategy : str
        Chiến lược giải: 'random', 'top_prob', 'margin'.
    steps : int
        Số bước giải mã tối đa.
    gumbel_scale : float
        Hệ số nhiễu Gumbel.
    device : str
        Thiết bị chạy model ('cpu' hoặc 'cuda').

    Returns
    -------
    preds_2d : np.ndarray, shape (Num_samples, L), dtype int64
        Mảng 2D chứa các bảng lời giải dự đoán.
    all_histories : List[List[Dict]]
        Danh sách các step_history tương ứng từng bảng.
    """
    num_samples = len(quizzes_2d)
    preds_list: List[np.ndarray] = []
    all_histories: List[List[Dict]] = []

    for i in range(num_samples):
        quiz_1d = quizzes_2d[i]
        pred_1d, history = adaptive_decode(
            model=model,
            quiz_1d=quiz_1d,
            strategy=strategy,
            steps=steps,
            gumbel_scale=gumbel_scale,
            device=device,
            sampling_mode=sampling_mode,
        )
        preds_list.append(pred_1d)
        all_histories.append(history)

    preds_2d = np.array(preds_list, dtype=np.int64)
    return preds_2d, all_histories


def load_pretrained_mdm(
    ckpt_path: str,
    device: str = "cpu",
    vocab_size: Optional[int] = None,
    seq_len: Optional[int] = None,
) -> nn.Module:
    """Nạp checkpoint mô hình TinyMDM từ file .pt.

    Ưu tiên gọi load_pretrained_mdm từ src.models (nếu có).
    Dự phòng an toàn: Khởi tạo TinyMDM từ src.models, tự xử lý cả 2 định dạng
    checkpoint (chứa 'model_state_dict' hoặc lưu trực tiếp state_dict).

    Parameters
    ----------
    ckpt_path : str
        Đường dẫn tới file checkpoint .pt.
    device : str
        Thiết bị tải model ('cpu' hoặc 'cuda').
    vocab_size : Optional[int]
        Kích thước vocab dự kiến.
    seq_len : Optional[int]
        Độ dài chuỗi L dự kiến.

    Returns
    -------
    model : nn.Module
        Mô hình đã load weights và ở chế độ eval().
    """
    try:
        from src.models import load_pretrained_mdm as _models_load_mdm
        return _models_load_mdm(ckpt_path, device=device, vocab_size=vocab_size, seq_len=seq_len)
    except (ImportError, AttributeError):
        pass

    from src.models import TinyMDM

    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict):
        state_dict = ckpt
    else:
        raise ValueError(f"Không nhận diện được định dạng checkpoint: {type(ckpt)}")

    # Tự động suy luận kích thước từ weights đã lưu
    ckpt_vocab = state_dict.get("token_embedding.weight", None)
    ckpt_pos = state_dict.get("pos_embedding", None)
    actual_vocab = ckpt_vocab.shape[0] if ckpt_vocab is not None else (vocab_size or 10)
    actual_seq = ckpt_pos.shape[1] if ckpt_pos is not None else (seq_len or 81)

    try:
        model = TinyMDM(vocab_size=actual_vocab, seq_len=actual_seq)
        model.load_state_dict(state_dict)
    except Exception:
        model = TinyMDM(vocab_size=vocab_size or 10, seq_len=seq_len or 81)
        model.load_state_dict(state_dict, strict=False)

    model.to(device)
    model.eval()
    return model


def run_task15_experiment(
    shared_dir: str = ".",
    strategies: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    quick_test: bool = False,
    device: str = "cpu",
) -> Tuple[Dict, List[Dict]]:
    """Chạy thực nghiệm Task 15 toàn diện (xuất dữ liệu chuẩn cho Task 17 & Task 21).

    Tuân thủ nghiêm ngặt Data Contract Ngày 3 & 4:
      1. Đọc data/sudoku_pilot.npz, cắt đúng 200 bảng cuối làm test set:
         test_inputs = quizzes[-200:].astype(np.int64)
         test_targets = solutions[-200:].astype(np.int64)
         (Tuyệt đối không shuffle)
      2. Nạp checkpoint checkpoints/mdm_pilot_best.pt (hoặc DummyMDM nếu chưa có file).
      3. Chạy 3 chiến lược ('random', 'top_prob', 'margin') qua 3 seeds ([42, 123, 999]).
      4. Đóng gói mdm_results có đúng 5 khóa chuẩn và lưu vào results/mdm_inference_results.pkl.
      5. Lọc tối đa 5 gold demo samples (ở seed=42) và lưu vào results/gold_demo_samples.pkl.

    Parameters
    ----------
    shared_dir : str
        Thư mục gốc chứa data/, checkpoints/, results/.
    strategies : Optional[List[str]]
        Danh sách chiến lược cần chạy (mặc định ['random', 'top_prob', 'margin']).
    seeds : Optional[List[int]]
        Danh sách random seeds (mặc định [42, 123, 999]).
    quick_test : bool
        Nếu True, chỉ chạy 1 seed (42) trên 20 mẫu để kiểm tra nhanh pipeline.
    device : str
        Thiết bị chạy inference ('cpu' hoặc 'cuda').

    Returns
    -------
    mdm_results : Dict
        Dictionary kết quả thực nghiệm hoàn chỉnh đúng chuẩn Task 17.
    gold_samples : List[Dict]
        Danh sách 3-5 mẫu Gold Demo phục vụ visualizer của TV5.
    """
    print("=" * 70)
    print("BẮT ĐẦU THỰC NGHIỆM TASK 15: ADAPTIVE INFERENCE ON PILOT DATASET")
    print("=" * 70)

    # 1. Tìm và đọc dữ liệu pilot
    npz_candidates = [
        os.path.join(shared_dir, "data", "sudoku_pilot.npz"),
        os.path.join(shared_dir, "sudoku_pilot.npz"),
        os.path.join(".", "data", "sudoku_pilot.npz"),
        os.path.join(".", "sudoku_pilot.npz"),
    ]
    npz_path = None
    for p in npz_candidates:
        if os.path.isfile(p):
            npz_path = p
            break

    if npz_path is not None:
        print(f"[*] Đang tải dữ liệu từ: {npz_path}")
        try:
            from src.data_csp import load_pilot_data
            quizzes, solutions = load_pilot_data(npz_path)
        except Exception:
            data = np.load(npz_path)
            quizzes = data["quizzes"].astype(np.int64)
            solutions = data["solutions"].astype(np.int64)

        # CẮT ĐÚNG 200 BẢNG CUỐI CÙNG (TUYỆT ĐỐI KHÔNG SHUFFLE)
        test_inputs = quizzes[-200:].astype(np.int64)
        test_targets = solutions[-200:].astype(np.int64)
    else:
        print("[!] CẢNH BÁO: Không tìm thấy file sudoku_pilot.npz! Sử dụng mock data để test luồng.")
        from src.interfaces import generate_mock_data
        mock_q, mock_s = generate_mock_data(num_samples=210, n_size=6)
        test_inputs = mock_q[-200:].astype(np.int64)
        test_targets = mock_s[-200:].astype(np.int64)

    seq_len = int(test_inputs.shape[1])
    n_size = int(np.sqrt(seq_len))
    vocab_size = n_size + 1
    print(f"[*] Tập Test: shape={test_inputs.shape}, seq_len={seq_len}, n_size={n_size}x{n_size}")

    if quick_test:
        print("[*] Chế độ QUICK TEST được kích hoạt: chỉ chạy 20 mẫu đầu của Test set.")
        test_inputs = test_inputs[:20]
        test_targets = test_targets[:20]

    # 2. Tìm và nạp checkpoint mô hình
    ckpt_candidates = [
        os.path.join(shared_dir, "checkpoints", "mdm_pilot_best.pt"),
        os.path.join(shared_dir, "mdm_pilot_best.pt"),
        os.path.join(".", "checkpoints", "mdm_pilot_best.pt"),
        os.path.join(".", "mdm_pilot_best.pt"),
    ]
    ckpt_path = None
    for p in ckpt_candidates:
        if os.path.isfile(p):
            ckpt_path = p
            break

    if ckpt_path is not None:
        print(f"[*] Đang nạp checkpoint từ: {ckpt_path}")
        model = load_pretrained_mdm(
            ckpt_path=ckpt_path,
            device=device,
            vocab_size=vocab_size,
            seq_len=seq_len,
        )
    else:
        print("[!] CẢNH BÁO: Không tìm thấy mdm_pilot_best.pt! Dùng DummyMDM để test định dạng.")
        from src.interfaces import DummyMDM
        model = DummyMDM(vocab_size=vocab_size).to(device)
        model.eval()

    # 3. Thiết lập chiến lược và seeds
    strategies = strategies or ["random", "top_prob", "margin"]
    if seeds is None:
        seeds = [42] if quick_test else [42, 123, 999]

    print(f"[*] Danh sách chiến lược: {strategies}")
    print(f"[*] Danh sách seeds: {seeds}")

    mdm_results: Dict = {
        "inputs": test_inputs,
        "targets": test_targets,
        "random": {},
        "top_prob": {},
        "margin": {},
    }

    validation_verified = False

    for strat in strategies:
        print(f"\n>>> BẮT ĐẦU CHIẾN LƯỢC: [{strat.upper()}] <<<")
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available() and device.startswith("cuda"):
                torch.cuda.manual_seed_all(seed)

            t0 = time.time()
            preds_list = []
            histories_list = []

            for i in range(len(test_inputs)):
                p_1d, h_list = adaptive_decode(
                    model=model,
                    quiz_1d=test_inputs[i],
                    strategy=strat,
                    steps=50,
                    gumbel_scale=0.5,
                    device=device,
                )
                preds_list.append(p_1d)
                histories_list.append(h_list)

                # Kiểm tra Data Contract tại mẫu đầu tiên
                if not validation_verified:
                    try:
                        from src.interfaces import validate_step_history
                        is_valid = validate_step_history(h_list, seq_len=seq_len)
                        assert is_valid, "step_history vi phạm Data Contract!"
                    except Exception as e:
                        # Fallback kiểm tra 5 keys
                        if len(h_list) > 0:
                            req_keys = {"step", "unmasked_indices", "values", "margins", "board_state"}
                            assert set(h_list[0].keys()) == req_keys, "Thiếu khóa trong step_history!"
                    validation_verified = True

            solve_time = time.time() - t0
            preds_arr = np.array(preds_list, dtype=np.int64)

            # Tính các chỉ số nhanh
            board_acc = np.mean([np.array_equal(p, t) for p, t in zip(preds_arr, test_targets)]) * 100.0
            cell_acc = np.mean(preds_arr == test_targets) * 100.0

            mdm_results[strat][seed] = {
                "preds": preds_arr,
                "histories": histories_list,
                "solve_time": float(round(solve_time, 4)),
            }

            print(
                f"  - Seed {seed:3d}: Thời gian={solve_time:6.2f}s "
                f"({solve_time / len(test_inputs):.3f}s/mẫu) | "
                f"Board Acc={board_acc:5.2f}% | Cell Acc={cell_acc:5.2f}%"
            )

    # 4. Xuất file 1: results/mdm_inference_results.pkl
    results_dir = os.path.join(shared_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    results_file = os.path.join(results_dir, "mdm_inference_results.pkl")
    with open(results_file, "wb") as f:
        pickle.dump(mdm_results, f)
    print(f"\n[OK] Đã lưu File 1: {results_file}")

    # 5. Lọc và xuất file 2: results/gold_demo_samples.pkl
    gold_samples: List[Dict] = []
    ref_seed = 42 if 42 in seeds else seeds[0]

    if "margin" in mdm_results and "random" in mdm_results:
        m_preds = mdm_results["margin"][ref_seed]["preds"]
        m_hists = mdm_results["margin"][ref_seed]["histories"]
        r_preds = mdm_results["random"][ref_seed]["preds"]
        t_preds = mdm_results["top_prob"][ref_seed]["preds"] if "top_prob" in mdm_results else m_preds

        # Điều kiện nghiêm ngặt: Margin đúng 100% toàn bảng, Random giải sai
        strict_gold_indices = [
            idx for idx in range(len(test_inputs))
            if np.array_equal(m_preds[idx], test_targets[idx])
            and not np.array_equal(r_preds[idx], test_targets[idx])
        ]

        if len(strict_gold_indices) > 0:
            chosen_indices = strict_gold_indices[:5]
            print(f"[*] Tìm thấy {len(strict_gold_indices)} mẫu Gold nghiêm ngặt (Margin 100% đúng, Random sai). Lấy {len(chosen_indices)} mẫu.")
        else:
            # Dự phòng khi model pilot chưa hội tụ hoàn toàn (Board Acc = 0%):
            # Chọn các mẫu mà Margin vượt trội Random nhiều nhất theo Cell Accuracy
            diff_scores = []
            for idx in range(len(test_inputs)):
                m_c = np.mean(m_preds[idx] == test_targets[idx])
                r_c = np.mean(r_preds[idx] == test_targets[idx])
                diff_scores.append((m_c - r_c, m_c, idx))
            diff_scores.sort(key=lambda x: (x[0], x[1]), reverse=True)
            chosen_indices = [x[2] for x in diff_scores[:5]]
            print(f"[*] Model pilot đang trong giai đoạn hội tụ: Lọc 5 mẫu tiêu biểu có độ chính xác Margin vượt trội Random nhất.")

        for idx in chosen_indices:
            gold_samples.append({
                "sample_idx": int(idx),
                "quiz_1d": test_inputs[idx],
                "target_1d": test_targets[idx],
                "margin_pred": m_preds[idx],
                "top_prob_pred": t_preds[idx],
                "random_pred": r_preds[idx],
                "margin_history": m_hists[idx],
            })

    gold_file = os.path.join(results_dir, "gold_demo_samples.pkl")
    with open(gold_file, "wb") as f:
        pickle.dump(gold_samples, f)
    print(f"[OK] Đã lưu File 2: {gold_file} ({len(gold_samples)} mẫu)")

    print("=" * 70)
    print("HOÀN TẤT THỰC NGHIỆM TASK 15!")
    print("=" * 70)

    return mdm_results, gold_samples


@torch.no_grad()
def _batched_adaptive_decode(
    model: nn.Module,
    quizzes_2d: np.ndarray,
    strategy: str = "margin",
    steps: int = 50,
    gumbel_scale: float = 0.0,
    device: str = "cpu",
    sampling_mode: str = "multinomial",
    batch_size: int = 128,
) -> Tuple[np.ndarray, List[List[Dict]]]:
    """Chạy adaptive_decode theo mini-batch để tăng tốc forward pass trên tập lớn."""
    model.eval()
    model = model.to(device)

    total_samples, seq_len = quizzes_2d.shape
    n_size = int(np.sqrt(seq_len))
    all_preds: List[np.ndarray] = []
    all_histories: List[List[Dict]] = []

    for start in range(0, total_samples, batch_size):
        chunk = quizzes_2d[start : start + batch_size]
        bsz = len(chunk)
        x_t = torch.tensor(chunk, dtype=torch.long, device=device)
        initial_masks = (x_t == 0).sum(dim=1).tolist()
        actual_steps_list = [min(steps, m) if m > 0 else 0 for m in initial_masks]
        max_steps = max(actual_steps_list) if bsz > 0 else 0

        chunk_histories: List[List[Dict]] = [[] for _ in range(bsz)]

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
            top1_prob = top2_vals[:, :, 0]
            top2_prob = top2_vals[:, :, 1]
            pred_tokens = top2_idx[:, :, 0]
            raw_margins = top1_prob - top2_prob

            for b in active_indices:
                mask_positions = torch.where(x_t[b] == 0)[0]
                num_masked = len(mask_positions)
                if num_masked == 0:
                    continue

                if strategy == "random":
                    scores = torch.rand(num_masked, device=device)
                elif strategy == "top_prob":
                    scores = top1_prob[b, mask_positions]
                    if gumbel_scale > 0:
                        scores = scores + gumbel_scale * sample_gumbel(scores.shape, device=device, eps=1e-10)
                elif strategy == "margin":
                    scores = raw_margins[b, mask_positions]
                    if gumbel_scale > 0:
                        scores = scores + gumbel_scale * sample_gumbel(scores.shape, device=device, eps=1e-10)
                else:
                    raise ValueError(f"Chiến lược không hợp lệ: '{strategy}'")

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


@torch.no_grad()
def _batched_arm_decode(
    model: nn.Module,
    quizzes_2d: np.ndarray,
    device: str = "cpu",
    sampling_mode: str = "argmax",
    batch_size: int = 128,
) -> Tuple[np.ndarray, List[List[Dict]]]:
    """Chạy arm_decode theo mini-batch cho TinyARM (hỗ trợ prefix [quiz, partial_solution])."""
    model.eval()
    model = model.to(device)

    total_samples, seq_len = quizzes_2d.shape
    n_size = int(np.sqrt(seq_len))
    is_prefix_arm = (
        hasattr(model, "pos_embedding")
        and getattr(model, "pos_embedding").shape[1] >= 2 * seq_len
    )

    if not is_prefix_arm:
        preds_list, hists_list = [], []
        for i in range(total_samples):
            p, h = arm_decode(model, quizzes_2d[i], device=device, sampling_mode=sampling_mode)
            preds_list.append(p)
            hists_list.append(h)
        return np.array(preds_list, dtype=np.int64), hists_list

    all_preds: List[np.ndarray] = []
    all_histories: List[List[Dict]] = []

    for start in range(0, total_samples, batch_size):
        chunk = quizzes_2d[start : start + batch_size]
        bsz = len(chunk)
        board = torch.tensor(chunk, dtype=torch.long, device=device)
        seq = board.clone()
        chunk_histories: List[List[Dict]] = [[] for _ in range(bsz)]

        for pos in range(seq_len):
            needs_pred = (board[:, pos] == 0)
            next_tokens = board[:, pos].clone()

            if needs_pred.any():
                logits = model(seq)[:, -1, :].clone()
                logits[:, 0] = -1e9
                if logits.shape[-1] > n_size + 1:
                    logits[:, n_size + 1 :] = -1e9

                probs = torch.softmax(logits, dim=-1)
                top2_vals, top2_idx = torch.topk(probs, k=2, dim=-1)
                raw_margins = top2_vals[:, 0] - top2_vals[:, 1]

                pred_idxs = torch.where(needs_pred)[0].tolist()
                for b in pred_idxs:
                    if sampling_mode == "multinomial":
                        val = int(torch.multinomial(probs[b], num_samples=1).item())
                    else:
                        val = int(top2_idx[b, 0].item())
                    board[b, pos] = val
                    next_tokens[b] = val
                    chunk_histories[b].append({
                        "step": int(len(chunk_histories[b]) + 1),
                        "unmasked_indices": [int(pos)],
                        "values": [int(val)],
                        "margins": [round(float(raw_margins[b].item()), 4)],
                        "board_state": board[b].cpu().numpy().copy().astype(np.int64),
                    })

            seq = torch.cat([seq, next_tokens.unsqueeze(1)], dim=1)

        all_preds.append(board.cpu().numpy().astype(np.int64))
        all_histories.extend(chunk_histories)
        print(f"    [ARM batch {min(start + batch_size, total_samples)}/{total_samples}]", flush=True)

    preds_2d = np.concatenate(all_preds, axis=0) if all_preds else np.empty((0, seq_len), dtype=np.int64)
    return preds_2d, all_histories


def run_final_9x9_experiment(
    shared_dir: str = ".",
    device: Optional[str] = None,
    batch_size: int = 64,
) -> Dict:
    """Task #11: Chạy suy luận chính thức 9x9 trên 2 tập standard & hard (4 phương pháp x 3 seeds).

    Xuất kết quả chuẩn Data Contract vào `<shared_dir>/results/final_inference_9x9.pkl`.
    """
    from src.models import load_pretrained_mdm, load_pretrained_arm
    from src.interfaces import validate_step_history

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 75)
    print(f"TASK #11: SUY LUẬN CHÍNH THỨC SUDOKU 9x9 (Device: {device}, Batch Size: {batch_size})")
    print("=" * 75)

    # 1. Nạp 2 mô hình 9x9
    mdm_ckpt = os.path.join(shared_dir, "checkpoints", "mdm_9x9_best.pt")
    arm_ckpt = os.path.join(shared_dir, "checkpoints", "arm_9x9_best.pt")
    print(f"[*] Nạp TinyMDM từ: {mdm_ckpt}")
    mdm_model = load_pretrained_mdm(mdm_ckpt, device=device, vocab_size=10, seq_len=81)
    print(f"[*] Nạp TinyARM từ: {arm_ckpt}")
    arm_model = load_pretrained_arm(arm_ckpt, device=device, vocab_size=10, seq_len=81)

    datasets_cfg = {
        "standard": os.path.join(shared_dir, "data", "test_9x9_standard.npz"),
        "hard": os.path.join(shared_dir, "data", "test_9x9_hard.npz"),
    }
    method_configs = [
        ("arm", None),
        ("mdm_random", "random"),
        ("mdm_top_prob", "top_prob"),
        ("mdm_margin", "margin"),
    ]
    seeds = [42, 123, 999]

    final_results: Dict = {}

    for split_name, npz_path in datasets_cfg.items():
        print(f"\n{'#' * 75}")
        print(f"TẬP TEST: {split_name.upper()} ({npz_path})")
        print(f"{'#' * 75}")

        data = np.load(npz_path)
        test_inputs = data["quizzes"].astype(np.int64)
        test_targets = data["solutions"].astype(np.int64)
        n_boards = len(test_inputs)
        print(f"  - Shape inputs: {test_inputs.shape}, targets: {test_targets.shape}")

        split_dict: Dict = {
            "inputs": test_inputs,
            "targets": test_targets,
            "arm": {},
            "mdm_random": {},
            "mdm_top_prob": {},
            "mdm_margin": {},
        }

        for method_key, mdm_strategy in method_configs:
            print(f"\n>>> Phương pháp: [{method_key.upper()}] <<<")
            arm_cached = None
            for seed in seeds:
                torch.manual_seed(seed)
                np.random.seed(seed)
                if torch.cuda.is_available() and str(device).startswith("cuda"):
                    torch.cuda.manual_seed_all(seed)

                if method_key == "arm":
                    if arm_cached is None:
                        t0 = time.time()
                        preds_arr, histories_list = _batched_arm_decode(
                            model=arm_model,
                            quizzes_2d=test_inputs,
                            device=device,
                            sampling_mode="argmax",
                            batch_size=batch_size,
                        )
                        solve_time = time.time() - t0
                        arm_cached = (preds_arr, histories_list, solve_time)
                    else:
                        preds_arr, histories_list, solve_time = arm_cached
                else:
                    t0 = time.time()
                    preds_arr, histories_list = _batched_adaptive_decode(
                        model=mdm_model,
                        quizzes_2d=test_inputs,
                        strategy=mdm_strategy,
                        steps=50,
                        gumbel_scale=0.0,
                        device=device,
                        sampling_mode="multinomial",
                        batch_size=batch_size,
                    )
                    solve_time = time.time() - t0

                # Kiểm tra tính hợp lệ Data Contract trên mẫu đầu tiên + toàn bộ cấu trúc
                assert len(histories_list) == n_boards
                assert validate_step_history(histories_list[0], seq_len=81), (
                    f"step_history mẫu 0 của {split_name}/{method_key}/seed={seed} không hợp lệ!"
                )
                req_keys = {"step", "unmasked_indices", "values", "margins", "board_state"}
                for h_idx, h_item in enumerate(histories_list):
                    assert len(h_item) > 0 and set(h_item[0].keys()) == req_keys, (
                        f"step_history mẫu {h_idx} thiếu khóa chuẩn!"
                    )

                board_acc = np.mean([np.array_equal(p, t) for p, t in zip(preds_arr, test_targets)]) * 100.0
                cell_acc = np.mean(preds_arr == test_targets) * 100.0

                split_dict[method_key][seed] = {
                    "preds": preds_arr,
                    "histories": histories_list,
                    "inputs": test_inputs,
                    "targets": test_targets,
                    "times": [float(solve_time) / n_boards] * n_boards,
                    "solve_time": float(round(solve_time, 4)),
                    "time_sec": float(round(solve_time, 4)),
                }

                print(
                    f"  - Seed {seed:3d}: Time={solve_time:6.2f}s "
                    f"| Board Acc={board_acc:6.2f}% | Cell Acc={cell_acc:6.2f}%"
                )

        final_results[split_name] = split_dict

    results_dir = os.path.join(shared_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "final_inference_9x9.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(final_results, f)

    print("\n" + "=" * 75)
    print(f"[OK] Đã lưu kết quả chính thức 9x9 tại: {out_path}")
    print("=" * 75)
    return final_results


def run_ablation_9x9(
    shared_dir: str = ".",
    device: Optional[str] = None,
    batch_size: int = 128,
    seed: int = 42,
) -> Dict:
    """Task #12: Khảo sát độ nhạy (Ablation Study) cho `gumbel_scale` và `steps` trên 9x9.

    Sử dụng cùng checkpoint `checkpoints/mdm_9x9_best.pt` với chiến lược `margin`
    (`sampling_mode="multinomial"`) trên cả 2 tập `standard` và `hard`:
      - Khảo sát `gumbel_scale` in [0.0, 0.1, 0.2, 0.5] (cố định `steps=50`)
      - Khảo sát `steps` in [10, 20, 50] (cố định `gumbel_scale=0.0`)

    Xuất kết quả chuẩn (kèm danh sách `"runs"` ở cấp ngoài cùng) vào
    `<shared_dir>/results/ablation_9x9.pkl`.
    """
    from src.models import load_pretrained_mdm
    from src.interfaces import validate_step_history

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 75)
    print(f"TASK #12: ABLATION STUDY 9x9 (Device: {device}, Seed: {seed}, Batch: {batch_size})")
    print("=" * 75)

    mdm_ckpt = os.path.join(shared_dir, "checkpoints", "mdm_9x9_best.pt")
    print(f"[*] Nạp TinyMDM từ: {mdm_ckpt}")
    mdm_model = load_pretrained_mdm(mdm_ckpt, device=device, vocab_size=10, seq_len=81)

    datasets_cfg = {
        "standard": os.path.join(shared_dir, "data", "test_9x9_standard.npz"),
        "hard": os.path.join(shared_dir, "data", "test_9x9_hard.npz"),
    }
    gumbel_scales = [0.0, 0.1, 0.2, 0.5]
    step_counts = [10, 20, 50]

    ablation_results: Dict = {}
    runs_list: List[Dict] = []

    for split_name, npz_path in datasets_cfg.items():
        print(f"\n{'#' * 75}")
        print(f"ABLATION TRÊN TẬP: {split_name.upper()} ({npz_path})")
        print(f"{'#' * 75}")

        data = np.load(npz_path)
        test_inputs = data["quizzes"].astype(np.int64)
        test_targets = data["solutions"].astype(np.int64)

        split_res: Dict = {
            "inputs": test_inputs,
            "targets": test_targets,
            "gumbel_scale": {},
            "steps": {},
        }
        method_label = "mdm_margin" if split_name == "standard" else "MDM Margin (Hard)"

        # 1. Khảo sát gumbel_scale (cố định steps=50)
        print("\n>>> 1. Khảo sát gumbel_scale (steps=50, strategy='margin') <<<")
        for gs in gumbel_scales:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available() and str(device).startswith("cuda"):
                torch.cuda.manual_seed_all(seed)

            t0 = time.time()
            preds_arr, histories_list = _batched_adaptive_decode(
                model=mdm_model,
                quizzes_2d=test_inputs,
                strategy="margin",
                steps=50,
                gumbel_scale=gs,
                device=device,
                sampling_mode="multinomial",
                batch_size=batch_size,
            )
            solve_time = time.time() - t0
            assert validate_step_history(histories_list[0], seq_len=81)

            board_acc = float(np.mean([np.array_equal(p, t) for p, t in zip(preds_arr, test_targets)]) * 100.0)
            cell_acc = float(np.mean(preds_arr == test_targets) * 100.0)

            split_res["gumbel_scale"][gs] = {
                "preds": preds_arr,
                "histories": histories_list,
                "solve_time": float(round(solve_time, 4)),
                "board_acc": round(board_acc, 4),
                "cell_acc": round(cell_acc, 4),
            }
            runs_list.append({
                "method": method_label,
                "split": split_name,
                "axis": "gumbel_scale",
                "gumbel_scale": float(gs),
                "steps": 50,
                "sampling_mode": "multinomial",
                "preds": preds_arr,
                "targets": test_targets,
                "inputs": test_inputs,
                "histories": histories_list,
                "solve_time": float(round(solve_time, 4)),
                "time_sec": float(round(solve_time, 4)),
            })
            print(
                f"  - gumbel_scale={gs:4.2f}: Time={solve_time:6.2f}s "
                f"| Board Acc={board_acc:6.2f}% | Cell Acc={cell_acc:6.2f}%"
            )

        # 2. Khảo sát steps (cố định gumbel_scale=0.0)
        print("\n>>> 2. Khảo sát steps (gumbel_scale=0.0, strategy='margin') <<<")
        for st in step_counts:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available() and str(device).startswith("cuda"):
                torch.cuda.manual_seed_all(seed)

            t0 = time.time()
            preds_arr, histories_list = _batched_adaptive_decode(
                model=mdm_model,
                quizzes_2d=test_inputs,
                strategy="margin",
                steps=st,
                gumbel_scale=0.0,
                device=device,
                sampling_mode="multinomial",
                batch_size=batch_size,
            )
            solve_time = time.time() - t0
            assert validate_step_history(histories_list[0], seq_len=81)

            board_acc = float(np.mean([np.array_equal(p, t) for p, t in zip(preds_arr, test_targets)]) * 100.0)
            cell_acc = float(np.mean(preds_arr == test_targets) * 100.0)

            split_res["steps"][st] = {
                "preds": preds_arr,
                "histories": histories_list,
                "solve_time": float(round(solve_time, 4)),
                "board_acc": round(board_acc, 4),
                "cell_acc": round(cell_acc, 4),
            }
            runs_list.append({
                "method": method_label,
                "split": split_name,
                "axis": "steps",
                "gumbel_scale": 0.0,
                "steps": int(st),
                "sampling_mode": "multinomial",
                "preds": preds_arr,
                "targets": test_targets,
                "inputs": test_inputs,
                "histories": histories_list,
                "solve_time": float(round(solve_time, 4)),
                "time_sec": float(round(solve_time, 4)),
            })
            print(
                f"  - steps={st:2d}: Time={solve_time:6.2f}s "
                f"| Board Acc={board_acc:6.2f}% | Cell Acc={cell_acc:6.2f}%"
            )

        ablation_results[split_name] = split_res

    ablation_results["runs"] = runs_list

    results_dir = os.path.join(shared_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "ablation_9x9.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(ablation_results, f)

    print("\n" + "=" * 75)
    print(f"[OK] Đã lưu kết quả Ablation 9x9 tại: {out_path} ({len(runs_list)} runs)")
    print("=" * 75)
    return ablation_results


def extract_gold_demo_samples_9x9(
    shared_dir: str = ".",
    seed: int = 42,
    max_samples: int = 5,
) -> List[Dict]:
    """Task #13 (Phần 1): Lọc tối đa 5 bảng Gold Samples 9x9 từ `final_inference_9x9.pkl`.

    Phân bổ cân bằng: 3 mẫu từ `"standard"` + 2 mẫu từ `"hard"` (chỉ lấy bù nếu
    một tập không đủ ứng viên).

    Ưu tiên theo thứ tự:
      - Hạng 1 (Nghiêm ngặt): MDM Margin đúng 100% AND MDM Random sai AND ARM sai.
      - Hạng 2 (Dự phòng): MDM Margin đúng 100% AND (MDM Random sai OR ARM sai).
      - Hạng 3 (Nếu chưa đủ): Xếp hạng theo độ vượt trội Cell Accuracy của Margin
        so với max(Random, ARM).

    Xuất kết quả vào `<shared_dir>/results/gold_demo_samples_9x9.pkl`.
    """
    results_dir = os.path.join(shared_dir, "results")
    final_pkl = os.path.join(results_dir, "final_inference_9x9.pkl")
    if not os.path.isfile(final_pkl):
        raise FileNotFoundError(
            f"Không tìm thấy {final_pkl}. Hãy chạy Task #11 (--run_final_9x9) trước!"
        )

    print("=" * 75)
    print(f"TASK #13 (PHẦN 1): LỌC {max_samples} GOLD DEMO SAMPLES 9x9 (Seed: {seed})")
    print("=" * 75)

    with open(final_pkl, "rb") as f:
        final_results = pickle.load(f)

    tier1_by_split: Dict[str, List[Dict]] = {"standard": [], "hard": []}
    tier2_by_split: Dict[str, List[Dict]] = {"standard": [], "hard": []}
    tier3_by_split: Dict[str, List[Tuple[float, float, Dict]]] = {"standard": [], "hard": []}

    for split_name in ("standard", "hard"):
        if split_name not in final_results:
            continue
        split_data = final_results[split_name]

        margin_key = "mdm_margin" if "mdm_margin" in split_data else "margin"
        top_key = "mdm_top_prob" if "mdm_top_prob" in split_data else "top_prob"
        rand_key = "mdm_random" if "mdm_random" in split_data else "random"
        arm_key = "arm"

        inputs_2d = split_data.get("inputs", split_data[margin_key][seed]["inputs"])
        targets_2d = split_data.get("targets", split_data[margin_key][seed]["targets"])

        m_preds = split_data[margin_key][seed]["preds"]
        m_hists = split_data[margin_key][seed]["histories"]
        t_preds = split_data[top_key][seed]["preds"]
        t_hists = split_data[top_key][seed]["histories"]
        r_preds = split_data[rand_key][seed]["preds"]
        r_hists = split_data[rand_key][seed]["histories"]
        a_preds = split_data[arm_key][seed]["preds"]
        a_hists = split_data[arm_key][seed]["histories"]

        for idx in range(len(inputs_2d)):
            target = targets_2d[idx]
            m_ok = bool(np.array_equal(m_preds[idx], target))
            r_ok = bool(np.array_equal(r_preds[idx], target))
            a_ok = bool(np.array_equal(a_preds[idx], target))

            entry = {
                "sample_idx": int(idx),
                "test_index": int(idx),
                "split": split_name,
                "quiz_1d": inputs_2d[idx],
                "target_1d": target,
                "margin_pred": m_preds[idx],
                "top_prob_pred": t_preds[idx],
                "random_pred": r_preds[idx],
                "arm_pred": a_preds[idx],
                "margin_history": m_hists[idx],
                "top_prob_history": t_hists[idx],
                "random_history": r_hists[idx],
                "arm_history": a_hists[idx],
            }

            if m_ok and (not r_ok) and (not a_ok):
                tier1_by_split[split_name].append(entry)
            elif m_ok and ((not r_ok) or (not a_ok)):
                tier2_by_split[split_name].append(entry)
            else:
                m_cell = float(np.mean(m_preds[idx] == target))
                r_cell = float(np.mean(r_preds[idx] == target))
                a_cell = float(np.mean(a_preds[idx] == target))
                gap = m_cell - max(r_cell, a_cell)
                tier3_by_split[split_name].append((gap, m_cell, entry))

    # Phân bổ mục tiêu: 3 mẫu standard + 2 mẫu hard (hoặc theo tỷ lệ nếu max_samples != 5)
    target_counts = {"standard": min(3, max_samples), "hard": max(0, max_samples - 3)}
    gold_samples: List[Dict] = []
    chosen_keys = set()

    for sp in ("standard", "hard"):
        need = target_counts[sp]
        pool = tier1_by_split[sp] + tier2_by_split[sp]
        if len(pool) < need:
            t3_sorted = sorted(tier3_by_split[sp], key=lambda x: (x[0], x[1]), reverse=True)
            pool.extend([item[2] for item in t3_sorted])
        for entry in pool[:need]:
            gold_samples.append(entry)
            chosen_keys.add((entry["split"], entry["sample_idx"]))

    # Bù nếu một tập không đủ ứng viên
    if len(gold_samples) < max_samples:
        fallback_pool: List[Dict] = []
        for sp in ("standard", "hard"):
            fallback_pool.extend(tier1_by_split[sp])
        for sp in ("standard", "hard"):
            fallback_pool.extend(tier2_by_split[sp])
        all_t3 = sorted(
            tier3_by_split["standard"] + tier3_by_split["hard"],
            key=lambda x: (x[0], x[1]),
            reverse=True,
        )
        fallback_pool.extend([item[2] for item in all_t3])
        for entry in fallback_pool:
            if len(gold_samples) >= max_samples:
                break
            k = (entry["split"], entry["sample_idx"])
            if k not in chosen_keys:
                gold_samples.append(entry)
                chosen_keys.add(k)

    print(
        f"[*] Thống kê ứng viên Tier1: standard={len(tier1_by_split['standard'])}, "
        f"hard={len(tier1_by_split['hard'])} | Tổng chọn={len(gold_samples)}"
    )
    for item in gold_samples:
        m_c = float(np.mean(item["margin_pred"] == item["target_1d"])) * 100.0
        r_c = float(np.mean(item["random_pred"] == item["target_1d"])) * 100.0
        a_c = float(np.mean(item["arm_pred"] == item["target_1d"])) * 100.0
        print(
            f"  - [{item['split']}] idx={item['sample_idx']:3d} | "
            f"Margin={m_c:5.1f}% | Random={r_c:5.1f}% | ARM={a_c:5.1f}%"
        )

    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "gold_demo_samples_9x9.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(gold_samples, f)

    print(f"[OK] Đã lưu {len(gold_samples)} Gold Demo Samples 9x9 tại: {out_path}")
    print("=" * 75)
    return gold_samples


# ---------------------------------------------------------------------------
# CLI & Unit Test tự động (Kiểm thử Ngày 1-2 & Chạy Task 15 / Task #11 / #12 / #13)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Adaptive Inference for Masked Diffusion Models")
    parser.add_argument("--shared_dir", type=str, default=".", help="Thư mục gốc chứa data/, checkpoints/, results/")
    parser.add_argument("--run_experiment", action="store_true", help="Chạy thực nghiệm Task 15 (Pilot)")
    parser.add_argument("--run_final_9x9", action="store_true", help="Chạy thực nghiệm Task #11 (Final 9x9)")
    parser.add_argument("--run_ablation_9x9", action="store_true", help="Chạy thực nghiệm Task #12 (Ablation 9x9)")
    parser.add_argument("--extract_gold_9x9", action="store_true", help="Chạy Task #13 Phần 1 (Lọc 5 Gold Samples 9x9)")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size cho suy luận 9x9")
    parser.add_argument("--seed", type=int, default=42, help="Random seed cho Ablation / lọc Gold Samples")
    parser.add_argument("--quick_test", action="store_true", help="Chạy nhanh 1 seed (42) trên 20 mẫu")
    parser.add_argument("--unit_test_only", action="store_true", help="Chỉ chạy self-test Ngày 1-2")
    parser.add_argument("--device", type=str, default=None, help="Thiết bị ('cpu' hoặc 'cuda', mặc định tự động)")
    args = parser.parse_args()

    run_device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if args.run_final_9x9:
        run_final_9x9_experiment(
            shared_dir=args.shared_dir,
            device=run_device,
            batch_size=args.batch_size,
        )
    elif args.run_ablation_9x9:
        run_ablation_9x9(
            shared_dir=args.shared_dir,
            device=run_device,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    elif args.extract_gold_9x9:
        extract_gold_demo_samples_9x9(
            shared_dir=args.shared_dir,
            seed=args.seed,
            max_samples=5,
        )
    elif args.run_experiment:
        run_task15_experiment(
            shared_dir=args.shared_dir,
            quick_test=args.quick_test,
            device=run_device,
        )
    else:
        from src.interfaces import (
            DummyMDM,
            generate_mock_data,
            validate_step_history,
        )

        print("=" * 70)
        print("KIỂM THỬ MODULE INFERENCE (TV3) - ADAPTIVE DECODING STRATEGIES")
        print("=" * 70)

        # 1. Sinh dữ liệu kiểm thử
        print("\n[BƯỚC 1] Khởi tạo DummyMDM và Mock Data (9x9, L=81)")
        vocab_size = 10  # 0..9 (0 là MASK, 1..9 là giá trị)
        model = DummyMDM(vocab_size=vocab_size)
        quizzes, solutions = generate_mock_data(num_samples=5, n_size=9)
        sample_quiz = quizzes[0]
        num_masks = int(np.sum(sample_quiz == 0))
        print(f"  - Quiz shape: {sample_quiz.shape}, Số ô MASK ban đầu: {num_masks} / 81")

        # 2. Kiểm thử 3 chiến lược: 'random', 'top_prob', 'margin'
        strategies = ["random", "top_prob", "margin"]
        test_results = {}

        print("\n[BƯỚC 2] Chạy kiểm thử adaptive_decode cho cả 3 chiến lược...")
        for strat in strategies:
            print(f"\n--- Kiểm thử chiến lược: '{strat}' ---")
            pred_board, history = adaptive_decode(
                model=model,
                quiz_1d=sample_quiz,
                strategy=strat,
                steps=50,
                gumbel_scale=0.5,
                device="cpu",
            )

            # Kiểm tra 1: Bảng đầu ra có đúng shape (81,) và không còn ô nào bằng 0
            assert pred_board.shape == (81,), f"Shape sai: {pred_board.shape}"
            assert not np.any(pred_board == 0), f"Chiến lược '{strat}': Vẫn còn ô MASK (0) trong bảng kết quả!"
            print(f"  [OK] Bảng dự đoán hợp lệ (shape: {pred_board.shape}, không còn ô 0).")

            # Kiểm tra 2: step_history có đầy đủ 5 keys chuẩn và thỏa Data Contract
            is_valid = validate_step_history(history, seq_len=81)
            assert is_valid, f"Chiến lược '{strat}': step_history không thỏa mãn Data Contract!"
            print(f"  [OK] step_history hợp lệ với {len(history)} bước giải.")

            # Kiểm tra số lượng unmasked ô khớp tổng số MASK
            total_unmasked = sum(len(step["unmasked_indices"]) for step in history)
            assert total_unmasked == num_masks, (
                f"Tổng số ô unmasked ({total_unmasked}) != số MASK ban đầu ({num_masks})"
            )
            print(f"  [OK] Tổng số ô đã mở: {total_unmasked} khớp chính xác với {num_masks} ô MASK.")

            test_results[strat] = history

        # 3. In ra 2 bước đầu tiên của step_history ở chiến lược 'margin'
        print("\n" + "=" * 70)
        print("[BƯỚC 3] 2 BƯỚC ĐẦU TIÊN CỦA STEP_HISTORY (Chiến lược 'margin'):")
        print("=" * 70)
        margin_history = test_results["margin"]
        for step_info in margin_history[:2]:
            print(f"Bước {step_info['step']}:")
            print(f"  - unmasked_indices : {step_info['unmasked_indices']}")
            print(f"  - values           : {step_info['values']}")
            print(f"  - margins (raw)    : {step_info['margins']}")
            print(f"  - board_state shape: {step_info['board_state'].shape}")
            print(f"  - board_state (sample 18 ô đầu): {step_info['board_state'][:18]}")
            print("-" * 50)

        # 4. Kiểm thử hàm run_inference_on_dataset (Batch test)
        print("\n[BƯỚC 4] Kiểm thử run_inference_on_dataset trên tập batch 5 mẫu...")
        batch_preds, batch_histories = run_inference_on_dataset(
            model=model,
            quizzes_2d=quizzes,
            strategy="margin",
            steps=50,
            gumbel_scale=0.5,
            device="cpu",
        )
        assert batch_preds.shape == (5, 81), f"batch_preds shape sai: {batch_preds.shape}"
        assert len(batch_histories) == 5, f"Số lượng histories sai: {len(batch_histories)}"
        assert not np.any(batch_preds == 0), "Vẫn còn ô 0 trong batch_preds!"
        print(f"  [OK] run_inference_on_dataset thành công: shape={batch_preds.shape}, {len(batch_histories)} histories.")

        # 5. Kiểm thử trường hợp Sudoku 4x4 (L=16)
        print("\n[BƯỚC 5] Kiểm thử bảng Sudoku 4x4 (L=16, vocab_size=5)...")
        model_4x4 = DummyMDM(vocab_size=5)
        q4, _ = generate_mock_data(num_samples=2, n_size=4)
        pred_4x4, hist_4x4 = adaptive_decode(
            model=model_4x4,
            quiz_1d=q4[0],
            strategy="margin",
            steps=20,
            gumbel_scale=0.5,
        )
        assert pred_4x4.shape == (16,), f"Shape 4x4 sai: {pred_4x4.shape}"
        assert not np.any(pred_4x4 == 0), "4x4 vẫn còn ô 0!"
        assert validate_step_history(hist_4x4, seq_len=16), "step_history 4x4 không hợp lệ!"
        print(f"  [OK] Sudoku 4x4 giải mã thành công trong {len(hist_4x4)} bước.")

        # 6. Kiểm thử Task #4 trên lưới 9x9 (seq_len=81, vocab_size=10):
        #    adaptive_decode(..., sampling_mode="multinomial") & arm_decode(...)
        print("\n[BƯỚC 6] Kiểm thử Task #4 (9x9, L=81): multinomial sampling & arm_decode...")
        model_9x9 = DummyMDM(vocab_size=10)
        rng = np.random.default_rng(42)
        quiz_9x9 = rng.integers(1, 10, size=81, dtype=np.int64)
        mask_idx_9x9 = rng.choice(81, size=45, replace=False)
        quiz_9x9[mask_idx_9x9] = 0
        expected_masks_9x9 = int(np.sum(quiz_9x9 == 0))
        print(f"  - Tạo quiz_1d 9x9 giả lập: shape={quiz_9x9.shape}, dtype={quiz_9x9.dtype}, số ô 0={expected_masks_9x9}")

        # 6a. Test adaptive_decode với sampling_mode="multinomial"
        pred_multi, hist_multi = adaptive_decode(
            model=model_9x9,
            quiz_1d=quiz_9x9,
            strategy="margin",
            steps=50,
            gumbel_scale=0.5,
            device="cpu",
            sampling_mode="multinomial",
        )
        assert pred_multi.shape == (81,), f"pred_multi shape sai: {pred_multi.shape}"
        assert pred_multi.dtype == np.int64, f"pred_multi dtype sai: {pred_multi.dtype}"
        assert not np.any(pred_multi == 0), "adaptive_decode(multinomial) vẫn còn ô 0!"
        assert validate_step_history(hist_multi, seq_len=81), "hist_multi không hợp lệ!"
        assert sum(len(s["unmasked_indices"]) for s in hist_multi) == expected_masks_9x9
        print(f"  [OK] adaptive_decode(strategy='margin', sampling_mode='multinomial') PASS ({len(hist_multi)} bước).")

        # 6b. Test arm_decode (argmax & multinomial)
        for arm_mode in ("argmax", "multinomial"):
            pred_arm, hist_arm = arm_decode(
                model=model_9x9,
                quiz_1d=quiz_9x9,
                device="cpu",
                sampling_mode=arm_mode,
            )
            assert pred_arm.shape == (81,), f"pred_arm ({arm_mode}) shape sai: {pred_arm.shape}"
            assert pred_arm.dtype == np.int64, f"pred_arm ({arm_mode}) dtype sai: {pred_arm.dtype}"
            assert not np.any(pred_arm == 0), f"arm_decode({arm_mode}) vẫn còn ô 0!"
            assert validate_step_history(hist_arm, seq_len=81), f"hist_arm ({arm_mode}) không hợp lệ!"
            assert len(hist_arm) == expected_masks_9x9, (
                f"arm_decode phải giải đúng {expected_masks_9x9} bước, nhận {len(hist_arm)}"
            )
            print(f"  [OK] arm_decode(sampling_mode='{arm_mode}') PASS ({len(hist_arm)} bước).")

        print("\n" + "=" * 70)
        print("TẤT CẢ UNIT TESTS CỦA TV3 ĐÃ PASS 100%!")
        print("=" * 70)
