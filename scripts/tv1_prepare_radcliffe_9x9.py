import os
import argparse
import numpy as np
import pandas as pd


def str_to_arr81(s) -> np.ndarray:
    """Chuyển chuỗi 81 ký tự ('.' hoặc '0' là ô trống) thành mảng 1D int64."""
    return np.fromiter((0 if ch in (".", "0") else int(ch) for ch in str(s).strip()), dtype=np.int64, count=81)


def is_valid_sudoku_9x9(sol_1d: np.ndarray) -> bool:
    """Kiểm tra bảng đáp án 9x9 hợp lệ: chỉ chứa 1..9, không trùng hàng/cột/khối 3x3."""
    if sol_1d.shape != (81,) or sol_1d.min() < 1 or sol_1d.max() > 9:
        return False
    grid = sol_1d.reshape(9, 9)
    full = set(range(1, 10))
    for i in range(9):
        if set(grid[i, :]) != full or set(grid[:, i]) != full:
            return False
    for r in range(0, 9, 3):
        for c in range(0, 9, 3):
            if set(grid[r:r + 3, c:c + 3].ravel()) != full:
                return False
    return True


def has_unique_solution(quiz_1d: np.ndarray) -> bool:
    """Kiểm tra bảng Sudoku 9x9 có đúng 1 nghiệm duy nhất (MRV + bitmask cực nhanh)."""
    board = quiz_1d.tolist()
    row_mask = [0] * 9
    col_mask = [0] * 9
    box_mask = [0] * 9
    empties = []

    for idx, val in enumerate(board):
        r, c = divmod(idx, 9)
        b = (r // 3) * 3 + (c // 3)
        if val != 0:
            bit = 1 << val
            if (row_mask[r] & bit) or (col_mask[c] & bit) or (box_mask[b] & bit):
                return False
            row_mask[r] |= bit
            col_mask[c] |= bit
            box_mask[b] |= bit
        else:
            empties.append(idx)

    solutions_found = 0
    FULL_MASK = 0x3FE  # bits 1..9

    def backtrack() -> bool:
        nonlocal solutions_found
        # Chọn ô trống có ít ứng viên nhất (MRV)
        best_pos = -1
        best_cand = 0
        min_count = 10

        for i, idx in enumerate(empties):
            if board[idx] != 0:
                continue
            r, c = divmod(idx, 9)
            b = (r // 3) * 3 + (c // 3)
            cand = FULL_MASK & ~(row_mask[r] | col_mask[c] | box_mask[b])
            if cand == 0:
                return False
            cnt = cand.bit_count()
            if cnt < min_count:
                min_count = cnt
                best_pos = idx
                best_cand = cand
                if cnt == 1:
                    break

        if best_pos == -1:
            solutions_found += 1
            return solutions_found >= 2  # Dừng sớm ngay khi thấy nghiệm thứ 2

        r, c = divmod(best_pos, 9)
        b = (r // 3) * 3 + (c // 3)
        cand = best_cand
        while cand:
            bit = cand & -cand
            val = bit.bit_length() - 1
            board[best_pos] = val
            row_mask[r] |= bit
            col_mask[c] |= bit
            box_mask[b] |= bit

            if backtrack():
                return True

            board[best_pos] = 0
            row_mask[r] ^= bit
            col_mask[c] ^= bit
            box_mask[b] ^= bit
            cand ^= bit
        return False

    backtrack()
    return solutions_found == 1


def convert_df_to_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    quizzes = np.stack([str_to_arr81(p) for p in df["puzzle"].values])
    solutions = np.stack([str_to_arr81(s) for s in df["solution"].values])
    return quizzes, solutions


def main():
    parser = argparse.ArgumentParser(description="TV1: Lọc & chuẩn hóa Sudoku 9x9 Radcliffe (2020)")
    parser.add_argument("--csv_path", type=str, default="data/sudoku-3m.csv")
    parser.add_argument("--out_dir", type=str, default="data")
    parser.add_argument("--n_train", type=int, default=100_000, help="Số mẫu Train (100k-200k)")
    parser.add_argument("--n_val", type=int, default=2_000, help="Số mẫu Val")
    parser.add_argument("--n_test", type=int, default=500, help="Số mẫu mỗi tập Test (Chuẩn & Khó)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[1/5] Đang đọc dữ liệu từ {args.csv_path} ...")
    df = pd.read_csv(
        args.csv_path,
        usecols=["puzzle", "solution", "difficulty"],
        dtype={"puzzle": str, "solution": str},
    )
    df = df.dropna().drop_duplicates(subset=["puzzle"]).reset_index(drop=True)
    print(f"      Tổng số bảng duy nhất sau lọc: {len(df):,}")

    # Phân tầng độ khó sát bài báo ICML 2025
    # Tập Chuẩn: difficulty <= 0.5 (giải bằng luật logic cơ bản)
    # Tập Khó: difficulty >= 2.0 (cần chiến lược phức tạp / quay lui)
    df_std = df[df["difficulty"] <= 0.5].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    df_hard = df[df["difficulty"] >= 2.0].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    print(f"[2/5] Tập Chuẩn khả dụng: {len(df_std):,} | Tập Khó khả dụng: {len(df_hard):,}")

    # Tách riêng 2 tập Test trước để chống tuyệt đối Data Leakage
    def select_verified_test(pool_df: pd.DataFrame, target_n: int, label: str):
        selected_rows = []
        used_puzzles = set()
        for row in pool_df.itertuples(index=False):
            q = str_to_arr81(row.puzzle)
            s = str_to_arr81(row.solution)
            if not is_valid_sudoku_9x9(s):
                continue
            if not np.all(q[q != 0] == s[q != 0]):
                continue
            if not has_unique_solution(q):
                continue
            selected_rows.append((q, s))
            used_puzzles.add(row.puzzle)
            if len(selected_rows) == target_n:
                break
        assert len(selected_rows) == target_n, f"Không đủ {target_n} bảng hợp lệ cho {label}!"
        qs = np.stack([x[0] for x in selected_rows])
        ss = np.stack([x[1] for x in selected_rows])
        print(f"      -> Đã kiểm định {target_n} bảng {label} (100% hợp lệ & nghiệm duy nhất).")
        return qs, ss, used_puzzles

    print("[3/5] Đang kiểm định nghiệm duy nhất cho 2 tập Test (500 Chuẩn + 500 Khó)...")
    test_std_q, test_std_s, used_std = select_verified_test(df_std, args.n_test, "Test Standard")
    test_hard_q, test_hard_s, used_hard = select_verified_test(df_hard, args.n_test, "Test Hard")

    # Loại bỏ toàn bộ bảng đã đưa vào Test trước khi lấy Train/Val
    used_test_all = used_std | used_hard
    df_train_pool = df_std[~df_std["puzzle"].isin(used_test_all)].reset_index(drop=True)
    assert len(df_train_pool) >= args.n_train + args.n_val, "Không đủ dữ liệu Train/Val!"

    df_val = df_train_pool.iloc[:args.n_val]
    df_train = df_train_pool.iloc[args.n_val:args.n_val + args.n_train]

    print(f"[4/5] Đang chuyển đổi {args.n_train:,} Train và {args.n_val:,} Val sang mảng 1D int64...")
    train_q, train_s = convert_df_to_arrays(df_train)
    val_q, val_s = convert_df_to_arrays(df_val)

    # Kiểm định nhanh 0% trùng lặp & khớp gợi ý trên Train/Val
    train_hashes = set(df_train["puzzle"].values)
    val_hashes = set(df_val["puzzle"].values)
    assert len(train_hashes & val_hashes) == 0, "Lỗi: Train và Val bị trùng!"
    assert len(train_hashes & used_test_all) == 0, "Lỗi: Train và Test bị trùng!"
    assert len(val_hashes & used_test_all) == 0, "Lỗi: Val và Test bị trùng!"
    assert np.all(train_q[train_q != 0] == train_s[train_q != 0]), "Lỗi: Gợi ý Train không khớp đáp án!"
    assert np.all(val_q[val_q != 0] == val_s[val_q != 0]), "Lỗi: Gợi ý Val không khớp đáp án!"

    # Xuất 3 file chuẩn
    print("[5/5] Đang lưu 3 file .npz...")
    np.savez_compressed(
        os.path.join(args.out_dir, "sudoku_9x9_final.npz"),
        train_quizzes=train_q,
        train_solutions=train_s,
        val_quizzes=val_q,
        val_solutions=val_s,
    )
    np.savez_compressed(
        os.path.join(args.out_dir, "test_9x9_standard.npz"),
        quizzes=test_std_q,
        solutions=test_std_s,
    )
    np.savez_compressed(
        os.path.join(args.out_dir, "test_9x9_hard.npz"),
        quizzes=test_hard_q,
        solutions=test_hard_s,
    )
    print("HOÀN TẤT! Đã xuất đủ 3 file chuẩn tại thư mục:", args.out_dir)


if __name__ == "__main__":
    main()