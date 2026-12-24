# T04 — THỐNG KÊ ĐẶC TRƯNG ĐỘ KHÓ & KIỂM ĐỊNH ĐƠN NGHIỆM 5 BỘ DỮ LIỆU SUDOKU 9×9

- **Phiên bản giao thức:** `v1.0-zero-shot-cross-dataset`
- **Thời điểm kiểm định (UTC):** `2026-12-22T17:06:10Z`
- **Random Seed cố định:** `42`
- **Tệp thống kê JSON:** `results/cross_dataset_difficulty_stats.json`

---

## 1. Bảng Đối sánh Độ khó (Sắp xếp theo Độ khó Tăng dần)

| Bộ dữ liệu | Vai trò | Số mẫu ($M$) | Ô trống (`mean ± std`, `[min, max]`) | Ô gợi ý (`mean ± std`, `[min, max]`) | AC-3 Thuần giải kín (%) | Đơn nghiệm (%) | 0% Rò rỉ Train |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kaggle 1M (Park, 2018)** | Mới (Zero-Shot) | 500 | 47.20 ± 0.89 `[45, 50]` | 33.80 ± 0.89 `[31, 36]` | **100.00%** (500/500) | 100.0% | PASS (`true`) |
| **SATNet 9×9 (Wang et al., 2019)** | Mới (Zero-Shot) | 500 | 44.88 ± 1.42 `[41, 49]` | 36.12 ± 1.42 `[32, 40]` | **100.00%** (500/500) | 100.0% | PASS (`true`) |
| **Radcliffe Standard 9×9 (In-Distribution)** | Radcliffe cũ (Read-Only) | 500 | 56.71 ± 1.05 `[54, 60]` | 24.29 ± 1.05 `[21, 27]` | **2.60%** (13/500) | 100.0% | PASS (`true`) |
| **Radcliffe Hard 9×9 (Easy-to-Hard)** | Radcliffe cũ (Read-Only) | 500 | 56.63 ± 1.09 `[54, 60]` | 24.37 ± 1.09 `[21, 27]` | **0.00%** (0/500) | 100.0% | PASS (`true`) |
| **Extreme (Norvig Top95 + Hardest + MagicTour)** | Mới (Zero-Shot) | 170 | 60.85 ± 2.96 `[53, 64]` | 20.15 ± 2.96 `[17, 28]` | **0.00%** (0/170) | 100.0% | PASS (`true`) |

> **Nhận xét phổ độ khó (Difficulty Spectrum):**
> - Tỷ lệ giải kín bằng luật lan truyền cung đơn thuần **AC-3 (không quay lui)** và số lượng ô trống trung bình phác họa rõ thang đo độ khó phân tầng từ các bài toán tuyến tính dễ hơn (`Kaggle 1M`, `SATNet 9×9`) qua miền huấn luyện (`Radcliffe Standard`), tới miền ngoài phân phối (`Radcliffe Hard`) và cực khó (`Extreme — Norvig Top95 / Hardest / MagicTour`, ~61 ô trống/bảng, 0% giải được bằng AC-3).

---

## 2. Kết quả Lọc Đơn nghiệm & Đóng gói 3 Tệp `.npz` Cuối cùng (Data Contract v2)

| Tệp đầu ra (`data/`) | Pool T03 | Hợp lệ Đơn nghiệm | Bị loại (Đa nghiệm / Vô nghiệm / Lệch) | Chốt cuối (`shape`, `dtype`) | Dung lượng (Bytes) | Mã băm `SHA-256` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `data/test_kaggle_500.npz` | 500 | 500 | 0 | `(500, 81)`, `int64` | 49,096 | `1f926252f2b5585f5f4a69494748a72d1935dbdb98b519977568870d3936cc77` |
| `data/test_satnet_500.npz` | 500 | 500 | 0 | `(500, 81)`, `int64` | 49,951 | `e6a116d9597296ca08c2c12a4ae980f99d981e06e95e893e950ca515dcade5e6` |
| `data/test_extreme.npz` | 170 | 170 | 0 | `(170, 81)`, `int64` | 14,858 | `a05bf7eb755a338a4ced87b2ae8b51ee3834faac52815cf6c1b5cdbb06cb5254` |

---

## 3. Cam kết Tuân thủ Data Contract v2 & Anti-Regression
- Cả 3 tệp `.npz` mới chỉ chứa đúng 2 khóa `['quizzes', 'solutions']`, `shape == (M, 81)`, `dtype == np.int64` (`0 = [MASK]`, `1..9 = chữ số Sudoku`).
- **100.0% đơn nghiệm** (`count_sudoku_solutions(quiz, limit=2) == 1`) và nghiệm duy nhất khớp 100% với `solutions`.
- **0.00% rò rỉ dữ liệu** so với `100,000` bảng Train Radcliffe (`sudoku_9x9_final.npz`), không trùng với 2 tập Test Radcliffe cũ và không trùng chéo giữa 3 tập mới.
- Toàn bộ mã nguồn lõi trong `src/` và dữ liệu/kết quả Radcliffe cũ được bảo toàn nguyên vẹn 100%.
