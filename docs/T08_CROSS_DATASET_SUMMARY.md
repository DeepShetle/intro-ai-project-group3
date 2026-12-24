# T08 — TỔNG HỢP ĐÁNH GIÁ ZERO-SHOT ĐA BỘ DỮ LIỆU (5 BỘ SUDOKU 9×9)

- **Phiên bản giao thức:** `v1.0-zero-shot-cross-dataset`
- **Thời điểm tổng hợp (UTC):** `2026-12-23T01:32:24Z`
- **Số seeds học sâu:** `[42, 123, 999]` (tính `mean ± std` với `ddof=0`)
- **Tệp JSON máy đọc (phục vụ T09):** `results/cross_dataset_metrics.json`
- **Ghi chú phần cứng thời gian chạy (minh bạch — không cộng gộp):**
  - T05 TinyMDM (3 bộ mới): `CUDA GPU (NVIDIA L4)`
  - T06 TinyARM & Contrast (3 bộ mới): `CUDA GPU (NVIDIA L4)`
  - T07 CSP Baselines (3 bộ mới): `Local CPU (Deterministic Python CSP Solver)`
  - Radcliffe Standard & Hard (cũ — chỉ đọc từ `final_metrics_9x9.json`): `Colab GPU (Radcliffe 9x9 baseline run; timestamps/hardware kept separate, not merged)`

---

## Bảng 1: Master 5-Dataset Exact Board Accuracy (%) — Trục Độ khó Tăng dần

| Phương pháp | Kaggle (500)<br>*(Zero-Shot)* | SATNet (500)<br>*(Zero-Shot)* | Radcliffe Std (500)<br>*(In-Dist)* | Radcliffe Hard (500)<br>*(Easy-to-Hard)* | Extreme (170)<br>*(Zero-Shot Stress)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TinyMDM — Top Prob. Margin (g=0.0)** | **100.00 ± 0.00** | **100.00 ± 0.00** | **96.27 ± 0.47** | **45.67 ± 0.25** | **21.37 ± 1.69** |
| TinyMDM — Top Probability (g=0.0) | 100.00 ± 0.00 | 100.00 ± 0.00 | 96.20 ± 0.33 | 47.80 ± 0.65 | 20.59 ± 0.48 |
| TinyMDM — Random | 99.13 ± 0.38 | 99.33 ± 0.25 | 4.80 ± 1.57 | 1.87 ± 0.68 | 0.39 ± 0.28 |
| TinyARM (Left-to-Right) | 43.60 ± 0.00 | 52.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| **CSP — MRV + Forward Checking** | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| CSP — Backtracking | 100.00 | 100.00 | 79.00 | 78.20 | 24.71 |
| CSP — AC-3 (No Backtrack) | 100.00 | 100.00 | 2.60 | 0.00 | 0.00 |
| TinyMDM — Margin + Gumbel 0.5 [Contrast] | 99.60 ± 0.16 | 99.80 ± 0.16 | — | — | 0.39 ± 0.28 |
| TinyMDM — Min Shannon Entropy [Contrast] | 100.00 ± 0.00 | 100.00 ± 0.00 | — | — | 20.78 ± 1.54 |

---

## Bảng 2: Chi tiết Đầy đủ 5 Thước đo & Thời gian trên 3 Bộ Dữ liệu Mới

### 2.1. Kaggle 1M ($M = 500$ bảng — Zero-Shot (New))

| Phương pháp | Board Acc (%) | Valid Sol (%) | Cell Acc (%) | Blank Cell Acc (%) | Avg Violations | Time (s/bảng) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TinyMDM — Top Prob. Margin (g=0.0) | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.0319 ± 0.0001 |
| TinyMDM — Top Probability (g=0.0) | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.0320 ± 0.0002 |
| TinyMDM — Random | 99.13 ± 0.38 | 99.13 ± 0.38 | 99.95 ± 0.02 | 99.92 ± 0.03 | 0.04 ± 0.02 | 0.0325 ± 0.0004 |
| TinyARM (Left-to-Right) | 43.60 ± 0.00 | 43.60 ± 0.00 | 91.44 ± 0.00 | 85.31 ± 0.00 | 5.16 ± 0.00 | 0.0273 ± 0.0000 |
| CSP — MRV + Forward Checking | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 0.0036 |
| CSP — Backtracking | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 0.0049 |
| CSP — AC-3 (No Backtrack) | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 0.0028 |
| TinyMDM — Margin + Gumbel 0.5 [Contrast] | 99.60 ± 0.16 | 99.60 ± 0.16 | 99.97 ± 0.01 | 99.95 ± 0.02 | 0.02 ± 0.01 | 0.0397 ± 0.0004 |
| TinyMDM — Min Shannon Entropy [Contrast] | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.0330 ± 0.0001 |

### 2.2. SATNet 9×9 ($M = 500$ bảng — Zero-Shot (New))

| Phương pháp | Board Acc (%) | Valid Sol (%) | Cell Acc (%) | Blank Cell Acc (%) | Avg Violations | Time (s/bảng) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TinyMDM — Top Prob. Margin (g=0.0) | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.0309 ± 0.0001 |
| TinyMDM — Top Probability (g=0.0) | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.0307 ± 0.0001 |
| TinyMDM — Random | 99.33 ± 0.25 | 99.33 ± 0.25 | 99.96 ± 0.01 | 99.94 ± 0.02 | 0.03 ± 0.01 | 0.0310 ± 0.0001 |
| TinyARM (Left-to-Right) | 52.00 ± 0.00 | 52.00 ± 0.00 | 93.78 ± 0.00 | 88.77 ± 0.00 | 3.83 ± 0.00 | 0.0259 ± 0.0000 |
| CSP — MRV + Forward Checking | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 0.0028 |
| CSP — Backtracking | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 0.0037 |
| CSP — AC-3 (No Backtrack) | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 0.0030 |
| TinyMDM — Margin + Gumbel 0.5 [Contrast] | 99.80 ± 0.16 | 99.80 ± 0.16 | 99.99 ± 0.01 | 99.98 ± 0.01 | 0.01 ± 0.01 | 0.0376 ± 0.0001 |
| TinyMDM — Min Shannon Entropy [Contrast] | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 0.00 ± 0.00 | 0.0319 ± 0.0004 |

### 2.3. Extreme ($M = 170$ bảng — Zero-Shot Stress Test (New))

| Phương pháp | Board Acc (%) | Valid Sol (%) | Cell Acc (%) | Blank Cell Acc (%) | Avg Violations | Time (s/bảng) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TinyMDM — Top Prob. Margin (g=0.0) | 21.37 ± 1.69 | 21.37 ± 1.69 | 67.84 ± 0.44 | 57.19 ± 0.58 | 4.09 ± 0.19 | 0.0334 ± 0.0001 |
| TinyMDM — Top Probability (g=0.0) | 20.59 ± 0.48 | 20.59 ± 0.48 | 66.74 ± 0.33 | 55.72 ± 0.44 | 4.13 ± 0.20 | 0.0338 ± 0.0004 |
| TinyMDM — Random | 0.39 ± 0.28 | 0.39 ± 0.28 | 54.95 ± 0.68 | 40.02 ± 0.91 | 7.49 ± 0.29 | 0.0342 ± 0.0002 |
| TinyARM (Left-to-Right) | 0.00 ± 0.00 | 0.00 ± 0.00 | 51.68 ± 0.00 | 35.67 ± 0.00 | 8.39 ± 0.00 | 0.0268 ± 0.0000 |
| CSP — MRV + Forward Checking | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 | 0.1820 |
| CSP — Backtracking | 24.71 | 24.71 | 42.75 | 23.78 | 0.00 | 0.5579 |
| CSP — AC-3 (No Backtrack) | 0.00 | 0.00 | 25.29 | 0.55 | 0.00 | 0.0019 |
| TinyMDM — Margin + Gumbel 0.5 [Contrast] | 0.39 ± 0.28 | 0.39 ± 0.28 | 56.59 ± 0.67 | 42.21 ± 0.89 | 6.20 ± 0.13 | 0.0421 ± 0.0004 |
| TinyMDM — Min Shannon Entropy [Contrast] | 20.78 ± 1.54 | 20.78 ± 1.54 | 67.08 ± 0.82 | 56.17 ± 1.10 | 4.17 ± 0.13 | 0.0352 ± 0.0001 |

---

## Bảng 3: Hiệu chuẩn Độ tự tin Margin (High Margin $\ge 0.5$ vs. Low Margin $< 0.2$) trên 3 Bộ Mới

| Bộ dữ liệu | Mô hình / Chiến lược | High Margin ($\ge 0.5$) Acc (%) *(n TB)* | Low Margin ($< 0.2$) Acc (%) *(n TB)* | Delta (High − Low, %) | Mean Margin |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Kaggle 1M | TinyMDM — Top Prob. Margin (g=0.0) | 100.00 ± 0.00 *(n=23601)* | N/A (n=0) | N/A (n=0) | 1.0000 ± 0.0000 |
| Kaggle 1M | TinyMDM — Top Probability (g=0.0) | 100.00 ± 0.00 *(n=23601)* | N/A (n=0) | N/A (n=0) | 1.0000 ± 0.0000 |
| Kaggle 1M | TinyMDM — Random | 99.95 ± 0.01 *(n=23587)* | 34.49 ± 6.41 *(n=8.0)* | +65.47 | 0.9994 ± 0.0002 |
| Kaggle 1M | TinyARM (Left-to-Right) | 87.98 ± 0.00 *(n=22172)* | 41.41 ± 0.00 *(n=623.0)* | +46.57 | 0.9386 ± 0.0000 |
| Kaggle 1M | TinyMDM — Margin + Gumbel 0.5 [Contrast] | 99.96 ± 0.02 *(n=23596)* | 38.89 ± 28.33 *(n=2.3)* | +61.07 | 0.9998 ± 0.0000 |
| Kaggle 1M | TinyMDM — Min Shannon Entropy [Contrast] | 100.00 ± 0.00 *(n=23601)* | N/A (n=0) | N/A (n=0) | 1.0000 ± 0.0000 |
| SATNet 9×9 | TinyMDM — Top Prob. Margin (g=0.0) | 100.00 ± 0.00 *(n=22439)* | N/A (n=0) | N/A (n=0) | 1.0000 ± 0.0000 |
| SATNet 9×9 | TinyMDM — Top Probability (g=0.0) | 100.00 ± 0.00 *(n=22439)* | N/A (n=0) | N/A (n=0) | 1.0000 ± 0.0000 |
| SATNet 9×9 | TinyMDM — Random | 99.97 ± 0.01 *(n=22424)* | 47.62 ± 3.37 *(n=7.3)* | +52.35 | 0.9994 ± 0.0001 |
| SATNet 9×9 | TinyARM (Left-to-Right) | 91.01 ± 0.00 *(n=21348)* | 39.31 ± 0.00 *(n=496.0)* | +51.69 | 0.9504 ± 0.0000 |
| SATNet 9×9 | TinyMDM — Margin + Gumbel 0.5 [Contrast] | 99.99 ± 0.01 *(n=22436)* | 50.00 ± 0.00 *(n=0.7)* | +49.99 | 0.9999 ± 0.0001 |
| SATNet 9×9 | TinyMDM — Min Shannon Entropy [Contrast] | 100.00 ± 0.00 *(n=22439)* | N/A (n=0) | N/A (n=0) | 1.0000 ± 0.0000 |
| Extreme | TinyMDM — Top Prob. Margin (g=0.0) | 58.11 ± 0.64 *(n=10062)* | 20.93 ± 3.35 *(n=118.0)* | +37.18 | 0.9489 ± 0.0017 |
| Extreme | TinyMDM — Top Probability (g=0.0) | 56.72 ± 0.41 *(n=10016)* | 20.03 ± 2.33 *(n=140.0)* | +36.69 | 0.9448 ± 0.0011 |
| Extreme | TinyMDM — Random | 42.37 ± 0.95 *(n=8564)* | 27.50 ± 1.77 *(n=943.7)* | +14.87 | 0.8395 ± 0.0026 |
| Extreme | TinyARM (Left-to-Right) | 37.55 ± 0.00 *(n=7894)* | 28.91 ± 0.00 *(n=1297.0)* | +8.63 | 0.7795 ± 0.0000 |
| Extreme | TinyMDM — Margin + Gumbel 0.5 [Contrast] | 43.90 ± 0.91 *(n=9076)* | 28.40 ± 0.61 *(n=601.3)* | +15.50 | 0.8791 ± 0.0005 |
| Extreme | TinyMDM — Min Shannon Entropy [Contrast] | 57.39 ± 1.02 *(n=9891)* | 22.32 ± 3.69 *(n=174.3)* | +35.08 | 0.9395 ± 0.0034 |

---

## Bảng 4: Kết quả Kiểm định Hợp lý Tự động (T08 Sanity & Acceptance Checks)

| # | Tiêu chí kiểm định | Trạng thái | Chi tiết đối chứng |
| :---: | :--- | :---: | :--- |
| 1 | CSP MRV+FC đạt 100.00% Board Acc & 0.00 vi phạm trên cả 5 bộ | **`PASS`** | 5/5 bộ đạt 100.00% & 0.00 vi phạm |
| 2 | Trên 3 bộ mới (100% đơn nghiệm), Valid Sol Rate == Board Acc (sai số < 1e-6) | **`PASS`** | Khớp 100% trên tất cả 63 lượt chấm (max_diff=0.00e+00) |
| 3 | MDM Margin vượt trội / dẫn đầu so với MDM Random và TinyARM trên cả 5 bộ | **`PASS`** | kaggle: M=100.00% vs R=99.13%, ARM=43.60%; satnet: M=100.00% vs R=99.33%, ARM=52.00%; radcliffe_standard: M=96.27% vs R=4.80%, ARM=0.00%; radcliffe_hard: M=45.67% vs R=1.87%, ARM=0.00%; extreme: M=21.37% vs R=0.39%, ARM=0.00% |
| 4 | Hiệu ứng nhiễu Gumbel (g=0.5 vs g=0.0) trên 3 bộ mới | **`PASS`** | kaggle: g=0.0 (100.00%) → g=0.5 (99.60%, Δ=-0.40%); satnet: g=0.0 (100.00%) → g=0.5 (99.80%, Δ=-0.20%); extreme: g=0.0 (21.37%) → g=0.5 (0.39%, Δ=-20.98%) |
| 5 | Hiệu chuẩn độ tự tin: High Margin (>=0.5) Acc > Low Margin (<0.2) Acc | **`PASS`** | Đúng trên 12/12 cặp (dataset, model) có đủ cả 2 nhóm High & Low Margin |
| 6 | Khớp 100% mốc Radcliffe Standard (96.27 ± 0.47%) & Hard (45.67 ± 0.25%) | **`PASS`** | Std=96.27 ± 0.47% | Hard=45.67 ± 0.25% (trích nguyên bản từ results/final_metrics_9x9.json) |
