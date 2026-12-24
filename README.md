# 🧩 Adaptive Inference in Masked Diffusion Models for 9×9 Sudoku

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DeepShetle/intro-ai-project-group3/blob/main/notebooks/main_demo.ipynb)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Google Drive](https://img.shields.io/badge/Google%20Drive-Shared%20Data%20%26%20Checkpoints-34a853.svg)](https://drive.google.com/drive/folders/1xrC8GDGzeRATEtsyHeIV2H8tv4AtwAyv)

**Đồ án cuối kỳ — Nhập môn Trí tuệ Nhân tạo (Intro to AI) | Nhóm 3 (HUST — SoICT)**

---

## 1. Tổng quan Đề tài

Dự án tái lập, kiểm chứng chuyên sâu và mở rộng các phát hiện cốt lõi từ bài báo ICML 2025:
> **Kim et al. (2025)** — *"Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions"*

Trong bài toán giải câu đố ràng buộc (Constraint Satisfaction Problem — CSP) như **Sudoku 9×9**, mô hình sinh tuần tự từ trái sang phải (**Autoregressive Model — ARM**) gặp nút thắt nghiêm trọng do thứ tự sinh cố định không phù hợp với cấu trúc suy luận ràng buộc (*Error Cascade*). Ngược lại, **Masked Diffusion Model (MDM)** được huấn luyện với phân phối che ngẫu nhiên (*"Train for the Worst"*) nhưng tại thời điểm suy luận có thể chọn thứ tự mở ô thích ứng (*"Plan for the Best"*) dựa trên độ tự tin **Top Probability Margin** ($p_{(1)} - p_{(2)}$), qua đó tự hình thành chiến lược ưu tiên tương đồng với heuristic **Minimum Remaining Values (MRV)** của CSP cổ điển mà **không cần huấn luyện thêm mạng Policy hay RL (*Training-free*)**.

### Vì sao nâng cấp từ Pilot 6×6 lên Sudoku 9×9 Đa bộ dữ liệu (5 Benchmarks)?
Trong giai đoạn Pilot 6×6, bài toán quá dễ dẫn đến **hiệu ứng trần (Ceiling Effect)** khi nhiều chiến lược đều đạt độ chính xác bão hòa. Để kiểm chứng toàn diện sức mạnh của suy luận thích ứng, nhóm nâng cấp hệ thống qua hai cột mốc:
1. **Sudoku 9×9 Radcliffe (In-Distribution & Easy-to-Hard):** Huấn luyện duy nhất trên phân phối chuẩn của **Radcliffe (2020, 3M Sudoku Puzzles)**, đánh giá trên **Standard 9×9 (500 bảng)** và **Hard 9×9 — Easy-to-Hard (500 bảng)**.
2. **Mở rộng Đánh giá Chéo Zero-Shot sang 3 Bộ dữ liệu Độc lập Mới (Tổng 5 tập = 2,170 bảng):** Không huấn luyện lại mô hình (`retrain_allowed = false`), kiểm định **0% rò rỉ dữ liệu** so với `100,000` bảng Train Radcliffe và **100% đơn nghiệm** trên **Kaggle 1M (500 bảng)**, **SATNet 9×9 (500 bảng)** và **Extreme Stress Test (170 bảng siêu khó, trung bình `20.15` ô gợi ý gần ngưỡng 17-clue)**.

---

## 2. Kết quả Thực nghiệm Nổi bật trên Sudoku 9×9 (Radcliffe Standard & Hard)

Toàn bộ số liệu dưới đây được trích xuất trực tiếp từ `results/final_metrics_9x9.json` (tổng hợp `mean ± std` qua **3 random seeds `[42, 123, 999]`** cho các mô hình học sâu tại cấu hình tối ưu `steps = 50`, `gumbel_scale = 0.0`, `sampling_mode = "multinomial"`).

### Bảng đối sánh 7 phương pháp trên Standard 9×9 & Hard 9×9 (Easy-to-Hard)

| Phương pháp | Standard 9×9<br>Board Acc (%) | Standard 9×9<br>Blank Cell Acc (%) | Standard 9×9<br>Vi phạm TB | Hard 9×9<br>Board Acc (%) | Hard 9×9<br>Blank Cell Acc (%) | Hard 9×9<br>Vi phạm TB | Thời gian/bảng<br>(Std / Hard, s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TinyMDM — Top Prob. Margin** | **96.27 ± 0.47** | 98.55 | **0.18** | **45.67 ± 0.25** | 75.76 | 2.33 | 0.0486 / 0.0504 |
| **TinyMDM — Top Probability** | 96.20 ± 0.33 | **98.56** | 0.19 | **47.80 ± 0.65** | **76.90** | **2.26** | 0.0490 / 0.0515 |
| TinyMDM — Random | 4.80 ± 1.57 | 58.91 | 6.22 | 1.87 ± 0.68 | 52.41 | 6.23 | 0.0477 / 0.0541 |
| TinyARM (Left-to-Right) | 0.00 ± 0.00 | 43.41 | 9.09 | 0.00 ± 0.00 | 41.22 | 8.86 | 0.0476 / 0.0462 |
| CSP — MRV + Forward Checking | 100.00 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 | 0.0154 / 0.0289 |
| CSP — Backtracking | 79.00 | 78.85 | 0.00 | 78.20 | 78.01 | 0.00 | 0.2676 / 0.2932 |
| CSP — AC-3 (Không backtrack) | 2.60 | 9.69 | 0.00 | 0.00 | 2.53 | 0.00 | 0.0032 / 0.0027 |

### Ba phát hiện khoa học nền tảng trên Radcliffe 9×9
1. **Suy luận thích ứng tạo bước nhảy vọt về độ chính xác:** Cùng một trọng số `TinyMDM` (~4.76M tham số), chỉ thay đổi thứ tự mở ô từ `Random` sang `Top Prob. Margin` giúp Board Accuracy tăng **+91.47 điểm %** trên Standard (`4.80% → 96.27%`) và **+43.80 điểm %** trên Hard (`1.87% → 45.67%`), vượt xa `TinyARM` (`0.00%`) và `CSP Backtracking` trên Standard (`79.00%`).
2. **Hiệu chuẩn độ tự tin (Margin Calibration):** Các ô được mở ở ngưỡng **High Margin ($\ge 0.5$)** đạt độ chính xác **98.66%**, trong khi các ô **Low Margin ($< 0.2$)** chỉ đạt **28.41%**, khẳng định margin là tín hiệu định lượng tin cậy cho độ chắc chắn suy luận.
3. **Ablation Study (`gumbel_scale` & `steps`):**
   - `gumbel_scale = 0.0` đạt hiệu năng tối ưu (**95.80%** Standard / **47.00%** Hard tại `seed=42`), trong khi tăng nhiễu lên `0.5` làm độ chính xác sụp đổ xuống **12.40%** Standard / **5.40%** Hard.
   - Tăng số bước giải mã `steps` từ `10 → 20 → 50` cải thiện đơn điệu Board Accuracy: **76.60% → 90.40% → 95.80%** (Standard) và **18.20% → 32.20% → 47.00%** (Hard).

### 4 Biểu đồ phân tích Radcliffe 9×9 (300 DPI)
*(Các biểu đồ `fig1`–`fig4` được lưu trên [Google Drive dùng chung](https://drive.google.com/drive/folders/1xrC8GDGzeRATEtsyHeIV2H8tv4AtwAyv) và tự động sinh lại khi chạy `scripts/tv4_eval_and_plot_9x9.py` hoặc hiển thị trực tiếp trong `notebooks/main_demo.ipynb`)*:
- `results/fig1_accuracy_comparison.png` — So sánh độ chính xác 7 phương pháp trên Standard & Hard 9×9.
- `results/fig2_easy_to_hard.png` — Phân tích suy giảm hiệu năng Easy-to-Hard.
- `results/fig3_margin_vs_accuracy.png` — Hiệu chuẩn Margin Confidence vs. Cell Accuracy.
- `results/fig4_ablation_study.png` — Ablation Study theo `gumbel_scale` và `steps`.

---

## 3. Đánh giá Chéo Zero-Shot trên 5 Bộ Dữ liệu Sudoku 9×9 (Mốc Nâng cấp 9.5đ)

Để kiểm chứng khả năng tổng quát hóa ngoài nguồn mà không tinh chỉnh lại mô hình, nhóm khóa cứng giao thức `v1.0-zero-shot-cross-dataset` (`configs/zero_shot_eval_config.json`):
- **100% Zero-Shot trên 3 tập độc lập ngoài nguồn** (`Kaggle 1M`, `SATNet 9×9`, `Extreme`), đặt đối sánh cùng **2 tập Radcliffe cùng nguồn** (`Radcliffe Standard` nội miền và `Radcliffe Hard` *Easy-to-Hard*).
- **Trọng số & tham số khóa cứng:** `mdm_9x9_best.pt` (`4,764,938` tham số / `4.76M`, Epoch 76) & `arm_9x9_best.pt` (`4,785,674` tham số / `4.79M`, Epoch 26); `steps = 50`, `gumbel_scale = 0.0`, `sampling_mode = "multinomial"` (ARM: `"argmax"`), lặp qua **3 seeds `[42, 123, 999]`** (`mean ± std`).
- **Kiểm định dữ liệu nghiêm ngặt:** **0.00% rò rỉ dữ liệu** (đối chiếu SHA-256 cả đề bài lẫn đáp án với `100,000` bảng Train Radcliffe) và **100.0% đơn nghiệm** trên toàn bộ `2,170` bảng kiểm thử.

### Bảng Master 5 Bộ Dữ liệu — Exact Board Accuracy (%) theo Trục Độ khó Tăng dần
*(Trích xuất tự động 100% từ `results/cross_dataset_metrics.json` — chi tiết xem tại `docs/T08_CROSS_DATASET_SUMMARY.md`)*

| Phương pháp | Kaggle 1M (500)<br>*(Zero-Shot)* | SATNet 9×9 (500)<br>*(Zero-Shot)* | Radcliffe Std (500)<br>*(In-Dist)* | Radcliffe Hard (500)<br>*(Easy-to-Hard)* | Extreme (170)<br>*(Zero-Shot Stress)* |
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

![Cross-Dataset Generalization](results/fig5_cross_dataset.png)

---

## 4. Đối chiếu Mở rộng với 5 Công trình SOTA 2025–2026 (Mốc Nâng cấp 10.0đ)

*(Tổng hợp từ `results/sota_comparison_2025_2026.json`, `docs/T10_SOTA_COMPARISON_2025_2026.md` & phân tích chi tiết tại `docs/T11_SOTA_ANALYSIS_AND_REFERENCES.md` — toàn bộ 5 công trình đã xác minh nguồn gốc `5/5 VERIFIED`)*

| Công trình | Mô hình | Train Policy? | Kết quả Sudoku (Board Acc %) | Vị thế Project Nhóm 3 |
| :--- | :--- | :---: | :--- | :--- |
| **Kim et al. (ICML 2025)** | ARM 42M; MDM 6M | Không (Training-free) | MDM 6M Margin: 89.49% Std / 49.88% Hard; ARM 42M: 9.73% (L2R) | Nhóm 3 (4.76M) vượt **+6.78%** Std, mở rộng 3 bộ Zero-Shot mới |
| **Bertolani et al. (CLiC-it 2026)** | Qwen3-8B (ARM) vs. Dream-7B (DLM) | Không | Qwen3-8B (ARM): 8.0%; Dream-7B (DLM): 75.00% | Nhỏ hơn ~1,471× Dream-7B, vượt **+21.27%** Std (chuyên biệt) |
| **Zhou et al. (arXiv 10/2026 — CORD)** | LLaDA-8B / 1.5-8B, Dream-7B (+0.53M) | Có (+0.53M trainable) | Semi-AR: 0.0–0.4%; Margin: 25.8–31.2%; CORD: 36.1–37.1% | Không cần +0.53M policy; vượt **+59.17%** CORD max (chuyên biệt) |
| **Mohamud et al. (ICLR 2026 W.)** | MDM + Learned Order Policy (<50K) | Có (Train Policy / Joint) | Entropy: 25.48%; Margin: 88.67–91.53%; Policy: 90.82–93.75% | Training-free nhưng vượt **+2.52%** Learned Policy max |
| **Xu et al. (ICML 2026 — SAS)** | MDM 1B + SAS (RL / GRPO) | Có (RL / GRPO Policy) | Best heuristic (1B): 82.0%; SAS RL (1B): 91.8% (97.5% stage-2 FT) | Nhỏ hơn ~210× MDM 1B, không RL, vượt **+4.47%** SAS giai đoạn 1 |
| **Project Nhóm 3 (2026)** | **TinyMDM 4.76M (Pre-LN)** vs. TinyARM 4.79M + 3 CSP | **Không (Training-free)** | **Margin: Std 96.27%; Hard 45.67%; Kaggle/SATNet 100%; Extreme 21.37%** (ARM 0–52%) | **Training-free, 5 bộ (2,170 bảng), 0% leakage, Extreme gấp 54.5× Random** |

> *Ghi chú minh bạch phương pháp luận:* Đối chiếu tập trung vào hiệu quả của cơ chế chọn thứ tự giải mã (*token ordering*) và tính kinh tế *Training-free*; các nghiên cứu khác biệt về quy mô tham số (`4.76M` chuyên biệt vs. `1B–8B` đa dụng), tập kiểm thử (2 tập Radcliffe nội miền/Easy-to-Hard vs. 3 tập *Zero-Shot* ngoài nguồn của Nhóm 3) và phần cứng đo thời gian (`NVIDIA L4 GPU` ở 3 bộ mới giữ tách biệt với `Colab GPU` đợt Radcliffe cũ).

---

## 5. Cấu trúc Repository, Data Contract v2 & Phân công Thành viên

### Sơ đồ thư mục
```text
intro-ai-project-group3/
├── configs/
│   └── zero_shot_eval_config.json            # [GitHub - T01] Khóa cứng siêu tham số & Data Contract v2 Zero-Shot
├── src/                                      # [GitHub] Mã nguồn lõi (One-Member-One-File — Bảo toàn 100%)
│   ├── data_csp.py                           # TV1: Nạp dữ liệu 9×9 & 3 giải thuật CSP (Backtrack, MRV+FC, AC-3)
│   ├── models.py                             # TV2: Kiến trúc Pre-LN TinyMDM & TinyARM, loss, loader checkpoint
│   ├── inference.py                          # TV3: adaptive_decode (random/top_prob/margin), arm_decode, Ablation
│   ├── metrics.py                            # TV4: Chấm điểm 5 thước đo, Calibration, đa seed, vẽ biểu đồ 300 DPI
│   ├── interfaces.py                         # TV5: DummyMDM, mock data & kiểm định Data Contract v2
│   └── visualizer.py                         # TV5: Render HTML/CSS 9×9 & chế độ chiếu song song Side-by-Side
├── scripts/                                  # [GitHub] Scripts thực nghiệm, đánh giá chéo & tổng hợp SOTA
│   ├── tv1_prepare_radcliffe_9x9.py          # TV1: Chuẩn bị dữ liệu Radcliffe 9×9 (Train 100k, Std 500, Hard 500)
│   ├── tv1_run_csp_9x9.py                    # TV1: Chạy 3 baseline CSP trên Radcliffe 9×9
│   ├── tv1_analyze_mrv_vs_margin_9x9.py      # TV1: Phân tích tương quan thứ tự mở ô MRV vs. MDM Margin
│   ├── tv4_eval_and_plot_9x9.py              # TV4: Xuất final_metrics_9x9.json & fig1..fig4 (300 DPI)
│   ├── prepare_cross_datasets.py             # [T02–T04] Tải, chuẩn hóa, lọc 0% rò rỉ & 100% đơn nghiệm 3 tập mới
│   ├── eval_cross_datasets.py                # [T05–T09] Suy luận MDM/ARM/Contrast/CSP, chấm 5 tập & vẽ fig5 (300 DPI)
│   └── build_sota_table.py                   # [T10] Tự động tính delta & sinh bảng đối chiếu 5 bài báo 2025–2026
├── notebooks/
│   └── main_demo.ipynb                       # [GitHub - T12] Demo tương tác 1-Click (Radcliffe + Zero-Shot + SOTA)
├── docs/                                     # [GitHub] Hệ thống tài liệu kỹ thuật & phân tích học thuật T01–T11
│   ├── T01_ZERO_SHOT_PROTOCOL.md             # Quy chuẩn đánh giá Zero-Shot & Pre-Run Checklist
│   ├── T04_CROSS_DATASET_STATS.md            # Thống kê phổ độ khó & kiểm định đơn nghiệm 5 bộ dữ liệu
│   ├── T08_CROSS_DATASET_SUMMARY.md          # Tổng hợp 4 bảng kết quả chi tiết trên 5 bộ dữ liệu
│   ├── T10_SOTA_COMPARISON_2025_2026.md      # Bảng đối chiếu 6 dòng SOTA 2025–2026 & Audit PDF (5/5 VERIFIED)
│   └── T11_SOTA_ANALYSIS_AND_REFERENCES.md   # Phân tích 3 luận điểm khoa học, Q&A phản biện & References
├── results/
│   ├── cross_dataset_metrics.json            # [GitHub - T08] Số liệu chuẩn 5 bộ dữ liệu × 9 phương pháp
│   ├── sota_comparison_2025_2026.json        # [GitHub - T10] Dữ liệu máy đọc SOTA 2025–2026 & computed_deltas
│   ├── fig5_cross_dataset.png                # [GitHub - T09] Biểu đồ tổng quát hóa 5 bộ dữ liệu (300 DPI PNG)
│   ├── fig5_cross_dataset.pdf                # [GitHub - T09] Biểu đồ tổng quát hóa 5 bộ dữ liệu (Vector PDF)
│   └── *.pkl, *.npz, final_metrics_9x9.json  # [Google Drive - gitignored] File dự đoán/lịch sử nặng & fig1..4
├── data/                                     # [Google Drive - gitignored] sudoku_9x9_final.npz & 5 tệp test_*.npz
├── checkpoints/                              # [Google Drive - gitignored] mdm_9x9_best.pt & arm_9x9_best.pt
├── requirements.txt                          # [GitHub] Danh sách thư viện chuẩn Python 3.10+
└── README.md                                 # [GitHub] Tài liệu hướng dẫn tái lập toàn diện dự án
```

### Phân công 5 Thành viên (Quy tắc *One-Member-One-File*)

| Thành viên | Vai trò chính | File sở hữu |
| :---: | :--- | :--- |
| **TV1** | Dữ liệu Sudoku 9×9 (Radcliffe & Cross-Dataset), CSP Baselines (Backtrack/MRV/AC-3) & đối sánh MRV vs. Margin | `src/data_csp.py`, `scripts/tv1_*.py`, `scripts/prepare_cross_datasets.py` |
| **TV2** | Kiến trúc Pre-LN `TinyMDM` (~4.76M) & `TinyARM` (~4.79M), huấn luyện & lưu checkpoint 9×9 | `src/models.py` |
| **TV3** | Suy luận thích ứng `adaptive_decode`, `arm_decode`, thực nghiệm 3 seeds, Contrast & Ablation Study | `src/inference.py`, `scripts/eval_cross_datasets.py` |
| **TV4** | Hệ thống đánh giá 5 thước đo, kiểm định thống kê, xuất JSON tổng hợp & bộ 5 biểu đồ 300 DPI | `src/metrics.py`, `scripts/tv4_eval_and_plot_9x9.py`, `scripts/build_sota_table.py` |
| **TV5** | Tích hợp hệ thống, Data Contract v2, Visualizer 9×9 Side-by-Side, Demo 1-Click & đồng bộ tài liệu | `src/interfaces.py`, `src/visualizer.py`, `notebooks/main_demo.ipynb`, `README.md`, `requirements.txt` |

### Tóm tắt Data Contract v2 (Sudoku 9×9)
- **Biểu diễn bảng:** Mảng 1D `np.int64` độ dài `seq_len = 81` (`0 = [MASK]`, `1..9` là chữ số Sudoku).
- **Tệp dữ liệu `.npz`:** Gồm đúng 2 khóa `quizzes` và `solutions` (`shape = (M, 81)`, `dtype = int64`).
- **Lịch sử giải (`step_history`):** `list[dict]` với đúng **5 khóa bắt buộc** cho mọi thuật toán (MDM, ARM, CSP):
  `step` (`int`, từ 1), `unmasked_indices` (`list[int]`), `values` (`list[int]`), `margins` (`list[float]` — raw margin trước khi cộng nhiễu Gumbel), `board_state` (`np.ndarray` shape `(81,)`).

---

## 6. Hướng dẫn Cài đặt & Tái lập Toàn bộ Thực nghiệm (1-Click Reproducibility)

### Cách A — Chạy Demo 1-Click trên Google Colab (Khuyên dùng)
1. Nhấn vào nút **Open In Colab** ở đầu trang (hoặc mở `notebooks/main_demo.ipynb` trên Colab).
2. Khi chạy **Cell 1**, cấp quyền mount Google Drive (đảm bảo đã thêm shortcut thư mục [Project Intro AI nhóm 3](https://drive.google.com/drive/folders/1xrC8GDGzeRATEtsyHeIV2H8tv4AtwAyv) vào `/content/drive/MyDrive/Project Intro AI nhóm 3`).
3. Chọn **Runtime → Run all** để nạp trọng số thật 9×9, tương tác với 7 phương pháp trên Radcliffe Gold Samples, chạy thử **Demo Zero-Shot trực tiếp trên 3 bộ mới (Kaggle, SATNet, Extreme)**, xem chiếu song song **CSP MRV + FC vs. MDM Margin**, và xem trọn bộ 5 biểu đồ + bảng SOTA 2025–2026.

### Cách B — Tái lập Pipeline CLI Chuẩn (Local & Colab GPU)
```bash
git clone https://github.com/DeepShetle/intro-ai-project-group3.git
cd intro-ai-project-group3
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

#### Danh mục Tài nguyên trên Google Drive Dùng chung (Không đẩy lên GitHub)
Trên Google Colab, thư mục dùng chung nằm tại `/content/drive/MyDrive/Project Intro AI nhóm 3/` (tải về thư mục tương ứng khi chạy local):
- **`checkpoints/` ( hoặc `data/` trên Drive):** `mdm_9x9_best.pt` (~54.6 MB), `arm_9x9_best.pt` (~54.9 MB).
- **`data/`:** `sudoku_9x9_final.npz` (100k Train + 2k Val Radcliffe), `test_9x9_standard.npz` (500), `test_9x9_hard.npz` (500), `test_kaggle_500.npz` (500), `test_satnet_500.npz` (500), `test_extreme.npz` (170).
- **`results/`:** `final_inference_9x9.pkl`, `ablation_9x9.pkl`, `baseline_csp_9x9_results.npz`, `final_metrics_9x9.json`, `gold_demo_samples_9x9.pkl`, `fig1`–`fig4.png/.pdf`, cùng bộ kết quả mở rộng `cross_dataset_mdm_results.pkl`, `cross_dataset_arm_contrast_results.pkl`, `cross_dataset_csp_results.npz`, `cross_dataset_csp_histories.pkl`.

#### 1. Tái lập Thực nghiệm Gốc Radcliffe 9×9
```bash
python scripts/tv1_prepare_radcliffe_9x9.py
python scripts/tv1_run_csp_9x9.py
python -m src.inference --run_final_9x9 --batch_size 128
python -m src.inference --run_ablation_9x9 --batch_size 128
python scripts/tv1_analyze_mrv_vs_margin_9x9.py
python scripts/tv4_eval_and_plot_9x9.py
```

#### 2. Tái lập Trọn gói Mở rộng Zero-Shot 3 Bộ Mới & Đối chiếu SOTA 2025–2026 (T02–T10)
```bash
# Bước 1 (T02–T04): Tải 3 nguồn công khai -> Chuẩn hóa & lọc 0% rò rỉ vs 100k Train Radcliffe -> Kiểm định 100% đơn nghiệm
python scripts/prepare_cross_datasets.py --stage all

# Bước 2 (T05–T09): Suy luận Zero-Shot TinyMDM, TinyARM + Contrast (Gumbel 0.5 & Entropy), 3 CSP, chấm 5 tập & vẽ fig5 (300 DPI)
python scripts/eval_cross_datasets.py --stage all

# Bước 3 (T10): Tự động tính hiệu số delta & xuất bảng đối chiếu 5 bài báo SOTA 2025–2026
python scripts/build_sota_table.py
```

---

## 7. Phân định Phần Kế thừa vs. Phần Nhóm Tự Phát triển

| Thành phần / Module | Phần kế thừa & tham khảo (Nguồn gốc) | Phần Nhóm 3 tự thiết kế & cài đặt |
| :--- | :--- | :--- |
| **Lý thuyết & Chiến lược mở ô** | Ý tưởng *Train for the Worst, Plan for the Best*, công thức Top Probability Margin + Gumbel noise và lịch trình mở ô tuyến tính từ Kim et al. (ICML 2025); đối chiếu cơ chế Entropy & nhiễu Gumbel từ Mohamud et al. (ICLR 2026 W.). | Tự cài đặt hoàn chỉnh `adaptive_decode()` (`multinomial` + Gumbel + ghi log raw margin trước nhiễu), `arm_decode()`, `mdm_entropy_decode()`, thực nghiệm 3 seeds và chứng minh tắt nhiễu `gumbel_scale=0.0` đạt tối ưu trên Pre-LN 9×9 (`src/inference.py`, `scripts/eval_cross_datasets.py`). |
| **Kiến trúc Mô hình** | Ý tưởng Non-causal Transformer Encoder cho Masked Diffusion tham khảo Ye et al. (2024); mô hình ngôn ngữ nhân quả chuẩn PyTorch `nn.TransformerEncoder`. | Tự thiết kế & huấn luyện từ đầu Pre-LN `TinyMDM` (`4,764,938` tham số) và `TinyARM` (`4,785,674` tham số, chuỗi ghép `[quiz, solution]` dài 162), viết `compute_mdm_loss`, `compute_arm_loss` chặn token `[MASK]` và cơ chế nạp checkpoint (`src/models.py`). |
| **Dữ liệu & CSP Baselines** | Dữ liệu công khai từ Radcliffe (2020 — 3M), Park (2018 — Kaggle 1M), Wang et al. (ICML 2019 — SATNet), Norvig & MagicTour (Top95/Hardest/Top1465); thuật toán CSP cổ điển. | Tự xây dựng pipeline kiểm định 0% rò rỉ dữ liệu (SHA-256 trên 100k bảng Train) & bộ đếm bitmask MRV kiểm chứng 100% đơn nghiệm cho cả 5 bộ dữ liệu (`2,170` bảng test), tự cài đặt 3 solver CSP xuất chuẩn `step_history` 5 khóa (`src/data_csp.py`, `scripts/prepare_cross_datasets.py`). |
| **Đánh giá & Đối chiếu SOTA** | Độ đo phân loại tiêu chuẩn, tương quan thứ hạng Spearman $\rho$, Kendall $\tau$ (`scipy.stats`), và số liệu công bố của 5 công trình 2025–2026. | Tự xây dựng khung đánh giá 5 thước đo chuẩn (`src/metrics.py`), pipeline đánh giá chéo 5 tập dữ liệu & tự động tổng hợp bảng SOTA 2025–2026 kèm 5 biểu đồ xuất bản 300 DPI (`scripts/tv4_eval_and_plot_9x9.py`, `scripts/eval_cross_datasets.py`, `scripts/build_sota_table.py`). |
| **Tích hợp, Trực quan hóa & Demo** | Hệ sinh thái `ipywidgets`, `IPython.display`, Google Colab. | Tự định nghĩa Data Contract v2 & `DummyMDM` (`src/interfaces.py`), thiết kế HTML/CSS Visualizer 9×9 tô màu theo margin/vi phạm & chế độ **Side-by-Side** (`src/visualizer.py`), xây dựng notebook Demo 1-Click hỗ trợ cả Radcliffe lẫn 3 tập Zero-Shot (`notebooks/main_demo.ipynb`). |

---

## 8. Tài liệu Tham khảo (References)

1. **Kim, J., Shah, K., Kontonis, V., Kakade, S., & Chen, S. (2025).** *Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions.* Proceedings of the 42nd International Conference on Machine Learning (ICML 2025), PMLR 267 / arXiv:2502.06768. https://arxiv.org/pdf/2502.06768
2. **Bertolani, T., Bucciarelli, D., Zini, L., Cornia, M., & Baraldi, L. (2026).** *Diffusion Language Models: An Experimental Analysis.* Proceedings of the Italian Conference on Computational Linguistics (CLiC-it 2026) / arXiv:2606.19475. https://arxiv.org/pdf/2606.19475
3. **Zhou, C., Jia, Z., Pedram, M., & Datta, G. (2026).** *CORD: Confidence-Anchored Order Residual Decoding for Masked Diffusion Language Models.* arXiv preprint arXiv:2610.39372. https://arxiv.org/pdf/2610.39372
4. **Mohamud, J. H., Hasan, M., Ravanelli, M., & Bengio, Y. (2026).** *Adaptive Order Policies for Masked Diffusion.* ReALM-GEN Workshop at the International Conference on Learning Representations (ICLR 2026) / arXiv:2606.00295 (v3). https://arxiv.org/pdf/2606.00295
5. **Xu, J., Liu, M., Agrawal, A., Chen, Y., & Huang, F. (2026).** *Scheduling Thoughts: Learning the Order of Thought in Diffusion Language Models.* Proceedings of the 43rd International Conference on Machine Learning (ICML 2026), PMLR 306 / arXiv:2606.23567. https://arxiv.org/pdf/2606.23567
6. **Ye, J., Gao, J., Gong, S., Zheng, L., Jiang, X., Li, Z., & Kong, L. (2024).** *Beyond Autoregression: Discrete Diffusion for Complex Reasoning and Planning.* arXiv preprint.
7. **Shah, K., Dikkala, N., Wang, X., & Panigrahi, R. (2024).** *Causal Language Modeling Can Elicit Search and Reasoning Capabilities on Logic Puzzles.* Advances in Neural Information Processing Systems (NeurIPS 2024).
8. **Radcliffe, D. G. (2020).** *3 Million Sudoku Puzzles with Ratings.* Kaggle Dataset.
9. **Park, K. [Bryan Park] (2018).** *1 Million Sudoku Games.* Kaggle Dataset (`bryanpark/sudoku`).
10. **Wang, P.-W., Donti, P. L., Wilder, B., & Kolter, J. Z. (2019).** *SATNet: Bridging Deep Learning and Logical Reasoning using a Differentiable Satisfiability Solver.* Proceedings of the 36th International Conference on Machine Learning (ICML 2019), PMLR 97.
