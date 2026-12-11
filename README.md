# 🧩 Adaptive Inference in Masked Diffusion Models for 9×9 Sudoku

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DeepShetle/intro-ai-project-group3/blob/main/notebooks/main_demo.ipynb)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Google Drive](https://img.shields.io/badge/Google%20Drive-Shared%20Data%20%26%20Checkpoints-34a853.svg)](https://drive.google.com/drive/folders/1xrC8GDGzeRATEtsyHeIV2H8tv4AtwAyv)

**Đồ án cuối kỳ — Nhập môn Trí tuệ Nhân tạo (Intro to AI) | Nhóm 3**

---

## 1. Tổng quan Đề tài

Dự án tái lập và mở rộng các phát hiện cốt lõi từ bài báo ICML 2025:
> **Kim et al. (2025)** — *"Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions"*

Trong bài toán giải câu đố ràng buộc (Constraint Satisfaction Problem — CSP) như **Sudoku 9×9**, mô hình sinh tuần tự từ trái sang phải (**Autoregressive Model — ARM**) gặp nút thắt nghiêm trọng do thứ tự sinh cố định không phù hợp với cấu trúc suy luận ràng buộc. Ngược lại, **Masked Diffusion Model (MDM)** được huấn luyện với phân phối che ngẫu nhiên (*"Train for the Worst"*) nhưng tại thời điểm suy luận có thể chọn thứ tự mở ô thích ứng (*"Plan for the Best"*) dựa trên độ tự tin **Top Probability Margin** ($p_{(1)} - p_{(2)}$), qua đó tự hình thành chiến lược ưu tiên tương đồng với heuristic **Minimum Remaining Values (MRV)** của CSP cổ điển.

### Vì sao chuyển từ Pilot 6×6 lên Final Project Sudoku 9×9?
Trong giai đoạn Pilot 6×6, bài toán quá dễ dẫn đến **hiệu ứng trần (Ceiling Effect)** khi nhiều chiến lược đều đạt độ chính xác bão hòa. Để kiểm chứng rõ ràng sức mạnh của suy luận thích ứng và khả năng tổng quát hóa **Easy-to-Hard**, nhóm nâng cấp toàn bộ hệ thống lên **Sudoku 9×9 chuẩn** trích từ tập dữ liệu **Radcliffe (2020, 3M Sudoku Puzzles)**, kiểm định 100% đơn nghiệm và không rò rỉ dữ liệu giữa:
- **Standard 9×9 (500 bảng kiểm thử):** cùng phân phối độ khó với tập huấn luyện.
- **Hard 9×9 — Easy-to-Hard (500 bảng kiểm thử):** các bảng khó hơn ngoài phân phối huấn luyện (nhiều ô trống hơn, đòi hỏi suy luận sâu hơn).

---

## 2. Kết quả Thực nghiệm Nổi bật trên Sudoku 9×9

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

### Ba phát hiện khoa học chính
1. **Suy luận thích ứng tạo bước nhảy vọt về độ chính xác:** Cùng một trọng số `TinyMDM` (~4.76M tham số), chỉ thay đổi thứ tự mở ô từ `Random` sang `Top Prob. Margin` giúp Board Accuracy tăng **+91.47 điểm %** trên Standard (`4.80% → 96.27%`) và **+43.80 điểm %** trên Hard (`1.87% → 45.67%`), vượt xa `TinyARM` (`0.00%`) và `CSP Backtracking` trên Standard (`79.00%`).
2. **Hiệu chuẩn độ tự tin (Margin Calibration):** Các ô được mở ở ngưỡng **High Margin ($\ge 0.5$)** đạt độ chính xác **98.66%**, trong khi các ô **Low Margin ($< 0.2$)** chỉ đạt **28.41%**, khẳng định margin là tín hiệu định lượng tin cậy cho độ chắc chắn suy luận.
3. **Ablation Study (`gumbel_scale` & `steps`):**
   - `gumbel_scale = 0.0` đạt hiệu năng tối ưu (**95.80%** Standard / **47.00%** Hard), trong khi tăng nhiễu lên `0.5` làm độ chính xác sụp đổ xuống **12.40%** Standard / **5.40%** Hard.
   - Tăng số bước giải mã `steps` từ `10 → 20 → 50` cải thiện đơn điệu Board Accuracy: **76.60% → 90.40% → 95.80%** (Standard) và **18.20% → 32.20% → 47.00%** (Hard).

### 4 Biểu đồ phân tích 300 DPI
*(Do thư mục `results/` được khai báo trong `.gitignore` để giữ repo nhẹ, các tệp ảnh 300 DPI được lưu trên [Google Drive dùng chung](https://drive.google.com/drive/folders/1xrC8GDGzeRATEtsyHeIV2H8tv4AtwAyv) và tự động sinh lại khi chạy script của TV4 hoặc hiển thị trực tiếp trong Cell 6 của `notebooks/main_demo.ipynb`)*:
- `results/fig1_accuracy_comparison.png` — So sánh độ chính xác 7 phương pháp trên Standard & Hard 9×9.
- `results/fig2_easy_to_hard.png` — Phân tích suy giảm hiệu năng Easy-to-Hard.
- `results/fig3_margin_vs_accuracy.png` — Hiệu chuẩn Margin Confidence vs. Cell Accuracy.
- `results/fig4_ablation_study.png` — Ablation Study theo `gumbel_scale`, `steps` và `sampling_mode`.

---

## 3. Cấu trúc Repository, Data Contract v2 & Phân công Thành viên

### Sơ đồ thư mục
```text
intro-ai-project-group3/
├── src/                          # [GitHub] Mã nguồn lõi (One-Member-One-File)
│   ├── data_csp.py               # TV1: Nạp dữ liệu 9×9 & 3 giải thuật CSP (Backtrack, MRV+FC, AC-3)
│   ├── models.py                 # TV2: Kiến trúc Pre-LN TinyMDM & TinyARM, loss, loader checkpoint
│   ├── inference.py              # TV3: adaptive_decode (random/top_prob/margin), arm_decode, Ablation
│   ├── metrics.py                # TV4: Chấm điểm 5 thước đo, Calibration, đa seed, vẽ biểu đồ 300 DPI
│   ├── interfaces.py             # TV5: DummyMDM, mock data & kiểm định Data Contract v2
│   └── visualizer.py             # TV5: Render HTML/CSS 9×9 & chế độ chiếu song song Side-by-Side
├── scripts/                      # [GitHub] Scripts thực nghiệm & kiểm định 9×9
│   ├── tv1_prepare_radcliffe_9x9.py
│   ├── tv1_run_csp_9x9.py
│   ├── tv1_analyze_mrv_vs_margin_9x9.py
│   └── tv4_eval_and_plot_9x9.py
├── notebooks/                    # [GitHub] Demo tương tác 1-Click (Colab & Local)
│   └── main_demo.ipynb
├── docs/                         # [GitHub] Tài liệu báo cáo kỹ thuật
├── data/                         # [Google Drive - gitignored] Dữ liệu .npz (train/val/test_9x9_*.npz)
├── checkpoints/                  # [Google Drive - gitignored] Trọng số mdm_9x9_best.pt & arm_9x9_best.pt
├── results/                      # [Google Drive - gitignored] *.pkl, final_metrics_9x9.json, fig1..4.png
├── requirements.txt              # [GitHub] Danh sách thư viện chuẩn Python 3.10+
└── README.md                     # [GitHub] Tài liệu hướng dẫn tái lập dự án
```

### Phân công 5 Thành viên (Quy tắc *One-Member-One-File*)

| Thành viên | Vai trò chính | File sở hữu |
| :---: | :--- | :--- |
| **TV1** | Dữ liệu Sudoku 9×9 (Radcliffe), CSP Baselines (Backtrack/MRV/AC-3) & đối sánh MRV vs. Margin | `src/data_csp.py`, `scripts/tv1_*.py` |
| **TV2** | Kiến trúc Pre-LN `TinyMDM` (~4.76M) & `TinyARM` (~4.79M), huấn luyện & lưu checkpoint 9×9 | `src/models.py` |
| **TV3** | Suy luận thích ứng `adaptive_decode`, `arm_decode`, thực nghiệm 3 seeds & Ablation Study | `src/inference.py` |
| **TV4** | Hệ thống đánh giá, kiểm định thống kê, xuất `final_metrics_9x9.json` & 4 biểu đồ 300 DPI | `src/metrics.py`, `scripts/tv4_eval_and_plot_9x9.py` |
| **TV5** | Tích hợp hệ thống, Data Contract v2, Visualizer 9×9 Side-by-Side, Demo 1-Click & tài liệu | `src/interfaces.py`, `src/visualizer.py`, `notebooks/main_demo.ipynb`, `README.md`, `requirements.txt` |

### Tóm tắt Data Contract v2 (Sudoku 9×9)
- **Biểu diễn bảng:** Mảng 1D `np.int64` độ dài `seq_len = 81` (`0 = [MASK]`, `1..9` là chữ số Sudoku).
- **Lịch sử giải (`step_history`):** `list[dict]` với đúng **5 khóa bắt buộc** cho mọi thuật toán (MDM, ARM, CSP):
  `step` (`int`, từ 1), `unmasked_indices` (`list[int]`), `values` (`list[int]`), `margins` (`list[float]` — raw margin trước khi cộng nhiễu Gumbel), `board_state` (`np.ndarray` shape `(81,)`).

---

## 4. Hướng dẫn Cài đặt & Tái lập Toàn bộ Thực nghiệm

### Cách A — Chạy Demo 1-Click trên Google Colab (Khuyên dùng)
1. Nhấn vào nút **Open In Colab** ở đầu trang (hoặc mở `notebooks/main_demo.ipynb` trên Colab).
2. Khi chạy **Cell 1**, cấp quyền mount Google Drive (đảm bảo đã thêm shortcut thư mục [Project Intro AI nhóm 3](https://drive.google.com/drive/folders/1xrC8GDGzeRATEtsyHeIV2H8tv4AtwAyv) vào `MyDrive`).
3. Chọn **Runtime → Run all** để nạp trọng số thật 9×9, tương tác với 7 phương pháp, xem chiếu song song **CSP MRV + FC vs. MDM Margin**, và xem toàn bộ bảng benchmark + 4 biểu đồ.

### Cách B — Cài đặt Local & Tái lập Pipeline từng bước
```bash
git clone https://github.com/DeepShetle/intro-ai-project-group3.git
cd intro-ai-project-group3
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Tải các file dữ liệu/checkpoint từ [Google Drive dùng chung](https://drive.google.com/drive/folders/1xrC8GDGzeRATEtsyHeIV2H8tv4AtwAyv) vào `data/`, `checkpoints/`, `results/` (hoặc tái lập từ đầu theo 5 bước):

1. **Chuẩn bị dữ liệu 9×9 & chạy CSP Baselines (TV1):**
   ```bash
   python scripts/tv1_prepare_radcliffe_9x9.py
   python scripts/tv1_run_csp_9x9.py
   ```
2. **Huấn luyện `TinyMDM` & `TinyARM` 9×9 (TV2):**
   - Sử dụng `TinyMDM`, `TinyARM`, `compute_mdm_loss`, `compute_arm_loss` trong `src/models.py` (xuất `checkpoints/mdm_9x9_best.pt` và `checkpoints/arm_9x9_best.pt`).
3. **Suy luận 3 seeds, Ablation Study & phân tích MRV vs. Margin (TV3 & TV1):**
   ```bash
   python -m src.inference --help
   python scripts/tv1_analyze_mrv_vs_margin_9x9.py
   ```
4. **Chấm điểm 7 phương pháp & vẽ 4 biểu đồ 300 DPI (TV4):**
   ```bash
   python scripts/tv4_eval_and_plot_9x9.py
   ```
5. **Chạy Demo Tương tác 9×9 (TV5):**
   - Mở `notebooks/main_demo.ipynb` trong Jupyter / VS Code / Google Colab và chạy tuần tự từ Cell 1 đến Cell 6.

---

## 5. Phân định Phần Kế thừa vs. Phần Nhóm Tự Phát triển

| Thành phần / Module | Phần kế thừa & tham khảo (Nguồn gốc) | Phần Nhóm 3 tự thiết kế & cài đặt |
| :--- | :--- | :--- |
| **Lý thuyết & Chiến lược mở ô** | Ý tưởng *Train for the Worst, Plan for the Best*, công thức Top Probability Margin + Gumbel noise và lịch trình mở ô tuyến tính từ Kim et al. (ICML 2025). | Tự cài đặt hoàn chỉnh `adaptive_decode()` (`multinomial` + Gumbel + ghi log raw margin trước nhiễu), `arm_decode()`, thực nghiệm 3 seeds và Ablation Study trên 9×9 (`src/inference.py`). |
| **Kiến trúc Mô hình** | Ý tưởng Non-causal Transformer Encoder cho Masked Diffusion tham khảo Ye et al. (2024) / DreamLM; mô hình ngôn ngữ nhân quả chuẩn PyTorch `nn.TransformerEncoder`. | Tự thiết kế & huấn luyện từ đầu Pre-LN `TinyMDM` (~4.76M) và `TinyARM` (~4.79M, chuỗi ghép `[quiz, solution]` dài 162), viết `compute_mdm_loss`, `compute_arm_loss` chặn token `[MASK]` và cơ chế lưu/nạp checkpoint (`src/models.py`). |
| **Dữ liệu & CSP Baselines** | Tập câu đố Sudoku 9×9 gốc từ bộ dữ liệu công khai 3M Sudoku Puzzles của Radcliffe (2020); thuật toán CSP kinh điển (Backtracking, MRV + FC, AC-3). | Tự xây dựng pipeline lọc 9×9 không rò rỉ dữ liệu giữa Standard & Hard (Easy-to-Hard), kiểm chứng 100% đơn nghiệm, tự cài đặt 3 solver CSP xuất chuẩn `step_history` 5 khóa (`src/data_csp.py`, `scripts/tv1_*.py`). |
| **Đánh giá & Phân tích Khoa học** | Các độ đo phân loại tiêu chuẩn và kiểm định tương quan thứ hạng Spearman $\rho$, Kendall $\tau$ (`scipy.stats`). | Tự xây dựng khung kiểm định `src/metrics.py` & `scripts/tv4_eval_and_plot_9x9.py`: 5 thước đo (`Board Acc`, `Valid Solution Rate`, `Blank Cell Acc`, `Violations`, `Time`), Margin Calibration, tổng hợp đa seed, đối sánh định lượng MRV vs. MDM Margin và 4 biểu đồ 300 DPI. |
| **Tích hợp, Trực quan hóa & Demo** | Hệ sinh thái `ipywidgets`, `IPython.display`, Google Colab. | Tự định nghĩa Data Contract v2 & `DummyMDM` (`src/interfaces.py`), tự thiết kế HTML/CSS Visualizer 9×9 tô màu theo margin/vi phạm và chế độ **Side-by-Side** (`src/visualizer.py`), xây dựng notebook Demo 1-Click hoàn chỉnh (`notebooks/main_demo.ipynb`). |

---

## 6. Tài liệu Tham khảo (References)

1. **Kim, J., Shah, K., Kontonis, V., Kakade, S., & Chen, S. (2025).** *Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions.* International Conference on Machine Learning (ICML 2025).
2. **Radcliffe, D. G. (2020).** *3 Million Sudoku Puzzles with Ratings.* Kaggle Dataset.
3. **Ye, J., Gao, J., Gong, S., Zheng, L., Jiang, X., Li, Z., & Kong, L. (2024).** *Beyond Autoregression: Discrete Diffusion for Complex Reasoning and Planning.* arXiv preprint.
4. **Shah, K., Dikkala, N., Wang, X., & Panigrahi, R. (2024).** *Causal Language Modeling Can Elicit Search and Reasoning Capabilities on Logic Puzzles.* Advances in Neural Information Processing Systems (NeurIPS 2024).
