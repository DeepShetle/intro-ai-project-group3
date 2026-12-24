# T01 — QUY CHUẨN ĐÁNH GIÁ ZERO-SHOT ĐA BỘ DỮ LIỆU (SUDOKU 9×9)

- **Phiên bản giao thức:** `v1.0-zero-shot-cross-dataset`
- **File cấu hình khóa cứng:** `configs/zero_shot_eval_config.json`
- **Phạm vi áp dụng:** Chuỗi thực nghiệm mở rộng đánh giá chéo **Tasks T02–T09** (Mốc nâng cấp 9.5 điểm — Nhóm 3).

---

## 1. Nguyên tắc Đánh giá Zero-Shot & Phạm vi Bảo toàn Radcliffe Cũ

1. **100% Zero-Shot Cross-Dataset Generalization (`retrain_allowed = false`):**
   - Toàn bộ thực nghiệm trên 3 bộ dữ liệu độc lập mới (**Kaggle**, **SATNet**, **Extreme / 17-clue**) sử dụng **nguyên trạng** 2 trọng số đã huấn luyện duy nhất trên tập Radcliffe Standard (`difficulty <= 0.5`):
     - `checkpoints/mdm_9x9_best.pt` (`TinyMDM`, ~4.76M tham số, Best Val Loss `0.6547` @ Epoch 76).
     - `checkpoints/arm_9x9_best.pt` (`TinyARM`, ~4.79M tham số, Best Val Loss `0.1123` @ Epoch 26).
   - Tuyệt đối không fine-tune, không cập nhật gradient, không tinh chỉnh lại siêu tham số suy luận theo từng bộ dữ liệu mới.

2. **Chống thoái lui & Bảo toàn tuyệt đối mốc đối chứng Radcliffe cũ (Anti-Regression):**
   - **Không chạm vào mã nguồn lõi:** Cấm sửa/ghi đè `src/data_csp.py`, `src/models.py`, `src/inference.py`, `src/metrics.py`, `src/interfaces.py`, `src/visualizer.py` và `notebooks/main_demo.ipynb`. Mọi logic mở rộng cho T02–T09 chỉ được viết thành script mới trong `scripts/`.
   - **Không ghi đè dữ liệu & kết quả đã nghiệm thu:** Các tệp `sudoku_9x9_final.npz`, `test_9x9_standard.npz`, `test_9x9_hard.npz`, `results/final_inference_9x9.pkl`, `results/baseline_csp_9x9_results.npz`, `results/final_metrics_9x9.json` và bộ biểu đồ `fig1`–`fig4` chỉ được phép mở ở chế độ **chỉ đọc (read-only)**.
   - **Mốc đối chứng Radcliffe bất biến** (trích xuất từ `results/final_metrics_9x9.json`, `TinyMDM — Top Prob. Margin` qua 3 seeds `[42, 123, 999]`):
     - **Radcliffe Standard 9×9 (500 bảng):** Board Accuracy = **`96.27 ± 0.47%`** (`96.2667 ± 0.4714%`), Blank Cell Acc = `98.55 ± 0.24%`, Avg Violations = `0.18 ± 0.02`.
     - **Radcliffe Hard 9×9 — Easy-to-Hard (500 bảng):** Board Accuracy = **`45.67 ± 0.25%`** (`45.6667 ± 0.2494%`), Blank Cell Acc = `75.76 ± 0.16%`, Avg Violations = `2.33 ± 0.02`.

---

## 2. Bảng Khóa Thông số Thực nghiệm

| Nhóm cấu hình | Tham số khóa cứng | Giá trị chuẩn | Ghi chú thực thi |
| :--- | :--- | :--- | :--- |
| **Checkpoints** | `mdm` / `arm` | `mdm_9x9_best.pt` / `arm_9x9_best.pt` | Nạp bằng `load_pretrained_mdm` & `load_pretrained_arm` (`eval()`, `torch.no_grad()`) |
| **Data Contract v2** | Kích thước lưới | `board_size=9`, `box=(3,3)`, `seq_len=81`, `vocab_size=10` | Mảng 1D `np.int64`; `0` = `[MASK]`, `1..9` = chữ số đã điền |
| **Định dạng `.npz`** | `npz_required_keys` | `["quizzes", "solutions"]` | Shape `(N, 81)`, `dtype=int64`, 100% đơn nghiệm, 0% trùng Train/Val Radcliffe |
| **`step_history`** | `5 khóa bắt buộc` | `step`, `unmasked_indices`, `values`, `margins`, `board_state` | Kiểm định bằng `validate_step_history(hist, seq_len=81)` |
| **Suy luận MDM** | `steps` / `schedule` | `50` / `"linear"` | `actual_steps = min(50, initial_masks)` theo `compute_k_unmask` |
| **Suy luận MDM** | `gumbel_scale` | `0.0` | Cấu hình tối ưu đã chứng minh qua Ablation Study 9×9 |
| **Lấy mẫu token** | `sampling_mode` | `"multinomial"` (MDM) / `"argmax"` (ARM) | Khớp 100% giao thức `run_final_9x9_experiment` đã nghiệm thu |
| **Độ lặp thống kê** | `seeds` | `[42, 123, 999]` | Đặt `torch.manual_seed`, `np.random.seed`, `torch.cuda.manual_seed_all` trước mỗi run |
| **7 Phương pháp chính** | `MDM` + `ARM` + `CSP` | `random`, `top_prob`, `margin` + `tiny_arm_l2r` + `backtracking`, `mrv`, `ac3` | Đối chứng tùy chọn: `mdm_entropy`, `mdm_margin_gumbel_0.5` |
| **5 Thước đo + Time** | `metrics_contract` | `board_accuracy_pct`, `valid_solution_rate_pct`, `cell_accuracy_pct` & `blank_cell_accuracy_pct`, `avg_constraint_violations`, `high_margin_cell_acc_pct` ($\ge 0.5$) vs `low_margin_cell_acc_pct` ($< 0.2$), `solve_time_sec` | Xuất định dạng `mean ± std` qua 3 seeds |

---

## 3. Bản đồ Chữ ký Hàm Thực tế trong Codebase (`src/`)

Tất cả chữ ký dưới đây được đối chiếu trực tiếp từ mã nguồn hiện tại trong `src/`:

1. **`src/data_csp.py`**
   - `load_pilot_data(npz_path: str, split: str = "all") -> Tuple[np.ndarray, np.ndarray]`
     *(Tự động đọc cặp khóa `("quizzes", "solutions")` cho tập test hoặc `("train_quizzes", "val_quizzes", ...)` cho tập huấn luyện Radcliffe).*
   - `solve_csp(quiz_1d: np.ndarray, method: str = "mrv", n_size: int = 9, max_steps: int = 20000, timeout: float = 2.0) -> Tuple[np.ndarray, List[Dict]]`
     *(Chấp nhận `method` $\in$ `{"backtrack", "backtracking", "mrv", "ac3"}`; trả về `(pred_board_1d, step_history)`).*

2. **`src/models.py`**
   - `load_pretrained_mdm(ckpt_path: str, device: str = "cpu", vocab_size: int = 10, seq_len: int = 81) -> TinyMDM`
   - `load_pretrained_arm(ckpt_path: str, device: str = "cpu", vocab_size: int = 10, seq_len: int = 81) -> TinyARM`

3. **`src/inference.py`**
   - `adaptive_decode(model: nn.Module, quiz_1d: np.ndarray, strategy: str = "margin", steps: int = 50, gumbel_scale: float = 0.0, device: str = "cpu", sampling_mode: str = "multinomial") -> Tuple[np.ndarray, List[Dict]]`
   - `_batched_adaptive_decode(model: nn.Module, quizzes_2d: np.ndarray, strategy: str = "margin", steps: int = 50, gumbel_scale: float = 0.0, device: str = "cpu", sampling_mode: str = "multinomial", batch_size: int = 128) -> Tuple[np.ndarray, List[List[Dict]]]`
   - `arm_decode(model: nn.Module, quiz_1d: np.ndarray, device: str = "cpu", sampling_mode: str = "argmax") -> Tuple[np.ndarray, List[Dict]]`
   - `_batched_arm_decode(model: nn.Module, quizzes_2d: np.ndarray, device: str = "cpu", sampling_mode: str = "argmax", batch_size: int = 128) -> Tuple[np.ndarray, List[List[Dict]]]`

4. **`src/metrics.py`**
   - `evaluate_predictions(preds_2d: np.ndarray, targets_2d: np.ndarray, histories: Optional[List[List[Dict]]] = None, n_size: int = 9, box_r: int = 3, box_c: int = 3, threshold_high: float = 0.5, threshold_low: float = 0.2, inputs_2d: Optional[np.ndarray] = None) -> Dict[str, Any]`
   - `aggregate_multi_seed_results(seed_results: List[Dict[str, Any]]) -> Dict[str, Any]` *(alias: `aggregate_multi_seed_metrics`)*

5. **`src/interfaces.py`**
   - `validate_step_history(step_history: list, seq_len: int = 81) -> bool`

### [CẢNH BÁO TƯƠNG THÍCH] — Các điểm cần xử lý tại tầng `scripts/` trước khi chạy T02–T09

1. **`[CẢNH BÁO 1]` Chiến lược tùy chọn `mdm_entropy` chưa có sẵn trong `src/inference.py`:**
   - Trong `adaptive_decode()` và `_batched_adaptive_decode()`, tham số `strategy` chỉ nhận `{"random", "top_prob", "margin"}` (truyền `"entropy"` sẽ ném `ValueError`).
   - **Cách xử lý đúng quy tắc Anti-Regression:** Không sửa `src/inference.py`. Nếu kích hoạt `optional_contrast_strategies` có `"mdm_entropy"` ở T06, cài đặt hàm giải mã entropy riêng trong script thực nghiệm mới tại `scripts/` (vẫn xuất `step_history` chuẩn 5 khóa); còn `"mdm_margin_gumbel_0.5"` gọi trực tiếp `_batched_adaptive_decode(..., strategy="margin", gumbel_scale=0.5)`.
2. **`[CẢNH BÁO 2]` Chế độ lấy mẫu của `TinyARM` (`arm_decode`) mặc định là `"argmax"`:**
   - `inference_params.sampling_mode` được khóa là `"multinomial"` cho toàn bộ chiến lược `TinyMDM`, nhưng `run_final_9x9_experiment` trong `src/inference.py` chạy `TinyARM` với `sampling_mode="argmax"` (tất định, `std = 0.0`). Config đã tách rõ `arm_sampling_mode: "argmax"` để kết quả ARM trên các bộ mới đồng nhất 100% với mốc Radcliffe cũ.
3. **`[CẢNH BÁO 3]` Bắt buộc truyền `inputs_2d` và tự ghi nhận `solve_time_sec` khi gọi `evaluate_predictions`:**
   - `evaluate_predictions(...)` có `inputs_2d: Optional[np.ndarray] = None` và **không** tự trả về `solve_time_sec`. Script chấm điểm T07/T08 bắt buộc truyền `inputs_2d=quizzes` (để tính đúng `blank_cell_accuracy_pct` và kiểm tra bảo toàn đề bài trong `valid_solution_rate_pct`) đồng thời gán `metrics["solve_time_sec"] = elapsed_sec` và `metrics["solve_time_per_board"] = elapsed_sec / len(quizzes)` trước khi gọi `aggregate_multi_seed_results`.
4. **`[CẢNH BÁO 4]` Ánh xạ định danh phương pháp (`methods_matrix` $\leftrightarrow$ `src/metrics.py`):**
   - `methods_matrix` khai báo `tiny_arm_l2r` và `["random", "top_prob", "margin"]`, trong khi `FINAL_9X9_METHOD_ORDER` và `results/final_metrics_9x9.json` dùng khóa `"arm"`, `"mdm_random"`, `"mdm_top_prob"`, `"mdm_margin"`. Sử dụng bảng `canonical_metric_keys_mapping` trong `configs/zero_shot_eval_config.json` để đồng bộ khóa.
5. **`[CẢNH BÁO 5]` Đường dẫn tệp dữ liệu Radcliffe trong workspace hiện tại:**
   - Hiện tại trong workspace local, `test_9x9_standard.npz` và `test_9x9_hard.npz` đang nằm ở `results/` (chưa có trong `data/`), còn `data/sudoku_9x9_final.npz` (100k train + 2k val Radcliffe) được gitignore / lưu trên Google Drive. Script T02–T04 cần hỗ trợ `fallback_path` (`data/` $\rightarrow$ `results/`) cho 2 tập test cũ và yêu cầu nạp `sudoku_9x9_final.npz` (hoặc tệp CSV gốc Radcliffe với đúng seed lọc `seed=42`) khi chạy kiểm định `require_zero_leakage_vs_radcliffe_train`.

---

## 4. Quy chuẩn Đặt tên Tệp Dữ liệu & Đầu ra cho T02–T09

Tách biệt 100% không gian tên tệp giữa thực nghiệm Radcliffe cũ (**READ-ONLY**) và thực nghiệm mở rộng đa bộ dữ liệu (**NEW**):

| Phân loại | Tệp Radcliffe cũ (CHỈ ĐỌC — CẤM GHI ĐÈ) | Tệp Mở rộng T02–T09 (TẠO MỚI) | Mô tả / Dung lượng mẫu |
| :--- | :--- | :--- | :--- |
| **Dữ liệu Test (`.npz`)** | `test_9x9_standard.npz` (500)<br>`test_9x9_hard.npz` (500) | `data/test_kaggle_500.npz`<br>`data/test_satnet_500.npz`<br>`data/test_extreme.npz` | T02: 500 bảng Kaggle<br>T03: 500 bảng SATNet<br>T04: 95–200 bảng Extreme (17-clue) |
| **Kết quả MDM & ARM** | `results/final_inference_9x9.pkl`<br>`results/ablation_9x9.pkl` | `results/cross_dataset_mdm_results.pkl` | Lịch sử & dự đoán 3 seeds `[42, 123, 999]` trên các tập mới |
| **Kết quả CSP** | `results/baseline_csp_9x9_results.npz`<br>`results/baseline_csp_9x9_histories.pkl` | `results/cross_dataset_csp_results.npz` | Dự đoán, số bước & thời gian giải của `backtracking`, `mrv`, `ac3` |
| **Tổng hợp Metrics** | `results/final_metrics_9x9.json`<br>`results/final_tables_9x9.md` | `results/cross_dataset_metrics.json` | Đủ 5 thước đo chuẩn + `solve_time_sec` (`mean ± std`), không chứa `NaN`/`Inf` |
| **Biểu đồ 300 DPI** | `results/fig1_*.png/.pdf` .. `fig4_*.png/.pdf` | `results/fig5_cross_dataset.png`<br>`results/fig5_cross_dataset.pdf` | Biểu đồ tổng hợp đối sánh Zero-Shot qua 5 tập kiểm thử (2 cũ + 3 mới) |

---

## 5. Pre-Run Verification Checklist (Nghiệm thu trước & trong khi chạy T02–T09)

### A. Kiểm định Dữ liệu Đầu vào (T02–T04)
- [ ] Mọi tệp `.npz` mới (`test_kaggle_500.npz`, `test_satnet_500.npz`, `test_extreme.npz`) chứa đúng 2 khóa `quizzes` và `solutions`, `dtype == np.int64`, `shape == (N, 81)`.
- [ ] Miền giá trị hợp lệ 100%: `quizzes` chỉ chứa `0..9` (có ô `0`), `solutions` chỉ chứa `1..9`, bảo toàn 100% chữ số gợi ý (`quizzes[quizzes != 0] == solutions[quizzes != 0]`) và `count_sudoku_violations(sol) == 0`.
- [ ] Kiểm định **100% đơn nghiệm** (`has_unique_solution(q) == True` cho toàn bộ bảng trong cả 3 tập mới).
- [ ] Kiểm định **0% Data Leakage**: Không trùng lặp nội bộ tập, không trùng chéo giữa 3 tập mới, và giao bằng rỗng (`0` bảng trùng) với toàn bộ tập `train_quizzes`, `val_quizzes` (`sudoku_9x9_final.npz`) cũng như `test_9x9_standard.npz`, `test_9x9_hard.npz`.

### B. Kiểm định Suy luận Zero-Shot & CSP (T05–T07)
- [ ] Xác nhận `retrain_allowed == False`, nạp đúng `checkpoints/mdm_9x9_best.pt` và `checkpoints/arm_9x9_best.pt` ở chế độ `model.eval()` và `torch.no_grad()`.
- [ ] Khóa cứng tham số MDM: `steps = 50`, `gumbel_scale = 0.0`, `sampling_mode = "multinomial"`, chạy đủ 3 seeds `[42, 123, 999]` cho `random`, `top_prob`, `margin` (và `arm_sampling_mode = "argmax"` cho `tiny_arm_l2r`).
- [ ] Chạy đủ 3 thuật toán CSP (`backtracking`, `mrv`, `ac3`) thông qua `solve_csp(..., n_size=9)`.
- [ ] Mọi mẫu đầu ra của MDM, ARM và CSP đều vượt qua `validate_step_history(history, seq_len=81) == True` (đủ 5 khóa chuẩn).

### C. Kiểm định Chấm điểm, Xuất Hình & Bảo toàn Hệ thống (T08–T09)
- [ ] Gọi `evaluate_predictions(..., inputs_2d=quizzes, threshold_high=0.5, threshold_low=0.2)` kèm đo `solve_time_sec`, tổng hợp qua `aggregate_multi_seed_results` theo định dạng `mean ± std`.
- [ ] Kiểm tra `results/cross_dataset_metrics.json` parse JSON hợp lệ, không có bất kỳ giá trị `NaN` hay `Inf` nào, và xuất đủ `fig5_cross_dataset.png` + `fig5_cross_dataset.pdf` ở độ phân giải 300 DPI.
- [ ] Đối chiếu lại `results/final_metrics_9x9.json`: mốc Radcliffe Standard (`96.27 ± 0.47%`) và Radcliffe Hard (`45.67 ± 0.25%`) giữ nguyên 100% byte-for-byte.
- [ ] Chạy `git status` / `git diff src/ notebooks/` xác nhận **0 dòng thay đổi** trên toàn bộ mã nguồn lõi và các kết quả Radcliffe cũ.
