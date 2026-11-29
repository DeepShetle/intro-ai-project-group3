# AGENTS.md — MASTER CONTEXT & CONTRACT (FINAL PROJECT: SUDOKU $9 \times 9$)

> **BẮT BUỘC ĐỌC TRƯỚC KHI THỰC THI BẤT KỲ LỆNH CODE HOẶC GIT NÀO.**
> File này là Nguồn Sự Thật Duy Nhất (Single Source of Truth) cho toàn bộ AI Coding Agent (Antigravity / Cursor) của Nhóm 3 trên repo `intro-ai-project-group3`.

---

## 1. TRẠNG THÁI & MỤC TIÊU FINAL PROJECT
- **Đề tài:** Nghiên cứu chiến lược suy luận thích ứng (Adaptive Inference) trong Masked Diffusion Models (MDM) cho bài toán giải đố logic Sudoku — dựa trên bài báo ICML 2025: *"Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions"* (Kim et al., 2025).
- **Mốc chuyển giao:** Đã hoàn tất nền tảng Pilot $6 \times 6$ (`Val Loss = 0.0398`, pipeline 5 module đã thông suốt). **BỎ QUA báo cáo Pilot riêng**, toàn bộ nhóm triển khai thẳng **Final Project trên Sudoku $9 \times 9$** (tập 3 triệu câu đố của Radcliffe, 2020).
- **Mục tiêu thực nghiệm Final:** Đối sánh toàn diện **7 phương pháp** trên cả 2 tập kiểm thử $9 \times 9$ (**Chuẩn / Standard** và **Khó / Hard** để kiểm chứng tổng quát hóa Easy-to-Hard):
  1. `ARM` — Autoregressive Transformer Trái-sang-phải (Causal mask, $\approx 4\text{--}6\text{M}$ tham số)
  2. `MDM - Random` — Vanilla MDM ($\approx 6\text{M}$ tham số, mở khóa ngẫu nhiên)
  3. `MDM - Top Probability` — Chọn ô có $\max_j p_\theta(x^i = j \mid x_t)$
  4. `MDM - Top Probability Margin` — Chọn ô có độ chênh lệch $|p_\theta(x^i = j_1 \mid x_t) - p_\theta(x^i = j_2 \mid x_t)|$ lớn nhất (+ nhiễu Gumbel)
  5. `CSP - Backtracking` — Quay lui cổ điển
  6. `CSP - MRV + Forward Checking` — Heuristic chọn biến ít giá trị hợp lệ nhất (tương đồng trực tiếp với Margin của MDM)
  7. `CSP - AC-3` — Lan truyền ràng buộc Arc Consistency

---

## 2. PHÂN QUYỀN FILE TUYỆT ĐỐI (ONE-MEMBER-ONE-FILE)
Mỗi Agent khi được gán vai trò `TVx` **CHỈ ĐƯỢC PHÉP** chỉnh sửa các file trong phạm vi của mình. Tuyệt đối không sửa chéo file của thành viên khác.

| Thành viên | Nhánh Git Final | File ĐƯỢC PHÉP chỉnh sửa | File BỊ CẤM chỉnh sửa |
| :--- | :--- | :--- | :--- |
| **TV1** | `final-tv1-data` | `src/data_csp.py`, `scripts/tv1_*.py`, `notebooks/tv1_*.ipynb` | `models.py`, `inference.py`, `metrics.py`, `interfaces.py`, `visualizer.py`, `main_demo.ipynb` |
| **TV2** | `final-tv2-model` | `src/models.py`, `scripts/tv2_*.py`, `notebooks/tv2_*.ipynb` | `data_csp.py`, `inference.py`, `metrics.py`, `interfaces.py`, `visualizer.py`, `main_demo.ipynb` |
| **TV3** | `final-tv3-inference` | `src/inference.py`, `scripts/tv3_*.py`, `notebooks/tv3_*.ipynb` | `data_csp.py`, `models.py`, `metrics.py`, `interfaces.py`, `visualizer.py`, `main_demo.ipynb` |
| **TV4** | `final-tv4-metrics` | `src/metrics.py`, `scripts/tv4_*.py`, `notebooks/tv4_*.ipynb` | `data_csp.py`, `models.py`, `inference.py`, `interfaces.py`, `visualizer.py`, `main_demo.ipynb` |
| **TV5** | `final-tv5-demo` / `main` | `src/interfaces.py`, `src/visualizer.py`, `notebooks/main_demo.ipynb`, `README.md`, `requirements.txt`, `AGENTS.md`, `.gitignore`, `docs/contexts/*` | Không sửa logic thuật toán trong `data_csp.py`, `models.py`, `inference.py`, `metrics.py` |

### Quy tắc Git bắt buộc
1. **KHÔNG BAO GIỜ** chạy `git add .` — chỉ `git add <đúng file thuộc quyền sở hữu>`.
2. **TUYỆT ĐỐI KHÔNG** commit file nặng (`.pt`, `.npz`, `.pkl`, `.csv`, `.ckpt`) lên GitHub. Mọi dữ liệu và checkpoint chỉ lưu trên Google Drive chung.
3. **Clear Outputs** cho mọi file `.ipynb` trước khi commit để giữ diff sạch.
4. Luôn đồng bộ từ `main` trước khi mở nhánh Final: `git checkout main && git pull origin main && git checkout -b final-tvX-<module>`.

---

## 3. QUY CHUẨN DỮ LIỆU & TÊN FILE TRÊN GOOGLE DRIVE CHUNG
- **Thư mục Drive chung:** `/content/drive/MyDrive/Project Intro AI nhóm 3/data`
- **Biểu diễn chuẩn (Vocabulary & Shape):**
  - Token `0` = ô trống `[MASK]`; các số nguyên `1..N` là chữ số hợp lệ.
  - Cấu hình Final Project $9 \times 9$: `n_size = 9`, `box_r = 3`, `box_c = 3`, `seq_len = 81`, `vocab_size = 10`.
  - **Cấm hardcode `36` hay `7`**: Mọi hàm phải tham số hóa `n_size`, `seq_len`, `vocab_size` để tương thích ngược với Pilot $6 \times 6$ và chạy mặc định cho Final $9 \times 9$.
  - Mọi bảng Sudoku đơn lẻ truyền qua hàm là mảng 1D `np.ndarray` shape `(L,)` kiểu `int64` (trải phẳng trái sang phải, trên xuống dưới).

### Danh mục tên file Artifact $9 \times 9$ (KHÔNG ghi đè file Pilot $6 \times 6$)
| Người tạo | Tên file trên Drive chung | Cấu trúc / Khóa bắt buộc |
| :--- | :--- | :--- |
| **TV1** | `sudoku_9x9_final.npz` | `train_quizzes`, `train_solutions` ($100\text{k--}200\text{k}$ mẫu), `val_quizzes`, `val_solutions` ($2\text{k}$ mẫu). Tách biệt 100% với tập Test. |
| **TV1** | `test_9x9_standard.npz` | `quizzes`, `solutions` ($500$ bảng giải được bằng 7 luật logic cố định, $100\%$ nghiệm duy nhất). |
| **TV1** | `test_9x9_hard.npz` | `quizzes`, `solutions` ($500$ bảng khó bắt buộc dùng backtracking, $100\%$ nghiệm duy nhất). |
| **TV1** | `baseline_csp_9x9_results.npz` | Chứa kết quả dự đoán và thời gian cho 2 split (`standard`, `hard`) x 3 thuật toán (`backtracking`, `mrv`, `ac3`). |
| **TV1** | `baseline_csp_9x9_histories.pkl` | Dict theo `split -> method -> list[step_history]`. |
| **TV2** | `mdm_9x9_best.pt` | Dict: `epoch`, `model_state_dict`, `optimizer_state_dict`, `vocab_size=10`, `seq_len=81`, `d_model`, `nhead`, `num_layers`, `val_loss`, `train_losses`, `val_losses`. |
| **TV2** | `arm_9x9_best.pt` | Cùng cấu trúc dict metadata như `mdm_9x9_best.pt`. |
| **TV3** | `final_inference_9x9.pkl` | Dict theo `split ("standard"|"hard") -> method ("arm"|"mdm_random"|"mdm_top_prob"|"mdm_margin") -> seed (42|123|999) -> {"preds", "histories", "times", "inputs", "targets"}`. |
| **TV3** | `ablation_9x9.pkl` | Kết quả khảo sát `gumbel_scale` và `steps` trên cùng checkpoint `mdm_9x9_best.pt`. |
| **TV3** | `gold_demo_samples_9x9.pkl` | List 3--5 dict mẫu tiêu biểu ($9 \times 9$, `MDM Random` & `ARM` sai nhưng `MDM Margin` đúng $100\%$). |
| **TV4** | `results/final_metrics_9x9.json` | Bảng tổng hợp `mean` và `std` qua 3 seeds cho 7 phương pháp trên cả Standard và Hard. |

---

## 4. HỢP ĐỒNG API LIÊN KẾT (API CONTRACT v2 — BẤT BIẾN)

### 4.1. Cấu trúc `step_history` bắt buộc (TV1, TV3 xuất $\to$ TV4, TV5 đọc)
Mọi hàm giải đố (`solve_csp`, `adaptive_decode`, `arm_decode`) đều trả về tuple `(pred_board_1d, step_history)`:
- `pred_board_1d`: `np.ndarray` shape `(L,)` kiểu `int64`.
- `step_history`: `List[Dict]`, mỗi phần tử có **ĐÚNG 5 khóa**:
  - `"step"`: `int` (chỉ số bước bắt đầu từ `0`)
  - `"unmasked_indices"`: `list[int]` (danh sách chỉ số ô được mở ở bước này)
  - `"values"`: `list[int]` (giá trị `1..N` được điền tương ứng)
  - `"margins"`: `list[float]` (độ chắc chắn thô trước nhiễu Gumbel cho MDM; `1.0 / num_candidates` cho MRV; xác suất `top1 - top2` tại bước sinh cho ARM)
  - `"board_state"`: `np.ndarray` shape `(L,)` kiểu `int64` trên CPU (bắt buộc dùng `.copy()` để tránh ghi đè tham chiếu)

### 4.2. Chữ ký hàm chuẩn của 5 module
- **TV1 (`src/data_csp.py`):**
  - `load_pilot_data(npz_path: str) -> tuple[np.ndarray, np.ndarray]` (hỗ trợ đọc cả file có key `quizzes`/`solutions` lẫn `train_quizzes`/`train_solutions`).
  - `solve_csp(quiz_1d: np.ndarray, method: str = "mrv", n_size: int = 9) -> tuple[np.ndarray, list[dict]]` (`method in {"backtracking", "mrv", "ac3"}`).
- **TV2 (`src/models.py`):**
  - `TinyMDM(vocab_size=10, seq_len=81, d_model=256, nhead=8, num_layers=6, dim_feedforward=1024, dropout=0.05)`: Kiến trúc **Pre-LN (`norm_first=True`) + `self.final_norm = nn.LayerNorm(d_model)`**, giữ nguyên tên tầng `token_embedding`, `pos_embedding`, `transformer`, `final_norm`, `head`.
  - `TinyARM(vocab_size=10, seq_len=81, d_model=256, nhead=8, num_layers=6, dim_feedforward=1024, dropout=0.05)`: Kiến trúc Causal Left-to-Right cùng quy mô tham số ($\approx 4\text{--}6\text{M}$).
  - `load_pretrained_mdm(ckpt_path: str, device: str = "cpu", vocab_size: int = 10, seq_len: int = 81) -> TinyMDM`
  - `load_pretrained_arm(ckpt_path: str, device: str = "cpu", vocab_size: int = 10, seq_len: int = 81) -> TinyARM`
- **TV3 (`src/inference.py`):**
  - `adaptive_decode(model, quiz_1d: np.ndarray, strategy: str = "margin", steps: int = 50, gumbel_scale: float = 0.5, sampling_mode: str = "multinomial", device: str = "cpu") -> tuple[np.ndarray, list[dict]]`
  - `arm_decode(model, quiz_1d: np.ndarray, device: str = "cpu") -> tuple[np.ndarray, list[dict]]`
- **TV4 (`src/metrics.py`):**
  - `count_sudoku_violations(board_1d: np.ndarray, n_size: int = 9, box_r: int = 3, box_c: int = 3) -> int`
  - `evaluate_predictions(preds_2d, targets_2d, histories, inputs_2d=None, n_size=9, box_r=3, box_c=3) -> dict`
- **TV5 (`src/interfaces.py` & `src/visualizer.py`):**
  - `validate_step_history(step_history: list, seq_len: int = 81) -> bool`
  - `render_board_html(...)` và `render_side_by_side_html(...)` hỗ trợ đầy đủ lưới $9 \times 9$ (khối $3 \times 3$) và $6 \times 6$ (khối $2 \times 3$).

---

## 5. BÀI HỌC KỸ THUẬT BẮT BUỘC GHI NHỚ TỪ GIAI ĐOẠN PILOT
1. **Chống kẹt Loss $\ln(N)$ của Transformer:** Bắt buộc dùng `norm_first=True` (Pre-LN) + `final_norm = nn.LayerNorm(d_model)` + khởi tạo `std=0.02` + `OneCycleLR` (step theo **từng batch**, `pct_start=0.1`) + `clip_grad_norm_(1.0)`.
2. **Chống Data Leakage:** Tách hoàn toàn tập `test_9x9_standard` và `test_9x9_hard` khỏi nguồn gốc trước khi chia `train`/`val`.
3. **Chống lỗi đa nghiệm ở tập Test:** Mọi bảng trong `test_9x9_standard.npz` và `test_9x9_hard.npz` phải được kiểm định có **đúng 1 nghiệm duy nhất**.
4. **Lấy mẫu đúng chuẩn bài báo ICML 2025:** Bước gán giá trị của MDM mặc định hỗ trợ `sampling_mode="multinomial"` ($x_s^i \sim p_\theta(x^i \mid x_t)$) để tránh hiệu ứng chạm trần nhân tạo khi so sánh `Random` vs `Top Prob` vs `Margin`.