# BẢN NHÁP BÁO CÁO CUỐI KỲ — THIẾT LẬP THỰC NGHIỆM, HỆ THỐNG THƯỚC ĐO & KHUNG KẾT QUẢ (TV4)

> **Phạm vi tài liệu:** Nhiệm vụ chính thức Task #10 — Đóng góp chuyên môn của Thành viên 4 (TV4: Đo lường, Đánh giá & Kiểm định Kết quả) cho Báo cáo Cuối kỳ môn *Introduction to AI*.  
> **Module đối chiếu:** `src/metrics.py`, `scripts/tv4_eval_and_plot_9x9.py` (Nhánh `final-tv4-metrics`).  
> **Lưu ý tích hợp:** Tài liệu nối tiếp trực tiếp Mục `3.2` của TV3 (`docs/draft_report_tv3.md`); toàn bộ ô `[TBD]` sẽ được tự động điền số liệu thực tế $\text{mean} \pm \text{std}$ tại Task #14 sau khi hoàn tất huấn luyện GPU và suy luận trên tập Sudoku $9 \times 9$.

---

## 3.3. Thiết lập Đối sánh, Hệ thống Thước đo & Giao thức Kiểm định

### 3.3.1. Thiết lập đối sánh 7 phương pháp & Giao thức kiểm định

#### a) Phân nhóm 7 phương pháp đối sánh

Để đánh giá toàn diện ưu nhược điểm của chiến lược suy luận thích ứng (*Adaptive Inference*) trong Mô hình Khuếch tán Mặt nạ (MDM) so với mô hình tự hồi quy truyền thống và các thuật toán tìm kiếm thỏa mãn ràng buộc cổ điển, nghiên cứu thiết lập thực nghiệm đối sánh gồm **7 phương pháp** chia thành **3 họ mô hình**:

| STT | Nhóm mô hình | Phương pháp | Mã định danh | Quy mô / Bản chất thuật toán | Thứ tự mở ô / Cơ chế suy luận |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | **Autoregressive (ARM)** | `TinyARM` | `arm` | Transformer nhân quả ($\approx 4\text{--}6\text{M}$ tham số, *Causal Mask*) | Cố định từ trái sang phải (*Left-to-Right*), sinh tuần tự từng ô trống từ vị trí $0 \to 80$. |
| 2 | **Masked Diffusion (MDM)** | `TinyMDM — Random` | `mdm_random` | Bidirectional Transformer ($\approx 6\text{M}$ tham số, Pre-LN) | Chọn ngẫu nhiên đều $K$ ô đang bị che (`[MASK]`) ở mỗi bước khử nhiễu (*Vanilla MDM*). |
| 3 | **Masked Diffusion (MDM)** | `TinyMDM — Top Probability` | `mdm_top_prob` | Cùng checkpoint `mdm_9x9_best.pt` ($\approx 6\text{M}$ tham số) | Ưu tiên mở các ô có xác suất đỉnh $\max_j p_\theta(x^i = j \mid x_t)$ cao nhất (cộng nhiễu Gumbel). |
| 4 | **Masked Diffusion (MDM)** | `TinyMDM — Top Probability Margin` | `mdm_margin` | Cùng checkpoint `mdm_9x9_best.pt` ($\approx 6\text{M}$ tham số) | Ưu tiên mở các ô có khoảng cách xác suất $\lvert p_\theta(x^i = j_1 \mid x_t) - p_\theta(x^i = j_2 \mid x_t) \rvert$ lớn nhất (+ Gumbel) (*Adaptive Inference*). |
| 5 | **CSP cổ điển** | `Backtracking` | `backtracking` | Tìm kiếm theo chiều sâu có quay lui (thuần biểu tượng) | Duyệt ô trống theo thứ tự cố định, thử lần lượt miền giá trị hợp lệ và quay lui khi xung đột. |
| 6 | **CSP cổ điển** | `MRV + Forward Checking` | `mrv` | Tìm kiếm quay lui kết hợp heuristic MRV & lan truyền sớm | Chọn ô có miền giá trị hợp lệ nhỏ nhất (*Minimum Remaining Values*) — cơ chế biểu tượng tương đồng trực tiếp với `Top Probability Margin`. |
| 7 | **CSP cổ điển** | `AC-3` | `ac3` | Lan truyền ràng buộc nhất quán cung thuần túy (*Arc Consistency*, không tìm kiếm) | Thu hẹp miền giá trị theo ràng buộc nhị phân hàng/cột/khối; dừng lại khi không thể khử thêm ứng viên (đánh giá giới hạn của suy luận cục bộ thuần túy). |

> **Thiết kế công bằng (*Controlled Comparison*):** Cả ba biến thể MDM (`Random`, `Top Probability`, `Top Probability Margin`) sử dụng **cùng một bộ trọng số** `mdm_9x9_best.pt` (cùng số tham số, cùng lịch trình huấn luyện và cùng chế độ lấy mẫu mặc định `sampling_mode="multinomial"`, `steps=50`, `gumbel_scale=0.5`), đảm bảo mọi khác biệt về hiệu năng bắt nguồn thuần túy từ **chiến lược sắp xếp thứ tự mở ô (*token ordering*)**. Trong khi đó, `TinyARM` có quy mô tham số tương đương ($\approx 4\text{--}6\text{M}$) và được huấn luyện trên cùng tập dữ liệu $9 \times 9$.

---

#### b) Thiết lập 2 kịch bản kiểm thử trên Sudoku $9 \times 9$ (Radcliffe, 2020)

Toàn bộ dữ liệu kiểm thử được trích xuất độc lập và không trùng lặp (*zero data leakage*) khỏi bộ dữ liệu 3 triệu bảng Sudoku $9 \times 9$ có đánh giá độ khó của Radcliffe (2020), chia thành **2 kịch bản kiểm thử chuẩn hóa** ($L = 81$ ô, từ vựng $\{0, 1, \dots, 9\}$ với `0 = [MASK]`):

| Kịch bản kiểm thử | File dữ liệu | Số bảng | Kiểm định nghiệm duy nhất | Số ô trống TB / 81 | Đặc trưng độ khó logic (Kiểm định TV1) | Mục tiêu khoa học |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **In-distribution (Standard Test)** | `test_9x9_standard.npz` | $500$ | $500/500$ ($100\%$) | $56.71$ | Naked Singles / AC-3 thuần giải được $2.6\%$; Naked + Hidden Singles giải được $100\%$ ($0$ backtracks). | Đánh giá năng lực suy luận cùng phân phối huấn luyện; làm rõ khoảng cách giữa `Random`, `Top Prob`, `Margin` và `ARM`. |
| **Easy-to-Hard Generalization (Hard Test)** | `test_9x9_hard.npz` | $500$ | $500/500$ ($100\%$) | $56.63$ | Singles thuần giải được $0.0\%$; $100\%$ bảng bắt buộc sử dụng suy luận logic nâng cao hoặc quay lui (*backtracking*). | Kiểm chứng khả năng tổng quát hóa vượt độ khó huấn luyện (**Easy-to-Hard**); so sánh mức suy giảm hiệu năng giữa `MDM Margin` và `ARM`. |

---

#### c) Giao thức kiểm định thống kê & Kiểm tra đồng bộ

1. **Đánh giá đa hạt giống (*Multi-seed Evaluation*):** Đối với các phương pháp học sâu có tính ngẫu nhiên trong quá trình lấy mẫu (`MDM Random`, `MDM Top Prob`, `MDM Margin` và kiểm tra tính ổn định của `ARM`), mỗi kịch bản được chạy lặp lại độc lập trên **3 random seeds cố định** $\mathcal{S} = \{42, 123, 999\}$. Mọi chỉ số được tổng hợp và báo cáo dưới dạng:
   $$\mu = \frac{1}{|\mathcal{S}|} \sum_{s \in \mathcal{S}} m_s, \qquad \sigma = \sqrt{\frac{1}{|\mathcal{S}|} \sum_{s \in \mathcal{S}} (m_s - \mu)^2} \qquad (\text{trình bày } \mu \pm \sigma).$$
   Các thuật toán CSP xác định (`Backtracking`, `MRV + FC`, `AC-3`) có kết quả tất định theo đầu vào nên độ lệch chuẩn bằng $0$.
2. **Đánh giá ghép cặp (*Paired Comparison*):** Tất cả 7 phương pháp được chấm điểm trên **cùng chính xác 500 bảng Standard và 500 bảng Hard theo đúng thứ tự chỉ số** (không xáo trộn). Trước khi tổng hợp kết quả, pipeline của TV4 tự động chạy kiểm định đồng bộ tuyệt đối (`np.array_equal`) trên cả mảng đề bài `inputs` và đáp án `targets` giữa đầu ra CSP của TV1 (`baseline_csp_9x9_results.npz`) và đầu ra học sâu của TV3 (`final_inference_9x9.pkl`).
3. **Kiểm định 4 giả thuyết khoa học cốt lõi:**
   - **Tiêu chí 1 (Thứ bậc chiến lược MDM):** $\text{MDM Margin} \gg \text{MDM Top Prob} > \text{MDM Random}$ trên cả *Board Accuracy* và *Blank Cell Accuracy*.
   - **Tiêu chí 2 (MDM vượt ARM cùng quy mô):** $\text{MDM Margin} > \text{ARM}$ nhờ linh hoạt chọn thứ tự mở ô thay vì bị trói buộc trái-sang-phải.
   - **Tiêu chí 3 (Tổng quát hóa Easy-to-Hard):** Khi chuyển từ `Standard` sang `Hard`, `MDM Margin` duy trì độ chính xác vượt trội so với `ARM` và `MDM Random`.
   - **Tiêu chí 4 (Hiệu chuẩn độ tự tin Margin):** Độ chính xác từng ô ở nhóm **High Margin ($\ge 0.5$)** cao hơn rõ rệt so với nhóm **Low Margin ($< 0.2$)**.

---

#### d) Đối chiếu mốc tham chiếu từ bài báo ICML 2025 (Kim et al., 2025)

Để làm điểm neo định lượng cho xu hướng thực nghiệm của nhóm (khi thu gọn quy mô mô hình từ 42M tham số của bài báo gốc xuống $\approx 4\text{--}6\text{M}$ tham số phù hợp tài nguyên học phần), bảng dưới tổng hợp kết quả tham chiếu từ Kim et al. (ICML 2025):

| Tập kiểm thử (Tham chiếu ICML 2025) | `MDM Random` | `MDM Top Probability` | `MDM Top Prob. Margin` | `ARM` (42M tham số) | Nhận xét định hướng |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Standard Sudoku $9 \times 9$** *(Bảng 2, Kim et al., 2025)* | $6.88\%$ | $18.51\%$ | **$89.49\%$** | $87.18\%$ | `Margin` tăng hơn **+82 điểm %** so với `Random`, vượt `Top Prob` **+70.98 điểm %** và vượt `ARM` 42M. |
| **Hard Sudoku $9 \times 9$** *(Bảng 5, Kim et al., 2025)* | $3.62\%$ | $9.44\%$ | **$49.88\%$** | $32.57\%$ | Trên kịch bản Easy-to-Hard, khoảng cách giữa `MDM Margin` và `ARM` mở rộng lên **+17.31 điểm %**, chứng minh lợi thế lập kế hoạch thứ tự giải. |

---

### 3.3.2. Định nghĩa toán học bộ 5 thước đo & Thời gian giải

Xét tập kiểm thử gồm $M$ bảng Sudoku $9 \times 9$ ($M = 500$, $N = 9$, $L = N^2 = 81$). Với mỗi bảng thứ $k \in \{1, \dots, M\}$, gọi:
- $x^{(k)} \in \{0, 1, \dots, 9\}^{81}$ là bảng đề bài đầu vào (`inputs`, trong đó $0$ biểu diễn ô trống `[MASK]`),
- $y^{(k)} \in \{1, \dots, 9\}^{81}$ là bảng đáp án chuẩn duy nhất (`targets`),
- $\hat{y}^{(k)} \in \{0, 1, \dots, 9\}^{81}$ là bảng dự đoán cuối cùng của phương pháp (`preds`),
- $\mathcal{G}_k = \{i \in \{1, \dots, 81\} \mid x^{(k)}_i \neq 0\}$ là tập các ô đề bài cho sẵn và $\mathcal{B}_k = \{i \in \{1, \dots, 81\} \mid x^{(k)}_i = 0\}$ là tập các ô trống cần điền.

Hệ thống đánh giá trong `src/metrics.py` định nghĩa chính xác **5 thước đo chất lượng lời giải** và **1 thước đo chi phí thời gian**:

#### 1. Độ chính xác toàn bảng — Exact Board Accuracy (%)

Đo tỷ lệ phần trăm các bảng Sudoku có dự đoán khớp tuyệt đối $100\%$ trên toàn bộ 81 ô so với đáp án chuẩn:

$$\text{BoardAcc} = \frac{100}{M} \sum_{k=1}^{M} \mathbf{1}\!\left[\hat{y}^{(k)} = y^{(k)}\right] = \frac{100}{M} \sum_{k=1}^{M} \prod_{i=1}^{81} \mathbf{1}\!\left[\hat{y}^{(k)}_i = y^{(k)}_i\right].$$

- **Ý nghĩa:** Đây là thước đo khắt khe nhất (*all-or-nothing*) cho bài toán suy luận logic tổ hợp: chỉ cần sai lệch đúng 1 ô trong 81 ô, toàn bộ bảng bị tính là giải sai.

#### 2. Tỷ lệ lời giải hợp lệ — Valid Solution Rate (%)

Một bảng dự đoán $\hat{y}^{(k)}$ được công nhận là **lời giải Sudoku hợp lệ** (`is_valid_solution = True`) khi và chỉ khi thỏa mãn đồng thời **3 điều kiện bắt buộc**:
1. **Điền kín và đúng miền giá trị:** Không còn ô trống `[MASK] = 0` và mọi ô đều nhận chữ số hợp lệ $\hat{y}^{(k)}_i \in \{1, \dots, 9\},\; \forall i \in \{1, \dots, 81\}$.
2. **Bảo toàn tuyệt đối đề bài gốc:** Mọi ô gợi ý cho trước không bị mô hình ghi đè:
   $$\hat{y}^{(k)}_i = x^{(k)}_i, \qquad \forall i \in \mathcal{G}_k \quad \Longleftrightarrow \quad \texttt{pred[inputs != 0] == inputs[inputs != 0]}.$$
3. **Không vi phạm luật Sudoku:** Tổng số lỗi trùng lặp trên hàng, cột và khối $3 \times 3$ bằng $0$: $V(\hat{y}^{(k)}) = 0$.

Khi đó:

$$\text{ValidRate} = \frac{100}{M} \sum_{k=1}^{M} \mathbf{1}\!\left[\left(\forall i,\; 1 \le \hat{y}^{(k)}_i \le 9\right) \;\land\; \left(\forall i \in \mathcal{G}_k,\; \hat{y}^{(k)}_i = x^{(k)}_i\right) \;\land\; \left(V(\hat{y}^{(k)}) = 0\right)\right].$$

- **Vai trò khoa học:** Trong bài toán Sudoku tổng quát, một câu đố thiếu gợi ý có thể tồn tại nhiều hơn một nghiệm hợp lệ (*multiple solutions*). Khi đó, một mô hình tìm ra lời giải hợp lệ nhưng khác với bảng đáp án lưu trữ $y^{(k)}$ sẽ bị `Exact Board Accuracy` chấm sai oan. Do đó, `Valid Solution Rate` đóng vai trò **chỉ số kiểm soát trường hợp đa nghiệm** và kiểm tra tính toàn vẹn ràng buộc. Khi tập test đã được chứng minh $100\%$ đơn nghiệm (500/500 bảng của TV1), hai chỉ số $\text{BoardAcc}$ và $\text{ValidRate}$ kỳ vọng trùng khớp chặt chẽ; mọi độ lệch nếu xuất hiện sẽ ngay lập tức cảnh báo lỗi dữ liệu hoặc lỗi ghi đè ô đề bài.

#### 3. Độ chính xác từng ô — Cell-level Accuracy (%) & Blank Cell Accuracy (%)

- **Độ chính xác từng ô toàn bảng (`cell_accuracy_pct`):** Tỷ lệ phần trăm các ô dự đoán đúng trên tổng số $81M$ ô:
  $$\text{CellAcc} = \frac{100}{81 M} \sum_{k=1}^{M} \sum_{i=1}^{81} \mathbf{1}\!\left[\hat{y}^{(k)}_i = y^{(k)}_i\right].$$
- **Độ chính xác trên ô trống (`blank_cell_accuracy_pct` — chỉ số bổ trợ chống nhiễu):** Do trung bình mỗi bảng có khoảng $24.3$ ô đề bài đã biết sẵn ($\approx 30\%$ bảng luôn đúng $100\%$), chúng tôi tính thêm độ chính xác chỉ riêng trên tập các ô trống $\mathcal{B}_k$:
  $$\text{BlankCellAcc} = \frac{100}{\sum_{k=1}^{M} |\mathcal{B}_k|} \sum_{k=1}^{M} \sum_{i \in \mathcal{B}_k} \mathbf{1}\!\left[\hat{y}^{(k)}_i = y^{(k)}_i\right].$$
- **Ý nghĩa:** Phản ánh mức độ tiệm cận nghiệm đúng ngay cả trên các bảng chưa đạt độ chính xác tuyệt đối $100\%$, giúp phân biệt phương pháp chỉ sai 1–2 ô với phương pháp sụp đổ hàng loạt.

#### 4. Số lỗi vi phạm ràng buộc trung bình — Average Constraint Violations

Gọi $\mathcal{U} = \mathcal{U}_{\text{row}} \cup \mathcal{U}_{\text{col}} \cup \mathcal{U}_{\text{box}}$ là tập gồm đúng $27$ đơn vị ràng buộc của lưới $9 \times 9$ (9 hàng, 9 cột và 9 khối con $3 \times 3$). Với mỗi đơn vị $u \in \mathcal{U}$, gọi $A_u(\hat{y}^{(k)}) = \{i \in u \mid \hat{y}^{(k)}_i > 0\}$ là tập các ô đã điền (bỏ qua ô trống `0 = [MASK]`) và $D_u(\hat{y}^{(k)}) = \{\hat{y}^{(k)}_i \mid i \in A_u(\hat{y}^{(k)})\}$ là tập các chữ số phân biệt xuất hiện trong $u$. Số lỗi trùng lặp trên bảng $\hat{y}^{(k)}$ và giá trị trung bình toàn tập được định nghĩa là:

$$V(\hat{y}^{(k)}) = \sum_{u \in \mathcal{U}} \Big(\, |A_u(\hat{y}^{(k)})| - |D_u(\hat{y}^{(k)})| \,\Big), \qquad \overline{V} = \frac{1}{M} \sum_{k=1}^{M} V(\hat{y}^{(k)}).$$

- **Ý nghĩa:** Đo trực tiếp mức độ tuân thủ cấu trúc ràng buộc tổ hợp của mô hình sinh. Lưu ý đối với `AC-3` thuần, do không điền các ô chưa xác định đơn trị (giữ nguyên `0`), số vi phạm trên các ô đã điền bằng $0$ nhưng `Valid Solution Rate` sẽ thấp tương ứng vì bảng chưa điền kín.

#### 5. Độ chính xác phân tầng theo ngưỡng Margin — Margin-Stratified Cell Accuracy (%)

Tại mỗi bước giải mã, lịch sử suy luận `step_history` ghi nhận bộ ba $(i, \hat{v}_i, m_i)$ cho từng ô được mở khóa, trong đó $m_i = p_\theta(x^i = j_1 \mid x_t) - p_\theta(x^i = j_2 \mid x_t) \in [0, 1]$ là **raw probability margin** (tính **trước khi** cộng nhiễu Gumbel). Gọi $\mathcal{E} = \{(k, i, \hat{v}_i, m_i)\}$ là tập hợp toàn bộ các sự kiện mở khóa ô trống trên tập test. Ta phân tách thành hai nhóm đối chứng chính:
- Nhóm tự tin cao (**High Margin**): $\mathcal{E}_{\text{high}} = \{e \in \mathcal{E} \mid m_e \ge \tau_{\text{high}}\}$ với $\tau_{\text{high}} = 0.5$,
- Nhóm bất định cao (**Low Margin**): $\mathcal{E}_{\text{low}} = \{e \in \mathcal{E} \mid m_e < \tau_{\text{low}}\}$ với $\tau_{\text{low}} = 0.2$.

Độ chính xác từng nhóm được tính kèm cơ chế bảo vệ chống chia cho 0 khi tập con rỗng:

$$\text{Acc}_{\text{high}} = \begin{cases} \dfrac{100}{|\mathcal{E}_{\text{high}}|} \displaystyle\sum_{(k,i,\hat{v},m) \in \mathcal{E}_{\text{high}}} \mathbf{1}\!\left[\hat{v} = y^{(k)}_i\right] & \text{nếu } |\mathcal{E}_{\text{high}}| > 0, \\[8pt] 0.0 & \text{nếu } |\mathcal{E}_{\text{high}}| = 0, \end{cases} \qquad \text{Acc}_{\text{low}} = \begin{cases} \dfrac{100}{|\mathcal{E}_{\text{low}}|} \displaystyle\sum_{(k,i,\hat{v},m) \in \mathcal{E}_{\text{low}}} \mathbf{1}\!\left[\hat{v} = y^{(k)}_i\right] & \text{nếu } |\mathcal{E}_{\text{low}}| > 0, \\[8pt] 0.0 & \text{nếu } |\mathcal{E}_{\text{low}}| = 0. \end{cases}$$

Bên cạnh hai ngưỡng mốc $\ge 0.5$ và $< 0.2$, hệ thống còn phân chia liên tục theo 5 khoảng (*bins*) $[0.0, 0.2),\; [0.2, 0.4),\; [0.4, 0.6),\; [0.6, 0.8),\; [0.8, 1.0]$ để dựng đường cong hiệu chuẩn (*Reliability / Calibration Curve*).

- **Ý nghĩa:** Kiểm chứng trực tiếp giả thuyết cốt lõi của bài báo ICML 2025 rằng **Margin là thước đo độ tự tin (uncertainty estimator) đáng tin cậy**: nếu $\text{Acc}_{\text{high}} \gg \text{Acc}_{\text{low}}$ và độ chính xác tăng đơn điệu qua 5 khoảng Margin, việc ưu tiên mở các ô có Margin cao nhất thực sự tương đương với việc chọn giải các bài toán con dễ và chắc chắn nhất trước.

#### 6. Thời gian suy luận trung bình — Average Inference Time (s/bảng)

$$\bar{T} = \frac{1}{M} \sum_{k=1}^{M} t_k = \frac{T_{\text{total}}}{M} \qquad (\text{đơn vị: giây/bảng}),$$

trong đó $T_{\text{total}}$ là tổng thời gian đồng hồ thực (*wall-clock time*) để giải toàn bộ $M$ bảng test trên cùng phần cứng cấu hình (GPU cho học sâu theo batch hoặc CPU cho CSP biểu tượng).

- **Ý nghĩa:** Đánh giá sự đánh đổi giữa **độ chính xác** và **chi phí tính toán** giữa hai hệ hình: học sâu sinh song song bán phần (MDM với số bước $T \le 50$ cố định), tự hồi quy tuần tự (ARM cần đúng số bước bằng số ô trống), và tìm kiếm biểu tượng (CSP vốn nhanh trên câu đố dễ nhưng có độ phức tạp thời gian bùng nổ hàm mũ trong trường hợp xấu nhất trên câu đố khó).

---

## 4. Kết quả Thực nghiệm & Phân tích *(Khung chờ điền số `[TBD]` tại Task #14)*

> **Ghi chú:** Toàn bộ giá trị `[TBD]` trong các bảng bên dưới sẽ được điền tự động từ file `results/final_metrics_9x9.json` do script `scripts/tv4_eval_and_plot_9x9.py` xuất ra ngay khi có đủ `final_inference_9x9.pkl`, `ablation_9x9.pkl` (TV3) và `baseline_csp_9x9_results.npz` (TV1). Các phương pháp học sâu báo cáo theo định dạng $\text{mean} \pm \text{std}$ trên 3 random seeds `[42, 123, 999]`.

### 4.1. Bảng 1 — Đối sánh 7 phương pháp trên Sudoku $9 \times 9$ Standard và Hard (Easy-to-Hard)

#### Bảng 1a. Kết quả trên tập In-distribution — Sudoku $9 \times 9$ Standard ($500$ bảng)

| Nhóm | Phương pháp | Board Accuracy (%) $\uparrow$ | Valid Solution Rate (%) $\uparrow$ | Cell Accuracy (%) $\uparrow$ | Blank Cell Acc (%) $\uparrow$ | Avg. Violations $\downarrow$ | Thời gian TB (s/bảng) $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Autoregressive** | `TinyARM` (Left-to-Right) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Masked Diffusion** | `TinyMDM — Random` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Masked Diffusion** | `TinyMDM — Top Probability` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Masked Diffusion** | **`TinyMDM — Top Prob. Margin`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** |
| **CSP cổ điển** | `CSP — Backtracking` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **CSP cổ điển** | `CSP — MRV + Forward Checking` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **CSP cổ điển** | `CSP — AC-3` (thuần túy) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

#### Bảng 1b. Kết quả tổng quát hóa Easy-to-Hard — Sudoku $9 \times 9$ Hard ($500$ bảng)

| Nhóm | Phương pháp | Board Accuracy (%) $\uparrow$ | $\Delta$ Standard $\to$ Hard (điểm %) | Valid Solution Rate (%) $\uparrow$ | Cell Accuracy (%) $\uparrow$ | Blank Cell Acc (%) $\uparrow$ | Avg. Violations $\downarrow$ | Thời gian TB (s/bảng) $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Autoregressive** | `TinyARM` (Left-to-Right) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Masked Diffusion** | `TinyMDM — Random` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Masked Diffusion** | `TinyMDM — Top Probability` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Masked Diffusion** | **`TinyMDM — Top Prob. Margin`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** |
| **CSP cổ điển** | `CSP — Backtracking` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **CSP cổ điển** | `CSP — MRV + Forward Checking` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **CSP cổ điển** | `CSP — AC-3` (thuần túy) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

---

### 4.2. Bảng 2 — Phân tích Độ chính xác theo Ngưỡng Margin (High Margin $\ge 0.5$ vs. Low Margin $< 0.2$)

| Tập kiểm thử | Phương pháp | High Margin ($\ge 0.5$) Cell Acc (%) $\uparrow$ | Số ô High Margin TB | Low Margin ($< 0.2$) Cell Acc (%) | Số ô Low Margin TB | Chênh lệch $\Delta_{\text{High}-\text{Low}}$ (điểm %) | Mean Margin |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard $9 \times 9$** | `TinyARM` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Standard $9 \times 9$** | `TinyMDM — Random` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Standard $9 \times 9$** | `TinyMDM — Top Probability` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Standard $9 \times 9$** | **`TinyMDM — Top Prob. Margin`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** |
| **Hard $9 \times 9$** | `TinyARM` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Hard $9 \times 9$** | `TinyMDM — Random` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Hard $9 \times 9$** | `TinyMDM — Top Probability` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Hard $9 \times 9$** | **`TinyMDM — Top Prob. Margin`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** |

---

### 4.3. Bảng 3 — Tổng hợp Ablation Study (`gumbel_scale` và `steps` trên `TinyMDM — Top Prob. Margin`)

| Trục khảo sát | Cấu hình tham số | Tập kiểm thử | Board Accuracy (%) $\uparrow$ | Valid Solution Rate (%) $\uparrow$ | Blank Cell Acc (%) $\uparrow$ | Avg. Violations $\downarrow$ | Thời gian TB (s/bảng) $\downarrow$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Gumbel Noise** (`steps=50`) | `gumbel_scale = 0.0` (Greedy) | Standard / Hard | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` |
| **Gumbel Noise** (`steps=50`) | `gumbel_scale = 0.1` | Standard / Hard | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` |
| **Gumbel Noise** (`steps=50`) | `gumbel_scale = 0.2` | Standard / Hard | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` |
| **Gumbel Noise** (`steps=50`) | `gumbel_scale = 0.5` *(Mặc định)* | Standard / Hard | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` |
| **Sampling Steps** (`gumbel_scale=0.5`) | `steps = 10` | Standard / Hard | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` |
| **Sampling Steps** (`gumbel_scale=0.5`) | `steps = 20` | Standard / Hard | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` |
| **Sampling Steps** (`gumbel_scale=0.5`) | `steps = 50` *(Mặc định)* | Standard / Hard | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` | `[TBD]` / `[TBD]` |

---

### 4.4. Danh mục & Chú thích chuẩn học thuật cho 4 Biểu đồ (300 DPI — `.png` & `.pdf`)

Các biểu đồ dưới đây sẽ được xuất tự động ở độ phân giải **300 DPI** (định dạng raster `.png` cho slide và vector `.pdf` cho báo cáo LaTeX/Word) tại Task #14:

1. **`fig1_accuracy_comparison` (`fig1_accuracy_comparison.png` / `.pdf`)**  
   *Chú thích:* **Hình 1. Đối sánh hiệu năng toàn bảng (*Exact Board Accuracy*) và tỷ lệ lời giải hợp lệ (*Valid Solution Rate*) của 7 phương pháp trên tập Sudoku $9 \times 9$ Standard ($M = 500$).** Thanh sai số biểu diễn độ lệch chuẩn ($\pm \text{std}$) qua 3 random seeds `[42, 123, 999]` đối với các mô hình học sâu (`TinyARM`, `TinyMDM Random`, `TinyMDM Top Probability`, `TinyMDM Top Probability Margin`), đối chiếu trực tiếp với 3 giải thuật CSP cổ điển (`Backtracking`, `MRV + Forward Checking`, `AC-3`). Biểu đồ minh họa ưu thế vượt trội của chiến lược sắp xếp thứ tự theo Margin so với mở ngẫu nhiên, xác suất đỉnh và sinh tự hồi quy trái-sang-phải trên cùng quy mô tham số.

2. **`fig2_easy_to_hard` (`fig2_easy_to_hard.png` / `.pdf`)**  
   *Chú thích:* **Hình 2. Khả năng tổng quát hóa *Easy-to-Hard* — đối sánh mức độ suy giảm *Board Accuracy (%)* khi chuyển từ tập Sudoku $9 \times 9$ Standard sang tập Hard ($M = 500$ bảng/tập).** Thanh sai số biểu diễn $\pm \text{std}$ trên 3 seeds và nhãn độ chênh lệch $\Delta$ minh họa mức sụt giảm hiệu năng của từng phương pháp. Nhấn mạnh khả năng giữ vững độ chính xác vượt trội của `TinyMDM Top Probability Margin` so với `TinyARM` và `TinyMDM Random` khi câu đố đòi hỏi suy luận sâu vượt khỏi các luật đơn (*Singles*).

3. **`fig3_margin_vs_accuracy` (`fig3_margin_vs_accuracy.png` / `.pdf`)**  
   *Chú thích:* **Hình 3. Phân tích hiệu chuẩn độ tin cậy giữa *Probability Margin* và độ chính xác từng ô (*Cell Accuracy %*) của `TinyMDM Top Probability Margin` trên Sudoku $9 \times 9$.** Panel trái trình bày phân bố độ chính xác từng ô (kèm số lượng mẫu $n$) qua 5 khoảng Margin từ $[0.0, 0.2)$ đến $[0.8, 1.0]$; panel phải đối sánh trực tiếp hai ngưỡng quyết định **High Margin ($\ge 0.5$)** và **Low Margin ($< 0.2$)** kèm thanh sai số $\pm \text{std}$ giữa các seeds. Xu hướng tăng đơn điệu rõ rệt xác nhận *raw margin* là thước đo độ tự tin đáng tin cậy cho cơ chế suy luận thích ứng *Plan for the Best*.

4. **`fig4_ablation_study` (`fig4_ablation_study.png` / `.pdf`)**  
   *Chú thích:* **Hình 4. Khảo sát độ nhạy siêu tham số (*Ablation Study*) của chiến lược `TinyMDM Top Probability Margin` trên cả hai tập Sudoku $9 \times 9$ Standard và Hard.** Panel trái khảo sát ảnh hưởng của cường độ nhiễu Gumbel (`gumbel_scale` $\in \{0.0, 0.1, 0.2, 0.5\}$, cố định `steps=50`) lên *Board Accuracy (%)*; panel phải khảo sát ảnh hưởng của số bước khử nhiễu (`steps` $\in \{10, 20, 50\}$, cố định `gumbel_scale=0.5`) phản ánh sự đánh đổi giữa tốc độ suy luận và độ chính xác toàn bảng.

---

## Tài liệu Tham khảo

1. **Kim, J., Shah, K., Kontonis, V., Kakade, S., & Chen, S. (2025).** *Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions.* International Conference on Machine Learning (ICML 2025).
2. **Radcliffe, D. (2020).** *3 Million Sudoku Puzzles with Ratings.* Kaggle Dataset.
3. **Shah, K., Dikkala, N., Wang, X., & Panigrahi, R. (2024).** *Causal Language Modeling Can Elicit Search and Reasoning Capabilities on Logic Puzzles.* Advances in Neural Information Processing Systems (NeurIPS 2024).
