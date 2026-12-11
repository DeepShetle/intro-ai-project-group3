# BẢN NHÁP BÁO CÁO CUỐI KỲ — PHẦN PHƯƠNG PHÁP SUY LUẬN & THIẾT LẬP THỰC NGHIỆM (TV3)

> **Phạm vi tài liệu:** Phần 1 của Task #10 — Đóng góp chuyên môn của Thành viên 3 (TV3) cho Báo cáo Cuối kỳ môn *Introduction to AI*.  
> **Module đối chiếu:** `src/inference.py` (Nhánh `branch-tv3-inference`).

---

## 2.1. Cơ chế Huấn luyện ARM vs. Order-Agnostic MDM

### 2.1.1. Mô hình Tự hồi quy (Autoregressive Model — ARM)

Mô hình tự hồi quy (**ARM**) mô hình hóa phân phối đồng thời của chuỗi dữ liệu $x_0 = (x_0^1, x_0^2, \dots, x_0^L)$ theo quy tắc nhân xác suất với một **thứ tự sinh cố định** từ trái sang phải (*left-to-right causal ordering*):

$$p_\theta^{\text{ARM}}(x_0 \mid x_{\text{quiz}}) = \prod_{i=1}^{L} p_\theta(x_0^i \mid x_{\text{quiz}}, x_0^{1}, \dots, x_0^{i-1})$$

Trong bài toán giải đố Sudoku, toàn bộ bảng đề bài $x_{\text{quiz}}$ được đưa vào làm tiền tố (*prefix*), và mô hình sử dụng mặt nạ nhân quả (*causal attention mask*) để tối ưu hóa hàm mất mát Cross-Entropy trên từng vị trí kế tiếp theo thứ tự cố định $1 \to L$. Tuy nhiên, ràng buộc thứ tự trái-sang-phải khiến ARM không thể linh hoạt lựa chọn những ô có độ chắc chắn cao nhất ở giữa hoặc cuối bảng để giải trước, dễ gặp hiện tượng tích lũy sai số (*error accumulation*) khi các ô đầu bảng có tính bất định cao.

### 2.1.2. Quá trình Nhiễu thuận, Quá trình Ngược và Hàm mất mát của MDM

Ngược lại với ARM, Mô hình Khuếch tán Mặt nạ (**Masked Diffusion Model — MDM**) là mô hình sinh **không phụ thuộc thứ tự** (*order-agnostic generative model*).

1. **Quá trình nhiễu thuận (*Forward Process*):**  
   Cho bảng lời giải gốc $x_0 \in \{1, \dots, N\}^L$ và mức nhiễu liên tục $t \in [0, 1]$ tương ứng với lịch trình giữ token $\alpha_t \in [0, 1]$ (với $\alpha_0 = 1, \alpha_1 = 0$). Tại thời điểm $t$, mỗi token $x_0^i$ được giữ nguyên hoặc bị che thành token đặc biệt `[MASK]` (ký hiệu là $0$) một cách **độc lập** theo phân phối:

   $$q_{t|0}(x_t \mid x_0) = \prod_{i=1}^{L} q_{t|0}(x_t^i \mid x_0^i), \quad \text{trong đó } q_{t|0}(x_t^i \mid x_0^i) = \begin{cases} \alpha_t & \text{nếu } x_t^i = x_0^i, \\ 1 - \alpha_t & \text{nếu } x_t^i = \text{[MASK]}. \end{cases}$$

2. **Quá trình ngược (*Reverse Process*) và Mạng khử nhiễu không phụ thuộc thời gian:**  
   Với $0 \le s < t \le 1$, phân phối chuyển trạng thái ngược chính xác $q_{s|t}(x_s \mid x_t, x_0)$ được xấp xỉ bằng cách thay $x_0$ bởi dự đoán của mạng nơ-ron Transformer hai chiều (*Bidirectional Transformer*). Do số lượng token `[MASK]` hiện diện trong $x_t$ đã ngầm mã hóa mức nhiễu $t$, kiến trúc sử dụng mạng khử nhiễu **không phụ thuộc thời gian** (*time-embedding-free denoising network*) $p_\theta(\cdot \mid x_t)$:

   $$p_\theta(x_s^i \mid x_t) = \begin{cases} \mathbf{1}[x_s^i = x_t^i] & \text{nếu } x_t^i \neq \text{[MASK]}, \\ \frac{\alpha_s - \alpha_t}{1 - \alpha_t} \, p_\theta(x_0^i = x_s^i \mid x_t) & \text{nếu } x_t^i = \text{[MASK] và } x_s^i \neq \text{[MASK]}, \\ \frac{1 - \alpha_s}{1 - \alpha_t} & \text{nếu } x_t^i = \text{[MASK] và } x_s^i = \text{[MASK]}. \end{cases}$$

3. **Hàm mất mát huấn luyện Cross-Entropy ($\mathcal{L}_\theta$):**  
   MDM được huấn luyện bằng cách cực tiểu hóa cận trên biến phân (*ELBO*), quy về tổng Cross-Entropy có trọng số chỉ tính trên các vị trí đang bị che ($x_t^i = \text{[MASK]}$):

   $$\mathcal{L}_\theta = \mathbb{E}_{t \sim \mathcal{U}(0, 1), \, x_0, \, x_t \sim q_{t|0}(\cdot \mid x_0)} \left[ -\frac{1}{t} \sum_{i : x_t^i = \text{[MASK]}} \log p_\theta(x_0^i \mid x_t) \right].$$

### 2.1.3. Proposition 2.1 và Cơ chế *"Train for the Worst"*

Theo **Proposition 2.1** trong nghiên cứu của Kim et al. (ICML 2025), hàm mục tiêu huấn luyện $\mathcal{L}_\theta$ của MDM tương đương về mặt toán học với việc huấn luyện một mô hình tự hồi quy bất kỳ thứ tự (*any-order autoregressive model*) lấy kỳ vọng đều trên **toàn bộ $L!$ hoán vị** $\pi \in S_L$ của thứ tự sinh:

$$\mathcal{L}_\theta \equiv \mathbb{E}_{\pi \sim \mathcal{U}(S_L)} \left[ -\sum_{k=1}^{L} \log p_\theta\left(x_0^{\pi(k)} \;\middle|\; x_0^{\pi(<k)}\right) \right].$$

**Ý nghĩa đối với bài toán Sudoku (*Train for the Worst*):**
- Vì phải học đồng thời trên toàn bộ $L!$ hoán vị, MDM phải đối mặt với **tổ hợp hàm mũ các bài toán điền khuyết con** (*exponentially many infilling subproblems*).
- Trong tập các bài toán con này, độ khó phân bố **cực kỳ mất cân bằng**: có những bài toán con rất dễ (ví dụ ô chỉ còn 1 ứng viên duy nhất theo ràng buộc hàng/cột/khối) và có những bài toán con cực kỳ khó (đòi hỏi suy luận đa bước hoặc gần như không thể xác định đơn trị từ trạng thái hiện tại).
- Việc ép mô hình *Train for the Worst* trong giai đoạn huấn luyện tạo ra nền tảng biểu diễn hai chiều mạnh mẽ, nhưng nếu ở giai đoạn suy luận ta mở khóa các ô một cách ngẫu nhiên, mô hình sẽ bị rơi vào các bài toán con khó và sụp đổ độ chính xác. Đây chính là động lực để tái công thức hóa bước suy luận thành chiến lược **Adaptive Inference (*Plan for the Best*)**.

---

## 2.2. Tái công thức hóa Suy luận MDM (Vanilla vs. Adaptive Inference)

### 2.2.1. Phân tách Bước Lấy mẫu Ngược thành 2 Giai đoạn

Trong quá trình giải mã ngược từ $x_t$ sang $x_s$, Kim et al. (ICML 2025) tái công thức hóa bước chuyển trạng thái thành 2 bước tường minh:

- **Bước (a) — Chọn tập vị trí mở khóa (*Token Ordering*):**  
  Sử dụng hàm đánh giá thứ tự (*ordering oracle*) $\mathcal{F}(\theta, x_t)$ để chọn ra tập $S \subseteq \{i : x_t^i = \text{[MASK]}\}$ gồm đúng $K$ vị trí có độ tin cậy cao nhất:

  $$S = \mathcal{F}(\theta, x_t), \qquad |S| = K = \left(\text{số token đang bị mask trong } x_t\right) \times \frac{\alpha_s - \alpha_t}{1 - \alpha_t}.$$

  Khi sử dụng lịch trình giảm tuyến tính (*linear schedule*) với tổng cộng $T$ bước suy luận (`actual_steps`), tại bước thứ $t_{\text{step}}$ (tính từ $0$), số lượng token cần mở khóa được tính tương đương là:

  $$K = \max\!\left(1, \, \text{round}\!\left(\frac{\text{num\_masked}}{T - t_{\text{step}}}\right)\right)$$

  và mở khóa toàn bộ các ô còn lại ở bước cuối cùng ($T - t_{\text{step}} \le 1$).

- **Bước (b) — Lấy mẫu giá trị token (*Token Sampling*):**  
  Tại các vị trí $i \in S$ vừa được chọn, giá trị điền vào được lấy mẫu theo phân phối dự đoán của mô hình (sau khi đã chặn xác suất token `[MASK] = 0`):

  $$x_s^i \sim p_\theta(x^i \mid x_t) \quad (\text{cài đặt qua } \texttt{torch.multinomial}).$$

  **Lý do sử dụng lấy mẫu xác suất (`multinomial`) thay vì `argmax` thuần:** Trong các bài toán sinh cấu trúc rời rạc nhiều bước, việc lấy mẫu `multinomial` đảm bảo tính đúng đắn về mặt xác suất của quá trình khuếch tán ngược (*reverse diffusion sampling*), tránh hiện tượng suy biến tất định (*deterministic mode collapse*) khi đánh giá sự đa dạng của các quỹ đạo giải mã, đồng thời phản ánh trung thực sự chênh lệch chất lượng giữa các chiến lược chọn vị trí (*Random* vs. *Top Probability* vs. *Margin*) mà không bị hiệu ứng chạm trần nhân tạo.

### 2.2.2. Đối sánh Toán học & Trực giác 3 Chiến lược Chọn Vị trí $\mathcal{F}(\theta, x_t)$

Gọi $g_i \sim \text{Gumbel}(0, 1)$ là nhiễu Gumbel chuẩn độc lập và $\gamma \ge 0$ (`gumbel_scale`) là hệ số điều chỉnh mức độ ngẫu nhiên khám phá (*exploration*):

1. **Random (Vanilla MDM):**
   $$\text{score}_i = u_i \sim \mathcal{U}(0, 1).$$
   - *Đặc điểm:* Chọn ngẫu nhiên đều trên tập các ô đang bị `[MASK]`, không tận dụng thông tin độ tự tin từ mạng $p_\theta$.
   - *Hạn chế:* Rất dễ mở nhầm các ô đang có độ bất định cao ở các bước đầu; một dự đoán sai sớm sẽ lan truyền mâu thuẫn qua cơ chế chú ý hai chiều (*error accumulation*), làm hỏng toàn bộ bảng Sudoku ở các bước sau.

2. **Top Probability:**
   $$\text{score}_i = \max_{j \in \{1, \dots, N\}} p_\theta(x^i = j \mid x_t) + \gamma \cdot g_i.$$
   - *Đặc điểm:* Ưu tiên mở khóa ô có xác suất lớn nhất cao nhất.
   - *Điểm yếu cốt lõi:* Chỉ nhìn vào giá trị $\max_j p_\theta$ không phân biệt được giữa một ô **thực sự chắc chắn** và một ô **đang phân vân giữa 2 phương án cạnh tranh**. Ví dụ, nếu tại ô $i$ mô hình dự đoán số `3` với xác suất $0.49$ và số `7` với xác suất $0.48$ (tổng xác suất dồn vào 2 ứng viên xấp xỉ nhau), `Top Probability` vẫn gán điểm tin cậy là $0.49$ — có thể cao hơn một ô khác có phân phối $(0.47, 0.08, \dots)$ dù ô thứ hai rõ ràng ít mơ hồ hơn về mặt tương đối.

3. **Top Probability Margin (Adaptive Inference — *Plan for the Best*):**
   $$\text{score}_i = \left| p_\theta(x^i = j_1 \mid x_t) - p_\theta(x^i = j_2 \mid x_t) \right| + \gamma \cdot g_i,$$
   trong đó $j_1, j_2$ lần lượt là hai nhãn có xác suất dự đoán cao nhất và cao thứ hai tại vị trí $i$ (sau khi loại bỏ `[MASK]`).
   - *Cơ chế Plan for the Best:* Hiệu số $p_1 - p_2$ (*margin*) đo trực tiếp **khoảng cách quyết định** giữa phương án tốt nhất và đối thủ cạnh tranh gần nhất. Trong ví dụ trên ($0.49$ vs. $0.48$), `Margin` chỉ đạt $0.01$ — lập tức nhận diện ô đang có sự phân vân cao và chủ động né tránh bài toán con khó này, nhường lượt mở khóa cho các ô có khoảng cách xác suất áp đảo (ví dụ $0.90 - 0.05 = 0.85$). Việc cộng thêm nhiễu Gumbel $\gamma \cdot g_i$ giúp tránh kẹt vào các thứ tự mở cố định kém tối ưu ở những ô có margin xấp xỉ nhau.
   - *Liên hệ trực quan với CSP (Introduction to AI):* Chiến lược `Top Probability Margin` tương đồng trực tiếp với heuristic **MRV (*Minimum Remaining Values*)** trong thuật toán thỏa mãn ràng buộc cổ điển (CSP). Nếu MRV chọn biến có *ít giá trị hợp lệ còn lại nhất trong miền (domain)* để giảm hệ số nhánh tìm kiếm, thì Margin chọn ô mà *mạng nơ-ron cô lập được một ứng viên vượt trội so với phần còn lại*, thu hẹp nhanh không gian ràng buộc cho toàn bảng Sudoku ở các bước tiếp theo.

---

## 3.2. Thiết lập Suy luận & Khung Ablation của Nhóm

### 3.2.1. Chi tiết Cài đặt trong `src/inference.py`

Module suy luận của TV3 trong `src/inference.py` hiện thực hóa đầy đủ các thuật toán theo chuẩn Hợp đồng Dữ liệu (*Data Contract*) của nhóm:

- **Hàm `sample_gumbel(shape, device="cpu", eps=1e-10)`:** Sinh nhiễu phân phối Gumbel chuẩn bằng công thức nghịch đảo $-\ln(-\ln(U + \epsilon) + \epsilon)$ với $U \sim \mathcal{U}(0, 1)$.
- **Hàm `compute_k_unmask(num_masked, step_idx, actual_steps, schedule="linear")`:** Tính số lượng ô $K$ cần mở khóa tại mỗi bước theo lịch trình tuyến tính, đảm bảo $K \in [1, \text{num\_masked}]$ và giải phóng toàn bộ ô còn lại ở bước cuối.
- **Hàm `adaptive_decode(model, quiz_1d, strategy="margin", steps=50, gumbel_scale=0.0, device="cpu", sampling_mode="multinomial")`:**
  - Chạy trong ngữ cảnh `@torch.no_grad()` và `model.eval()`.
  - Số bước giải mã thực tế `actual_steps = min(steps, initial_masks)` (mặc định `steps=50`).
  - Tại mỗi bước: ép `logits[:, 0] = -1e9` để **triệt tiêu hoàn toàn** xác suất dự đoán lại token `[MASK] = 0` (đồng thời ép `-1e9` cho các token $> N$ nếu kích thước từ điển lớn hơn $N+1$), sau đó tính `probs = torch.softmax(logits, dim=-1)` và lấy `top2` bằng `torch.topk(probs, k=2, dim=-1)`.
  - Tính điểm chọn vị trí `scores` chỉ trên tập các ô đang bị che (`x_t == 0`) tương ứng 3 chiến lược `'random'`, `'top_prob'`, `'margin'`.
  - Hỗ trợ cả hai chế độ lấy mẫu token (`sampling_mode="argmax"` và `sampling_mode="multinomial"`).
  - Ghi nhận lịch sử từng bước vào `step_history` với đúng 5 khóa chuẩn (`step`, `unmasked_indices`, `values`, `margins`, `board_state`), trong đó khóa `"margins"` luôn lưu **raw margin** (`top1_prob - top2_prob` **trước khi** cộng nhiễu Gumbel, làm tròn 4 chữ số thập phân) để phục vụ phân tích tương quan độ tự tin chính xác.
- **Hàm `arm_decode(model, quiz_1d, device="cpu", sampling_mode="argmax")`:**
  - Phục vụ đối sánh với mô hình tự hồi quy `TinyARM`.
  - Duyệt tuần tự từng vị trí `pos` từ $0 \to L - 1$. Với `TinyARM` được huấn luyện trên chuỗi ghép `[quiz, partial_solution]` (độ dài tối đa $2L$), hàm đưa `quiz_1d` làm tiền tố ban đầu, nối tiếp các ô đã biết sẵn, và tại các ô `[MASK]` lấy phân phối xác suất tại token cuối cùng để dự đoán, ghi nhận `step_history` theo cùng chuẩn 5 khóa.

### 3.2.2. Phân tích Hiện tượng Chạm trần (*Ceiling Effect*) ở Pilot $6 \times 6$

Trong giai đoạn Pilot trên lưới Sudoku $6 \times 6$ (`sudoku_pilot.npz`, checkpoint `mdm_pilot_best.pt` đạt `val_loss = 0.0398`), kết quả đánh giá trên 200 bảng kiểm thử cho thấy:

| Phương pháp | Board Accuracy (Trung bình 3 seeds) | Cell Accuracy (Trung bình 3 seeds) |
| :--- | :---: | :---: |
| **CSP AC-3** *(Baseline cổ điển)* | **100.00%** | 100.00% |
| **MDM - Random** | 99.33% | 99.87% |
| **MDM - Top Probability** | **99.83%** | 99.97% |
| **MDM - Top Prob. Margin** | **99.83%** | 99.97% |

**Nhận xét khoa học:** Dù `MDM-Margin` và `MDM-Top Prob` đã vượt `MDM-Random` (đặc biệt ở các mẫu *Gold Demo* như mẫu số `68`, `69`, `137` nơi Margin đúng $100\%$ còn Random sai), không gian tìm kiếm của Sudoku $6 \times 6$ quá nhỏ khiến mô hình Transformer `TinyMDM` ($4.76\text{M}$ tham số) dễ dàng hội tụ gần như bão hòa ($\approx 99.3\% - 99.8\%$). Hiện tượng **chạm trần (*Ceiling Effect*)** này làm lu mờ khoảng cách hiệu năng thực sự giữa các chiến lược giải mã thích ứng.

Do đó, nhóm nâng cấp toàn bộ thực nghiệm chính thức lên bộ **Sudoku $9 \times 9$** trích xuất từ bộ dữ liệu 3 triệu câu đố của Radcliffe (2020), phân tách thành 2 tập kiểm thử độc lập theo chuẩn độ khó của Shah et al. (2024):
- **`Standard` (`test_9x9_standard.npz` — 500 bảng):** Tập các câu đố giải được bằng 7 chiến lược suy luận logic cố định, có nghiệm duy nhất.
- **`Hard` (`test_9x9_hard.npz` — 500 bảng):** Tập các câu đố khó đòi hỏi suy luận sâu hơn hoặc bắt buộc quay lui (*backtracking*), giúp kiểm chứng khả năng tổng quát hóa *Easy-to-Hard* và bộc lộ rõ sự khác biệt giữa `Random`, `Top Prob`, `Margin` và `ARM`.

### 3.2.3. Thiết kế Thực nghiệm & Khung Ablation Study $9 \times 9$

1. **Thực nghiệm chính thức (`run_final_9x9_experiment` — Task #11):**
   - Đánh giá 4 phương pháp học sâu (`TinyARM` $4.79\text{M}$ tham số và `TinyMDM` $4.76\text{M}$ tham số với 3 chiến lược `random`, `top_prob`, `margin` tại cấu hình tối ưu `steps=50`, `gumbel_scale=0.0`, `sampling_mode="multinomial"`) trên cả 2 tập `Standard` và `Hard` (mỗi tập 500 bảng, không xáo trộn).
   - Chạy lặp lại qua **3 random seeds cố định `[42, 123, 999]`** để tính trung bình ($\text{mean}$) và độ lệch chuẩn ($\text{std}$), đối sánh ghép cặp trực tiếp với 3 giải thuật CSP của TV1 (`Backtracking`, `MRV + Forward Checking`, `AC-3`). Số liệu đồng bộ trực tiếp từ `results/final_metrics_9x9.json`:

   | Phương pháp | Standard — Board Acc (%) | Standard — Cell Acc (%) | Hard — Board Acc (%) | Hard — Cell Acc (%) |
   | :--- | :---: | :---: | :---: | :---: |
   | `TinyARM` ($4.79\text{M}$, Left-to-Right) | `0.00 ± 0.00` | `60.38 ± 0.00` | `0.00 ± 0.00` | `58.91 ± 0.00` |
   | `TinyMDM — Random` ($4.76\text{M}$) | `4.80 ± 1.57` | `71.23 ± 0.56` | `1.87 ± 0.68` | `66.73 ± 0.25` |
   | `TinyMDM — Top Probability` ($4.76\text{M}$) | `96.20 ± 0.33` | `99.00 ± 0.06` | `47.80 ± 0.65` | `83.85 ± 0.29` |
   | **`TinyMDM — Top Prob. Margin`** ($4.76\text{M}$) | **`96.27 ± 0.47`** | **`98.99 ± 0.17`** | **`45.67 ± 0.25`** | **`83.05 ± 0.11`** |

2. **Khảo sát Siêu tham số (`run_ablation_9x9` — Task #12):**
   - Thực hiện trên cùng checkpoint `mdm_9x9_best.pt` ($4.76\text{M}$ tham số) với chiến lược `margin` (`sampling_mode="multinomial"`, tại `seed=42`) trên cả 2 tập `Standard` và `Hard`:
     - **Khảo sát hệ số nhiễu Gumbel (`gumbel_scale`):** Thử nghiệm các mức $\gamma \in \{0.0, 0.1, 0.2, 0.5\}$ với `steps=50` cố định để đánh giá sự đánh đổi giữa khai thác tham lam ($\gamma = 0.0$) và khám phá nhiễu ($\gamma = 0.5$).
     - **Khảo sát số bước giải mã (`steps`):** Thử nghiệm các mức $T \in \{10, 20, 50\}$ với `gumbel_scale=0.0` cố định để phân tích đánh đổi giữa tốc độ suy luận (*solve time*) và độ chính xác toàn bảng (*Board Accuracy*).

   | Tham số khảo sát | Giá trị | Standard — Board Acc (%) | Hard — Board Acc (%) | Thời gian TB (Std / Hard, s/bảng) |
   | :--- | :---: | :---: | :---: | :---: |
   | `gumbel_scale` (`steps=50`) | **`0.0`** *(Tối ưu)* | **`95.80`** | **`47.00`** | `0.0439 / 0.0418` |
   | `gumbel_scale` (`steps=50`) | `0.1` | `73.20` | `34.60` | `0.0498 / 0.0501` |
   | `gumbel_scale` (`steps=50`) | `0.2` | `38.60` | `19.40` | `0.0500 / 0.0504` |
   | `gumbel_scale` (`steps=50`) | `0.5` | `12.40` | `5.40` | `0.0499 / 0.0491` |
   | `steps` (`gumbel_scale=0.0`) | `10` | `76.60` | `18.20` | `0.0115 / 0.0095` |
   | `steps` (`gumbel_scale=0.0`) | `20` | `90.40` | `32.20` | `0.0211 / 0.0198` |
   | `steps` (`gumbel_scale=0.0`) | **`50`** *(Tối ưu)* | **`95.80`** | **`47.00`** | `0.0439 / 0.0418` |

---

## Tài liệu Tham khảo

1. **Kim, J., Shah, K., Kontonis, V., Kakade, S., & Chen, S. (2025).** *Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions.* International Conference on Machine Learning (ICML 2025).
2. **Ye, J., Gao, J., Gong, S., Zheng, L., Jiang, X., Li, Z., & Kong, L. (2024).** *Beyond Autoregression: Discrete Diffusion for Complex Reasoning and Planning.* arXiv preprint arXiv:2410.14157.
3. **Radcliffe, D. (2020).** *3 Million Sudoku Puzzles with Ratings.* Kaggle Dataset.
4. **Shah, K., Dikkala, N., Wang, X., & Panigrahi, R. (2024).** *Causal Language Modeling Can Elicit Search and Reasoning Capabilities on Logic Puzzles.* Advances in Neural Information Processing Systems (NeurIPS 2024).
