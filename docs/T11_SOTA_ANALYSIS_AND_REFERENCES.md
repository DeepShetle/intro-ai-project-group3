# T11 — PHÂN TÍCH 3 LUẬN ĐIỂM SOTA 2025–2026, GHI CHÚ MINH BẠCH & TÀI LIỆU THAM KHẢO

- **Đề tài:** *Adaptive Inference trong Masked Diffusion Models cho Sudoku 9×9* — Nhóm 3 (Đại học Bách khoa Hà Nội, Trường CNTT&TT — HUST–SoICT)
- **Nguồn dữ liệu duy nhất (Single Source of Truth):** `results/sota_comparison_2025_2026.json` (T10 — 5/5 bài báo `VERIFIED`), `results/cross_dataset_metrics.json` (T08 — 5 bộ dữ liệu × 9 phương pháp), `results/final_metrics_9x9.json` (Radcliffe 9×9 + Ablation), `docs/T04_CROSS_DATASET_STATS.md` & `docs/T01_ZERO_SHOT_PROTOCOL.md`.

---

## Phần 1 — Ghi chú Minh bạch về Phương pháp luận Đối chiếu (Methodological Transparency Note)

> **Ghi chú phương pháp luận (đặt ngay dưới Bảng đối chiếu SOTA 6 dòng trong Báo cáo):**
> Để đảm bảo tính khách quan khoa học khi đặt kết quả của Nhóm 3 bên cạnh 5 công trình quốc tế giai đoạn 2025–2026, cần lưu ý rõ 4 khác biệt về thiết lập thực nghiệm:
> 1. **Quy mô tham số & mục tiêu huấn luyện:** Nhóm 3 xây dựng mô hình chuyên biệt gọn nhẹ (`TinyMDM 4.76M`, `TinyARM 4.79M`) huấn luyện từ đầu trên tập Radcliffe 9×9, khác với các mô hình ngôn ngữ lớn đa dụng (`Qwen3-8B`, `LLaDA-8B`, `Dream-7B` ở Bertolani et al., 2026; Zhou et al., 2026) hoặc `MDM 1B` (Xu et al., 2026). Do đó, đối chiếu tập trung vào **hiệu quả của cơ chế chọn thứ tự giải mã (*token ordering*)** và **tính kinh tế của thiết kế *Training-free***, không đánh đồng năng lực tổng quát đa nhiệm.
> 2. **Tập kiểm thử & độ tin cậy thống kê:** Các công trình sử dụng những tập mẫu Sudoku khác nhau; Nhóm 3 đánh giá toàn diện trên **5 bộ dữ liệu** (tổng `2,170` bảng), tách rõ **2 tập Radcliffe** (`Radcliffe Standard` nội miền và `Radcliffe Hard` *Easy-to-Hard*, mỗi tập 500 bảng) và **3 bộ *Zero-Shot* độc lập ngoài nguồn** (`Kaggle 1M` 500 bảng, `SATNet 9×9` 500 bảng, `Extreme` 170 bảng), đảm bảo **0% rò rỉ dữ liệu**, **100% đơn nghiệm** và chạy lặp **3 random seeds `[42, 123, 999]`** (`mean ± std`).
> 3. **Tham số phụ trợ (Policy / RL):** Phân tách rạch ròi giữa nhánh ***Training-free*** (Kim et al., 2025; Bertolani et al., 2026; Nhóm 3) và nhánh **huấn luyện thêm Policy / RL** (Mohamud et al., 2026; Zhou et al., 2026 — CORD `+0.53M`; Xu et al., 2026 — SAS dùng RL/GRPO).
> 4. **Phần cứng đo thời gian:** Thời gian suy luận 3 bộ mới được đo trên `NVIDIA L4 GPU` (CSP trên `Local CPU`), giữ tách biệt và không cộng gộp với thời gian đo trên `Colab GPU` của đợt Radcliffe cũ.

---

## Phần 2 — Phân tích Chuyên sâu 3 Luận điểm Nổi bật (Chương 4 Báo cáo)

### 2.1. Luận điểm 1 — Hiện tượng sụp đổ của mô hình tự hồi quy (ARM / Semi-AR) ở mọi quy mô do ràng buộc thứ tự cố định (*Fixed Left-to-Right Order & Error Cascade*)

Chuỗi bằng chứng thực nghiệm xuyên suốt ba bậc độ lớn tham số (`4.79M → 42M → 7B–8B`) hội tụ về một quy luật nhất quán: mô hình tự hồi quy nhân quả (*Autoregressive Model — ARM*) và cơ chế giải mã bán tuần tự (*Semi-AR*) thất bại mang tính hệ thống trên bài toán thỏa mãn ràng buộc Sudoku 9×9. Trên hệ thống của Nhóm 3, `TinyARM 4.79M` (cùng số lớp và độ rộng với `TinyMDM`, đạt *Val Loss* `0.1123` dưới *Teacher Forcing*) chỉ đạt `43.60 ± 0.00%` trên `Kaggle 1M` và `52.00 ± 0.00%` trên `SATNet 9×9` — hai tập đề tuyến tính dễ vốn có tới `100.00%` bảng giải kín bằng luật AC-3 thuần. Ngay khi chuyển sang các bộ đề đòi hỏi suy luận ràng buộc nhiều bước, `TinyARM` sụp đổ hoàn toàn về **`0.00 ± 0.00%`** trên cả `Radcliffe Standard` (Blank Cell Acc `43.41%`, `9.09` vi phạm/bảng), `Radcliffe Hard` (`41.22%`, `8.86` vi phạm) và `Extreme` (`35.67%`, `8.39` vi phạm).

Hiện tượng này không bắt nguồn từ việc thiếu dung lượng mô hình mà tái diễn y hệt ở quy mô lớn hơn nhiều lần: `ARM 42M` không học thứ tự (*w/o ordering*) của Kim et al. (ICML 2025) chỉ đạt **`9.73%`**; mô hình ngôn ngữ đa dụng 8 tỷ tham số `Qwen3-8B` trong khảo sát của Bertolani et al. (CLiC-it 2026) chỉ đạt **`8.0%`** (so với `75.00%` của `Dream-7B` DLM); và khi Zhou et al. (2026) áp đặt giải mã `Semi-AR` lên các DLM 7B–8B (`LLaDA-8B-Instruct`, `LLaDA-1.5-8B`, `Dream-7B`), độ chính xác Sudoku rơi xuống **`0.0%–0.4%`**. Nguyên nhân cốt lõi là **điểm nghẽn cấu trúc của thứ tự cố định từ trái sang phải (*Fixed Left-to-Right Order*)**: ARM bị cưỡng bức dự đoán các ô trống đầu bảng dù tại thời điểm đó chúng vẫn có độ bất định rất cao. Một quyết định sai ở giai đoạn *Rollout* lập tức đi vào ngữ cảnh điều kiện cho mọi bước kế tiếp, gây ra hiệu ứng **lan truyền lỗi dây chuyền (*Error Cascade*)**. Ngược lại, `TinyMDM` kết hợp *Adaptive Inference* giải phóng hoàn toàn nút thắt này bằng cách luôn mở các ô có biên tự tin cao nhất trước, biến cùng một bài toán từ thất bại `0.00%` thành `96.27%` (Standard) và `100.00%` (Kaggle/SATNet).

### 2.2. Luận điểm 2 — Ưu thế vượt trội và tính kinh tế của `TinyMDM 4.76M` *Training-free* không cần huấn luyện mạng Policy hay RL

Trong năm 2026, một xu hướng nghiên cứu nổi bật là gắn thêm mạng học thứ tự (*Learned Order Policy*) hoặc tối ưu hóa thứ tự giải mã bằng học tăng cường (*RL / GRPO*) nhằm cải thiện hiệu năng suy luận cho Masked Diffusion Models. Cụ thể, Mohamud et al. (ICLR 2026 Workshop) huấn luyện thêm mạng policy (`<50K` tham số) giúp nâng độ chính xác Sudoku lên `90.82%–93.75%`; Xu et al. (ICML 2026 — SAS) áp dụng RL/GRPO trên `MDM 1B` để nâng từ `82.0%` (*best heuristic*) lên `91.8%` (và `97.5%` khi tinh chỉnh thêm giai đoạn 2); trong khi Zhou et al. (2026 — CORD) bổ sung `+0.53M` tham số trainable (`5.39%` chi phí độ trễ) trên các DLM 7B–8B để đạt `36.1%–37.1%`.

Đối chiếu trong bối cảnh mô hình chuyên biệt Sudoku 9×9, `TinyMDM 4.76M` (Pre-LN) của Nhóm 3 sử dụng chiến lược *Top Probability Margin* hoàn toàn ***Training-free*** (`0` tham số policy bổ sung, `0` chi phí huấn luyện RL) nhưng đạt **`96.27 ± 0.47%`** trên `Radcliffe Standard` — vượt **`+6.78`** điểm % so với `MDM 6M` của Kim et al. (ICML 2025: `89.49%`), vượt **`+2.52`** điểm % so với `Learned Policy` cao nhất của Mohamud et al. (`93.75%`), và vượt **`+4.47`** điểm % so với `SAS` giai đoạn 1 của Xu et al. (`91.8%`) dù kích thước mô hình nhỏ hơn `~210×` so với `MDM 1B`. Đáng chú ý hơn, năng lực của `TinyMDM 4.76M` được kiểm chứng xuyên suốt phổ độ khó gồm **2 tập Radcliffe** (Standard nội miền & Hard *Easy-to-Hard*) và **3 bộ *Zero-Shot* độc lập ngoài nguồn**: đạt trần tuyệt đối **`100.00 ± 0.00%`** trên cả `Kaggle 1M` (500 bảng) và `SATNet 9×9` (500 bảng), duy trì **`45.67 ± 0.25%`** (`Top Prob`: `47.80 ± 0.65%`) trên `Radcliffe Hard` (500 bảng), và trên bài kiểm tra khắc nghiệt `Extreme` (170 bảng siêu khó, trung bình `60.85` ô trống, `AC-3 = 0.00%`), `MDM Margin` vẫn giải đúng hoàn toàn **`21.37 ± 1.69%`** — dẫn đầu toàn bộ nhóm học sâu (`Top Prob`: `20.59 ± 0.48%`, `Min Entropy`: `20.78 ± 1.54%`) và gấp **`54.5×`** so với `MDM Random` (`0.39 ± 0.28%`). Tuy nhiên, khoảng cách giữa `21.37%` của `TinyMDM` và `100.00%` của bộ giải biểu tượng `CSP MRV + FC` trên `Extreme` cũng phản ánh trung thực giới hạn của suy luận tiến thẳng không quay lui (*backtrack-free*) khi gặp các câu đố 17-clue đòi hỏi nhánh tìm kiếm sâu.

### 2.3. Luận điểm 3 — Khớp độc lập về cơ chế nhiễu Gumbel & hiệu năng của các tiêu chí chọn thứ tự với nhóm Yoshua Bengio (Mohamud et al., ICLR 2026 Workshop)

Một kết quả đối chiếu giàu giá trị học thuật là sự đồng thuận độc lập giữa thực nghiệm của Nhóm 3 và công trình *Adaptive Order Policies for Masked Diffusion* của nhóm Yoshua Bengio (Mohamud, Hasan, Ravanelli & Bengio, ReALM-GEN Workshop at ICLR 2026 / `arXiv:2606.00295`) trên hai khía cạnh cốt lõi của *Adaptive Inference*:

Thứ nhất, về **độ nhạy chí mạng của nhiễu Gumbel (*Gumbel Noise*)**: khác với cấu hình tham chiếu `gumbel_scale = 0.5` trong Phụ lục D.2 của Kim et al. (ICML 2025), nhóm Bengio chỉ ra rằng bật nhiễu Gumbel `0.5` khiến chiến lược `High Confidence` sụp mạnh từ `89.84%` (tắt nhiễu) xuống chỉ còn `18.26%` (`Δ = -71.58` điểm %). Kết quả này khớp hoàn toàn với thí nghiệm Ablation của Nhóm 3 trên `Radcliffe` (`seed = 42`): tăng `gumbel_scale` từ `0.0 → 0.5` làm độ chính xác sụp từ **`95.8% → 12.4%`** (`Δ = -83.4%`) trên Standard và **`47.0% → 5.4%`** (`Δ = -41.6%`) trên Hard. Trên 3 bộ *Zero-Shot* mới (`3 seeds`), bật `gumbel_scale = 0.5` cũng kéo hiệu năng giảm nhẹ trên tập dễ (`Kaggle`: `100.00% → 99.60%`, `SATNet`: `100.00% → 99.80%`) và sụp đổ toàn diện trên `Extreme` từ **`21.37 ± 1.69% → 0.39 ± 0.28%`** (`Δ = -20.98%`), rơi về ngang bằng `MDM Random` (`0.39%`). Về mặt toán học, do biên xác suất $M_i = p_{(1)} - p_{(2)}$ bị chặn chặt trong đoạn $[0, 1]$, việc cộng nhiễu Gumbel có độ lệch chuẩn $\sigma = \text{scale} \cdot \pi / \sqrt{6} \approx 0.64$ (tại `scale = 0.5`) đủ lớn để đảo lộn thứ hạng giữa các ô chắc chắn (*naked singles*) và các ô bất định cao, phá vỡ bản chất ưu tiên giống MRV.

Thứ hai, về **ưu thế của `Margin` so với `Entropy`**: Mohamud et al. ghi nhận `Margin` (`88.67%–91.53%`) vượt xa `Entropy` (`25.48 ± 0.15%`). Trong thực nghiệm đối chứng không nhiễu (`gumbel_scale = 0.0`) của Nhóm 3, `Min Shannon Entropy` đạt hiệu năng rất tốt trên các tập dễ (`100.00%` trên `Kaggle`/`SATNet`) nhờ tắt nhiễu Gumbel, nhưng trên `Extreme` vẫn đạt `20.78 ± 1.54%` — thấp hơn `Top Probability Margin` (`21.37 ± 1.69%`, `Δ = +0.59%`). Lý do là Shannon Entropy tính tổng trên toàn bộ phân phối 9 chữ số nên kém nhạy hơn trong việc phân tách hai ứng viên cạnh tranh sát nút ở đỉnh phân phối, trong khi `Margin` ($p_{(1)} - p_{(2)}$) đo trực tiếp độ rõ ràng của quyết định chọn chữ số duy nhất (được củng cố thêm bởi hiệu chuẩn `High Margin ≥ 0.5` đạt `98.66%` vs `Low Margin < 0.2` đạt `28.41%` trên Standard, và `58.11%` vs `20.93%` trên Extreme).

---

## Phần 3 — Phiên bản Rút gọn Chuyên biệt cho Slide Thuyết trình 16:9 & Q&A Phản biện (T14–T16)

### 3.1. Ba Bullet Chốt cho Slide SOTA 2025–2026 (Mỗi bullet ≤ 22 từ)
- **ARM/Semi-AR sụp đổ ở mọi quy mô:** TinyARM `0%`, ARM 42M `9.73%`, Qwen3-8B `8%`, Semi-AR `0–0.4%` do *Error Cascade*.
- **TinyMDM 4.76M *Training-free* vượt Policy/RL:** Đạt `96.27%` Std, `100%` Kaggle/SATNet, `21.37%` Extreme (gấp `54.5×` Random), không cần train thêm policy.
- **Khớp nhóm Bengio (ICLR 2026):** Tắt Gumbel (`0.0`) tránh sụp hiệu năng (`-83.4%` Std, `-20.98%` Extreme); Margin vượt Entropy.

### 3.2. Câu Ghi chú Minh bạch Rút gọn đặt Chân Slide (≤ 25 từ)
> *Lưu ý: Đối chiếu tập trung cơ chế chọn thứ tự Training-free; các nghiên cứu khác quy mô (4.76M vs. 1B–8B) và tập test.*

### 3.3. Hai Cặp Q&A Phản biện Dự phòng
- **Q1: *Tại sao `TinyMDM 4.76M` của nhóm lại đạt `96.27%` trên Sudoku, cao hơn cả các mô hình khổng lồ như `Dream-7B` (`75.00%`), `LLaDA-8B + CORD` (`36.1%–37.1%`) hay `MDM 1B + SAS` (`91.8%`)?***
  - **Trả lời:** Nhóm khẳng định đây là sự khác biệt có chủ đích giữa **mô hình chuyên biệt (*domain-specialized*)** và **mô hình ngôn ngữ đa dụng (*general-purpose LLM*)**, tuyệt đối không phải TinyMDM "thông minh hơn" LLM 8B trên mọi tác vụ. `TinyMDM 4.76M` dành toàn bộ dung lượng và từ vựng 10 token cho cấu trúc không gian ràng buộc 9×9 nên học biểu diễn cục bộ cực kỳ gọn và sắc nét; trong khi các LLM 7B–8B phải chia sẻ dung lượng cho tri thức ngôn ngữ tổng quát và giải Sudoku qua chuỗi văn bản. Giá trị khoa học thực sự nằm ở hai điểm: (i) ở cùng bối cảnh chuyên biệt, `TinyMDM 4.76M` *Training-free* vẫn vượt cả `MDM 6M` (Kim et al., 2025: `89.49%`) lẫn `Learned Policy` (Mohamud et al., 2026: `93.75%`); và (ii) ngay cả khi không huấn luyện lại, mô hình vẫn tổng quát hóa *Zero-Shot* đạt `100.00%` trên Kaggle/SATNet và `21.37%` trên Extreme.
- **Q2: *Bài báo gốc ICML 2025 (Kim et al.) dùng `gumbel_scale = 0.5`, tại sao nhóm lại tắt về `0.0`? Có phải nhóm "tinh chỉnh riêng" cho tập test không?***
  - **Trả lời:** Không — quyết định khóa `gumbel_scale = 0.0` được rút ra từ Ablation Study trên Radcliffe (tắt nhiễu giúp Board Acc tăng từ `12.4%` lên `95.8%` trên Standard và `5.4%` lên `47.0%` trên Hard), sau đó được **khóa cứng trước khi mở 3 bộ dữ liệu mới** (Task T01) và kiểm chứng *Zero-Shot* hoàn toàn. Thực nghiệm trên `Extreme` khẳng định lại nguyên lý này: bật Gumbel `0.5` làm độ chính xác sụp từ `21.37%` xuống `0.39%`. Hơn nữa, phát hiện này khớp độc lập với nhóm Yoshua Bengio (Mohamud et al., ICLR 2026 Workshop), khi họ cũng chứng minh nhiễu Gumbel `0.5` làm `High Confidence` sụp từ `89.84%` xuống `18.26%` do biên xác suất nằm trong `[0, 1]` bị lấn át bởi độ lệch chuẩn nhiễu `~0.64`.

---

## Phần 4 — Bộ Tài liệu Tham khảo Chuẩn hóa (5 Công trình 2025–2026 đã Xác minh 5/5 `VERIFIED`)

### 4.1. Định dạng Chuẩn IEEE (Khuyên dùng cho Báo cáo kỹ thuật HUST–SoICT)

- **[1]** J. Kim, K. Shah, V. Kontonis, S. Kakade, and S. Chen, "Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions," in *Proceedings of the 42nd International Conference on Machine Learning (ICML 2025)*, PMLR 267, 2025. [Online]. Available: https://arxiv.org/pdf/2502.06768
- **[2]** T. Bertolani, D. Bucciarelli, L. Zini, M. Cornia, and L. Baraldi, "Diffusion Language Models: An Experimental Analysis," in *Proceedings of the Italian Conference on Computational Linguistics (CLiC-it 2026)*, arXiv:2606.19475, 2026. [Online]. Available: https://arxiv.org/pdf/2606.19475
- **[3]** C. Zhou, Z. Jia, M. Pedram, and G. Datta, "CORD: Confidence-Anchored Order Residual Decoding for Masked Diffusion Language Models," *arXiv preprint arXiv:2610.39372*, Oct. 2026. [Online]. Available: https://arxiv.org/pdf/2610.39372
- **[4]** J. H. Mohamud, M. Hasan, M. Ravanelli, and Y. Bengio, "Adaptive Order Policies for Masked Diffusion," in *ReALM-GEN Workshop at the International Conference on Learning Representations (ICLR 2026)*, arXiv:2606.00295 (v3), Oct. 2026. [Online]. Available: https://arxiv.org/pdf/2606.00295
- **[5]** J. Xu, M. Liu, A. Agrawal, Y. Chen, and F. Huang, "Scheduling Thoughts: Learning the Order of Thought in Diffusion Language Models," in *Proceedings of the 43rd International Conference on Machine Learning (ICML 2026)*, PMLR 306, arXiv:2606.23567, 2026. [Online]. Available: https://arxiv.org/pdf/2606.23567

### 4.2. Định dạng Chuẩn APA 7th (Đồng nhất với Khung References hiện hành của Nhóm)

> *Ghi chú tích hợp:* Khi gộp vào mục Tài liệu Tham khảo của Báo cáo chính, giữ nguyên 1 mục duy nhất cho **Kim et al. (2025)** (không lặp lại với mục số 1 cũ) và đặt nối tiếp cùng các tài liệu nền tảng sẵn có (`Radcliffe, 2020`; `Shah et al., 2024`; `Ye et al., 2024`; `Park, 2018`; `Wang et al., 2019`).

- Bertolani, T., Bucciarelli, D., Zini, L., Cornia, M., & Baraldi, L. (2026). Diffusion language models: An experimental analysis. *Proceedings of CLiC-it 2026* / *arXiv preprint arXiv:2606.19475*. https://arxiv.org/pdf/2606.19475
- Kim, J., Shah, K., Kontonis, V., Kakade, S., & Chen, S. (2025). Train for the worst, plan for the best: Understanding token ordering in masked diffusions. *Proceedings of the 42nd International Conference on Machine Learning (ICML 2025)*, *PMLR 267*. https://arxiv.org/pdf/2502.06768
- Mohamud, J. H., Hasan, M., Ravanelli, M., & Bengio, Y. (2026). Adaptive order policies for masked diffusion. *ReALM-GEN Workshop at ICLR 2026* / *arXiv preprint arXiv:2606.00295 (v3)*. https://arxiv.org/pdf/2606.00295 *(Lưu ý: bản OpenReview Workshop đảo thứ tự hai đồng tác giả đầu thành Hasan, M., Mohamud, J. H., ...)*
- Xu, J., Liu, M., Agrawal, A., Chen, Y., & Huang, F. (2026). Scheduling thoughts: Learning the order of thought in diffusion language models. *Proceedings of the 43rd International Conference on Machine Learning (ICML 2026)*, *PMLR 306* / *arXiv preprint arXiv:2606.23567*. https://arxiv.org/pdf/2606.23567
- Zhou, C., Jia, Z., Pedram, M., & Datta, G. (2026). CORD: Confidence-anchored order residual decoding for masked diffusion language models. *arXiv preprint arXiv:2610.39372*. https://arxiv.org/pdf/2610.39372

### 4.3. Khối BibTeX Chuẩn

```bibtex
@inproceedings{kim2025train,
  title     = {Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions},
  author    = {Kim, Jaeyeon and Shah, Kulin and Kontonis, Vasilis and Kakade, Sham and Chen, Sitan},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {267},
  year      = {2025},
  eprint    = {2502.06768},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/pdf/2502.06768}
}

@inproceedings{bertolani2026diffusion,
  title     = {Diffusion Language Models: An Experimental Analysis},
  author    = {Bertolani, T. and Bucciarelli, D. and Zini, L. and Cornia, M. and Baraldi, L.},
  booktitle = {Proceedings of CLiC-it 2026},
  year      = {2026},
  eprint    = {2606.19475},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/pdf/2606.19475}
}

@article{zhou2026cord,
  title   = {CORD: Confidence-Anchored Order Residual Decoding for Masked Diffusion Language Models},
  author  = {Zhou, C. and Jia, Z. and Pedram, M. and Datta, G.},
  journal = {arXiv preprint arXiv:2610.39372},
  year    = {2026},
  month   = oct,
  url     = {https://arxiv.org/pdf/2610.39372}
}

@inproceedings{mohamud2026adaptive,
  title     = {Adaptive Order Policies for Masked Diffusion},
  author    = {Mohamud, J. H. and Hasan, M. and Ravanelli, M. and Bengio, Y.},
  booktitle = {ReALM-GEN Workshop at the International Conference on Learning Representations (ICLR)},
  year      = {2026},
  eprint    = {2606.00295},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/pdf/2606.00295}
}

@inproceedings{xu2026scheduling,
  title     = {Scheduling Thoughts: Learning the Order of Thought in Diffusion Language Models},
  author    = {Xu, J. and Liu, M. and Agrawal, A. and Chen, Y. and Huang, F.},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  series    = {PMLR},
  volume    = {306},
  year      = {2026},
  eprint    = {2606.23567},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/pdf/2606.23567}
}
```

---

## Phần 5 — Bảng Tự Kiểm định Con số (Automated Number Grounding Audit)

| Nhóm chỉ số / Công trình | Giá trị trích dẫn trong tài liệu T11 | Tệp nguồn đối chiếu (Single Source of Truth) | Trạng thái |
| :--- | :--- | :--- | :---: |
| **Nhóm 3 — Radcliffe Std (500)** | Margin `96.27 ± 0.47%`; TopProb `96.20%`; Random `4.80%`; ARM `0.00%`; High/Low Margin `98.66%` / `28.41%`; Ablation g=0.5 `95.8% → 12.4%` (`-83.4%`) | `results/cross_dataset_metrics.json` & `results/final_metrics_9x9.json` | **`[VERIFIED]`** |
| **Nhóm 3 — Radcliffe Hard (500)** | Margin `45.67 ± 0.25%`; TopProb `47.80 ± 0.65%`; Random `1.87%`; ARM `0.00%`; Ablation g=0.5 `47.0% → 5.4%` (`-41.6%`) | `results/cross_dataset_metrics.json` & `results/final_metrics_9x9.json` | **`[VERIFIED]`** |
| **Nhóm 3 — Kaggle (500) & SATNet (500)** | Margin/TopProb/Entropy `100.00 ± 0.00%`; Gumbel 0.5 `99.60%` / `99.80%`; ARM `43.60%` / `52.00%`; CSP AC-3 `100.00%` | `results/cross_dataset_metrics.json` | **`[VERIFIED]`** |
| **Nhóm 3 — Extreme (170)** | Margin `21.37 ± 1.69%` (`54.5×` Random); Entropy `20.78 ± 1.54%`; TopProb `20.59 ± 0.48%`; Random & Gumbel 0.5 `0.39 ± 0.28%`; ARM `0.00%`; High/Low Margin `58.11%` / `20.93%`; CSP MRV `100.00%` | `results/cross_dataset_metrics.json` & `results/sota_comparison_2025_2026.json` | **`[VERIFIED]`** |
| **5 Công trình SOTA 2025–2026** | Kim (`2502.06768`, ICML 2025), Bertolani (`2606.19475`, CLiC-it 2026), Zhou (`2610.39372`, Table 1), Mohamud (`2606.00295`, ICLR 2026 W.), Xu (`2606.23567`, ICML 2026 PMLR 306) | `results/sota_comparison_2025_2026.json` (5/5 `VERIFIED`) | **`[VERIFIED]`** |
