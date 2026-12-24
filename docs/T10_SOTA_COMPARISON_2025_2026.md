# T10 — RÀ SOÁT SỐ LIỆU & BẢNG ĐỐI CHIẾU 5 CÔNG TRÌNH SOTA 2025–2026

- **Phiên bản giao thức:** `v1.0-zero-shot-cross-dataset`
- **Thời điểm tổng hợp (UTC):** `2026-12-23T15:37:11Z`
- **Nguồn số liệu Nhóm 3 (tự động nạp 100%, không gõ tay):** `results/cross_dataset_metrics.json` & `results/final_metrics_9x9.json`
- **Tệp JSON đầu ra máy đọc (cho T11, T13, T14, T16):** `results/sota_comparison_2025_2026.json`

---

## 1. Bảng 1 — Bảng Đối chiếu Đầy đủ 6 Dòng (Báo cáo Khoa học & Master Data)

| Công trình & Năm | Mô hình & Quy mô | Cơ chế chọn thứ tự & Cần train Policy? | Bối cảnh đánh giá (Chuyên biệt / Đa dụng) | Kết quả Sudoku — Board Acc (%) | Điểm nổi bật của Project Nhóm 3 khi đối chiếu |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Kim et al. (ICML 2025)**<br>*(Bài báo nền tảng)* | ARM 42M (w/o & with ordering); MDM 6M | Random, Top Prob, Margin + Gumbel 0.5<br>**Train Policy:** Không (Training-free) | Chuyên biệt Sudoku 9×9 (Standard & Hard) | ARM 42M: 9.73% (w/o order), 87.18% Std / 32.57% Hard (w/ order); MDM 6M: 6.88% Random, 18.51% Top Prob, 89.49% Std / 49.88% Hard (Margin) | Nhóm 3 (4.76M, nhỏ hơn 1.26×) vượt +6.78% trên Std (96.27% vs 89.49%) và vượt +13.10% so với ARM 42M w/ order trên Hard; thấp hơn 4.21% so với MDM 6M trên Hard (45.67% vs 49.88%) nhưng mở rộng kiểm chứng Zero-Shot sang 3 bộ độc lập mới (đến Extreme 21.37%). |
| **Bertolani et al. (CLiC-it 2026)**<br>*(Experimental Analysis of DLMs)* | Qwen3-8B (ARM đa dụng) vs. Dream-7B (DLM đa dụng) | Autoregressive L2R vs. Diffusion LLM giải mã song song<br>**Train Policy:** Không | LLM đa dụng (Zero/Few-shot Sudoku) | Qwen3-8B (ARM): 8.0%; Dream-7B (DLM): 75.00% | Khẳng định cùng xu hướng DLM áp đảo ARM (Dream-7B 75.00% vs Qwen3-8B 8.0%); TinyMDM chuyên biệt 4.76M của Nhóm 3 (nhỏ hơn ~1,471×) đạt 96.27% Std (+21.27% so với Dream-7B) và 100.00% Zero-Shot trên Kaggle/SATNet. |
| **Zhou et al. (arXiv 10/2026)**<br>*(CORD)* | LLaDA-8B-Instruct, LLaDA-1.5-8B, Dream-7B (+0.53M trainable, 5.39% latency overhead) | Semi-AR, Confidence, Margin, CORD (+0.53M policy, 5.39% latency overhead)<br>**Train Policy:** Có (+0.53M trainable, 5.39% overhead) | LLM đa dụng (7B–8B) đánh giá trên Sudoku | Semi-AR: 0.0%–0.4% (Dream 0.0 / LLaDA 0.3 / LLaDA-1.5 0.4); Confidence: 17.1%–20.7%; Margin: 25.8%–31.2%; CORD: 36.1%–37.1% | Cùng xác nhận thứ tự tuần tự Semi-AR sụp đổ (0.0%–0.4%, tương đồng TinyARM 0.00% trên Radcliffe/Extreme) và Margin vượt trội Confidence. TinyMDM 4.76M training-free của Nhóm 3 đạt 96.27% Std (+59.17% so với CORD max 37.1% ở bối cảnh chuyên biệt). |
| **Mohamud et al. (ICLR 2026 W.)**<br>*(Adaptive Order Policies)* | MDM + Learned Order Policy (<50K tham số) | Random, Entropy, High Conf., Margin, Learned Policy (<50K)<br>**Train Policy:** Có (Train Policy / Joint) | Chuyên biệt Sudoku 9×9 | Random: 7.33 ± 0.07%; Entropy: 25.48 ± 0.15%; High Conf. có Gumbel 0.5: 18.26% / tắt nhiễu: 89.84%; Margin: 88.67%–91.53%; Learned Policy: 90.82%–93.75% | Nhóm 3 KHÔNG cần train thêm policy nhưng vẫn vượt +2.52% so với Learned Policy cao nhất (96.27% vs 93.75%) nhờ tinh chỉnh tắt nhiễu Gumbel (g=0.0); đồng thời tái khẳng định hiện tượng nhiễu phá hủy hiệu năng (High Conf. 89.84%→18.26% vs Nhóm 3 Std 95.8%→12.4%, Extreme 21.37%→0.39%). |
| **Xu et al. (ICML 2026)**<br>*(Scheduling Thoughts (SAS))* | MDM 1B + SAS (RL / GRPO Policy) | Best heuristic vs. SAS (học thứ tự bằng RL / GRPO)<br>**Train Policy:** Có (RL / GRPO Policy) | DLM 1B đánh giá trên bài toán Sudoku | Best heuristic trên MDM 1B: 82.0%; SAS (MDM 1B): 91.8% (đạt 97.5% nếu fine-tune thêm giai đoạn 2) | TinyMDM 4.76M của Nhóm 3 (nhỏ hơn ~210× so với MDM 1B, không tốn chi phí huấn luyện RL/GRPO) vẫn vượt +4.47% trên Std (96.27% vs 91.8% của SAS giai đoạn 1; chỉ kém nhẹ 97.5% khi SAS fine-tune thêm giai đoạn 2). |
| **Project Nhóm 3 (2026)**<br>*(TinyMDM Pre-LN (Ours))* | TinyMDM 4.76M (Pre-LN) vs. TinyARM 4.79M + 3 CSP | Margin (g=0.0), Top Prob, Random, Entropy, Margin (g=0.5); steps=50, multinomial<br>**Train Policy:** Không (Training-free) | Chuyên biệt Sudoku 9×9 — 5 bộ dữ liệu (2 Radcliffe + 3 Zero-Shot độc lập, 0% rò rỉ, 100% đơn nghiệm) | MDM Margin (g=0.0): **Radcliffe Std 96.27 ± 0.47%** (TopProb 96.20%, Rand 4.80%, ARM 0.00%); **Radcliffe Hard 45.67 ± 0.25%** (TopProb 47.80%, Rand 1.87%, ARM 0.00%); **Zero-Shot Kaggle 100.00%** (ARM 43.60%); **Zero-Shot SATNet 100.00%** (ARM 52.00%); **Zero-Shot Extreme 21.37 ± 1.69%** (Entropy 20.78%, TopProb 20.59%, Rand 0.39%, Gumbel 0.5 0.39%, ARM 0.00%) | Dẫn đầu độ chính xác In-dist (96.27% ± 0.47%) mà KHÔNG cần train thêm policy; mở rộng đánh giá Zero-Shot qua 5 bộ dữ liệu (2,170 bảng kiểm thử, 0% rò rỉ, 100% đơn nghiệm); trên Extreme (170 bảng), Margin (21.37%) gấp 54.5× Random & Gumbel 0.5 (0.39%). |

---

## 2. Bảng 2 — Bảng Đối chiếu Rút gọn 6 Dòng (Tối ưu cho Slide Thuyết trình 16:9 — Task T14)

| Công trình | Mô hình | Train Policy? | Kết quả Sudoku (Board Acc %) | Vị thế Nhóm 3 |
| :--- | :--- | :---: | :--- | :--- |
| Kim et al. (ICML 2025) | ARM 42M (w/o & with ordering); MDM 6M | Không (Training-free) | MDM 6M Margin: 89.49% Std / 49.88% Hard; ARM 42M: 9.73% (L2R) | Nhóm 3 (4.76M) vượt **+6.78%** Std, mở rộng 3 bộ Zero-Shot mới |
| Bertolani et al. (CLiC-it 2026) | Qwen3-8B (ARM đa dụng) vs. Dream-7B (DLM đa dụng) | Không | Qwen3-8B (ARM): 8.0%; Dream-7B (DLM): 75.00% | Nhỏ hơn ~1,471× Dream-7B, vượt **+21.27%** Std (chuyên biệt) |
| Zhou et al. (arXiv 10/2026) | LLaDA-8B-Instruct, LLaDA-1.5-8B, Dream-7B (+0.53M trainable, 5.39% latency overhead) | Có (+0.53M trainable, 5.39% overhead) | Semi-AR: 0.0–0.4%; Margin: 25.8–31.2%; CORD: 36.1–37.1% | Không cần +0.53M policy; vượt **+59.17%** CORD max (chuyên biệt) |
| Mohamud et al. (ICLR 2026 W.) | MDM + Learned Order Policy (<50K tham số) | Có (Train Policy / Joint) | Entropy: 25.48%; Margin: 88.67–91.53%; Policy: 90.82–93.75% | Training-free nhưng vượt **+2.52%** Learned Policy max |
| Xu et al. (ICML 2026) | MDM 1B + SAS (RL / GRPO Policy) | Có (RL / GRPO Policy) | Best heuristic (1B): 82.0%; SAS RL (1B): 91.8% (97.5% stage-2 FT) | Nhỏ hơn ~210× MDM 1B, không RL, vượt **+4.47%** SAS |
| **Project Nhóm 3 (2026)** | TinyMDM 4.76M (Pre-LN) vs. TinyARM 4.79M + 3 CSP | Không (Training-free) | Margin: Std 96.27%; Hard 45.67%; Kaggle/SATNet 100%; Extreme 21.37% (ARM 0–52%) | **Training-free, 5 bộ (2,170 bảng), 0% leakage, Extreme gấp 54.5× Random** |

---

## 3. Bảng 3 — Đối chiếu Chéo Cơ chế Lỗi & Ablation (Khớp trực tiếp bài báo 2025–2026)

### 3A. Nhóm đối chiếu A — Thất bại mang tính cấu trúc của ARM / Semi-AR ở mọi quy mô

| Công trình | Mô hình & Quy mô | Chế độ giải mã | Kết quả Sudoku (Board Acc %) | Hàm ý khoa học chung |
| :--- | :--- | :--- | :--- | :--- |
| **Project Nhóm 3 (2026)** | TinyARM 4.79M (Chuyên biệt) | Causal Left-to-Right (argmax) | Kaggle: 43.60%; SATNet: 52.00%; Radcliffe Std: 0.00%; Radcliffe Hard: 0.00%; Extreme: 0.00% | Chỉ giải được một phần đề tuyến tính dễ (Kaggle/SATNet ~44–52%), sụp hoàn toàn 0.00% ngay khi bảng đòi hỏi suy luận ràng buộc sâu. |
| **Kim et al. (ICML 2025)** | ARM 42M (Chuyên biệt) | Left-to-Right w/o ordering | Sudoku 9×9: 9.73% (tăng lên 87.18% Std / 32.57% Hard chỉ khi huấn luyện kèm ordering) | Nút thắt thứ tự cố định L2R kìm hãm ARM ngay cả khi tăng gấp ~9× số tham số. |
| **Bertolani et al. (CLiC-it 2026)** | Qwen3-8B (LLM đa dụng) | Autoregressive L2R | Sudoku: 8.0% (so với Dream-7B DLM: 75.00%) | Ngay ở quy mô 8 tỷ tham số, kiến trúc nhân quả L2R vẫn gặp rào cản căn bản với bài toán CSP. |
| **Zhou et al. (arXiv 10/2026)** | LLaDA-8B / LLaDA-1.5-8B / Dream-7B | Semi-AR decoding | Sudoku: 0.0%–0.4% (so với Margin 25.8%–31.2%, CORD 36.1%–37.1%) | Ép mô hình diffusion giải mã theo khối bán tuần tự (Semi-AR) tái tạo đúng điểm yếu chí mạng của ARM. |

### 3B. Nhóm đối chiếu B — Tác động phá hủy của Nhiễu Gumbel 0.5 & Baseline Entropy

| Công trình | Mô hình | Cấu hình đối chiếu | Kết quả thực nghiệm (Board Acc %) | Đối chiếu nhất quán |
| :--- | :--- | :--- | :--- | :--- |
| **Project Nhóm 3 (2026) — Gumbel Noise** | TinyMDM 4.76M | Margin g=0.0 vs. Margin g=0.5 (steps=50, multinomial) | Kaggle: 100.00% → 99.60% (Δ=-0.40%); SATNet: 100.00% → 99.80% (Δ=-0.20%); Radcliffe Std (Ablation s=42): 95.8% → 12.4% (Δ=-83.4%); Radcliffe Hard (Ablation s=42): 47.0% → 5.4% (Δ=-41.6%); Extreme: 21.37% → 0.39% (Δ=-20.98%) | Nhiễu Gumbel 0.5 phá vỡ trật tự chọn ô tất định trên bảng khó/siêu khó (sụp -83.4% trên Std và -20.98% trên Extreme về ngang Random 0.39%). |
| **Kim et al. (ICML 2025) — Gumbel Reference** | MDM 6M | Margin + Gumbel 0.5 (Phụ lục D.2) | Std: 89.49%; Hard: 49.88% (Top Prob: 18.51%, Random: 6.88%) | Bài báo gốc dùng Gumbel 0.5 làm cấu hình tham chiếu; Nhóm 3 chứng minh tắt nhiễu (g=0.0) cải thiện mạnh độ ổn định và độ chính xác trên Pre-LN TinyMDM. |
| **Mohamud et al. (ICLR 2026 W.) — Noise & Entropy** | MDM + Learned Policy (<50K) | High Conf. (có/tắt nhiễu) & Entropy baseline | High Conf.: 89.84% (tắt nhiễu) → 18.26% (có nhiễu, Δ=-71.58%); Entropy: 25.48%; Margin: 88.67%–91.53% | Đồng thuận hoàn toàn với phát hiện của Nhóm 3: nhiễu làm sụp độ chính xác (-71.58%), trong khi Margin vượt trội Entropy. |
| **Project Nhóm 3 (2026) — Min Entropy Contrast** | TinyMDM 4.76M | Min Shannon Entropy (-H(p_i), g=0.0, steps=50, multinomial) | Kaggle: 100.00%; SATNet: 100.00%; Extreme: 20.78% (so với Margin: 21.37%, Δ=+0.59%) | Khi cùng tắt nhiễu Gumbel (g=0.0), Min Entropy đạt hiệu năng cao (20.78% trên Extreme) nhưng vẫn thấp nhẹ hơn Top Prob. Margin (21.37%) — xác nhận Margin sắc bén hơn trong việc phân tách Top-1 vs Top-2 ứng viên. |

---

## 4. Bảng 4 — Checklist Kiểm định Nguồn gốc 5 Công trình (PDF Verification Audit Table)

> **Trạng thái kiểm định:** **5/5 công trình đạt `VERIFIED` 100%** qua arXiv / hội nghị chính thức và đối chiếu trực tiếp Table 1 PDF gốc (bao gồm Zhou et al. `arXiv:2610.39372`: Semi-AR `0.0/0.3/0.4%`, Confidence `17.1/19.1/20.7%`, Margin `25.8/26.9/31.2%`, CORD `36.1/36.2/37.1%`).

| # | Tên bài báo | Tác giả & Venue / arXiv chính thức | URL PDF | Số liệu trích dẫn | Trạng thái xác minh & Ghi chú |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | *Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions* | Kim, J., Shah, K., Kontonis, V., Kakade, S., & Chen, S. — `ICML 2025 (PMLR 267) / arXiv:2502.06768` | [arXiv PDF](https://arxiv.org/pdf/2502.06768) | ARM 42M: 9.73% (w/o order), 87.18% Std / 32.57% Hard (w/ order); MDM 6M: 6.88% Random, 18.51% Top Prob, 89.49% Std / 49.88% Hard (Margin) | **`VERIFIED`** — Đã xác minh đầy đủ metadata, venue ICML 2025 (PMLR 267), arXiv:2502.06768 và toàn bộ số liệu Sudoku. |
| 2 | *Diffusion Language Models: An Experimental Analysis* | Bertolani, T., Bucciarelli, D., Zini, L., Cornia, M., & Baraldi, L. — `CLiC-it 2026 / arXiv:2606.19475` | [arXiv PDF](https://arxiv.org/pdf/2606.19475) | Qwen3-8B (ARM): 8.0%; Dream-7B (DLM): 75.00% | **`VERIFIED`** — Đã xác minh đầy đủ metadata, venue CLiC-it 2026 / arXiv:2606.19475 và số liệu Qwen3-8B (8.0%) vs Dream-7B (75.00%). |
| 3 | *CORD: Confidence-Anchored Order Residual Decoding for Masked Diffusion Language Models* | Zhou, C., Jia, Z., Pedram, M., & Datta, G. — `arXiv:2610.39372 (10/2026)` | [arXiv PDF](https://arxiv.org/pdf/2610.39372) | Semi-AR: 0.0%–0.4% (Dream 0.0 / LLaDA 0.3 / LLaDA-1.5 0.4); Confidence: 17.1%–20.7%; Margin: 25.8%–31.2%; CORD: 36.1%–37.1% | **`VERIFIED`** — Đã xác minh 100% từ Table 1 PDF arXiv:2610.39372: Semi-AR (0.0/0.3/0.4%), Confidence (17.1/19.1/20.7%), Margin (25.8/26.9/31.2%), CORD (36.1/36.2/37.1%), +0.53M tham số trainable (5.39% latency overhead). |
| 4 | *Adaptive Order Policies for Masked Diffusion* | Mohamud, J. H., Hasan, M., Ravanelli, M., & Bengio, Y. — `ReALM-GEN Workshop at ICLR 2026 / arXiv:2606.00295 (v3, 10/2026)` | [arXiv PDF](https://arxiv.org/pdf/2606.00295) | Random: 7.33 ± 0.07%; Entropy: 25.48 ± 0.15%; High Conf. có Gumbel 0.5: 18.26% / tắt nhiễu: 89.84%; Margin: 88.67%–91.53%; Learned Policy: 90.82%–93.75% | **`VERIFIED`** — Đã xác minh đầy đủ arXiv:2606.00295 (v3, 10/2026) & ReALM-GEN Workshop @ ICLR 2026; lưu ý bản OpenReview đảo nhẹ thứ tự 2 đồng tác giả đầu (Hasan, M., Mohamud, J. H., ...). |
| 5 | *Scheduling Thoughts: Learning the Order of Thought in Diffusion Language Models* | Xu, J., Liu, M., Agrawal, A., Chen, Y., & Huang, F. — `ICML 2026 (PMLR 306) / arXiv:2606.23567` | [arXiv PDF](https://arxiv.org/pdf/2606.23567) · [PMLR PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xu26ah/xu26ah.pdf) | Best heuristic trên MDM 1B: 82.0%; SAS (MDM 1B): 91.8% (đạt 97.5% nếu fine-tune thêm giai đoạn 2) | **`VERIFIED`** — Đã xác minh chính thức ICML 2026 (PMLR 306) / arXiv:2606.23567 (kèm link PMLR PDF) và số liệu 82.0% / 91.8% (97.5% stage-2 FT). |
