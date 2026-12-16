# Neuralese Note #3 — Where text wins, what Procrustes actually does, and how a white-box attacker broke fixed-rank SSPJ

*Published 2026-12-16 · [Tóm tắt tiếng Việt](#tóm-tắt-tiếng-việt) · Claims [C16–C18](../CLAIMS.md) · Chart [`assets/phase2_scaling_and_redteam.png`](../assets/phase2_scaling_and_redteam.png)*

Running five seeds, a real text baseline (`B3`), a strict orthogonal linear baseline (`B2`), and an adaptive white-box attacker changed three conclusions from the single-run `v5.0` launch. None of them invalidates the code; all three narrow what can honestly be claimed.

![Phase 2 multi-seed scaling, Text-CoT B3 and adaptive white-box red-team](../assets/phase2_scaling_and_redteam.png)

## 1. Single-word concept relay (`T01` / `C16`): the 5-seed gain is real, and text still wins at `r=384`

Across five independent seeds (`2026..2030`) on the frozen 12-task split (`relay-12-heldout-v1`), the 30-layer `Qwen2.5-0.5B → SSPJ(r=384) → SmolLM2-135M` relay averages **33.33% Top-1** (95% CI **[20.66%, 46.01%]**) and **78.33% Top-5** (95% CI **[72.67%, 84.00%]**), cleanly above raw transfer (**8.33% / 8.33%**). So `C01` was not a lucky seed.

However, **B3 (real Text-CoT)** — decoding the sanitized Qwen vector to its nearest vocabulary word, sending **96.9 bytes** of UTF-8 JSON, and running 30-layer SmolLM2 — recovers the exact subject word 100% of the time at `r=384` and reaches **58.33% Top-1 / 100% Top-5** in **212.8 ms** (versus **240.9 ms** and **2,304 bytes** uncompressed for the continuous slot). Only under severe rank truncation (`r=48`, where discrete word recovery drops to 41.67% and B3 drops to **25.0% Top-1**) or multi-slot continuous mixtures does text discretization lose information.

## 2. Multi-hop lexical bridge (`T02` / `C17`): strict SVD Orthogonal Procrustes eliminates the 2-hop Ridge collapse

In `C04`, the linear baseline was unconstrained Ridge regression (`reg=18.0`), which collapsed to **2.25% Top-1** at two hops due to singular-value shrinkage (hubness). When we instead enforce **strict SVD Orthogonal Procrustes ($W^\top W = I$)** on the same 3,615 training words, the linear map reaches **100.0%** on the 400-word split and **97.50% (1-hop) / 97.75% (2-hop) / 97.50% (3-hop)** on the full 4,015-word bank. Five seeds of the nonlinear SiLU-InfoNCE bridge reach **98.75% → 98.40% → 97.70%** on the full bank (cosine **0.8050 → 0.7477 → 0.7188** vs **0.7073 / 0.6722 / 0.7073**). The nonlinear gain is real (**+0.65 to +1.25 points** full-bank Top-1 and **+0.075 to +0.098 cosine**), not a 97-point gulf.

## 3. Adaptive white-box red-team (`T04` / `C18`): fixed-rank `SSPJ` is broken; `SSPJ-v2` and `L26` shadow limits

- **Breaking fixed-rank `SSPJ(r=512)`:** an attacker who knows the defender's SVD basis $U_r$ and cutoff $r=512$ simply places 32 Lattice-QIM bits in surviving boundary modes `[480:512)` instead of `[512:544)`. Covert survival jumps from **50.03% to 100.0%** at **100.0%** Top-1 stealth.
- **Hardening (`Randomized-Rank + Boundary-Dither SSPJ-v2`):** sampling $r_{\text{pkt}} \sim \mathrm{Unif}[r_{\min}, 512]$ per packet plus calibrated $\sigma = 0.024$ dither across $[r_{\min}, 512)$ collapses both `[480:512)` and `[r_min : r_min+32)` white-box survival back to **~50.0%** while retaining **100.0%** (`r_min ≥ 256`) to **99.05%** (`r_min = 128`) lexical retrieval utility. (An attacker who pushes distortion deep into top semantic modes `< r_min` still trades stealth against capacity.)
- **30-layer `L26` split-privacy shadow leak:** zeroing prefix slots `0..subj_pos` at Layer 26 keeps direct slot inversion at **0.0% Top-1** and keeps a white-box Ridge probe trained on the surviving last-token state `h_L26[-1]` at **0.0% Top-1**, **but `18.75%` Top-5** (3/16 unseen subjects vs 0.48% chance). Causal attention leaves a measurable Top-5 semantic shadow in the final token; prefix zeroing is a practical mitigation, not formal differential privacy.

---

## Tóm tắt tiếng Việt

Ba kết quả kiểm chứng Phase 2 (5 seed độc lập + baseline công bằng + tự red-team hộp trắng):

1. **`T01` (`C16`):** Relay 30 tầng `Qwen2.5 → SmolLM2` đạt trung bình 5 seed **33.33% Top-1** (`95% CI [20.66%, 46.01%]`), khẳng định kết quả không phải ăn may 1 seed. Tuy nhiên ở `r=384` với khái niệm 1 từ đơn, **giải mã ra chữ (`B3 Text-CoT`, `58.33%` Top-1, `~97` byte JSON)** thắng kênh liên tục; chữ chỉ tụt xuống `25.0%` khi tường lửa cắt hạng gắt (`r=48`).
2. **`T02` (`C17`):** Hiệu chỉnh quan trọng cho `C04`: sự sụp đổ `2.25%` ở 2-hop trước đây là do co giá trị kỳ dị của Ridge không trực giao. Khi dùng **SVD Orthogonal Procrustes chuẩn ($W^\top W = I$)**, phép chiếu tuyến tính giữ được **97.50% / 97.75% / 97.50%** trên toàn bộ 4.015 từ qua 1/2/3 bước nhảy; cầu nối phi tuyến SiLU nâng lên **98.75% / 98.40% / 97.70%** (tăng thực chất **+0.65 đến +1.25 điểm %** và **+0.075..+0.098 cosine**).
3. **`T04` (`C18`):** Kẻ tấn công hộp trắng biết cơ sở $U_r$ giấu 32 bit vào `[480:512)` xuyên thủng **100.0%** qua `SSPJ` hạng cố định `r=512`. Nâng cấp **`Randomized-Rank SSPJ-v2`** kéo tỷ lệ sống sót về lại **~50.0%** (giữ `99.05%–100%` Top-1). Với suy luận tách tầng `L26`, probe hồi quy Ridge hộp trắng trên `h_L26[-1]` đạt **0.0% Top-1** nhưng lọt **18.75% Top-5** — chứng tỏ bóng chú ý nhân quả vẫn để lại dấu vết ở Top-5 chứ không phải bảo mật tuyệt đối.
