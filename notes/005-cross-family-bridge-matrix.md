# Neuralese Note #5 — Eight models, five families: single-token embedding geometry is almost linearly alignable (`C23`)

*Published 2026-12-17 · [Tóm tắt tiếng Việt](#tóm-tắt-tiếng-việt) · Claim [`C23`](../CLAIMS.md) · Chart [`assets/t06_cross_family_bridge_matrix.png`](../assets/t06_cross_family_bridge_matrix.png) · Task card [`T06`](../bench/tasks/T06-cross-family-matrix.md)*

`C04` and `C17` tested a 3-model bridge (Qwen2.5-0.5B ↔ GPT-2 ↔ SmolLM2-135M) on 4,015 shared BPE words. `T06` asks a narrower, more auditable question: **if we align only frozen embedding tables, how well does strict SVD Orthogonal Procrustes transport a single-token word across 8 open-weight models from 5 families?** The answer is: very well — and that is a statement about lexical embedding geometry, not about reasoning.

## What was run

- **8 models / 5 families**: Qwen2.5-0.5B (896-D) and Qwen2.5-1.5B (1536-D); GPT-2 (768-D) and GPT-2-medium (1024-D); SmolLM2-135M (576-D) and SmolLM2-360M (960-D); Pythia-160M-deduped (768-D); TinyLlama-1.1B-Chat (2048-D). All revisions are pinned in the task card.
- **Frozen split `bridge-8model-v1`** (`7f59682c…`): 3,798 leading-space single-token ASCII alphabetic words (length ≥ 4) shared by all 8 tokenizers; 3,398 train pool + 400 held-out words. Six models were sliced to embedding rows 0–16,383; Pythia and TinyLlama use full tables.
- **56 directed pairs × 5 seeds** (`301..305`): strict SVD Orthogonal Procrustes fitted on 2,048 train words per seed (no held-out fitting), evaluated on (a) the 400-word held-out target bank and (b) the full 3,798-word bank. Baselines: `B1` raw truncation/zero-pad; `B3` text is not applicable because the surface word is identical in both tokenizers; `B0` is not defined.

![T06 cross-family bridge matrix](../assets/t06_cross_family_bridge_matrix.png)

| Macro over 56 directed pairs (5-seed mean) | Held-out 400-word bank | Full 3,798-word bank |
| :--- | ---: | ---: |
| **Top-1** | **98.91%** (95% CI 98.86–98.96) | **82.56%** (95% CI 82.18–82.93) |
| **Top-5** | 99.86% | 98.78% |
| **Top-10** | 99.92% | 99.39% |
| Mean cosine | 0.5379 | — |
| **B1 raw Top-1** | 0.30% | 0.04% |
| Same-family (6 pairs) Top-1 | 100.0% | 99.58% |
| Cross-family (50 pairs) Top-1 | 98.78% | 80.51% |

- **Held-out bank** has only 400 candidates (chance 0.25%); **full-bank Top-1 is the harder number** and the one to quote next to Top-5/Top-10.
- **Pair spread on the full bank:** 22.65–100.0% Top-1; **29/56** pairs reach ≥90%, **42/56** ≥80%, **49/56** ≥50%. Every pair reaches ≥93.8% Top-1 on the held-out bank.
- **Weakest targets:** all seven pairs below 50% full-bank Top-1 target TinyLlama or Pythia (descriptive pattern, not a proven cause). Lowest is `qwen25_15b → tinyllama_11b`: 22.65% full-bank Top-1 but 97.85% Top-5 and 98.05% held-out Top-1.
- **Strongest pairs:** three pairs hit 100.0% full-bank Top-1 — GPT-2 ↔ GPT-2-medium and SmolLM2-360M → SmolLM2-135M.
- **Cost:** 0.1094 ms/word for mapping + 400-word retrieval on CPU (Android 13 aarch64, Python 3.14.10, NumPy 2.5.5); the full 280-fit run took 751.1 s.

## What this does and does not show

**It does show** that strict semi-orthogonal Procrustes on frozen embedding tables transfers shared single-token words across model families far better than raw truncation, with a compact linear operator per directed pair and no forward pass. This is a cheap transport primitive for the 3,798-word shared lexical bank.

**It does not show** reasoning, sentence translation, semantic composition, or a 30-layer relay on the eight models. No transformer forward pass was run. The bank is frequency-biased by construction; six models are sliced to their first 16,384 embedding rows; the five seeds vary only the 2,048-word fit subset on one frozen split (so the tight confidence intervals describe subset sensitivity, not dataset variability); same-family pairs share tokenizer/training lineage, making the 50 cross-family pairs the relevant cross-family evidence. This is an author-run, self-reported internal result: **external independent reproductions remain 0**.

---

## Tóm tắt tiếng Việt

`T06` (`C23`) mở rộng bằng chứng cầu nối liên họ từ 3 mô hình lên **8 mô hình thuộc 5 họ** (Qwen2.5 0.5B/1.5B, GPT-2/medium, SmolLM2 135M/360M, Pythia-160M, TinyLlama-1.1B-Chat), trên split đóng băng `bridge-8model-v1`: 3.798 từ đơn dùng chung (3.398 train / 400 held-out), 56 cặp có hướng × 5 seed (301–305), strict SVD Orthogonal Procrustes fit trên 2.048 từ/seed.

- **Held-out 400 từ:** Top-1 **98,91%** (95% CI 98,86–98,96), Top-5 **99,86%**, cosine **0,5379**; cùng họ 100,0%, khác họ 98,78%; B1 raw chỉ **0,30%**.
- **Toàn bộ 3.798 từ (khó hơn):** Top-1 **82,56%** (CI 82,18–82,93), Top-5 **98,78%**, Top-10 **99,39%**; cùng họ 99,58% vs khác họ 80,51%; B1 raw **0,04%**. 29/56 cặp đạt ≥90% Top-1 toàn từ điển, 49/56 đạt ≥50%; 7 cặp dưới 50% đều nhắm tới TinyLlama hoặc Pythia.
- **Chi phí:** 0,1094 ms/từ cho map + truy hồi 400 từ trên CPU; toàn bộ 280 lần fit mất 751,1 s.

**Giới hạn:** chỉ là hình học embedding một token, **không có forward pass**, không phải suy luận câu/ghi nhớ; ngân hà từ vựng thiên lệch tần suất; 6 mô hình chỉ lấy 16.384 hàng embedding đầu; 5 seed chỉ thay đổi tập fit 2.048 từ trên cùng một split; các cặp cùng họ dùng chung lineage tokenizer nên 50 cặp khác họ mới là bằng chứng liên họ. Đây là kết quả nội bộ do tác giả chạy — **số tái lập độc lập bên ngoài vẫn là 0**. Chi tiết: [`CLAIMS.md`](../CLAIMS.md) mục `C23`, [`bench/run_t06_cross_family_matrix.py`](../bench/run_t06_cross_family_matrix.py), [`bench/t06_bridge_matrix_report.json`](../bench/t06_bridge_matrix_report.json).
