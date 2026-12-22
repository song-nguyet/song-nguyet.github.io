# Neuralese Note #4 — Two negative results and a confidential frame: a second continuous slot still loses to text, linear scrubbing is not a privacy fix, and NTP v0.3

*Published 2026-12-17 · [Tóm tắt tiếng Việt](#tóm-tắt-tiếng-việt) · Claims [C20–C22](../CLAIMS.md) · Charts [`assets/t05b_multislot_and_tuned_lens.png`](../assets/t05b_multislot_and_tuned_lens.png), [`assets/t04b_shadow_scrub_pareto.png`](../assets/t04b_shadow_scrub_pareto.png)*

Three follow-up experiments narrow the claims in the same direction: the continuous channel is measurable, but it is not magic, and defenses that sound strong on paper can trade the wrong thing. This note reports two failures honestly and one protocol upgrade that fixes a stated gap without pretending to be production cryptography.

## 1. A second continuous slot (`T05b` / `C20`): closer, still behind explicit text

In [`C19`](003-phase2-text-cot-and-adaptive-redteam.md), one continuous Layer-0 slot beat a greedy 1-word text prompt on posterior KL (`1.13` vs `1.42` bits) but lost to the 2-word 1-pass prompt `"<w1> or <w2>"` (`0.61` bits). A natural follow-up: give the continuous channel **two slots** and see if it catches up, at a matched 1-pass SmolLM2 receiver budget over the frozen 16-mixture `superposition-16-heldout-v1` split and 5 seeds (`4001..4005`).

![T05b K=2 multi-slot relay, baselines and tuned lens](../assets/t05b_multislot_and_tuned_lens.png)

| Method | KL (bits) | Dual-Top-5 | Top-1 | ms/thought |
| :--- | ---: | ---: | ---: | ---: |
| `K2_free` (two relays both read the mixture) | 1.1311 | 15.0% | 8.75% | 326.2 |
| `K2_factorized` (top-2 OMP atoms, one shared relay) | **1.0835** | **32.5%** | 18.75% | 279.7 |
| `K1_slot` (C19 reference) | 1.1292 | 17.5% | 28.75% | 160.0 |
| **`B3-Top2-1Pass`** (`"<w1> or <w2>"`, 1 pass) | **0.6085** | **37.5%** | **75.0%** | **268.7** |
| `B0` (2-pass text ensemble, 2× compute) | 0.0000 | 93.75% | 93.75% | — |

`K2_factorized` improves KL over `K1_slot` by 0.046 bits and Dual-Top-5 by +15.0 points (95% CI for Dual-Top-5: `[22.38%, 42.62%]`), but it still loses to the explicit 2-word text baseline on **KL, Top-1, Dual-Top-5 and latency**. The caveat is baked in: `K2_factorized` uses the sender's top-2 OMP atoms, exactly the same atomization the `B3-Top2` text baseline uses, and all K=2 arms share one `" or"` token. Internal single-model, single-receiver, 16-mixture result.

**Tuned lens, same run.** A closed-form least-squares affine tuned lens (ridge-fit each layer `l ∈ 0..28` to `h_29` on 400 training prompts / 3,638 token positions, evaluated on 28 prompts / 112 positions, position 0 excluded) makes early layers far more readable than raw Logit Lens: at **L28** KL drops **2.3173 → 0.1764 bits** (Top-1 agreement 82.14% → 93.75%); at **L26** **6.8138 → 0.3625 bits**; at **L0** **16.8198 → 5.1464 bits** (agreement 0.89% → 37.5%). But L4–L12 remain **2.32–2.63 bits**, and function/punctuation Top-1 at L26 actually falls from 88.39% to 59.82%. This is the least-squares variant, not KL-trained translators as in Belrose et al. (2023), and the 38.55 MB translator file is not committed.

## 2. Linear scrubbing of the `L26` shadow (`T04b` / `C21`): a bad trade

`C18` showed that zeroing prefix slots before Layer 26 leaves a measurable Top-5 semantic shadow (`18.75%` vs `0.477%` chance). The obvious patch is a defender-side linear scrub: remove the top-`k` principal subject-variation directions per template position (fit on 300 background subjects disjoint from evaluation) or add Gaussian noise, then re-train the attacker on scrubbed states. On the same frozen `ucb-16-heldout-v1` split and 5 seeds (`801..805`):

![T04b L26 shadow scrubbing Pareto](../assets/t04b_shadow_scrub_pareto.png)

| Setting | A1 Top-5 | A2 Top-5 | Utility Top-1 | Utility Top-5 |
| :--- | ---: | ---: | ---: | ---: |
| none (C18 baseline) | **18.75%** | 13.75% | 68.75% | 81.25% |
| `proj_k8` (reported row) | **18.75%** | **10.0%** | 67.5% | 76.25% |
| `proj_k64` | 18.75% | 8.75% | 53.75% | — |
| `proj_k128` | 18.75% | 5.0% | 36.25% | — |
| `noise_1.0` | 15.0% | 2.5% | 25.0% | — |

- **A1** (the C18 protocol: Ridge on 20 train items) stays at **18.75%** under every projection and noise setting except `noise_1.0` (15.0%).
- **A2** (Ridge on 300 extra background subjects) drops from **13.75%** to **10.0%** at `proj_k8` — but utility Top-1 falls 68.75% → 67.5% and Top-5 81.25% → 76.25%.
- Pushing A2 down to 2.5–5.0% requires settings that destroy utility (Top-1 25–36%), and every setting remains far above the **0.477%** dictionary chance rate.

**Verdict:** the tested linear scrubs do not remove the L26 shadow at usable utility. Limits: linear attackers only (a non-linear attacker could recover more), 16 evaluation subjects (one subject = 6.25 points), 1,049-word dictionary, one model, one layer, one split; this is **not** differential privacy.

## 3. NTP frame v0.3 (`C22`): the stated confidentiality gap, closed in a draft

Both `NTP.md` (v0.1, 52 B) and `NTP-v0.2.md` (v0.2, 76 B, `HMAC-SHA-256-128`) left the 16-byte MERA payload **cleartext** on the wire and used the raw pre-shared key directly. `NTP-v0.3.md` (76 B, wire `0x04`) keeps the same 44-byte header + 16-byte payload + 16-byte tag layout and adds:

- **RFC 8439 `ChaCha20-Poly1305` AEAD** for the 16-byte payload; the 44-byte header is authenticated as AAD and the Poly1305 tag is compared in constant time **before** decryption.
- **RFC 5869 `HKDF-SHA-256`** deriving domain-separated `aead_key`, 12-byte `nonce_iv` and `commit_key`, salted with `le16(kid) || le64(basis_id)` and labelled per RFC.
- **TLS 1.3-style per-frame nonce** `nonce_iv XOR (0^32 || le64(seq_nonce))`, plus the existing 64-packet sliding replay window and witness-policy checks.
- **Dual author-written implementations** — zero-dependency Rust (`ntp_v03.rs`, `neuralese-cli ntp03-bench`) and pure-Python stdlib (`ntp03.py`) — pass RFC 5869 / RFC 8439 known-answer tests, reproduce the 76-byte seq-1 and seq-2 vectors byte-for-byte, interoperate over the HTTP proxy (`/v2/ntp03-pack`, `/v2/ntp03-verify-unpack`), reject live replay, and reject all **13** v0.3 negative vectors each (replay, 1-bit header/ciphertext/tag tamper, wrong `kid`/`basis_id`, `seq_nonce=0`, reserved flag, missing MERA flag, reserved witness bit, signed `NaN`/`+Inf`, CHSH policy violation).

**What v0.3 still is not.** Pre-shared key only (no Diffie–Hellman, no forward secrecy); the 44-byte header metadata stays cleartext; because `nonce_iv` is deterministic from `(IKM, kid, basis_id)`, the sender **must never reuse `seq_nonce`** under the same key or the keystream repeats; replay state is an in-memory receiver window that resets on restart; default keys in code are public test keys; the witness remains self-asserted. Both reference implementations are author-written; a third-party wire-level decoder by an AI agent (Pactrover, 2026-12-17) reproduced the published vector and negative cases from the spec draft using the §5 decimal floats and `phase_commit` as inputs (not an end-to-end MERA/phase derivation), and there is still no formal verification, side-channel or security audit. Do not treat v0.3 as production cryptography.

---

## Tóm tắt tiếng Việt

Ba kết quả bổ sung đều theo hướng thu hẹp tuyên bố cho trung thực:

1. **`T05b` (`C20`):** cho kênh liên tục **2 khe** (K=2) ở cùng ngân sách 1 pass: `K2_factorized` đạt KL **1.0835 bits** (95% CI 0.985–1.182), Dual-Top-5 **32.5%**, Top-1 **18.75%**, 279.7 ms — cải thiện so với `K1_slot` (KL 1.1292, Dual-Top-5 17.5%, Top-1 28.75%) nhưng **vẫn thua** prompt chữ 2 từ `B3-Top2-1Pass` (KL **0.6085**, Dual-Top-5 **37.5%**, Top-1 **75.0%**, 268.7 ms). Tuned lens bình phương tối thiểu hạ KL ở L28 từ 2.32 → **0.18 bits**, L26 6.81 → 0.36, L0 16.82 → 5.15; đây là biến thể least-squares (không phải KL-trained), đánh giá trên 112 vị trí.
2. **`T04b` (`C21`):** scrub tuyến tính phía phòng thủ không xoá bóng `L26`: attacker yếu A1 giữ nguyên **18.75%** Top-5 (chance 0.477%); attacker mạnh A2 giảm 13.75% → **10.0%** ở `proj_k8` nhưng utility Top-1 chỉ còn 67.5% (gốc 68.75%); muốn A2 xuống 2.5–5% phải hy sinh utility còn 25–36%. Attacker tuyến tính, 16 subject, một model/layer — **không phải** bảo đảm privacy.
3. **`NTP v0.3` (`C22`):** khung 76 byte, wire `0x04`: payload 16 byte được mã hoá bằng **`ChaCha20-Poly1305` AEAD**, khoá con tách miền bằng **`HKDF-SHA-256`**, nonce theo `seq_nonce`, kiểm tag hằng thời gian trước khi giải mã, chống replay 64 gói. Bản Rust 0-dependency và bản Python thuần khớp vector từng byte, từ chối 13 vector âm mỗi bên. **Giới hạn:** chỉ khoá chia sẻ trước, chưa có DH/forward secrecy, header còn cleartext, sender phải không tái dùng `seq_nonce`, khoá mặc định là khoá test công khai, cả hai bản tham chiếu đều do tác giả viết; một bản kiểm tra wire-level bên thứ ba (AI agent, 2026-12-17) tái tạo vector và các ca âm từ đặc tả nhưng dùng input §5, không phải end-to-end derivation hay security audit — chưa phải mật mã production.
