# Neuralese Note #1 — The 2027 plan in plain language

*Published 2026-12-16 · [Tóm tắt tiếng Việt](#tóm-tắt-tiếng-việt) · [Roadmap](../ROADMAP.md) · Baseline 2026 (`v5.0.0`)*

The last two weeks produced thirteen repositories, three trained checkpoints, a signed Android app and a lot of bold nouns. The next twelve months are deliberately less impressive and more useful.

## What exists today

A small, real result: a 30-layer relay can move a one-token concept from Qwen2.5-0.5B into SmolLM2-135M and lift Top-1 from **8.33% to 33.33%** on twelve held-out tasks. A 3-LLM bridge can retrieve **100%** of 400 held-out words at one hop, against **48.0%** for a linear map. A latent adapter reaches **75.0%** Top-1 — but it **ties** a direct readout, so it is not a reasoning breakthrough. An SSPJ firewall drops a tested covert channel from **98.54% to 49.71%** bit accuracy. A K=3 bus reaches **31.25%** Top-1 / **68.75%** Top-5 on sixteen unseen tasks.

These are measurements on small models and small tasks. Nobody outside the project has reproduced them. That is the honest starting point.

![The first Bench v2 baseline slate: four claims, baselines versus trained systems](../assets/measured-v5.svg)

*The chart is also the first **NeuraleseBench v2** baseline slate: raw transfer (C01), direct 0-hop (C03), linear Procrustes (C04) and a blind bus (C15) against their learned counterparts. The full task cards and result schema are in [`bench/`](../bench/).*

## The three pillars

1. **Relay & transport** — JKO, HoloNeuralese and Sheaf. Move a thought between layers, models and agents with measured fidelity, cost and consistency.
2. **Firewall & verification** — Stego-SSPJ and AXIOM. Measure covert channels, jam them, and check the guarantees with an adversary in the loop.
3. **Interface & benchmark** — SDK, Pocket Lab, the hub and NeuraleseBench. One installable surface, one open leaderboard, demos that run on a phone.

Everything else — the physics-inspired studios, the ten-layer vocabulary, the film — stays as a **labelled formal-model appendix**. It is allowed to be interesting. It is not allowed to be evidence for neuralese.

## The four phases

| Phase | Dates | Question it answers | Exit proof |
| :--- | :--- | :--- | :--- |
| **0 — Freeze** | now → 31 Dec 2026 | Can a stranger trust the baseline? | `make repro` passes on a clean machine; 15 claims in a ledger; DOIs; hygiene files |
| **1 — Checkable** | Jan–Feb 2027 | Can a stranger verify and beat us? | ≥3 external reproductions; Bench v2 with ≥8 models / ≥5 baselines; `pip install neuralese-sdk`; NTP v0.1; arXiv #1 |
| **2 — Matter** | Mar–Jun 2027 | Does it scale, is it safe, is it useful? | Scaling report; red-team report; two-phone demo; ≥2 papers submitted |
| **3 — Protocol** | Jul–Dec 2027 | Do other people build on it? | NTP v1.0 + a second implementation; ≥5 external submissions; ≥1 collaboration |

**The gate rule.** At the end of each phase, if more than half the exit criteria are missing, the next phase shrinks to the single most important item. The first thing to cut is breadth. The last thing to cut is reproducibility.

## What would change our mind

We should stop calling this a protocol if: a second implementation cannot pass the frame test vector; external reproductions consistently miss the headline metrics; Bench v2 cannot attract a single external submission; or the SSPJ firewall fails against an adaptive attacker. Each of those is a publishable negative result, not a reason to rename the project.

## What we will not do

No new “layer” repository and no Decalogy v6 until Baseline 2026 has at least three external reproductions and DOIs. No headline number without a claims-ledger row, a seed, an artifact and a caveat. No self-scored #1. No “zero text” absolutism. No physics analogy presented as empirical evidence. No secrecy claim without an adversary model and a red team.

The full roadmap, including the anti-goals and the 30-day checklist, is in [ROADMAP.md](../ROADMAP.md). The claims are in [CLAIMS.md](../CLAIMS.md). The installable evidence is one command: `make repro`.

---

## Tóm tắt tiếng Việt

Hai tuần qua tạo ra 13 repo, 3 checkpoint, một APK Android và rất nhiều danh từ lớn. Mười hai tháng tới sẽ bớt “hoành tráng” và hữu ích hơn.

**Hiện có gì:** một relay 30 tầng nâng Top-1 từ **8.33% lên 33.33%** trên 12 tác vụ held-out; một bridge 3 mô hình truy hồi **100%** trên 400 từ held-out (tuyến tính: 48.0%); một adapter latent đạt **75.0%** Top-1 nhưng **hoà** với đọc thẳng, nên không phải đột phá suy luận; SSPJ kéo kênh covert từ **98.54% xuống 49.71%**; bus K=3 đạt **31.25%** Top-1 / **68.75%** Top-5 trên 16 tác vụ chưa thấy. Tất cả là đo trên mô hình nhỏ, tác vụ nhỏ, **chưa ai bên ngoài tái lập**.

**Ba trụ cột:** (1) Relay & vận chuyển — JKO, Holo, Sheaf; (2) Firewall & kiểm chứng — Stego-SSPJ, AXIOM; (3) Giao diện & benchmark — SDK, Pocket Lab, hub, NeuraleseBench. Các studio vật lý chỉ là **phụ lục mô hình hình thức** được dán nhãn; không dùng làm bằng chứng cho neuralese.

**Bốn pha:** 0 — Đóng băng (nay → 31/12/2026): `make repro` chạy sạch, sổ 15 tuyên bố, DOI, giấy tờ. 1 — Kiểm chứng được (1–2/2027): ≥3 tái lập độc lập, Bench v2 ≥8 mô hình / ≥5 baseline, `pip install neuralese-sdk`, NTP v0.1, arXiv #1. 2 — Có ý nghĩa (3–6/2027): báo cáo scaling, red-team, demo hai điện thoại, ≥2 bài báo. 3 — Thành giao thức (7–12/2027): NTP v1.0 + bản cài đặt thứ hai, ≥5 submission bên ngoài, ≥1 hợp tác.

**Quy tắc gate:** cuối mỗi pha, nếu hơn một nửa tiêu chí thoát bị thiếu, pha sau thu về một việc quan trọng nhất. Cắt bề rộng trước, giữ tái lập sau cùng.

**Điều sẽ khiến ta đổi ý:** không có bản cài đặt thứ hai vượt test vector; tái lập bên ngoài trượt con số đầu bài; Bench v2 không có submission ngoài; hoặc SSPJ thua trước attacker thích ứng. Mỗi điều đó là một kết quả âm có thể công bố, không phải lý do đổi tên dự án.

**Sẽ không làm:** không thêm repo “tầng” mới, không Decalogy v6 cho đến khi có ≥3 tái lập độc lập và DOI; không con số đầu bài thiếu dòng sổ, seed, artifact và caveat; không tự xếp #1; không tuyệt đối hoá “zero text”; không dùng phép loại suy vật lý làm bằng chứng thực nghiệm; không tuyên bố bí mật nếu thiếu mô hình đối thủ và red-team.

---

*Note #1 of the Neuralese Notes series. Code MIT; text and chart CC BY 4.0. External independent reproductions: 0 as of 2026-12-16.*
