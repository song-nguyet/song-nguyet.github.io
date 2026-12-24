# Báo cáo khoảng trống Phase 0 & kiểm toán bằng chứng C24–C31

- **Ngày:** 2026-12-24
- **Người thực hiện:** Vy (Researcher)
- **Căn cứ:** kế hoạch `evolution/pending/current.md` (T2) và brief `docs/company/brief-2026-12-24.md`
- **Trạng thái tổng quát:** **Kiểm toán nhất quán nội bộ C24–C31: ĐẠT** (không phát hiện lệch hash, JSON không finite, thiếu seed/artifact/cờ giả thuyết hay sai khác vật chất so với `CLAIMS.md`). **Đây KHÔNG phải tái lập độc lập bên ngoài.** External independent reproductions = **0**, external expert review = **0**, security audit = **0**; **Phase 0 CHƯA hoàn tất**.
- **Phạm vi thao tác:** chỉ đọc artifact/báo cáo và tạo đúng file này tại `docs/company/phase0-gap-report.md`; không sửa artifact, split, `CLAIMS.md`, `PHASE0.md`, `ROADMAP.md`, file C32, không chạy `git commit`/`push`, không xóa fork.

## 1. Phạm vi & phương pháp

### 1.1 Đây là kiểm toán gì

Báo cáo này trả lời câu hỏi: các artifact, figure, split, seed, trường artifact và cờ giả thuyết của 8 claim post-freeze **C24–C31 (`CAUSAL-RELAY-01..08`)** có **tự nhất quán với nhau và với `CLAIMS.md`** hay không; đồng thời lập ma trận trạng thái/blocker Phase 0 dựa trên bằng chứng đã kiểm hoặc nguồn được trích dẫn rõ ràng.

**Không phải external reproduction.** Tất cả 8 report đều ghi `"evidence_class": "internal_self_reported"` (xem `bench/causal_relay_audit_report.json:6`, `bench/causal_relay_02_report.json:6`, `bench/causal_relay_03_report.json:6`, `bench/causal_relay_04_report.json:6`, `bench/causal_relay_05_report.json:7`, `bench/causal_relay_06_report.json:7`, `bench/causal_relay_07_report.json:7`, `bench/causal_relay_08_report.json:8`). `CLAIMS.md:4` ghi **External independent reproductions: 0**; ledger external (`CLAIMS.md:481-487`) trống; mục “What is not claimed” nêu rõ không có external empirical reproduction (`CLAIMS.md:472`). Brief xác nhận external expert review = 0, security audit = 0 (`docs/company/brief-2026-12-24.md:20-21`). Phase 0 **không hoàn tất** (`PHASE0.md:4`, `PHASE0.md:19`, `PHASE0.md:97-99`).

### 1.2 Phương pháp kiểm (read-only, Python stdlib, không job nặng)

1. **Hash artifact/report/figure:** tính raw SHA-256 trên byte của file, đối chiếu với hash ghi trong `CLAIMS.md` và đối chiếu `artifacts.figure_sha256` / `artifacts.per_item_sha256` trong report.
2. **Strict JSON finite:** parse mọi report `*.json` (gồm cả `bench/causal_relay_audit_per_item.json`) bằng `json.loads(..., parse_constant=...)` từ chối `NaN`/`Infinity`/`-Infinity`, rồi kiểm đệ quy mọi số thực bằng `math.isfinite`. Tất cả **PASS**.
3. **Split hash:** dùng **canonical JSON SHA-256** (`json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)` rồi SHA-256 UTF-8), không dùng raw file SHA-256; đối chiếu `CLAIMS.md`, `bench/splits/SHA256SUMS` và trường `split.canonical_sha256` / `splits.*_sha256` / `design.*_sha256` của report. Ghi nhận: raw SHA-256 khác canonical SHA-256 ở mọi split đã kiểm (đúng như dự kiến).
4. **Schema report:** đọc khóa thực tế của từng report (`artifacts`, `hypotheses`, `split`/`splits`/`design`, `aggregates`, `per_seed` nếu có), không suy đoán schema.
5. **Đối chiếu kết luận:** so cờ `hypotheses.H1..H4.supported`, mean effect, CI/Holm p (khi cần) và artifact paths với các dòng tương ứng trong `CLAIMS.md`.
6. **Live check nhẹ (có timestamp UTC):** PyPI JSON API, `adb devices`, `gh auth status`, `gh issue view 2`, `gh run view 50710755624`, `gh repo list --fork`. Không sửa gì trên GitHub/PyPI/thiết bị.
7. **Giới hạn:** không chạy lại training/evaluation, không chạy `make repro` (job nặng), không live-check lại 14 DOI Zenodo (dẫn từ `zenodo-dois.json` và `PHASE0.md`), không đánh giá lại số liệu thô ngoài report đã commit, không chạy lại test C24 (`bench/test_causal_relay_audit.py`). Vì vậy kết luận chỉ là **nhất quán nội bộ**, không nâng trạng thái external.

## 2. Tóm tắt phát hiện

- **8/8 claim C24–C31:** report SHA-256, figure SHA-256 (và per-item SHA-256 của C24) **khớp** `CLAIMS.md`; strict JSON finite **PASS**; file/lệnh tồn tại.
- **8/8 claim:** split tồn tại và canonical SHA-256 **khớp** `CLAIMS.md` và report. Các split được liệt kê trong `bench/splits/SHA256SUMS` đều khớp canonical hash; riêng `relay_neutral_align_v1.json` (C29–C31) **không có dòng trong `SHA256SUMS`** nhưng canonical hash khớp `CLAIMS.md:397` và report — xem Quan sát O1.
- **8/8 claim:** có seed provenance, artifact fields/paths trỏ tới file tồn tại, và cờ `H1–H4` **khớp** kết luận support/not-supported ghi trong `CLAIMS.md`; các kết quả âm/một phần C25, C27, C29, C30, C31 được ghi đúng trong report và không bị “làm đẹp”.
- **Không có mismatch làm thay đổi claim** trong phạm vi kiểm toán này.
- **Quan sát schema/nhất quán (không phải lỗi claim):** (O1) thiếu dòng `relay_neutral_align_v1.json` trong `SHA256SUMS`; (O2) C26–C31 không có khối `per_seed` ở top-level như C24/C25; (O3) erratum C27 nằm ở `CLAIMS.md:353` và report C28 (`bench/causal_relay_05_report.json:2012`), không nằm trong report C27; (O4) C25 H4 có cờ `supported: true` nhưng `CLAIMS.md:308` định tính rõ là baseline-prior artifact (per-family `role_binding` = −2.271721 trong report).
- **Phase 0:** các mục đã xong có bằng chứng (Zenodo 14/14, `make repro` CI/container, tài liệu); các blocker còn lại đều cần owner/thiết bị/external. PyPI vẫn **HTTP 404** lúc `2026-12-24T01:01:29Z`; `adb devices` **rỗng** lúc `2026-12-24T01:01:35Z`; Issue #2 còn **OPEN**, cập nhật `2026-12-24T00:52:06Z`, **0 comment**; external = 0.

## 3. Kiểm toán C24–C31

### 3.1 Report artifact, figure hash và strict-JSON finite

Tất cả hash dưới đây là SHA-256 đầy đủ; cột “Khớp CLAIMS” chỉ dòng ghi hash trong `CLAIMS.md`.

| Claim | Report artifact | Report SHA-256 (thực tế = `CLAIMS.md`) | Figure | Figure SHA-256 (thực tế = `CLAIMS.md`) | Strict JSON finite |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **C24** | `bench/causal_relay_audit_report.json` | `9e7c6ad8b1aec3e698be5b0f3b308575704ce32d9f1036d4aba603257f37171b` (`CLAIMS.md:298`) | `assets/causal_relay_audit.png` | `9fa3504ae20d79a96d6816bd35d223b10a5acd08ded69b948ad37e695a166199` (`CLAIMS.md:298`) | PASS (kể cả `bench/causal_relay_audit_per_item.json`) |
| **C25** | `bench/causal_relay_02_report.json` | `b6a6c96114717af2526f9e03f591caab54a12fe022ef4952dd45a98ff455720b` (`CLAIMS.md:317`) | `assets/causal_relay_02.png` | `f32c4f698ffc89c1784d961d853962d25c29bcbe85cb4e3bb6b5a07b66aad324` (`CLAIMS.md:317`) | PASS |
| **C26** | `bench/causal_relay_03_report.json` | `a21554cbb7bcc9cf4acd654990b0b3927ed68153d88fd212c95f97b5a137a311` (`CLAIMS.md:334`) | `assets/causal_relay_03.png` | `9238c19828a05ab6986a45250091721b44f6418eedc2432b852500b2df11acb7` (`CLAIMS.md:334`) | PASS |
| **C27** | `bench/causal_relay_04_report.json` | `4e9657940aa452d3f31abbd5c9bdd3fe023aecc71b0c80604cdd154049455747` (`CLAIMS.md:351`) | `assets/causal_relay_04_stitching.png` | `49df7248d6f6983c879a32239a3622604b8ff02d072577b89608528f799e1e54` (`CLAIMS.md:351`) | PASS |
| **C28** | `bench/causal_relay_05_report.json` | `53f0f3f1cfecdc8715bded1e0946d28adb95a355b79a534bf98d31b43ce9e08b` (`CLAIMS.md:378`) | `assets/causal_relay_05_l24_lowrank.png` | `a3b903ca8352774999e456a0c98dbbf007b4940e1cbf0733e263edc2d5a20d00` (`CLAIMS.md:378`) | PASS |
| **C29** | `bench/causal_relay_06_report.json` | `d55b684f85acdb470e7346bdbb0f50c3e86e4993b150d7db86f0400092b88259` (`CLAIMS.md:397`) | `assets/causal_relay_06_residual_stitch.png` | `4abc0bc3dd83f31c80a20ce5ff95b17d53ca2cbc708449ae0dfababd6f916b81` (`CLAIMS.md:397`) | PASS |
| **C30** | `bench/causal_relay_07_report.json` | `c2a4eb37d7b8057c943ef0fab4d0523f1d98d19af03678adc2d01543f768f8f2` (`CLAIMS.md:419`) | `assets/causal_relay_07_dualbasis_pareto.png` | `180f77033b65d1da04af5ca9b6ec0ab24ffec039138f55513184346668a09073` (`CLAIMS.md:419`) | PASS |
| **C31** | `bench/causal_relay_08_report.json` | `fe56659c7eafa7a635c6b7613cf73d7047f8666456a1e717364645f25b8b5217` (`CLAIMS.md:438`) | `assets/causal_relay_08_reverse_w2s.png` | `75d78f383d2e4344396dbf9fe3fd6e9cbc74b593d7ec73f87c68c0d86ec0a89b` (`CLAIMS.md:438`) | PASS |

- **C24 per-item:** `bench/causal_relay_audit_per_item.json` SHA-256 `0989fb28af2ab71dd0ea0512f6ce4ebb2ad67578db4d858d6532dfbb61b812d7` khớp `CLAIMS.md:298` và trường `artifacts.per_item_sha256` trong report (`bench/causal_relay_audit_report.json:6665`); strict JSON finite PASS.
- **Trường `artifacts` trong report:** mọi đường dẫn `report_path`, `figure_path` (và `per_item_path` ở C24) đều tồn tại; `artifacts.figure_sha256` trong từng report khớp hash figure thực tế và hash trong `CLAIMS.md` (`bench/causal_relay_audit_report.json:6661-6667`, `bench/causal_relay_02_report.json:1055-1059`, `bench/causal_relay_03_report.json:586-590`, `bench/causal_relay_04_report.json:993-997`, `bench/causal_relay_05_report.json:2016-2020`, `bench/causal_relay_06_report.json:1604-1608`, `bench/causal_relay_07_report.json:1058-1062`, `bench/causal_relay_08_report.json:1314-1318`).

### 3.2 Split: canonical JSON SHA-256, tồn tại file, `SHA256SUMS`

| Claim | Split file | Canonical JSON SHA-256 (thực tế = `CLAIMS.md`) | `bench/splits/SHA256SUMS` | Trạng thái |
| :--- | :--- | :--- | :--- | :--- |
| **C24** | `bench/splits/relay_causal_audit_v1.json` | `7296a9ec77ef74109407b5347fa620700feed0ada9d223fbe2b882274f2951c9` (`CLAIMS.md:298`, report `:95`) | dòng 7 khớp | PASS |
| **C25** | `bench/splits/relay_contextual_audit_v2.json` | `9cf086557cd68b9eb46d9ae53fe980e686392d24dde53593547091cda8bc6bc0` (`CLAIMS.md:317`, report `:181`) | dòng 9 khớp | PASS; ghi chú: bản nháp tiền eval `relay_contextual_audit_v1.json` cũng có trong `SHA256SUMS` dòng 8 (`9b623f1e…`) và khớp canonical hash file hiện có, không được dùng cho C25 |
| **C26** | `bench/splits/relay_contextual_audit_v2.json` | `9cf086557cd68b9eb46d9ae53fe980e686392d24dde53593547091cda8bc6bc0` (`CLAIMS.md:334`, report `:9`) | dòng 9 khớp | PASS |
| **C27** | `bench/splits/relay_contextual_audit_v2.json` + `bench/splits/relay_oot_paraphrase_v1.json` | `9cf086557cd68b9eb46d9ae53fe980e686392d24dde53593547091cda8bc6bc0` + `f1d3f54ed21469d3ba02a4a14d3c053c87a0f1c60d9e51993b84a6a60acf5a54` (`CLAIMS.md:351`, report `:14-15`) | dòng 9 + dòng 10 khớp | PASS |
| **C28** | `relay_contextual_audit_v2.json` + `relay_oot_paraphrase_v1.json` | `9cf08655…` + `f1d3f54e…` (`CLAIMS.md:378`, report `:19-20`) | dòng 9 + 10 khớp | PASS |
| **C29** | `relay_contextual_audit_v2.json` + `relay_oot_paraphrase_v1.json` + `bench/splits/relay_neutral_align_v1.json` | `9cf08655…` + `f1d3f54e…` + `884a52a97be06662bb435b9724ca2c59b45a555586ce97a45f4d9979c6fe8ab1` (`CLAIMS.md:397`, report `:23-25`) | v2 dòng 9, oot dòng 10 khớp; **neutral không có trong `SHA256SUMS`** | PASS theo `CLAIMS.md`/report; xem Quan sát O1 |
| **C30** | `relay_contextual_audit_v2.json` + `relay_oot_paraphrase_v1.json` + `relay_neutral_align_v1.json` | `9cf08655…` + `f1d3f54e…` + `884a52a9…` (`CLAIMS.md:419`, report `:23-25`) | v2 dòng 9, oot dòng 10 khớp; **neutral không có trong `SHA256SUMS`** | PASS theo `CLAIMS.md`/report; xem O1 |
| **C31** | `relay_contextual_audit_v2.json` + `relay_oot_paraphrase_v1.json` + `relay_neutral_align_v1.json` | `9cf08655…` + `f1d3f54e…` + `884a52a9…` (`CLAIMS.md:438`, report `:24-26`) | v2 dòng 9, oot dòng 10 khớp; **neutral không có trong `SHA256SUMS`** | PASS theo `CLAIMS.md`/report; xem O1 |

- `bench/splits/SHA256SUMS` có 10 dòng (`bench/splits/SHA256SUMS:1-10`): 6 split C01–C23 + `relay_causal_audit_v1.json` + bản nháp `relay_contextual_audit_v1.json` + `relay_contextual_audit_v2.json` + `relay_oot_paraphrase_v1.json`. Không có `relay_neutral_align_v1.json`.
- Cả 5 file split C24–C31 (gồm bản nháp v1) đều tồn tại; canonical JSON SHA-256 khớp giá trị trong `CLAIMS.md`/report; **raw file SHA-256 khác canonical SHA-256** ở tất cả các file đã kiểm, nên đối chiếu bằng raw hash sẽ sai — dùng canonical hash như mục 1.2.

### 3.3 Seed provenance, artifact fields/paths và cờ hypothesis so với `CLAIMS.md`

Ký hiệu: **T** = `supported: true`, **F** = `supported: false` (theo `hypotheses.H1..H4.supported` trong report). Nguồn cờ: dòng `hypotheses` của từng report được ghi trong cột cuối.

| Claim | Seed provenance trong report | Artifact fields/paths | H1/H2/H3/H4 trong report | Kết luận `CLAIMS.md` | Khớp? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **C24** | `protocol.seeds` = 4101..4105 (`:9`), `split.seeds` (`:100`), `per_seed` 5 bản ghi (`:9-...`; seed 4101..4105); `rng_stream_ids` (`protocol`) | `artifacts` (`:6661-6667`): command, `report_path`, `per_item_path`, `per_item_sha256`, `figure_path`, `figure_sha256`; tất cả file tồn tại; hash khớp | **T T T F** (`:4471`, `:4484`, `:4497`, `:4517`) | H1–H3 supported; H4 NOT supported (threshold 0.05) (`CLAIMS.md:48`, `:284-287`) | **CÓ** |
| **C25** | `split.seeds` = 5101..5105 (`:185`); `per_seed` 5 bản ghi (`seed`, `seed_wall_seconds`, L24/L18/L0) | `artifacts` (`:1055-1059`): command, `report_path`, `figure_path`, `figure_sha256`; file tồn tại; hash khớp | **F F F T** (`:712`, `:729`, `:746`, `:765`) | H1/H2/H3 NOT supported; H4 mechanically true nhưng là **baseline-prior artifact** (`CLAIMS.md:49`, `:305-308`) | **CÓ** (kèm định tính baseline-prior ở `CLAIMS.md:308`; report có per-family H4 `role_binding` = −2.271721) |
| **C26** | `split.seeds` = 6101..6105 (`:11`); per-seed effect trong `aggregates.*.seed_means` (5 giá trị mỗi aggregate); **không có top-level `per_seed`** | `artifacts` (`:586-590`): command, `report_path`, `figure_path`, `figure_sha256`; file tồn tại; hash khớp | **T F F F** (`:520`, `:532`, `:547`, `:562`) | H1 supported; H2/H3/H4 NOT supported (`CLAIMS.md:50`, `:325-328`) | **CÓ** |
| **C27** | `splits.seeds` = 7101..7105 (`:17`); `aggregates.*.seed_means` (5 giá trị); không có top-level `per_seed` | `artifacts` (`:993-997`): command, `report_path`, `figure_path`, `figure_sha256`; file tồn tại; hash khớp | **F F F F** (`:921`, `:937`, `:954`, `:970`) | H1–H4 ALL FAIL (`CLAIMS.md:51`, `:342-345`); erratum `d_k_rep` ghi ở `CLAIMS.md:353` | **CÓ** (xem O3) |
| **C28** | `design.seeds` = 8101..8105 (`:22`); `run_signature` = `0fefe0794d4a1a05` (`:4`); `aggregates.*.seed_means`; không có top-level `per_seed` | `artifacts` (`:2016-2020`): command, `report_path`, `figure_path`, `figure_sha256`; file tồn tại; hash khớp | **T T T T** (`:1961`, `:1973`, `:1985`, `:1997`) | 4/4 supported, Holm p=0.0002 (`CLAIMS.md:52`, `:357-363`) | **CÓ** |
| **C29** | `design.seeds` = 9101..9105 (`:23`); `run_signature` = `3ed43d1c50cc151f` (`:4`); `aggregates.*.seed_means`; không có top-level `per_seed` | `artifacts` (`:1604-1608`): command, `report_path`, `figure_path`, `figure_sha256`; file tồn tại; hash khớp | **F T F F** (`:1541`, `:1555`, `:1567`, `:1584`) | 1/4 PASS (chỉ H2); H1/H3/H4 FAIL; `R²` proxy trap (`CLAIMS.md:53`, `:382-389`) | **CÓ** |
| **C30** | `design.seeds` = 10101..10105 (`:23`); `run_signature` = `f73bdb8e0da0f158` (`:4`); `aggregates.*.seed_means`; không có top-level `per_seed` | `artifacts` (`:1058-1062`): command, `report_path`, `figure_path`, `figure_sha256`; file tồn tại; hash khớp | **T T F F** (`:994`, `:1006`, `:1018`, `:1035`) | 2/4 PASS (H1, H2); H3/H4 FAIL (`CLAIMS.md:54`, `:406-410`) | **CÓ** |
| **C31** | `design.seeds` = 11101..11105 (`:24`); `run_signature` = `bae25b3be6187e64` (`:5`); `aggregates.*.seed_means`; không có top-level `per_seed` | `artifacts` (`:1314-1318`): command, `report_path`, `figure_path`, `figure_sha256`; file tồn tại; hash khớp | **T T T F** (`:1254`, `:1266`, `:1278`, `:1290`) | 3/4 PASS (H1–H3); H4 FAIL (`CLAIMS.md:55`, `:425-429`) | **CÓ** |

### 3.4 Đối chiếu số liệu chính & kết quả âm/một phần trung thực

Các mean dưới đây lấy từ `aggregates` của report (giá trị `seed_t_ci95.mean`), so với số `CLAIMS.md` ghi (đã làm tròn). Đây là đối chiếu **report ↔ CLAIMS**, không phải tính lại từ dữ liệu thô.

| Claim | Report aggregate mean (H1 / H2 / H3 / H4) | `CLAIMS.md` ghi | Nhận xét kết quả âm/một phần |
| :--- | :--- | :--- | :--- |
| **C24** | H1 `+4.639085`; H2 `+5.209793`; H3 `+4.135592`; H4 `+0.044667` (`aggregates.H1_delta_sym`…`H4_r_slot_29`) | `+4.6391`; `+5.2098`; `+4.1356`; `+0.0447` (`CLAIMS.md:284-287`) | H4 dưới ngưỡng 0.05 → NOT supported, threshold không nới; gold 24.17%/50.0% (`condition_summary_5seed.gold`, khớp `CLAIMS.md:289`). `protocol_deviations` & `provenance_note` có trong report (`:6633`, `:6649`), khớp `CLAIMS.md:296` |
| **C25** | H1 `−0.045262`; H2 `−0.045262`; H3 `−0.026939`; H4 `+1.103042` (`aggregates.H1_ctx_delta_sym`…) | `−0.0453`; `−0.0453`; `−0.0269`; `+1.1030` (`CLAIMS.md:305-308`) | **Honest negative:** H1–H3 NOT supported; L24 gold 0.0%/0.94% và B0 48.4%/78.1% (`layer_summary_5seed`/`baselines`); H4 có cờ report `true` nhưng `CLAIMS.md:308` nêu rõ baseline-prior artifact (`role_binding` −2.271721 nats; report `H4_vs_B3_top1_margin.per_family_means`). Khớp `CLAIMS.md:49` |
| **C26** | H1 `+0.232003`; H2 `+0.189367`; H3 `+0.108705`; H4 `+0.014110` (`aggregates.H1_K1_delta_sym`…) | `+0.2320`; `+0.1894`; `+0.1087`; `+0.0141` (`CLAIMS.md:325-328`) | H2 fail threshold (0.1894 < 0.20) & Holm p=0.0567; H3 fail Holm p=0.05025 dù specificity co-primary +0.1020; H4 fail; flags T F F F khớp `CLAIMS.md:50`. K1 0.62%/7.50%, K2 1.56%/10.94% khớp `arm_summary_5seed` |
| **C27** | H1 `+0.073225`; H2 `−2.524517`; H3 `+0.106948`; H4 `−0.712399` (`aggregates.H1_S28_delta_sym`…) | `+0.0732`; `−2.5245`; `+0.1069`; `−0.7124` (`CLAIMS.md:342-345`) | **Honest negative:** cả 4 cờ F; report `arm_summary_5seed.S_L28` logP −10.8627, S_L28_no_sender −8.3382 khớp `CLAIMS.md:343`; exploratory `EXP_S24_delta_sym` +0.966511 khớp `CLAIMS.md:346`; erratum ở `CLAIMS.md:353` được ghi trong C28 report (`bench/causal_relay_05_report.json:2012`). Khớp `CLAIMS.md:51` |
| **C28** | H1 `+0.926674`; H2 `+4.092070`; H3 `+0.811485`; H4 `+3.590855` (`aggregates.H1_L24_kl_dsym`…) | `+0.9267`; `+4.0921`; `+0.8115`; `+3.5909` (`CLAIMS.md:360-363`) | Cả 4 cờ T; `run_signature` khớp `CLAIMS.md:357`; L24_lora8_kl `top1 5.9375%`, `top5 19.6875%`, logP −5.3922 khớp `CLAIMS.md:367`; L24_lora8_ce `delta_sym_mean 1.082546` khớp `CLAIMS.md:368` |
| **C29** | H1 `+0.133624`; H2 `+2.815255`; H3 `−0.982871`; H4 `+0.235872` (`aggregates.H1_L24_wr_dsym`…) | `+0.1336`; `+2.8153`; `−0.9829`; `+0.2359` (`CLAIMS.md:386-389`) | **Honest partial/R² trap:** chỉ H2 PASS; H1/H4 fail threshold; H3 âm mạnh 0/5; flags F T F F khớp `CLAIMS.md:53`. `w_ctx_meta` ghi `ridge_val_r2_centered` L24 = 0.54462, orth = 0.31357, `n_fit_pairs` 1424, `n_val_pairs` 204, khớp `CLAIMS.md:382-384`; `corpus_sha256` khớp `CLAIMS.md:397` |
| **C30** | H1 `+0.463492`; H2 `+4.410093`; H3 `−0.216247`; H4 `−0.189846` (`aggregates.H1_L30_hyb_minus_wlex_logp`…) | `+0.4635`; `+4.4101`; `−0.2162`; `−0.1898` (`CLAIMS.md:407-410`) | **Honest partial:** H1/H2 PASS, H3/H4 FAIL (0/5); flags T T F F khớp `CLAIMS.md:54`. `qwen_sender_ceiling.shared_vocab_count` 39234, HO bin 68.75%, OOT bin 79.1667% khớp `CLAIMS.md:54`/`:403-405`; L30_hybrid_kl logP −5.2533, top5 26.5625%, bin 66.875% khớp `CLAIMS.md:412` |
| **C31** | H1 `+0.985406`; H2 `+5.818796`; H3 `+0.683944`; H4 `−0.052234` (`aggregates.H1_L24_rev_wlex_dsym`…) | `+0.9854`; `+5.8188`; `+0.6839`; `−0.0522` (`CLAIMS.md:426-429`) | **Honest 3/4:** H1–H3 PASS, H4 FAIL (0/5, Holm p=0.5996) nhưng `L24_rev_wlex_kl` bin 67.5% và `L24_rev_hybrid_kl` bin 74.0625% (`+6.56` pts) khớp `CLAIMS.md:429`; L20_rev_wlex_kl top1 9.6875%, top5 30.3125% khớp `CLAIMS.md:433`; flags T T T F khớp `CLAIMS.md:55` |

### 3.5 Quan sát & khác biệt (không sửa artifact)

- **O1 — `relay_neutral_align_v1.json` thiếu trong `SHA256SUMS`:** file tồn tại, canonical SHA-256 `884a52a97be06662bb435b9724ca2c59b45a555586ce97a45f4d9979c6fe8ab1` khớp `CLAIMS.md:397` và `bench/causal_relay_06_report.json:23`, nhưng `bench/splits/SHA256SUMS` chỉ có 10 dòng (`:1-10`) và không liệt kê file này. Đây là **khoảng trống ledger phụ**, không phải lệch hash; cổng kiểm toán nội bộ nên đối chiếu neutral split theo `CLAIMS.md`/report hoặc báo rõ nếu chỉ quét `SHA256SUMS`.
- **O2 — schema C26–C31:** các report này không có top-level `per_seed` như C24/C25; seed provenance nằm ở `split.seeds` (C26) / `splits.seeds` (C27) / `design.seeds` (C28–C31), còn giá trị theo seed nằm trong `aggregates.*.seed_means` (mỗi aggregate đủ 5 phần tử) và `arm_summary_5seed`. Không mâu thuẫn với `CLAIMS.md`, nhưng parser/verifier cần đọc schema thực tế thay vì giả định `per_seed` tồn tại ở mọi report.
- **O3 — erratum C27:** report C27 (`bench/causal_relay_04_report.json`) giữ nguyên theo hiện trường, không chứa ghi chú erratum; erratum được công bố ở `CLAIMS.md:353` và trong limitation của report C28 (`bench/causal_relay_05_report.json:2012`), kèm `run_signature` C28 `0fefe0794d4a1a05` khớp `CLAIMS.md:357`. Các cờ C27 vẫn là F F F F, đúng `CLAIMS.md`.
- **O4 — C25 H4:** report có `H4.supported: true` (`bench/causal_relay_02_report.json:765`), nhưng `CLAIMS.md:308` giải thích rõ đây là baseline-prior artifact và `role_binding` = −2.271721 nats; không được đọc cờ `true` đơn lẻ thành bằng chứng contextual transfer. Cách ghi của report và `CLAIMS.md` nhất quán khi đọc kèm per-family.
- **O5 — hash tự thân của report:** report không chứa SHA-256 của chính nó (tránh tự tham chiếu); hash report được đối chiếu từ byte file với `CLAIMS.md` (bảng 3.1). `artifacts` trong report chứa path + hash của figure/per-item; tất cả khớp.

## 4. Ma trận trạng thái & blocker Phase 0

### 4.1 Đã xong (có bằng chứng đã kiểm/trích dẫn)

| Hạng mục | Trạng thái | Bằng chứng đã kiểm | Ghi chú |
| :--- | :--- | :--- | :--- |
| Freeze Baseline 2026 `v5.0.0` (90 ngày) | **Met** | `PHASE0.md:4`, `:10`; `CLAIMS.md:3`; `ROADMAP.md:60-70`; git tag `v5.0.0` hiện diện | Không đổi nội dung frozen trong đợt này |
| `CLAIMS.md` công khai C01–C31, có script/seed/artifact/limit; external ledger trống | **Met** | `PHASE0.md:11`; `CLAIMS.md:3-6`, `:48-55`, `:472`, `:481-487`; C24–C31 đã audit ở §3 | External = **0** |
| Zenodo 14/14 repository có DOI verified | **Met** | `PHASE0.md:4`, `:15`, `:21-57`; `zenodo-dois.json:2-4` (`verified_at: 2026-12-21`, `count: 14`, `records` 14); `CLAIMS.md:6` | Không live-check lại 14 DOI trong đợt này; trích dẫn ledger/PHASE0 |
| `make repro` xanh trên CI/container `linux/amd64` | **Met nội bộ** | `PHASE0.md:12`; `REPRO.md:16-20`, `:36-54`; `.github/workflows/repro.yml`, `.github/workflows/repro-image.yml` tồn tại; live `gh run view 50710755624` (2026-12-24) trả `conclusion: success`, `createdAt: 2026-12-21T01:56:09Z`, `updatedAt: 2026-12-21T01:58:43Z`, `headSha: 8f8eab39a160c114ca88f2480ba0d595d9b38f4d`, URL `https://github.com/song-nguyet/song-nguyet.github.io/actions/runs/50710755624` | Không chạy lại `make repro` (nặng); **0 external independent reproductions** |
| Release note ngôn ngữ phổ thông (EN + VI), hygiene/metadata | **Met** | `PHASE0.md:13-14`; `ROADMAP.md:66-68`; `CLAIMS.md:3-6` | — |
| Fork retention (không xóa fork) | **Waived/giữ nguyên** | `PHASE0.md:17`, `:77-85`; quyết định owner 2026-12-22; brief `:39`; audit 2026-12-20 ghi 40 fork (38 zero-ahead, 2 ahead: `emrg` ahead 1, `google-ultra` ahead 19) | Live read-only 2026-12-24T01:04:15Z `gh repo list song-nguyet --fork --limit 100 --json name --jq 'length'` trả **41** (chênh 1 so với bản ghi 2026-12-20; không điều tra thêm, không fork nào bị xóa/sửa bởi đợt này) |

### 4.2 Blocker còn lại

| Blocker | Trạng thái | Bằng chứng / live check (UTC) | Ai cần hành động |
| :--- | :--- | :--- | :--- |
| PyPI `neuralese-sdk` chưa publish (HTTP 404) | **OPEN — owner** | `PHASE0.md:19`, `:61-63` (trạng thái 404; workflow OIDC `publish_pypi.yml` sẵn sàng, cần owner thêm pending trusted publisher). Live: `2026-12-24T01:01:29Z` gọi `https://pypi.org/pypi/neuralese-sdk/json` → `HTTPError 404 Not Found` (urllib, timeout 15s) | Owner: thêm trusted publisher trên PyPI (project `neuralese-sdk`, owner `song-nguyet`, repo `neuralese-sdk`, workflow `publish_pypi.yml`, environment `pypi`) rồi chạy workflow ref `v4.1.0` |
| Profile bio thiếu scope `user` & repo pins (GitHub UI) | **OPEN — owner** | `PHASE0.md:16`, `:65-75` (token scope hiện tại `gist`, `read:org`, `repo`, `workflow`; không có `user`; pins chỉ sửa qua UI). Live: `2026-12-24T01:01:35Z` `gh auth status` scopes `'gist', 'read:org', 'repo', 'workflow'` — khớp `PHASE0.md:67` | Owner: `gh auth refresh -h github.com -s user`; PATCH bio theo `PHASE0.md:72`; chỉnh pins ở GitHub UI (`PHASE0.md:75`) |
| Chạy phone vật lý thứ hai + cài lại APK v4.0.0 | **OPEN — thiết bị/owner** | `PHASE0.md:19`, `:87-91`; `CLAIMS.md:160-166` (APK `v4.0.0` 637,776 bytes, SHA-256 `e095aad4…`; bản build 2026-12-20 chưa cài lại trên thiết bị vật lý; bản 2026-12-16 mới là bản đã chạy trên device). Live: `2026-12-24T01:01:35Z` `adb devices` in `List of devices attached` rồi **rỗng** (không có thiết bị) | Owner/thiết bị: kết nối phone thứ hai, cài APK v4.0.0, chạy smoke test offline NTP v0.1–v0.3; chạy harness hai phone theo `demo/README.md`, lưu raw output dưới `demo/results/`, ghi rõ build/hash |
| External independent reproductions | **0 — external** | `PHASE0.md:4`, `:19`, `:93-95`; `CLAIMS.md:4`, `:472`, `:481-487`; `REPRO.md:5`, `:147-155`. Live: `2026-12-24T01:01:35Z` `gh issue view 2 --repo song-nguyet/song-nguyet.github.io --json ...` → `state: OPEN`, `number: 2`, `updatedAt: 2026-12-24T00:52:06Z`, `comments: []`, title `Call for independent reproductions: Baseline 2026 + NeuraleseBench v2 (currently 0 external)`, URL `https://github.com/song-nguyet/song-nguyet.github.io/issues/2`. `PHASE0.md:95` ghi Issue #2 được làm mới 2026-12-24 để bao phủ C16–C31 (gồm C24–C31) và NTP v0.4 | External reproducer; owner chỉ cập nhật ledger khi có báo cáo bên thứ ba hợp lệ |
| External expert review | **0 — external** | Brief `docs/company/brief-2026-12-24.md:20-21`; `PHASE0.md:4`; `CLAIMS.md:472` (không có external reproduction/audit) | External reviewer; không nâng trạng thái khi chưa có bằng chứng công khai |
| Security audit | **0 — external** | Brief `:20-21`; `PHASE0.md:4`; `CLAIMS.md:262` (C22 nêu rõ không phải security audit), `CLAIMS.md:148` (AXIOM chưa được audit bên ngoài), `CLAIMS.md:472` | External security auditor; không nâng trạng thái khi chưa có audit công khai |
| **Phase 0 tổng thể** | **CHƯA HOÀN TẤT** | Tổng hợp các blocker trên; `PHASE0.md:4`, `:19`, `:97-99`; deadline `PHASE0.md:3` | Còn phụ thuộc owner/thiết bị/external |

## 5. Checklist hành động cho owner và external reproducer

### 5.1 Owner / maintainer

1. **PyPI:** thêm pending trusted publisher một lần theo thông số ở `PHASE0.md:63`; chạy workflow `publish_pypi.yml` với ref `v4.1.0`; sau đó chạy lại kiểm tra `GET https://pypi.org/pypi/neuralese-sdk/json` (kỳ vọng HTTP 200) và ghi kết quả vào `PHASE0.md` khi đã xác minh.
2. **Profile bio & pins:** chạy `gh auth refresh -h github.com -s user`; cập nhật bio theo mẫu `PHASE0.md:72`; chỉnh pinned repos bằng GitHub UI theo gợi ý `PHASE0.md:75` (không dùng token thiếu scope để tự động hóa pins).
3. **Thiết bị vật lý:** tải APK `Neuralese_Pocket_Lab_v4.0.0.apk` từ release `v4.0.0` (`PHASE0.md:89`), xác nhận kích thước 637,776 bytes và SHA-256 `e095aad4734accacbed80c1ecede66a6efed76ac4520aa3112d194f9c68eec01` (`CLAIMS.md:162`), cài lại trên phone vật lý, chạy smoke test offline NTP v0.1–v0.3 (`PHASE0.md:90`).
4. **Hai phone:** kết nối thiết bị vật lý thứ hai, chạy harness trong `demo/README.md` (`PHASE0.md:91`), lưu raw output vào `demo/results/`, ghi rõ build/hash và môi trường; không tuyên bố demo hai phone đã xong nếu chưa có output.
5. **Fork:** **không xóa fork nào**; không gọi `gh api -X DELETE` trên fork (`PHASE0.md:77-85`).
6. **External ledger:** giữ external reproductions = 0 cho đến khi có báo cáo bên thứ ba thực sự chạy và được ghi vào external ledger (`CLAIMS.md:481-487`, `PHASE0.md:95`, `:97-99`). Không tự nâng expert review/security audit.
7. **Nếu cập nhật `PHASE0.md`/`ROADMAP.md`:** chỉ cập nhật với bằng chứng đã xác minh (DOI, workflow run, output thiết bị, ledger row) và **giữ Phase 0 chưa hoàn tất** cho đến khi các blocker được đóng thật (`PHASE0.md:97-99`).

### 5.2 External reproducer (người ngoài)

1. Đọc `CLAIMS.md` (đặc biệt C24–C31 ở `CLAIMS.md:48-55`, `:279-438`; lưu ý giới hạn/negative results) và `REPRO.md`.
2. Chọn entry point:
   - C01–C04: `git clone https://github.com/song-nguyet/song-nguyet.github.io.git && cd song-nguyet.github.io && make repro` (`REPRO.md:16-20`) hoặc container `docker run --rm ghcr.io/song-nguyet/neuralese-repro:latest` (`REPRO.md:36-38`).
   - C16–C31: dùng đúng lệnh trong `REPRO.md:149-155`; nhánh C24–C31 liệt kê lệnh cho từng claim (`bench/run_causal_relay_audit.py`, `run_causal_relay02.py` … `run_causal_relay08_reverse_w2s.py`), kèm seed/checkpoint; đối chiếu `CLAIMS.md` từng dòng evidence.
3. Ghi rõ môi trường (OS, kiến trúc, Python, NumPy/Pillow, CPU/RAM), lệnh chính xác, giá trị claimed vs observed, log/artifact/checkpoint hash (`REPRO.md:157-168`).
4. Mở **Reproduction report** issue theo template; kết quả “không tái lập được” cũng là kết quả hợp lệ; chỉ ghi external ledger khi có bằng chứng công khai và có sự đồng ý của reporter (`CLAIMS.md:481-495`).
5. **Không** coi cổng kiểm toán nội bộ (hash/strict-JSON/schema) là external reproduction; trạng thái hiện tại vẫn là **0 external** (`CLAIMS.md:4`, `:472`).

## 6. Nguồn tham chiếu chính (đường dẫn + dòng)

- **Kế hoạch & brief:** `evolution/pending/current.md:3-49` (T2 ở dòng 25; ràng buộc ở 13-20); `docs/company/brief-2026-12-24.md:17-23`, `:35-44`, `:56-67`.
- **Claims ledger:** `CLAIMS.md:3-6` (version/freeze/external 0/Zenodo), `:48-55` (bảng C24–C31), `:279-438` (chi tiết C24–C31; C24 `:279-298`, C25 `:300-317`, C26 `:319-334`, C27 `:336-353`, C28 `:355-378`, C29 `:380-397`, C30 `:399-419`, C31 `:421-438`), `:472` (không claim external), `:481-495` (external ledger & cách challenge), `:499-520` (change log).
- **Phase 0 & lộ trình:** `PHASE0.md:4` (trạng thái), `:8-17` (exit criteria), `:21-57` (Zenodo 14/14), `:61-63` (PyPI), `:65-75` (bio/pins), `:77-85` (fork), `:87-91` (APK/phone), `:93-95` (external/Issue #2), `:97-99` (close-out); `ROADMAP.md:60-70` (Phase 0), `:90` (external target Phase 1).
- **Repro:** `REPRO.md:3-5`, `:16-20`, `:36-54`, `:56-72`, `:147-168`; `Makefile:11-12`; `.github/workflows/repro.yml`; `.github/workflows/repro-image.yml`.
- **Zenodo ledger:** `zenodo-dois.json:2-4` (`verified_at`, `count: 14`, `records` 14).
- **Report C24–C31:** các file trong bảng 3.1; vị trí khóa: `hypotheses` (`bench/causal_relay_audit_report.json:4469`, `bench/causal_relay_02_report.json:710`, `bench/causal_relay_03_report.json:518`, `bench/causal_relay_04_report.json:919`, `bench/causal_relay_05_report.json:1959`, `bench/causal_relay_06_report.json:1539`, `bench/causal_relay_07_report.json:992`, `bench/causal_relay_08_report.json:1252`), `artifacts` (`:6661`, `:1055`, `:586`, `:993`, `:2016`, `:1604`, `:1058`, `:1314`), `evidence_class` (`:6`, `:6`, `:6`, `:6`, `:7`, `:7`, `:7`, `:8`), `run_signature` C28–C31 (`:4`, `:4`, `:4`, `:5`).
- **C24 per-item:** `bench/causal_relay_audit_per_item.json` (SHA-256 `0989fb28…`, khớp `CLAIMS.md:298` và `bench/causal_relay_audit_report.json:6665`).
- **Splits:** `bench/splits/SHA256SUMS:1-10`; các file split trong §3.2; `bench/splits/relay_neutral_align_v1.json` (canonical `884a52a9…`, khớp `CLAIMS.md:397`).
- **Scripts/spec:** `bench/run_causal_relay_audit.py`, `bench/test_causal_relay_audit.py`, `docs/superpowers/specs/2026-12-22-causal-relay-audit-design.md`; `bench/run_causal_relay02.py`, `bench/qwen25_streaming.py`, `bench/build_causal_relay02_split.py`, `docs/superpowers/specs/2026-12-23-causal-relay-02-contextual-sender-design.md`; `bench/run_causal_relay03.py`; `bench/run_causal_relay04_stitching.py`, `bench/build_causal_relay04_oot_split.py`; `bench/run_causal_relay05_l24_lowrank.py`; `bench/build_causal_relay06_neutral_corpus.py`, `bench/run_causal_relay06_residual_stitch.py`; `bench/run_causal_relay07_dualbasis_and_ceiling.py`; `bench/run_causal_relay08_reverse_w2s.py` (tất cả tồn tại tại thời điểm kiểm tra).

## 7. Lệnh tái kiểm & kết quả live (UTC)

### 7.1 Kiểm hash, strict-JSON finite, split canonical hash, seed/flag

Chạy từ root repo (read-only; không sửa gì):

```bash
python3 - <<'PY'
import json, hashlib, pathlib, math
root = pathlib.Path('.').resolve()
def raw(p): return hashlib.sha256((root / p).read_bytes()).hexdigest()
def reject(x): raise ValueError('non-finite ' + x)
def finite(o):
    if isinstance(o, float): return math.isfinite(o)
    if isinstance(o, dict): return all(finite(v) for v in o.values())
    if isinstance(o, list): return all(finite(v) for v in o)
    return True
def csha(p):
    o = json.loads((root / p).read_text(), parse_constant=reject)
    b = json.dumps(o, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(b).hexdigest()

claims = {
 'C24': ('bench/causal_relay_audit_report.json', '9e7c6ad8b1aec3e698be5b0f3b308575704ce32d9f1036d4aba603257f37171b',
         'assets/causal_relay_audit.png', '9fa3504ae20d79a96d6816bd35d223b10a5acd08ded69b948ad37e695a166199',
         [1,1,1,0], [4101,4102,4103,4104,4105]),
 'C25': ('bench/causal_relay_02_report.json', 'b6a6c96114717af2526f9e03f591caab54a12fe022ef4952dd45a98ff455720b',
         'assets/causal_relay_02.png', 'f32c4f698ffc89c1784d961d853962d25c29bcbe85cb4e3bb6b5a07b66aad324',
         [0,0,0,1], [5101,5102,5103,5104,5105]),
 'C26': ('bench/causal_relay_03_report.json', 'a21554cbb7bcc9cf4acd654990b0b3927ed68153d88fd212c95f97b5a137a311',
         'assets/causal_relay_03.png', '9238c19828a05ab6986a45250091721b44f6418eedc2432b852500b2df11acb7',
         [1,0,0,0], [6101,6102,6103,6104,6105]),
 'C27': ('bench/causal_relay_04_report.json', '4e9657940aa452d3f31abbd5c9bdd3fe023aecc71b0c80604cdd154049455747',
         'assets/causal_relay_04_stitching.png', '49df7248d6f6983c879a32239a3622604b8ff02d072577b89608528f799e1e54',
         [0,0,0,0], [7101,7102,7103,7104,7105]),
 'C28': ('bench/causal_relay_05_report.json', '53f0f3f1cfecdc8715bded1e0946d28adb95a355b79a534bf98d31b43ce9e08b',
         'assets/causal_relay_05_l24_lowrank.png', 'a3b903ca8352774999e456a0c98dbbf007b4940e1cbf0733e263edc2d5a20d00',
         [1,1,1,1], [8101,8102,8103,8104,8105]),
 'C29': ('bench/causal_relay_06_report.json', 'd55b684f85acdb470e7346bdbb0f50c3e86e4993b150d7db86f0400092b88259',
         'assets/causal_relay_06_residual_stitch.png', '4abc0bc3dd83f31c80a20ce5ff95b17d53ca2cbc708449ae0dfababd6f916b81',
         [0,1,0,0], [9101,9102,9103,9104,9105]),
 'C30': ('bench/causal_relay_07_report.json', 'c2a4eb37d7b8057c943ef0fab4d0523f1d98d19af03678adc2d01543f768f8f2',
         'assets/causal_relay_07_dualbasis_pareto.png', '180f77033b65d1da04af5ca9b6ec0ab24ffec039138f55513184346668a09073',
         [1,1,0,0], [10101,10102,10103,10104,10105]),
 'C31': ('bench/causal_relay_08_report.json', 'fe56659c7eafa7a635c6b7613cf73d7047f8666456a1e717364645f25b8b5217',
         'assets/causal_relay_08_reverse_w2s.png', '75d78f383d2e4344396dbf9fe3fd6e9cbc74b593d7ec73f87c68c0d86ec0a89b',
         [1,1,1,0], [11101,11102,11103,11104,11105]),
}
for cid, (rep, rh, fig, fh, flags, seeds) in claims.items():
    o = json.loads((root / rep).read_text(), parse_constant=reject)
    got = [int(bool(o['hypotheses'][h]['supported'])) for h in ('H1','H2','H3','H4')]
    sd = (o.get('design') or o.get('split') or o.get('splits') or {}).get('seeds')
    ok = (raw(rep) == rh and raw(fig) == fh and finite(o) and got == flags and sd == seeds
          and (root / o['artifacts']['figure_path']).exists()
          and o['artifacts']['figure_sha256'] == fh
          and (root / o['artifacts']['report_path']).exists())
    print(cid, 'PASS' if ok else 'FAIL', got)

splits = {
 'bench/splits/relay_causal_audit_v1.json': '7296a9ec77ef74109407b5347fa620700feed0ada9d223fbe2b882274f2951c9',
 'bench/splits/relay_contextual_audit_v1.json': '9b623f1e44ef4d3d4867a33ac7f02dc66bb31d27c03c1af14504c49bfe560069',
 'bench/splits/relay_contextual_audit_v2.json': '9cf086557cd68b9eb46d9ae53fe980e686392d24dde53593547091cda8bc6bc0',
 'bench/splits/relay_oot_paraphrase_v1.json': 'f1d3f54ed21469d3ba02a4a14d3c053c87a0f1c60d9e51993b84a6a60acf5a54',
 'bench/splits/relay_neutral_align_v1.json': '884a52a97be06662bb435b9724ca2c59b45a555586ce97a45f4d9979c6fe8ab1',
}
for p, h in splits.items():
    print(p, 'canonical_ok' if csha(p) == h else 'CANONICAL_MISMATCH', 'raw_differs' if raw(p) != h else 'raw_equal')
PY
```

Kết quả đã chạy trong đợt kiểm: **C24–C31 tất cả PASS**; 5 split canonical_ok và raw_differs; strict JSON finite PASS cho 8 report + `causal_relay_audit_per_item.json`; C24 per-item raw SHA-256 `0989fb28af2ab71dd0ea0512f6ce4ebb2ad67578db4d858d6532dfbb61b812d7` khớp.

### 7.2 Live checks (kết quả thực tế, không chỉnh sửa)

| Kiểm tra | Thời điểm UTC | Lệnh | Kết quả |
| :--- | :--- | :--- | :--- |
| PyPI `neuralese-sdk` | `2026-12-24T01:01:29Z` | `python3` `urllib.request.urlopen('https://pypi.org/pypi/neuralese-sdk/json', timeout=15)` | `HTTPError 404 Not Found` |
| `adb devices` | `2026-12-24T01:01:35Z` | `adb devices` | `List of devices attached` + danh sách **rỗng** |
| GitHub auth scopes | `2026-12-24T01:01:35Z` | `gh auth status` | đăng nhập `song-nguyet`; scopes `gist`, `read:org`, `repo`, `workflow` (không có `user`) |
| Issue #2 | `2026-12-24T01:01:35Z` | `gh issue view 2 --repo song-nguyet/song-nguyet.github.io --json number,title,state,updatedAt,url,comments` | `state: OPEN`; `updatedAt: 2026-12-24T00:52:06Z`; `comments: []`; title `Call for independent reproductions: Baseline 2026 + NeuraleseBench v2 (currently 0 external)`; URL `https://github.com/song-nguyet/song-nguyet.github.io/issues/2` |
| Repro Container run | 2026-12-24 (sau 01:01Z) | `gh run view 50710755624 --repo song-nguyet/song-nguyet.github.io --json displayTitle,status,conclusion,event,headSha,createdAt,updatedAt,url` | `conclusion: success`; `createdAt: 2026-12-21T01:56:09Z`; `updatedAt: 2026-12-21T01:58:43Z`; `headSha: 8f8eab39a160c114ca88f2480ba0d595d9b38f4d`; title `ci: add CPU reproduction container image and GHCR workflow`; URL `https://github.com/song-nguyet/song-nguyet.github.io/actions/runs/50710755624` |
| Số fork hiện tại (read-only) | `2026-12-24T01:04:15Z` | `gh repo list song-nguyet --fork --limit 100 --json name --jq 'length'` | `41` (PHASE0 ghi 40 theo audit 2026-12-20; xem bảng 4.1) |

### 7.3 Rust/CI/commit

- Không chạy `make repro`, không chạy script huấn luyện C24–C31, không chạy `bench/verify_evidence.py`/`bench/test_verify_evidence.py` (đang được Engineer tạo song song; ngoài phạm vi T2 này).
- Không có `git commit`/`push`; không sửa artifact/split/`CLAIMS.md`/`PHASE0.md`/`ROADMAP.md` hoặc file C32. Kiểm tra `git status` cuối đợt chỉ để xác nhận file mới trong `docs/company/`.
