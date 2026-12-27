# Handoff — Follow-up hết stale `HEAD`, ghim C39–C47, cổng chống trôi tài liệu chữ ký (2026-12-27)

- **Ngày:** 2026-12-27 (UTC; giờ máy +07)
- **Người bàn giao:** Minh (CEO) — công ty agent
- **Trạng thái bằng chứng:** **sửa tài liệu provenance nội bộ + kiểm tra tĩnh offline** — **KHÔNG** phải claim mới, **KHÔNG** phải external reproduction. **External independent reproductions = 0**, expert review = 0, security audit = 0; **Phase 0 CHƯA hoàn tất**; C39–C47 vẫn `internal_self_reported`; Baseline 2026 `v5.0.0` giữ nguyên.
- **Bối cảnh & duyệt:** người dùng chấm đợt sửa bản đồ chữ ký C39–C42 (2026-12-26) **1/5**, nêu lỗi cụ thể, rồi duyệt trọn gói follow-up (`ok all` → `go`). Thi hành **inline trong phiên CEO** (T1–T4; không gọi subagent). Bản lưu kế hoạch sau khi đóng đợt: `evolution/pending/archive/2026-12-27-c39-c47-signature-doc-drift.md`.
- **Snapshot repo khi kiểm tra:** `570d07f69e9afe0d70865e01cc87cd4398edaca3` (`main`, khớp `origin/main` lúc bắt đầu; runner C39–C47 và report không đổi từ `d8d6253`). Trong lúc QA, workstream khác sửa `bench/run_causal_relay28_c48b.py` (ngoài phạm vi) — không đọc/sửa/stage file đó.

## Tóm tắt kết quả

- **Hết stale `HEAD`:** `ROADMAP.md:225` và `RESEARCH_PROGRAM_2027.md:79` (C42) đổi `post-`db35c7d` `HEAD` yields `2ccbea9e308abb7c`` → `audit HEAD `d8d6253`` + runner SHA-256 `2c9993bd…`; `REPRO.md:168–172` (C43–C47) bỏ `shifted `HEAD``/`matches `HEAD``, ghim executed/report + current runner signature + runner SHA-256. C39–C42 giữ nguyên mốc audit HEAD `d8d6253` + runner SHA đã sửa 2026-12-26.
- **Cổng chống trôi tự động:** `bench/verify_signature_docs.py` (stdlib-only, AST tĩnh, không import/chạy runner) tái tính 9/9 chữ ký C39–C47 + runner SHA-256, đối chiếu report JSON, bullet `REPRO.md`, dòng C42 ở `ROADMAP.md`/`RESEARCH_PROGRAM_2027.md`; fail nếu drift hoặc còn bare `HEAD`. `bench/test_verify_signature_docs.py` có 14 test. `.github/workflows/evidence.yml` thêm trigger 3 tài liệu + 2 bước chạy cổng/test (giữ action SHA pin sẵn có).
- **Làm rõ G10:** "đóng G10" chỉ nghĩa phần lệch/stale trong phạm vi tài liệu đã sửa (bản đồ chữ ký + hết stale wording + cổng chống trôi). Không tạo bằng chứng provenance mới, không đóng thêm gap nào trong ma trận T2 G1–G16; nợ `runner_head_signature_not_recomputed` của audit T3 committed vẫn còn; C39–C47 vẫn `internal_self_reported`; external 0/0/0; Phase 0 chưa hoàn tất. Chi tiết: `docs/company/followup-2026-12-27-c39-c47-signature-doc-drift.md` §3.

## Sản phẩm bàn giao và hash

| File | Dòng / bytes | SHA-256 | Trạng thái |
|---|---|---|---|
| `REPRO.md` | 193 / 22.805 | `6851409026ffe8afa4cdbe3e55fd44b5c7a33cb2bbba41c1bd93aeaccc43fce9` | sửa (C43–C47) |
| `ROADMAP.md` | 230 / 31.792 | `8db01f0cb149078fa64b3a11942e8cf499a7f791ced731dd7b2e47f64d9fcb02` | sửa (C42) |
| `RESEARCH_PROGRAM_2027.md` | 156 / 26.509 | `b2df683e5ac923d61b2b617541b319854b71edf0bf05916c8136d5765af749be` | sửa (C42) |
| `.github/workflows/evidence.yml` | 59 / 1.542 | `c7ce564b5b2774e950a2bb4963b1f9357f4b28921b51c054767268980a73d74b` | sửa (triggers + 2 bước cổng) |
| `bench/verify_signature_docs.py` | 766 / 30.073 | `2be91d6709f39517c5f4bf32fac9727b4f24ebf7f92aa05b903ab411c1a867d6` | mới (cổng) |
| `bench/test_verify_signature_docs.py` | 418 / 16.416 | `6b54dc73958904472b80569d4f2ba0cfa1d70a4f610fefc21127f5348d3ba917` | mới (14 test) |
| `docs/company/followup-2026-12-27-c39-c47-signature-doc-drift.md` | 62 / 9.274 | `b946df0e7a425e8141ce5f29c3739d1080ee8969d5348c0b6c0aeababa05153a` | mới (follow-up/G10) |
| `docs/company/qa-report-2026-12-27-c39-c47-signature-doc-drift.md` | 89 / 9.258 | `08f8037e31c676f51fd298e42f30c4af76e22c9fca09b014eef055bbe9f0466c` | mới (QA T3) |
| `docs/company/handoff-2026-12-27-c39-c47-signature-doc-drift.md` | file này | — | mới (handoff T4) |

Cập nhật tiến hoá ngoài repo: `evolution/log.md`, `evolution/metrics.md`, `evolution/lessons/{ceo,pm,engineer,qa}.md`, đề xuất `evolution/proposals/2026-12-27-doc-fix-ceremony-reduction.md`, cập nhật đề xuất cũ `2026-12-26-signature-map-fix-score-1.md`, archive `evolution/pending/archive/2026-12-27-c39-c47-signature-doc-drift.md`.

## Chữ ký C39–C47 (tái tính tĩnh độc lập 9/9)

| Claim | Executed/report sig | Current runner sig | Runner SHA-256 |
|---|---|---|---|
| C39 | `b6056ffc7733aad0` | `c32011e295d85ff0` | `b67d7165cbc8a7b7c403b3082c51772eca4d70f80c22d3f3da4da62742b98878` |
| C40 | `1119174095fcec31` | `73793c738c6967f0` | `b5635471d5d1c482ce780793ca17b07d8152845544c2fc180fbba6f48ebbc6dc` |
| C41 | `a2818780d083c461` | `34d873552b09cae9` | `e96c5e82bb87693c6e38140c4259a276e125e503000c2fad78c114dd310557ae` |
| C42 | `63fd306b036de603` | `2ccbea9e308abb7c` | `2c9993bdddb862377604982fb7842b8aae106772d40c1ba746fa3a501895cabb` |
| C43 | `2dc69e0a3e552eb8` | `25376c458a924d32` | `52801c45ca90649a07c37ea6a1281610ed12c131c06cd87323fb300af001cca3` |
| C44 | `d2004253ad8908f2` | `d2004253ad8908f2` | `d1ae8dbf22601e19f4b2332bffd19b9ccddf8d6134361d521c4f33b5c96c2081` |
| C45 | `7439b2d7fa05614b` | `7439b2d7fa05614b` | `23bd8ac262510ee4c07ecba4960f7b5eaa816a4c87318dae3c3f3b31b4ee634f` |
| C46 | `5601ce574a3060e4` | `5601ce574a3060e4` | `bb27911dfb90931e576e859a64b2cd101f5d4b59763b3e5874e91f1d55dfde7b` |
| C47 | `1d259d7901d69053` | `1d259d7901d69053` | `d2ba254b6c544db3dc8f28578e840c6293fad99ecb4fa3cbcb54d1ccb58a1aa4` |

QA tự viết evaluator AST độc lập (khác implementation cổng) + `sha256sum` runner, khớp 9/9 với report JSON và bảng trên.

## Kiểm tra local (QA + T4)

- `python3 -B bench/verify_signature_docs.py --root .` → PASS 9/9, 0 lỗi; in rõ external 0/0/0, Phase 0 incomplete.
- `python3 -B bench/test_verify_signature_docs.py -v` → 14/14 OK.
- `python3 -B bench/verify_evidence.py --root .` → PASS 0 lỗi/21 cảnh báo (`[external-skip]`); `test_verify_evidence.py` 15/15 OK; `test_audit_c39_c42_provenance.py` 14/14 OK.
- Full audit ra file tạm → exit 0 `PASS_WITH_DISCLOSED_CAVEATS`, 4 claim, `hard_errors=0`; gap `runner_head_signature_not_recomputed` vẫn còn ở 4/4 claim; `--verify-only` JSON committed → exit 0.
- Mutation trên bản copy ngoài repo (baseline + 4 mutation: stale `HEAD` ROADMAP, thiếu runner SHA REPRO C46, runner C45 đổi, report C40 đổi) → baseline exit 0, cả 4 exit 1 đúng lỗi.
- `git diff --check` sạch; diff tracked phạm vi 19 insertions/7 deletions; mọi report/figure/runner/extractor/audit/snapshot cũ, `CLAIMS.md`, C48/C49 bullets, 3 file sibling UCB/JKO và file workstream khác không đổi/không stage.

## Commit/push & CI

- **Commit chính:** `bc1e5d0f938879c1c200af3f8e9881fca921c09f` (`bc1e5d0`, `docs(C39-C47): pin signature map, remove stale HEAD, add offline drift gate`) — 9 file, 1430 insertions/7 deletions: 4 file sửa (`REPRO.md`, `ROADMAP.md`, `RESEARCH_PROGRAM_2027.md`, `.github/workflows/evidence.yml`) + 2 script mới (`bench/verify_signature_docs.py`, `bench/test_verify_signature_docs.py`) + 3 tài liệu `docs/company/` (follow-up, QA, handoff). Stage tường minh theo đường dẫn, không `git add -A`; `git diff --cached --name-status` chỉ 9 file trên; không gồm `a5bcec4` (commit của workstream khác cho `bench/run_causal_relay28_c48b.py` đã có sẵn trên `origin/main` trước khi push) hay bất kỳ thay đổi khác. Push `a5bcec4..bc1e5d0 main -> main`.
- **CI commit `bc1e5d0` — tất cả success:**
  - Evidence Integrity Gate run `52031664274` → **success** lúc `2026-12-27T00:29:41Z` (log thực tế đã đọc): bước gate cũ `RESULT: PASS (0 errors, 21 warnings)` (toàn bộ `[external-skip]`); `test_verify_evidence.py` 15/15 OK (0.625s); bước mới `verify_signature_docs.py --root .` in `SIGNATURE DOC DRIFT CHECK — INTERNAL STATIC CONSISTENCY ONLY (C39-C47)` + `RESULT: PASS (9 runner signatures recomputed, 9 report pins and doc pins checked, 0 errors)`; `test_verify_signature_docs.py` 14/14 OK (0.553s); cả 4 bước gate/test đều `success`.
  - Flagship Empirical Paper & Bench v2 Schema Check run `52031664286` → **success** (`00:30:08Z`).
  - Pages build and deployment run `52031663892` → **success** (`00:30:24Z`).
  - Repro run `52031664283` → **success** (`00:31:45Z`).
- Cập nhật mục commit/push/CI này bằng một commit riêng chỉ chạm handoff (theo quy trình các đợt trước); kết quả CI của commit cập nhật handoff được ghi trong `evolution/log.md`.

## Việc đã xong / chưa xong

### Đã xong

- Sửa nốt stale wording `ROADMAP.md:225`, `RESEARCH_PROGRAM_2027.md:79` (C42) và `REPRO.md:168–172` (C43–C47); ghim C43–C47 executed/current sig + runner SHA-256.
- Thêm cổng kiểm tra tự động `bench/verify_signature_docs.py` + 14 test + trigger/steps CI; output luôn nêu internal static only, external 0/0/0, Phase 0 incomplete.
- Viết follow-up doc làm rõ G10 vs ma trận gap G1–G16 và nợ `runner_head_signature_not_recomputed`; viết QA report `approved: true`, `score: 5/5` nội bộ, 0 lỗi Critical/Important, 2 Minor observation ngoài phạm vi/giới hạn.
- Viết đề xuất giảm nghi thức `evolution/proposals/2026-12-27-doc-fix-ceremony-reduction.md` (chưa áp dụng; không sửa `SKILL.md`), cập nhật evolution/archive.

### Chưa xong / còn mở (không tuyên bố hoàn tất)

- Ma trận gap provenance T1/T2 G1–G16 giữ nguyên; các gap cần owner/không kiểm offline (G7–G9, G11–G15) vẫn mở; audit T3 committed vẫn ghi `runner_head_signature_not_recomputed` và `post_refactor_signature_recomputed=false`.
- C48/C49 (`REPRO.md:173–174`) vẫn còn câu `HEAD` theo thiết kế (workstream khác quản lý); `CLAIMS.md` có thể trôi do workstream khác.
- Đề xuất giảm nghi thức sửa tài liệu đang chờ người dùng duyệt; không có thay đổi `SKILL.md`/quy trình nào được áp dụng trong đợt này.
- External independent reproductions = 0, expert review = 0, security audit = 0; **Phase 0 chưa hoàn tất**; C39–C47 vẫn `internal_self_reported`; Baseline 2026 `v5.0.0` không đổi.
