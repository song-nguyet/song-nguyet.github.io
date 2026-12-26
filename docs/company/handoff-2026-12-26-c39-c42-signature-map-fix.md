# Handoff — Sửa bản đồ `run_signature` C39–C42 trong tài liệu (đóng G10)

- **Ngày:** 2026-12-26 (UTC)
- **Người bàn giao:** Minh (CEO) — công ty agent
- **Trạng thái bằng chứng:** **sửa tài liệu provenance nội bộ, chỉ đọc nguồn/thí nghiệm** — **KHÔNG** phải claim mới, **KHÔNG** phải external reproduction. **External independent reproductions = 0**, expert review = 0, security audit = 0; **Phase 0 CHƯA hoàn tất**; Baseline 2026 `v5.0.0` giữ nguyên đóng băng; không tạo Decalogy v6; không xóa fork nào; C39–C42 vẫn `internal_self_reported`.
- **Kết luận:** **G10 đã đóng trong tài liệu.** Sáu tài liệu liên quan C39–C42 đã bỏ câu stale `HEAD yields 9ff778cf9862a82d` của C41 và ghi bản đồ chữ ký đầy đủ, ghim theo commit/SHA-256 runner và audit HEAD `d8d6253`: C39 `c32011e295d85ff0`, C40 `73793c738c6967f0`, C41 `34d873552b09cae9` (sau `70081e2`; `9ff778cf9862a82d` chỉ còn là chữ ký lịch sử tại `db35c7d`), C42 `2ccbea9e308abb7c`; executed/report signature giữ nguyên không tráo. Không thay đổi bất kỳ số liệu, bảng điểm, CI, p-value, seed, threshold, hash report/figure/artifact, hypothesis/verdict hay kết luận khoa học nào. Báo cáo/JSON audit/QA/handoff cũ giữ nguyên làm snapshot lịch sử. **Các gap provenance khác G1–G16 vẫn mở**; external = 0/0/0; Phase 0 chưa hoàn tất.
- **Kế hoạch:** `evolution/pending/current.md` (đợt 2026-12-26, đã được người dùng duyệt `ok all`); bản lưu sau khi đóng đợt: `evolution/pending/archive/2026-12-26-c39-c42-signature-map-fix.md`.
- **Snapshot:** hub HEAD `d8d6253212c73aba06f3483deb1611f6f97de150` (`main`, khớp `origin/main`) trong suốt T1–T4 QA; QA chạy lúc `2026-12-26T08:18–08:23Z`.
- **Commit/push/CI:** commit `e6a67376eaec878a9364bb0c600120997d6261c7` (9 file trong phạm vi, tạo `2026-12-26T15:24:21+07:00` / `08:24:21Z`) đã push lên `origin/main`; CI **Evidence Integrity Gate** run `51921447667` trên `e6a6737` **success** lúc `08:24:55Z` (gate PASS 0 lỗi/21 cảnh báo, 15/15 test OK). Bản cập nhật mục push/CI này được commit riêng sau đó; CI của commit cập nhật ghi trong `evolution/log.md`. Chi tiết ở mục "Commit/push & CI".

## Tóm tắt

Đợt T1–T4 sửa tài liệu C39–C42 hoàn tất trong phạm vi được duyệt, không sửa artifact/kết quả khoa học:

- **T1 (PM — Lan):** `docs/company/brief-2026-12-26-c39-c42-signature-map-fix.md` (87 dòng, 10.942 B) — mục tiêu, bản đồ chữ ký, phạm vi 6 file, non-goals, định nghĩa "đúng chữ ký theo commit/SHA runner", **8 tiêu chí nghiệm thu đo được**.
- **T2 (Engineer — Tuấn):** tái tính `compute_run_signature()` + SHA-256 runner tại HEAD cho C39–C42 (4/4 khớp); sửa đúng 6 tài liệu: `CLAIMS.md` (C39–C42 evidence/limits), `notes/019` (provenance C39), `notes/020` (provenance C40), `notes/021` (provenance C41), `REPRO.md` (khối portability signature C39–C42), `bench/PREREG_DRAFT_K4_BUDGET.md` (boundary C41/C42). Diff: 6 files, 14 insertions(+), 12 deletions(-), chỉ ở câu provenance/signature; mọi hash 64-hex cũ còn nguyên.
- **T3 (QA — Khoa):** `docs/company/qa-report-2026-12-26-c39-c42-signature-map-fix.md` (124 dòng, 15.487 B) — `approved: true`, `score: 5/5`, **0 lỗi Critical/Important**, 2 Minor observation ngoài phạm vi/thiết kế snapshot. QA tái tính độc lập 4/4 chữ ký khớp; grep 6 file phạm vi không còn `HEAD yields 9ff778…`; diff review không đổi số liệu/kết luận; `verify_evidence.py --root .` PASS 0 lỗi/21 cảnh báo (toàn bộ `[external-skip]`); `test_verify_evidence.py` 15/15 OK; `test_audit_c39_c42_provenance.py -v` 14/14 OK; full audit ra file tạm `PASS_WITH_DISCLOSED_CAVEATS`, `hard_errors=0`, summary trùng JSON committed, claim status giữ nguyên; `--verify-only` JSON committed exit 0; toàn bộ report/figure/runner/extractor/audit script/test/JSON cũ và file dirty/untracked sibling UCB/JKO không đổi.
- **T4 (CEO — Minh):** kiểm cuối, viết handoff này, cập nhật `evolution/` (log, metrics, lessons ceo/pm/engineer/qa), archive kế hoạch, stage đúng 9 file trong phạm vi bằng đường dẫn tường minh, commit, fetch/rebase, push, kiểm CI Evidence và cập nhật mục push/CI bằng commit riêng.

**Cách thi hành:** **T1–T4 thực hiện inline trong phiên CEO** (không gọi subagent nào cho đợt này; phòng ban `ceo`, `pm`, `engineer`, `qa` đóng vai trò ghi trong brief/QA/handoff; không dùng `designer`/`marketing`/`researcher` theo kế hoạch đã duyệt). QA review độc lập trên worktree hiện tại; không có vòng sửa nào phát sinh.

## Bản đồ chữ ký C39–C42 đã ghi trong tài liệu

| Claim | Study ID | Executed/report sig | Prereg/result commit | Post-refactor / audit HEAD `d8d6253` | Runner SHA-256 hiện tại | Nơi ghi |
|---|---|---|---|---|---|---|
| C39 | `CAUSAL-RELAY-16` | `b6056ffc7733aad0` | `86c22ce` | `c32011e295d85ff0` (post-`db35c7d`) | `b67d7165cbc8a7b7c403b3082c51772eca4d70f80c22d3f3da4da62742b98878` | `CLAIMS.md:598`, `notes/019:36`, `REPRO.md:164` |
| C40 | `CAUSAL-RELAY-17` | `1119174095fcec31` | `7c74132` + `aeb21c9` | `73793c738c6967f0` (post-`db35c7d`) | `b5635471d5d1c482ce780793ca17b07d8152845544c2fc180fbba6f48ebbc6dc` | `CLAIMS.md:617`, `notes/020:58`, `REPRO.md:165` |
| C41 | `CAUSAL-RELAY-18` | `a2818780d083c461` | `4cce4d3` + `f539426` / `8ce1255` | `9ff778cf9862a82d` tại `db35c7d` → **`34d873552b09cae9`** sau `70081e2` | `e96c5e82bb87693c6e38140c4259a276e125e503000c2fad78c114dd310557ae` | `CLAIMS.md:634,636`, `notes/021:55`, `REPRO.md:166`, `bench/PREREG_DRAFT_K4_BUDGET.md:23` |
| C42 | `CAUSAL-RELAY-19` | `63fd306b036de603` | `059a5f4` | `2ccbea9e308abb7c` (post-`db35c7d`) | `2c9993bdddb862377604982fb7842b8aae106772d40c1ba746fa3a501895cabb` | `CLAIMS.md:658`, `REPRO.md:167`, `bench/PREREG_DRAFT_K4_BUDGET.md:23` |

- C41 còn ghi runner SHA lịch sử: executed/report `fe7bee86…` (`f539426`/`8ce1255`); tại `db35c7d` `c8068780…` → `9ff778…`; sau `70081e2` `e96c5e82…` → `34d873…`.
- C42 executed/report `63fd306b036de603` cũng là `--resume-sig`; post-`db35c7d`/audit HEAD `2ccbea9e308abb7c`.

## Sản phẩm bàn giao và hash

| File | Dòng / kích thước | SHA-256 | Trạng thái |
|---|---|---|---|
| `CLAIMS.md` | 857 dòng / 196.802 B | `2bcc734c7b5b97e94bf7e50ce33b5c1f89c809a6b45344905cba44cabbedcaa5` | T2 (sửa) |
| `REPRO.md` | 191 dòng / 20.806 B | `f07585c43fd3a0045b08cfc2bbb8c2e9a522afa18beea15d9fcdcdc03ebe7987` | T2 (sửa) |
| `bench/PREREG_DRAFT_K4_BUDGET.md` | 96 dòng / 17.891 B | `06a9c88a87bd7acee9b2364225de2b0dd92f09234c0bf38baf9fefcf6a9a593c` | T2 (sửa) |
| `notes/019-symmetric-qs-midlayer-record-and-compression-law.md` | 36 dòng / 5.296 B | `e8495d6d6352ebcab2e7a21089d798006add765104220c5e0454045a85183f09` | T2 (sửa) |
| `notes/020-blind-oot-4of4-and-copyhead-proof.md` | 58 dòng / 8.187 B | `08df43242b5f7420f7cdd4b95f264b1b5115616faf0562b45a8f7b29c5b08cda` | T2 (sửa) |
| `notes/021-same-family-ceiling-2hop-and-recency-bias.md` | 55 dòng / 9.234 B | `f4de2a5e8cb63c9a85af202cd6b79288fe4c33022f829494ad2a09549c44dc4b` | T2 (sửa) |
| `docs/company/brief-2026-12-26-c39-c42-signature-map-fix.md` | 87 dòng / 10.942 B | `2afc0bb9eab353e6739b4b2027a2f482a981ff7963c3b7e7802aee82b65f4996` | T1 (mới) |
| `docs/company/qa-report-2026-12-26-c39-c42-signature-map-fix.md` | 124 dòng / 15.487 B | `2a570e3586b90c510351189ef03a80c4db21a9f885b89c83b586f13736953104` | T3 (mới) |
| `docs/company/handoff-2026-12-26-c39-c42-signature-map-fix.md` | file này | — | T4 (mới) |

Cập nhật tiến hoá ngoài repo: `evolution/log.md`, `evolution/metrics.md`, `evolution/lessons/{ceo,pm,engineer,qa}.md`, archive `evolution/pending/archive/2026-12-26-c39-c42-signature-map-fix.md`.

## Bằng chứng chính (đọc trực tiếp, không sửa)

- **Tái tính chữ ký tại HEAD `d8d6253` (QA độc lập):** C39 `c32011e295d85ff0` / SHA `b67d7165…`; C40 `73793c738c6967f0` / `b5635471…`; C41 `34d873552b09cae9` / `e96c5e82…`; C42 `2ccbea9e308abb7c` / `2c9993bd…`. Executed sig C39 `b6056ffc…`, C40 `1119174095…`, C41 `a2818780…`, C42 `63fd306b…` vẫn khớp report JSON.
- **Stale đã hết trong phạm vi:** grep `HEAD … yields … 9ff778` trong 6 file phạm vi = none; `9ff778cf9862a82d` chỉ còn gắn `db35c7d` (runner SHA `c8068780…`). C39/C40/C41/C42 đều có post-refactor sig + runner SHA + audit HEAD `d8d6253`.
- **Không đổi khoa học/artifact:** `git diff --stat` = 6 files changed, 14 insertions(+), 12 deletions(-); `git diff --check` clean; 64-hex cũ trong 6 file không mất hash nào (chỉ thêm 6 runner SHA mới); `git diff --quiet` trên toàn bộ report JSON C39–C42, 4 figure, 7 runner/extractor, audit script/test/JSON cũ, 5 báo cáo C39–C42 đợt trước, `notes/022`, `ROADMAP.md`, `RESEARCH_PROGRAM_2027.md`, `bench/PREREG_DRAFT_K1_K3.md` → exit 0.
- **Snapshot cũ giữ nguyên:** JSON audit `ebc0146c2ca80c90a368a9d88fe148c7b2808b76625abd139b6c9366385ed32d`; T2 md `879128ea…`; QA cũ `21a726d4…`; handoff cũ `2249b17a…`; brief cũ `324b0b95…`; audit script `e056649b…`; test `35ad08c4…`.
- **Cổng kiểm tra:** `verify_evidence.py --root .` → `RESULT: PASS (0 errors, 21 warnings)` (21/21 `[external-skip]`); `test_verify_evidence.py` → 15/15 OK (2.853s); `test_audit_c39_c42_provenance.py -v` → 14/14 OK (2.375s); full audit ra file tạm → exit 0, `PASS_WITH_DISCLOSED_CAVEATS`, `claims=4`, `hard_errors=0`, summary trùng JSON committed; `--verify-only` JSON committed → exit 0.
- **Khác biệt audit tạm vs committed (dự kiến):** chỉ metadata thời điểm/HEAD (`d8d6253` vs `17b8653`), evidence snippet mới, `signature_mentions` thêm chữ ký mới, anchor snippet/cờ `db35c7d_mentioned`; C42 `post_refactor_signature_mentioned_in_section` false→true; mọi `detected` caveat, claim status (`C39 PASS`; `C40/C41/C42 PASS_WITH_DISCLOSED_CAVEATS`) và gap IDs 4/4/5/5 giữ nguyên.
- **File workstream khác không đụng (sibling repo):** `universal-cognitive-bus/README.md` (modified, `3928b83c…`), `jko-neuralese/python/check_pythia70m_parity.py` (untracked, `6a7ad9df…`), `jko-neuralese/python/gpt_neox_streaming.py` (untracked, `62a1925b…`).
- **Quan sát ngoài phạm vi:** `ROADMAP.md:225` và `RESEARCH_PROGRAM_2027.md:79` còn wording `HEAD yields 2ccbea9e308abb7c` cho C42 (giá trị đúng tại audit HEAD `d8d6253`); không sửa vì non-goal.

## Kiểm tra cuối của T4 (local)

- Chạy lại kiểm tra trước commit: `git status --porcelain --untracked-files=all` đúng 9 file trong phạm vi (6 file sửa + brief + QA report + handoff); `git diff --check` sạch; hash 9 file khớp bảng trên (trừ handoff tự thân).
- Các cổng/test QA đã chạy trên đúng nội dung 6 file sửa + brief + QA report ở trên; không có thay đổi nào sau QA ngoài file handoff này.
- Stage tường minh 9 đường dẫn (không `git add -A`), kiểm `git diff --cached --name-status` trước commit.

## Commit/push & CI

- **Commit chính:** `e6a67376eaec878a9364bb0c600120997d6261c7` — `docs(C39-C42): fix run_signature map (close G10) in 6 docs + brief/QA/handoff` (9 file trong phạm vi: 6 tài liệu sửa + brief T1 + QA report T3 + handoff T4), tạo lúc `2026-12-26T15:24:21+07:00` (`2026-12-26T08:24:21Z`). Stage tường minh 9 đường dẫn (không `git add -A`); `git fetch` + `git rebase --autostash origin/main` báo up-to-date; `git push origin main` thành công (`d8d6253..e6a6737`); worktree sạch sau push.
- **CI Evidence Integrity Gate:** run [`51921447667`](https://github.com/song-nguyet/song-nguyet.github.io/actions/runs/51921447667) trên `e6a6737` (tạo `08:24:39Z`) — **success** lúc `2026-12-26T08:24:55Z`. Log xác nhận gate `RESULT: PASS (0 errors, 21 warnings) — internal consistency only; external independent reproductions remain 0; Phase 0 not complete.` và `Ran 15 tests in 1.113s — OK`.
- **Cập nhật handoff:** mục commit/push/CI này được sửa bằng một commit riêng sau `e6a6737` (chỉ file handoff này); kết quả CI của commit cập nhật được ghi trong `evolution/log.md` và `evolution/pending/archive/2026-12-26-c39-c42-signature-map-fix.md`. Các workflow khác chạy cùng push (Paper schema check, Pages, Repro) không thuộc cổng bắt buộc của đợt này; trạng thái thực tế ghi trong `evolution/log.md`.

## Việc đã xong / chưa xong

### Đã xong (có bằng chứng)

- T1–T3 theo kế hoạch đã duyệt; QA `approved: true`, `score: 5/5`, 0 lỗi Critical/Important, 2 Minor observation ngoài phạm vi/thiết kế snapshot.
- **G10 đã đóng trong tài liệu:** 6 tài liệu C39–C42 có bản đồ signature đầy đủ, đúng commit/SHA runner; bỏ stale `HEAD yields 9ff778…`; C41 `9ff778…` chỉ còn là chữ ký lịch sử `db35c7d`.
- Không đổi bất kỳ số liệu/kết luận/artifact nào; mọi report/figure/runner/audit script/test/JSON cũ và file dirty/untracked sibling không đổi.
- T4: handoff + evolution + archive + commit/push/CI đã hoàn tất — commit chính `e6a6737` (9 file trong phạm vi), push `origin/main`, Evidence CI run `51921447667` success; mục push/CI trong handoff cập nhật bằng commit riêng sau đó.

### Chưa xong / còn mở (không tuyên bố hoàn tất)

- **Gap provenance T2 G1–G16 còn lại vẫn mở:** model/tokenizer revision/hash không nằm trong report/manifest C39–C42; raw per-item/pair-level không có; environment chỉ 4 trường; mtime cache C39/C41 trước prereg chưa disclosure; C39/C40 artifacts commit muộn `8f646fb`; C41/C42 artifacts local-only, cache C41 không hash-pin; audit T3 vẫn không tự tái tính HEAD signature và báo gap tự động 4/4/5/5; T2 G1–G16 chi tiết trong `docs/company/c39-c42-relay-provenance-audit-2026-12-26.md`.
- **Ngoài phạm vi, vẫn treo:** C48 `CAUSAL-RELAY-25` / C49 `CAUSAL-RELAY-26` (workstream khác, không đụng); external independent reproductions = 0, expert review = 0, security audit = 0; Phase 0 chưa hoàn tất; Baseline 2026 `v5.0.0` giữ nguyên; PyPI/APK.
- Không chạy lại thí nghiệm C39–C42; không tạo external reproduction; không nâng claim.

## Rủi ro & lưu ý

- `compute_run_signature()` băm chính file runner (`file_sha256(Path(__file__))`), nên bất kỳ sửa runner nào sau này (dù path-only) sẽ lại đổi chữ ký. Tài liệu đã ghim giá trị theo `d8d6253` + SHA-256 runner; lần sau phải ghi kèm commit/SHA mới, không dùng "HEAD yields" trống ngày.
- JSON audit committed là snapshot tại `2026-12-26T07:55:20Z` / HEAD `17b8653`; không chạy lại `--out` ghi đè vì trường volatile (`generated_at_utc`, `runtime_seconds`, `repo.status_short`) sẽ đổi hash. Full audit tạm chỉ ghi ra ngoài repo.
- `CLAIMS.md` có thể tiếp tục dịch chuyển do workstream C48/C49; nên trích dẫn bằng heading/hash/nội dung thay vì số dòng tuyệt đối.
- `PASS_WITH_DISCLOSED_CAVEATS` của T3 audit chỉ là kết luận kiểm tự động (hash/schema/commit/hypothesis + gap tự động), **không** thay thế ma trận gap thủ công T2 G1–G16 và **không** phải xác nhận provenance hoàn hảo hay external reproduction.
- Hai tài liệu ngoài phạm vi (`ROADMAP.md:225`, `RESEARCH_PROGRAM_2027.md:79`) còn wording `HEAD yields` cho C42 với giá trị hiện đúng; nếu muốn nhất quán tuyệt đối về sau, xử lý ở đợt tài liệu riêng.
