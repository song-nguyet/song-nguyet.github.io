# Brief — Sửa bản đồ `run_signature` C39–C42 trong tài liệu (đóng G10)

- **Ngày:** 2026-12-26
- **Người viết:** Lan (PM)
- **Trạng thái:** Brief phạm vi T1 cho kế hoạch `evolution/pending/current.md` ("Sửa bản đồ `run_signature` C39–C42 trong tài liệu (đóng G10)") đã được người dùng duyệt ngày 2026-12-26 (`ok all`).
- **Loại bằng chứng:** **sửa tài liệu mô tả provenance nội bộ, chỉ đọc nguồn/thí nghiệm** — **KHÔNG** phải claim mới, không tái lập độc lập, không chạy lại model/thí nghiệm. External independent reproductions = **0**, expert review = **0**, security audit = **0**; **Phase 0 chưa hoàn tất**.

## 1. Mục tiêu

Sửa các câu mô tả `HEAD` `run_signature` đã lỗi thời của C41 trong tài liệu, đồng thời ghi bản đồ chữ ký C39–C42 đầy đủ và neo theo commit/SHA runner:

- executed/report signature (bất biến, khớp report JSON hiện có);
- commit prereg/result tương ứng;
- chữ ký sau refactor path-only `db35c7d` (nếu có);
- chữ ký tại runner hiện tại / audit HEAD `d8d6253`, kèm SHA-256 runner.

Không thay đổi bất kỳ số liệu, kết quả, hypothesis/verdict, seed, threshold, hash artifact, hình, report hay kết luận khoa học nào. Đóng **G10** ở phần tài liệu; các gap provenance khác (G1–G16 còn lại) vẫn mở.

## 2. Sự thật đã tái tính tại thời điểm viết brief

- **HEAD:** `d8d6253212c73aba06f3483deb1611f6f97de150` (`main`, khớp `origin/main`); `git status --porcelain --untracked-files=all` rỗng.
- **Bản đồ chữ ký C39–C42 (tái tính từ runner hiện tại):**

| Claim | Study ID | Executed sig (report) | Prereg/result commit | Post-refactor / hiện tại | Runner SHA-256 hiện tại |
|---|---|---|---|---|---|
| C39 | `CAUSAL-RELAY-16` | `b6056ffc7733aad0` | `86c22ce` | `c32011e295d85ff0` (post-`db35c7d`) | `b67d7165cbc8a7b7c403b3082c51772eca4d70f80c22d3f3da4da62742b98878` |
| C40 | `CAUSAL-RELAY-17` | `1119174095fcec31` | `7c74132` + `aeb21c9` | `73793c738c6967f0` (post-`db35c7d`) | `b5635471d5d1c482ce780793ca17b07d8152845544c2fc180fbba6f48ebbc6dc` |
| C41 | `CAUSAL-RELAY-18` | `a2818780d083c461` | `4cce4d3` + `f539426` / `8ce1255` | `9ff778cf9862a82d` tại `db35c7d`; **`34d873552b09cae9`** sau `70081e2` / audit HEAD `d8d6253` | `e96c5e82bb87693c6e38140c4259a276e125e503000c2fad78c114dd310557ae` |
| C42 | `CAUSAL-RELAY-19` | `63fd306b036de603` | `059a5f4` | `2ccbea9e308abb7c` (post-`db35c7d` / audit HEAD `d8d6253`) | `2c9993bdddb862377604982fb7842b8aae106772d40c1ba746fa3a501895cabb` |

- **C41:** `db35c7d` thay hardcoded Termux paths bằng `_sibling_repo()` (không đổi thuật toán/math/seed/threshold) → runner SHA `c8068780615350bd011a4498d0e7f071e0a1a6b2e48b29bdfe37ebf96cfd8ec8`, sig `9ff778cf9862a82d`. Sau đó `70081e2` thêm font fallback + ghi JSON trước chart → runner SHA `e96c5e82…`, sig `34d873552b09cae9`. Report vẫn giữ executed sig `a2818780d083c461`.
- **C42:** runner có `--resume-sig`; report và resume dùng `63fd306b036de603` (`059a5f4`), còn runner post-`db35c7d`/hiện tại cho `2ccbea9e308abb7c`.
- **Vị trí stale cần sửa:** `CLAIMS.md` mục C41 (limits + Evidence), `notes/021-…:55`, `REPRO.md:163–165`, `bench/PREREG_DRAFT_K4_BUDGET.md:23` đang gọi `9ff778cf9862a82d` là `HEAD`; C39/C40 chưa ghi post-refactor sig; C42 chưa nêu post-refactor sig trong section C42.
- **Báo cáo cũ giữ nguyên làm snapshot lịch sử:** brief/audit/QA/handoff C39–C42 đợt trước, `bench/audit_c39_c42_provenance.py`, test và JSON audit T3 đã commit **không sửa**; báo cáo đợt này ghi rõ chúng phản ánh snapshot trước khi sửa tài liệu.

## 3. Phạm vi sửa (bắt buộc đúng danh sách)

- `CLAIMS.md` — chỉ các đoạn signature/evidence của C39–C42 và câu shift tương ứng; không sửa số liệu/kết luận/bảng tổng hợp.
- `notes/019-symmetric-qs-midlayer-record-and-compression-law.md` — provenance C39.
- `notes/020-blind-oot-4of4-and-copyhead-proof.md` — provenance C40.
- `notes/021-same-family-ceiling-2hop-and-recency-bias.md` — provenance C41.
- `REPRO.md` — khối portability/signature C39–C42.
- `bench/PREREG_DRAFT_K4_BUDGET.md` — đoạn boundary C41/C42 (dòng 23).
- Tài liệu đợt mới: brief này, `docs/company/qa-report-2026-12-26-c39-c42-signature-map-fix.md`, `docs/company/handoff-2026-12-26-c39-c42-signature-map-fix.md`.
- Cập nhật evolution ngoài repo: `evolution/log.md`, `evolution/metrics.md`, `evolution/lessons/{ceo,pm,engineer,qa}.md`, archive kế hoạch.

## 4. Non-goals & bất biến

- **Không sửa** bất kỳ số kết quả, bảng điểm, CI, p-value, seed, threshold, hash report/figure/artifact, hypothesis/verdict, `evidence_class`, hay tuyên bố `internal_self_reported` / external = 0 / Phase 0 chưa hoàn tất.
- **Không sửa** `bench/causal_relay_1{6,7,8,9}_report.json`, `assets/causal_relay_1{6,7,8,9}_*.png`, runner/extractor, cache, `bench/audit_c39_c42_provenance.py`, `bench/test_audit_c39_c42_provenance.py`, JSON audit T3 đã commit, hay các báo cáo/brief/QA/handoff C39–C42 cũ.
- **Không sửa** `notes/022`, `ROADMAP.md`, `RESEARCH_PROGRAM_2027.md`, Baseline 2026 `v5.0.0`, split, NTP specs, SDK, Pocket Lab, UCB, JKO, `jepa-neuralese`, các file C43–C49 ngoài chuỗi C39–C42, hay file dirty/untracked của workstream khác (`universal-cognitive-bus/README.md`, `jko-neuralese/python/check_pythia70m_parity.py`, `jko-neuralese/python/gpt_neox_streaming.py`).
- Không chạy model/GPU/train/tải mạng/ghi cache; không chạy lại thí nghiệm C39–C42; chỉ đọc file/git cục bộ.
- Chỉ stage đường dẫn tường minh, không `git add -A`; trước push `git fetch` + `git rebase --autostash origin/main`; không revert thay đổi của workstream khác.

## 5. Định nghĩa "đúng chữ ký theo commit/SHA runner"

Một câu ghi chữ ký hậu-refactor chỉ được coi là đúng khi:

1. nêu **commit hoặc audit HEAD cụ thể** (không dùng "HEAD yields" trống ngày), và **SHA-256 runner** tương ứng;
2. khớp kết quả tái tính `compute_run_signature()` từ đúng blob runner tại commit/SHA đó;
3. không thay thế hay trộn với executed signature trong report JSON;
4. với C41, `9ff778cf9862a82d` chỉ được nêu như chữ ký lịch sử tại `db35c7d` (runner SHA `c8068780…`), không được gọi là chữ ký HEAD hiện tại;
5. với C42, nêu rõ report/resume dùng `63fd306b036de603`, còn runner post-`db35c7d`/audit HEAD dùng `2ccbea9e308abb7c`.

## 6. User stories

- **Maintainer (`@song-nguyet`):** muốn tài liệu C39–C42 không còn ghi sai chữ ký HEAD, đồng thời thấy ngay executed sig nào thuộc commit nào và runner SHA nào.
- **Auditor/QA:** muốn tái tính 4 chữ ký, đối chiếu bản đồ và xác nhận thay đổi chỉ là văn bản provenance, không đổi số liệu/kết luận/artifact.
- **Người đọc bên ngoài:** muốn hiểu vì sao chữ ký đổi sau refactor mà không nhầm đó là thay đổi thuật toán hay kết quả.

## 7. Tiêu chí nghiệm thu (đo được)

1. **T1 — Brief:** file này tồn tại, có mục tiêu, bản đồ chữ ký, phạm vi, non-goals, định nghĩa đúng chữ ký, **≥ 6 tiêu chí đo được**; kiểm `test -s docs/company/brief-2026-12-26-c39-c42-signature-map-fix.md`.
2. **T2 — Bản đồ khớp tái tính:** tái tính `compute_run_signature()` cho 4 runner tại HEAD cho đúng `c32011e295d85ff0`, `73793c738c6967f0`, `34d873552b09cae9`, `2ccbea9e308abb7c`; SHA runner khớp bảng trên; bản đồ trong tài liệu khớp output.
3. **T2 — Hết stale HEAD:** `CLAIMS.md` mục C41, `notes/021`, `REPRO.md`, `bench/PREREG_DRAFT_K4_BUDGET.md` không còn câu `HEAD yields 9ff778...`; `9ff778cf9862a82d` chỉ còn như chữ ký lịch sử gắn `db35c7d`; C41 có `34d873552b09cae9` gắn `70081e2`/runner SHA `e96c5e82…` và audit HEAD `d8d6253`; C39/C40 có post-refactor sig; C42 có `2ccbea9e308abb7c` trong section C42 và REPRO.
4. **T2 — Không đổi khoa học/artifact:** `git diff` chỉ chứa 6 file tài liệu trong phạm vi; mọi report JSON, figure, runner, extractor, audit script/test/JSON cũ có SHA-256 trước–sau giống hệt; không có sửa số liệu/kết luận/seed/threshold ngoài câu signature.
5. **T3 — QA độc lập:** QA tái tính 4 chữ ký, grep toàn repo (bỏ snapshot lịch sử), đối chiếu các file sửa, kiểm `git diff` không đổi khoa học, chạy `python3 bench/verify_evidence.py --root .`, `python3 bench/test_verify_evidence.py`, `python3 bench/test_audit_c39_c42_provenance.py -v`, full audit ra file tạm (exit 0, `PASS_WITH_DISCLOSED_CAVEATS`, 0 hard error) và `--verify-only` JSON committed (exit 0); báo cáo `docs/company/qa-report-2026-12-26-c39-c42-signature-map-fix.md` có `{approved, score, issues, feedback}`, 0 lỗi Critical/Important.
6. **T3 — Không đụng file cấm:** QA xác nhận 3 file dirty/untracked của workstream khác và các báo cáo/audit snapshot cũ không đổi; không sửa Baseline/split/NTP/SDK/UCB/JKO/C43–C49.
7. **T4 — Cổng cuối & CI:** sau khi QA approve, CEO viết handoff ghi rõ G10 đã đóng trong tài liệu nhưng G1–G16 còn lại vẫn mở, external = 0, Phase 0 chưa xong; commit chỉ gồm file trong phạm vi; push sau fetch/rebase; CI Evidence success được ghi kèm link/run id; evolution + archive được cập nhật.
8. **T4 — Sổ sách minh bạch:** handoff ghi hash/commit/CI, danh sách file thay đổi, snapshot T3 committed giữ nguyên làm lịch sử, và nêu rõ các task được thực thi inline (nếu không dùng subagent) cùng lý do.

## 8. Rủi ro & cách xử lý

- **Sửa `CLAIMS.md` khi workstream C48/C49 còn đổi:** fetch/kiểm HEAD và hash trước/sau mỗi bước; dùng anchor nội dung; không revert thay đổi khác; nếu conflict thì dừng báo owner.
- **Ghi lại "HEAD" thành giá trị sẽ stale:** mọi giá trị hậu-refactor đều gắn audit HEAD `d8d6253` + runner SHA, không dùng câu "HEAD yields" trống ngày.
- **Vô tình đổi số/kết luận:** diff chỉ ở câu provenance/signature; QA đối chiếu hash report/figure/runner và kiểm diff không có thay đổi số liệu.
- **Full audit T3 ra file tạm khác JSON committed:** dự kiến chỉ khác `generated_at_utc`/`runtime_seconds`/snapshot metadata và **evidence snippet** của C39–C42 do `CLAIMS.md` đổi câu evidence; status/phép kiểm/hard_errors phải giữ nguyên `PASS_WITH_DISCLOSED_CAVEATS`, 0 hard error. Không ghi đè JSON committed.
