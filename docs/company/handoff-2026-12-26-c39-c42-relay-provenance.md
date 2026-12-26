# Handoff — Kiểm toán provenance C39–C42 (`CAUSAL-RELAY-16..19`)

- **Ngày:** 2026-12-26 (UTC)
- **Người bàn giao:** Minh (CEO) — công ty agent
- **Trạng thái bằng chứng:** **kiểm toán nội bộ, author-run / self-reported**; **external independent reproductions = 0**, external expert review = 0, security audit = 0; **Phase 0 CHƯA hoàn tất**; Baseline 2026 `v5.0.0` giữ nguyên đóng băng; không tạo Decalogy v6; không xóa fork nào.
- **Kết luận:** Chuỗi bằng chứng C39–C42 **khớp phần lớn** (`0` hard mismatch hash/schema/signature thực thi; T3 `PASS_WITH_DISCLOSED_CAVEATS`). Còn **1 lệch tài liệu phụ** (HEAD-signature C41 stale: `9ff778cf9862a82d` trong tài liệu vs `34d873552b09cae9` tại HEAD thật) và **ma trận gap thủ công T2 G1–G16 vẫn mở** (model/tokenizer pin, raw per-item, environment, cache timing C39/C41 chưa disclosure, artifacts C41/C42 local-only, artifacts C39/C40 commit muộn, …). **Không** phải "provenance hoàn hảo", **không** nâng claim/external.
- **Kế hoạch:** `evolution/pending/current.md` (đợt 2026-12-26, đã được người dùng duyệt); bản lưu sau khi đóng đợt: `evolution/pending/archive/2026-12-26-c39-c42-relay-provenance.md`.
- **Snapshot chốt:** hub HEAD `17b8653d5204ea273a26f12d0434ca0e7a70a164` (`main`) lúc kiểm toán; T3 JSON `generated_at_utc 2026-12-26T07:55:20Z`, `runtime_seconds 0.426114`; T2 cập nhật cross-reference §8 lúc `14:57:13 +07`; QA/kiểm cuối sau đó trên bản chốt.
- **Commit/push:** `2e77353699aef4ce803f52b460ae27041c60b42b` (7 file trong phạm vi) đã push lên `origin/main` lúc `2026-12-26T08:02:45Z`; GitHub Actions **Evidence Integrity Gate** run `51919117131` **success** lúc `08:02:59Z` (gate PASS 0 errors/21 warnings; 15/15 test). Bản handoff cập nhật mục push/CI này được commit riêng sau đó; CI của commit cập nhật ghi trong `evolution/log.md`. Pages deployment run `51919115776` success.

## Tóm tắt

Đợt T1–T5 kiểm toán provenance bốn nghiên cứu C39–C42 hoàn tất trong phạm vi file mới được duyệt, không sửa `CLAIMS.md`, report, figure, script, notes, cache hay file workstream khác:

- **T1 (PM — Lan):** `docs/company/brief-2026-12-26-c39-c42-relay-provenance.md` (95 dòng, 16.382 B) — mục tiêu, 5 câu hỏi kiểm toán, phạm vi T1–T5, non-goals, tiêu chí nghiệm thu.
- **T2 (Researcher — Vy):** `docs/company/c39-c42-relay-provenance-audit-2026-12-26.md` (733 dòng, 90.284 B) — báo cáo thủ công C39–C42 + ma trận gap G1–G16 + §8 cross-reference T3 **COMPLETED** (cập nhật 14:57:13 +07). Kết luận: C39 KHỚP; C40 KHỚP + disclosure timing; C41 KHỚP artifact + **lệch tài liệu HEAD-signature**; C42 KHỚP. 0 mismatch hash report/figure; 0 mismatch signature thực thi; 1 lệch tài liệu phụ C41.
- **T3 (Engineer — Tuấn):** `bench/audit_c39_c42_provenance.py` (1.843 dòng, 79.244 B), `bench/test_audit_c39_c42_provenance.py` (567 dòng, 26.612 B), `docs/company/c39-c42-relay-provenance-audit-2026-12-26.json` (1.091 dòng, 54.057 B, strict-finite). Audit offline stdlib, chỉ đọc, ghi `--out` atomic sau validate; `status=PASS_WITH_DISCLOSED_CAVEATS`, `claims=4`, `hard_errors=0`; gaps 4/4/5/5 (thêm `runner_head_signature_not_recomputed`, `artifacts_dir_absent_under_root`); test 14/14 OK.
- **T4 (QA — Khoa):** `docs/company/qa-report-2026-12-26-c39-c42-relay-provenance.md` (142 dòng, 15.362 B) — `approved: true`, `score: 4/5`, **0 lỗi Critical/Important**, 3 Minor công khai. QA chạy lại độc lập test 14/14 OK (5.149 s), full audit ra file tạm (exit 0, claim objects trùng bản committed), `--verify-only` exit 0, 4 mutation trên bản copy tạm ngoài repo đều bị bắt exit 1 đúng claim, kiểm tĩnh không mạng/train/ghi cache, 21 hash trước–sau không đổi, `verify_evidence.py` PASS 0 lỗi/21 cảnh báo. QA tự tính lại `compute_run_signature()` tại HEAD: C41 `34d873552b09cae9` (tài liệu `9ff778cf9862a82d` stale), C42 `2ccbea9e308abb7c` (khớp).
- **T5 (CEO — Minh):** tích hợp, chạy lại kiểm tra cuối, viết handoff này, cập nhật `evolution/` (log, metrics, lessons), archive kế hoạch, commit chọn lọc đúng 7 file trong phạm vi, push và kiểm CI.

**Cách thi hành:** T1–T5 thực hiện inline trong phiên CEO; riêng T2/T3 có bản nháp subagent bị hủy giữa chừng do hạn mức, **không** được tính là hoàn thành — CEO kiểm/hoàn thiện lại toàn bộ trên repo trước khi QA. T4 QA review độc lập trên bản chốt.

**Ghi nhận workstream song song (không thuộc phạm vi, không đụng):** trong cửa sổ QA, bộ T3 được cập nhật 1 lần (script `76.632→79.244 B`, test `25.998→26.612 B`, JSON `49.692→54.057 B` lúc 14:55:20 +07) và T2 updated §8 COMPLETED (14:57:13 +07) — QA đã chạy lại toàn bộ trên bản chốt. Workstream research đang chạy C48 (`bench/run_causal_relay25_k4_budget_pilot.py`) và đã commit/prereq C46–C49; các file đó đã ở HEAD `17b8653` từ trước đợt này, không bị đợt này sửa. Các file dirty/untracked của workstream khác được giữ nguyên, không đụng tới: `universal-cognitive-bus/README.md` (modified), `jko-neuralese/python/check_pythia70m_parity.py` và `jko-neuralese/python/gpt_neox_streaming.py` (untracked).

## Sản phẩm bàn giao và hash

| File | Dòng / kích thước | SHA-256 | Trạng thái |
|---|---|---|---|
| `docs/company/brief-2026-12-26-c39-c42-relay-provenance.md` | 95 dòng / 16.382 B | `324b0b9527dd78cb2147a2e94b4ecfc0fd5668f198eaa7c447e4ef8849ba4d16` | T1 |
| `docs/company/c39-c42-relay-provenance-audit-2026-12-26.md` | 733 dòng / 90.284 B | `879128ea63c862bbeba81e223b8a8e2dfab57642bfb484455b85eac596988ec2` | T2 (đã cập nhật §8 cross-ref) |
| `bench/audit_c39_c42_provenance.py` | 1.843 dòng / 79.244 B | `e056649ba69849f888e7b2f28ce788c38ca28778c0a06da497b380eb82ecb853` | T3 |
| `bench/test_audit_c39_c42_provenance.py` | 567 dòng / 26.612 B | `35ad08c4787f251d5b0b825f54f72432a829f4ad6b91f562364d976e60722ab8` | T3 |
| `docs/company/c39-c42-relay-provenance-audit-2026-12-26.json` | 1.091 dòng / 54.057 B | `ebc0146c2ca80c90a368a9d88fe148c7b2808b76625abd139b6c9366385ed32d` | T3 |
| `docs/company/qa-report-2026-12-26-c39-c42-relay-provenance.md` | 142 dòng / 15.362 B | `21a726d49e8e273db2a652df28a7042f0ce4efd048f88d382987d41ca694bdac` | T4 (commit T5 đợt này) |
| `docs/company/handoff-2026-12-26-c39-c42-relay-provenance.md` | file này | — | T5 (commit T5 đợt này) |

Cập nhật tiến hoá ngoài repo: `evolution/log.md`, `evolution/metrics.md`, `evolution/lessons/{ceo,pm,researcher,engineer,qa}.md`, archive `evolution/pending/archive/2026-12-26-c39-c42-relay-provenance.md`.

## Bằng chứng chính (đọc trực tiếp, không sửa)

- **T3 JSON committed:** `schema=c39-c42-relay-provenance-audit/1.0`, `kind=internal_audit_not_claim`, `generated_at_utc=2026-12-26T07:55:20Z`, `repo.head=17b8653…`, 17 input được ghi size/SHA-256/mtime (gồm `CLAIMS.md` `7d4d9e73…`, 4 report, 4 figure, 7 script/extract, `C40_PROTOCOL_AUDIT_2026-12-24.md`).
- **T3 summary:** `n_claims=4`, `hard_error_count=0`, `all_hashes_match=true`, `all_figures_match=true`, `all_commits_exist=true`, `all_scripts_exist=true`, `all_hypotheses_consistent=true`, `disclosed_caveats` đều true (C40 timing, C41 pair-level, C41/C42 path-only shift), `gap_claims=["C39","C40","C41","C42"]`, `status=PASS_WITH_DISCLOSED_CAVEATS`. Per claim: C39 `PASS`; C40/C41/C42 `PASS_WITH_DISCLOSED_CAVEATS`; tất cả `verified_match`.
- **Report/figure hash C39–C42:** khớp `CLAIMS.md` và report JSON (đã kiểm trong T3 + T2); executed signatures: C39 `b6056ffc7733aad0`, C40 `1119174095fcec31`, C41 `a2818780d083c461`, C42 `63fd306b036de603`.
- **Disclosure đã biết (giữ nguyên):** C40 timing deviation; C41 pair-level caveat (`n=64`→`32` cặp); C41/C42 resume + path-only shift `db35c7d`; C42 `--resume-sig`; C41 self-correction attribution C40.
- **Lệch tài liệu phụ (owner action):** HEAD-signature C41 trong `CLAIMS.md` mục C41, `notes/021-…:55`, `REPRO.md:164`, `bench/PREREG_DRAFT_K4_BUDGET.md:23` vẫn ghi `9ff778cf9862a82d`; tại HEAD thật `34d873552b09cae9` (QA tự tính). C42 `2ccbea9e308abb7c` đúng.
- **Gap còn mở (T2 G1–G16, không bị T3 `PASS` xóa):** model/tokenizer revision/hash không nằm trong report/manifest C39–C42; raw per-item/pair-level không có; environment chỉ 4 trường; mtime cache C39/C41 trước prereg chưa disclosure; C39/C40 artifacts commit muộn `8f646fb`; C41/C42 artifacts local-only, cache C41 không hash-pin; HEAD-sig map C39/C40/C41 chưa đủ; T3 gap tự động là subset (4/4/5/5).

## Kiểm tra cuối của T5 (local)

- `python3 bench/test_audit_c39_c42_provenance.py` → exit 0, `Ran 14 tests in 5.149s — OK`.
- `python3 bench/audit_c39_c42_provenance.py --root . --out <tmp ngoài repo>` → exit 0, `AUDIT status=PASS_WITH_DISCLOSED_CAVEATS claims=4 hard_errors=0`; claim objects trùng JSON committed.
- `python3 bench/audit_c39_c42_provenance.py --verify-only docs/company/c39-c42-relay-provenance-audit-2026-12-26.json` → exit 0, `OK: … hard_errors=0`.
- `python3 bench/verify_evidence.py` → exit 0, `RESULT: PASS (0 errors, 21 warnings)` (toàn bộ cảnh báo là `[external-skip]`).
- 21 hash input T1–T3 trước–sau QA kiểm lại không đổi; 24 hash protected (CLAIMS, README, MEASURED*, REPRO, 4 report, 4 figure, 7 script/extract, 4 note C39–C42) trước–sau QA không đổi; hash 3 file dirty/untracked của UCB/JKO không đổi; `git status --porcelain --untracked-files=all` chỉ có đúng 7 file mới của đợt trước khi stage.
- Stage đúng 7 file bằng đường dẫn tường minh (không `git add -A`), commit `2e77353`; `git fetch` + `git rebase --autostash origin/main` báo up-to-date; `git push origin main` thành công (`17b8653..2e77353`); sau push worktree sạch.
- GitHub Actions Evidence Integrity Gate run `51919117131` trên `2e77353`: **success** (log xác nhận gate `RESULT: PASS (0 errors, 21 warnings)` và `Ran 15 tests … OK`). Pages run `51919115776` success.
- Cổng giữ tuyên bố nội bộ: external independent reproductions = 0, Phase 0 chưa hoàn tất; C39–C42 vẫn `internal_self_reported`.

## Việc đã xong / chưa xong

### Đã xong (có bằng chứng)

- T1–T4 theo kế hoạch đã duyệt; QA duyệt `approved: true`, `score: 4/5`, 0 lỗi Critical/Important, 3 Minor công khai; T5 handoff + evolution + archive + commit `2e77353` + push + Evidence CI success.
- Báo cáo T2 kiểm chứng thủ công chuỗi claim↔report↔figure↔script↔prereg↔sig↔seeds↔hypotheses, nêu gap trung thực; T2 §8 cross-reference T3 COMPLETED, khớp T3 JSON.
- Công cụ T3 offline stdlib, chỉ đọc, strict-finite, atomic-write sau validate; test 14/14 pass (5.149 s); 4 mutation bị bắt exit 1; `--verify-only` OK.
- QA tự xác nhận lại lệch tài liệu HEAD-signature C41 bằng tính toán độc lập; không nâng claim, không sửa artifact.
- Commit `2e77353` chỉ gồm đúng 7 file mới trong phạm vi, đã push lên `origin/main`; Evidence CI run `51919117131` success. Không sửa file protected hay file workstream khác.

### Chưa xong / bị chặn (không tuyên bố hoàn tất)

- **Owner action:** sửa tài liệu HEAD-signature C41 (`CLAIMS.md` mục C41, note 021:55, `REPRO.md:164`, `bench/PREREG_DRAFT_K4_BUDGET.md:23`) trong đợt riêng — non-goal của đợt này.
- **Gap provenance T2 G1–G16** (model/tokenizer pin, raw per-item, environment, cache timing C39/C41, artifacts local-only, artifact commit muộn) vẫn mở; cần owner bổ sung bằng chứng nếu muốn đóng.
- Ngoài phạm vi, vẫn treo: C48 `CAUSAL-RELAY-25` đang chạy, C49 `CAUSAL-RELAY-26` chờ; external reproductions = 0; Phase 0 chưa hoàn tất; PyPI/APK.

## Rủi ro & lưu ý

- T3 JSON là snapshot tại `2026-12-26T07:55:20Z` / HEAD `17b8653`; `repo.status_short` trong JSON chỉ phản ánh thời điểm đó (5 file untracked). Không chạy lại `--out` ghi đè JSON committed vì các trường volatile (`generated_at_utc`, `runtime_seconds`, `status_short`) sẽ đổi hash.
- `CLAIMS.md` và notes có thể tiếp tục dịch chuyển do workstream C48/C49; trích dẫn nên neo bằng heading/hash/nội dung thay vì số dòng tuyệt đối.
- `PASS_WITH_DISCLOSED_CAVEATS` của T3 chỉ là kết luận phạm vi kiểm tự động (hash/schema/commit/hypothesis + gap tự động), **không** thay thế ma trận gap thủ công T2 G1–G16 và **không** phải xác nhận provenance hoàn hảo hay external reproduction.
- Cache/artifact C41–C42 chỉ local, không có manifest/hash-pin; kiểm toán chỉ đọc những gì hiện có trong repo/được dẫn, không xác minh được dữ liệu per-item gốc.
- Commit cập nhật mục push/CI của handoff này là commit riêng sau `2e77353`; CI của nó được ghi bổ sung trong `evolution/log.md`. External counts giữ 0/0/0; Phase 0 chưa hoàn tất.
