# Báo cáo QA — Kiểm toán provenance C39–C42 (T4, 2026-12-26)

- **Ngày QA:** 2026-12-26 (UTC ~07:50–08:00Z; giờ máy +07 ~14:50–15:00)
- **Người review:** Khoa (QA)
- **Đối tượng:** T1 `docs/company/brief-2026-12-26-c39-c42-relay-provenance.md`; T2 `docs/company/c39-c42-relay-provenance-audit-2026-12-26.md` (bản cập nhật cross-reference T3); T3 `bench/audit_c39_c42_provenance.py`, `bench/test_audit_c39_c42_provenance.py`, `docs/company/c39-c42-relay-provenance-audit-2026-12-26.json`
- **HEAD (không đổi suốt QA):** `17b8653d5204ea273a26f12d0434ca0e7a70a164` (`main`, `fix(C48,C49): pass (x, final_norm, eps) to qwen25_streaming.rmsnorm in extractors (pre-eval)`)
- **Worktree:** `git status --porcelain --untracked-files=all` chỉ có các file untracked của đợt này (brief T1, script T3, test T3, JSON T3, báo cáo T2, báo cáo QA này); không có file tracked nào bị sửa.
- **Phạm vi kết luận:** **kiểm toán nhất quán nội bộ, chỉ đọc** — **KHÔNG** phải external reproduction. External independent reproductions **0**, expert review **0**, security audit **0**; Phase 0 **chưa hoàn tất**.

## Kết quả QA

```json
{
  "approved": true,
  "score": 4,
  "issues": [
    {
      "severity": "Minor",
      "status": "open-disclosed / owner action",
      "area": "Tài liệu HEAD-signature C41 đã lỗi thời",
      "description": "T2 (thủ công, G10) phát hiện và QA xác nhận lại bằng tính toán độc lập: `compute_run_signature()` của `bench/run_causal_relay18_2hop_and_samefamily.py` tại HEAD = `34d873552b09cae9`, nhưng `CLAIMS.md` (mục C41, các dòng 'post-`db35c7d` `HEAD` yields `9ff778cf9862a82d`'), `notes/021-…md:55`, `REPRO.md:164`, `bench/PREREG_DRAFT_K4_BUDGET.md:23` vẫn ghi `9ff778cf9862a82d`. C42 = `2ccbea9e308abb7c` — khớp tài liệu. Chữ ký thực thi trong report (`a2818780d083c461`) không đổi và vẫn khớp; đây là lệch tài liệu, không phải mismatch artifact. T3 ghi gap `runner_head_signature_not_recomputed` và `documented_post_refactor_signature` như văn bản CLAIMS (không gọi là chữ ký HEAD đã xác minh).",
      "recommendation": "Owner sửa mô tả HEAD-signature C41 trong `CLAIMS.md`/note 021/`REPRO.md`/`PREREG_DRAFT_K4_BUDGET.md` ở thay đổi riêng (ngoài phạm vi đợt này: không được sửa các file đó)."
    },
    {
      "severity": "Minor",
      "status": "open-disclosed / observation",
      "area": "T2/T3 được workstream song song cập nhật trong lúc QA (đã re-run trên bản chốt)",
      "description": "Trong cửa sổ QA, bộ T3 đổi 1 lần: script `76.632 B → 79.244 B` (mtime 14:55:09 +07), test `25.998 B → 26.612 B`, JSON `49.692 B → 54.057 B` (14:55:20 +07; `generated_at_utc=2026-12-26T07:55:20Z`, `repo.head=17b8653…`, `runtime_seconds=0.426114`); T2 cập nhật cross-reference §8 (bản cuối 90.284 B, 733 dòng, 14:57:13 +07, trạng thái `T3 cross-reference — COMPLETED`). Thay đổi T3 là bổ sung gap minh bạch (`runner_head_signature_not_recomputed`, `artifacts_dir_absent_under_root`; đổi `expected_post_refactor_signature` → `documented_post_refactor_signature` + `post_refactor_signature_recomputed:false`; note status scoped) — không đổi verdict. QA đã chạy lại toàn bộ kiểm tra trên bản chốt (số dưới đây).",
      "recommendation": "Không cần sửa; handoff ghi rõ snapshot chốt (head 17b8653, T3 JSON 07:55:20Z, T2 14:57:13 +07)."
    },
    {
      "severity": "Minor",
      "status": "open-disclosed / observation",
      "area": "Gap tự động của T3 là subset của ma trận gap thủ công T2",
      "description": "T3 JSON ghi 4 gap/claim (C39, C40) và 5 gap/claim (C41, C42: thêm `artifacts_dir_absent_under_root`), gồm `model_tokenizer_revision_manifest_absent`, `raw_per_item_artifacts_not_found_locally`, `environment_snapshot_limited`, `runner_head_signature_not_recomputed`. T2 có ma trận thủ công rộng hơn (G1–G16: mtime cache C39/C41 trước prereg chưa disclosure; artifacts C39/C40 commit muộn `8f646fb`; C41/C42 artifacts local-only, không hash-pin; v.v.). T2 §8.3 và status_note của T3 đều nói rõ `PASS_WITH_DISCLOSED_CAVEATS` là scoped, không xóa gap.",
      "recommendation": "Không cần sửa. Handoff nêu T2 là bức tranh gap đầy đủ; T3 là cổng tự động hoá phần kiểm được bằng máy."
    }
  ],
  "feedback": "APPROVED với score 4/5; không có lỗi Critical/Important. Đã chạy lại độc lập trên bản chốt: test T3 14/14 OK (5.149 s), full audit ra file tạm (exit 0, PASS_WITH_DISCLOSED_CAVEATS, hard_errors=0, 4/4 claim, claim objects trùng bản committed), --verify-only JSON committed (exit 0), 4 mutation trên bản copy tạm ngoài repo với script mới (tamper figure, sửa 1 ký tự hex hash trong CLAIMS, xóa script được dẫn, chèn NaN vào report C40) đều bị bắt exit 1 đúng claim, kiểm tĩnh không mạng/không ghi cache, hash 21 file trước-sau không đổi, `verify_evidence.py` PASS 0 lỗi/21 cảnh báo. Đối chiếu T2↔T3 khớp trên mọi kết luận dùng chung (T2 §8 đã COMPLETED); QA tự tính lại HEAD-signature C41=`34d873552b09cae9` (≠ tài liệu `9ff778…`) và C42=`2ccbea9e308abb7c` (khớp). External counts 0/0/0; Phase 0 chưa hoàn tất."
}
```

## 1. Phạm vi

- Chỉ review T1, T2, T3 và các tuyên bố của chúng. Chỉ tạo mới đúng file báo cáo này; không sửa code/artifact/báo cáo/CLAIMS/notes nào khác, không `git add`, không commit/push.
- Không chạy model/GPU/train/tải mạng; không chạy lại thí nghiệm C39–C42; không đụng cache C39–C42.
- Mutation chạy trên **bản copy tạm ngoài repo** `/data/user/0/ai.antigem/files/usr/tmp/opencode/qa_c39c42/repo` (mỗi mutation restore bằng `git checkout -- <file>` trong bản copy); repo thật chỉ đọc.
- Ghi nhận workstream song song trong lúc QA (C46/C47 đã ở HEAD; `bench/run_causal_relay25_k4_budget_pilot.py` đang chạy nền; T2/T3 được cập nhật như §4.2) — không thuộc phạm vi, không đụng.

## 2. Bằng chứng đã kiểm (bản chốt)

### 2.1. Test T3

Lệnh: `python3 bench/test_audit_c39_c42_provenance.py`

- **exit 0**; `Ran 14 tests in 5.149s` — **OK** (14/14). Dưới ngưỡng kế hoạch (< 10 giây).
- Bao phủ: parser anchor theo heading, valid fixture CLI + `--verify-only`, hash figure mismatch/missing path/missing file, hash report mismatch (exit 1 + ghi file fail), NaN trong report bị từ chối, field mutations (study/evidence/signature/seeds), hypothesis/failed_criteria inconsistency, missing cited script, missing prereg commit, `git_unavailable` là hard error không silent pass, strict-finite helpers/validator, summary consistency mutations, setup errors exit 2 không ghi file; test mới thêm assertion gap `runner_head_signature_not_recomputed`, `artifacts_dir_absent_under_root`, `documented_post_refactor_signature`, `post_refactor_signature_recomputed=false`.

### 2.2. Full audit T3 ra file tạm

Lệnh: `python3 bench/audit_c39_c42_provenance.py --root . --out /data/user/0/ai.antigem/files/usr/tmp/opencode/qa_c39c42/final_run.json`

- **exit 0**; stdout: `AUDIT status=PASS_WITH_DISCLOSED_CAVEATS claims=4 hard_errors=0 out=…`.
- JSON strict-finite, `summary`: `n_claims=4`, `hard_error_count=0`, `all_hashes_match=true`, `all_figures_match=true`, `all_commits_exist=true`, `all_scripts_exist=true`, `all_hypotheses_consistent=true`, `disclosed_caveats` đều `true` (C40 timing, C41 pair-level, C41/C42 path-only shift), `gap_claims=["C39","C40","C41","C42"]`, `status=PASS_WITH_DISCLOSED_CAVEATS`.
- Per claim: C39 `PASS`; C40/C41/C42 `PASS_WITH_DISCLOSED_CAVEATS`; tất cả `verification_state=verified_match`, `hard_errors=[]`.
- So với JSON committed: **toàn bộ claim object giống nhau** (0 khác biệt); khác duy nhất `generated_at_utc`/`runtime_seconds` (snapshot metadata).

### 2.3. `--verify-only` trên JSON committed

Lệnh: `python3 bench/audit_c39_c42_provenance.py --verify-only docs/company/c39-c42-relay-provenance-audit-2026-12-26.json`

- **exit 0**; `OK: … schema=c39-c42-relay-provenance-audit/1.0 status=PASS_WITH_DISCLOSED_CAVEATS claims=4 hard_errors=0`.

### 2.4. Mutation ngoài repo (bản copy tạm, script bản chốt)

| # | Mutation | exit | status | Hard error bắt được |
|---|---|---|---|---|
| M1 | Append 1 byte vào `assets/causal_relay_16_qs_midlayers.png` | 1 | FAIL, `hard_error_claims=["C39"]` | `figure_hash_mismatch` (actual khác report/claimed) |
| M2 | Đổi 1 ký tự hex hash report C39 trong `CLAIMS.md` (`b51a0ab4`→`b51a0ab5`) | 1 | FAIL, `["C39"]` | `report_hash_mismatch` |
| M3 | Xóa `bench/extract_causal_relay16_neutral_maps.py` (script được dẫn) | 1 | FAIL, `["C39"]` | `script_missing` |
| M4 | Thay 1 số hữu hạn trong `bench/causal_relay_17_report.json` bằng `NaN` | 1 | FAIL, `["C40"]`, `hard_errors=2` | `report_hash_mismatch` + `report_parse_error: invalid strict JSON: non-finite JSON constant rejected: NaN` |

- Mỗi mutation được restore bằng `git checkout -- <file>` trong bản copy; **không** chạy mutation nào trên repo thật.

### 2.5. Kiểm tĩnh offline/ghi file

- `bench/audit_c39_c42_provenance.py`: chỉ stdlib; **không** có `urllib`/`requests`/`socket`/`http`; `subprocess` chỉ cho git read-only (`rev-parse`, `cat-file -t`, `log --no-walk`, `status --porcelain --untracked-files=all`), `GIT_OPTIONAL_LOCKS=0`.
- `sys.dont_write_bytecode = True`; không có `open(...,'w')` trực tiếp — ghi qua `write_audit_atomic()`: `serialize_audit()` validate bản JSON parse lại (strict-finite) **trước khi ghi**, `NamedTemporaryFile` trong thư mục đích + `fsync` + `os.replace`, dọn tmp trong `finally`.
- `main()`: `--verify-only` chỉ đọc; audit có hard error → ghi file FAIL rồi **exit 1**; setup error → **exit 2**, không ghi file.
- Không tạo file nào ngoài các file untracked đã biết (git status trước–sau giống nhau).

### 2.6. Cổng `verify_evidence` của repo

- `python3 bench/verify_evidence.py` → **exit 0**, `RESULT: PASS (0 errors, 21 warnings) — internal consistency only; external independent reproductions remain 0; Phase 0 not complete.` 21 cảnh báo đều `[external-skip]`, không có cảnh báo mới nào từ đợt này.

### 2.7. Đối chiếu T2 ↔ T3 (T2 §8 COMPLETED)

- T2 §8 (cập nhật) và T3 JSON khớp nhau về: C39 `PASS`; C40/C41/C42 `PASS_WITH_DISCLOSED_CAVEATS`; `hard_errors=0`; executed signature khớp report; 3 disclosure đã biết được phân loại caveat (không hard error); không mismatch hash report/figure/script; T3 gaps 4/4/5/5 theo claim; T2 giữ ma trận thủ công G1–G16.
- T3 không tính lại HEAD-signature: ghi `documented_post_refactor_signature` như văn bản CLAIMS (`9ff778…` cho C41, `2ccbea9e…` cho C42) + `post_refactor_signature_recomputed=false` + gap `runner_head_signature_not_recomputed`. QA tự xác nhận bằng chạy lại `compute_run_signature()` tại HEAD: C41 = `34d873552b09cae9` (tài liệu `9ff778…` stale — đúng như T2 G10), C42 = `2ccbea9e308abb7c` (khớp tài liệu).
- T2 §8 ghi snapshot T3 `2026-12-26T07:55:20Z`, `CLAIMS.md` SHA `7d4d9e73…`, head `17b8653…` — QA đã kiểm JSON committed đúng các giá trị này (`generated_at_utc 07:55:20Z`, `repo.head 17b8653…`, `runtime_seconds 0.426114`).

## 3. Lỗi Critical/Important

**Không có.**

## 4. Lỗi Minor/quan sát

1. **Minor (open-disclosed / owner action)** — tài liệu HEAD-signature C41 lỗi thời (`CLAIMS.md` C41, `notes/021-…:55`, `REPRO.md:164`, `bench/PREREG_DRAFT_K4_BUDGET.md:23` ghi `9ff778cf9862a82d`; tại HEAD thật là `34d873552b09cae9`). Chữ ký thực thi trong report (`a2818780d083c461`) vẫn khớp. Cần owner sửa tài liệu ở đợt riêng.
2. **Minor (observation)** — T2/T3 được workstream song song cập nhật trong cửa sổ QA (script `76.632→79.244 B`, test `25.998→26.612 B`, JSON `49.692→54.057 B` lúc 14:55:20 +07, T2 §8 COMPLETED lúc 14:57:13 +07); QA đã chạy lại toàn bộ trên bản chốt nên các số ở §2 là của bản chốt. Bản T2 trước đó ghi §8 PENDING — đã được chính T2 cập nhật, QA không còn phải nêu là issue mở.
3. **Minor (observation)** — gap tự động của T3 (4/claim cho C39–C40, 5/claim cho C41–C42) là subset của ma trận thủ công T2 G1–G16; T2 §8.3 và `status_note` của T3 đều nêu rõ status scoped, không xóa gap. Không cần sửa.

## 5. Xác nhận hash/scope

### 5.1. Hash input trước/sau QA (không đổi)

Đã lưu 21 dòng `sha256sum` cho bản chốt và kiểm lại sau khi chạy test/audit/mutation: **21/21 khớp**. Gồm `CLAIMS.md`, 4 report C39–C42, 7 script C39–C42, 4 figure C39–C42, 2 file T3 (script, test), T1 brief, T2 md, JSON T3.

Hash bản chốt:

| File | Kích thước / dòng | SHA-256 |
|---|---|---|
| `docs/company/brief-2026-12-26-c39-c42-relay-provenance.md` | 16.382 B / 95 dòng | `324b0b9527dd78cb2147a2e94b4ecfc0fd5668f198eaa7c447e4ef8849ba4d16` |
| `docs/company/c39-c42-relay-provenance-audit-2026-12-26.md` | 90.284 B / 733 dòng | `879128ea63c862bbeba81e223b8a8e2dfab57642bfb484455b85eac596988ec2` |
| `bench/audit_c39_c42_provenance.py` | 79.244 B / 1.843 dòng | `e056649ba69849f888e7b2f28ce788c38ca28778c0a06da497b380eb82ecb853` |
| `bench/test_audit_c39_c42_provenance.py` | 26.612 B / 567 dòng | `35ad08c4787f251d5b0b825f54f72432a829f4ad6b91f562364d976e60722ab8` |
| `docs/company/c39-c42-relay-provenance-audit-2026-12-26.json` | 54.057 B / 1.091 dòng | `ebc0146c2ca80c90a368a9d88fe148c7b2808b76625abd139b6c9366385ed32d` |

### 5.2. Git/scope

- `git rev-parse HEAD` trước–sau: `17b8653d5204ea273a26f12d0434ca0e7a70a164`.
- `git status --porcelain --untracked-files=all` trước–sau: đúng các file untracked của đợt (brief, script, test, JSON, T2 md) + file QA này khi ghi. Không file tracked nào bị sửa.

### 5.3. File QA này

- `docs/company/qa-report-2026-12-26-c39-c42-relay-provenance.md` (file mới duy nhất QA tạo trong repo).

## 6. Kết luận

- **APPROVED**, `score: 4/5`, 0 lỗi Critical/Important; 3 Minor công khai ở §4 (1 cần owner, 2 quan sát).
- Bộ T1–T3 đạt tiêu chí nghiệm thu trong kế hoạch đã duyệt: audit offline, stdlib, chỉ đọc; test nhanh 14/14 pass; JSON strict-finite; verdict trung thực (C39 PASS; C40/C41/C42 PASS_WITH_DISCLOSED_CAVEATS; 0 hard error; gap được nêu, không che); `--verify-only` OK; 4 mutation bị bắt.
- **Không** nâng claim, **không** đổi external: external independent reproductions = **0**, expert review = **0**, security audit = **0**; **Phase 0 chưa hoàn tất**; C39–C42 vẫn `internal_self_reported`.
- Việc còn lại cho T5: ghi handoff, cập nhật `evolution/`, stage đúng các file trong phạm vi (brief, T2, script, test, JSON, QA report, handoff), commit (và push khi người dùng duyệt), kiểm CI; ghi rõ việc owner: sửa tài liệu HEAD-signature C41.
