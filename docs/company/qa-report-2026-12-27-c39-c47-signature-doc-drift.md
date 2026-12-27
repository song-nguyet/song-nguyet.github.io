# Báo cáo QA — Follow-up hết stale `HEAD`, ghim C39–C47 và cổng chống trôi tài liệu chữ ký (T3, 2026-12-27)

- **Ngày QA:** 2026-12-27 (UTC ~00:22–00:30Z; giờ máy +07 ~07:22–07:30)
- **Người review:** Khoa (QA)
- **Đối tượng:** follow-up `docs/company/followup-2026-12-27-c39-c47-signature-doc-drift.md`; sửa `REPRO.md`, `ROADMAP.md`, `RESEARCH_PROGRAM_2027.md`; cổng mới `bench/verify_signature_docs.py`, test `bench/test_verify_signature_docs.py`, workflow `.github/workflows/evidence.yml`.
- **Snapshot repo khi QA:** `570d07f69e9afe0d70865e01cc87cd4398edaca3` (`main`, khớp `origin/main` lúc bắt đầu); worktree có thêm thay đổi ngoài phạm vi của workstream khác `bench/run_causal_relay28_c48b.py` xuất hiện lúc 07:25:30 +07 (không bị đụng/stage).
- **Phạm vi kết luận:** **internal static consistency only** — không phải external reproduction, không chạy lại thí nghiệm, không sửa artifact/kết quả khoa học; external independent reproductions **0**, expert review **0**, security audit **0**; Phase 0 **chưa hoàn tất**; C39–C47 vẫn `internal_self_reported`.

## Kết quả QA

```json
{
  "approved": true,
  "score": 5,
  "issues": [
    {
      "severity": "Minor",
      "status": "open-disclosed / out-of-scope concurrent workstream",
      "area": "File ngoài phạm vi `bench/run_causal_relay28_c48b.py` bị workstream khác sửa trong lúc QA",
      "description": "`git status` xuất hiện ` M bench/run_causal_relay28_c48b.py` lúc 07:25:30 +07 (C48, ngoài phạm vi). QA không đọc/sửa/stage file này; commit đợt này phải stage đường dẫn tường minh và không gồm nó.",
      "recommendation": "Giữ nguyên thay đổi của workstream khác; không `git add -A`; kiểm `git diff --cached --name-status` trước commit."
    },
    {
      "severity": "Minor",
      "status": "open-disclosed / by-design scope & static-check limit",
      "area": "C48/C49 còn câu `HEAD` theo thiết kế; cổng mới là kiểm tra tĩnh nên chỉ hỗ trợ dạng runner hiện tại",
      "description": "`REPRO.md:173–174` (C48/C49) vẫn còn `HEAD` vì thuộc workstream khác, đúng phạm vi non-goal. `verify_signature_docs.py` chỉ chấp nhận đúng công thức `compute_run_signature()` + payload literal/hằng top-level hiện tại; runner đổi dạng sẽ fail rõ chứ không tự đoán.",
      "recommendation": "Không cần sửa trong đợt này; workstream C48/C49 tự ghim khi đóng, và owner cập nhật `CLAIM_SPECS`/tài liệu khi runner đổi dạng."
    }
  ],
  "feedback": "APPROVED 5/5 nội bộ; 0 lỗi Critical/Important; 2 Minor observation ngoài phạm vi/giới hạn đã nêu. QA kiểm độc lập: evaluator AST viết riêng (khác implementation cổng) tái tính đủ 9/9 chữ ký C39–C47 + `sha256sum` runner + report `run_signature` khớp bảng follow-up; grep xác nhận không còn bare `HEAD` trong phạm vi C39–C47 (REPRO bullet 163–172 chỉ còn `audit HEAD` cho C39–C42; ROADMAP:225/RESEARCH_PROGRAM_2027.md:79 có audit HEAD `d8d6253` + runner SHA `2c9993bd…`), C48/C49 bullet 173–174 giữ nguyên từng byte. 4 mutation trên bản copy tạm ngoài repo (stale `HEAD` ở ROADMAP, thiếu runner SHA ở REPRO C46, đổi runner C45, đổi report C40) đều exit 1 đúng lỗi; bản copy sạch exit 0. Cổng: `verify_signature_docs.py --root .` PASS 9/9 0 lỗi; `test_verify_signature_docs.py` 14/14 OK; `verify_evidence.py` PASS 0 lỗi/21 cảnh báo; `test_verify_evidence.py` 15/15 OK; `test_audit_c39_c42_provenance.py` 14/14 OK; full audit ra file tạm `PASS_WITH_DISCLOSED_CAVEATS`, `hard_errors=0`, gaps `runner_head_signature_not_recomputed` vẫn còn; `--verify-only` JSON committed exit 0. Diff 4 file tracked phạm vi = 19 insertions/7 deletions, `git diff --check` sạch; mọi report/figure/runner/extractor/audit/snapshot cũ, `CLAIMS.md`, 3 file sibling UCB/JKO không đổi. Follow-up làm rõ G10 chỉ là sửa stale/bản đồ trong phạm vi tài liệu; G1–G16 và nợ `runner_head_signature_not_recomputed` giữ nguyên. External = 0/0/0; Phase 0 chưa hoàn tất."
}
```

## 1. Phạm vi & phương pháp

- Chỉ đọc/sửa file QA này trong repo; không sửa code/artifact/CLAIMS/notes khác, không `git add`, commit hay push.
- Offline, stdlib-only (không import/chạy runner, không numpy/PIL/torch, không model/GPU/train/mạng/cache, không chạy lại thí nghiệm). Output tạm đặt ngoài repo tại `/data/user/0/ai.antigem/files/usr/tmp/opencode/qa_followup_20261227/`.

## 2. Bằng chứng đã kiểm

### 2.1. Tái tính độc lập C39–C47

Evaluator QA viết riêng trong temp (gom AST các module local, tự resolve hằng số, tự băm `json.dumps(payload, sort_keys=True).encode("utf-8")`), không gọi `verify_signature_docs.py`; đối chiếu thêm `sha256sum` runner và `run_signature` trong report JSON. Kết quả 9/9 khớp bảng ở follow-up:

| Claim | Current runner signature | Executed/report signature | Runner SHA-256 (khớp `sha256sum`) |
|---|---|---|---|
| C39 | `c32011e295d85ff0` | `b6056ffc7733aad0` | `b67d7165…` |
| C40 | `73793c738c6967f0` | `1119174095fcec31` | `b5635471…` |
| C41 | `34d873552b09cae9` | `a2818780d083c461` | `e96c5e82…` |
| C42 | `2ccbea9e308abb7c` | `63fd306b036de603` | `2c9993bd…` |
| C43 | `25376c458a924d32` | `2dc69e0a3e552eb8` | `52801c45…` |
| C44 | `d2004253ad8908f2` | `d2004253ad8908f2` | `d1ae8dbf…` |
| C45 | `7439b2d7fa05614b` | `7439b2d7fa05614b` | `23bd8ac2…` |
| C46 | `5601ce574a3060e4` | `5601ce574a3060e4` | `bb27911d…` |
| C47 | `1d259d7901d69053` | `1d259d7901d69053` | `d2ba254b…` |

### 2.2. Tài liệu & phạm vi

- `REPRO.md:163–172` (C39–C47): 0 bare `` `HEAD` ``; C39–C42 còn `audit HEAD `d8d6253`` (5 dòng gồm header), C43–C47 đều có executed/report + current runner signature + runner SHA-256. C48/C49 (dòng 173–174) giữ nguyên từng byte so với commit `570d07f`.
- `ROADMAP.md:225` và `RESEARCH_PROGRAM_2027.md:79`: có `audit HEAD `d8d6253`` + runner SHA-256 `2c9993bdddb862377604982fb7842b8aae106772d40c1ba746fa3a501895cabb`; không còn `post-`db35c7d` `HEAD` yields`, `matches `HEAD``, `shifted `HEAD``.
- Diff tracked trong phạm vi: `.github/workflows/evidence.yml` (+12), `REPRO.md` (+5/−5), `ROADMAP.md` (+1/−1), `RESEARCH_PROGRAM_2027.md` (+1/−1) → 19 insertions/7 deletions, chỉ ở câu signature/doc + workflow; không đổi số liệu/kết luận.

### 2.3. Mutation trên bản copy tạm

- Bản copy sạch: `verify_signature_docs.py --root <copy>` exit 0.
- Sửa `ROADMAP.md` về `post-`db35c7d` `HEAD` yields` → exit 1: `missing required pin token 'audit HEAD `d8d6253`'` + `stale bare HEAD wording`.
- Xóa runner SHA của C46 trong `REPRO.md` → exit 1: `[doc] REPRO.md C46:171: missing required pin token 'bb27911d…'`.
- Thêm dòng vào `bench/run_causal_relay22_sq_sweetspot.py` (C45) → exit 1: `[drift:C45]` runner SHA-256 đổi + `compute_run_signature()` đổi.
- Đổi `run_signature` trong `bench/causal_relay_17_report.json` (C40) → exit 1: `[report:C40] run_signature=…, pinned …`.
- Toàn bộ mutation chạy trên copy ngoài repo, không đụng repo thật.

### 2.4. Cổng & kiểm tra local

- `python3 -B bench/verify_signature_docs.py --root .` → exit 0, `PASS (9 runner signatures recomputed, 9 report pins and doc pins checked, 0 errors)`; in rõ internal static only, external 0/0/0, Phase 0 not complete.
- `python3 -B bench/test_verify_signature_docs.py -v` → 14/14 OK (1.895s).
- `python3 -B bench/verify_evidence.py --root .` → exit 0, `PASS (0 errors, 21 warnings)` (toàn bộ `[external-skip]`).
- `python3 -B bench/test_verify_evidence.py` → 15/15 OK (2.595s).
- `python3 -B bench/test_audit_c39_c42_provenance.py` → 14/14 OK (2.575s).
- Full audit ra file tạm ngoài repo → exit 0, `PASS_WITH_DISCLOSED_CAVEATS`, `claims=4`, `hard_errors=0`, `all_hashes_match/all_figures_match/all_commits_exist/all_hypotheses_consistent=True`; gap `runner_head_signature_not_recomputed` vẫn có ở cả 4 claim.
- `--verify-only docs/company/c39-c42-relay-provenance-audit-2026-12-26.json` → exit 0.
- `git diff --check` → exit 0.

### 2.5. Bất biến & snapshot

- Protected không đổi (hash committed giữ nguyên): `c39-c42-relay-provenance-audit-2026-12-26.json` `ebc0146c…`, `.md` `879128ea…`, audit script `e056649b…`, audit test `35ad08c4…`, brief cũ `2afc0bb9…`, QA cũ `2a570e35…`; handoff cũ hiện tại `934f1dba…` không đổi trong worktree.
- `git diff --quiet HEAD --` trên 9 runner C39–C47, 9 report JSON, audit script/test/JSON/MD, các brief/QA/handoff cũ, `CLAIMS.md` → exit 0. `REPRO.md` dòng 173–174 (C48/C49) khớp `HEAD`.
- Sibling dirty/untracked giữ nguyên hash: UCB `README.md` `3928b83c…`, JKO `check_pythia70m_parity.py` `6a7ad9df…`, JKO `gpt_neox_streaming.py` `62a1925b…`.
- Không tạo cache/bytecode (mọi lệnh `python3 -B`, `sys.dont_write_bytecode = True`); không sửa JSON audit committed; không chạy model/GPU/mạng.
