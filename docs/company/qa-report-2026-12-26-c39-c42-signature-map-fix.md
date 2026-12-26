# Báo cáo QA — Sửa bản đồ `run_signature` C39–C42 trong tài liệu (đóng G10) (T3, 2026-12-26)

- **Ngày QA:** 2026-12-26 (UTC ~08:18–08:23Z; giờ máy +07 ~15:18–15:23)
- **Người review:** Khoa (QA)
- **Đối tượng:** T1 `docs/company/brief-2026-12-26-c39-c42-signature-map-fix.md`; T2 sửa đúng phạm vi 6 tài liệu: `CLAIMS.md`, `notes/019-symmetric-qs-midlayer-record-and-compression-law.md`, `notes/020-blind-oot-4of4-and-copyhead-proof.md`, `notes/021-same-family-ceiling-2hop-and-recency-bias.md`, `REPRO.md`, `bench/PREREG_DRAFT_K4_BUDGET.md`
- **HEAD (không đổi suốt QA):** `d8d6253212c73aba06f3483deb1611f6f97de150` (`main`)
- **Worktree:** `git status --porcelain --untracked-files=all` chỉ có 6 file tracked bị sửa trong phạm vi + 1 file untracked mới là brief T1 (và file QA này khi ghi). Không có file nào khác bị đụng.
- **Phạm vi kết luận:** **sửa tài liệu provenance nội bộ, chỉ đọc nguồn/thí nghiệm** — **KHÔNG** phải claim mới, **KHÔNG** phải external reproduction, không chạy lại C39–C42. External independent reproductions **0**, expert review **0**, security audit **0**; Phase 0 **chưa hoàn tất**; C39–C42 vẫn `internal_self_reported`.

## Kết quả QA

```json
{
  "approved": true,
  "score": 5,
  "issues": [
    {
      "severity": "Minor",
      "status": "open-disclosed / out-of-scope observation",
      "area": "Hai tài liệu ngoài phạm vi vẫn dùng chữ 'HEAD yields' cho C42",
      "description": "`ROADMAP.md:225` và `RESEARCH_PROGRAM_2027.md:79` còn câu dạng `post-`db35c7d` `HEAD` yields `2ccbea9e308abb7c`` cho C42. Giá trị `2ccbea9e308abb7c` khớp lần tái tính tại audit HEAD `d8d6253`, nên không sai số; chỉ là cách diễn đạt chưa ghim commit/SHA runner. Hai file này nằm ngoài phạm vi sửa đã duyệt (non-goals) nên QA không yêu cầu sửa trong đợt này.",
      "recommendation": "Không cần sửa cho G10. Nếu owner muốn nhất quán toàn repo về sau, có thể ghim C42 vào commit/SHA runner `2c9993bd…` ở một đợt tài liệu riêng."
    },
    {
      "severity": "Minor",
      "status": "open-disclosed / by-design snapshot",
      "area": "Snapshot lịch sử và audit script vẫn chứa chữ ký cũ theo thiết kế",
      "description": "Các báo cáo/brief/QA/handoff C39–C42 đợt trước và hằng số `SHIFT_SIG_C41 = \"9ff778cf9862a82d\"` trong `bench/audit_c39_c42_provenance.py` vẫn nhắc `9ff778…` như chữ ký lịch sử/HEAD cũ của C41. Đây là snapshot lịch sử và công cụ audit ngoài phạm vi sửa (được giữ nguyên có chủ đích); báo cáo QA này và tài liệu mới đã nêu rõ chúng phản ánh trước khi sửa tài liệu.",
      "recommendation": "Không cần sửa. Không chạy lại `--out` ghi đè JSON audit committed (`ebc0146c…`) vì trường volatile sẽ đổi hash."
    }
  ],
  "feedback": "APPROVED với score 5/5; 0 lỗi Critical/Important. Đã kiểm độc lập trên worktree hiện tại: tái tính `compute_run_signature()` cho 4 runner khớp đúng bản đồ T2 (C39 `c32011e295d85ff0`, C40 `73793c738c6967f0`, C41 `34d873552b09cae9`, C42 `2ccbea9e308abb7c`) và khớp SHA-256 runner; grep xác nhận 6 tài liệu trong phạm vi không còn câu `HEAD yields 9ff778…`, `9ff778…` chỉ còn gắn `db35c7d`; diff 6 file = 14 dòng thêm/12 dòng bớt chỉ ở câu provenance/signature, mọi hash 64-hex cũ còn nguyên, không đổi số liệu/kết luận; `verify_evidence.py` PASS 0 lỗi/21 cảnh báo (toàn bộ `[external-skip]`), `test_verify_evidence.py` 15/15 OK, `test_audit_c39_c42_provenance.py` 14/14 OK, full audit ra file tạm `PASS_WITH_DISCLOSED_CAVEATS` 0 hard error, `--verify-only` JSON committed exit 0; summary audit trùng bản committed, claim status giữ nguyên, chỉ evidence snippet/signature mentions/caveat anchor cập nhật đúng theo `CLAIMS.md` mới; toàn bộ report/figure/runner/extractor/audit script/test/JSON cũ và 3 file dirty/untracked của workstream UCB/JKO không đổi. G10 đã đóng trong tài liệu; các gap G1–G16 còn lại vẫn mở. External = 0/0/0; Phase 0 chưa hoàn tất."
}
```

## 1. Phạm vi & phương pháp

- Chỉ review T1 và T2 trên worktree hiện tại; chỉ tạo mới file báo cáo này trong repo; không sửa code/artifact/CLAIMS/notes nào khác, không `git add`, không commit/push.
- Không chạy model/GPU/train/tải mạng; không chạy lại thí nghiệm C39–C42; không ghi cache. Mọi lệnh đều đọc cục bộ; output tạm đặt ngoài repo tại `/data/user/0/ai.antigem/files/usr/tmp/opencode/qa_c39c42_sigfix_20261226/`.
- Không sửa JSON audit committed; full audit chỉ ghi ra file tạm ngoài repo.

## 2. Bằng chứng đã kiểm

### 2.1. Tái tính `compute_run_signature()` và SHA-256 runner tại HEAD `d8d6253`

Lệnh: import 4 runner bằng `importlib` và gọi `compute_run_signature()`, đồng thời `hashlib.sha256` file runner (không chạy main/thí nghiệm).

| Claim | Runner | SHA-256 runner (tái tính) | `compute_run_signature()` | Khớp tài liệu |
|---|---|---|---|---|
| C39 | `bench/run_causal_relay16_qs_midlayers.py` | `b67d7165cbc8a7b7c403b3082c51772eca4d70f80c22d3f3da4da62742b98878` | `c32011e295d85ff0` | Có (`CLAIMS.md:598`, note 019:36, `REPRO.md:164`) |
| C40 | `bench/run_causal_relay17_oot_and_copyhead.py` | `b5635471d5d1c482ce780793ca17b07d8152845544c2fc180fbba6f48ebbc6dc` | `73793c738c6967f0` | Có (`CLAIMS.md:617`, note 020:58, `REPRO.md:165`) |
| C41 | `bench/run_causal_relay18_2hop_and_samefamily.py` | `e96c5e82bb87693c6e38140c4259a276e125e503000c2fad78c114dd310557ae` | `34d873552b09cae9` | Có (`CLAIMS.md:634,636`, note 021:55, `REPRO.md:166`, PREREG:23) |
| C42 | `bench/run_causal_relay19_depth_restoration.py` | `2c9993bdddb862377604982fb7842b8aae106772d40c1ba746fa3a501895cabb` | `2ccbea9e308abb7c` | Có (`CLAIMS.md:658`, `REPRO.md:167`, PREREG:23) |

- Executed/report signature vẫn khớp report và không bị tráo: C39 `b6056ffc7733aad0` (`86c22ce`), C40 `1119174095fcec31` (`7c74132`+`aeb21c9`), C41 `a2818780d083c461` (`f539426`/`8ce1255`), C42 `63fd306b036de603` (`059a5f4`, `--resume-sig`).
- C41: `9ff778cf9862a82d` được nêu như chữ ký lịch sử tại `db35c7d` (runner SHA `c8068780615350bd011a4498d0e7f071e0a1a6b2e48b29bdfe37ebf96cfd8ec8`), không còn gọi là HEAD; `34d873552b09cae9` gắn `70081e2` / runner SHA `e96c5e82…` / audit HEAD `d8d6253`.
- C42: report/resume `63fd306b036de603`; post-`db35c7d`/audit HEAD `2ccbea9e308abb7c` đã có trong chính section C42 (`CLAIMS.md:658`), `REPRO.md:167`, PREREG:23.

### 2.2. Grep toàn repo cho chữ ký/stale wording

- Trong 6 file phạm vi: `grep -nE "HEAD.{0,30}yields.{0,20}9ff778|9ff778.{0,30}HEAD"` → **NONE** (không còn câu stale).
- `9ff778cf9862a82d` chỉ còn trong 6 file phạm vi tại các câu gắn rõ `db35c7d` (`CLAIMS.md:634,636`, note 021:55, `REPRO.md:166`, PREREG:23).
- Ngoài phạm vi: `ROADMAP.md:225` và `RESEARCH_PROGRAM_2027.md:79` còn wording `post-db35c7d HEAD yields 2ccbea9e308abb7c` cho C42 — giá trị đúng tại audit HEAD `d8d6253`, file non-goal không sửa; ghi nhận Minor observation ở trên.
- Snapshot lịch sử (`docs/company/brief/audit/QA/handoff-2026-12-26-c39-c42-relay-provenance*`) và hằng số audit `SHIFT_SIG_C41` vẫn chứa `9ff778…` — giữ nguyên có chủ đích theo kế hoạch; không phải stale mới.

### 2.3. Review diff 6 tài liệu (không đổi khoa học)

- `git diff --stat`: 6 files changed, **14 insertions(+), 12 deletions(-)**; `git diff --check` exit 0 (không lỗi whitespace).
- Đã đọc toàn bộ diff: mọi thay đổi nằm trong câu provenance/signature của C39–C42 (và đoạn boundary C41/C42 trong PREREG); không sửa bất kỳ số kết quả, bảng điểm, CI, p-value, seed, threshold, hypothesis/verdict, `evidence_class` hay tuyên bố external/Phase 0.
- Kiểm 64-hex token: **mọi hash 64-hex cũ trong 6 file vẫn còn đủ (0 missing)**; chỉ thêm mới 6 runner SHA-256 (`b67d7165…`, `b5635471…`, `fe7bee86…`, `c8068780…`, `e96c5e82…`, `2c9993bd…`) — không xóa/đổi hash report hay figure nào.
- Các hash report/figure trong `CLAIMS.md` giữ nguyên: report C39–C42 `b51a0ab4…`, `54de3eb4…`, `a114ad1c…`, `473bfb44…`; figure C39–C42 `a2862cf1…`, `b0b437c7…`, `6dbcce3a…`, `942f9881…`.

### 2.4. Cổng kiểm tra & test

| Lệnh | Exit | Kết quả |
|---|---|---|
| `python3 -B bench/verify_evidence.py --root .` | 0 | `RESULT: PASS (0 errors, 21 warnings) — internal consistency only; external independent reproductions remain 0; Phase 0 not complete.` 21/21 cảnh báo là `[external-skip]`, 0 cảnh báo khác. |
| `python3 -B bench/test_verify_evidence.py` | 0 | `Ran 15 tests in 2.853s` — **OK** (15/15). |
| `python3 -B bench/test_audit_c39_c42_provenance.py -v` | 0 | `Ran 14 tests in 2.375s` — **OK** (14/14). |
| `python3 -B bench/audit_c39_c42_provenance.py --root . --out <tmp>/full_audit.json` | 0 | `AUDIT status=PASS_WITH_DISCLOSED_CAVEATS claims=4 hard_errors=0`. |
| `python3 -B bench/audit_c39_c42_provenance.py --verify-only docs/company/c39-c42-relay-provenance-audit-2026-12-26.json` | 0 | `OK: … schema=c39-c42-relay-provenance-audit/1.0 status=PASS_WITH_DISCLOSED_CAVEATS claims=4 hard_errors=0`. |

### 2.5. Full audit tạm vs JSON audit committed

- `summary` **trùng hoàn toàn**: `n_claims=4`, `hard_error_count=0`, `hard_error_claims=[]`, `all_hashes_match=true`, `all_figures_match=true`, `all_commits_exist=true`, `all_scripts_exist=true`, `all_hypotheses_consistent=true`, `disclosed_caveats` (C40 timing, C41 pair-level, C41/C42 path-only shift) đều `true`, `gap_claims=["C39","C40","C41","C42"]`, `status=PASS_WITH_DISCLOSED_CAVEATS`.
- Per claim: C39 `PASS`; C40/C41/C42 `PASS_WITH_DISCLOSED_CAVEATS`; tất cả `verification_state=verified_match`, `hard_errors=[]`; gap IDs giữ nguyên 4/4/5/5.
- Khác biệt dự kiến duy nhất so với bản committed (`ebc0146c…`, không sửa): metadata thời điểm/HEAD (`repo.head` `d8d6253` vs `17b8653`), `claims_anchor.evidence_snippet` cập nhật theo câu chữ `CLAIMS.md` mới, `signature_mentions` có thêm chữ ký mới (C39 +`c320…`; C40 +`7379…`; C41 +`34d8…`; C42 +`2ccb…`), anchor snippets của caveat shift cập nhật, `db35c7d_mentioned` nay `true` ở C39/C40/C42 do tài liệu nêu rõ refactor, và C42 `post_refactor_signature_mentioned_in_section` chuyển `false → true` (cải thiện, không hồi quy). Các cờ `detected` của caveat không đổi (C41/C42 shift = true; C40 timing = true; C41 pair-level = true).
- T3 vẫn không tự tái tính HEAD signature (`post_refactor_signature_recomputed=false`, gap `runner_head_signature_not_recomputed` giữ nguyên); QA đã tái tính thủ công độc lập ở §2.1 và 4/4 khớp.

### 2.6. Bảo toàn file protected & file workstream khác

- `git diff --quiet` trên toàn bộ report JSON C39–C42, 4 figure, 7 script runner/extractor, `bench/audit_c39_c42_provenance.py`, `bench/test_audit_c39_c42_provenance.py`, JSON audit committed, 5 báo cáo C39–C42 đợt trước, `notes/022`, `ROADMAP.md`, `RESEARCH_PROGRAM_2027.md`, `bench/PREREG_DRAFT_K1_K3.md` → **exit 0** (không đổi).
- Hash snapshot cũ khớp lần QA trước: JSON audit `ebc0146c2ca80c90a368a9d88fe148c7b2808b76625abd139b6c9366385ed32d`, T2 md `879128ea63c862bbeba81e223b8a8e2dfab57642bfb484455b85eac596988ec2`, QA cũ `21a726d49e8e273db2a652df28a7042f0ce4efd048f88d382987d41ca694bdac`, handoff cũ `2249b17a7c0223308b09ddfedc5b75cacd314e4d1f5ce2e2815a7e1a824d0902`, brief cũ `324b0b9527dd78cb2147a2e94b4ecfc0fd5668f198eaa7c447e4ef8849ba4d16`, audit script `e056649ba69849f888e7b2f28ce788c38ca28778c0a06da497b380eb82ecb853`, test `35ad08c4787f251d5b0b825f54f72432a829f4ad6b91f562364d976e60722ab8`.
- 3 file dirty/untracked của workstream khác (sibling repo, không thuộc repo này) không bị đụng; hash ghi nhận: `universal-cognitive-bus/README.md` (`3928b83c…`, modified), `jko-neuralese/python/check_pythia70m_parity.py` (`6a7ad9df…`, untracked), `jko-neuralese/python/gpt_neox_streaming.py` (`62a1925b…`, untracked).

## 3. Lỗi Critical/Important

**Không có.**

## 4. Lỗi Minor/quan sát

1. **Minor (out-of-scope observation)** — `ROADMAP.md:225` và `RESEARCH_PROGRAM_2027.md:79` còn wording `HEAD yields` cho C42 (giá trị `2ccbea9e308abb7c` đúng tại audit HEAD `d8d6253`); hai file ngoài phạm vi, không sửa.
2. **Minor (by-design snapshot)** — snapshot lịch sử cũ và hằng số audit `SHIFT_SIG_C41` vẫn chứa `9ff778…` theo thiết kế; tài liệu mới đã ngữ cảnh hóa rõ là chữ ký lịch sử `db35c7d`; JSON audit committed giữ nguyên.

## 5. Hash các file thay đổi trong phạm vi (tại thời điểm QA)

| File | Dòng | Bytes | SHA-256 |
|---|---|---|---|
| `CLAIMS.md` | 857 | 196.802 | `2bcc734c7b5b97e94bf7e50ce33b5c1f89c809a6b45344905cba44cabbedcaa5` |
| `REPRO.md` | 191 | 20.806 | `f07585c43fd3a0045b08cfc2bbb8c2e9a522afa18beea15d9fcdcdc03ebe7987` |
| `bench/PREREG_DRAFT_K4_BUDGET.md` | 96 | 17.891 | `06a9c88a87bd7acee9b2364225de2b0dd92f09234c0bf38baf9fefcf6a9a593c` |
| `notes/019-symmetric-qs-midlayer-record-and-compression-law.md` | 36 | 5.296 | `e8495d6d6352ebcab2e7a21089d798006add765104220c5e0454045a85183f09` |
| `notes/020-blind-oot-4of4-and-copyhead-proof.md` | 58 | 8.187 | `08df43242b5f7420f7cdd4b95f264b1b5115616faf0562b45a8f7b29c5b08cda` |
| `notes/021-same-family-ceiling-2hop-and-recency-bias.md` | 55 | 9.234 | `f4de2a5e8cb63c9a85af202cd6b79288fe4c33022f829494ad2a09549c44dc4b` |
| `docs/company/brief-2026-12-26-c39-c42-signature-map-fix.md` (T1, mới) | 87 | 10.942 | `2afc0bb9eab353e6739b4b2027a2f482a981ff7963c3b7e7802aee82b65f4996` |

## 6. Kết luận

- **APPROVED**, `score: 5/5`, **0 lỗi Critical/Important**; 2 Minor observation ngoài phạm vi/thiết kế snapshot.
- T1 brief đạt yêu cầu (mục tiêu, bản đồ chữ ký, phạm vi, non-goals, định nghĩa đúng chữ ký, 8 tiêu chí đo được).
- T2 đạt toàn bộ tiêu chí: tái tính 4/4 chữ ký khớp; hết stale `HEAD yields 9ff778…` trong 6 tài liệu phạm vi; `9ff778…` chỉ còn là chữ ký lịch sử `db35c7d`; C39/C40/C41/C42 đều có chữ ký hậu-refactor gắn runner SHA/audit HEAD; diff chỉ ở câu provenance/signature, không đổi số liệu/kết luận/artifact.
- **G10 đã đóng trong tài liệu.** Các gap provenance khác G1–G16 (model/tokenizer pin, raw per-item, environment, cache timing, artifacts C41/C42 local-only, artifacts C39/C40 commit muộn, …) **vẫn mở**; T3 audit vẫn báo gap tự động 4/4/5/5.
- Không nâng claim; external independent reproductions = **0**, expert review = **0**, security audit = **0**; **Phase 0 chưa hoàn tất**; Baseline 2026 `v5.0.0` không đổi; C39–C42 vẫn `internal_self_reported`.
- Việc còn lại cho T4 (CEO): viết handoff, cập nhật `evolution/` + archive kế hoạch, stage đúng 9 file trong phạm vi (6 tài liệu sửa + brief + QA report + handoff), commit, fetch/rebase, push và kiểm CI Evidence.
