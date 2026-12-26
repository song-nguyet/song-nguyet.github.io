# Kiểm toán provenance C39–C42 (`CAUSAL-RELAY-16..19`) — báo cáo T2

- **Ngày lập:** 2026-12-26 (bản T2 đầu tại snapshot `2026-12-26T03:12:30Z`; cập nhật cross-reference T3 ngày 2026-12-26)
- **Vai trò:** T2 — Researcher (báo cáo thủ công, chỉ đọc; không phải output T3)
- **Trạng thái:** Hoàn tất bản T2; **T3 cross-reference — COMPLETED** theo JSON T3 tại snapshot `2026-12-26T07:55:20Z` (xem §8). Kết luận/gap thủ công của T2 (G8–G15) vẫn còn hiệu lực; T3 `PASS_WITH_DISCLOSED_CAVEATS` chỉ là kết quả core automated checks, không phải "provenance hoàn hảo".
- **Loại bằng chứng:** **kiểm toán nội bộ, chỉ đọc, author-run / self-reported** — **KHÔNG** phải tái lập độc lập bên ngoài, không phải claim mới, không phải expert review hay security audit.
  - **External independent reproductions = 0**
  - **Expert review = 0**
  - **Security audit = 0**
  - **Phase 0: CHƯA hoàn tất**
- **Phạm vi thao tác:** chỉ đọc file, git, cache và thư mục `/data/user/0/ai.antigem/files/usr/tmp`; chỉ tạo mới/cập nhật đúng file báo cáo này. Không sửa `CLAIMS.md`, báo cáo JSON, figure, script, notes, manifest, `REPRO.md`, brief, T3 hay bất kỳ file nào khác. Không chạy model/GPU/train/tải mạng, không chạy lại thí nghiệm C39–C42.
- **Snapshot chính:** `2026-12-26T03:12:30Z`; kiểm cuối trước khi chốt báo cáo T2: `2026-12-26T03:18:44Z` (các mốc kiểm trước đó: `02:59:41Z`, `03:09:12Z`). Cross-reference T3 dùng snapshot mới hơn: `2026-12-26T07:55:20Z` (xem §8).
- **Hub HEAD:** `012691cb8b35309c84784c074395b493914f933f` (`main`, commit `2026-12-26T09:00:11+07:00`, `prereg(C47): CAUSAL-RELAY-24 ...`) tại snapshot T2; HEAD hiện tại lúc cross-reference T3: `17b8653d5204ea273a26f12d0434ca0e7a70a164` (xem §8).
- **Worktree tại snapshot T2 (lịch sử):** `git status --porcelain --untracked-files=all` chỉ có:
  - `?? docs/company/brief-2026-12-26-c39-c42-relay-provenance.md` (T1 brief, SHA-256 `324b0b9527dd78cb2147a2e94b4ecfc0fd5668f198eaa7c447e4ef8849ba4d16`)
  - `?? bench/audit_c39_c42_provenance.py` (script T3 xuất hiện untracked lúc `2026-12-26 10:12:17.703724202 +07:00`; SHA-256 `16677b5e77b3886128ea31c9d5157d6a5fbf774cfd5b5e40cc9c6b87f425046d`, 69.732 B)
  - Tại snapshot này, `bench/test_audit_c39_c42_provenance.py` và `docs/company/c39-c42-relay-provenance-audit-2026-12-26.json` **vẫn chưa tồn tại**. Báo cáo này chưa tồn tại trước khi được ghi.
  - Kiểm cuối `2026-12-26T03:18:44Z`: script T3 đã được cập nhật (76.598 B, mtime `2026-12-26 10:17:57.051724223 +07:00`), test T3 đã xuất hiện untracked (`25.998 B`, mtime `10:15:16.507724213 +07:00`), JSON T3 **vẫn ABSENT**; trạng thái tại `03:12:30Z` ở trên vẫn là mốc snapshot bằng chứng.
- **Kết luận ngắn:** Phần lớn chuỗi `CLAIMS.md ↔ report JSON ↔ figure ↔ prereg commit ↔ executed run_signature ↔ seeds/design` của C39–C42 **khớp**. Không có mismatch hash/schema hay mismatch chữ ký của lần chạy thực tế. Có **disclosure đã biết** của C40 (timing deviation), C41 (pair-level caveat; resume; path-only shift), C39/C42 (resume) và C42 (resume + `--resume-sig`). Tuy nhiên **không có "provenance hoàn hảo"**: còn các gap model/tokenizer pin, input cache hash, raw per-item/per-seed artifact, environment snapshot, việc C39/C40 artifacts chỉ được commit muộn, mtime cache C39/C41 trước prereg chưa có disclosure, và tài liệu HEAD-signature của C41 đã lỗi thời sau commit `70081e2`. Các quan sát này được nêu dưới dạng timestamp/bằng chứng cần owner xác nhận, không phải cáo buộc.

---

## 1. Mục tiêu, phạm vi, trạng thái bằng chứng và phương pháp

### 1.1. Mục tiêu và 5 câu hỏi kiểm toán

Đối chiếu offline, chỉ đọc, có dẫn chứng cho bốn nghiên cứu C39–C42 (`CAUSAL-RELAY-16..19`) theo đúng brief T1 `docs/company/brief-2026-12-26-c39-c42-relay-provenance.md` (dòng 8–12, 33–39, 70–78):

| Câu hỏi | Nội dung | Trả lời chi tiết |
|---|---|---|
| Q1 | Entry `CLAIMS.md` và văn bản claim có trỏ đúng report, figure, script/extract, prereg commit và chữ ký không? | §3, §4; kết luận từng claim §2 |
| Q2 | Hash report/figure trong `CLAIMS.md` và report JSON có khớp file thật không? | §3, §4 (raw SHA-256) |
| Q3 | Report JSON có strict-finite, đúng `study_id`, `evidence_class`, `run_signature`, 5 seeds, figure path/hash, hypotheses H1–H4 nhất quán `failed_criteria` không? | §4.0, §4.1–§4.4 |
| Q4 | Prereg commit có tồn tại; thứ tự commit/report và các disclosure đã biết có được ghi trung thực không? | §4.1–§4.4, §5 |
| Q5 | Trường provenance nào thiếu hoặc không kiểm được offline? | §5 (ma trận gap), §6 (đề xuất), §7 (giới hạn) |

### 1.2. Trạng thái bằng chứng

| Loại bằng chứng | Trạng thái tại 2026-12-26 | Căn cứ |
|---|---|---|
| Artifact C39–C42 (`report.json`, figure, script, notes, prereg commit) | Có thật; hash khớp chuỗi claim–report–figure; là **author-run, self-reported** | §3, §4; `CLAIMS.md:63–66,584–657` |
| Bản kiểm toán này (T2) | Báo cáo thủ công, nội bộ, chỉ đọc | file này |
| Công cụ T3 | Tại snapshot T2: script untracked đã xuất hiện; test và JSON T3 **chưa có**. Hiện tại (cross-reference §8): script/test/JSON đã hoàn tất; test 14/14 pass; JSON strict-finite, `--verify-only` OK; core checks pass (`PASS_WITH_DISCLOSED_CAVEATS`, `hard_errors=0`); gaps T3 vẫn mở, không phủ T2 G8–G15 | §1.3, §8 |
| External independent reproductions | **0** | brief T1 dòng 6, 61, 95; `CLAIMS.md` từng claim C39–C42 đều ghi `external independent reproductions: 0` |
| Expert review | **0** | brief T1 dòng 6, 61 |
| Security audit | **0** | brief T1 dòng 6, 61 |
| Phase 0 | **Chưa hoàn tất** | brief T1 dòng 6, 61, 95 |

> Báo cáo này **không** thay đổi bất kỳ con số external nào, **không** nâng C39–C42 thành external/independently reproduced, và **không** tuyên bố Phase 0 hoàn tất.

### 1.3. Snapshot, worktree và file T3

Lệnh kiểm tại snapshot:

```bash
date -u +%Y-%m-%dT%H:%M:%SZ
git rev-parse HEAD
git status --porcelain --untracked-files=all
for p in bench/audit_c39_c42_provenance.py \
         bench/test_audit_c39_c42_provenance.py \
         docs/company/c39-c42-relay-provenance-audit-2026-12-26.json; do
  if [ -e "$p" ]; then stat -c '%n | %s B | %y' "$p"; sha256sum "$p"; else echo "$p ABSENT"; fi
done
```

Output rút gọn tại `2026-12-26T03:12:30Z`:

```text
2026-12-26T03:12:30Z
012691cb8b35309c84784c074395b493914f933f
?? bench/audit_c39_c42_provenance.py
?? docs/company/brief-2026-12-26-c39-c42-relay-provenance.md
bench/audit_c39_c42_provenance.py | 69732 B | 2026-12-26 10:12:17.703724202 +0700
16677b5e77b3886128ea31c9d5157d6a5fbf774cfd5b5e40cc9c6b87f425046d  bench/audit_c39_c42_provenance.py
bench/test_audit_c39_c42_provenance.py ABSENT
docs/company/c39-c42-relay-provenance-audit-2026-12-26.json ABSENT
```

- Ở các mốc trước (`02:59:41Z`, `03:09:12Z`), cả ba file T3 đều vắng; tại `03:12:30Z` script T3 đã xuất hiện (untracked) nhưng test và JSON vẫn vắng. Báo cáo ghi nhận đúng trạng thái snapshot này, không dựa vào nội dung script T3.
- Các hash input chính tại `03:12:30Z` trùng với bảng §3 (không đổi so với các mốc kiểm trước); `CLAIMS.md` SHA-256 `4f79216a595313d0243170495469544cde57b75a0f923687ef5396388f6d5946`.
- Không có file C39–C42 nào bị sửa bởi T2; worktree chỉ có thêm T1 brief, script T3 (do tiến trình khác tạo) và file báo cáo này sau khi ghi.
- **Cập nhật sau snapshot T2 (cross-reference T3 tại `2026-12-26T07:55:20Z`):** HEAD hiện tại `17b8653d5204ea273a26f12d0434ca0e7a70a164`; `CLAIMS.md` SHA-256 `7d4d9e738d93ffa7cf4424947554cd77585e70a5787c86d2cb0fd05abe2e9168` (concurrent workstream thêm C48/C49 ở trên). Đối chiếu `git show 012691c:CLAIMS.md` với file hiện tại: nội dung bốn mục C39–C42 **giống hệt từng byte**, chỉ dịch +1 dòng (heading hiện tại C39 dòng 585, C40 600, C41 619, C42 638; bảng tổng hợp dòng 63–66 không đổi). Vì vậy mọi số dòng trong §3–§7 là số dòng tại snapshot `03:12:30Z`; nội dung/anchor theo heading và field vẫn đúng. T3 script/test/JSON đã hoàn tất sau snapshot; chi tiết ở §8.

### 1.4. Quy ước nhãn

- **Trạng thái bằng chứng:** `verified_match` (khớp bằng chứng trực tiếp), `mismatch` (lệch thực tế), `unverifiable_gap` (chưa kiểm được offline), `observed_caveat` (disclosure đã biết, không phải mismatch).
- **Nhãn ma trận gap (dùng đúng chữ theo brief):** `đã khớp`, `disclosure đã biết`, `chưa kiểm được offline`, `thiếu bằng chứng cần owner bổ sung`.
- **Nguyên tắc:** mtime chỉ là quan sát hệ thống file, không tự chứng minh thời điểm tính toán hay hành vi; không suy đoán nguyên nhân/lỗi khi chưa có bằng chứng trực tiếp.

---

## 2. Kết luận điều hành

### 2.1. Kết luận từng claim

| Claim | Study ID | Kết luận phần artifact/claim | Disclosure đã biết | Gap / chưa kiểm được / cần owner |
|---|---|---|---|---|
| **C39** | `CAUSAL-RELAY-16` | **KHỚP** — report/figure/hash khớp `CLAIMS.md`; strict JSON; seeds `19101..19105`; prereg `86c22ce`; executed sig `b6056ffc7733aad0` khớp report; H1/H2/H4 pass, H3 fail/reversed đúng `failed_criteria` | Resume `8/25` đã ghi trong `CLAIMS.md:595`, note 019:36 | Cache mtime `16:25:53 +07` trước prereg `16:30:06 +07`, chưa thấy disclosure; model/tokenizer pin thiếu; HEAD sig `c32011e295d85ff0` chưa ghi; artifacts commit muộn `8f646fb`; raw per-item không có |
| **C40** | `CAUSAL-RELAY-17` | **KHỚP + DISCLOSURE ĐÃ BIẾT** — report/figure/hash khớp; seeds `20101..20105`; prereg `7c74132` + amendment `aeb21c9`; executed sig `1119174095fcec31` khớp report; 4/4 H pass (H3 `4/5`) đúng | **Disclosed pre-registration timing deviation**: cache OOT `20:59:25 +07` trước prereg `21:00:26 +07`/amendment `21:01:34 +07`, ghi nhất quán trong `CLAIMS.md:614`, note 020:58, `C40_PROTOCOL_AUDIT_2026-12-24.md:14–17`, `PREREG_DRAFT_K4_BUDGET.md:19`, manifest `pre_run_cache`; C41 self-correction copy-head attribution đã ghi | Model/tokenizer pin thiếu; HEAD sig `73793c738c6967f0` chưa ghi; artifacts commit muộn `8f646fb`; raw per-item không có; mtime/timing deviation là disclosure đã biết, **không** phải mismatch |
| **C41** | `CAUSAL-RELAY-18` | **KHỚP phần artifact; LỆCH tài liệu HEAD-signature** — report/figure/hash khớp; strict JSON; seeds `21101..21105`; prereg `4cce4d3` + fix `f539426`; executed sig `a2818780d083c461` khớp report; H1/H2/H4 pass, H3 reversed đúng. **Lệch tài liệu:** `CLAIMS.md:633,635`, note 021:55, `PREREG_DRAFT_K4_BUDGET.md:23` vẫn ghi `HEAD` cho `9ff778cf9862a82d`, nhưng tại HEAD thực tế là `34d873552b09cae9` sau `70081e2`; `REPRO.md:164` chỉ nêu hash mới `e96c5e82…` mà chưa nêu sig mới | **Pair-level audit caveat** (`n=64` double-count `32` cặp; pair `n=32` giữ nguyên quyết định) đã ghi `CLAIMS.md:627`, note 021:11–16; **resume `1/20`** ghi note 021:55; **path-only shift** `db35c7d` được ghi ở `CLAIMS.md:633`/note 021/REPRO:164 (nhưng con số HEAD bị stale) | Cache C41 `21:36:30 +07` trước prereg `21:37:50 +07`, chưa thấy disclosure, meta có `qwen_plain_text_ctx_anc_copy_head_151936w`; model/tokenizer pin thiếu; artifacts C41 chỉ local (20 ckpt + cache), không commit/manifest; báo cáo không lưu hash cache npz/meta; raw per-item/pair-level không có; tài liệu HEAD-sig stale |
| **C42** | `CAUSAL-RELAY-19` | **KHỚP** — report/figure/hash khớp; strict JSON; seeds `22101..22105`; prereg `059a5f4`; executed sig `63fd306b036de603` khớp report/checkpoint local; H1/H3/H4 pass, H2 fail chỉ `threshold_met` (+0.4243 so ngưỡng >0.50); HEAD sig `2ccbea9e308abb7c` được ghi trong `CLAIMS.md` mục C41 (dòng 634; **không** nằm trong section C42 — T3 ghi `post_refactor_signature_mentioned_in_section=false`, `..._in_claims=true`) và khớp runner HEAD; **không tồn tại `bench/extract_causal_relay19_*.py` không phải lỗi** vì claim chỉ dẫn runner | **Resume `7/20` + `--resume-sig 63fd306b036de603`** đã ghi `CLAIMS.md:655`, note 022:50; **pair-level** C42 (`2^8`/`n=32` Holm) đã ghi `CLAIMS.md:641–645`, note 022:11–16; path-only shift `db35c7d` đã ghi | Model/tokenizer pin thiếu; artifacts C42 chỉ local (20 ckpt), không cache riêng (`causal_relay_19_cache` absent), không commit/manifest; runner chỉ assert split hash, không assert hash cache C41/C17/…; raw per-item/pair-level không có; báo cáo không chứa `cr18_extract_meta`/hash cache |

### 2.2. Kết luận tổng hợp

- **Tổng thể: KHỚP phần lớn chuỗi bằng chứng thực tế**, với **0 mismatch** ở:
  - raw SHA-256 của report/figure so với `CLAIMS.md` và report JSON;
  - strict JSON/strict-finite, `study_id`, `evidence_class = internal_self_reported`, seeds, figure path/hash, hypotheses/failed_criteria;
  - sự tồn tại của prereg commit và chữ ký `run_signature` **của lần chạy thực tế** (C39 `86c22ce`, C40 `aeb21c9`, C41 `f539426`, C42 `059a5f4`/`--resume-sig 63fd306b036de603`).
- **Có 1 lệch tài liệu phụ:** mô tả `HEAD run_signature` của C41 trong `CLAIMS.md:633,635`, note 021:55, `PREREG_DRAFT_K4_BUDGET.md:23` (và brief T1:31) lỗi thời sau `70081e2`; `REPRO.md:164` ghi hash script mới nhưng chưa ghi sig mới. Đây **không** làm sai chữ ký đã chạy `a2818780d083c461` của report.
- **Disclosure đã biết phải giữ nguyên:** C40 timing deviation (không phải fully blind confirmatory), C41 pair-level caveat (item-level p/CI quá hẹp; pair-level `n=32` giữ quyết định), C41/C42 resume, C42 `--resume-sig`, C41 self-correction attribution C40.
- **Gap chưa đóng:** model/tokenizer revision/hash không nằm trong report/manifest C39–C42; C41/C42 cache/checkpoint local-only, không hash-pin trong runner/report; raw per-item/pair-level không có để tái tính độc lập; environment chỉ 4 trường; thứ tự mtime cache C39/C41 trước prereg cần owner xác nhận; C39/C40 artifacts được commit muộn trong `8f646fb`; HEAD-signature map C39/C40/C41 chưa đầy đủ.
- **Không có bằng chứng** trong phạm vi kiểm toán cho việc sửa artifact/CLAIMS để che caveat; các caveat C40/C41 vẫn hiện diện và nhất quán ở nhiều nơi. Báo cáo này **không** kết luận "provenance hoàn hảo", **không** kết luận gian lận, và **không** đủ cơ sở để nâng external.
- **T3 cross-reference (chi tiết §8):** JSON T3 strict-finite có `status=PASS_WITH_DISCLOSED_CAVEATS`, `hard_errors=0`, xác nhận các core check (hash report/figure, strict-finite/schema/seeds/hypotheses, executed signature, prereg commit, script, hiện diện disclosure). Kết quả này **scoped** cho các kiểm tra tự động đó, **không** xóa các gap thủ công T2 (G8–G15) và **không** phủ định phát hiện lệch tài liệu HEAD-signature C41 (G10).

---

## 3. Bảng bằng chứng theo claim

Hai bảng 3.1 và 3.2 cùng tạo thành bảng bằng chứng đầy đủ cho từng claim (đủ các cột brief yêu cầu).

### 3.1. Định danh, prereg, seeds, report và figure

| Claim | Study ID | Prereg commit(s) / chữ ký | Seeds (`ep=8`) | Report JSON + SHA-256 + khớp `CLAIMS.md` | Figure + SHA-256 + khớp `CLAIMS.md` & report |
|---|---|---|---|---|---|
| **C39** | `CAUSAL-RELAY-16` | Prereg `86c22cef853808e035b87f379959ebe23dfc5f42` (2026-12-24T16:30:06+07, msg sig `b6056ffc7733aad0`); result `d761a9ddaaeccdf40348cca911eb16fb02d1336b` | `19101..19105` | `bench/causal_relay_16_report.json`<br>`b51a0ab4f39e459f163f916f2c5765177e6735b2abc3a33216828165926c0a9d`<br>**khớp CLAIMS** (`CLAIMS.md:597`) | `assets/causal_relay_16_qs_midlayers.png`<br>`a2862cf1c289d4b109e889168a6ae0d0b9ceee93ed8bb8115c33b920f33a5f16`<br>**khớp report + CLAIMS** |
| **C40** | `CAUSAL-RELAY-17` | Prereg `7c74132cd514d73b99a617183a3a14403796da6b` (2026-12-24T21:00:26+07, msg sig `bac2b42157734eb9`); amendment `aeb21c9d691a48ef61ccef87625f2542adc568d2` (21:01:34+07); result `9ad105ac3630f441adcd95befe6f580c7a0aa3c7` | `20101..20105` | `bench/causal_relay_17_report.json`<br>`54de3eb48c418edc28dee6835f266b11c0bc5d9e4797506eb2962e4979d034d1`<br>**khớp CLAIMS** (`CLAIMS.md:616`) | `assets/causal_relay_17_oot_and_copyhead.png`<br>`b0b437c7980718606b94305d96f5fb6e70309801add4738ad78ec7f55b87f865`<br>**khớp report + CLAIMS** |
| **C41** | `CAUSAL-RELAY-18` | Prereg `4cce4d3d69273b93ab04b0a7b76377053cd8ad45` (2026-12-24T21:37:50+07, msg sig `c964f5770b139136`); pre-eval fix `f539426cd72beb14a4ad33c1bd4f934ee55f018e` (21:38:42+07); result `8ce1255f91034a2de38d93b0bd75f9cf7e7217af` | `21101..21105` | `bench/causal_relay_18_report.json`<br>`a114ad1c2e6f166a9314e6c14c6075d03c2933631faa230e1c3fb52184d2d0cf`<br>**khớp CLAIMS** (`CLAIMS.md:635`) | `assets/causal_relay_18_2hop_and_samefamily.png`<br>`6dbcce3a28b350e931b0f88247fe7dca5675db33d9b9ed5e65ca2600e4624df8`<br>**khớp report + CLAIMS** |
| **C42** | `CAUSAL-RELAY-19` | Prereg `059a5f4567dc416069640420f01644700d7ca174` (2026-12-25T08:30:20+07, msg sig `63fd306b036de603`); result `6c89937aa234d7cc409ced2e74760625836f1bdd` | `22101..22105` | `bench/causal_relay_19_report.json`<br>`473bfb4412dcb7de065a6f5bfa82cf77c9c544b2351a111db60499ab9fe561de`<br>**khớp CLAIMS** (`CLAIMS.md:657`) | `assets/causal_relay_19_depth_restoration.png`<br>`942f9881b02fdbeb3c96bfd8d77e1100bae4fd979474eacda148a80d24ac7542`<br>**khớp report + CLAIMS** |

### 3.2. Script, notes, caveat và kết luận

| Claim | Scripts được dẫn / tồn tại (SHA-256 HEAD; SHA-256 tại commit chạy) | Notes | Caveat / disclosure | Kết luận artifact |
|---|---|---|---|---|
| **C39** | Extractor `bench/extract_causal_relay16_neutral_maps.py`: HEAD `2ce7493fd39790f34af220d790eec4250a53b197efd1f2ed3491581317e8b69b`; @`86c22ce` `b8da76c1bf07c277463cba079834cf2d34916c426aad843af8321777228b1bf8`<br>Runner `bench/run_causal_relay16_qs_midlayers.py`: HEAD `b67d7165cbc8a7b7c403b3082c51772eca4d70f80c22d3f3da4da62742b98878`; @`86c22ce`/`d761a9d` `6d6af8480df387adb9759ba27438f9f8d19f5ef1cef50e5cc7109aa52cd64fc8`<br>Cả hai tồn tại; `CLAIMS.md:597` dẫn đúng tên | `notes/019-symmetric-qs-midlayer-record-and-compression-law.md` (tồn tại; provenance line 36) | Resume `8/25` (CLAIMS:595; note 019:36). Không có disclosure cho mtime cache `16:25:53` trước prereg `16:30:06`; HEAD sig `c32011e295d85ff0` không xuất hiện trong repo; artifacts commit muộn `8f646fb` | **KHỚP** |
| **C40** | Extractor `bench/extract_causal_relay17_oot_prefix.py`: HEAD `7d749e64dfa65af8cb365ba487adea6d67cdeb576c4280a76c64cb03d313e6d6`; @`7c74132` `fa418e1954076cd01450db156e6842770bc537ed68d59b5ab42e8b0979fe429b`<br>Runner `bench/run_causal_relay17_oot_and_copyhead.py`: HEAD `b5635471d5d1c482ce780793ca17b07d8152845544c2fc180fbba6f48ebbc6dc`; @`aeb21c9`/`9ad105a` `439e75a8b066c4d0a39ae7894c65d84ecb1f5a3993a4dc6231d9ce96872f2be4`; @`7c74132` `378c375dc4e90c5846515cbfb9f37ed97c624c07686847267ee18a9618eda6f9`<br>Cả hai tồn tại; `CLAIMS.md:616` dẫn đúng tên | `notes/020-blind-oot-4of4-and-copyhead-proof.md` (tồn tại; provenance line 58) | **C40 timing deviation đã disclosure** (CLAIMS:614; note 020:58; `C40_PROTOCOL_AUDIT_2026-12-24.md:14–17`; PREREG:19; manifest `pre_run_cache`). C41 self-correction attribution C40 (C40 audit:34; CLAIMS C41). HEAD sig `73793c738c6967f0` không xuất hiện trong repo; artifacts commit muộn `8f646fb` | **KHỚP + disclosure đã biết** |
| **C41** | Extractor `bench/extract_causal_relay18_maps.py`: HEAD `eb4ae7b2e173a2c094fa1b628bfe9074c94a68f8042db93b0aa6c79168b589de`; @`4cce4d3` `d877d23adebb7683ccec549fb3dfa352aa45f512ef376711dab1daa66d3504ac`<br>Runner `bench/run_causal_relay18_2hop_and_samefamily.py`: HEAD `e96c5e82bb87693c6e38140c4259a276e125e503000c2fad78c114dd310557ae`; @`f539426`/`8ce1255` `fe7bee86c562af517df4827263aa019889090ade4ea84b010f676a40f129b86f`; @`4cce4d3` `30fe7ffe5c02103fed555f43680bdc60bf1f0b1ed21edbe935495c331cf81941`; @`db35c7d` `c8068780615350bd011a4498d0e7f071e0a1a6b2e48b29bdfe37ebf96cfd8ec8`<br>Cả hai tồn tại; `CLAIMS.md:635` dẫn đúng tên | `notes/021-same-family-ceiling-2hop-and-recency-bias.md` (tồn tại; pair caveat lines 11–16; provenance line 55) | Pair-level caveat (`n=64`→`32` cặp) đã disclosure (CLAIMS:627; note 021:11–16); resume `1/20` (note 021:55); shift `db35c7d`→`9ff…` được ghi nhưng **HEAD thực tế `34d873…` chưa được cập nhật** (CLAIMS:633,635; note 021:55; PREREG:23; REPRO:164); mtime cache `21:36:30` trước prereg `21:37:50` chưa thấy disclosure; artifacts local-only | **KHỚP artifact; LỆCH tài liệu HEAD-sig** |
| **C42** | Runner `bench/run_causal_relay19_depth_restoration.py`: HEAD/@`6c89937`/@`db35c7d` `2c9993bdddb862377604982fb7842b8aae106772d40c1ba746fa3a501895cabb`; @`059a5f4` `c2576630e77f12ae36a1312ce802a5e7b2cef23e727931b2e740e7c58033c5fd`<br>**Không tồn tại** `bench/extract_causal_relay19_*.py` — không phải lỗi vì `CLAIMS.md:657` chỉ dẫn runner; runner dùng lại cache CR-18/CR-17/prefix của nghiên cứu trước | `notes/022-depth-restoration-cures-copyhead-and-oot-tradeoff.md` (tồn tại; pair caveat lines 11–16; provenance line 50) | Resume `7/20` + `--resume-sig 63fd306b036de603` (CLAIMS:655; note 022:50; runner line 433); pair-level (`2^8`/`n=32`) đã ghi CLAIMS:641–645/note 022:11–16; path-only shift `db35c7d`→`2ccb…` ghi đúng trong `CLAIMS.md` mục C41 (dòng 634; không nằm trong section C42); artifacts local-only, không có cache CR-19 riêng; cache input không được hash-pin trong runner/report | **KHỚP** |

> Ghi chú anchor: đường dẫn + heading/field được ưu tiên hơn số dòng tuyệt đối vì workstream song song có thể chèn dòng; số dòng nêu tại snapshot `2026-12-26T03:12:30Z`.

---

## 4. Kiểm toán chi tiết từng claim

### 4.0. Phương pháp kiểm tra chung (strict JSON, split hash, chữ ký)

#### A. Raw hash report/figure

Lệnh đã chạy:

```bash
sha256sum bench/causal_relay_1{6,7,8,9}_report.json \
          assets/causal_relay_1{6,7,8,9}_*.png
```

Output:

```text
b51a0ab4f39e459f163f916f2c5765177e6735b2abc3a33216828165926c0a9d  bench/causal_relay_16_report.json
54de3eb48c418edc28dee6835f266b11c0bc5d9e4797506eb2962e4979d034d1  bench/causal_relay_17_report.json
a114ad1c2e6f166a9314e6c14c6075d03c2933631faa230e1c3fb52184d2d0cf  bench/causal_relay_18_report.json
473bfb4412dcb7de065a6f5bfa82cf77c9c544b2351a111db60499ab9fe561de  bench/causal_relay_19_report.json
a2862cf1c289d4b109e889168a6ae0d0b9ceee93ed8bb8115c33b920f33a5f16  assets/causal_relay_16_qs_midlayers.png
b0b437c7980718606b94305d96f5fb6e70309801add4738ad78ec7f55b87f865  assets/causal_relay_17_oot_and_copyhead.png
6dbcce3a28b350e931b0f88247fe7dca5675db33d9b9ed5e65ca2600e4624df8  assets/causal_relay_18_2hop_and_samefamily.png
942f9881b02fdbeb3c96bfd8d77e1100bae4fd979474eacda148a80d24ac7542  assets/causal_relay_19_depth_restoration.png
```

Tất cả hash trên xuất hiện nguyên văn trong `CLAIMS.md` (C39–C42) và khớp `report.figure_sha256`/`figure_path` của từng report; không có mismatch.

#### B. Strict JSON, schema, hypotheses/failed_criteria

Lệnh đã chạy:

```bash
python3 -B - <<'PY'
import json, math, hashlib, pathlib
def reject(x): raise ValueError('non-finite ' + x)
def finite(x):
    if isinstance(x, float): return math.isfinite(x)
    if isinstance(x, dict): return all(finite(v) for v in x.values())
    if isinstance(x, list): return all(finite(v) for v in x)
    return True
claims = pathlib.Path('CLAIMS.md').read_text(encoding='utf-8')
for n, claim in [(16,'C39'),(17,'C40'),(18,'C41'),(19,'C42')]:
    p = pathlib.Path(f'bench/causal_relay_{n}_report.json')
    d = json.loads(p.read_text(encoding='utf-8'), parse_constant=reject)
    rh = hashlib.sha256(p.read_bytes()).hexdigest()
    fh = hashlib.sha256(pathlib.Path(d['figure_path']).read_bytes()).hexdigest()
    hys = {k: {'supported': v['supported'],
               'positive_seeds': v['positive_seeds'],
               'failed_criteria': v['failed_criteria']}
           for k, v in d['hypotheses'].items()}
    print(claim, d['study_id'], 'keys=', len(d), 'finite=', finite(d),
          'ev=', d['evidence_class'], 'sig=', d['run_signature'],
          'seeds=', d['design']['seeds'], 'env_keys=', sorted(d['environment']))
    print('  report_sha_match_claims=', rh in claims,
          'figure_path=', d['figure_path'],
          'figure_sha_match_report+claims=', fh == d['figure_sha256'] and fh in claims)
    print('  hypotheses=', json.dumps(hys, sort_keys=True))
PY
```

Output rút gọn (giữ nguyên giá trị):

```text
C39 CAUSAL-RELAY-16 keys= 15 finite= True ev= internal_self_reported sig= b6056ffc7733aad0 seeds= [19101, 19102, 19103, 19104, 19105] env_keys= ['cpu', 'numpy', 'os', 'python']
  report_sha_match_claims= True figure_path= assets/causal_relay_16_qs_midlayers.png figure_sha_match_report+claims= True
  hypotheses= {"H1":{"failed_criteria":[],"positive_seeds":5,"supported":true},"H2":{"failed_criteria":[],"positive_seeds":5,"supported":true},"H3":{"failed_criteria":["threshold_met","seed_t_ci_low_gt_zero","item_boot_ci_low_gt_zero","at_least_4_of_5_seeds_positive"],"positive_seeds":0,"supported":false},"H4":{"failed_criteria":[],"positive_seeds":5,"supported":true}}
C40 CAUSAL-RELAY-17 keys= 17 finite= True ev= internal_self_reported sig= 1119174095fcec31 seeds= [20101, 20102, 20103, 20104, 20105] env_keys= ['cpu', 'numpy', 'os', 'python']
  report_sha_match_claims= True figure_path= assets/causal_relay_17_oot_and_copyhead.png figure_sha_match_report+claims= True
  hypotheses= {"H1":{"failed_criteria":[],"positive_seeds":5,"supported":true},"H2":{"failed_criteria":[],"positive_seeds":5,"supported":true},"H3":{"failed_criteria":[],"positive_seeds":4,"supported":true},"H4":{"failed_criteria":[],"positive_seeds":5,"supported":true}}
C41 CAUSAL-RELAY-18 keys= 16 finite= True ev= internal_self_reported sig= a2818780d083c461 seeds= [21101, 21102, 21103, 21104, 21105] env_keys= ['cpu', 'numpy', 'os', 'python']
  report_sha_match_claims= True figure_path= assets/causal_relay_18_2hop_and_samefamily.png figure_sha_match_report+claims= True
  hypotheses= {"H1":{"failed_criteria":[],"positive_seeds":5,"supported":true},"H2":{"failed_criteria":[],"positive_seeds":5,"supported":true},"H3":{"failed_criteria":["threshold_met","seed_t_ci_low_gt_zero","item_boot_ci_low_gt_zero","at_least_4_of_5_seeds_positive"],"positive_seeds":0,"supported":false},"H4":{"failed_criteria":[],"positive_seeds":5,"supported":true}}
C42 CAUSAL-RELAY-19 keys= 17 finite= True ev= internal_self_reported sig= 63fd306b036de603 seeds= [22101, 22102, 22103, 22104, 22105] env_keys= ['cpu', 'numpy', 'os', 'python']
  report_sha_match_claims= True figure_path= assets/causal_relay_19_depth_restoration.png figure_sha_match_report+claims= True
  hypotheses= {"H1":{"failed_criteria":[],"positive_seeds":5,"supported":true},"H2":{"failed_criteria":["threshold_met"],"positive_seeds":5,"supported":false},"H3":{"failed_criteria":[],"positive_seeds":5,"supported":true},"H4":{"failed_criteria":[],"positive_seeds":5,"supported":true}}
```

Cả bốn report đều strict-finite (từ chối `NaN`/`Infinity` qua `parse_constant` + kiểm đệ quy), `evidence_class = internal_self_reported`, đúng 5 seeds, đúng `figure_path`, `figure_sha256` khớp file thật và `CLAIMS.md`; môi trường chỉ có đúng 4 khóa `{os, cpu, python, numpy}`.

#### C. Split/corpus canonical hash

Lệnh đã chạy:

```bash
python3 -B - <<'PY'
import json, hashlib, pathlib
def canon(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
for p in ['bench/splits/relay_contextual_audit_v2.json',
          'bench/splits/relay_oot_paraphrase_v1.json',
          'bench/splits/relay_neutral_align_v1.json']:
    b = pathlib.Path(p).read_bytes()
    print(p, 'raw=' + hashlib.sha256(b).hexdigest(), 'canonical=' + canon(json.loads(b)))
PY
git ls-files bench/splits/relay_contextual_audit_v2.json \
              bench/splits/relay_oot_paraphrase_v1.json \
              bench/splits/relay_neutral_align_v1.json
```

Output:

```text
bench/splits/relay_contextual_audit_v2.json raw=78b1227868320ec4ebbb940b3e07a3f0a897ef4f32929e4c7f0e18f46e7ea7c0 canonical=9cf086557cd68b9eb46d9ae53fe980e686392d24dde53593547091cda8bc6bc0
bench/splits/relay_oot_paraphrase_v1.json raw=d3441aaca43733f80ac3ec37297ad2d4fb1374a291b7957e68e4719a7f5b896a canonical=f1d3f54ed21469d3ba02a4a14d3c053c87a0f1c60d9e51993b84a6a60acf5a54
bench/splits/relay_neutral_align_v1.json raw=c7bd94a969342fa4115eeb80f1981d7162fcb51ddf77e78e636b89cf2bbc6391 canonical=884a52a97be06662bb435b9724ca2c59b45a555586ce97a45f4d9979c6fe8ab1
bench/splits/relay_contextual_audit_v2.json
bench/splits/relay_oot_paraphrase_v1.json
bench/splits/relay_neutral_align_v1.json
```

- `EXPECTED_SPLIT_SHA = 9cf08655…6bc0` (`bench/run_causal_relay02.py:80`), `EXPECTED_OOT_SHA = f1d3f54e…5a54` (`bench/run_causal_relay04_stitching.py:89`), khớp canonical hash và được assert trong runner C39–C42 (`run_causal_relay16...`, `run_causal_relay17...`, `run_causal_relay18...` dòng 474–475, `run_causal_relay19...` dòng 436–439).
- Neutral corpus canonical hash `884a52a9…8ab1` khớp `design.w_ctx_qs_mid_meta.corpus_sha256` của C39/C40, `neutral_corpus_sha256` của C39 manifest, và `design.cr18_extract_meta.corpus_sha256` của C41. Cả ba split/corpus đều được track trong git.

#### D. Commit, chữ ký và bản đồ executed-sig ↔ HEAD-sig

Lệnh kiểm commit:

```bash
for c in 86c22ce d761a9d 7c74132 aeb21c9 9ad105a \
         4cce4d3 f539426 8ce1255 059a5f4 6c89937 \
         db35c7d 70081e2 8f646fb 012691c; do
  git cat-file -t "$c"
  git show -s --format='%h %aI %s' "$c"
done
```

Tất cả trả về `commit`. Script đã chạy để tính lại chữ ký offline từ đúng payload `compute_run_signature()` (`script_sha256` của runner blob tại commit, `v2_split_sha256`, `oot_split_sha256`, `dst_layer`/`depths` khi có, `seeds`, `fixed_epochs=8`, `thresholds`):

```bash
python3 -B - <<'PY'
import hashlib, json, subprocess
V2 = '9cf086557cd68b9eb46d9ae53fe980e686392d24dde53593547091cda8bc6bc0'
OOT = 'f1d3f54ed21469d3ba02a4a14d3c053c87a0f1c60d9e51993b84a6a60acf5a54'
def sig(rev, path, extra):
    blob = subprocess.check_output(['git', 'show', f'{rev}:{path}'])
    p = {'script_sha256': hashlib.sha256(blob).hexdigest(),
         'v2_split_sha256': V2, 'oot_split_sha256': OOT,
         'seeds': None, 'fixed_epochs': 8, 'thresholds': None}
    p.update(extra)
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]
# extra lần lượt: seeds/thresholds/dst_layer/depths đúng theo từng runner
PY
```

Kết quả kiểm trực tiếp:

| Claim | Commit kiểm | Runner SHA-256 | `compute_run_signature()` | Ý nghĩa |
|---|---|---|---|---|
| C39 | `86c22ce` (prereg/chạy) và `d761a9d` | `6d6af8480df387adb9759ba27438f9f8d19f5ef1cef50e5cc7109aa52cd64fc8` | `b6056ffc7733aad0` | **Khớp report C39** |
| C39 | `HEAD` `012691c` | `b67d7165cbc8a7b7c403b3082c51772eca4d70f80c22d3f3da4da62742b98878` | `c32011e295d85ff0` | Không có trong `CLAIMS.md`/notes/REPRO tại snapshot |
| C40 | `7c74132` (prereg gốc) | `378c375dc4e90c5846515cbfb9f37ed97c624c07686847267ee18a9618eda6f9` | `bac2b42157734eb9` | **Khớp commit message prereg** |
| C40 | `aeb21c9` (amendment) / `9ad105a` | `439e75a8b066c4d0a39ae7894c65d84ecb1f5a3993a4dc6231d9ce96872f2be4` | `1119174095fcec31` | **Khớp report C40** |
| C40 | `HEAD` `012691c` | `b5635471d5d1c482ce780793ca17b07d8152845544c2fc180fbba6f48ebbc6dc` | `73793c738c6967f0` | Không có trong repo tại snapshot |
| C41 | `4cce4d3` (prereg gốc) | `30fe7ffe5c02103fed555f43680bdc60bf1f0b1ed21edbe935495c331cf81941` | `c964f5770b139136` | **Khớp commit message prereg** |
| C41 | `f539426` (fix) / `8ce1255` | `fe7bee86c562af517df4827263aa019889090ade4ea84b010f676a40f129b86f` | `a2818780d083c461` | **Khớp report C41** |
| C41 | `db35c7d` (path-only) | `c8068780615350bd011a4498d0e7f071e0a1a6b2e48b29bdfe37ebf96cfd8ec8` | `9ff778cf9862a82d` | Đúng tại `db35c7d`; tài liệu vẫn gọi là HEAD |
| C41 | `HEAD` `012691c` | `e96c5e82bb87693c6e38140c4259a276e125e503000c2fad78c114dd310557ae` | `34d873552b09cae9` | **Không có trong repo**; `70081e2` đổi runner sau `db35c7d` |
| C42 | `059a5f4` (prereg) | `c2576630e77f12ae36a1312ce802a5e7b2cef23e727931b2e740e7c58033c5fd` | `63fd306b036de603` | **Khớp report C42 + `--resume-sig`** |
| C42 | `6c89937` / `db35c7d` / `HEAD` | `2c9993bdddb862377604982fb7842b8aae106772d40c1ba746fa3a501895cabb` | `2ccbea9e308abb7c` | Khớp tài liệu `HEAD` C42 (giá trị nêu trong `CLAIMS.md` mục C41 dòng 634; không lặp lại trong section C42); report dùng `--resume-sig 63fd…` |

Kiểm tra sự hiện diện chuỗi chữ ký:

```bash
for s in c32011e295d85ff0 73793c738c6967f0 34d873552b09cae9 9ff778cf9862a82d; do
  echo "== $s"; grep -RIn --exclude-dir=.git --exclude='*.png' -F "$s" . || true
done
```

Kết quả: `c32011e295d85ff0`, `73793c738c6967f0`, `34d873552b09cae9` **không xuất hiện** trong repo tại snapshot; `9ff778cf9862a82d` xuất hiện trong `CLAIMS.md:633,635`, `REPRO.md:164`, note 021:55, `bench/PREREG_DRAFT_K4_BUDGET.md:23`, brief T1:31 (và script T3 untracked). Điều này xác nhận C39/C40 HEAD-sig chưa được ghi, và C41 HEAD-sig trong tài liệu bị stale sau `70081e2`.

### 4.1. C39 — `CAUSAL-RELAY-16`

**Định danh và hash.** Report `bench/causal_relay_16_report.json` (`b51a0ab4…c0a9d`) và figure `assets/causal_relay_16_qs_midlayers.png` (`a2862cf1…3a5f16`) khớp raw SHA-256, `CLAIMS.md:597`, `report.figure_sha256`/`figure_path`. Lệnh kiểm:

```bash
sha256sum bench/causal_relay_16_report.json assets/causal_relay_16_qs_midlayers.png
python3 -B -c "import json;d=json.load(open('bench/causal_relay_16_report.json'));print(d['study_id'],d['run_signature'],d['generated_at'],d['runtime_seconds'],d['design']['seeds'],d['evidence_class'],d['environment'],d['figure_path'],d['figure_sha256'])"
```

Output:

```text
CAUSAL-RELAY-16 b6056ffc7733aad0 2026-12-24T13:51:58Z 1143.26 [19101, 19102, 19103, 19104, 19105] internal_self_reported {'os':'Android (13)','cpu':'aarch64','python':'3.14.10','numpy':'2.5.5'} assets/causal_relay_16_qs_midlayers.png a2862cf1c289d4b109e889168a6ae0d0b9ceee93ed8bb8115c33b920f33a5f16
```

**Strict JSON / hypotheses.** `keys=15`, `finite=True`, strict-finite đạt. H1/H2/H4 `supported=true`, `positive_seeds=5`, `failed_criteria=[]`; H3 `supported=false`, `positive_seeds=0`, `failed_criteria=[threshold_met, seed_t_ci_low_gt_zero, item_boot_ci_low_gt_zero, at_least_4_of_5_seeds_positive]`, `holm_p_lt_0_05` không nằm trong failed (khớp mô tả "FAIL (REVERSED)" và Holm `p=0.0053` ở `CLAIMS.md:588–592`). Không có NaN/Infinity.

**Prereg, chữ ký, timeline.** `git cat-file -t 86c22ce...` → `commit`; prereg `86c22ce` lúc `2026-12-24T16:30:06+07:00`, message `sig=b6056ffc7733aad0`; result `d761a9d` lúc `20:53:24+07:00`. Runner blob tại `86c22ce`/`d761a9d` là `6d6af848…`; payload `compute_run_signature()` cho `b6056ffc7733aad0`, khớp report. Hay nói cách khác: **executed signature khớp**; tại HEAD runner đã đổi thành `b67d7165…` và cho `c32011e295d85ff0`, không xuất hiện trong repo. `db35c7d` chỉ thay path hardcoded bằng `_sibling_repo()` (`import os` + `_sibling_repo`, không đổi seeds/thuật toán/threshold theo diff đã kiểm); `70081e2` không đổi runner 16.

**Artifacts / manifest.**

- `bench/causal_relay_16_artifacts/manifest.json` (commit `8f646fb`, không phải commit result `d761a9d`) ghi `claim_id=C39`, `study_id=CAUSAL-RELAY-16`, `external_independent_reproductions=0`, `preregistration_commit=86c22ce…`, `report_sha256=b51a0ab4…`, `figure_sha256=a2862cf1…`, `in_template_split_sha256=9cf0…`, `neutral_corpus_sha256=884a…`, `run_signature=b6056ffc7733aad0`, `source_sha256` runner `6d6af848…`, extractor `b8da76c1…`.
- Kiểm thực tế: **25/25 seed checkpoint JSON** trong `checkpoints/` tồn tại và SHA-256 khớp manifest; `map_artifacts.meta.json` `8fe7e968d8734e7f151240fbc9fadcc89434f22b4779e87a20ddace1818ebd87` và `w_ctx_qs_mid_maps.npz` `45e465d193f1590f737e846eeb8fedc23a042958e47ba616d47cbaa9f79c6069` khớp; report/figure hash khớp manifest.
- `meta.json` của cache/artifact có SHA-256 `8fe7e968…` và **bằng đúng** `report.design.w_ctx_qs_mid_meta`; `extract_seconds=113.04`.
- Manifest `provenance_notes` (dòng 144–168) ghi hash pre-db runner/extractor và post-db runner/extractor; **không có** trường model/tokenizer/revision/hash, không có disclosure mtime cache.
- Manifest/artifacts chỉ được commit trong `8f646fb46f73796d84b82901096c9308d521d71c` ngày `2026-12-26T07:38:41+07:00`, message không liên quan (`docs: bump jepa-neuralese satellite to v8.0.1`); commit này có 55 file thay đổi, trong đó 51 file thuộc `bench/causal_relay_16_artifacts/` + `bench/causal_relay_17_artifacts/` (C39 28 file = 25 ckpt + 2 map/meta + manifest; C40 23 file = 20 ckpt + 2 map/meta + manifest). Đây là bằng chứng git về thời điểm đưa artifact lên repo, không phải bằng chứng bytes lúc chạy khác hiện tại; tính khớp hiện tại dựa trên manifest + raw hash.

**Timing cache quan sát được.** Lệnh:

```bash
stat -c '%n | %s | %y' /data/user/0/ai.antigem/files/usr/tmp/causal_relay_16_cache/meta.json \
  /data/user/0/ai.antigem/files/usr/tmp/causal_relay_16_cache/w_ctx_qs_mid_maps.npz
git show -s --format='%h %aI %s' 86c22ce
grep -RIn --exclude-dir=.git -E '16:25|pre-?registration|timing|preprocessing exposure' \
  CLAIMS.md notes/019-symmetric-qs-midlayer-record-and-compression-law.md \
  bench/causal_relay_16_artifacts/manifest.json REPRO.md C40_PROTOCOL_AUDIT_2026-12-24.md || true
```

Output chính:

```text
causal_relay_16_cache/meta.json | 2526 | 2026-12-24 16:25:53.242846553 +0700
causal_relay_16_cache/w_ctx_qs_mid_maps.npz | ... | 2026-12-24 16:25:53... +0700
86c22ce 2026-12-24T16:30:06+07:00 prereg(C39): ...
```

- mtime cache **trước** prereg commit `86c22ce` (`16:30:06 +07`) khoảng 4 phút 13 giây. `grep` không tìm thấy disclosure timing nào cho C39 trong `CLAIMS.md`, note 019, manifest hoặc `REPRO.md`.
- **Không suy đoán** đây là vi phạm hay exposure: cache C39 là map trung tính (`w_ctx_qs_mid_maps`), `meta.json` không chứa trường outcome đánh giá; mtime cũng có thể bị ảnh hưởng bởi copy/restore. Tuy nhiên đây là **quan sát cần owner xác nhận** vì thứ tự mtime trước prereg chưa được disclosure như C40.
- Resume: `CLAIMS.md:595` và note 019:36 ghi resumed once từ `8/25` checkpoint sau server restart; report `runtime_seconds=1143.26`; không có mâu thuẫn.

**Caveat/gap C39.** Không có mismatch hash/schema/executed sig. Gap: model/tokenizer pin không có trong report/manifest; cache mtime trước prereg chưa disclosure; HEAD sig `c320…` không được ghi; artifacts commit muộn; checkpoint chỉ chứa metric tổng hợp theo arm-seed (ví dụ `Q12_nosnd_s19101.json` keys `run_signature, arm, seed, n_params, eval, extra_evals`), không có raw per-item.

### 4.2. C40 — `CAUSAL-RELAY-17`

**Định danh và hash.** Report `bench/causal_relay_17_report.json` (`54de3eb4…9d034d1`), figure `assets/causal_relay_17_oot_and_copyhead.png` (`b0b437c7…b87f865`) khớp raw SHA-256, `CLAIMS.md:616`, `report.figure_sha256`/`figure_path`. Lệnh kiểm:

```bash
sha256sum bench/causal_relay_17_report.json assets/causal_relay_17_oot_and_copyhead.png
python3 -B -c "import json;d=json.load(open('bench/causal_relay_17_report.json'));print(d['study_id'],d['run_signature'],d['generated_at'],d['runtime_seconds'],d['design']['seeds'],d['evidence_class'],d['environment'],d['figure_path'],d['figure_sha256'])"
```

Output:

```text
CAUSAL-RELAY-17 1119174095fcec31 2026-12-24T14:24:01Z 1136.61 [20101, 20102, 20103, 20104, 20105] internal_self_reported {'os':'Android (13)','cpu':'aarch64','python':'3.14.10','numpy':'2.5.5'} assets/causal_relay_17_oot_and_copyhead.png b0b437c7980718606b94305d96f5fb6e70309801add4738ad78ec7f55b87f865
```

**Strict JSON / hypotheses.** `keys=17`, `finite=True`. H1/H2/H4 `supported=true`, `positive_seeds=5`; H3 `supported=true`, `positive_seeds=4`, `failed_criteria=[]`; tất cả Holm `p`/`failed_criteria` khớp `CLAIMS.md:603–607` (H3 `4/5` nhưng vẫn đạt decision rule). Không có NaN/Infinity.

**Prereg, amendment, chữ ký, timeline.**

- `git cat-file -t 7c74132...` và `aeb21c9...` → `commit`.
- `7c74132` lúc `2026-12-24T21:00:26+07:00`, message `sig=bac2b42157734eb9`; `aeb21c9` lúc `21:01:34+07:00`, message `prereg(C40): populate alt_id on v2 heldout_tasks before copy-head audit (no eval run yet)`; result `9ad105a` lúc `21:27:01+07:00`.
- Diff `aeb21c9` chỉ thêm 2 dòng `t["alt_id"] = int(s_tok.encode(" " + t["alt_target"])[0])` cho `v2["heldout_tasks"]` (2 insertions), không đổi seeds/thuật toán.
- Runner blob tại `7c74132` `378c375d…` → sig `bac2b42157734eb9`; tại `aeb21c9`/`9ad105a` `439e75a8…` → sig `1119174095fcec31`, **khớp report**. HEAD runner `b5635471…` → sig `73793c738c6967f0`, không xuất hiện trong repo; `70081e2` không đổi runner 17.

**Disclosure timing deviation (đã biết, không phải mismatch).**

- `CLAIMS.md:614` ghi rõ cache OOT và plain-text ceiling sinh lúc `20:59:25 +07`, trước registration `7c74132` (`21:00:26 +07`) và amendment `aeb21c9` (`21:01:34 +07`), phải coi C40 là "registered relay analysis with preprocessing exposure, not a fully blind confirmatory test".
- Anchor nhất quán: `notes/020-blind-oot-4of4-and-copyhead-proof.md:58`; `C40_PROTOCOL_AUDIT_2026-12-24.md:14–17,40,42,46`; `bench/PREREG_DRAFT_K4_BUDGET.md:19`; `bench/causal_relay_17_artifacts/manifest.json` `pre_run_cache` (dòng 18–25) ghi `created_local=2026-12-24 20:59:25 +07:00`, `registration_commit_local=21:00:26`, `amendment_commit_local=21:01:34`, `disclosure=...`, hash `meta.json`/`oot_blind_qwen_smol.npz`.
- Kiểm mtime thực tế: `/usr/tmp/causal_relay_17_cache/{meta.json,oot_blind_qwen_smol.npz}` có mtime `2026-12-24 20:59:25.293358852 +0700`, khớp disclosure. Artifact copy `bench/causal_relay_17_artifacts/{meta.json,oot_blind_qwen_smol.npz}` hash `9ae57fb7…`/`56f76864…` khớp manifest `pre_run_cache`; `meta.json` có `extract_seconds=38.94`; C40 report `w_ctx_qs_mid_meta.extract_seconds=113.04` (map C39 tái sử dụng). `CLAIMS.md:614` ghi `extract_seconds=113.04`; không thấy xung đột hash, nhưng báo cáo không nhúng OOT meta extract 38.94 (chỉ có trong artifact `meta.json`).
- C40 audit dòng 34 ghi self-correction của C41 (copy-head attribution không quy riêng SmolLM2) và được C41/CLAIMS/note 021 duy trì; đây là disclosure minh bạch, không bị che.

**Artifacts / manifest.** `bench/causal_relay_17_artifacts/manifest.json` (cùng commit `8f646fb`) ghi `registration_commit=7c74132…`, `pre_run_amendment_commit=aeb21c9…`, `initial_commit_message_signature=bac2b42157734eb9`, `current_run_signature=1119174095fcec31`, `external_independent_reproductions=0`, `runner_sha256=439e75a8…`, `extractor_sha256=fa418e19…`, `pre_run_cache`; **20/20 seed checkpoint** tồn tại + SHA khớp; `oot_blind_qwen_smol.npz` `56f76864…` và `meta.json` `9ae57fb7…` khớp; report/figure khớp. Manifest `provenance_notes` ghi hash pre/post-db; không có model/tokenizer fields. C39/C40 artifacts vào git cùng `8f646fb` (không phải result commits).

**Caveat/gap C40.** Không mismatch hash/schema/executed sig. Timing deviation đã disclosure đúng và nhất quán. Gap còn lại: model/tokenizer pin thiếu; HEAD sig `7379…` chưa ghi; artifacts commit muộn; raw per-item không có; report không nhúng OOT cache hash (chỉ manifest/artifact có).

### 4.3. C41 — `CAUSAL-RELAY-18`

**Định danh và hash.** Report `bench/causal_relay_18_report.json` (`a114ad1c…84d2d0cf`), figure `assets/causal_relay_18_2hop_and_samefamily.png` (`6dbcce3a…624df8`) khớp raw SHA-256, `CLAIMS.md:635`, `report.figure_sha256`/`figure_path`. Lệnh kiểm:

```bash
sha256sum bench/causal_relay_18_report.json assets/causal_relay_18_2hop_and_samefamily.png
python3 -B -c "import json;d=json.load(open('bench/causal_relay_18_report.json'));print(d['study_id'],d['run_signature'],d['generated_at'],d['runtime_seconds'],d['design']['seeds'],d['evidence_class'],d['environment'],d['figure_path'],d['figure_sha256'],list(d.keys()))"
```

Output:

```text
CAUSAL-RELAY-18 a2818780d083c461 2026-12-25T01:10:14Z 1615.68 [21101, 21102, 21103, 21104, 21105] internal_self_reported {'os':'Android (13)','cpu':'aarch64','python':'3.14.10','numpy':'2.5.5'} assets/causal_relay_18_2hop_and_samefamily.png 6dbcce3a28b350e931b0f88247fe7dca5675db33d9b9ed5e65ca2600e4624df8 ['schema','study_id','direction','run_signature','generated_at','runtime_seconds','evidence_class','environment','design','ctx_anc_copy_head_audit','v2_summary_5seed','oot_summary_5seed','aggregates','hypotheses','figure_path','figure_sha256']
```

**Strict JSON / hypotheses.** `keys=16`, `finite=True`. H1/H2/H4 `supported=true`, `positive_seeds=5`, `failed_criteria=[]`; H3 `supported=false`, `positive_seeds=0`, `failed_criteria=[threshold_met, seed_t_ci_low_gt_zero, item_boot_ci_low_gt_zero, at_least_4_of_5_seeds_positive]` (reversed); khớp `CLAIMS.md:622–626`. Không có NaN/Infinity.

**Prereg, fix, chữ ký, timeline.**

- `git cat-file -t 4cce4d3...`, `f539426...`, `8ce1255...` → đều `commit`.
- `4cce4d3` lúc `2026-12-24T21:37:50+07:00`, message `sig=c964f5770b139136`; `f539426` lúc `21:38:42+07:00` (`fix derive_stream_seed/rng arg order before any eval runs`); result `8ce1255` lúc `2026-12-25T08:13:52+07:00`.
- Runner blob `30fe7ffe…` @`4cce4d3` → `c964f5770b139136`; `fe7bee86…` @`f539426`/`8ce1255` → `a2818780d083c461`, **khớp report**.
- `db35c7d` (path-only `_sibling_repo()`, same runner 18 diff) đổi SHA runner thành `c8068780…` → sig `9ff778cf9862a82d`. `70081e2` sửa runner 18 (font fallback, ghi JSON trước chart, try/except chart/write; không đổi seeds/math/threshold) đổi SHA thành `e96c5e82…` → sig tại HEAD **`34d873552b09cae9`**.
- **Lệch tài liệu:** `CLAIMS.md:633,635` vẫn ghi executed `a281…` → `9ff…` tại `HEAD`; note 021:55, `PREREG_DRAFT_K4_BUDGET.md:23`, brief T1:31 cũng vậy; `REPRO.md:164` nêu `a281…` → `9ff…` (`db35c7d`), sau đó ghi runner SHA mới `e96c5e82…` nhưng **không nêu sig mới `34d873…`**. `grep` xác nhận `9ff…` hiện diện trong các tài liệu này; `34d873…` không xuất hiện trong repo. Đây là **lệch tài liệu so với HEAD hiện tại**, không phải lệch chữ ký report đã chạy (`a281…` vẫn khớp `f539426`/`8ce1255`).

**Pair-level caveat (đã biết).**

- `CLAIMS.md:627` ghi: `delta_sym` symmetric-swap bị lặp giữa 2 thành viên cặp, nên `n=64` sign-flip/bootstrap double-count `32` cặp độc lập; p-value item-level nhỏ hơn `24×–40×`, CI hẹp hơn `29%–44%` trên H1–H3; kiểm lại unique-pair `n=32` 100k sign-flip/Holm giữ nguyên mọi quyết định H1–H4.
- Note 021:11–16 ghi giá trị pair-level (`H1 +3.2577`, pair Holm `0.0182`; `H2 +1.7392`, `0.0202`; `H3 −0.6325`, `0.0202`; `H4 +5.3758`, `0.00004`).
- Report JSON vẫn giữ item-level (`aggregates` không có trường pair-level); T2 **không tái tính độc lập** pair-level, chỉ xác nhận số liệu pair-level hiện nhất quán giữa `CLAIMS.md` và note 021 và không có trong report JSON. Đây là disclosure đã biết, không phải mismatch.
- Resume: `CLAIMS.md`/note 021:55 ghi resumed once from `1/20` atomic checkpoint; report `runtime_seconds=1615.68`; không mâu thuẫn.

**Cache / artifacts local-only và timing quan sát được.**

```bash
stat -c '%n | %s | %y' /data/user/0/ai.antigem/files/usr/tmp/causal_relay_18_cache/* \
  /data/user/0/ai.antigem/files/usr/tmp/causal_relay_18_ckpt/*.json | head -5
sha256sum /data/user/0/ai.antigem/files/usr/tmp/causal_relay_18_cache/cr18_2hop_and_maps.npz \
          /data/user/0/ai.antigem/files/usr/tmp/causal_relay_18_cache/meta.json
ls -d bench/causal_relay_18_artifacts bench/causal_relay_19_artifacts 2>&1
python3 -B - <<'PY'
import glob, json
files = sorted(glob.glob('/data/user/0/ai.antigem/files/usr/tmp/causal_relay_18_ckpt/*.json'))
print('ckpt_count=', len(files))
print('sigs=', {json.load(open(f))['run_signature'] for f in files})
print('arms=', sorted({json.load(open(f))['arm'] for f in files}))
PY
```

Output chính:

```text
/data/user/0/ai.antigem/files/usr/tmp/causal_relay_18_cache/cr18_2hop_and_maps.npz | 4729800 | 2026-12-24 21:36:30.929358984 +0700
/data/user/0/ai.antigem/files/usr/tmp/causal_relay_18_cache/meta.json | 1888 | 2026-12-24 21:36:30.929358984 +0700
896387b680ac56b8833ce432e8f7359570580cb88a28dbf1f30d89a2ac8a9ddf  .../causal_relay_18_cache/cr18_2hop_and_maps.npz
0f99b15a2a6c78e6dea44b219181e2a4102af860b58f67a6a7d7d028527c9a76  .../causal_relay_18_cache/meta.json
ls: cannot access 'bench/causal_relay_18_artifacts': No such file or directory
ls: cannot access 'bench/causal_relay_19_artifacts': No such file or directory
ckpt_count= 20
sigs= {'a2818780d083c461'}
arms= ['Q12_2hop_S_Q20', 'Q12_2hop_lin_Q20', 'Q12_Q20_nosnd', 'Q12_same_Q20']
```

- Cache C41 mtime `21:36:30 +07`, **trước prereg `4cce4d3` (`21:37:50 +07`) khoảng 1 phút 20 giây**. `meta.json` có các khóa: `corpus_sha256`, `v2_split_sha256`, `n_fit_pairs`, `n_val_pairs`, `Q12_to_S18`, `S18_c_med_norm`, `sink_S18_norm`, `real_S24_val_med_norm`, `hop_norms`, `qwen_plain_text_ctx_anc_copy_head_151936w`, `extract_seconds`. Meta này **bằng đúng** `report.design.cr18_extract_meta` (`extract_seconds=108.52`, `corpus_sha256=884a…`, `v2_split_sha256=9cf0…`).
- `grep` không tìm thấy disclosure nào cho mtime/trình tự cache C41 trong `CLAIMS.md`, note 021, manifest (không tồn tại) hay `REPRO.md`. Vì `meta.json` chứa `qwen_plain_text_ctx_anc_copy_head_151936w`, đây là **quan sát nhạy cảm cần owner xác nhận** (tương tự pattern C40 nhưng C40 đã disclosure, C41 chưa thấy); báo cáo không kết luận có exposure hay vi phạm.
- Report C41 không có trường hash cho file `cr18_2hop_and_maps.npz`/`meta.json`; runner C41 chỉ assert canonical split hash (`run_causal_relay18...:474–475`) rồi load các cache `CR18_NPZ`, `CR18_META`, `CR15_MAPS_NPZ`, `CR17_OOT_NPZ`, `PREFIX_CACHE_NPZ`, `QWEN_RECV_NPZ` (dòng 486–491) mà không assert hash cache. Artifacts C41 không có trong git, không có manifest; `git ls-files bench/causal_relay_18_artifacts bench/causal_relay_19_artifacts` trả về rỗng; 20 checkpoint local tồn tại, tất cả sig `a2818780d083c461`, đúng 4 arms × 5 seeds.

**Caveat/gap C41.** Pair-level caveat và resume đã disclosure; path-only shift đã disclosure nhưng HEAD-signature tài liệu stale; cache mtime trước prereg chưa disclosure; artifacts local-only; report/runner không hash-pin cache; model/tokenizer pin thiếu; không có raw per-item/pair-level.

### 4.4. C42 — `CAUSAL-RELAY-19`

**Định danh và hash.** Report `bench/causal_relay_19_report.json` (`473bfb44…fe561de`), figure `assets/causal_relay_19_depth_restoration.png` (`942f9881…d24ac7542`) khớp raw SHA-256, `CLAIMS.md:657`, `report.figure_sha256`/`figure_path`. Lệnh kiểm:

```bash
sha256sum bench/causal_relay_19_report.json assets/causal_relay_19_depth_restoration.png
python3 -B -c "import json;d=json.load(open('bench/causal_relay_19_report.json'));print(d['study_id'],d['run_signature'],d['generated_at'],d['runtime_seconds'],d['design']['seeds'],d['design']['depths'],d['evidence_class'],d['environment'],d['figure_path'],d['figure_sha256'],list(d['design'].keys()))"
```

Output:

```text
CAUSAL-RELAY-19 63fd306b036de603 2026-12-25T03:34:59Z 1074.0 [22101, 22102, 22103, 22104, 22105] [12, 16, 20] internal_self_reported {'os':'Android (13)','cpu':'aarch64','python':'3.14.10','numpy':'2.5.5'} assets/causal_relay_19_depth_restoration.png 942f9881b02fdbeb3c96bfd8d77e1100bae4fd979474eacda148a80d24ac7542 ['in_template_sha256','oot_split_sha256','depths','dst_norms','seeds','fixed_epochs','batch_size','kl_beta','prefix_fp16_bytes_K4_Q','thresholds_nats','grad_checks']
```

**Strict JSON / hypotheses.** `keys=17`, `finite=True`. H1/H3/H4 `supported=true`, `positive_seeds=5`, `failed_criteria=[]`; H2 `supported=false`, `positive_seeds=5`, `failed_criteria=["threshold_met"]` (+0.4243 so ngưỡng >0.50; các criterion khác đạt) — khớp `CLAIMS.md:641–645` và "missed 0.50 by 0.076 — never relaxed". Không có NaN/Infinity.

**Prereg, runner, chữ ký, timeline.**

- `git cat-file -t 059a5f4...`, `6c89937...`, `db35c7d...` → đều `commit`.
- `059a5f4` lúc `2026-12-25T08:30:20+07:00`, message `sig=63fd306b036de603`; result `6c89937` lúc `10:38:48+07:00`; `db35c7d` lúc `08:54:03+07:00` (giữa prereg và result).
- Runner blob `c2576630…` @`059a5f4` → `63fd306b036de603` (**khớp report**); `2c9993bd…` @`6c89937`/`db35c7d`/HEAD → `2ccbea9e308abb7c` (khớp giá trị tài liệu `HEAD` C42 nêu trong `CLAIMS.md` mục C41 dòng 634; không lặp trong section C42 — T3 ghi `post_refactor_signature_mentioned_in_section=false`, `..._in_claims=true`). Runner C42 có `--resume-sig`, dòng 433: `sig = args.resume_sig or compute_run_signature()`; note 022:50 và `CLAIMS.md:655` ghi resume từ `7/20` với `--resume-sig 63fd306b036de603`.
- Local `causal_relay_19_ckpt` có 20 file JSON, 4 arms (`same_L12`, `same_L16`, `same_L20`, `nosnd_L12`) × 5 seeds `22101..22105`, mọi file `run_signature=63fd306b036de603`. Không có `/usr/tmp/causal_relay_19_cache`.
- **Không có `bench/extract_causal_relay19_*.py`** (`ls bench/extract_causal_relay19*` → không tồn tại). **Không phải defect**: `CLAIMS.md:657` chỉ dẫn runner `bench/run_causal_relay19_depth_restoration.py`; C42 dùng lại cache của C41/C17/C11..., không có extractor riêng. Không được bịa "extractor 19 thiếu" như lỗi claim.

**Pair-level caveat, resume (đã biết).**

- `CLAIMS.md:641–645` và note 022:11–16 ghi pair-level `2^8`/`n=32` với Holm `≤0.02004` và H2 fail threshold; báo cáo JSON giữ item-level `n=64` (hoặc `n=16` cho H1/H2) và không có trường pair-level. T2 không tái tính độc lập pair-level; chỉ xác nhận tính nhất quán văn bản và việc disclosure không bị che.
- Resume `7/20` + `--resume-sig` đã ghi `CLAIMS.md:655`, note 022:50; runtime `1074.0`; không mâu thuẫn.

**Cache / artifacts local-only.**

```bash
nl -ba bench/run_causal_relay19_depth_restoration.py | sed -n '429,457p'
nl -ba bench/run_causal_relay18_2hop_and_samefamily.py | sed -n '472,491p'
ls -d /data/user/0/ai.antigem/files/usr/tmp/causal_relay_19_cache 2>&1
git log --all --oneline -- bench/causal_relay_18_artifacts bench/causal_relay_19_artifacts
```

Output/quan sát chính:

- Runner C42 assert `canonical_json_sha256(v2) == EXPECTED_SPLIT_SHA` và `canonical_json_sha256(oot) == EXPECTED_OOT_SHA` (dòng 436–439); sau đó load `CR18_NPZ`, `CR18_META`, `PREFIX_CACHE_NPZ`, `CR17_OOT_NPZ`, `QWEN_RECV_NPZ` (dòng 450–457) nhưng **không assert hash file cache**. Runner C41 tương tự chỉ assert split hash (dòng 474–475), load cache (dòng 486–491).
- `causal_relay_19_cache` **không tồn tại**; C42 dùng lại cache C41 `21:36:30 +07` (trước cả prereg C42 `2026-12-25T08:30:20+07` gần 11 giờ) và cache các nghiên cứu trước. `CLAIMS.md:639`/note 022 nêu `0 new HF downloads`; report không có `cr18_extract_meta`/hash cache; `git log --all -- bench/causal_relay_18_artifacts bench/causal_relay_19_artifacts` rỗng. C42 không có artifact directory/manifest trong repo; 20 checkpoint local-only; cache input C41/C17 không được pin hash trong report/runner C42.
- C42 không có gap timing pre-registration riêng kiểu C40 vì không chạy extraction mới; tuy nhiên nó **thừa hưởng** gap provenance của cache C41 (mtime trước prereg C41, không disclosure, không commit/hash-pin). Cần owner xác nhận/bổ sung manifest.

**Caveat/gap C42.** Không mismatch hash/schema/executed sig; resume + pair-level disclosure đã có; không có extractor 19 không phải lỗi; gap: artifacts/local cache, thiếu pin hash cache C41/C17/…, model/tokenizer pin thiếu, raw per-item/pair-level thiếu, environment 4 trường.

---

## 5. Ma trận khoảng trống provenance

Nhãn phân loại dùng đúng bốn nhãn yêu cầu: `đã khớp`, `disclosure đã biết`, `chưa kiểm được offline`, `thiếu bằng chứng cần owner bổ sung`.

| # | Hạng mục | Phân loại | Ảnh hưởng / nhận định | Bằng chứng hiện có (path/anchor/hash/lệnh) | Bằng chứng cần bổ sung để đóng |
|---|---|---|---|---|---|
| G1 | Raw hash report/figure ↔ `CLAIMS.md` ↔ report; strict JSON; seeds; hypotheses/failed_criteria; prereg commit tồn tại | `đã khớp` | Cốt lõi claim/report/figure/commit khớp; không mismatch hash/schema | §3.1, §4.0–§4.4; `sha256sum` outputs; strict JSON `finite=True`; `git cat-file -t` → `commit` | Không cần bổ sung cho phần này |
| G2 | Executed signature ↔ runner blob tại commit chạy | `đã khớp` | C39 `b605…`@`86c22ce`; C40 `1119…`@`aeb21c9`; C41 `a281…`@`f539426`; C42 `63fd…`@`059a5f4`/`--resume-sig` | §4.0D; payload recompute; report signatures; C42 runner `433`; manifest C39/C40 | Không cần bổ sung cho executed sig; xem G8–G10 cho HEAD-sig |
| G3 | C40 pre-registration timing deviation | `disclosure đã biết` | OOT cache/plain ceiling `20:59:25 +07` trước prereg `21:00:26 +07`/amendment `21:01:34`; C40 là registered analysis có preprocessing exposure, **không** fully blind confirmatory | `CLAIMS.md:614`; note 020:58; `C40_PROTOCOL_AUDIT_2026-12-24.md:14–17`; PREREG:19; manifest `pre_run_cache` (dòng 18–25); mtime local `20:59:25` khớp; artifact hash `9ae5…`/`56f7…` khớp | Giữ nguyên disclosure; không nâng C40 thành blind confirmatory; nếu muốn khôi phục tính confirmatory cần replication độc lập với protocol sequestered |
| G4 | C41 pair-level audit caveat | `disclosure đã biết` | `delta_sym` lặp theo cặp → item-level `n=64`/CI quá hẹp; pair `n=32` giữ mọi quyết định; report JSON vẫn item-level | `CLAIMS.md:627`; note 021:11–16; report `aggregates` không có pair-level; `bench/causal_relay_stats.py` + `bench/test_pair_level_stats.py` thêm ở `70081e2` | Giữ nguyên caveat; nếu muốn công khai số pair-level, thêm manifest/artifact pair-level (không sửa report lịch sử) hoặc ghi rõ nguồn tính toán; replication độc lập |
| G5 | C41 self-correction attribution C40; C39/C40/C41/C42 resume; C42 `--resume-sig` | `disclosure đã biết` | C41 sửa cách quy kết copy-head C40; C39 resume `8/25`, C40 0 restart, C41 resume `1/20`, C42 resume `7/20` + override; report runtime tương ứng | C40 audit:34; CLAIMS:595,614,633,655; note 019:36, 020:58, 021:55, 022:50; runner 19:433; local ckpt sig C42 `63fd…` | Giữ disclosure; không che/không xóa lịch sử |
| G6 | Split/corpus file availability & canonical hash | `đã khớp` | 3 file split/corpus được git track; canonical hash khớp runner/report/manifest | §4.0C: `relay_contextual_audit_v2` `9cf0…`; `relay_oot_paraphrase_v1` `f1d3…`; `relay_neutral_align_v1` `884a…`; `git ls-files` đủ 3 | Không cần bổ sung |
| G7 | C39/C40 map + seed artifacts hiện có, hash khớp manifest; artifact commit muộn | `đã khớp` (nội dung) / **lưu ý thời điểm commit** | C39 25/25, C40 20/20 checkpoint và map/meta khớp hash; nhưng tất cả chỉ vào git tại `8f646fb` ngày `2026-12-26` (message không liên quan), không phải commit result; hash hiện tại khớp manifest nhưng git không tự chứng minh bytes tại thời điểm chạy | `bench/causal_relay_16_artifacts/manifest.json`; `bench/causal_relay_17_artifacts/manifest.json`; §4.1–§4.2; `git show --stat 8f646fb`; `git log --format=... -- artifacts` | Owner có thể bổ sung attestation/log thời điểm sinh artifact hoặc ghi chú provenance về commit muộn; không sửa lịch sử git/artifact |
| G8 | Model/tokenizer revision & hash trong report/manifest C39–C42 | `thiếu bằng chứng cần owner bổ sung` | Report C39–C42 không có trường model/tokenizer/revision/hash; `environment` chỉ `{os,cpu,python,numpy}`; manifest C39/C40 cũng không có. Không thể bind trực tiếp report với checkpoint model cụ thể chỉ từ artifact C39–C42 | `grep` cho `model`/`tokenizer`/`revision` trong `bench/causal_relay_1{6,7,8,9}_report.json` = 0; manifest C39/C40 không có khóa model; report env 4 khóa; script C39–C42 không gọi `verify_pins()`/`EXPECTED_QWEN_SHAS`; `repro/baseline_v5_metrics.json:42–57` có revision Qwen/SmolLM2; `bench/run_causal_relay02.py:81–116` có pin Qwen | Thêm manifest model/tokenizer (repo id, revision, SHA-256 của `config.json`, `tokenizer.json`, `model.safetensors`, có thể `header.json`) cho từng study, kèm environment đầy đủ; không sửa report lịch sử mà bổ sung file manifest/provenance mới |
| G9 | Xác minh offline model/tokenizer thực sự được dùng | `chưa kiểm được offline` | Qwen cache local khớp expected pins C25 (`config 479d…`, tokenizer `c038…`, model `88c1…`), SmolLM2 `model.safetensors` local hash `8052…`, tokenizer `9ca9…`; nhưng SmolLM2 upstream unpinned `resolve/main` và không có hash assertion; cache presence + current hash không chứng minh model đã dùng lúc chạy C39–C42, vì report/manifest không lưu hash/revision | `/usr/tmp/qwen25_05b_safetensors_cache` + `sha256sum`; `/usr/tmp/smollm2_safetensors_cache/{model.safetensors,tokenizer.json}`; `bench/run_causal_relay02.py:81–116` (`EXPECTED_QWEN_SHAS`, `verify_pins`); `../jko-neuralese/python/full_30layer_latent_cot_benchmark.py:25–48` (`HF_BASE=.../resolve/main`, `ensure_cached` chỉ kiểm size >1024); `repro/baseline_v5_metrics.json:42–57` | Owner xác nhận revision/hash đã dùng và thêm pinned manifest + hash assertion vào runner tương lai; không suy đoán revision SmolLM2 từ baseline nếu log chạy không ghi |
| G10 | C39/C40/C41 HEAD `run_signature` chưa được ghi đầy đủ / C41 stale | `thiếu bằng chứng cần owner bổ sung` | C39 HEAD `c32011e295d85ff0` và C40 HEAD `73793c738c6967f0` không xuất hiện trong repo; C41 docs ghi `9ff…` là HEAD nhưng thực tế `34d873552b09cae9` sau `70081e2`; C42 HEAD `2ccb…` khớp runner và được nêu trong `CLAIMS.md` mục C41 (dòng 634), nhưng không nằm trong section C42 (`post_refactor_signature_mentioned_in_section=false`). Đây là lỗi tài liệu/bản đồ chữ ký, không phải lỗi report đã chạy | §4.0D; `python3` recompute; `grep` absence/presence; `CLAIMS.md:633,635`; note 021:55; `REPRO.md:163–165`; `PREREG_DRAFT_K4_BUDGET.md:23`; brief T1:31; diff `70081e2` runner 18 | Owner cập nhật REPRO/CLAIMS/notes/PREREG bằng bản đồ `executed sig ↔ commit ↔ HEAD sig` đầy đủ và nêu rõ `70081e2`; không sửa artifact lịch sử |
| G11 | Cache mtime C39 trước prereg, không có disclosure | `thiếu bằng chứng cần owner bổ sung` | mtime `16:25:53 +07` trước `86c22ce` (`16:30:06 +07`) ~4m13s; chưa thấy disclosure trong CLAIMS/note 019/manifest/REPRO. Chưa thể kết luận có exposure hay không vì cache map trung tính và mtime có thể do copy; cần owner xác nhận | §4.1; `stat`; `grep` không thấy disclosure; manifest `provenance_notes` dòng 144–168 không có timing | Owner cung cấp log/attestation thời điểm extract và xác nhận cache chỉ chứa map trung tính không outcome; nếu có preprocessing trước prereg, thêm disclosure tương tự C40 |
| G12 | Cache C41 mtime trước prereg, không có disclosure; meta chứa plain-text copy-head metric | `thiếu bằng chứng cần owner bổ sung` | mtime `21:36:30 +07` trước `4cce4d3` (`21:37:50 +07`) ~1m20s; meta có `qwen_plain_text_ctx_anc_copy_head_151936w`; chưa thấy disclosure. Cần owner xác nhận có preprocessing exposure không; nếu có, C41 (và C42 dùng lại cache) cần disclosure như C40 | §4.3; `stat` cache; `meta.json` keys + hash `0f99…`; `report.design.cr18_extract_meta` bằng meta; `grep` không thấy disclosure; `CLAIMS.md:633` chỉ nói resume/pair/shift | Owner cung cấp attestation/log extract + xác nhận thời điểm so với prereg; thêm disclosure nếu cần; không sửa report cũ, ghi rõ trong manifest/addendum |
| G13 | C41/C42 artifacts local-only, không commit, không manifest; C41/C42 cache input không hash-pin | `thiếu bằng chứng cần owner bổ sung` | C41 20 ckpt + cache local, C42 20 ckpt local; `bench/causal_relay_18_artifacts`/`19_artifacts` không tồn tại; `causal_relay_19_cache` không tồn tại; C41 cache npz `8963…`/meta `0f99…` chỉ local; runner C41/C42 chỉ assert split hash, không assert cache hash; report C42 không có `cr18_extract_meta`; C41 report có meta nội dung nhưng không hash file | §4.3–§4.4; `ls`/`find`/`git ls-files`/`git log --all`; runner lines 450–457 (C42), 486–491 (C41); local ckpt 20+20 sig `a281…`/`63fd…`; cache hashes T2 tự tính | Owner commit/publish hoặc tạo manifest hash cho C41/C42 ckpt + cache (npz/meta) và cache phụ thuộc; thêm assert hash cache cho runner tương lai; giữ local copy làm nguồn đối chiếu |
| G14 | Raw per-item/per-seed artifacts; pair-level numbers C41/C42 | `chưa kiểm được offline` | Checkpoint C39/C40/C41/C42 chỉ chứa metric tổng hợp theo arm-seed (C39 `eval`, C40 `v2`/`oot`, C41/C42 metric summaries); không có per-item dự đoán/logit/effects. Vì vậy T2 không thể tái tính item bootstrap/CI/pair-level; pair-level chỉ có trong docs/CLAIMS/notes. Báo cáo vẫn giữ item-level, không có pair-level fields | §4.1–§4.4; checkpoint keys; report top-level keys; `CLAIMS.md:627,641–645`; note 021:11–16, note 022:11–16; `bench/causal_relay_stats.py`, `bench/test_pair_level_stats.py` (thêm ở `70081e2`) | Owner bổ sung raw per-item/per-seed (hoặc artifact pair-level có hash) và manifest; nếu không, giữ tuyên bố pair-level là số tác giả tự báo cáo, chưa được T2 tái tính |
| G15 | Environment snapshot đầy đủ | `thiếu bằng chứng cần owner bổ sung` | Report chỉ ghi `{os: Android (13), cpu: aarch64, python: 3.14.10, numpy: 2.5.5}`; thiếu git commit/HEAD, command args, số thread BLAS, phiên bản package khác, model/tokenizer manifest, host/device | §4.0B; report `environment`; report keys; `C40_PROTOCOL_AUDIT` không thay thế snapshot | Owner thêm environment manifest/repro log đầy đủ cho các nghiên cứu mới; không sửa report cũ |
| G16 | T3 cross-reference | `đã khớp` (core T3) / gap T2 vẫn mở | T3 JSON strict-finite, schema `c39-c42-relay-provenance-audit/1.0`, `status=PASS_WITH_DISCLOSED_CAVEATS`, `hard_errors=0`; xác nhận hash report/figure, schema/seeds/hypotheses, executed signature, prereg commit, script và hiện diện caveat C40/C41/shift. **Không** bao phủ G8–G15 (T3 tự ghi 4 gap/claim C39–C40, 5 gap/claim C41–C42, gồm `runner_head_signature_not_recomputed` và `artifacts_dir_absent_under_root`); không phải external | §8; `docs/company/c39-c42-relay-provenance-audit-2026-12-26.json` SHA-256 `ebc0146c…5ed32d`; test 14/14 pass; `--verify-only` exit 0 | Giữ T2 gaps G8–G15 trong handoff/owner actions; không nâng external/Phase 0 |

**Diễn giải mức độ ảnh hưởng (không dùng để nâng claim):**

- **Cao đối với khả năng tái lập độc lập:** G8/G9 (model/tokenizer pin), G13 (C41/C42 artifacts/cache local-only), G14 (raw per-item/pair-level), G12 (C41 cache timing chưa disclosure).
- **Trung bình:** G11 (C39 cache timing), G10 (HEAD-signature map/stale docs), G15 (environment snapshot), G7 lưu ý commit muộn.
- **Đã được xử lý bằng disclosure:** G3 (C40 timing), G4 (C41 pair-level), G5 (resume/self-correction); cần giữ nguyên, không xóa/không làm nhẹ.

---

## 6. Đề xuất cho owner (`@song-nguyet`)

1. **Giữ nguyên phân loại bằng chứng:** C39–C42 tiếp tục là **internal author-run / self-reported**; external independent reproductions = 0, expert review = 0, security audit = 0; **Phase 0 chưa hoàn tất**. Không nâng claim, không đổi nhãn sang external/independently reproduced chỉ vì audit này.
2. **Không sửa `CLAIMS.md`, report JSON, figure, script, manifest hay artifact lịch sử của C39–C42** để "làm khớp" hoặc che caveat. Nếu cần chỉnh tài liệu, làm addendum/manifest/correction note riêng có ghi ngày, lý do, hash trước–sau; không viết lại lịch sử.
3. **Giữ nguyên các disclosure đã có:** C40 timing deviation (CLAIMS:614; note 020:58; `C40_PROTOCOL_AUDIT_2026-12-24.md:14–17`; PREREG:19), C41 pair-level caveat (CLAIMS:627; note 021:11–16), C41 self-correction attribution C40 (audit:34), resume C39/C41/C42 và C42 `--resume-sig` — giữ link và mức độ nghiêm trọng như hiện tại.
4. **Bổ sung disclosure/attestation cho C39/C41 cache timing (G11/G12):** xác nhận log/thời điểm extract so với prereg; nêu rõ cache chứa gì (C39 map trung tính; C41 meta có `qwen_plain_text_ctx_anc_copy_head_151936w`), có preprocessing exposure hay không. Nếu có, ghi disclosure tương tự C40 và nêu hệ quả cho C42 (dùng lại cache C41).
5. **Thêm manifest model/tokenizer + environment (G8/G9/G15):** cho từng study ghi repo id, revision, SHA-256 của `config.json`, `tokenizer.json`, `model.safetensors` (và `header.json` nếu dùng), git HEAD/commit của hub và sibling repo, command/env/thread; SmolLM2 cần pin revision/hash thay vì `resolve/main` không kiểm hash. Không suy đoán revision đã dùng nếu không có log.
6. **Công khai/commit hoặc manifest hóa artifacts C41/C42 (G13):** 20+20 checkpoint local, cache C41 `cr18_2hop_and_maps.npz` (`8963…`) + `meta.json` (`0f99…`) và các cache phụ thuộc; thêm hash-pin/assert cache trong runner tương lai. Không cần sửa report lịch sử; manifest mới + file gốc/khôi phục từ local là đủ để kiểm toán sau này.
7. **Cập nhật bản đồ chữ ký (G10):** sửa stale `HEAD` C41 (`9ff…` → thực tế `34d873552b09cae9` tại HEAD `012691c` sau `70081e2`), ghi C39 HEAD `c32011e295d85ff0` và C40 HEAD `73793c738c6967f0`; giữ executed sig của report (`b605…`, `1119…`, `a281…`, `63fd…`) và nêu rõ C42 dùng `--resume-sig` / `2ccb…` tại HEAD. Cập nhật `REPRO.md`, `CLAIMS.md`, notes, `PREREG` nếu owner đồng ý (T2 không tự sửa).
8. **Bổ sung raw per-item/per-seed hoặc artifact pair-level (G14):** nếu muốn pair-level C41/C42 có thể tái kiểm độc lập; nếu không, giữ tuyên bố pair-level là self-reported và không tuyên bố T2/T3 đã tái tính. Không sửa report JSON cũ để nhét pair-level.
9. **Ghi chú provenance commit muộn C39/C40 (G7):** minh bạch rằng artifacts vào git tại `8f646fb` (`2026-12-26`) trong commit không cùng chủ đề; manifest + hash hiện tại khớp, nhưng cần nêu rõ giới hạn git về thời điểm chạy.
10. **Không mở lại T3/T4/T5 ngoài phạm vi:** T2 chỉ đề xuất; việc tạo manifest/addendum/commit do owner và các task T3–T5 quyết định theo kế hoạch đã duyệt.

---

## 7. Giới hạn của báo cáo và lệnh tái kiểm

### 7.1. Giới hạn

- Đây là **kiểm toán thủ công, chỉ đọc, offline**; không tái chạy C39–C42, không chạy model/GPU/train/mạng, không tạo cache.
- **Không tái tính** item-level bootstrap/CI, pair-level sign-flip/Holm hay bootstrap từ raw per-item (raw per-item không có). Pair-level C41/C42 chỉ được đối chiếu văn bản (CLAIMS/notes) và không được xác nhận bằng tính toán độc lập.
- **Không xác minh** model/tokenizer bằng hash tại thời điểm chạy; chỉ kiểm cache local hiện tại và pin có sẵn trong code C25; C39–C42 report/manifest không lưu pin model.
- **Không xác minh** provenance mtime cache C39/C41 bằng log server; mtime file không chống giả mạo/copy.
- **Tại snapshot T2 `03:12:30Z`:** không chạy test T3, không đọc/đánh giá script T3; T3 JSON chưa tồn tại. Sau snapshot, T3 hoàn tất và được cross-reference ở §8 (test 14/14, JSON strict-finite, `--verify-only` OK); T2 không thay thế bằng T3, và các gap thủ công G8–G15 vẫn là kết luận T2.
- **Không phải** external reproduction, expert review hay security audit; mọi kết luận giữ nguyên evidence class `internal_self_reported`.
- Snapshot T2 giới hạn tại `2026-12-26T03:12:30Z`; cross-reference T3 dùng snapshot `2026-12-26T07:55:20Z` (§8). Workstream song song (C48/C49) có thể thay đổi worktree sau snapshot; T2 chỉ khẳng định theo dữ liệu đã đọc tại các snapshot đã ghi.

### 7.2. Lệnh tái kiểm nhanh (read-only)

```bash
# 1) Snapshot & worktree
date -u +%Y-%m-%dT%H:%M:%SZ
git rev-parse HEAD
git status --porcelain --untracked-files=all

# 2) Hash claim/report/figure
sha256sum CLAIMS.md bench/causal_relay_1{6,7,8,9}_report.json \
          assets/causal_relay_16_qs_midlayers.png assets/causal_relay_17_oot_and_copyhead.png \
          assets/causal_relay_18_2hop_and_samefamily.png assets/causal_relay_19_depth_restoration.png

# 3) Commit tồn tại & thời gian
for c in 86c22ce d761a9d 7c74132 aeb21c9 9ad105a \
         4cce4d3 f539426 8ce1255 059a5f4 6c89937 \
         db35c7d 70081e2 8f646fb 012691c; do
  printf '%s ' "$c"; git cat-file -t "$c"
  git show -s --format='%aI %s' "$c"
done

# 4) Strict JSON/schema/hypotheses: dùng snippet đầy đủ §4.0B
# 5) Split canonical hash: dùng snippet đầy đủ §4.0C
# 6) Chữ ký: dùng snippet đầy đủ §4.0D

# 7) Artifact C39/C40 & timing cache
python3 -B - <<'PY'
import json, hashlib, pathlib
for n in (16, 17):
    base = pathlib.Path(f'bench/causal_relay_{n}_artifacts')
    m = json.loads((base/'manifest.json').read_text())
    ok = sum(
        hashlib.sha256((base/a['file']).read_bytes()).hexdigest() == a['sha256']
        for a in m['seed_artifacts']
    )
    print(n, 'seed_match=', ok, '/', len(m['seed_artifacts']))
    for k, v in m.get('map_artifacts', {}).items():
        print(n, k, hashlib.sha256((base/k).read_bytes()).hexdigest() == v)
PY
stat -c '%n | %s | %y' \
  /data/user/0/ai.antigem/files/usr/tmp/causal_relay_16_cache/meta.json \
  /data/user/0/ai.antigem/files/usr/tmp/causal_relay_17_cache/meta.json \
  /data/user/0/ai.antigem/files/usr/tmp/causal_relay_18_cache/cr18_2hop_and_maps.npz \
  /data/user/0/ai.antigem/files/usr/tmp/causal_relay_18_cache/meta.json

# 8) C41/C42 local checkpoints & artifacts local-only
python3 -B - <<'PY'
import glob, json, os
for d in ('causal_relay_18_ckpt', 'causal_relay_19_ckpt'):
    fs = sorted(glob.glob(f'/data/user/0/ai.antigem/files/usr/tmp/{d}/*.json'))
    print(d, len(fs), sorted({json.load(open(f))['run_signature'] for f in fs}))
for p in ('bench/causal_relay_18_artifacts', 'bench/causal_relay_19_artifacts'):
    print(p, os.path.exists(p))
print('causal_relay_19_cache exists=', os.path.exists('/data/user/0/ai.antigem/files/usr/tmp/causal_relay_19_cache'))
PY

# 9) Model cache hash (chỉ đối chiếu local, không chứng minh model lúc chạy)
sha256sum /data/user/0/ai.antigem/files/usr/tmp/qwen25_05b_safetensors_cache/{config.json,tokenizer.json,model.safetensors} \
          /data/user/0/ai.antigem/files/usr/tmp/smollm2_safetensors_cache/{model.safetensors,tokenizer.json}
```

Kết quả đã chạy tại snapshot: seed match C39 `25/25`, C40 `20/20`; cả map C39/C40 khớp manifest; `causal_relay_18_ckpt` 20 sig `{a2818780d083c461}`, `causal_relay_19_ckpt` 20 sig `{63fd306b036de603}`; `bench/causal_relay_18_artifacts`/`19_artifacts` đều `False`; `causal_relay_19_cache exists=False`; model cache hash Qwen khớp `EXPECTED_QWEN_SHAS` C25, SmolLM2 model `8052…`/tokenizer `9ca9…` không có expected hash trong repo.

---

## 8. T3 cross-reference — COMPLETED (JSON T3 tại snapshot `2026-12-26T07:55:20Z`)

- **Bối cảnh lịch sử:** tại snapshot T2 `03:12:30Z`, JSON T3 chưa tồn tại (xem §1.3). Sau snapshot, T3 hoàn tất; mục này đối chiếu T2 với output T3 thực tế và không xóa lịch sử snapshot T2. T3 là **công cụ offline nội bộ**, không phải external reproduction/expert review/security audit.

### 8.1. Artifact T3 và lệnh đã chạy

| File T3 | Kích thước / dòng | SHA-256 | Ghi chú |
|---|---|---|---|
| `bench/audit_c39_c42_provenance.py` | 79.244 B / 1.843 dòng | `e056649ba69849f888e7b2f28ce788c38ca28778c0a06da497b380eb82ecb853` | Script offline stdlib, chỉ đọc input; ghi `--out` atomic sau validate |
| `bench/test_audit_c39_c42_provenance.py` | 26.612 B / 567 dòng | `35ad08c4787f251d5b0b825f54f72432a829f4ad6b91f562364d976e60722ab8` | 14 test fixture + mutation |
| `docs/company/c39-c42-relay-provenance-audit-2026-12-26.json` | 54.057 B / 1.091 dòng | `ebc0146c2ca80c90a368a9d88fe148c7b2808b76625abd139b6c9366385ed32d` | Output strict-finite, schema `c39-c42-relay-provenance-audit/1.0`, kind `internal_audit_not_claim` |

Lệnh chạy (read-only trừ `--out`) và kết quả:

```bash
python3 -B bench/test_audit_c39_c42_provenance.py -v
# exit 0; Ran 14 tests in 3.392s; OK

python3 -B bench/audit_c39_c42_provenance.py \
  --root . --out docs/company/c39-c42-relay-provenance-audit-2026-12-26.json
# exit 0; AUDIT status=PASS_WITH_DISCLOSED_CAVEATS claims=4 hard_errors=0 out=...

python3 -B bench/audit_c39_c42_provenance.py --root . --verify-only \
  docs/company/c39-c42-relay-provenance-audit-2026-12-26.json
# exit 0; OK: ... schema=c39-c42-relay-provenance-audit/1.0 status=PASS_WITH_DISCLOSED_CAVEATS claims=4 hard_errors=0

python3 - <<'PY'  # strict-finite parse lại JSON độc lập
import json
d = json.load(open('docs/company/c39-c42-relay-provenance-audit-2026-12-26.json'),
              parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
print(d['generated_at_utc'], d['runtime_seconds'], d['repo']['head'])
PY
# 2026-12-26T07:55:20Z 0.426114 17b8653d5204ea273a26f12d0434ca0e7a70a164
```

- **Snapshot trong JSON T3:** `generated_at_utc=2026-12-26T07:55:20Z`, `runtime_seconds=0.426114` (< 10 giây); `repo.head=17b8653d5204ea273a26f12d0434ca0e7a70a164` (`main`); `repo.status_short` có đúng 5 file audit untracked lúc sinh JSON (`brief`, script, test, JSON, báo cáo T2); `script.sha256` khớp file script `e056649b…`; 17 input được ghi size/SHA-256/mtime, gồm `CLAIMS.md` (`7d4d9e738d93ffa7cf4424947554cd77585e70a5787c86d2cb0fd05abe2e9168`, 195.510 B, mtime `2026-12-26T03:53:41.699420Z`), 4 report, 4 figure, 7 script/extract và `C40_PROTOCOL_AUDIT_2026-12-24.md` (`bc370466…`).
- **Strict-finite:** parse lại với `parse_constant` từ chối `NaN`/`Infinity`/`-Infinity` thành công; `serialize_audit()` cũng validate bản parse-back trước khi ghi atomic.

### 8.2. Kết quả T3 theo claim và đối chiếu T2

| Claim | T3 status / verification_state | Hard errors | T3 caveats detected (line trong JSON) | T3 gaps (id) | Đối chiếu T2 |
|---|---|---|---|---|---|
| C39 | `PASS` / `verified_match` | 0 | Không có caveat nào trong section C39 | `model_tokenizer_revision_manifest_absent`, `raw_per_item_artifacts_not_found_locally`, `environment_snapshot_limited`, `runner_head_signature_not_recomputed` | Khớp T2: report/figure hash, study_id `CAUSAL-RELAY-16`, executed sig `b6056ffc7733aad0`, seeds `19101..19105`, prereg `86c22ce`, 2 script tồn tại, H1/H2/H4 true, H3 false; gaps T2 G8/G9/G11/G14/G15 vẫn mở |
| C40 | `PASS_WITH_DISCLOSED_CAVEATS` / `verified_match` | 0 | `c40_timing_deviation=true`, anchor line 615, `protocol_audit_path=C40_PROTOCOL_AUDIT_2026-12-24.md`, `protocol_audit_exists=true` | như C39 (4 gap) | Khớp T2: hash/study_id/sig `1119174095fcec31`/seeds `20101..20105`/preregs `7c74132`,`aeb21c9`/2 script/H1–H4 đều true; disclosure C40 timing được phân loại caveat, không phải hard error; gaps T2 G8/G9/G14/G15 vẫn mở |
| C41 | `PASS_WITH_DISCLOSED_CAVEATS` / `verified_match` | 0 | `c41_pair_level_audit=true` (line 628); `c41_c42_path_only_signature_shift=true`, anchors lines 634/636, `documented_post_refactor_signature=9ff778cf9862a82d`, `post_refactor_signature_recomputed=false` | như C39 + `artifacts_dir_absent_under_root` (5 gap) | Khớp T2 phần core: hash/study_id/sig `a2818780d083c461`/seeds `21101..21105`/preregs `4cce4d3`,`f539426`/2 script/H1,H2,H4 true, H3 false; pair-level caveat + shift mention detected. **Không** phát hiện stale HEAD-sig docs (T2 G10) vì T3 không tính lại HEAD sig; T3 ghi gap `runner_head_signature_not_recomputed`. Gaps T2 G8/G9/G10/G12/G13/G14/G15 vẫn mở |
| C42 | `PASS_WITH_DISCLOSED_CAVEATS` / `verified_match` | 0 | `c41_c42_path_only_signature_shift=true`, anchors lines 640/658, `documented_post_refactor_signature=2ccbea9e308abb7c`, `post_refactor_signature_recomputed=false` | như C41 (5 gap) | Khớp T2: hash/study_id/sig `63fd306b036de603`/seeds `22101..22105`/preregs `059a5f4`,`db35c7d`/1 script/H1,H3,H4 true, H2 false; shift mention detected; T2 G8/G9/G12/G13/G14/G15 vẫn mở |

- **Summary T3:** `n_claims=4`, `hard_error_count=0`, `hard_error_claims=[]`, `all_hashes_match=true`, `all_figures_match=true`, `all_commits_exist=true`, `all_scripts_exist=true`, `all_hypotheses_consistent=true`, `disclosed_caveats={c40_timing_deviation:true, c41_pair_level_audit:true, c41_c42_path_only_signature_shift:true}`, `gap_claims=["C39","C40","C41","C42"]`, `status="PASS_WITH_DISCLOSED_CAVEATS"`.
- **Đối chiếu hash:** toàn bộ hash report/figure/script trong T3 JSON và 17 input hash khớp bảng §3.1/§3.2 của T2 (report/figure/script hiện tại); không có mismatch mới giữa T2 và T3.
- **Đối chiếu hypotheses:** T3 `hypotheses_summary` cho C39 `n_supported=3` (H3 false), C40 `n_supported=4`, C41 `n_supported=3` (H3 false), C42 `n_supported=3` (H2 false) — khớp T2 §4.

### 8.3. Khác biệt phạm vi T2–T3 và cách đọc trạng thái T3

1. **`PASS_WITH_DISCLOSED_CAVEATS` của T3 là trạng thái scoped**, không phải kết luận "provenance hoàn hảo" hay "không còn gap". `status_note` trong JSON T3 ghi rõ status chỉ bao phủ các kiểm tra tự động trong JSON (claimed report/figure hashes, strict-finite/schema/seeds/hypotheses, cited script + prereg commit, hiện diện disclosure đã biết); các gap được ghi riêng trong `gaps` và **không** bị status xóa.
2. **T3 chỉ liệt kê gap lập trình được (subset):** 4 gap cho C39/C40 và 5 gap cho C41/C42 (thêm `artifacts_dir_absent_under_root`). T3 **không** thay thế ma trận thủ công G1–G16 của T2 §5; cụ thể T3 không kiểm:
   - stale tài liệu HEAD-signature C41 sau `70081e2` (G10);
   - mtime cache C39 `16:25:53 +07` trước prereg `16:30:06 +07` và cache C41 `21:36:30 +07` trước prereg `21:37:50 +07`, kể cả meta C41 có `qwen_plain_text_ctx_anc_copy_head_151936w` (G11/G12);
   - chi tiết C41/C42 checkpoint/cache chỉ local ngoài repo, cache C41 `cr18_2hop_and_maps.npz`/`meta.json` không hash-pin trong runner/report (G13; T3 chỉ ghi `artifacts_dir_absent_under_root` dưới root);
   - artifact C39/C40 commit muộn `8f646fb`, raw per-item/pair-level C41/C42, model/tokenizer pin đầy đủ, environment đầy đủ (G7/G8/G9/G14/G15 ngoài phần T3 ghi).
3. **HEAD-signature caveat trong T3:** T3 ghi `documented_post_refactor_signature` **như văn bản trong `CLAIMS.md`** (`9ff778cf9862a82d` cho C41, `2ccbea9e308abb7c` cho C42) với `post_refactor_signature_recomputed=false` và gap `runner_head_signature_not_recomputed`. T3 **không** gọi đó là chữ ký HEAD đã xác minh. T2 đã tự tính lại (§4.3, G10): HEAD thực tế của C41 sau `70081e2` là `34d873552b09cae9`, nên tài liệu `9ff…` là stale; C42 `2ccb…` khớp. Phát hiện G10 của T2 vẫn mở và không bị T3 `PASS` phủ định.
4. **Chênh snapshot:** T3 dùng snapshot mới hơn T2 (`CLAIMS.md` `7d4d9e…` vs `4f7921…`; HEAD `17b8653` vs `012691c`). Bốn section C39–C42 giống hệt từng byte, chỉ dịch +1 dòng; T2 giữ số dòng snapshot cũ, T3 JSON ghi số dòng hiện tại (C39 585, C40 600, C41 619, C42 638).
5. **Không có mâu thuẫn T2–T3:** T3 không tìm thấy hard error mới; T2 không tuyên bố có hard hash/schema mismatch. T2 công bố thêm 1 lệch tài liệu phụ (C41 HEAD-sig) và các gap provenance ngoài phạm vi tự động của T3, tất cả vẫn được giữ trong §5/§6/§8 này.

### 8.4. Kết luận cross-reference

- T3 xác nhận bằng công cụ offline riêng (nội bộ, author-run) các kết luận core của T2: hash report/figure/input, strict-finite, schema/study_id/evidence_class, seeds, hypotheses/failed_criteria, executed `run_signature`, prereg commit tồn tại, script tồn tại, và phân loại 3 disclosure đã biết là caveat (không hard error).
- T2 giữ nguyên các phát hiện thủ công ngoài phạm vi T3: C41 stale HEAD-sig docs (G10), cache timing C39/C41 chưa disclosure (G11/G12), C41/C42 artifacts local-only/cache hash-pin (G13), C39/C40 artifact commit muộn (G7), model/tokenizer pin + environment + raw per-item/pair-level (G8/G9/G14/G15).
- **Không thay đổi external:** External independent reproductions = **0**, expert review = **0**, security audit = **0**; **Phase 0 chưa hoàn tất**. T3 và T2 đều là audit nội bộ, không nâng C39–C42 thành external/independently reproduced.

### 8.5. Lệnh tái kiểm T3 (read-only, tái tạo JSON tại đường dẫn tạm nếu cần)

```bash
python3 -B bench/test_audit_c39_c42_provenance.py -v
python3 -B bench/audit_c39_c42_provenance.py --root . \
  --out /data/user/0/ai.antigem/files/usr/tmp/opencode/c39-c42-audit-recheck.json
python3 -B bench/audit_c39_c42_provenance.py --root . --verify-only \
  docs/company/c39-c42-relay-provenance-audit-2026-12-26.json
```

> Lưu ý: chạy `--out` vào đường dẫn tạm (không ghi đè JSON đã công bố) vì `generated_at_utc`/`runtime_seconds`/`repo.status_short` thay đổi mỗi lần chạy và sẽ làm đổi SHA-256 file JSON. Các trường tính toán theo claim/input phải giống JSON đã công bố; chỉ các trường volatile khác.

---

## 9. Xác nhận external, phạm vi và không nâng claim

- **External independent reproductions: 0.** **Expert review: 0.** **Security audit: 0.** **Phase 0: chưa hoàn tất.** Không có hoạt động nào trong báo cáo này làm thay đổi các con số đó.
- Báo cáo này là **audit nội bộ, author-run/self-reported**, không phải external replication, không phải expert review, không phải security audit.
- Không có claim mới, không có headline mới, không có thay đổi `evidence_class` của C39–C42; C39–C42 vẫn là `internal_self_reported`.
- Không sửa bất kỳ file nào ngoài việc tạo mới/cập nhật đúng file báo cáo này; không commit/push; không chạy model/GPU/network/train; không sửa T3 (script/test/JSON T3 do Engineer hoàn tất riêng; T2 chỉ đọc và ghi cross-reference §8, không sửa T3).
- T3 `PASS_WITH_DISCLOSED_CAVEATS` được ghi nhận đúng scope tại §8; không được dùng để tuyên bố provenance hoàn hảo, xóa các gap G8–G15, hoặc thay đổi external counts/Phase 0.
- Các phát hiện **disclosure đã biết** (C40 timing, C41 pair-level, C41/C42 resume & path-only shift, C41 self-correction) được ghi nhận trung thực, không bị gắn nhầm thành hard mismatch.
- Các phát hiện **gap/lệch tài liệu** (C41 HEAD-sig stale; C39/C41 cache mtime trước prereg chưa disclosure; C39/C40/C41 HEAD-sig chưa đủ; model/tokenizer pin; C41/C42 artifacts local-only; raw per-item/pair-level; environment) được nêu rõ kèm bằng chứng và kiến nghị owner bổ sung; **không có cáo buộc gian lận hoặc suy đoán che giấu** khi chưa có bằng chứng trực tiếp.
