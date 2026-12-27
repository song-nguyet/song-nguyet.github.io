# Follow-up — Hết stale `HEAD`, ghim C39–C47 và cổng chống trôi tài liệu chữ ký (2026-12-27)

- **Ngày:** 2026-12-27 (UTC)
- **Bản chất:** **chỉ sửa tài liệu provenance nội bộ + thêm kiểm tra tĩnh offline**; **KHÔNG** phải claim mới, **KHÔNG** phải external reproduction, không chạy lại thí nghiệm, không đổi bất kỳ số liệu/kết luận/artifact nào.
- **Trạng thái bằng chứng:** external independent reproductions = **0**, expert review = **0**, security audit = **0**; **Phase 0 chưa hoàn tất**; C39–C47 vẫn **`internal_self_reported`**; Baseline 2026 `v5.0.0` giữ nguyên.
- **Bối cảnh:** người dùng chấm đợt sửa bản đồ chữ ký C39–C42 (2026-12-26) **1/5** và duyệt trọn gói follow-up (`ok all` → `go`): sửa nốt câu stale `HEAD` ở `ROADMAP.md`/`RESEARCH_PROGRAM_2027.md`, ghim C43–C47 trong `REPRO.md`, thêm cổng kiểm tra tự động + test/CI, làm rõ phạm vi G10 so với các gap còn lại, và viết đề xuất giảm nghi thức sửa tài liệu.
- **Snapshot repo khi kiểm tra:** `570d07f69e9afe0d70865e01cc87cd4398edaca3` (`main`, khớp `origin/main` lúc bắt đầu; các runner C39–C47 và report không đổi từ `d8d6253`).

## 1. Thay đổi trong repo

| File | Thay đổi | Vì sao |
|---|---|---|
| `ROADMAP.md:225` | C42: `post-`db35c7d` `HEAD` yields `2ccbea9e308abb7c`` → `post-`db35c7d` audit HEAD `d8d6253` yields `2ccbea9e308abb7c` … runner SHA-256 `2c9993bdddb862377604982fb7842b8aae106772d40c1ba746fa3a501895cabb`` | Bỏ câu `HEAD` trống ngày, ghim audit HEAD + runner SHA như `REPRO.md` |
| `RESEARCH_PROGRAM_2027.md:79` | Cùng sửa câu C42 như `ROADMAP.md:225` | Nhất quán toàn repo, không còn bare `HEAD` cho C39–C47 |
| `REPRO.md:168` (C43) | Bỏ `shifted `HEAD` `compute_run_signature()``; ghi rõ post-training fix + chart polish cho **current runner signature** `25376c458a924d32` và runner SHA-256 `52801c45ca90649a07c37ea6a1281610ed12c131c06cd87323fb300af001cca3`; giữ executed/report `2dc69e0a3e552eb8` (`f59c6cf`) và `f6ae738958d3accd` (`540d07a`, superseded) | C43 trước đây vẫn dùng chữ `HEAD` |
| `REPRO.md:169–172` (C44–C47) | Thay `matches `HEAD`` bằng executed/report signature + current runner signature + runner SHA-256 | Ghim C43–C47 theo đúng yêu cầu; C48/C49 (dòng 173–174) giữ nguyên |
| `bench/verify_signature_docs.py` | Cổng tĩnh stdlib-only: tự tái tính `compute_run_signature()` + runner SHA-256 cho C39–C47 bằng AST (không import/chạy runner), đối chiếu report `run_signature`, bullet `REPRO.md`, dòng C42 trong `ROADMAP.md`/`RESEARCH_PROGRAM_2027.md`; fail nếu drift hoặc còn bare `HEAD` | Chống trôi tài liệu chữ ký tự động trong CI; CLI in rõ external=0/0/0, Phase 0 chưa hoàn tất |
| `bench/test_verify_signature_docs.py` | 14 test: fixture synthetic, từ chối formula/field chưa hỗ trợ, bắt thiếu SHA/report mismatch/runner đổi/stale `HEAD`, CLI trên repo thật | Kiểm chính cổng mới |
| `.github/workflows/evidence.yml` | Thêm trigger `REPRO.md`, `ROADMAP.md`, `RESEARCH_PROGRAM_2027.md` (push + PR) và 2 bước chạy `verify_signature_docs.py --root .` + `test_verify_signature_docs.py -v` (giữ các action SHA pin sẵn có) | CI bắt drift khi tài liệu/runner đổi |

Không sửa: `CLAIMS.md`, bất kỳ report JSON/figure/runner/extractor/cache nào, `bench/audit_c39_c42_provenance.py` + test + JSON/MD audit cũ, các brief/QA/handoff cũ (giữ làm snapshot lịch sử), bullet C48/C49 trong `REPRO.md`, `bench/PREREG_DRAFT_K4_BUDGET.md`, `notes/*`, `SKILL.md`, hay file dirty/untracked của workstream khác/sibling repo.

## 2. Chữ ký C39–C47 đã tái tính và ghim (tĩnh, không chạy runner)

| Claim | Study ID | Executed/report `run_signature` | Current runner signature | Runner SHA-256 |
|---|---|---|---|---|
| C39 | `CAUSAL-RELAY-16` | `b6056ffc7733aad0` | `c32011e295d85ff0` | `b67d7165cbc8a7b7c403b3082c51772eca4d70f80c22d3f3da4da62742b98878` |
| C40 | `CAUSAL-RELAY-17` | `1119174095fcec31` | `73793c738c6967f0` | `b5635471d5d1c482ce780793ca17b07d8152845544c2fc180fbba6f48ebbc6dc` |
| C41 | `CAUSAL-RELAY-18` | `a2818780d083c461` | `34d873552b09cae9` | `e96c5e82bb87693c6e38140c4259a276e125e503000c2fad78c114dd310557ae` |
| C42 | `CAUSAL-RELAY-19` | `63fd306b036de603` | `2ccbea9e308abb7c` | `2c9993bdddb862377604982fb7842b8aae106772d40c1ba746fa3a501895cabb` |
| C43 | `CAUSAL-RELAY-20` | `2dc69e0a3e552eb8` (superseded `f6ae738958d3accd`) | `25376c458a924d32` | `52801c45ca90649a07c37ea6a1281610ed12c131c06cd87323fb300af001cca3` |
| C44 | `CAUSAL-RELAY-21` | `d2004253ad8908f2` | `d2004253ad8908f2` | `d1ae8dbf22601e19f4b2332bffd19b9ccddf8d6134361d521c4f33b5c96c2081` |
| C45 | `CAUSAL-RELAY-22` | `7439b2d7fa05614b` | `7439b2d7fa05614b` | `23bd8ac262510ee4c07ecba4960f7b5eaa816a4c87318dae3c3f3b31b4ee634f` |
| C46 | `CAUSAL-RELAY-23` | `5601ce574a3060e4` | `5601ce574a3060e4` | `bb27911dfb90931e576e859a64b2cd101f5d4b59763b3e5874e91f1d55dfde7b` |
| C47 | `CAUSAL-RELAY-24` | `1d259d7901d69053` | `1d259d7901d69053` | `d2ba254b6c544db3dc8f28578e840c6293fad99ecb4fa3cbcb54d1ccb58a1aa4` |

- Mọi giá trị trong bảng khớp `run_signature` của `bench/causal_relay_{16..24}_report.json` và output `verify_signature_docs.py --root .`.
- C42 ghi `audit HEAD d8d6253` (không phải HEAD hiện tại); C39–C42 giữ nguyên mốc `d8d6253`/runner SHA đã ghim từ đợt 2026-12-26.

## 3. Làm rõ G10 và các gap provenance còn lại

- Trong ma trận gap T2 (`docs/company/c39-c42-relay-provenance-audit-2026-12-26.md`, dòng 534), **G10** là lỗi bản đồ tài liệu chữ ký C39–C42 (C39/C40/C41 chưa được ghi đủ, C41 ghi stale `9ff…`; C42 đã đúng); đây là lỗi tài liệu, **không phải lỗi report đã chạy**.
- Câu "đóng G10" (2026-12-26) và đợt này chỉ có nghĩa **phần lệch/stale trong phạm vi tài liệu đã được sửa**: ghi bản đồ chữ ký C39–C42 trong 6 tài liệu, thay nốt câu stale ở `ROADMAP.md:225`/`RESEARCH_PROGRAM_2027.md:79`, ghim C43–C47 trong `REPRO.md`, và thêm cổng tự động chống trôi.
- **Không** tạo bằng chứng provenance mới và **không** đóng thêm gap nào trong ma trận T2 G1–G16; trạng thái T2 giữ nguyên: các mục cần owner/không kiểm được offline vẫn mở — G7 (commit artifact C39/C40 muộn), G8 (model/tokenizer revision+hash trong report), G9 (xác minh offline model/tokenizer thực dùng), G11/G12 (cache mtime trước prereg chưa disclosure), G13 (artifact C41/C42 local-only, cache không hash-pin), G14 (raw per-item/pair-level artifacts), G15 (environment snapshot); G3–G5 là disclosure đã biết; G1/G2/G6/G16 core chỉ phản ánh các kiểm tra tương ứng, không thay đổi.
- Snapshot audit T3 đã commit (`docs/company/c39-c42-relay-provenance-audit-2026-12-26.json`, SHA-256 `ebc0146c2ca80c90a368a9d88fe148c7b2808b76625abd139b6c9366385ed32d`) giữ nguyên và vẫn ghi gap **`runner_head_signature_not_recomputed`** (`post_refactor_signature_recomputed=false` cho C41/C42) — nợ kỹ thuật của audit cũ **không bị xóa hay nâng cấp** bởi đợt này. `bench/verify_signature_docs.py` là lớp kiểm tra tài liệu riêng cho C39–C47, không thay thế audit T3 và không ghi đè JSON.
- C39–C47 vẫn `internal_self_reported`; external 0/0/0; Phase 0 chưa hoàn tất.

## 4. Kiểm tra local (offline, stdlib-only)

- `python3 -B bench/verify_signature_docs.py --root .` → `PASS (9 runner signatures recomputed, 9 report pins and doc pins checked, 0 errors)`; in rõ internal static only, external 0/0/0, Phase 0 incomplete.
- `python3 -B bench/test_verify_signature_docs.py -v` → 14/14 OK.
- `python3 -B bench/verify_evidence.py --root .` → `PASS (0 errors, 21 warnings)` (toàn bộ `[external-skip]`).
- `python3 -B bench/test_verify_evidence.py` → 15/15 OK.
- `python3 -B bench/test_audit_c39_c42_provenance.py -v` → 14/14 OK.
- Full audit ra file tạm ngoài repo → exit 0, `PASS_WITH_DISCLOSED_CAVEATS`, `claims=4`, `hard_errors=0`; `--verify-only` JSON committed → exit 0.
- `git diff --check` sạch; mọi report/figure/runner/extractor/audit/snapshot protected và file sibling dirty không đổi; không chạy model/GPU/training/mạng, không ghi cache, không chạy lại thí nghiệm.

## 5. Giới hạn & rủi ro

- Bộ tái tính tĩnh chỉ chấp nhận đúng công thức `hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()[:16]`, payload dạng literal + hằng top-level/import nội bộ, và `file_sha256(Path(__file__))`; runner đổi cấu trúc sẽ fail rõ ràng để owner cập nhật lại pin/tài liệu, không tự đoán.
- C48/C49 ngoài phạm vi (workstream khác đang quản lý, vẫn còn câu `HEAD` trong `REPRO.md:173–174` theo thiết kế); `CLAIMS.md` có thể trôi tiếp do các workstream đó.
- Cổng mới chỉ là kiểm tra nhất quán tĩnh nội bộ, không tăng external evidence và không thay thế kiểm toán provenance đầy đủ.
