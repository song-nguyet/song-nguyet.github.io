# Brief — Kiểm toán provenance C39–C42 (`CAUSAL-RELAY-16..19`)

- **Ngày:** 2026-12-26
- **Người viết:** Lan (PM)
- **Trạng thái:** Brief phạm vi T1 cho kế hoạch `evolution/pending/current.md` (bản 2026-12-26, "Kiểm toán provenance C39–C42") đã được người dùng duyệt ngày 2026-12-26 (`ok all`).
- **Loại bằng chứng:** **kiểm toán nội bộ, chỉ đọc, author-run/self-reported** — **KHÔNG** phải tái lập độc lập bên ngoài, không phải claim mới, không phải review chuyên gia hay security audit. External independent reproductions = **0**, expert review = **0**, security audit = **0**; **Phase 0 chưa hoàn tất**.

## 1. Mục tiêu

Xác minh offline, chỉ đọc và có bằng chứng tái chạy được cho bốn nghiên cứu relay C39–C42 (`CAUSAL-RELAY-16..19`): entry `CLAIMS.md` ↔ văn bản claim ↔ report JSON ↔ figure ↔ script/extract ↔ commit prereg/`run_signature` ↔ seeds/design ↔ hypothesis/failed_criteria khớp tới đâu; khoảng trống provenance nào còn lại (model/tokenizer revision, input manifest, environment snapshot, raw per-seed/per-item); các disclosure đã biết có được ghi trung thực, không bị che không.

Kết quả phải trung thực: mỗi claim kết luận **khớp / lệch / chưa kiểm được** kèm đường dẫn + anchor/hash/lệnh; không tự sửa artifact, `CLAIMS.md` hay nâng claim/external.

## 2. Sự thật đã kiểm tại thời điểm viết brief (2026-12-26, đọc trực tiếp)

- **Hub:** HEAD `012691cb8b35309c84784c074395b493914f933f` (`main`, 2026-12-26T09:00:11+07, prereg C47/`CAUSAL-RELAY-24`); `git status --porcelain --untracked-files=all` **rỗng** (worktree sạch); `ALL_REPO_RESEARCH_READINESS_AUDIT_2026-12-25.md` đã được track (tại lúc lập kế hoạch còn untracked).
- **Workstream song song (không thuộc phạm vi, không đụng):** C46 (`b3d047f`, `29be578`) và C47 (`012691c`) đang active trên hub; `universal-cognitive-bus` HEAD `9e38c37` có `README.md` dirty; `jko-neuralese` HEAD `83b9416` có untracked `python/check_pythia70m_parity.py`, `python/gpt_neox_streaming.py`.
- **Neo trong `CLAIMS.md`:** bảng tổng hợp dòng 63–66; mục chi tiết `## C39`–`## C42` dòng 584–657.

| Claim | Study ID trong report | `run_signature` trong report | Seeds (`ep=8`) | Report JSON (SHA-256 khớp `CLAIMS.md`) | Figure (SHA-256 khớp `CLAIMS.md`) |
|---|---|---|---|---|---|
| C39 | `CAUSAL-RELAY-16` | `b6056ffc7733aad0` | `19101..19105` | `bench/causal_relay_16_report.json` `b51a0ab4…c0a9d` | `assets/causal_relay_16_qs_midlayers.png` `a2862cf1…3a5f16` |
| C40 | `CAUSAL-RELAY-17` | `1119174095fcec31` | `20101..20105` | `bench/causal_relay_17_report.json` `54de3eb4…9d034d1` | `assets/causal_relay_17_oot_and_copyhead.png` `b0b437c7…b87f865` |
| C41 | `CAUSAL-RELAY-18` | `a2818780d083c461` | `21101..21105` | `bench/causal_relay_18_report.json` `a114ad1c…84d2d0cf` | `assets/causal_relay_18_2hop_and_samefamily.png` `6dbcce3a…624df8` |
| C42 | `CAUSAL-RELAY-19` | `63fd306b036de603` | `22101..22105` | `bench/causal_relay_19_report.json` `473bfb44…9fe561de` | `assets/causal_relay_19_depth_restoration.png` `942f9881…d24ac7542` |

- **Script/extract & prereg:** C39 `bench/extract_causal_relay16_neutral_maps.py` + `bench/run_causal_relay16_qs_midlayers.py` (`86c22ce`); C40 `bench/extract_causal_relay17_oot_prefix.py` + `bench/run_causal_relay17_oot_and_copyhead.py` (`7c74132`, `aeb21c9`); C41 `bench/extract_causal_relay18_maps.py` + `bench/run_causal_relay18_2hop_and_samefamily.py` (`4cce4d3`, `f539426`); C42 `bench/run_causal_relay19_depth_restoration.py` (`059a5f4`, path-only `db35c7d`) — **không tồn tại** `bench/extract_causal_relay19_*.py`. Các commit trên đều tồn tại trong git; `C40_PROTOCOL_AUDIT_2026-12-24.md` tồn tại.
- **Caveat đã biết (phải ghi nhận, không che):**
  - **C40 timing deviation** (`CLAIMS.md` dòng 614): OOT prefix cache và plain-text ceiling sinh lúc `20:59:25 +07` trước commit đăng ký `7c74132` (`21:00:26 +07`) và amendment `aeb21c9` (`21:01:34 +07`); là registered relay analysis có preprocessing exposure, không phải fully blind confirmatory test.
  - **C41 pair-level audit caveat** (dòng 627): `delta_sym` symmetric-swap bị lặp giữa 2 thành viên cặp nên `n=64` double-count `32` cặp độc lập; item-level p nhỏ hơn `24×–40×`, CI hẹp hơn `29%–44%` trên H1–H3; kiểm lại unique-pair `n=32` (100k sign-flip/Holm) giữ nguyên mọi quyết định H1–H4; bảng tổng hợp dòng 65 vẫn ghi item-level Holm `p≤0.00075`.
  - **C41/C42 path-only `run_signature` shift** (dòng 633, 635, 639, 657): `db35c7d` thay hardcoded Termux paths bằng `_sibling_repo()`, không đổi thuật toán; C41 từ `a2818780d083c461` (`f539426`/`8ce1255`) → `9ff778cf9862a82d` tại HEAD; C42/CR-19 từ `63fd306b036de603` (`059a5f4`, khớp report) → `2ccbea9e308abb7c` tại HEAD.

## 3. Câu hỏi kiểm toán (T2/T3 trả lời cho từng claim C39–C42)

1. Entry `CLAIMS.md` và văn bản claim có trỏ đúng report JSON, figure, script/extract, commit prereg và `run_signature` không?
2. Hash report/figure ghi trong `CLAIMS.md` và trong report JSON có khớp file thật (raw SHA-256) không?
3. Report JSON có strict-finite (không NaN/Infinity), đúng `study_id`, `evidence_class = internal_self_reported`, `run_signature`, 5 seeds, figure path/hash, hypotheses H1–H4 nhất quán `failed_criteria` không?
4. Commit prereg nêu trong claim có tồn tại trong git không; thứ tự commit/report và các disclosure đã biết (C40 timing, C41 pair-level, path-only signature shift) có được ghi trung thực không?
5. Trường provenance nào thiếu hoặc không kiểm được offline (model/tokenizer revision, input manifest, environment snapshot, raw per-seed/per-item)? Liệt kê thành gap có mức độ + bằng chứng cần bổ sung, không suy đoán.

## 4. Sản phẩm bàn giao (đúng tên file trong kế hoạch)

| ID | Phòng | File | Nội dung |
|----|-------|------|---------|
| T1 | PM | `docs/company/brief-2026-12-26-c39-c42-relay-provenance.md` | Brief này (file mới duy nhất của T1). |
| T2 | Researcher | `docs/company/c39-c42-relay-provenance-audit-2026-12-26.md` | Báo cáo đối chiếu thủ công có dẫn chứng cho C39–C42, bảng khoảng trống + mức độ, kết luận từng claim. |
| T3 | Engineer | `bench/audit_c39_c42_provenance.py`, `bench/test_audit_c39_c42_provenance.py`, `docs/company/c39-c42-relay-provenance-audit-2026-12-26.json` | Công cụ kiểm toán offline stdlib chỉ đọc + test fixture/mutation + output JSON strict-finite (không phải claim mới). |
| T4 | QA | `docs/company/qa-report-2026-12-26-c39-c42-relay-provenance.md` | Review độc lập `{approved, score, issues, feedback}`, mutation bản copy tạm, kiểm hash/scope. |
| T5 | CEO | `docs/company/handoff-2026-12-26-c39-c42-relay-provenance.md` + cập nhật `evolution/log.md`, `evolution/metrics.md`, `evolution/lessons/*.md`, archive kế hoạch | Tích hợp, cổng kiểm cuối, handoff, commit/push đúng phạm vi, ghi CI. |

Không dùng `designer`/`marketing`. Sau T1: T2 và T3 chạy song song; T4 sau T2+T3; T5 sau T4. Nếu QA reject: Engineer/Researcher sửa tối đa 2 vòng.

## 5. Non-goals & bất biến (không được vi phạm)

- **Không sửa** `CLAIMS.md`, `README.md`, `MEASURED*.md`, `REPRODUCTION_AUDIT_2026-12-24.md`, `ALL_REPO_RESEARCH_READINESS_AUDIT_2026-12-25.md`, `RESEARCH_PROGRAM_2027.md`, file C15 đã bàn giao, hay bất kỳ file C43–C47 / DRAFT-K4 nào.
- **Không sửa** artifact hiện có của C39–C42: `bench/causal_relay_1{6,7,8,9}_report.json`, `bench/extract_causal_relay1{6,7,8}_*.py`, `bench/run_causal_relay1{6,7,8,9}_*.py`, `assets/causal_relay_1{6,7,8,9}_*.png`, notes #19–#22, script tạo figure liên quan.
- **Không đụng** Baseline 2026 `v5.0.0`, split C01–C23, NTP specs, SDK, Pocket Lab, `universal-cognitive-bus`, `jko-neuralese` (kể cả `README.md` dirty và 2 file Pythia untracked); không xóa fork/repo.
- **Chỉ tạo file mới trong danh sách duyệt** (T1–T4); T5 chỉ thêm các file mới trên và cập nhật `evolution/` theo đúng kế hoạch đã duyệt. Không sửa file ngoài danh sách.
- **Không** chạy model/GPU/train/tải mạng/ghi cache; không chạy lại thí nghiệm C39–C42; không dùng thư viện ngoài stdlib; `sys.dont_write_bytecode = True`.
- **Không** nâng C39–C42 thành claim mới/headline mới; không sửa `CLAIMS.md`/report bằng tay; phát hiện lệch chỉ ghi trong audit rồi báo owner.
- **Không** thay đổi số external (0/0/0) hay tuyên bố Phase 0 hoàn tất; mọi sản phẩm ghi rõ đây là audit nội bộ/author-run.
- **Không** `git add -A`; chỉ stage đúng file trong phạm vi; trước push luôn `git fetch` + `git rebase --autostash origin/main`; nếu workstream khác đã quét file mới vào commit riêng thì xác nhận hash nội dung, không revert lịch sử người khác.

## 6. Người dùng & user stories

- **Maintainer (`@song-nguyet`):** muốn một brief/audit khóa phạm vi và chỉ rõ chuỗi bằng chứng C39–C42 nào khớp, caveat nào đã công bố, gap nào còn thiếu, để xử lý mà không sửa artifact lịch sử hay đọc lại toàn bộ `CLAIMS.md`.
- **Auditor/QA:** muốn tự chạy lại một script offline stdlib, đọc output strict-finite kèm snapshot HEAD/hash, và thấy mutation test bắt được lỗi giả lập trước khi tin kết luận.
- **External reader/reviewer:** muốn báo cáo nói thẳng đâu là bằng chứng nội bộ/author-run, đâu là chưa kiểm được, và không có bất kỳ tuyên bố external reproduction hay Phase 0 hoàn tất nào.

## 7. Tiêu chí nghiệm thu (đo được, cho T2–T5)

1. **T1 — Brief:** file này tồn tại, có mục tiêu, loại bằng chứng, sự thật đã kiểm, sản phẩm T1–T5, bất biến, 3 user stories, **≥ 8 tiêu chí đo được** và định nghĩa bằng chứng hợp lệ; kiểm: `test -s docs/company/brief-2026-12-26-c39-c42-relay-provenance.md`.
2. **T2 — Báo cáo có dẫn chứng:** mọi phát hiện có đường dẫn + anchor (heading/đoạn) hoặc hash/lệnh cụ thể; trả lời đủ 5 câu hỏi kiểm toán (entry/hash, strict-finite + schema/study_id/evidence_class/signature/seeds/hypotheses-failed_criteria, tồn tại commit prereg, disclosure, gap); kết luận từng claim (`khớp`/`lệch`/`chưa kiểm được`) + tổng hợp; không có số không nguồn.
3. **T2 — Caveat & gap trung thực:** nêu đúng C40 timing deviation, C41 pair-level caveat, C41/C42 path-only shift kèm anchor; phân loại gap provenance (model/tokenizer revision, input manifest, environment snapshot, raw per-seed/per-item) có mức độ ảnh hưởng + bằng chứng cần bổ sung; không suy đoán lấp gap.
4. **T3 — Công cụ chạy sạch:** `python3 -B bench/audit_c39_c42_provenance.py --root . --out docs/company/c39-c42-relay-provenance-audit-2026-12-26.json` chạy < 10 giây, không mạng/GPU/train, chỉ đọc input; chỉ dùng stdlib; exit code phản ánh đúng phát hiện thực tế (không che gap); output JSON **strict-finite** (parse lại với `parse_constant` từ chối NaN/Infinity) có snapshot HEAD/hash input, kết quả từng claim và tổng hợp.
5. **T3 — An toàn ghi & lỗi rõ ràng:** validate input trước khi ghi `--out`, ghi atomic (temp cùng thư mục + replace); có `--verify-only` kiểm output đã có mà không ghi lại; khi thiếu git/markdown/anchor không parse được thì báo `unverifiable`/`git_unavailable` rõ ràng và exit khác 0 — **không silent skip**.
6. **T3 — Test & mutation:** `python3 -B bench/test_audit_c39_c42_provenance.py -v` pass toàn bộ, < 10 giây; fixture tổng hợp cho parser anchor, hash, strict-finite, hypotheses/failed_criteria, link, commit git; mutation (hash sai, NaN/Infinity, link sai, claim/report lệch, commit không tồn tại, figure thiếu) đều bị bắt; có test cho case thiếu git/markdown lỗi.
7. **Không false positive / không bịa finding:** trên repo hiện tại, disclosure đã biết (C40 timing, C41 pair-level, path-only shift) được phân loại là `observed_caveats`/disclosure đã tài liệu hóa, **không** bị gắn nhầm thành hard error/mismatch; mọi mismatch thật (nếu có) được nêu rõ, không bị bỏ qua; không có finding nào không tái lập được bằng lệnh/hash.
8. **T4 — QA độc lập:** `docs/company/qa-report-2026-12-26-c39-c42-relay-provenance.md` có đủ `{approved, score, issues, feedback}`, tách Critical/Important khỏi Minor, ghi lệnh đã chạy; QA tự chạy lại script + test, mutation trên bản copy tạm ngoài repo, so hash `CLAIMS.md`/report/figure/script trước–sau, xác nhận `git status --porcelain` không có file cấm bị sửa, đối chiếu kết luận T2 với output thực tế và report gốc.
9. **T5 — Cổng cuối & CI:** `python3 -B bench/verify_evidence.py` và `python3 -B bench/test_verify_evidence.py` pass, test mới pass, QA approved; commit chỉ chứa file trong phạm vi; push sau `git fetch` + `git rebase --autostash origin/main`; ghi rõ kết quả CI (workflow Evidence) success/fail — không tuyên bố pass khi chưa thấy kết quả.
10. **T5 — Handoff & evolution:** `docs/company/handoff-2026-12-26-c39-c42-relay-provenance.md` nêu việc xong/chưa xong/rủi ro, giữ external = 0, expert = 0, security = 0, Phase 0 chưa hoàn tất, xác nhận Baseline 2026/UCB/JKO/C39–C42 artifacts không đổi; `evolution/log.md`, `evolution/metrics.md`, `evolution/lessons/*.md`, archive kế hoạch được cập nhật; không có file ngoài phạm vi bị sửa.

## 8. Định nghĩa bằng chứng hợp lệ vs suy đoán

- **Hợp lệ:** anchor path + heading/đoạn (không chỉ số dòng tuyệt đối vì workstream song song có thể chèn dòng), hash SHA-256 thực tính, lệnh tái chạy được kèm exit code, output JSON strict-finite, commit hash kiểm bằng `git cat-file -t`, snapshot HEAD/hash input, test/mutation chạy thật, QA kiểm chéo.
- **Ba trạng thái bắt buộc phân biệt:** `verified_match` (bằng chứng khớp), `mismatch` (bằng chứng lệch — nêu rõ cái gì lệch), `unverifiable_gap` (chưa kiểm được — nêu blocker + bằng chứng cần bổ sung). Caveat đã công bố là `observed_caveat` (không phải mismatch, cũng không phải "sạch không ghi chú").
- **Không hợp lệ:** trí nhớ về lần chạy cũ, suy đoán revision/manifest khi chưa có hash, coi CI xanh hay output nội bộ là external reproduction, ẩn/bỏ qua caveat, tự sửa artifact/CLAIMS để "khớp", hoặc tuyên bố "provenance hoàn hảo/đã xác nhận độc lập".

## 9. Rủi ro & cách xử lý

- **Workstream song song sửa `CLAIMS.md`/notes/artifact (C46/C47 active):** ghi snapshot HEAD + hash input vào báo cáo/JSON; nếu input đổi giữa các lần chạy thì ghi rõ thời điểm và không revert thay đổi người khác.
- **Parser markdown `CLAIMS.md` giòn:** parse theo heading `## C39`–`## C42` + pattern hash/path/link; test nhiều định dạng; không chắc thì báo `unparsed`/`unverifiable`, không silent skip.
- **Nhầm caveat đã biết với hard error:** T3 tách `observed_caveats`/`gaps` khỏi lỗi hash/schema/link; T2 dẫn anchor từng caveat; QA kiểm chéo cả hai chiều (không bỏ sót, không false positive).
- **Vô tình ghi vào repo/cache:** chỉ mở đọc (`r`/`rb`), git read-only, `-B`/`dont_write_bytecode`; chỉ ghi `--out` sau validate; QA kiểm hash/untracked trước–sau, mutation trên bản copy tạm.
- **Overclaim hoặc kết luận quá dữ liệu:** mọi sản phẩm giữ nhãn internal/author-run, external = 0, Phase 0 chưa hoàn tất; gap phải nêu blocker; không nâng claim hay sửa `CLAIMS.md`.
