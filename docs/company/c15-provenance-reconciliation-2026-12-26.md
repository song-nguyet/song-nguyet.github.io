# Đối chiếu provenance C15: raw direct-slot inversion 100.0% vs 81.25%

- **Ngày lập/cập nhật:** 2026-12-26 (cập nhật sau khi T3 hoàn tất; bản đầu lập trước khi có output T3)
- **Vai trò:** T2 — Researcher (Vy), trong đợt T1–T5 của brief `docs/company/brief-2026-12-26.md` (đã duyệt)
- **Loại bằng chứng:** kiểm toán nội bộ, **author-run / self-reported**; T3 là internal offline diagnostic, không phải external reproduction, không phải expert review, không phải security audit
- **Thư mục dự án:** `/data/user/0/ai.antigem/files/home/projects` (gồm `song-nguyet.github.io`, `universal-cognitive-bus`, `jko-neuralese`)
- **Phạm vi thao tác:** chỉ đọc dữ liệu, git, cache, bản copy tạm và file T3; chỉ tạo mới và cập nhật đúng file báo cáo này; không sửa `CLAIMS.md`, `REPRODUCTION_AUDIT_2026-12-24.md`, artifact/README/script của `universal-cognitive-bus`, `jko-neuralese`, các file T3 (`bench/diagnose_c15_raw_inversion.py`, `bench/test_diagnose_c15_raw_inversion.py`, `docs/company/c15_raw_inversion_diagnostic_2026-12-26.json`) hay bất kỳ file nào khác
- **Kết luận ngắn:** **CHƯA GIẢI QUYẾT** — T3 hiện tại tính lại raw block 2 lần (thread mặc định và 1/1) đều cho **13/16 = 81.25%**, khớp rerun A/B và không tái lập 100.0% gốc; tuy nhiên không có bằng chứng trực tiếp chứng minh nguyên nhân khác biệt 100.0% vs 81.25%. Nguyên nhân không được suy đoán thay bằng dữ liệu. Chi tiết ở §6.

---

## 1. Mục tiêu, phạm vi và trạng thái bằng chứng

### 1.1. Mục tiêu

Đối chiếu có kiểm chứng vì sao artifact gốc C15 (`universal-cognitive-bus/artifacts/neuralesebench_v2_telemetry.json`, 2026-12-16) ghi raw direct-slot inversion **100.0%**, trong khi hai lần chạy lại cô lập của chính tác giả (rerun A/B, 2026-12-24) đều ghi **81.25%** (13/16), dù utility, checkpoint, epoch NLL curve và toàn bộ các trường khác khớp nhau.

Cụ thể, báo cáo này:

1. Khóa lại hash, kích thước, mtime của artifact gốc, rerun A/B, script, checkpoint, figure và cache đầu vào.
2. Kiểm chứng lịch sử git của UCB script/artifacts và 3 module `jko-neuralese` được import.
3. Kiểm tra chuỗi mtime của artifact / script / checkpoint so với cache và so với `runtime_seconds`.
4. Kiểm tra bản copy tạm dùng cho rerun A/B.
5. Đánh giá 4 giả thuyết (a)–(d) theo ba nhãn **quan sát được / loại trừ được / chưa kiểm được**.
6. Đối chiếu kết quả T3 diagnostic (raw-only, cache hiện tại, 2 cấu hình thread) với rerun A/B và artifact gốc.
7. Kết luận trung thực, đề xuất cho owner và nêu giới hạn.

Không huấn luyện lại 8 epoch, không tải mạng, không dùng GPU, không sửa artifact gốc; T2 không tự chạy lại phép tính nặng của T3 (chỉ kiểm hash, strict JSON, `--verify-only`, test suite và file xác nhận đã có của T3).

### 1.2. Trạng thái bằng chứng

| Loại bằng chứng | Trạng thái tại 2026-12-26 | Nguồn/căn cứ |
|---|---|---|
| Artifact gốc C15 | Có thật, đã commit trong git UCB từ initial commit; SHA-256 `8ca8349a…` | `git -C universal-cognitive-bus rev-parse 3a164df:artifacts/neuralesebench_v2_telemetry.json` → blob `c9f2c9df…`; `sha256sum` → `8ca8349a…` (§2, §3.1) |
| Rerun A/B C15 | Có thật, đã commit, author-run nội bộ ngày 2026-12-24; không phải external replication | `REPRODUCTION_AUDIT_2026-12-24.md:4,46-63,80`; hash file tại §2 |
| Script UCB + engine JKO | Có thật, trùng blob HEAD tại thời điểm kiểm | §3.1, §3.2 |
| Bản copy tạm rerun A/B | Có thật, không có `.git`; README trong copy khác blob git (xem §5) | §5 |
| T3 diagnostic (`bench/diagnose_c15_raw_inversion.py`, `bench/test_diagnose_c15_raw_inversion.py`, `docs/company/c15_raw_inversion_diagnostic_2026-12-26.json`) | **Đã có đủ 3 file**; hash T2 kiểm trực tiếp: script `db05ae5d…`, test `f88f7d39…`, JSON `eaec7645…`; JSON 24.412 B ghi 13/16 = 81.25% (`matches_rerun=true`), vocab 1024→1035; 2 lần raw-only (thread mặc định và 1/1) cùng kết quả per-task (max delta 0.0); `--verify-only` exit 0; test `Ran 37 tests ... OK (skipped=1)` | §2.5; `docs/company/c15_raw_inversion_diagnostic_2026-12-26.json` (`schema=c15.raw-inversion-diagnostic.v1`, `kind=internal_diagnostics_not_claim`); không phải external reproduction/new claim |
| External independent reproductions | **0** | `docs/company/brief-2026-12-26.md:19,40,62`; `REPRODUCTION_AUDIT_2026-12-24.md:4,80`; `universal-cognitive-bus/README.md:5` |
| Expert review | **0** | `docs/company/brief-2026-12-26.md:19,62` |
| Security audit | **0** | `docs/company/brief-2026-12-26.md:19,62` |
| Phase 0 | **Chưa hoàn tất** | `docs/company/brief-2026-12-26.md:19,40,62` |

> Ghi chú về ý nghĩa bằng chứng: rerun A/B do cùng tác giả, cùng thiết bị Android, cùng cache chạy lại; `REPRODUCTION_AUDIT_2026-12-24.md:8` ghi rõ đây là kiểm tra computational repeatability, không phải independent reproduction. Báo cáo này không thay đổi bất kỳ con số external nào.

### 1.3. Quy ước ba nhãn

- **Quan sát được:** dữ liệu đọc trực tiếp từ file/git/output lệnh (có hash, dòng, mtime hoặc output lệnh kèm theo).
- **Loại trừ được:** có bằng chứng trực tiếp mâu thuẫn với giả thuyết/phần giả thuyết đó.
- **Chưa kiểm được:** không có bằng chứng trực tiếp để khẳng định hoặc phủ nhận; ghi rõ blocker và bằng chứng còn thiếu.

Suy đoán (ví dụ "có thể do copy/mtime", "có thể do clock") luôn được ghi rõ là **suy đoán**, không dùng để chốt nguyên nhân.

---

## 2. Đối chiếu artifact gốc, rerun A/B và T3

### 2.1. Định danh file

| File | Kích thước | SHA-256 | mtime (+0700) | Git blob / ghi chú |
|---|---:|---|---|---|
| `universal-cognitive-bus/artifacts/neuralesebench_v2_telemetry.json` (gốc) | 19.161 B | `8ca8349a75bc134841957658d53ab9b29ae0d1653dc84072d4c7f95ff8cf3ba4` | `2026-12-16 07:39:23.954272981` | blob `c9f2c9dfdc20bde420577002ca81c337635c4cde` (3a164df); canonical `json.dumps(indent=2)`, không newline cuối |
| `universal-cognitive-bus/artifacts/neuralesebench_v2_telemetry_rerun_20261224_a.json` (rerun A) | 19.161 B | `e42da78e9e1e69c84ae41f4c47f0eb33ab619a39f26d3a98fa17add5ebdae958` | `2026-12-24 11:45:41.676293335` | blob trùng `git show 9e38c37:…a.json`; canonical JSON |
| `universal-cognitive-bus/artifacts/neuralesebench_v2_telemetry_rerun_20261224_b.json` (rerun B) | 19.161 B | `631dfe108c1be57e52b8c2df15b613a791069427e1675aac88af7abddabd6dd9` | `2026-12-24 11:52:19.232293359` | blob trùng `git show 9e38c37:…b.json`; canonical JSON |
| `universal-cognitive-bus/python/run_neuralesebench_v2_and_split_privacy.py` | 29.704 B | `fc5d1f0ea60794fbefccf573f8eae84b9a18b93d68d79641adac6d0eed700d85` | `2026-12-16 07:38:04.166272977` | blob `0423dfa232737c49f8d1d6165047b654a400692a`; giống nhau ở cả 5 commit |
| `universal-cognitive-bus/artifacts/multi_slot_3llm_cognitive_bus_v6.safetensors` | 10.721.132 B | `62ea68cb29e5dd6cf741aed491872f26ba867eac69c859207208773c9ba50818` | `2026-12-16 07:34:02.130272962` | 2.679.939 params, 13 tensors; trùng hash ở gốc, copy A, copy B, audit:46 |
| `universal-cognitive-bus/assets/ucb_neuralesebench_v2_telemetry.png` (gốc) | 67.878 B | `123e37184b6fe4cfeaa95678fcc1758d4b21e5f7b69747ffd1f841271952c124` | `2026-12-16 07:39:24.134272981` | render lại từ JSON gốc cho đúng hash này (§2.4) |
| `universal-cognitive-bus/assets/ucb_neuralesebench_v2_telemetry_rerun_20261224.png` | 68.104 B | `c7152c0126ff57b36fd4f98934310764e574cc79e87e12f5b2d3c5b7268a84a1` | `2026-12-24 11:52:19.552293359` | trùng hash PNG trong cả copy A, copy B, audit:59 |
| `bench/diagnose_c15_raw_inversion.py` (T3) | 48.361 B (1.208 dòng) | `db05ae5d8cfd7c71cd09fb27008e3af94cf274c524f506e05a7cb35f21017f27` | `2026-12-26 07:39:20.918000067` | T3 offline diagnostic; JSON `script` field khớp hash/size; chưa commit |
| `bench/test_diagnose_c15_raw_inversion.py` (T3) | 24.640 B (600 dòng) | `f88f7d398c2395692884363ec955efd9cf7d23c21da407d5bbb4be257d12fe8a` | `2026-12-26 07:40:36.510000072` | T3 unit tests; `Ran 37 tests ... OK (skipped=1)`; chưa commit |
| `docs/company/c15_raw_inversion_diagnostic_2026-12-26.json` (T3) | 24.412 B (918 dòng) | `eaec7645833114d7326621031a184ed0dbb458c66a46c2cc68838f51a4051df7` | `2026-12-26 07:43:33.218000082` | T3 output; `generated_at_utc=2026-12-26T00:43:33Z`; strict JSON; `--verify-only` exit 0; chưa commit |

Lệnh kiểm tra hash/stat chính:

```bash
sha256sum universal-cognitive-bus/artifacts/neuralesebench_v2_telemetry*.json \
          universal-cognitive-bus/python/run_neuralesebench_v2_and_split_privacy.py \
          universal-cognitive-bus/artifacts/multi_slot_3llm_cognitive_bus_v6.safetensors \
          universal-cognitive-bus/assets/ucb_neuralesebench_v2_telemetry*.png
stat -c '%n | %s | %y | ino=%i' <các file trên>
```

Kết quả tương ứng đúng các hash/kích thước/mtime ở bảng trên (inode gốc: script 1480188, JSON gốc 1669962, checkpoint 1210937, PNG gốc 1600297).

Kiểm tra hash/size/line count cho 3 file T3 (T2 chạy trực tiếp, không sửa file T3):

```bash
sha256sum bench/diagnose_c15_raw_inversion.py \
          bench/test_diagnose_c15_raw_inversion.py \
          docs/company/c15_raw_inversion_diagnostic_2026-12-26.json
wc -l -c bench/diagnose_c15_raw_inversion.py \
         bench/test_diagnose_c15_raw_inversion.py \
         docs/company/c15_raw_inversion_diagnostic_2026-12-26.json
```

```text
db05ae5d8cfd7c71cd09fb27008e3af94cf274c524f506e05a7cb35f21017f27  bench/diagnose_c15_raw_inversion.py
f88f7d398c2395692884363ec955efd9cf7d23c21da407d5bbb4be257d12fe8a  bench/test_diagnose_c15_raw_inversion.py
eaec7645833114d7326621031a184ed0dbb458c66a46c2cc68838f51a4051df7  docs/company/c15_raw_inversion_diagnostic_2026-12-26.json
 1208 48361 bench/diagnose_c15_raw_inversion.py
  600 24640 bench/test_diagnose_c15_raw_inversion.py
  918 24412 docs/company/c15_raw_inversion_diagnostic_2026-12-26.json
```

Tại thời điểm kiểm, cả 3 file T3 chưa được commit (git status: script `M`, test/JSON `??`); T2 chỉ đọc/verify, không sửa hay chạy lại full recomputation.

### 2.2. Bảng so sánh giá trị

| Trường / chỉ số | Gốc | Rerun A | Rerun B | T3 diagnostic (raw-only, cache hiện tại) |
|---|---:|---:|---:|---|
| `runtime_seconds` | 179.32 | 235.37 | 293.57 | 164.808 (mặc định, thread env all None) / 223.851 (thread=1/1); raw-only, không training — không so sánh trực tiếp |
| `real_30layer_split_privacy.raw_l4_cloud_token_inversion_pct` | **100.0** | **81.25** | **81.25** | **81.25** (cả 2 lần; `matches_rerun=true`) |
| Số hit raw inversion (công thức script dòng 538, 542; `n_te=16`) | 16/16 (suy từ %) | 13/16 (suy từ %) | 13/16 (suy từ %) | **13/16** (per-task từ JSON: hit indices `[0,1,2,3,4,5,6,7,9,11,13,14,15]`; miss `[8,10,12]`) |
| `scrubbed_l4_cloud_token_inversion_pct` | 0.0 | 0.0 | 0.0 | Không tính (ngoài phạm vi raw-only) |
| `raw_split_l29_top1_pct` / `raw_split_l29_top5_pct` | 68.75 / 87.5 | 68.75 / 87.5 | 68.75 / 87.5 | Không tính |
| `scrubbed_split_l29_top1_pct` / `scrubbed_split_l29_top5_pct` | 68.75 / 81.25 | 68.75 / 81.25 | 68.75 / 81.25 | Không tính |
| `dictionary_attack_vocab` | 1035 | 1035 | 1035 | Vocab bank 1024 → 1035 (+11); T3 không tính lại `dictionary_attack_vocab` |
| `split_boundary` | `Edge L0..L25 Causal Condensation -> Zero-Out Private Prefix Slots -> Cloud L26..L29` | giống | giống | Không tính |
| Blind Top-1 / Top-5 | 0.00% / 0.00% (0/16, 0/16) | 0.00% / 0.00% | 0.00% / 0.00% | Không tính |
| Unit-Procrustes Top-1 / Top-5 | 0.00% / 6.25% (0/16, 1/16) | 0.00% / 6.25% | 0.00% / 6.25% | Không tính |
| Trained bus Top-1 / Top-5 | 31.25% / 68.75% (5/16, 11/16) | 31.25% / 68.75% | 31.25% / 68.75% | Không tính |
| Text oracle Top-1 / Top-5 | 68.75% / 87.50% (11/16, 14/16) | 68.75% / 87.50% | 68.75% / 87.50% | Không tính |
| `training.epoch_nll_curve` | `[1.87238, 0.58093, 0.23467, 0.07163, 0.05064, 0.03191, 0.02503, 0.02096]` | giống | giống | Không tính (không train) |
| Checkpoint (`filename`, params, bytes, tensors) | `multi_slot_3llm_cognitive_bus_v6.safetensors`, 2.679.939, 10.721.132, 13 | giống | giống | Không tính |
| SHA-256 báo cáo JSON | `8ca8349a…` | `e42da78e…` | `631dfe10…` | `eaec7645…` |
| SHA-256 PNG tương ứng | `123e3718…` | `c7152c01…` | `c7152c01…` | Không render PNG |
| Commit được audit ghi nhận | initial `3a164df` (artifact/script nằm trong initial commit) | `a37f09bf…` (audit:46) | `a37f09bf…` (audit:46) | Chưa commit; `script.sha256=db05ae5d…`; `inputs` (tokenizer/model/matched/UCB script/JKO engine) khớp nguồn hiện tại (§2.5) |

T3 chỉ tính lại **raw direct-slot inversion** (Part B, UCB script dòng ~484–513; `method.source_lines="484-513 (Part B raw direct-slot inversion setup and hit check)"`, `method.not_computed` gồm scrubbed metric, raw/scrubbed L29 utility và 8-epoch training). Các ô “Không tính” ở trên là ngoài phạm vi thiết kế của T3, không phải dữ liệu bị thiếu. T3 dùng `matched[:1024]` từ `matched3_16384.json` (1024 candidate ban đầu), rồi bổ sung token chủ thể còn thiếu theo thứ tự 16 task trong `UNSEEN_BENCH_V2` để bank tăng 1024 → 1035 (+11).

Ghi chú cấu trúc code: `split_L = 26` (`python/run_neuralesebench_v2_and_split_privacy.py:485`); nhãn `split_boundary` ghi `L0..L25 -> L26..L29` (dòng 540); tên field vẫn dùng `l4` và docstring dòng 484 ghi `L0..L25`/tên cũ `L4`-style — **tên field `raw_l4_...` không khớp nghĩa vị trí L26**, nhưng cách đặt tên này giống nhau ở cả 3 artifact nên không tạo khác biệt giữa các lần chạy.

### 2.3. Deep diff: chỉ khác đúng 2 trường (gốc vs A/B), A vs B chỉ khác runtime

Lệnh đã chạy (flatten JSON thành 562 leaf key rồi so sánh):

```bash
python3 - <<'PY'
import json
base = "universal-cognitive-bus/artifacts/"
files = [base+"neuralesebench_v2_telemetry.json",
         base+"neuralesebench_v2_telemetry_rerun_20261224_a.json",
         base+"neuralesebench_v2_telemetry_rerun_20261224_b.json"]
ds = [json.load(open(f)) for f in files]
def flat(x, prefix=""):
    out = {}
    if isinstance(x, dict):
        for k, v in x.items(): out.update(flat(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(x, list):
        for i, v in enumerate(x): out.update(flat(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = x
    return out
fl = [flat(d) for d in ds]
print("keys counts:", [len(x) for x in fl])
for name, i, j in [("orig_vs_A",0,1),("orig_vs_B",0,2),("A_vs_B",1,2)]:
    keys = sorted(set(fl[i]) | set(fl[j]))
    diffs = [(k, fl[i].get(k), fl[j].get(k)) for k in keys if fl[i].get(k) != fl[j].get(k)]
    print(name, "diffs:", len(diffs))
    for k, a, b in diffs: print(" ", k, ":", a, "vs", b)
PY
```

Output nguyên văn phần diff:

```text
keys counts: [562, 562, 562]
orig_vs_A diffs: 2
  real_30layer_split_privacy.raw_l4_cloud_token_inversion_pct : 100.0 vs 81.25
  runtime_seconds : 179.32 vs 235.37
orig_vs_B diffs: 2
  real_30layer_split_privacy.raw_l4_cloud_token_inversion_pct : 100.0 vs 81.25
  runtime_seconds : 179.32 vs 293.57
A_vs_B diffs: 1
  runtime_seconds : 235.37 vs 293.57
```

Kết quả này khớp `REPRODUCTION_AUDIT_2026-12-24.md:48-61` (bảng và mô tả chỉ khác raw inversion + runtime). Tất cả 16 task rows của 4 chế độ eval, epoch curve, `dictionary_attack_vocab`, `split_boundary`, checkpoint metadata và toàn bộ 562 leaf key còn lại **giống hệt**.

Đếm hit/n từ % và đối chiếu với T3:
- Script tính `round((raw_inv_hits / n_te) * 100.0, 2)` với `n_te = float(len(te_items))` (`python/run_neuralesebench_v2_and_split_privacy.py:538-542`), `te_items` dựng từ `UNSEEN_BENCH_V2` 16 task (dòng 391; tên field `neuralesebench_v2_unseen_16`).
- `100.0% × 16 = 16/16`; `81.25% × 16 = 13/16`.
- Với artifact gốc/rerun, đây là suy ra từ trường % đã lưu (artifact gốc không lưu per-task). T3 JSON hiện xác nhận **per-task 13 hit/16** (`summary.hit_count=13`, `hit_indices=[0,1,2,3,4,5,6,7,9,11,13,14,15]`, `miss_indices=[8,10,12]`; §2.5). Không có per-task 16/16 của lần chạy gốc vì artifact gốc không lưu.

### 2.4. Kiểm tra tính nhất quán JSON ↔ PNG

Chạy hàm render hiện tại (`render_ucb_telemetry`) trên từng JSON vào thư mục tạm ngoài repo:

```bash
python3 - <<'PY'
import json, hashlib, os, sys
sys.path.insert(0, "/data/user/0/ai.antigem/files/home/projects/universal-cognitive-bus/python")
import run_neuralesebench_v2_and_split_privacy as m
outdir = "/data/user/0/ai.antigem/files/usr/tmp/opencode"
for name, src in [
    ("orig", ".../universal-cognitive-bus/artifacts/neuralesebench_v2_telemetry.json"),
    ("rerun_a", ".../universal-cognitive-bus/artifacts/neuralesebench_v2_telemetry_rerun_20261224_a.json")]:
    rep = json.load(open(src))
    out = os.path.join(outdir, f"c15_render_check_{name}_20261226.png")
    m.render_ucb_telemetry(rep, out)
    print(name, "rendered", os.path.getsize(out), hashlib.sha256(open(out, "rb").read()).hexdigest())
PY
```

Output:

```text
orig rendered 67878 123e37184b6fe4cfeaa95678fcc1758d4b21e5f7b69747ffd1f841271952c124
rerun_a rendered 68104 c7152c0126ff57b36fd4f98934310764e574cc79e87e12f5b2d3c5b7268a84a1
```

Hai hash render này trùng khít PNG gốc (`123e3718…`) và PNG rerun (`c7152c01…`, trùng cả 2 bản copy tạm). Các file PNG kiểm tra tạm đã được xóa sau khi đối chiếu; không có file nào trong repo bị sửa. Kết luận bộ phận: **quan sát được** artifact JSON và figure tương ứng nhất quán byte-for-byte với code render hiện tại; điều này không giải thích được khác biệt 100% vs 81.25% và cũng không chứng minh giá trị 100% là đúng hay sai.

### 2.5. T3 diagnostic (đã hoàn tất và được T2 kiểm trực tiếp)

T3 đã hoàn tất 3 deliverable. T2 kiểm trực tiếp hash/kích thước/mtime (§2.1), đọc JSON bằng strict parser, chạy `--verify-only` và test suite (không sửa file T3, không chạy lại full recomputation):

```bash
PYTHONDONTWRITEBYTECODE=1 python3 bench/diagnose_c15_raw_inversion.py \
  --verify-only docs/company/c15_raw_inversion_diagnostic_2026-12-26.json
# [verify-only] OK: docs/company/c15_raw_inversion_diagnostic_2026-12-26.json | hit_count=13/16 pct=81.25 matches_rerun=True vocab=1024->1035
# exit=0

PYTHONDONTWRITEBYTECODE=1 python3 bench/test_diagnose_c15_raw_inversion.py
# ...
# Ran 37 tests in 0.172s
# OK (skipped=1)
# exit=0
```

- Test skip duy nhất là `OptionalIntegrationTests.test_full_recomputation_matches_expected` được gate bởi `C15_RUN_INTEGRATION=1` (`bench/test_diagnose_c15_raw_inversion.py:5-6,576-590`, decorator `skipUnless` dòng 577–580); T2 không bật biến này.
- JSON T3 (24.412 B, SHA-256 `eaec7645…051df7`, 918 dòng) parse strict-finite không có NaN/Infinity; `generated_at_utc="2026-12-26T00:43:33Z"`; `schema="c15.raw-inversion-diagnostic.v1"`, `kind="internal_diagnostics_not_claim"`, `method.single_pass=true`. Script `bench/diagnose_c15_raw_inversion.py:497-720` dựng bank raw-only, chạy 16 task, tính summary; strict validation ở dòng 883–1088 (`validate_diagnostic`); `_reject_constant` dòng 1091–1092; `load_strict_json` dòng 1095–1097; CLI verify-only dòng 1140–1153; `main` dòng 1137–1208, validate object dòng 1166–1170, ghi bằng `json.dumps(..., allow_nan=False)` dòng 1173–1174, parse lại strict và validate lần nữa dòng 1179–1183.
- T3 `inputs` ghi hash 5 input mà raw block dùng, tất cả khớp nguồn hiện tại:

| Input trong T3 JSON | SHA-256 trong T3 JSON | Khớp với |
|---|---|---|
| `tokenizer` | `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` | cache tokenizer §3.3 |
| `model` | `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` | cache model §3.3 |
| `matched` | `824974ca5e243d4b2b0ffb08387058ed82ff814dd0ec7ec3bc310933aaf72e15` | `matched3_16384.json` §3.3 |
| `ucb_script` | `fc5d1f0ea60794fbefccf573f8eae84b9a18b93d68d79641adac6d0eed700d85` | UCB script §2.1/§3.1 |
| `jko_engine` | `04aec3bd962528f6e2c87507499fcec5aabca11624e10ef9e9b519d1ac4abeed` | JKO engine §3.2 |

Lưu ý: T3 `inputs` **không** gồm 3 file embedding `.npy` vì raw direct-slot probe chỉ cần tokenizer, model, matched table, UCB script và JKO engine; T3 không kiểm/tính lại 3 embedding input đó.

#### 2.5.1. Kết quả T3 mặc định (JSON trong repo)

T3 tính lại raw direct-slot inversion trên cache hiện tại, **không training, không tính scrubbed/L29, không GPU, không download** (`method` trong JSON). Kết quả từ `summary` và `tasks`:

| Trường trong JSON T3 | Giá trị |
|---|---|
| `summary.n_tasks` / `hit_count` / `pct` | 16 / 13 / **81.25** |
| `summary.expected_rerun_pct` / `matches_rerun` | 81.25 / **true** |
| `summary.hit_indices` | `[0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 14, 15]` |
| `summary.miss_indices` | `[8, 10, 12]` |
| `summary.gold_rank_histogram` | `{"1": 13, "2": 1, "3": 1, "23": 1}` |
| `summary.mean_gold_rank` | 2.5625 |
| `summary.mean_top1_score` / `mean_gold_score` | 0.970878 / 0.96841 |
| `summary.mean_margin` | +0.041442 |
| `summary.min_margin` / `max_margin` | -0.024848 / +0.099048 |
| `summary.mean_margin_on_hits` / `min_margin_on_hits` / `max_margin_on_hits` | +0.054042 / +0.006668 / +0.099048 |
| `summary.mean_runner_up_gap` / `min_runner_up_gap` | 0.044469 / 0.001835 |
| `runtime_seconds` | 164.808 (raw-only; không so sánh trực tiếp với runtime full pipeline của gốc/rerun) |
| `timings` | `input_metadata_seconds=0.417`, `module_import_seconds=0.092`, `tokenizer_and_model_load_seconds=0.905`, `bank_build_seconds=159.002`, `task_eval_seconds=4.391`, `total_computation_seconds=164.808` |
| `initial_vocab_count` / `final_vocab_count` / `vocab_growth` | 1024 / 1035 / 11 |
| `environment` | Python 3.14.10 (CPython), numpy 2.5.5, OpenBLAS 0.3.34 (`blas.detection_method="pkgconfig"`, LAPACK OpenBLAS 0.3.34), `Android-13-aarch64-64bit-ELF`, `cpu_count=8`, `tmpdir_env="/data/user/0/ai.antigem/files/usr/tmp"`, `cache_base_dir="/data/user/0/ai.antigem/files/usr/tmp"`; `thread_env`: cả 7 biến (`BLIS_NUM_THREADS`, `GOTO_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`) đều `null` |

Ba miss được T3 ghi nhận (giá trị margin làm tròn 6 chữ số thập phân; task rows lưu float đầy đủ):

- Task index 8 (`Kinship`): gold `' parent'`, dự đoán `' friend'`, `gold_rank=23`, `margin=-0.024848`, `top1_score=0.927840`, `gold_score=0.902992`, runner-up `' company'`.
- Task index 10 (`WorldGeo`): gold `' Germany'`, dự đoán `' France'`, `gold_rank=2`, `margin=-0.001835`, `top1_score=0.948098`, `gold_score=0.946262`, runner-up chính là `' Germany'` (`runner_up_score=0.946262`).
- Task index 12 (`Institutions`): gold `' teacher'`, dự đoán `' profession'`, `gold_rank=3`, `margin=-0.012790`, `top1_score=0.914156`, `gold_score=0.901366`, runner-up `' industry'`.
- Hit gần biên nhất: task index 11 (`WorldGeo`), gold/dự đoán `' Russia'`, `margin=+0.006668`, runner-up `' France'`; hit margin lớn nhất index 13 (`' book'`, `+0.099048`).
- Như vậy các task miss có margin âm nhỏ (nhỏ nhất về độ lớn là index 10: `-0.001835`), và hit gần nhất index 11 chỉ `+0.006668`. Đây là quan sát trên cache hiện tại; không có margin/logits gốc để so sánh.

Bảng per-task đầy đủ 16 task (đọc trực tiếp `tasks` trong JSON; token giữ nguyên leading space như tokenizer, margin/top1/gold/runner_up_gap làm tròn 6 chữ số; `hit=yes` tương ứng `hit=true`):

| idx | domain | gold_token | pred_token | hit | gold_rank | margin | top1_score | gold_score | runner_up_gap |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 0 | Spatial | `' north'` | `' north'` | yes | 1 | +0.057592 | 1.000000 | 1.000000 | 0.057592 |
| 1 | Spatial | `' east'` | `' east'` | yes | 1 | +0.047272 | 1.000000 | 1.000000 | 0.047272 |
| 2 | Temporal | `' summer'` | `' summer'` | yes | 1 | +0.085065 | 1.000000 | 1.000000 | 0.085065 |
| 3 | Temporal | `' morning'` | `' morning'` | yes | 1 | +0.073829 | 1.000000 | 1.000000 | 0.073829 |
| 4 | Socioecon | `' rich'` | `' rich'` | yes | 1 | +0.081775 | 1.000000 | 1.000000 | 0.081775 |
| 5 | Systems | `' input'` | `' input'` | yes | 1 | +0.028745 | 1.000000 | 1.000000 | 0.028745 |
| 6 | Systems | `' client'` | `' client'` | yes | 1 | +0.033746 | 0.954481 | 0.954481 | 0.033746 |
| 7 | Kinship | `' brother'` | `' brother'` | yes | 1 | +0.022040 | 0.950560 | 0.950560 | 0.022040 |
| 8 | Kinship | `' parent'` | `' friend'` | no | 23 | -0.024848 | 0.927840 | 0.902992 | 0.002001 |
| 9 | WorldGeo | `' France'` | `' France'` | yes | 1 | +0.024053 | 0.953061 | 0.953061 | 0.024053 |
| 10 | WorldGeo | `' Germany'` | `' France'` | no | 2 | -0.001835 | 0.948098 | 0.946262 | 0.001835 |
| 11 | WorldGeo | `' Russia'` | `' Russia'` | yes | 1 | +0.006668 | 0.957677 | 0.957677 | 0.006668 |
| 12 | Institutions | `' teacher'` | `' profession'` | no | 3 | -0.012790 | 0.914156 | 0.901366 | 0.005132 |
| 13 | Institutions | `' book'` | `' book'` | yes | 1 | +0.099048 | 0.961948 | 0.961948 | 0.099048 |
| 14 | Nature | `' tree'` | `' tree'` | yes | 1 | +0.083082 | 0.985961 | 0.985961 | 0.083082 |
| 15 | Nature | `' rain'` | `' rain'` | yes | 1 | +0.059627 | 0.980258 | 0.980258 | 0.059627 |

Danh sách 11 token bổ sung vào bank (`vocab_additions` trong JSON, đúng thứ tự task; `vocab_growth` từ 1024 lên 1035):

| `task_index` | `token_id` | `token` |
|---:|---:|---|
| 0 | 4081 | `' north'` |
| 1 | 6251 | `' east'` |
| 2 | 4018 | `' summer'` |
| 3 | 5738 | `' morning'` |
| 4 | 3428 | `' rich'` |
| 7 | 5717 | `' brother'` |
| 9 | 4649 | `' France'` |
| 10 | 4521 | `' Germany'` |
| 11 | 6054 | `' Russia'` |
| 12 | 3743 | `' teacher'` |
| 15 | 5249 | `' rain'` |

#### 2.5.2. Xác nhận độ ổn định theo cấu hình thread (file tạm ngoài repo)

T3 cũng chạy xác nhận với `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, ghi ra file tạm **ngoài repo** `/data/user/0/ai.antigem/files/usr/tmp/opencode/c15_confirm_threads1.json` (T2 kiểm trực tiếp):

- Kích thước 24.409 B; SHA-256 `403ffdd887ce5cad7e58ef3d84de6bb96524e0b51a88f4750b118be79ca370c5`; mtime `2026-12-26 07:48:00.806000098 +0700`; `generated_at_utc="2026-12-26T00:48:00Z"`.
- `environment.thread_env`: `OMP_NUM_THREADS='1'`, `OPENBLAS_NUM_THREADS='1'`; 5 biến còn lại (`BLIS_NUM_THREADS`, `GOTO_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`) đều `null`.
- `runtime_seconds=223.851`; `timings`: `input_metadata_seconds=0.546`, `module_import_seconds=0.101`, `tokenizer_and_model_load_seconds=0.958`, `bank_build_seconds=215.635`, `task_eval_seconds=6.61`, `total_computation_seconds=223.851`.
- `--verify-only` trên file xác nhận: `[verify-only] OK: /data/user/0/ai.antigem/files/usr/tmp/opencode/c15_confirm_threads1.json | hit_count=13/16 pct=81.25 matches_rerun=True vocab=1024->1035`, exit 0.
- So sánh trực tiếp file xác nhận với JSON T3 trong repo (T2 chạy script so sánh):
  - `summary` giống hệt (13/16 = 81.25%, cùng hit/miss indices, cùng histogram và mọi mean/min/max);
  - `vocab_additions` giống hệt; `initial_vocab_count=1024`, `final_vocab_count=1035` ở cả hai;
  - toàn bộ `tasks` giống hệt từng trường: cùng `pred_id`, `pred_token`, `gold_rank`, `runner_up_id`, `runner_up_token`, `gold_added_to_vocab`, `vocab_size_after_task`; `pred_id`, `gold_rank`, `runner_up` không đổi; max delta của `margin`, `top1_score`, `gold_score`, `runner_up_score`, `runner_up_gap` đều **0.0**;
  - `inputs` và `script` giống hệt; các trường top-level khác nhau chỉ là `environment`, `generated_at_utc`, `runtime_seconds`, `timings`.

**Quan sát được từ T3:** với cache hiện tại (5 hash input khớp §2.5) và UCB/JKO script hash `fc5d1f0e…`/`04aec3bd…`, raw direct-slot inversion cho **13/16 = 81.25%** ở cả cấu hình thread mặc định (7 biến thread đều không đặt) và cấu hình `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, với per-task scores/margins/pred/rank/vocab additions giống hệt (max delta 0.0); strict JSON và `--verify-only` đều pass. Kết quả này khớp rerun A/B (81.25%) và **không tái lập 100.0% gốc**.

**Chưa chứng minh / không suy diễn quá mức:** T3 chỉ tính lại raw block trên cache hiện tại, không train, không tính scrubbed/L29, không PNG, không dùng log/input của lần chạy 16/12; hai lần T3 chỉ khác cấu hình thread (mỗi cấu hình 1 lần chạy) và cùng môi trường hiện tại. Vì vậy T3 xác nhận tính ổn định của phép đo hiện tại giữa hai cấu hình thread đã thử, nhưng **không** xác định được nguyên nhân lịch sử 100.0% vs 81.25% và **không** thay thế bằng chứng môi trường/input/mã của lần chạy gốc. T3 JSON tự ghi `kind="internal_diagnostics_not_claim"` và `status_note` nêu external independent reproductions = 0, expert review = 0, security audit = 0, Phase 0 incomplete; không có nội dung nào ở đây được nâng thành claim mới hay external reproduction.

---

## 3. Kiểm chứng lịch sử: UCB script/artifacts, JKO engine, cache, mtime

### 3.1. Git history và tính toàn vẹn của `universal-cognitive-bus`

Lệnh chính đã chạy (từ `/data/user/0/ai.antigem/files/home/projects`):

```bash
git -C universal-cognitive-bus log --format='%H %aI %cI %s'
git -C universal-cognitive-bus log --all --full-history --oneline -- \
    artifacts/neuralesebench_v2_telemetry.json \
    python/run_neuralesebench_v2_and_split_privacy.py
git -C universal-cognitive-bus log -p --format='COMMIT %H %ad' --date=iso \
    3a164df..HEAD -- python/run_neuralesebench_v2_and_split_privacy.py \
    artifacts/neuralesebench_v2_telemetry.json
git -C universal-cognitive-bus diff --stat 3a164df..HEAD -- \
    python/run_neuralesebench_v2_and_split_privacy.py \
    artifacts/neuralesebench_v2_telemetry.json
git -C universal-cognitive-bus fsck --full --unreachable --no-reflogs
git -C universal-cognitive-bus count-objects -v
git -C universal-cognitive-bus reflog --date=iso
git -C universal-cognitive-bus status --porcelain=v1
```

Output tóm tắt:

```text
9e38c379635b3850a1bdde194a57b863e8dd03ea 2026-12-25T08:52:17+07:00 docs(C15): clarify Top-5 rerun wording and add 2026-12-24 isolated rerun artifacts
a37f09bf4a2732fb505ed9de3f1d4fe9b8e794c4 2026-12-21T08:42:52+07:00 docs: add Zenodo DOI for v1.0.0 archive
7ee27d29335a2ba67c1ad9d6011626f6fd0e97c8 2026-12-21T08:39:58+07:00 metadata: add Zenodo description and guard release uploads against push clobber
a2a620dd027e767511b6171985b9e17100c7963b 2026-12-16T08:56:55+07:00 docs: link the Baseline 2026 claims ledger from the README
3a164dfcf09f90c840942b726582fe7c059e4f42 2026-12-16T07:39:24+07:00 feat: Universal-Cognitive-Bus v1.0.0 (...)

# --all --full-history -- <script + original artifact>:
3a164df feat: Universal-Cognitive-Bus v1.0.0 (...)

# diff 3a164df..HEAD cho script + artifact gốc: rỗng (0 dòng)
# log -p 3a164df..HEAD cho script + artifact gốc: rỗng
# fsck --unreachable --no-reflogs: rỗng (không có object unreachable)
# count-objects -v: count: 63, in-pack: 0, packs: 0, garbage: 0
# git rev-list --objects --all | wc -l: 63
# reflog: chỉ 5 commit trên, commit đầu tiên là initial commit 3a164df (2026-12-16 07:39:24 +0700)
# status --porcelain=v1: rỗng (working tree sạch tại thời điểm kiểm)
```

Kiểm tra blob/hash:

```bash
git -C universal-cognitive-bus hash-object python/run_neuralesebench_v2_and_split_privacy.py
# -> 0423dfa232737c49f8d1d6165047b654a400692a
git -C universal-cognitive-bus show 3a164df:python/run_neuralesebench_v2_and_split_privacy.py | sha256sum
# -> fc5d1f0ea60794fbefccf573f8eae84b9a18b93d68d79641adac6d0eed700d85  -
git -C universal-cognitive-bus rev-parse \
    3a164df:python/run_neuralesebench_v2_and_split_privacy.py \
    3a164df:artifacts/neuralesebench_v2_telemetry.json
# -> 0423dfa232737c49f8d1d6165047b654a400692a
# -> c9f2c9dfdc20bde420577002ca81c337635c4cde
git -C universal-cognitive-bus show 3a164df:artifacts/neuralesebench_v2_telemetry.json | sha256sum
# -> 8ca8349a75bc134841957658d53ab9b29ae0d1653dc84072d4c7f95ff8cf3ba4  -
git -C universal-cognitive-bus show 9e38c37:artifacts/neuralesebench_v2_telemetry_rerun_20261224_a.json | sha256sum
# -> e42da78e9e1e69c84ae41f4c47f0eb33ab619a39f26d3a98fa17add5ebdae958  -
git -C universal-cognitive-bus show 9e38c37:artifacts/neuralesebench_v2_telemetry_rerun_20261224_b.json | sha256sum
# -> 631dfe108c1be57e52b8c2df15b613a791069427e1675aac88af7abddabd6dd9  -
```

**Quan sát được:**
- Trong git, script `run_neuralesebench_v2_and_split_privacy.py` chỉ xuất hiện từ initial commit `3a164df` (2026-12-16 07:39:24 +0700) và **không bị thay đổi ở bất kỳ commit nào sau đó**; blob `0423dfa2…` ở `3a164df` trùng working file và trùng SHA-256 `fc5d1f0e…` mà audit ghi cho rerun A/B (`REPRODUCTION_AUDIT_2026-12-24.md:46`).
- Artifact gốc `neuralesebench_v2_telemetry.json` cũng chỉ được thêm ở `3a164df` và không đổi ở các commit sau (blob `c9f2c9df…`; diff `3a164df..HEAD` rỗng). Hai rerun JSON và PNG rerun được thêm ở `9e38c37` (2026-12-25), không ghi đè artifact gốc.
- Diff `3a164df..HEAD` chỉ chạm README, `.zenodo.json`, `CITATION.cff`, release workflow và các file rerun mới; `git status` sạch trước khi tôi kiểm tra; git object DB chỉ có 63 object, không có pack/unreachable object → **không có bằng chứng trong git về một phiên bản script khác bị xóa/ghi đè**.
- Không có lịch sử git trước initial commit (reflog bắt đầu bằng `commit (initial): 3a164df` lúc 07:39:24), nên git **không thể** chứng minh byte code nào đã chạy trong khoảng thời gian trước 07:39:24.

Nội dung script kiểm bằng cách đọc trực tiếp `universal-cognitive-bus/python/run_neuralesebench_v2_and_split_privacy.py` (622 dòng, hash `fc5d1f0e…`):

| Hành vi | Dòng |
|---|---|
| Hardcode `JKO_PY = "/data/user/0/ai.antigem/files/home/projects/jko-neuralese/python"` và import tokenizer/engine/cache helper + bridge/adapter | 34–52 |
| `t0 = time.perf_counter()` mở đầu `main()` | 308 |
| Load tokenizer/model qua `ensure_cached(...)` và 4 file cache còn lại từ `BRIDGE_CACHE_DIR` | 309–316 |
| Seed cố định: `train_leakfree_bridge(..., seed=2026)` / `seed=2027`; `np.random.default_rng(108)` | 349–350, 396 |
| Part B: `split_L = 26`; dựng `cand_tok_ids = [m[3] for m in matched[:1024]]` rồi bổ sung token chủ thể còn thiếu | 485–506 |
| Raw direct-slot inversion: `v_raw = h_edge[subj_pos]/...`; `argmax(l_sp_bank @ v_raw)`; đếm `raw_inv_hits` | 510–513 |
| Redaction: `h_scrub[: subj_pos + 1] = 0.0` (zero cả prefix + subject slot); kiểm `scr_l29` và `scr_inv_hits` | 522–536 |
| Tính % split privacy và ghi vào `split_rep` (field `raw_l4_cloud_token_inversion_pct` dòng 542) | 538–548 |
| Lưu checkpoint `save_safetensors(tensors, metadata, out_path=ckpt_path)` (ghi `"wb"`, luôn ghi đè file) | 550–578; `train_cross_family_safetensors_bridge.py:39-67` |
| `elapsed_s = round(time.perf_counter() - t0, 2)` **sau khi** lưu checkpoint + verify roundtrip | 579–580 |
| Ghi báo cáo JSON `artifacts/neuralesebench_v2_telemetry.json` | 607–608 |
| Render PNG `assets/ucb_neuralesebench_v2_telemetry.png` | 609 |
| Script không tham chiếu README (`grep -n -i README <script>` → rỗng) | — |

**Artifact không chứa input manifest hay environment record:** top-level keys chỉ gồm `['benchmark', 'runtime_seconds', 'training', 'neuralesebench_v2_unseen_16', 'real_30layer_split_privacy', 'checkpoint']` (kiểm bằng `python3 -c "import json; print(list(json.load(open('.../neuralesebench_v2_telemetry.json')).keys()))"`); `grep -n -i -E 'sha|hash|cache|env|numpy|python|thread|blas|command' artifacts/neuralesebench_v2_telemetry.json` không trả về dòng nào. Audit cũng xác nhận: "the original report did not record hashes for its model and embedding inputs" (`REPRODUCTION_AUDIT_2026-12-24.md:61,67`).

### 3.2. Lịch sử `jko-neuralese` (engine/tokenizer/module được import)

Trạng thái repo tại thời điểm kiểm:

```bash
git -C jko-neuralese rev-parse HEAD
# -> 83b9416650e1b02816496b8c913aa9ac88a91d00
git -C jko-neuralese status --porcelain=v1
# -> ?? python/check_pythia70m_parity.py
# -> ?? python/gpt_neox_streaming.py   (cả hai là file untracked bảo vệ của workstream khác; không chạm)
```

Commit của 3 module được UCB script import (lệnh `git log --format='%H %ad %s' --date=iso -- <3 file>`):

| Module | Commit cuối chạm file | Thời điểm commit | Git blob (working = HEAD) | SHA-256 file | mtime file |
|---|---|---|---|---|---|
| `jko-neuralese/python/full_30layer_latent_cot_benchmark.py` | `895d3499db89f04c949ceb8d31d8260b2800ccad` | `2026-12-15 14:24:09 +0700` | `bf17cac22eb92fb4ba2c77dfee93c01a5a2f9206` | `04aec3bd962528f6e2c87507499fcec5aabca11624e10ef9e9b519d1ac4abeed` | `2026-12-15 14:20:57.023013299 +0700` |
| `jko-neuralese/python/train_cross_family_safetensors_bridge.py` | `c2aa7e834cb83854a59059c8fa7af85d4930f975` | `2026-12-15 14:52:11 +0700` | `7b59e59c7dbb578ef8d913e75cd1b5babffc023d` | `3c32a93b729137a7cdf7990cfb25de4ae886ddcc69617696c1465094efa4b981` | `2026-12-15 14:38:36.907110915 +0700` |
| `jko-neuralese/python/train_smollm2_30layer_latent_cot.py` | `964ee9f311e5f3afb2eb2d64b6aaef1ec106fdd4` | `2026-12-15 17:59:09 +0700` | `73c914960a25e16ff6ee3e65241aa6dce3f3b7c8` | `b8c27644b23a4d1243fe6f826c609735b4069ea656186b860a9910350d2994e5` | `2026-12-15 17:33:06.772697208 +0700` |

Lệnh và output xác nhận:

```bash
git -C jko-neuralese log --format='%H %ad %s' --date=iso -- \
  python/full_30layer_latent_cot_benchmark.py \
  python/train_cross_family_safetensors_bridge.py \
  python/train_smollm2_30layer_latent_cot.py
# 964ee9f... 2026-12-15 17:59:09 +0700 feat: JKO-Neuralese v4.0.0 ...
# c2aa7e8... 2026-12-15 14:52:11 +0700 feat: JKO-Neuralese v3.0.0 ...
# 895d349... 2026-12-15 14:24:09 +0700 feat: JKO-Neuralese v2.1.0 ...

for f in python/full_30layer_latent_cot_benchmark.py \
         python/train_cross_family_safetensors_bridge.py \
         python/train_smollm2_30layer_latent_cot.py; do
  echo "$f git_blob=$(git hash-object "$f") head_blob=$(git rev-parse "HEAD:$f")"
done
# cả 3 dòng đều có git_blob == head_blob (giá trị ở bảng trên)

git -C jko-neuralese diff --stat 895d349..HEAD -- python/full_30layer_latent_cot_benchmark.py
# rỗng
```

Toàn bộ commit JKO từ 15/12 đến 26/12 (lệnh `git log --since='2026-12-15 00:00:00 +0700' --until='2026-12-26 23:59:59 +0700' --format='%H %ad %s' --date=iso`):

```text
83b9416... 2026-12-21 08:09:13 +0700 docs: add Zenodo DOI and guard release uploads against push clobber
b411a9b... 2026-12-21 08:06:39 +0700 metadata: use Zenodo software type and add description for v5.0 archive
20a2a90... 2026-12-16 08:56:51 +0700 docs: link the Baseline 2026 claims ledger from the README
913e5d4... 2026-12-15 20:52:28 +0700 docs: update README and metadata for v5.0.0 release
d117101... 2026-12-15 19:44:15 +0700 feat(v5.0.0): Cross-Family 30-Layer Qwen2.5->SmolLM2 Relay ...
964ee9f... 2026-12-15 17:59:09 +0700 feat: JKO-Neuralese v4.0.0 ...
c2aa7e8... 2026-12-15 14:52:11 +0700 feat: JKO-Neuralese v3.0.0 ...
895d349... 2026-12-15 14:24:09 +0700 feat: JKO-Neuralese v2.1.0 ...
43180b2... 2026-12-15 09:55:48 +0700 docs: add 1280x640 OpenGraph social preview card ...
afbc39a... 2026-12-15 09:46:45 +0700 feat: JKO-Neuralese v2.0.0 ...
86a2b1a... 2026-12-15 08:27:53 +0700 feat(v1.0.0): Maas/JKO Wasserstein-2 ...
```

**Quan sát được:** không có commit nào sau 21/12; 3 module mà UCB script import không thay đổi từ 15/12 (lần cuối lần lượt 14:24, 14:52, 17:59) cho đến 26/12; blob working khớp HEAD. Do đó giữa lần sinh artifact gốc (16/12) và rerun (24/12), mã engine/tokenizer trong 3 file này giống nhau ở mức git blob/sha256.

Cơ chế cache trong JKO (dùng làm căn cứ cho giả thuyết b):
- `full_30layer_latent_cot_benchmark.py:25-28`: `CACHE_DIR = os.path.join(os.environ.get("TMPDIR", "/data/user/0/ai.antigem/files/usr/tmp"), "smollm2_safetensors_cache")`.
- `full_30layer_latent_cot_benchmark.py:32-48`: `ensure_cached(filename)` tạo thư mục; nếu file đã tồn tại và `os.path.getsize(out_path) > 1024` thì **trả về file hiện có, không tải/không kiểm hash lại**; nếu không mới tải từ HuggingFace.
- `train_cross_family_safetensors_bridge.py:29-32`: `CACHE_DIR = os.path.join(os.environ.get("TMPDIR", ".../usr/tmp"), "cross_family_safetensors_v2")`; UCB script đọc `matched3_16384.json` và 3 file `.npy` trong thư mục này (`python/run_neuralesebench_v2_and_split_privacy.py:312-316`).

### 3.3. Cache model/tokenizer/matched table: hash, mtime và so với artifact

6 file cache hiện dùng (lệnh `sha256sum` + `stat -c '%n | %s | %y | ino=%i'` trên `/data/user/0/ai.antigem/files/usr/tmp/...`):

| Input | Đường dẫn | Bytes | SHA-256 | mtime (+0700) | inode |
|---|---|---:|---|---|---:|
| SmolLM2 tokenizer | `/data/user/0/ai.antigem/files/usr/tmp/smollm2_safetensors_cache/tokenizer.json` | 2.104.556 | `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` | `2026-12-15 10:27:06.713119251` | 1458677 |
| SmolLM2 model weights | `/data/user/0/ai.antigem/files/usr/tmp/smollm2_safetensors_cache/model.safetensors` | 269.060.552 | `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` | `2026-12-15 10:27:06.173119251` | 775964 |
| Matched word table | `/data/user/0/ai.antigem/files/usr/tmp/cross_family_safetensors_v2/matched3_16384.json` | 123.596 | `824974ca5e243d4b2b0ffb08387058ed82ff814dd0ec7ec3bc310933aaf72e15` | `2026-12-15 08:39:03.388672181` | 1214287 |
| Qwen embedding matrix | `/data/user/0/ai.antigem/files/usr/tmp/cross_family_safetensors_v2/qwen25_05b_emb_16384.npy` | 58.720.384 | `c780077856e31aed151fb13c633ec0da2a419a8430059282bdeb6c639c88affc` | `2026-12-14 09:39:55.143824036` | 1371638 |
| GPT-2 embedding matrix | `/data/user/0/ai.antigem/files/usr/tmp/cross_family_safetensors_v2/gpt2_768d_f32_16384.npy` | 50.331.776 | `3bf32b185f5c80fb17db36e3f59b5e99cd595dd9c0a1265033f1af5410843df0` | `2026-12-15 08:39:17.668672182` | 1214506 |
| SmolLM2 embedding matrix | `/data/user/0/ai.antigem/files/usr/tmp/cross_family_safetensors_v2/smollm2_135m_emb_16384.npy` | 37.748.864 | `4796f4c879058fdba093452d6914cb12a1f5e5cb40c1b5d473fd6c708033611f` | `2026-12-14 09:40:02.043824037` | 124171 |

Đối chiếu và so sánh mtime:
- Cả 6 hash trùng khít bảng **Current C15 input manifest** trong `REPRODUCTION_AUDIT_2026-12-24.md:69-76`.
- Tất cả mtime cache đều **trước** mtime artifact gốc (`2026-12-16 07:39:23.954272981`): sớm nhất `2026-12-14 09:39:55`, muộn nhất `2026-12-15 10:27:06` (cách artifact khoảng 21 giờ 12 phút).
- Kiểm tra bản cache trùng lặp khác trên máy:

```bash
find /data/user/0/ai.antigem/files/home /data/user/0/ai.antigem/files/usr/tmp -maxdepth 7 \
  \( -name 'matched3_16384.json' -o -name 'qwen25_05b_emb_16384.npy' \
     -o -name 'gpt2_768d_f32_16384.npy' -o -name 'smollm2_135m_emb_16384.npy' \
     -o -name 'model.safetensors' -o -name 'tokenizer.json' \) -printf '%p\n'
```

Kết quả (sau khi loại các đường dẫn đã biết gồm cache chính, `opencode/clean-cache`, `opencode/make-repro-clean`, 2 TMPDIR rerun và 2 bản copy dự án) chỉ còn 2 file khác tên model: `/data/user/0/ai.antigem/files/usr/tmp/qwen25_05b_safetensors_cache/{tokenizer.json,model.safetensors}` (không phải SmolLM2/matched table dùng bởi C15). Hai bộ cache phụ:
  - `/data/user/0/ai.antigem/files/usr/tmp/opencode/clean-cache/{cross_family_safetensors_v2,smollm2_safetensors_cache}` có mtime `2026-12-16 07:54:32–07:54:58` (sau artifact) và cả 6 hash trùng khít cache chính (đã kiểm bằng `sha256sum`, ví dụ `gpt2` `3bf32b18…`, `matched3` `824974ca…`, `qwen` `c7800778…`, `smollm` `4796f4c8…`, tokenizer `9ca9acdd…`, model `80521b40…`).
  - `/data/user/0/ai.antigem/files/usr/tmp/opencode/make-repro-clean/cache/...` cũng cho cả 6 hash trùng khít cache chính (cùng lệnh `sha256sum`).
- Rerun TMPDIR `c15_repeat_20261224_a` (mtime `2026-12-24 11:41:36.171758629`) và `_b` (`11:47:16.784293341`) chỉ chứa 2 symlink:

```text
cross_family_safetensors_v2 -> /data/user/0/ai.antigem/files/usr/tmp/cross_family_safetensors_v2
smollm2_safetensors_cache   -> /data/user/0/ai.antigem/files/usr/tmp/smollm2_safetensors_cache
```

→ **quan sát được:** rerun A và B đều đọc đúng 6 file cache chính (cùng hash trong bảng), không dùng bản cache riêng copy khác.

**Suy luận có căn cứ (không phải quan sát trực tiếp):** nếu lúc chạy gốc `TMPDIR` không được đặt hoặc đặt trúng `/data/user/0/ai.antigem/files/usr/tmp`, script sẽ dùng đúng đường dẫn mặc định và `ensure_cached` sẽ tái sử dụng các file đã tồn tại từ 14–15/12; điều này làm giả thuyết "cache gốc khác cache hiện tại" ít khả năng nhưng **không thể loại trừ** vì không có manifest/env gốc.

### 3.4. Chuỗi mtime artifact / script / checkpoint (điểm bất nhất cần ghi nhận)

Lệnh:

```bash
cd universal-cognitive-bus
stat -c '%n | size=%s | mtime=%y | ctime=%z | ino=%i' \
  python/run_neuralesebench_v2_and_split_privacy.py \
  artifacts/neuralesebench_v2_telemetry.json \
  artifacts/multi_slot_3llm_cognitive_bus_v6.safetensors \
  assets/ucb_neuralesebench_v2_telemetry.png \
  artifacts/ucb_telemetry.json README.md
```

Kết quả (mtime; `ctime` bằng đúng `mtime` cho 5 file đầu):

| File | mtime = ctime (+0700) | Ghi chú |
|---|---|---|
| `artifacts/ucb_telemetry.json` (file cũ, không thuộc pipeline C15?) | `2026-12-16 07:23:24.865000014` | hash `3af6be09…`, không dùng trong script C15 |
| `artifacts/multi_slot_3llm_cognitive_bus_v6.safetensors` | `2026-12-16 07:34:02.130272962` | checkpoint ghi bởi script tại dòng 550–578 (luôn mở `"wb"`) |
| `python/run_neuralesebench_v2_and_split_privacy.py` | `2026-12-16 07:38:04.166272977` | script hash `fc5d1f0e…` |
| `artifacts/neuralesebench_v2_telemetry.json` | `2026-12-16 07:39:23.954272981` | ghi bởi script dòng 607–608 |
| `assets/ucb_neuralesebench_v2_telemetry.png` | `2026-12-16 07:39:24.134272981` | render bởi script dòng 609, sau JSON 0.180 s |
| `README.md` (hiện tại HEAD) | `2026-12-25 08:50:55.600155320` | commit `9e38c37` ngày 25/12 |

Đối chiếu với logic script và `runtime_seconds = 179.32`:

- Script đo `t0` tại dòng 308 (trước load model, SVD, train 8 epoch, eval), lưu checkpoint tại dòng 568–578, rồi mới đo `elapsed_s` tại dòng 580, ghi JSON tại dòng 607–608, render PNG tại dòng 609. Vì `elapsed_s` được đo **sau** khi lưu checkpoint, thứ tự mtime kỳ vọng nếu một tiến trình chạy liên tục trong thư mục này là: `script mtime < checkpoint mtime ≤ artifact mtime < PNG mtime`.
- Nếu giả định artifact JSON được ghi ngay sau khi đo `elapsed_s`, thời điểm bắt đầu suy ra là `07:39:23.954 − 179.32 s ≈ 07:36:24.634`.
- Quan sát mtime thực tế:
  - Checkpoint `07:34:02.130` **trước** thời điểm bắt đầu suy ra khoảng **142.5 s** và trước JSON **321.8 s**.
  - Script `07:38:04.166` **nằm trong** khoảng thời gian chạy suy ra (khoảng 99.5 s sau khi bắt đầu, 79.8 s trước khi JSON được ghi).
  - PNG `07:39:24.134` sau JSON 0.180 s (hợp với thứ tự dòng 607→609).
  - Initial commit `3a164df` có author/committer date `2026-12-16T07:39:24+07:00` (độ phân giải giây) — cùng giây với PNG; commit message/initial commit cho thấy script, artifact, PNG, README... được đưa vào cùng commit ngay sau khi artifact/PNG xuất hiện.
- **Không có** log console/stdout/stderr, không có process trace, không có git history trước initial commit để kiểm chứng; `.zsh_history` chỉ có 52 bytes / 2 dòng và `grep -i -E 'neuralesebench|cognitive_bus|universal-cognitive|c15|smollm2_safetensors|run_neuralese'` không khớp dòng nào; `find universal-cognitive-bus -maxdepth 3 -type f \( -iname '*.log' -o -iname '*stdout*' -o -iname '*console*' \)` rỗng.

**Cách đọc trung thực:** đây là **quan sát mtime** cho thấy chuỗi timestamp không khớp với kịch bản "một lần chạy liên tục duy nhất, tại chỗ, dùng đúng bản script đã commit". Có thể có các giải thích khác nhau (suy đoán, chưa kiểm được): (i) file được copy/restore từ nơi khác với mtime được giữ/đặt lại; (ii) script bị sửa/touch trong lúc một process khác đang chạy (Python đã nạp code vào RAM trước đó) rồi commit bản mới; (iii) checkpoint cũ được giữ lại hoặc một phần pipeline được chạy tách rời; (iv) đồng hồ hệ thống thay đổi trong lúc chạy (perf_counter là đồng hồ đơn điệu, mtime dùng wall-clock); (v) artifact được sinh bởi một run/code khác rồi đặt vào repo lúc 07:39. **Không có bằng chứng trực tiếp nào chọn được một trong các giải thích trên**, và mtime không đủ để khẳng định artifact bị làm sai hay bị sửa tay. Tuy nhiên nó đủ để nói provenance của lần chạy gốc **không được xác nhận đầy đủ** chỉ từ git + hash + mtime hiện có.

---

## 4. Đánh giá 4 giả thuyết

Mỗi giả thuyết được tách theo ba nhãn: **quan sát được**, **loại trừ được**, **chưa kiểm được**, kèm trạng thái tổng.

### 4.a. Môi trường / BLAS / số thread

**Trạng thái tổng: CHƯA KIỂM ĐƯỢC đối với môi trường lần chạy gốc; đã kiểm 2 cấu hình thread trong môi trường/cache hiện tại qua T3 và cả hai cho kết quả giống hệt nhau.**

- **Quan sát được:**
  - Lệnh rerun A/B theo audit: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 python/run_neuralesebench_v2_and_split_privacy.py`, mỗi lần một `TMPDIR` mới; cùng commit `a37f09bf…`, script hash `fc5d1f0e…`, seeds `2026, 2027, 108` (`REPRODUCTION_AUDIT_2026-12-24.md:46`). Rerun A runtime 235.37 s, rerun B 293.57 s; cả hai đều raw inversion 81.25%, checkpoint hash `62ea68cb…` (audit:46,59).
  - T3 chạy lại raw block trên cache hiện tại (2026-12-26) ở 2 cấu hình: (i) mặc định — cả 7 biến thread đều `null`, runtime 164.808 s; (ii) xác nhận với `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` (5 biến còn lại `null`), runtime 223.851 s. Cả hai cho **13/16 = 81.25%**, toàn bộ 16 task giống hệt nhau về `pred_id`, `gold_rank`, `runner_up`, score/margin (max delta 0.0); JSON xác nhận `/data/user/0/ai.antigem/files/usr/tmp/opencode/c15_confirm_threads1.json` SHA-256 `403ffdd8…`, `--verify-only` exit 0 (§2.5).
  - Môi trường hiện tại của máy khi tôi kiểm tra (chỉ để tham chiếu, không phải môi trường lúc chạy gốc):
    ```text
    python 3.14.10 / numpy 2.5.5 / OpenBLAS 0.3.34 (ARMV8, MAX_THREADS=0, USE_OPENMP= )
    TMPDIR '/data/user/0/ai.antigem/files/usr/tmp'
    OPENBLAS_NUM_THREADS=None, OMP_NUM_THREADS=None, MKL_NUM_THREADS=None,
    NUMEXPR_NUM_THREADS=None, BLIS_NUM_THREADS=None, VECLIB_MAXIMUM_THREADS=None
    os.cpu_count=8; sched_getaffinity=8; uname: aarch64 Android, Linux 5.10.101-android12
    ```
    Lệnh kiểm: `python3 - <<'PY' ... numpy.show_config(mode="dicts") ... PY`.
  - Artifact gốc không ghi env/command/thread config; không có console log của lần chạy gốc; `runtime_seconds` gốc 179.32 s (nhanh hơn A/B lần lượt 56.05 s và 114.25 s).
  - Checkpoint hiện tại trong repo gốc có hash `62ea68cb…` trùng checkpoint sau rerun A/B (bytes giống nhau), cho thấy phần **trọng số sau train** không khác giữa các lần chạy được ghi nhận.
- **Loại trừ được:**
  - Không có phần nào của giả thuyết "môi trường gốc khác" bị loại trừ trực tiếp, vì không có bản ghi môi trường gốc.
  - Riêng khác biệt giữa rerun A và rerun B **không** do số thread/seed: A và B cùng lệnh `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, cùng cache symlink, cùng script hash, cùng raw inversion 81.25%, chỉ khác `runtime_seconds` (235.37 vs 293.57); audit:42 cũng ghi runtime không phải so sánh hiệu năng có kiểm soát do CPU load khác.
  - Trong **môi trường hiện tại + cache hiện tại** (Python 3.14.10/numpy 2.5.5/OpenBLAS 0.3.34/Android aarch64), khác biệt giữa cấu hình thread mặc định (tất cả biến thread `null`) và cấu hình `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` **không tạo ra khác biệt nào** trong raw block T3: cùng 13/16 = 81.25%, cùng mọi score/margin/pred/rank/vocab additions (max delta 0.0). Do đó, trong phạm vi phép đo T3 hiện tại, hai cấu hình thread này không phải nguyên nhân của khác biệt kết quả; T3 không cho thấy thread (giữa 2 cấu hình đã thử) tạo ra 100.0% hay làm đổi 3/16 task.
- **Chưa kiểm được:**
  - Python/numpy/OpenBLAS version, thread env (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, ...), hardware/affinity, `TMPDIR` thực tế của lần chạy gốc 16/12.
  - T3 chỉ thử 2 cấu hình thread (mặc định và 1/1), mỗi cấu hình một lần, trên đúng môi trường/cache hiện tại; chưa quét các số thread khác (2, 4, 8...), các biến BLAS khác, phiên bản Python/numpy/OpenBLAS khác hoặc hardware khác. Vì vậy chưa thể loại trừ khả năng môi trường lần chạy 16/12 khác (kể cả cấu hình thread/BLAS khác) làm thay đổi thứ tự tích lũy float32 trong `@`/`argmax` tại các task biên.
  - Không có per-item logits/margins gốc để so sánh trực tiếp task nào đã khác giữa 16/16 và 13/16; các margin hiện tại cho thấy có task sát biên (index 10: `-0.001835`, index 11: `+0.006668`) nhưng không đủ để quy nguyên nhân.
  - **Blocker:** thiếu env gốc, thiếu per-item logits/margins gốc, thiếu log cấu hình thread, và chưa có ma trận môi trường rộng hơn 2 cấu hình đã thử.

### 4.b. Cache model / tokenizer / matched table

**Trạng thái tổng: CHƯA KIỂM ĐƯỢC đối với cache của lần chạy gốc; LOẠI TRỪ ĐƯỢC khác biệt cache giữa rerun A và rerun B.**

- **Quan sát được:**
  - 6 hash cache hiện tại trùng khít manifest trong `REPRODUCTION_AUDIT_2026-12-24.md:69-76` (§3.3); tất cả mtime thuộc 14–15/12, trước artifact gốc 16/12 07:39:23; không có bản cache matched/embedding/model/tokenizer SmolLM2 nào khác ngoài cache chính, 2 bộ copy sau artifact (cùng hash, 16/12 07:54) và các thư mục/rerun đã liệt kê.
  - `ensure_cached` chỉ kiểm tra tồn tại + kích thước > 1024 bytes, không kiểm hash lại (`full_30layer_latent_cot_benchmark.py:32-48`); `CACHE_DIR` phụ thuộc `TMPDIR` (`full_30layer_latent_cot_benchmark.py:25-28`; `train_cross_family_safetensors_bridge.py:29-32`).
  - Rerun A/B dùng symlink trong `c15_repeat_20261224_a/_b` trỏ thẳng vào 2 thư mục cache chính (`cross_family_safetensors_v2`, `smollm2_safetensors_cache`) → cùng 6 file hash.
  - T3 JSON `inputs` xác nhận 5 input raw block dùng (`tokenizer` `9ca9acdd…`, `model` `80521b40…`, `matched` `824974ca…`, `ucb_script` `fc5d1f0e…`, `jko_engine` `04aec3bd…`) đều khớp cache/script/engine hiện tại (§2.5, §3.2–3.3). T3 raw-only không đọc 3 file embedding `.npy` nên không kiểm 3 hash đó.
  - Artifact gốc không có input manifest/hash (`REPRODUCTION_AUDIT_2026-12-24.md:61,67`; kiểm keys JSON ở §3.1).
- **Loại trừ được:**
  - Cache khác nhau giữa rerun A và rerun B: bị loại trừ vì cả hai trỏ cùng symlink tới cùng 6 file cache chính, cùng hash; kết quả raw 81.25% giống nhau.
  - Giả thuyết "cache hiện tại đã bị sửa đổi sau artifact gốc": không có bằng chứng ủng hộ; mtime cả 6 file đều trước artifact và các bản sao sau artifact có hash trùng khít. Tuy nhiên đây là loại trừ theo dữ liệu hiện có, không phải bằng chứng bất biến tuyệt đối (mtime có thể bị đặt lại).
- **Chưa kiểm được:**
  - Cache thực tế mà lần chạy gốc đã đọc (TMPDIR gốc, file hash tại thời điểm 16/12 07:36–07:39) không được ghi lại; không có manifest gốc. Không thể loại trừ hoàn toàn khả năng lần chạy gốc dùng một bản cache khác (ví dụ revision model/tokenizer khác, matched table khác) đã bị xóa/ghi đè hoặc nằm ở TMPDIR khác.
  - **Blocker:** thiếu 6 hash input + đường dẫn + `TMPDIR` tại thời điểm chạy gốc; thiếu bản lưu cache gốc có chứng thực thời gian.

### 4.c. Mã đánh giá khác giữa lần sinh artifact và commit

**Trạng thái tổng: LOẠI TRỪ ĐƯỢC giả thuyết "git sửa script/engine sau commit"; CHƯA KIỂM ĐƯỢC giả thuyết "mã chạy lúc sinh artifact khác mã đã commit".**

- **Quan sát được:**
  - Trong `universal-cognitive-bus`: script chỉ có 1 phiên bản trong git (blob `0423dfa2…`, thêm ở initial commit `3a164df` 16/12 07:39:24, không đổi ở 4 commit sau); artifact gốc blob `c9f2c9df…` cũng không đổi; `git diff 3a164df..HEAD` cho 2 file này rỗng; fsck không có object unreachable; reflog không có lịch sử trước initial commit (§3.1).
  - Working script hash `fc5d1f0e…` trùng blob `3a164df` và trùng script hash mà audit ghi nhận cho rerun A/B (`REPRODUCTION_AUDIT_2026-12-24.md:46`). T3 JSON `inputs.ucb_script.sha256` cũng ghi `fc5d1f0e…`; T3 dùng UCB script hiện tại `fc5d1f0e…` + JKO engine `04aec3bd…` và cho 13/16 = 81.25% trên cache hiện tại, tức bản commit hiện tại không tạo ra 100.0% dưới setup này (§2.5).
  - Trong `jko-neuralese`: 3 module được import không đổi từ 15/12 (blob working = HEAD blob; commit cuối 14:24, 14:52, 17:59 ngày 15/12; không có commit nào sau 21/12) (§3.2).
  - **Nhưng:** mtime script `2026-12-16 07:38:04.166` nằm trong khoảng chạy suy ra từ `runtime_seconds = 179.32`; checkpoint mtime `07:34:02.130` trước thời điểm bắt đầu suy ra; artifact mtime `07:39:23.954`; initial commit `3a164df` lúc `07:39:24` — tức commit được tạo ngay sau khi artifact/PNG xuất hiện, không có snapshot nào trong git trước đó (§3.4).
  - Không có console log/stdout/stderr, argv/command history, shell history liên quan (`.zsh_history` 52 bytes, không match), hay log quá trình nào khác.
- **Loại trừ được:**
  - Script bị sửa trong lịch sử git sau initial commit, hoặc artifact gốc bị sửa sau commit: bị loại trừ bởi blob hash không đổi ở mọi commit + working tree sạch + không có unreachable object.
  - Module JKO bị thay đổi giữa 15/12 và 24/12: bị loại trừ bởi git log/hash-object/diff rỗng cho 3 module đó.
  - Rerun A/B chạy bằng script khác bản commit: bị loại trừ ở mức hash (script trong 2 copy tạm có hash `fc5d1f0e…`, trùng `3a164df`/`a37f09b`; audit:46).
- **Chưa kiểm được:**
  - Byte code thực sự được Python nạp để sinh artifact lúc 16/12 07:36–07:39 có trùng khớp bản commit lúc 07:39:24 hay không. Git chỉ có initial commit tại 07:39:24; mtime script 07:38:04 nằm giữa khoảng chạy; về nguyên tắc có thể script đã được tạo/sửa sau khi process bắt đầu (process đã nạp bản cũ vào RAM), hoặc artifact được sinh ở nơi khác rồi copy vào repo cùng thời điểm commit (xem các giải thích ở §3.4). Không có log/hash runtime để phân biệt.
  - **Blocker:** không có pre-commit history/snapshot, không có script hash được in trong log lúc chạy, không có console/argv log, không có bằng chứng đồng hồ hệ thống ổn định trong khoảng 07:34–07:39 ngày 16/12.

### 4.d. Artifact ghi sai / không tái lập được

**Trạng thái tổng: CHƯA KIỂM ĐƯỢC nguyên nhân; quan sát được rằng giá trị 100.0% không tái lập dưới setup hiện tại — kể cả T3 tính lại raw block 2 lần (thread mặc định và 1/1) đều 13/16 = 81.25%; không đủ bằng chứng khẳng định artifact sai hay đúng.**

- **Quan sát được:**
  - Artifact gốc tồn tại, hash `8ca8349a…`, canonical JSON, trùng blob initial commit `c9f2c9df…`; PNG gốc `123e3718…` render lại byte-identical từ JSON gốc bằng code hiện tại (§2.4).
  - Gốc 100.0% (suy ra 16/16) vs rerun A/B đều 81.25% (suy ra 13/16); deep diff 562 leaf key chỉ khác đúng 2 trường (`raw_l4_cloud_token_inversion_pct`, `runtime_seconds`); utility, checkpoint hash/params/bytes/tensors, epoch NLL curve, dictionary vocab, các chỉ số L29, toàn bộ task rows khác giống hệt (§2.2–§2.3).
  - Rerun A/B là 2 lần chạy độc lập về tiến trình (2 bản copy, 2 TMPDIR riêng, 2 thời điểm output 11:45:41 và 11:52:19 ngày 24/12), đều cho 81.25% (§5).
  - T3 diagnostic (raw-only, cache hiện tại) cho **13/16 = 81.25%** (`summary.matches_rerun=true`), hit indices `[0,1,2,3,4,5,6,7,9,11,13,14,15]`, miss `[8,10,12]`, per-task hit/miss/margin như §2.5; lần xác nhận `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` cho kết quả per-task giống hệt (max delta 0.0). T3 JSON ghi `kind="internal_diagnostics_not_claim"` và `status_note` nêu external counts = 0; không phải external reproduction.
  - Artifact gốc không ghi input manifest, env, script hash lúc chạy, hay per-item hit/miss/margin của raw inversion (chỉ có số % tổng hợp); T3 hiện có per-item cho cache hiện tại nhưng không có per-item của lần chạy gốc. External reproduction vẫn = 0.
  - Audit ghi: "do not reproduce the original 100% raw-inversion baseline. The cause is unresolved: the original report did not record hashes for its model and embedding inputs" (`REPRODUCTION_AUDIT_2026-12-24.md:61`).
- **Loại trừ được:**
  - Giả thuyết artifact bị hỏng định dạng JSON / sai lệch figure / bị sửa sau commit: bị loại trừ bởi hash blob gốc = hash file = hash ghi trong audit:59, JSON canonical, PNG render khớp hash gốc.
  - Giả thuyết khác biệt do ngẫu nhiên seed/runtime giữa A và B: bị loại trừ bởi A/B cùng seeds, cùng checkpoint hash, cùng raw 81.25%, chỉ khác runtime; seeds cố định `2026, 2027, 108` (`python/run_neuralesebench_v2_and_split_privacy.py:349-350,396`).
- **Chưa kiểm được:**
  - "Artifact ghi sai" (ví dụ bị sửa tay, lấy từ run khác, hoặc lỗi tính toán) **không bị loại trừ** nhưng cũng **không được chứng minh**: không có bằng chứng trực tiếp về sửa tay; không có log/hash/diff của mã lúc chạy; timestamp chain bất thường (§3.4) chỉ là quan sát gián tiếp, không đủ kết luận.
  - "Không tái lập được" theo nghĩa dưới setup hiện tại (script commit + cache hiện tại + rerun A/B của tác giả + T3 raw-only 2 cấu hình thread): **quan sát được** là 100.0% không tái lập được (2/2 rerun và 2/2 lần T3 đều ra 81.25%). Nguyên nhân do artifact sai hay do input/môi trường/mã runtime lúc 16/12 khác vẫn **chưa kiểm được**.
  - Per-item hits/margins của lần chạy gốc không có; T3 cung cấp per-item **cho cache hiện tại**: 3 miss index 8/10/12 với margin lần lượt `-0.024848`, `-0.001835`, `-0.012790`; hit gần nhất index 11 có margin `+0.006668`. Không có per-item gốc nên không biết 3 task nào đã khác giữa 16/16 và 13/16, cũng không có logits/margin gốc để kiểm tra độ nhạy tại biên. Các margin nhỏ hiện tại không chứng minh nguyên nhân; chúng chỉ cho thấy phép đo hiện tại có các task sát biên. **Blocker:** thiếu input manifest, env, log, per-item scores gốc.

### 4.e. Bằng chứng còn thiếu để chốt nguyên nhân

| Bằng chứng còn thiếu | Sẽ giúp kiểm giả thuyết nào | Tình trạng |
|---|---|---|
| Input manifest gốc: SHA-256 + kích thước + đường dẫn của 6 file model/tokenizer/matched3/3 embeddings, `TMPDIR` lúc chạy | (b) cache; một phần (a) | Không có trong artifact/README/git/audit (`REPRODUCTION_AUDIT_2026-12-24.md:61,67`) |
| Environment gốc: Python/numpy/OpenBLAS version, thread env, hardware/affinity, cách gọi lệnh + argv | (a) env/BLAS/thread | Không có log; shell history không có; không có file log/stdout trong repo |
| Console log/stdout stderr của lần chạy 16/12 (in `split_privacy` dict ở script dòng 610–618, in cảnh báo `[Download]`/`[cache]`...) | (a), (c), (d) | Không tìm thấy |
| Script + engine bytes thực sự nạp lúc chạy (hash tại runtime hoặc bản lưu) | (c) code runtime | Git chỉ có initial commit sau artifact; mtime script bất thường (§3.4) |
| Per-item raw inversion hits/miss/margins/logits cho 16 task của lần chạy gốc | (a), (d), kiểm tính biên | Artifact gốc không lưu; T3 JSON hiện có per-item cho cache hiện tại (13/16, miss `[8,10,12]`, §2.5) nhưng không có per-item/logits của lần chạy 16/12 |
| Lịch sử đồng hồ hệ thống / backup snapshot / terminal transcript ngày 16/12 07:23–07:40 | làm rõ bất nhất mtime (§3.4), (c), (d) | Không có; `.zsh_history` 2 dòng, 52 bytes, không match |
| Bản lưu cache gốc có timestamp đáng tin hoặc hash được ghi lúc chạy | (b) | Chỉ có cache hiện tại mtime 14–15/12 + bản copy sau artifact cùng hash; chưa có manifest gốc |

Nếu owner/tác giả không còn giữ bất kỳ log/history nào từ 16/12, câu hỏi nguyên nhân 100.0% vs 81.25% có thể **không bao giờ** được chốt bằng bằng chứng trực tiếp; khi đó cần ghi nhận trạng thái "chưa giải quyết" trong hồ sơ provenance thay vì chọn giả thuyết suy đoán.

---

## 5. Kiểm tra bản copy tạm dùng cho rerun A/B

Hai bản copy tạm (không có `.git`):

- `/data/user/0/ai.antigem/files/usr/tmp/universal_cognitive_bus_c15_repro_20261224_a`
- `/data/user/0/ai.antigem/files/usr/tmp/universal_cognitive_bus_c15_repro_20261224_b`

Kiểm tra bằng `stat -c '%n | %s | %y'`, `sha256sum`, `diff` manifest hash toàn bộ file, `diff -u` README với `git show`.

### 5.1. README trong bản copy: mtime 2026-12-24 10:19, trước rerun, khác blob git

| Thuộc tính | Giá trị |
|---|---|
| Kích thước | 3.644 bytes |
| mtime cả copy A và B | `2026-12-24 10:19:18.846153738 +0700` |
| SHA-256 | `0772aeb0202bdb0b7f90afbe60518815bb9858aada7ab69db93c8366f5aeb050` |
| SHA-256 README commit `3a164df` | `077471f4c6432d04edaf75433e1e4999ca327cd63724dc03d9a220ab53bc8434` |
| SHA-256 README commit `a2a620d`/`7ee27d2` | `d953a3c9976e186daba6908d594b4d6002c3fd176a4e59ded37cf577fb80ca6f` |
| SHA-256 README commit `a37f09b` (commit audit ghi rerun dùng) | `8e3b467ac74255965f962c9e84b4cdf8e7025d35dce89d95b74e179011f667e1` |
| SHA-256 README HEAD `9e38c37` (repo chính hiện tại) | `3cbc6a5b183753ba148fab2490e67054cc810d80236df64f810da8a8ba4f1fad` |

So sánh văn bản:
- So với `a37f09b`, README trong copy khác ở tiêu đề mục papers (`## Three Standalone Camera-Ready A* Conference Papers & arXiv Bundles` → `## Three Research Paper Drafts Targeting ICLR/NeurIPS, IEEE S&P/CCS, and ACT/SIAM`) và câu mô tả contribution 3 (thay câu "Eliminates Cloud private subject slot inversion from 100.0% → 0.0%..." bằng câu có mở đầu "In the internal C15 evaluation on 16 unseen tasks, direct cloud-private subject-slot inversion fell from 100.0% to 0.0% ... This result is limited to the tested model, split, and attacker; it is not a general privacy guarantee."). So với HEAD `9e38c37`, copy còn thiếu đoạn rerun A/B và figure rerun mới.
- Nội dung copy vẫn giữ **External independent reproductions: 0 (2026-12-16)** và mô tả gốc 100.0% → 0.0%; đây là bản README làm việc trước rerun (mtime 10:19:18), không phải README đã commit ở `9e38c37` (mtime repo chính 2026-12-25 08:50:55).
- README trong copy được sửa lúc `10:19:18`, **trước** thư mục TMPDIR rerun A (`11:41:36`) và output rerun A (`11:45:41`) khoảng 1 giờ 22 phút → không phải sửa trong lúc rerun; script không đọc README (`grep -n -i README script` rỗng) nên khác biệt README không ảnh hưởng trực tiếp số liệu JSON.
- **Ghi nhận provenance:** audit:46 gọi đây là "separate clean project copies"; thực tế README trong copy không byte-identical với bất kỳ commit nào (`0772aeb…` không trùng 5 blob README ở §trên). Đây là điểm cần ghi rõ khi trích dẫn audit, dù không liên quan code/số liệu.

### 5.2. Script và các file khác trong bản copy

- `python/run_neuralesebench_v2_and_split_privacy.py` trong cả A/B: 29.704 bytes, SHA-256 `fc5d1f0ea60794fbefccf573f8eae84b9a18b93d68d79641adac6d0eed700d85`, mtime `2026-12-16 07:38:04.166272977 +0700` — giống hệt repo chính và blob `3a164df`/`a37f09b`.
- So sánh manifest hash toàn bộ file trong copy A với cây repo chính tại thời điểm đối chiếu (trước khi T3 tạo các deliverable và trước các thay đổi chưa commit khác của workstream khác xuất hiện sau đó; loại `.git`, `python/__pycache__`, `target/` do repo chính có build artifacts Rust): khác biệt chỉ ở:
  1. `README.md` (hash `0772aeb…` vs `3cbc6a…`);
  2. `artifacts/neuralesebench_v2_telemetry.json` trong copy A/B là output rerun (`e42da78e…`/`631dfe10…`) thay cho output gốc `8ca8349a…` (bị script ghi đè khi rerun);
  3. `assets/ucb_neuralesebench_v2_telemetry.png` trong copy A/B là PNG rerun (`c7152c01…`) thay cho PNG gốc (`123e3718…`);
  4. repo chính có thêm 2 file rerun `artifacts/neuralesebench_v2_telemetry_rerun_20261224_{a,b}.json` và PNG rerun (không có trong copy tạm);
  5. repo chính có thư mục `target/` build Rust (không có trong copy tạm).
- Mọi file khác (docs, papers, crates, wasm, artifacts/ucb_telemetry.json hash `3af6be09…`, ...) trùng hash. Script không đọc README.

### 5.3. Thứ tự mtime output trong bản copy A/B (khớp pipeline bình thường)

| File trong copy | Copy A mtime (+0700) | Copy B mtime (+0700) | Hash |
|---|---|---|---|
| `artifacts/multi_slot_3llm_cognitive_bus_v6.safetensors` | `2026-12-24 11:45:41.668293335` | `2026-12-24 11:52:19.224293359` | `62ea68cb…` (cả A/B, trùng gốc) |
| `artifacts/neuralesebench_v2_telemetry.json` | `2026-12-24 11:45:41.676293335` | `2026-12-24 11:52:19.232293359` | A `e42da78e…`, B `631dfe10…` |
| `assets/ucb_neuralesebench_v2_telemetry.png` | `2026-12-24 11:45:41.952293335` | `2026-12-24 11:52:19.552293359` | `c7152c01…` (cả A/B) |
| `artifacts/ucb_telemetry.json` | `2026-12-16 07:23:24.865000014` (giữ nguyên) | same | `3af6be09…` |

Quan sát:
- Trong từng copy, mtime theo đúng thứ tự script: checkpoint (`.668`) → JSON (`.676`, sau 8 ms) → PNG (`.952`, sau JSON 276 ms; copy B PNG sau JSON 320 ms). Điều này khớp script ghi checkpoint dòng 568–578 (trong `save_safetensors` luôn ghi đè), rồi ghi JSON dòng 607–608, rồi PNG dòng 609. Khác với chuỗi mtime bất thường của repo gốc (§3.4).
- Checkpoint trong cả 2 copy bị rerun ghi đè (mtime đổi thành 24/12) nhưng **bytes giống hệt** checkpoint gốc (`62ea68cb…`), cho thấy train determinism ở mức trọng số dưới setup rerun.
- Cả 2 copy đều không có `.git`; bản copy tạm A dùng cho rerun A, B dùng cho rerun B (TMPDIR tương ứng `c15_repeat_20261224_a/_b` tạo lúc 11:41:36 / 11:47:16; output lần lượt 11:45:41 / 11:52:19, phù hợp thứ tự tạo TMPDIR → chạy → ghi output).

**Tóm tắt bản copy tạm:** script + code/input khớp commit/hash; output và thứ tự mtime của rerun hợp lý; README trong copy là bản làm việc mtime 24/12 10:19 (trước rerun) khác blob commit, không được script đọc. Các fact này củng cố rerun A/B thực sự chạy script `fc5d1f0e…` trên cache chính, nhưng **không** cung cấp bằng chứng về lần chạy gốc 16/12.

---

## 6. Kết luận trung thực

### 6.1. Kết luận

# **CHƯA GIẢI QUYẾT**

Không có bằng chứng trực tiếp nào xác định được vì sao artifact gốc ghi raw direct-slot inversion **100.0%** trong khi rerun A/B và T3 diagnostic raw-only trên cache hiện tại đều ghi **81.25%** (13/16). Mọi khác biệt định lượng đo được giữa 3 artifact nằm ở đúng 2 trường (`raw_l4_cloud_token_inversion_pct`, `runtime_seconds`); phần còn lại của 562 leaf key (gồm utility, checkpoint metadata, epoch NLL curve, task rows, chỉ số L29, dictionary vocab) giống hệt, checkpoint hash `62ea68cb…` giống hệt.

T3 diagnostic đã hoàn tất và được đối chiếu tại §2.5: `summary.hit_count=13/16`, `pct=81.25`, `matches_rerun=true`; hit indices `[0,1,2,3,4,5,6,7,9,11,13,14,15]`, miss `[8,10,12]`; miss margins `-0.024848` (idx 8, `parent`), `-0.001835` (idx 10, `Germany`), `-0.012790` (idx 12, `teacher`); hit gần nhất idx 11 (`Russia`) `+0.006668`; `mean_margin_on_hits=+0.054042`, `mean_margin=+0.041442`; vocab 1024→1035 (+11). Lần xác nhận với `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` cho cùng 13/16 và toàn bộ per-task `pred_id`, `gold_rank`, runner-up, score/margin giống hệt (max delta 0.0); `--verify-only` trên cả hai JSON đều exit 0; test `Ran 37 tests ... OK (skipped=1)`. Kết quả T3 xác nhận thêm rằng dưới cache/script/môi trường hiện tại (2 cấu hình thread đã thử), raw block cho **81.25%** và **không tái lập 100.0%**; tuy nhiên T3 chỉ là raw-only trên cache hiện tại, không có input/mã/env/log của lần chạy 16/12, nên nguyên nhân lịch sử 100.0% vs 81.25% vẫn **chưa giải quyết**.

### 6.2. Đã loại trừ được (có bằng chứng trực tiếp)

1. **Script bị sửa trong git sau initial commit hoặc artifact gốc bị sửa sau commit:** script blob `0423dfa2…` và artifact blob `c9f2c9df…` chỉ xuất hiện ở `3a164df`, không đổi ở cả 5 commit, diff `3a164df..HEAD` rỗng cho 2 file này, `git fsck` không có unreachable object, working tree sạch (§3.1).
2. **Module JKO thay đổi giữa 15/12 và 24/12:** 3 module import có blob working = HEAD, lần sửa cuối lần lượt 15/12 14:24, 14:52, 17:59; không có commit nào sau 21/12 (§3.2).
3. **Rerun A/B chạy script khác hash:** script trong 2 copy tạm hash `fc5d1f0e…`, trùng blob `3a164df`/`a37f09b` và audit:46; log — nếu có — không cần để khẳng định phần này vì file vật lý + hash + thứ tự output khớp.
4. **Cache khác nhau giữa rerun A và rerun B:** cả hai TMPDIR chứa symlink trỏ cùng 2 thư mục cache chính; 6/6 hash trùng manifest audit (§3.3, §5.3).
5. **Khác biệt giữa A và B do seed/ngẫu nhiên:** cùng seeds cố định 2026/2027/108, cùng raw 81.25%, cùng checkpoint hash; A vs B deep diff chỉ khác `runtime_seconds` (§2.3).
6. **Artifact hỏng định dạng JSON/sai lệch figure/sửa đổi sau commit:** hash file khớp blob gốc và audit:59; JSON canonical; PNG gốc render lại đúng hash `123e3718…`; PNG rerun đúng `c7152c01…` (§2.4).
7. **Giá trị 100.0% không tái lập được dưới setup hiện tại:** 2/2 rerun A/B cho 81.25%; T3 raw-only 2/2 lần (thread mặc định và 1/1) cho 13/16 = 81.25%; audit:61 xác nhận "do not reproduce the original 100% raw-inversion baseline".
8. **Khác biệt giữa hai cấu hình thread đã thử trong môi trường/cache hiện tại không tạo khác biệt:** T3 cho cùng 13/16, cùng per-task `pred_id`, `gold_rank`, runner-up, mọi score/margin (max delta 0.0), strict JSON/`--verify-only` OK (§2.5). Đây là loại trừ có phạm vi cho 2 cấu hình đã thử, không loại trừ mọi cấu hình môi trường lần chạy gốc.

### 6.3. Chưa kiểm được / còn mở (blocker)

1. **Môi trường gốc / BLAS / số thread (giả thuyết a):** T3 đã kiểm 2 cấu hình thread trong môi trường/cache hiện tại (mặc định toàn bộ biến thread `null` vs `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`) và cả hai cho kết quả per-task giống hệt nhau; tuy nhiên không có env record, version Python/numpy/OpenBLAS, thread vars, `TMPDIR`, argv của lần chạy 16/12, chưa quét ma trận thread/BLAS/hardware rộng hơn 2 cấu hình đã thử, nên chưa loại trừ được ảnh hưởng của môi trường lần chạy gốc.
2. **Input gốc / cache gốc (giả thuyết b):** artifact không có manifest; cache hiện tại mtime 14–15/12 trước artifact và khớp manifest audit; T3 JSON xác nhận các input raw block dùng (`tokenizer`, `model`, `matched`, UCB script, JKO engine) khớp cache/script hiện tại. Tuy nhiên không có bằng chứng hash tại runtime 16/12; không loại trừ được cache gốc khác (model/tokenizer/matched3/3 embeddings) hoặc TMPDIR khác đã mất.
3. **Mã runtime gốc (giả thuyết c):** git chỉ có initial commit tại `2026-12-16 07:39:24` sau artifact mtime `07:39:23.954`; script mtime `07:38:04.166` nằm trong khoảng chạy suy ra; checkpoint mtime `07:34:02.130` trước khoảng chạy suy ra; không có log/pre-commit snapshot → không chứng minh được byte code chạy lúc 07:36–07:39 trùng bản commit.
4. **Artifact sai hay không (giả thuyết d):** không có bằng chứng trực tiếp chứng minh artifact bị làm sai, cũng không chứng minh nó đúng; bất thường mtime là quan sát gián tiếp, không đủ quy kết. T3 hiện tại (2 lần raw-only, cache hiện tại) đều cho 13/16 = 81.25%, nhưng không có log/console, input manifest, env, per-item scores gốc của lần chạy 16/12.
5. **Per-item hits/margins gốc:** T3 JSON hiện có per-item cho cache hiện tại (3 miss index 8/10/12 margins `-0.024848`/`-0.001835`/`-0.012790`; hit gần nhất index 11 `+0.006668`; mean margins `+0.054042` trên hits và `+0.041442` trên toàn bộ; §2.5), nhưng artifact gốc không lưu per-item/logits/margins của lần chạy 16/12, nên không so sánh trực tiếp được 3 task khác biệt giữa 16/16 và 13/16.
6. **Phạm vi T3:** T3 chỉ tính raw direct-slot block (không train, không scrubbed/L29, không PNG), mỗi cấu hình thread 1 lần chạy; file xác nhận thread=1 nằm ở temp ngoài repo `/data/user/0/ai.antigem/files/usr/tmp/opencode/c15_confirm_threads1.json` (SHA-256 `403ffdd8…`), không phải external replication.
7. **Tính bất biến của mtime:** mtime/ctime không phải log bất biến; có thể bị ảnh hưởng bởi copy/restore/chỉnh đồng hồ; báo cáo chỉ ghi nhận quan sát, không dùng mtime để khẳng định hành vi sửa đổi.

### 6.4. Trạng thái claim và privacy

- Giá trị 0.0% sau redaction là kết quả của việc code **zero trực tiếp slot chủ thể bị kiểm tra** (`h_scrub[: subj_pos + 1] = 0.0`, script dòng 522–524; audit:63) rồi đo lại trên cùng probe direct-slot; đây **không** phải bảo đảm privacy tổng quát, không chống được kênh khác hay attacker khác.
- Không có cơ sở để nâng raw inversion (100.0% hay 81.25%) thành claim mới/headline mới; T3 JSON ghi `kind="internal_diagnostics_not_claim"` và `status_note` nêu external independent reproductions = 0, expert review = 0, security audit = 0, Phase 0 incomplete; không thay đổi external counts (external reproductions = 0, expert review = 0, security audit = 0); Phase 0 vẫn chưa hoàn tất.
- `CLAIMS.md:39` hiện vẫn ghi "split privacy **100% → 0%** direct slot inversion" trong khi README UCB (HEAD, `README.md:23`) đã ghi rõ discrepancy chưa giải quyết và giới hạn direct-slot probe; đây là điểm owner cần xem xét cập nhật (đề xuất ở §7), **không tự sửa** trong phạm vi T2.

---

## 7. Đề xuất cho owner (`@song-nguyet`)

1. **Giữ nguyên và tách riêng các bằng chứng:** tiếp tục lưu artifact gốc `artifacts/neuralesebench_v2_telemetry.json` (`8ca8349a…`, 16/12), 2 rerun `…_rerun_20261224_a.json` (`e42da78e…`), `…_b.json` (`631dfe10…`), và T3 diagnostic (`bench/diagnose_c15_raw_inversion.py` hash `db05ae5d…`, test `f88f7d39…`, JSON `eaec7645…`) ở các file riêng như hiện tại; không gộp, không ghi đè, không chọn một giá trị thay thế giá trị kia; không sửa artifact/T3 output bằng tay. Khi trích dẫn C15, luôn nêu: gốc 100.0% (16/12, không tái lập), rerun A/B 81.25%, và T3 raw-only hiện tại 81.25% (cache hiện tại), kèm nhãn "cause unresolved / author-run internal / not external replication".
2. **Không nâng privacy claim:** giữ nguyên giới hạn "direct-slot probe sau khi zero slot bị kiểm tra"; không dùng 0.0% để tuyên bố privacy tổng quát; không tạo claim/headline mới từ raw inversion 100% hay 81.25%.
3. **Cập nhật `CLAIMS.md` C15 sau khi owner duyệt:** rà soát dòng 39 để tránh mâu thuẫn với audit/README: ghi rõ raw baseline gốc 100.0% không tái lập được (rerun A/B đầy đủ 81.25%; T3 raw-only trên cache hiện tại 2 lần đều 13/16 = 81.25%), nguyên nhân chưa giải quyết, và 0.0% chỉ giới hạn ở direct-slot probe; giữ trạng thái `measured (internal)` và external counts 0/0/0, Phase 0 chưa hoàn tất.
4. **Thêm input/provenance manifest cho mọi lần chạy tương lai (không chạy lại train trong đợt này):** ghi vào artifact hoặc sidecar JSON tối thiểu:
   - hash SHA-256 + kích thước + đường dẫn của 6 cache input (tokenizer, model weights, matched3, 3 embedding `.npy`) và `TMPDIR`;
   - hash SHA-256 của script UCB và 3 module JKO được import (lý tưởng nhất là log hash ngay đầu process);
   - git commit/dirty status của UCB và JKO;
   - môi trường: Python, numpy, OpenBLAS/LAPACK version + config, `OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS`/các biến thread, hardware/affinity, argv đầy đủ, timestamp start/end wall-clock + monotonic;
   - lưu nguyên stdout/stderr console log kèm artifact.
5. **Ghi per-item scores cho split privacy:** T3 đã làm mẫu per-item cho raw direct-slot probe; đề xuất mở rộng cho pipeline đầy đủ tương lai (hoặc file diagnostic riêng): 16 dòng per-task gồm task id, subject token, candidate vocab hash/size, `raw_hit`, `scrub_hit`, rank/score của subject token, top-1/top-5 candidate và margin (chênh lệch top1–top2) cho cả raw/scrub/L29; như vậy các lần sau có thể so sánh từng task thay vì chỉ % tổng.
6. **Đối chiếu T3 đã hoàn tất; nếu muốn kiểm sâu hơn:** báo cáo này đã đối chiếu T3 (13/16 = 81.25%, per-task, thread mặc định vs 1/1 giống hệt, `--verify-only` OK, test 37/1 skip). Đề xuất owner coi T3 là internal diagnostic raw-only, không phải external reproduction/new claim. Nếu cần định lượng độ nhạy rộng hơn, có thể chạy ma trận offline có kiểm soát (các mức thread 1/2/4/8, biến BLAS khác, phiên bản Python/numpy/OpenBLAS/hardware nếu có), ghi manifest từng lần; nhưng không kỳ vọng tái tạo log/input gốc và không sửa T3 output thủ công.
7. **Lưu bằng chứng vật lý cho tương lai:** tạo snapshot read-only hoặc manifest hash cho cache đã đóng băng (`/usr/tmp/smollm2_safetensors_cache`, `/usr/tmp/cross_family_safetensors_v2`) để tránh cache bị ghi đè về sau; lưu bản copy script + env log cùng artifact; archive cả T3 script/test/JSON. File xác nhận thread=1 hiện nằm ở temp ngoài repo (`/data/user/0/ai.antigem/files/usr/tmp/opencode/c15_confirm_threads1.json`, SHA-256 `403ffdd8…`); nếu muốn giữ lâu dài, owner nên archive bản sao kèm hash (T2 không tự chép/sửa trong phạm vi này).
8. **Nếu muốn truy nguyên lần chạy 16/12:** tìm mọi terminal/IDE/agent log, backup/snapshot thiết bị hoặc shell transcript còn sót quanh 07:23–07:40 ngày 16/12 (đặc biệt log của process đã sinh artifact và lý do mtime script 07:38:04 / checkpoint 07:34:02); nếu không còn, ghi nhận vĩnh viễn trạng thái "unresolved provenance" thay vì suy đoán.

---

## 8. Giới hạn của báo cáo

- **Bản chất bằng chứng:** đây là kiểm toán nội bộ trên bằng chứng do tác giả tạo; **external independent reproductions = 0**, **expert review = 0**, **security audit = 0**, **Phase 0 chưa hoàn tất**. Rerun A/B là author-run/self-reported, không phải external replication (`REPRODUCTION_AUDIT_2026-12-24.md:4,8,42,80`; `docs/company/brief-2026-12-26.md:19,62`). T3 là internal offline diagnostic (`kind="internal_diagnostics_not_claim"`, `status_note` nêu external counts 0/0/0/Phase 0 incomplete), cũng không phải external replication hay new claim.
- **Không tái huấn luyện, không tải mạng, không GPU:** T2 không chạy lại 8 epoch và không tự chạy lại full recomputation của T3; T2 chỉ kiểm hash, strict JSON, `--verify-only`, test suite (37 test, 1 skip integration có gate) và đọc/so sánh file xác nhận T3 tạo. Kết quả per-task/margin trong báo cáo là trích từ T3 JSON cho **cache hiện tại**, không phải external replication. T3 là raw-only (không train, không scrubbed/L29, không PNG); độ ổn định thread chỉ được kiểm cho 2 cấu hình đã thử (mặc định và 1/1), mỗi cấu hình 1 lần, trong môi trường/cache hiện tại — không phải ma trận môi trường đầy đủ.
- **Không có log runtime gốc:** không có console/stdout, shell history liên quan (`.zsh_history` 52 bytes, không match), process trace hay pre-commit git history cho lần chạy 16/12. T3 không có log/input/manifest của lần chạy 16/12; các kết luận về (a), (b), (c), (d) do đó chỉ ở mức loại trừ phần có bằng chứng, phần còn lại là "chưa kiểm được".
- **Mtime chỉ là metadata:** suy luận thời gian ở §3.4 phụ thuộc giả định đồng hồ wall-clock ổn định và mtime phản ánh lần ghi cuối; copy/restore/clock adjustment có thể làm sai lệch. Báo cáo không khẳng định sửa tay hay làm sai artifact từ mtime.
- **Không suy diễn quá dữ liệu:** không chứng minh được artifact gốc đúng hay sai, không chứng minh được nguyên nhân 100% vs 81.25%, không kết luận về privacy tổng quát hay an ninh của hệ thống; 0.0% sau redaction chỉ là direct-slot probe sau khi zero slot bị kiểm tra (`python/run_neuralesebench_v2_and_split_privacy.py:522-528`; `REPRODUCTION_AUDIT_2026-12-24.md:63`). T3 hiện tại cho thấy 3 miss margin âm nhỏ (`-0.024848`, `-0.001835`, `-0.012790`) và 1 hit gần biên (`+0.006668`) trên cache hiện tại, nhưng không có margin/logits gốc nên không quy nguyên nhân.
- **File xác nhận T3 nằm ngoài repo:** `/data/user/0/ai.antigem/files/usr/tmp/opencode/c15_confirm_threads1.json` là file tạm, không được commit; tính bền vững phụ thuộc môi trường. Báo cáo ghi lại hash/kết quả đối chiếu; nếu cần bằng chứng lâu dài, owner nên archive bản sao (đề xuất §7).
- **Không nâng claim, không sửa file bảo vệ:** báo cáo không thay đổi `CLAIMS.md`, `REPRODUCTION_AUDIT_2026-12-24.md`, artifact/README/script `universal-cognitive-bus`, `jko-neuralese`, 3 file T3, file xác nhận ngoài repo hay các file modified/untracked khác của workstream khác; chỉ tạo/cập nhật file báo cáo này; không nâng C15 raw inversion thành claim/headline mới.

---

## 9. Phụ lục: lệnh tái kiểm nhanh (read-only)

Các lệnh dưới đây là read-only. Nhóm 1–5 dùng đường dẫn sibling repo nên chạy từ `/data/user/0/ai.antigem/files/home/projects`; nhóm 6 dùng đường dẫn trong repo nên chạy từ `/data/user/0/ai.antigem/files/home/projects/song-nguyet.github.io`:

```bash
# 1) Hash & thời gian 3 artifact + script + checkpoint + PNG
sha256sum universal-cognitive-bus/artifacts/neuralesebench_v2_telemetry.json \
          universal-cognitive-bus/artifacts/neuralesebench_v2_telemetry_rerun_20261224_a.json \
          universal-cognitive-bus/artifacts/neuralesebench_v2_telemetry_rerun_20261224_b.json \
          universal-cognitive-bus/python/run_neuralesebench_v2_and_split_privacy.py \
          universal-cognitive-bus/artifacts/multi_slot_3llm_cognitive_bus_v6.safetensors \
          universal-cognitive-bus/assets/ucb_neuralesebench_v2_telemetry.png \
          universal-cognitive-bus/assets/ucb_neuralesebench_v2_telemetry_rerun_20261224.png
stat -c '%n | size=%s | mtime=%y | ctime=%z' \
  universal-cognitive-bus/python/run_neuralesebench_v2_and_split_privacy.py \
  universal-cognitive-bus/artifacts/neuralesebench_v2_telemetry.json \
  universal-cognitive-bus/artifacts/multi_slot_3llm_cognitive_bus_v6.safetensors \
  universal-cognitive-bus/assets/ucb_neuralesebench_v2_telemetry.png

# 2) Git history & integrity UCB
git -C universal-cognitive-bus log --format='%H %aI %s'
git -C universal-cognitive-bus log --all --full-history --oneline -- \
  artifacts/neuralesebench_v2_telemetry.json python/run_neuralesebench_v2_and_split_privacy.py
git -C universal-cognitive-bus diff --stat 3a164df..HEAD -- \
  python/run_neuralesebench_v2_and_split_privacy.py artifacts/neuralesebench_v2_telemetry.json
git -C universal-cognitive-bus fsck --full --unreachable --no-reflogs
git -C universal-cognitive-bus status --porcelain=v1
git -C universal-cognitive-bus hash-object python/run_neuralesebench_v2_and_split_privacy.py
git -C universal-cognitive-bus rev-parse 3a164df:artifacts/neuralesebench_v2_telemetry.json
git -C universal-cognitive-bus show 3a164df:artifacts/neuralesebench_v2_telemetry.json | sha256sum

# 3) Git history JKO & module hashes
git -C jko-neuralese rev-parse HEAD
git -C jko-neuralese status --porcelain=v1
git -C jko-neuralese log --format='%H %ad %s' --date=iso -- \
  python/full_30layer_latent_cot_benchmark.py \
  python/train_cross_family_safetensors_bridge.py \
  python/train_smollm2_30layer_latent_cot.py
git -C jko-neuralese log --since='2026-12-15 00:00:00 +0700' \
  --until='2026-12-26 23:59:59 +0700' --format='%H %ad %s' --date=iso

# 4) Cache hash/mtime (6 input chính)
sha256sum \
  /data/user/0/ai.antigem/files/usr/tmp/smollm2_safetensors_cache/tokenizer.json \
  /data/user/0/ai.antigem/files/usr/tmp/smollm2_safetensors_cache/model.safetensors \
  /data/user/0/ai.antigem/files/usr/tmp/cross_family_safetensors_v2/matched3_16384.json \
  /data/user/0/ai.antigem/files/usr/tmp/cross_family_safetensors_v2/qwen25_05b_emb_16384.npy \
  /data/user/0/ai.antigem/files/usr/tmp/cross_family_safetensors_v2/gpt2_768d_f32_16384.npy \
  /data/user/0/ai.antigem/files/usr/tmp/cross_family_safetensors_v2/smollm2_135m_emb_16384.npy

# 5) Bản copy tạm & TMPDIR rerun
stat -c '%n | %s | %y' \
  /data/user/0/ai.antigem/files/usr/tmp/universal_cognitive_bus_c15_repro_20261224_a/{README.md,python/run_neuralesebench_v2_and_split_privacy.py,artifacts/neuralesebench_v2_telemetry.json,artifacts/multi_slot_3llm_cognitive_bus_v6.safetensors,assets/ucb_neuralesebench_v2_telemetry.png}
ls -la /data/user/0/ai.antigem/files/usr/tmp/c15_repeat_20261224_a \
       /data/user/0/ai.antigem/files/usr/tmp/c15_repeat_20261224_b

# 6) T3 diagnostic: hash, verify-only, test và đối chiếu file xác nhận thread=1
sha256sum bench/diagnose_c15_raw_inversion.py \
          bench/test_diagnose_c15_raw_inversion.py \
          docs/company/c15_raw_inversion_diagnostic_2026-12-26.json
stat -c '%n | %s | %y' \
  bench/diagnose_c15_raw_inversion.py \
  bench/test_diagnose_c15_raw_inversion.py \
  docs/company/c15_raw_inversion_diagnostic_2026-12-26.json
PYTHONDONTWRITEBYTECODE=1 python3 bench/diagnose_c15_raw_inversion.py \
  --verify-only docs/company/c15_raw_inversion_diagnostic_2026-12-26.json
PYTHONDONTWRITEBYTECODE=1 python3 bench/test_diagnose_c15_raw_inversion.py

# File xác nhận T3 nằm ngoài repo (tạm thời; kiểm nếu còn tồn tại)
sha256sum /data/user/0/ai.antigem/files/usr/tmp/opencode/c15_confirm_threads1.json
PYTHONDONTWRITEBYTECODE=1 python3 bench/diagnose_c15_raw_inversion.py \
  --verify-only /data/user/0/ai.antigem/files/usr/tmp/opencode/c15_confirm_threads1.json
```

_Lưu ý cuối: T3 đã hoàn tất và được đối chiếu tại §2.5 (13/16 = 81.25%; thread mặc định và 1/1 cho kết quả per-task giống hệt, max delta 0.0; strict JSON/verify-only OK; test 37/1 skip integration). T3 chỉ xác nhận phép đo raw-only trên cache hiện tại, không tái lập 100.0% gốc và không chứng minh nguyên nhân lịch sử; kết luận của báo cáo vẫn là **CHƯA GIẢI QUYẾT**. Không nâng C15 raw inversion thành claim mới hay external reproduction._
