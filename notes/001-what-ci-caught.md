# Neuralese Note #1 — What CI caught that my phone could not

*Published 2026-12-16 · [Tóm tắt tiếng Việt](#tóm-tắt-tiếng-việt) · Baseline 2026 (`v5.0.0`)*

A green run on my own machine is not a reproduction. On 15–16 December I built `make repro` for C01–C04, watched it pass on an Android ARM64 phone, then pushed it to GitHub Actions and watched the x86_64 job fail twice. Both failures were real. Neither was a crash in the training code.

## Failure 1 — a hidden platform dependency in the renderer

All three scripts finished training, wrote their artifact JSON and checkpoint, and then crashed while drawing the summary PNG. They hard-coded `/system/fonts/DroidSans-Bold.ttf`, a path that exists on Android and does not exist on a Linux runner.

The tempting fix is to edit the released script. That would have changed the bytes under test and broken the pinned-source hash — the harness would no longer be reproducing the released artifact. Instead, the harness now injects a small `sitecustomize.py` that remaps the missing Android font paths to DejaVu/Liberation. The render is cosmetic; the metrics and the checkpoint are untouched. CI prints `[setup] Android display font absent; telemetry PNGs use a local fallback font` and continues.

## Failure 2 — hardware-sensitive numbers

The x86_64 runner reproduced the bridge (18/18 checks) and every relay headline metric. Three diagnostics disagreed:

| Check | Android ARM64 (author) | x86_64 CI, run A | x86_64 CI, run B |
| :--- | ---: | ---: | ---: |
| Adapter trained mean target probability | 44.51% | 43.71% | 43.71% |
| Adapter gradient relative L2 | 0.015833 | 0.035333 | 0.023869 |
| Relay gradient relative L2 | 0.112337 | 0.084050 | 0.087386 |

The two CI runs on the **same** platform also differ, so this is not a clean “Linux value” versus “Android value”. Finite differences amplify BLAS and floating-point-path differences, and the trained probability drifts at roughly the one-point level.

## What changed, and what did not

- The two finite-difference gradient diagnostics became **INFO**: still reported, no longer gating.
- The adapter mean-target check received a documented **±1.0 point** tolerance.
- **41 checks still gate** the result. No structural check and no other headline metric was relaxed.
- The C03 claim was not “44.51% exactly”. It was “the adapter ties direct 0-hop on Top-1 and stays below it on mean target probability”. Both 43.71% and 44.51% satisfy that comparison.

The next CI run passed **3/3 runs, 41/41 gating checks, 2 INFO**. That is a better baseline than the one I had the day before.

## The rule I am keeping

If a number can change with the machine, say so in the ledger **before** someone else discovers it. A clean “this did not reproduce” is a useful result; a silently widened tolerance is not. The full policy is in [REPRO.md](../REPRO.md), the affected rows are in [CLAIMS.md](../CLAIMS.md), and the plain-language summary is in [What is actually measured in v5.0](../MEASURED.md).

---

## Tóm tắt tiếng Việt

Một lần chạy xanh trên máy mình không phải là tái lập. Khi đưa `make repro` lên GitHub Actions x86_64, CI bắt được hai lỗi thật:

1. **Phụ thuộc nền tảng ẩn trong khâu vẽ ảnh.** Ba script huấn luyện xong, ghi artifact và checkpoint, rồi crash vì hard-code font Android `/system/fonts/DroidSans-Bold.ttf` — có trên điện thoại, không có trên Linux. Cách sửa là một font shim nhỏ ở harness, **không sửa source đã pin**, nên byte đang được kiểm chứng vẫn nguyên vẹn.
2. **Con số nhạy với phần cứng.** Xác suất đích trung bình của adapter là 43.71% thay vì 44.51%; gradient sai phân hữu hạn thay đổi ngay giữa hai lần chạy x86_64 (0.0239–0.0353). Đã đánh dấu 2 gradient check là **INFO**, nới tolerance mean-target của adapter lên **±1.0 điểm**, và ghi rõ trong `CLAIMS.md` / `REPRO.md`. **41 check còn lại vẫn gate**; kết luận C03 không đổi vì 43.71% vẫn thấp hơn direct 0-hop 52.35%.

Bài học: nếu một con số có thể đổi theo máy, hãy nói ra trước khi người khác phát hiện. Một báo cáo “không tái lập được” là kết quả hữu ích; một tolerance bị nới lặng lẽ thì không.

---

*Note #1 of the Neuralese Notes series. Code MIT; text CC BY 4.0. External independent reproductions: 0 as of 2026-12-16.*
