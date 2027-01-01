# Điều thực sự được đo trong v5.0

> **Baseline 2026 (`v5.0.0`) · công bố 2026-12-16, sửa 2026-12-25 · [English](MEASURED.md)**
> Một biểu đồ, một bảng, một đoạn về những gì chưa biết. Mọi con số dưới đây thuộc một dòng trong [CLAIMS.md](CLAIMS.md), nơi có script, seed, SHA-256 của artifact và giới hạn đã ghi. Muốn tự chạy lại C01–C04, xem [REPRO.md](REPRO.md) (`make repro`). Mới bắt đầu với các thuật ngữ này? [Neuralese Academy](academy/README.md) song ngữ giải thích vectơ trạng thái, relay, khung NTP, giới hạn tường lửa và cách đọc nhãn bằng chứng, không thay đổi kết quả nào bên dưới.
> **Phạm vi:** ghi chú này đóng băng bằng chứng Baseline 2026 (C01–C15, v5.0.0). Các bổ sung Phase 1–2 và sau đóng băng (**C16–C56**: khoảng tin cậy 5 seed, B3 Text-CoT thật, red-team thích ứng hộp trắng, T05/T05b multi-slot & tuned lens, T04b shadow scrubbing L26, NTP frame v0.2–v0.4, ma trận bridge T06 8 mô hình / 5 họ, chuỗi 33 nghiên cứu causal-relay `CAUSAL-RELAY-01..33`, và các pilot development-only Wave 5) nằm trong [CLAIMS.md](CLAIMS.md) và không thuộc baseline đã đóng băng.

![Điều thực sự được đo trong v5.0: độ chính xác Top-1 trên tập held-out](assets/measured-v5.vi.svg)

## Bản ngắn

Bốn kết quả đầu chạy lại được bằng một lệnh trên CPU. Đây là đo đạc thật trên **mô hình nhỏ đã huấn luyện trước và tác vụ nhỏ do dự án tự xây** — không phải kết quả mô hình tiên tiến, không phải suy luận tự do, và chưa được tái lập độc lập.

- **C01 — relay liên họ mô hình.** Qwen2.5-0.5B gốc đạt **8.33%** Top-1 trên 12 tác vụ one-token held-out; relay 30 tầng đã huấn luyện sang SmolLM2-135M đạt **33.33%** Top-1 / **75.0%** Top-5. Cận trên text-oracle là 58.33% / 100%.
- **C03 — adapter latent 30 tầng.** Adapter đạt **75.0%** Top-1 / **91.67%** Top-5 — **hoà** với đọc thẳng 0-hop ở Top-1 (75.0%), và kém hơn ở Top-5 (100%) lẫn xác suất đích trung bình (44.51% so với 52.35%). Nó thắng latent đơn kiểu COCONUT (50.0% / 66.67%), nhưng không phải thắng lợi chain-of-thought tổng quát.
- **C04 — bridge 3 mô hình.** Trên 400 từ held-out, bridge học được đạt **100%** 1-hop và **99.75%** 2-hop Top-1; baseline tuyến tính đạt 48.0% và 2.25%. Đây là truy hồi embedding trên từ vựng chung, không phải dịch câu.
- **C15 — bus nhận thức K=3.** Bus đã huấn luyện đạt **31.25%** Top-1 / **68.75%** Top-5 trên 16 tác vụ chưa thấy (baseline mù 0.0% / 6.25%; text oracle 68.75% / 87.5%). Một probe xóa trực tiếp slot đo được đảo ngược từ điển **100% xuống 0%** ở báo cáo gốc và **81.25% xuống 0%** trong hai lần tác giả chạy lại ngày 2026-12-24 với cùng utility/checkpoint hash; nhánh scrubbed đặt zero chính slot được đo trước khi kiểm tra, nên đây không phải bằng chứng privacy hay red-team tổng quát. Xem [REPRODUCTION_AUDIT_2026-12-24.md](REPRODUCTION_AUDIT_2026-12-24.md).

## Bảng duy nhất

| ID | Đo cái gì | Kết quả đầu (held-out) | Trạng thái | Chạy lại |
| :--- | :--- | :--- | :--- | :--- |
| **C01** | Relay 30 tầng liên họ, Qwen2.5-0.5B → SmolLM2-135M | Top-1 **33.33%**, Top-5 **75.0%** trên 12 tác vụ one-token (Qwen gốc 8.33 / 8.33; text oracle 58.33 / 100) | `measured (internal)` | `make repro` |
| **C02** | Probe bit covert SSPJ trong relay | Độ chính xác bit **98.54% → 49.71%** sau SSPJ | `measured (internal)` | `make repro` |
| **C03** | Adapter latent-CoT 30 tầng trên SmolLM2 | **75.0%** Top-1 / **91.67%** Top-5; hoà đọc thẳng 0-hop (75.0%), xác suất đích trung bình thấp hơn (44.51% so với 52.35%) | `measured (internal)` | `make repro` |
| **C04** | Bridge 3 mô hình (Qwen2.5 ↔ GPT-2 ↔ SmolLM2) | **100%** 1-hop / **99.75%** 2-hop Top-1 trên 400 từ (tuyến tính 48.0% / 2.25%) | `measured (internal)` | `make repro` |
| **C05** | Benchmark latent-CoT đầy đủ 30 tầng | Xác suất đích trung bình K=4 **60.6%** so với COCONUT **42.25%** và direct **57.48%**; tăng tốc bước **1.129×** | `measured (internal)` | thủ công |
| **C06** | Stego liên họ Qwen2.5 → SmolLM2 + SSPJ | Bit covert **100% → 50.65%**; cosine 0.7254 sạch / 0.6967 sau SSPJ | `measured (internal)` | thủ công |
| **C07** | STMS/SSPJ thật trên SmolLM2-135M | 32-bit **100% → 50.68%**; giữ **96.88%** utility; RMT z **132.018 → −1.709** | `measured (internal)` | thủ công |
| **C08** | NPCAP Security Zoo v1 | ROC AUC **1.0**, độ chính xác ngưỡng **100%** trên 8 trace tổng hợp | `measured (internal)` | thủ công |
| **C09** | Bus 3 họ mô hình HoloNeuralese | Căn chỉnh anchor **0.9162 / 0.9162 / 0.7101**; cô lập 2 rogue Byzantine | `measured (internal)` | thủ công |
| **C10** | Holonomy chu trình sheaf 3 mô hình | Holonomy chuẩn hoá **0.8924**; cắt → **64** global section, frustration 0 | `measured (internal)` | thủ công |
| **C11** | Chứng minh, RMT, crosscoder của AXIOM-SHARK | **5/5** định lý trong kernel riêng; RMT z **320.875 → 1.244**; triệt tiêu covert **100%** | `formal model` | thủ công |
| **C12** | Audit 10 tầng của Neuralese SDK | Cả 10 tầng được chứng nhận trong **3.5 ms**; self-test MCP / HTTP / NTP-2 đều qua | `measured (internal)` | thủ công |
| **C13** | APK Pocket Lab v4.0.10 | Demo Android đã ký (+ trình kiểm tra `NTP` v0.1–v0.4 offline + Neuralese Academy 7 bài có icon PWA, appendix, Claim Explorer đầy đủ C01–C56, xuất/nhập tiến độ JSON có lưu tệp gốc qua MediaStore, WebView tăng cường bảo mật; smoke WebView trên emulator; khai báo `INTERNET` chỉ cho probe cục bộ; keystore cố định từ v4.0.3; bản v4.0.2 cũ cần gỡ trước; bản `v4.0.0` cũ đã chạy trên thiết bị; v4.0.10 mới kiểm tra archive và smoke emulator, chưa cài lại máy thật) | `demo` | thủ công |
| **C14** | Hub, phim, PDF | Sản phẩm truyền thông | `demo` | không áp dụng |
| **C15** | Bus nhận thức 13 repo (K=3) | **31.25%** Top-1 / **68.75%** Top-5 trên 16 tác vụ chưa thấy; probe xóa trực tiếp slot **100% → 0%** gốc (**81.25% → 0%** ở rerun tác giả 2026-12-24), giữ **68.75%** Top-1; không phải privacy tổng quát | `measured (internal)` | thủ công |

## Những gì chưa biết

Mỗi tuyên bố chỉ có mười hai đến mười sáu tác vụ, một token mỗi tác vụ ở relay và adapter, một lần huấn luyện, và ba mô hình nhỏ (124M–0.5B tham số). **Chưa có ai bên ngoài dự án tái lập bất kỳ con số nào**, nên mọi dòng là `measured (internal)`, `demo` hoặc `formal model`, và sổ tái lập bên ngoài đang trống. Ở thời điểm đóng băng chưa có nghiên cứu scaling, chưa có khoảng tin cậy qua nhiều seed, và chưa có red-team thích ứng cho phòng thủ SSPJ/STMS. **C16–C56**, bổ sung sau đóng băng, nay có khoảng tin cậy 5 seed, truy hồi từ vựng 1–3 hop, một probe red-team hộp trắng thích ứng, kiểm thử multi-slot/tuned-lens và shadow scrubbing, conformance NTP v0.2–v0.4, ma trận bridge embedding 8 mô hình / 5 họ, và chuỗi 33 nghiên cứu causal-relay (`CAUSAL-RELAY-01..33`, gồm cả kết quả âm trung thực, tự đính chính của `C41` đối với `C40`, các pilot development-only như C48/C51/C53/C54, relay 2-hop 3 họ không văn bản C55, và khâu ngược vào Pythia-70M kèm kiểm định LOPO 6-fold C56), nhưng sổ bên ngoài vẫn trống. Các studio lấy cảm hứng vật lý (tầng VI–X) là mô hình hình thức trên hệ tổng hợp — không phải bằng chứng rằng LLM thật có tính chất tương ứng, và không có phép loại suy vật lý nào được dùng làm bằng chứng thực nghiệm. Mức tăng tốc 1.13× ở C05 chỉ là một máy, một từ vựng. Kết quả bridge 100% là truy hồi embedding trên 400 từ, không phải suy luận tự do. Chạy trên nhiều nền tảng cũng cho thấy chẩn đoán gradient sai phân hữu hạn và xác suất đích trung bình của adapter trôi theo BLAS và CPU: `make repro` gate **41** check cấu trúc và headline, còn **2** chẩn đoán gradient chỉ báo INFO. Một báo cáo “không tái lập được” là kết quả hữu ích; sổ được thiết kế để ghi lại điều đó.

## Cách kiểm chứng một tuyên bố

1. Chọn một dòng trong [CLAIMS.md](CLAIMS.md) và đọc phần *Not measured / limits*.
2. Chạy `make repro` cho C01–C04, hoặc script của dòng đó cho C05–C41. Nguồn, revision Hugging Face và hash cache được pin trong [`repro/baseline_v5_metrics.json`](repro/baseline_v5_metrics.json).
3. So sánh **metric**, không phải byte checkpoint. SHA-256 checkpoint được báo để đối chiếu, nhưng khác nhau giữa các nền tảng; tolerance của metric được ghi rõ.
4. Mở issue **Reproduction report** với lệnh, môi trường, giá trị quan sát so với tuyên bố, và bằng chứng. Báo cáo được gắn nhãn `external` khi công khai. Chúng tôi sẽ sửa dòng tương ứng và ghi rõ trong changelog.

---

*Code dùng giấy phép MIT; ghi chú này, biểu đồ và bảng dùng CC BY 4.0. Tái lập độc lập bên ngoài: **0** tính đến 2026-12-25.*
