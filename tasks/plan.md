# Implementation Plan: Voice Agent

## Overview
Xây theo [SPEC.md](../SPEC.md): trợ lý giọng nói. Bạn nói (push-to-talk) → chuỗi lọc DSP (band-pass → spectral subtraction → noise gate) → STT bằng Gemini (key của người dùng; bỏ Whisper từ Task 23) → DeepSeek Flash trong graph LangGraph + tools (DSP, ghi chú, mở app/web có xác nhận bằng `interrupt()`) → in câu trả lời ra màn hình (agent không nói). Có thêm script đánh giá SNR + STOI. Task chi tiết nằm trong [todo.md](todo.md). Phân công và quy trình Git nằm trong [CONTRIBUTING.md](../CONTRIBUTING.md): **A (Windows)** làm Task 0, 3, 5–6b, 13–17; **B (Ubuntu)** làm Task 7–12 (7–10 đã xong).

## Architecture Decisions
- **Task 0 trước hết.** `SPEC.md` và `CONTRIBUTING.md` đang bị `.gitignore` chặn, nên B chưa có hợp đồng `Pipeline`. Phải đưa lên repo trước khi làm tiếp.
- **Rủi ro giọng nói làm trước agent (Phase 2).** `faster-whisper` chưa chắc cài được trên Python 3.13/Windows. Task 6 kiểm tra ngay đầu task.
- **Lát dọc "nói → thấy chữ" (Task 5–6).** Thu câu nói + monitor + STT + in transcript chạy end-to-end trước khi có agent.
- **STT là hàm `transcribe(wav_bytes) -> str` truyền vào.** Whisper và Gemini chỉ khác hàm tạo, nên Task 6b chỉ thêm backend và cờ, không đụng vòng chính.
- **Agent xây dần theo graph:** tool thuần (13, 14) → graph `llm ↔ tools` (15) → node `confirm` + `interrupt()` (16) → vòng chính (17). Mỗi bước test được bằng model giả.
- **Spike DeepSeek + LangGraph ở đầu Task 15**, trước khi viết graph: chốt tên model, đường import, tool calling thật.
- **Xác nhận nằm ở node riêng, không nằm trong tool.** Resume `interrupt()` chạy lại node từ đầu. Tool nằm sau `interrupt()` sẽ chạy 2 lần.
- **`actions.py` không phụ thuộc LangGraph.** Test bảo mật (allowlist, URL scheme, path traversal) chạy độc lập.
- **`Pipeline` là điểm hội tụ duy nhất.** Realtime, đánh giá và agent đều dùng cùng một `Pipeline`.
- **Phụ thuộc ngoài truyền vào dưới dạng tham số** (client Gemini, model chat, out, ask_yes_no, Popen, webbrowser). Import thư viện nặng hoặc có thể thiếu (`google.genai`, `tkinter`) nằm trong hàm, để test xanh trên Ubuntu.
- **TDD mỗi task:** viết test đỏ → code tối thiểu cho xanh → dọn.
- **Linux chỉ khác ở bảng app (Phase 6).** Mọi phần khác đã dùng thư viện đa nền tảng. Không thêm lớp trừu tượng theo hệ điều hành: `ALLOWED_APPS = WINDOWS_APPS if sys.platform == "win32" else LINUX_APPS`.
- **GUI làm theo 2 lát dọc (Phase 7):** Task 21 = cửa sổ chat chạy được end-to-end (nói → chữ → agent → y/n); Task 22 = thêm thanh mức âm + spectrogram. Lát 1 dùng được ngay dù chưa có lát 2.
- **GUI chỉ thay vòng `input()`.** Phần dựng phiên (Pipeline, stream, STT, graph, transcript, ghi WAV khi thoát) dùng chung với CLI. Logic có thể test (`TurnBridge`, `spectrum_column`) không import tkinter.

## Dependency Graph
```
helpers ── BandPass ── Pipeline/Params/Meters ──┬── audio.py: stream + ghi WAV phiên            (xong)
                                                ├── NoiseGate, SS, smoothing, minstat           (xong, B)
                                                ├── scripts/evaluate.py (11) ── đánh giá (12)   (B)
                                                ├── monitor + thu câu nói (5) ── Whisper STT (6) ── Gemini STT + --stt (6b) ──┐
                                                └── tool DSP (13) ── graph llm↔tools (15) ──┐                                  │
actions.py + describe_action (14) ──────────────────────────────────── node confirm (16) ──┴── handle_turn + vòng chính (17) ◄┘
                                                                                                         │
audit fixes (18) ── bảng app theo hệ (19) ── nghiệm thu Ubuntu (20, B)                                    │
                                 └── GUI chat + nút nói + y/n (21) ◄────────────────────────────────────┘
                                          └── thanh mức âm + spectrogram (22)
```

Thứ tự tiếp theo: `19 → 21 → 22` (A); `20` (B) làm ngay sau 19. GUI kiểm tay trên Ubuntu cần 19 xong.

Thứ tự của A: `0 → 5 → 6 → 6b → 14 → 13 → 15 → 16 → 17`. Task 14 không phụ thuộc gì, có thể làm sớm hơn nếu bị chặn ở Phase 2.

## Task List

### Phase 0: Đồng bộ spec
- [ ] Task 0: Đưa SPEC lên repo (bỏ chặn trong `.gitignore`, PR cho B duyệt)

### Phase 1: Nền tảng + đường realtime
- [x] Task 1: Khung dự án và hàm đo
- [x] Task 2: BandPass + Pipeline tối thiểu
- [ ] Task 3: Chạy realtime micro → tai nghe + ghi WAV — code + test xong, chờ nghe thử

### Checkpoint 1: Nghe được trực tiếp, 0 underrun trong 2 phút

### Phase 2: Giọng nói
- [-] Task 4: ~~TTS giọng Việt~~ — bỏ, agent chỉ in chữ (SPEC Assumption 6)
- [x] Task 5: Monitor bật/tắt + thu câu nói theo lượt (+ cờ `--all-filters`)
- [x] Task 6: Whisper STT + vòng "nói → thấy chữ"
- [x] Task 6b: Gemini STT + cờ `--stt`

### Checkpoint 2: Nói → thấy đúng chữ (Whisper ≤ 5 s/câu 5 s)

### Phase 3: Bộ lọc khử ồn (B, xong)
- [x] Task 7: NoiseGate
- [x] Task 8: SpectralSubtractor, chế độ calibrate
- [x] Task 9: Làm mượt gain
- [x] Task 10: Ước lượng ồn minstat

### Checkpoint 3: Cả chuỗi lọc chạy realtime < 2 ms/khối, STT vẫn đúng khi bật quạt

### Phase 4: Đánh giá (B)
- [x] Task 11: `scripts/evaluate.py`
- [x] Task 12: Thu dữ liệu, chạy đánh giá, ghi README

### Checkpoint 4: Tiêu chí 8, 9 của spec đạt (hoặc được bạn duyệt chỉnh)

### Phase 5: Agent (LangGraph + DeepSeek)
- [x] Task 14: Hành động ngoài (`actions.py` + `describe_action`)
- [x] Task 13: Tool DSP cho agent
- [x] Task 15: Graph `llm ↔ tools` + spike DeepSeek
- [x] Task 16: Node `confirm` + `interrupt()`
- [x] Task 17: `handle_turn` + vòng hội thoại đầy đủ
- [x] Task 18: Sửa lỗi từ ponytail audit (2026-11-12)

### Phase 6: Chạy trên Ubuntu 24.04
- [x] Task 19: Bảng app theo hệ điều hành (`WINDOWS_APPS` / `LINUX_APPS`) (A)
- [x] Task 20: Nghiệm thu trên Ubuntu: cài, pytest, Success Criteria 1, 2, 4 (B)

### Checkpoint 5: pytest xanh trên cả 2 hệ, 6 kịch bản chạy tay trên Ubuntu

### Phase 7: Giao diện Tkinter (`--gui`)
- [x] Task 21: `TurnBridge` + cửa sổ chat, nút giữ để nói, hộp y/n, cờ `--gui` (A)
- [ ] Task 22: Thanh mức âm + spectrogram trực tiếp trước/sau lọc (A)

### Phase 8: STT chỉ dùng Gemini
- [x] Task 23: Gỡ Whisper và cờ `--stt`; không có key thì chỉ gõ chữ (A)

### Phase 9: Giao diện web (`--web`, thay Tkinter)
Lát dọc như Phase 7: Task 24 chạy được end-to-end (gõ/nói → agent → y/n) trên trình duyệt; Task 25 thêm thanh mức âm + spectrogram; Task 26 gỡ Tkinter khi web đã đủ.
- [x] Task 24: `web.py` + trang chat: server stdlib, token, `WebSession`, nút nói, y/n, cờ `--web` (A)
- [x] Task 25: Thanh mức âm + spectrogram qua `/events` (A)
- [x] Task 26: Gỡ Tkinter (`--gui`, `gui.py`), nghiệm thu Success Criteria 10 trên web (A, B trên Ubuntu)
- [ ] Task 27: Chuẩn bị ship: gửi lại câu hỏi y/n cho tab mở lại, `.env.example`, CI 2 hệ (A)

### Checkpoint 6: Hoàn thành — toàn bộ Success Criteria 1–10 trong SPEC.md (tiêu chí 10 trên web sau Task 26)
Duyệt một phần 2026-11-12 (tiêu chí 1–7). Đóng 2026-12-07 theo lời bạn (chi tiết ở todo.md, Checkpoint 6).

## Risks and Mitigations
| Risk | Impact | Mitigation |
|---|---|---|
| `faster-whisper` cài lỗi trên Python 3.13/Windows | Med | Cài thử đầu Task 6, báo bạn trước khi đổi hướng. |
| Whisper `small` nhận dạng tiếng Việt kém hoặc chậm > 5 s | Med | Đo ở Task 6. Kém thì thử `medium`, so với Gemini ở Task 6b. |
| Đường import LangGraph / tên model DeepSeek khác hiểu biết hiện tại | Med | Đầu Task 15 đọc docs chính thức đúng bản cài, ghim phiên bản. |
| `ChatDeepSeek` + tool calling có lỗi riêng | Med | Spike gọi thật ở Task 15 trước khi viết graph. Đổi gói phải hỏi bạn. |
| Resume `interrupt()` làm tool chạy 2 lần | Med | `confirm` không tác dụng phụ; test 2 tool hành động trong một `AIMessage` (Task 16). |
| SS làm STT kém đi (paper ghi nhận SS làm tăng WER) | Med | Checkpoint 3 so sánh STT khi bật/tắt bypass, trên cả Whisper và Gemini. |
| Callback audio bị underrun do Python/GIL | Med | Meters đếm underrun. Callback không gọi mạng, không STT. Whisper chạy ở luồng chính. |
| Nhận dạng sai dẫn tới hành động sai | Med | Xác nhận y/n, danh sách cho phép, không shell, có test bảo mật. |
| Hằng số minstat / ngưỡng STOI không hợp với dữ liệu thật | Med | Task 12 có bước chỉnh, mọi thay đổi tiêu chí phải được bạn duyệt. |
| Tổng trễ một lượt vài giây | Low | Chấp nhận. In "đang nghe chữ…" và "đang nghĩ…". |
| Đường dẫn `gnome-calculator` trên Ubuntu là snap, không phải `/usr/bin` | Low | Task 19 hỏi B chạy `ls -l /usr/bin/gnome-calculator /snap/bin/gnome-calculator` trước khi chốt. |
| Widget Tkinter bị gọi từ luồng phụ → treo/crash | Med | `TurnBridge` (queue) là đường duy nhất từ luồng phụ; review Task 21 kiểm riêng điểm này. |
| Spectrogram làm luồng audio underrun | Med | Task 22 đo Meters 2 phút với cửa sổ mở, trên cả 2 hệ. |

## Open Questions
- Open Questions 1–7 trong SPEC.md vẫn mở. Câu 1 (tên model DeepSeek) chốt ở Task 15. Câu 6 (danh sách app) cần trả lời trước Task 14. Câu 7 (model Gemini STT) chốt ở Task 6b.
- Task 7–10 của B có vào `main` qua PR được duyệt không? Log chỉ có một commit thẳng trên `main`. Từ Task 11 nên đi đúng quy trình PR trong CONTRIBUTING.md.
