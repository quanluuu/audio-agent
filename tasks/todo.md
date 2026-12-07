# Todo: Voice Agent

Mỗi task theo TDD: viết test đỏ → code tối thiểu cho xanh → dọn code. Lệnh test chung: `python -m pytest -q`.

Hướng đã chốt: STT bằng Gemini (bỏ Whisper 2026-11-23, Task 23) → DeepSeek Flash trong graph LangGraph → in câu trả lời ra màn hình. Agent không nói (không TTS), không dùng Gemini Live.

## Phase 0: Đồng bộ spec

### Task 0: Đưa SPEC lên repo
**Mô tả:** `.gitignore` đang chặn `SPEC.md` và `CONTRIBUTING.md`, nên B chưa có hợp đồng `Pipeline` và hướng mới. Bỏ 2 dòng đó khỏi `.gitignore` (giữ `CLAUDE.md`). Sửa `CONTRIBUTING.md`: bảng phân công thêm Task 16, 17; mục Bí mật đổi sang `DEEPSEEK_API_KEY` (và `GEMINI_API_KEY` khi `--stt gemini`). Nhánh `spec-deepseek-langgraph`, PR cho B duyệt.

**Acceptance:**
- [x] `git ls-files` có `SPEC.md`, `CONTRIBUTING.md`; không có `CLAUDE.md`. (commit `6577b9b`)
- [ ] B duyệt PR. Mục "Giao diện `Pipeline`" khớp với code B đã viết.

**Verify:** `git ls-files SPEC.md CONTRIBUTING.md`; `python -m pytest -q`

**Dependencies:** None
**Files:** `.gitignore`, `SPEC.md`, `CONTRIBUTING.md`, `tasks/plan.md`, `tasks/todo.md`
**Scope:** XS

## Phase 1: Nền tảng + đường realtime

### Task 1: Khung dự án và hàm đo
**Mô tả:** Tạo package `voiceagent`, `requirements.txt`, `.gitignore`, cài dependency. Viết 4 hàm hỗ trợ trong `dsp.py`.

**Acceptance:**
- [x] `pip install -r requirements.txt` thành công trên Python 3.13 (numpy, scipy, sounddevice, google-genai, pystoi, pytest).
- [x] `rms_db`, `snr_db`, `add_noise(x, snr_db, seed)`, `mix_at_snr(clean, noise, snr_db)` đạt SNR mục tiêu trong 0.1 dB. `mix_at_snr` cắt hoặc lặp ồn cho bằng độ dài giọng.
- [x] `.gitignore` loại `out/`, `data/`, `.env`.

**Verify:** `python -m pytest -q tests/test_dsp.py`

**Dependencies:** None
**Files:** `requirements.txt`, `.gitignore`, `voiceagent/__init__.py`, `voiceagent/dsp.py`, `tests/test_dsp.py`
**Scope:** S

### Task 2: BandPass + Pipeline tối thiểu
**Mô tả:** Class `BandPass` có state `zi`. `Params` (bản chụp bất biến), setter ở `Pipeline` kiểm tra miền, `Meters`, `Pipeline.process_block` chỉ có band-pass và `bypass`.

**Acceptance:**
- [x] BandPass: 1000 Hz giữ trong 1 dB; 50 Hz và 6000 Hz giảm ≥ 20 dB. Xử lý theo khối 256 mẫu giống xử lý cả tín hiệu (sai số < 1e-6). Dải sai ném `ValueError`.
- [x] Pipeline: `bypass` trả đúng đầu vào; đổi Params có hiệu lực từ khối kế tiếp; setter ngoài miền ném `ValueError`, Params giữ nguyên.
- [x] Meters cập nhật RMS vào/ra và thời gian xử lý; một khối trung bình < 2 ms.

**Verify:** `python -m pytest -q tests/test_dsp.py tests/test_pipeline.py`

**Dependencies:** Task 1
**Files:** `voiceagent/dsp.py`, `voiceagent/pipeline.py`, `tests/test_dsp.py`, `tests/test_pipeline.py`
**Scope:** M

### Task 3: Chạy realtime micro → tai nghe + ghi WAV
**Mô tả:** `audio.py` mở `sounddevice.Stream` song công 16 kHz, blocksize 256, gọi `Pipeline.process_block` trong callback, đếm underrun/overflow. `__main__.py` có `--list-devices`, `--input`, `--output`, `--no-agent`. Thoát bằng `quit`/Ctrl+C sẽ ghi `out/<thời gian>_raw.wav` và `_clean.wav`.

**Acceptance:**
- [x] Hàm ghi WAV (tách khỏi phần cứng) có unit test với `tmp_path`: ghi rồi đọc lại đúng độ dài và sample rate.
- [x] `python -m voiceagent --list-devices` in danh sách thiết bị.
- [x] Số thiết bị sai: in lỗi rõ ràng, thoát không traceback.

**Verify:**
- `python -m pytest -q`
- Thủ công (xong 2026-11-02): đeo tai nghe, chạy `python -m voiceagent --no-agent` 2 phút, nghe thấy giọng mình (đã band-pass). Meters báo 0 underrun. Ctrl+C sinh 2 file WAV.

**Dependencies:** Task 2
**Files:** `voiceagent/audio.py`, `voiceagent/__main__.py`, `tests/test_audio.py`
**Scope:** M

## Checkpoint 1: Sau Task 1–3
- [x] Toàn bộ test xanh (30/30)
- [x] Nghe trực tiếp ổn định 2 phút, 0 underrun — phiên 2026-11-02 dài 159.9 s (`out/20261102-160821_*.wav`): underrun 0, 0.28 ms/khối. Chỉ có band-pass (gate và SS tắt mặc định)
- [x] Ghi lại độ trễ cảm nhận được, trả lời Open Question 2 của spec — bạn nghe thử 2026-11-02: chấp nhận được (cảm nhận, chưa đo số ms)
- [ ] Bạn duyệt trước khi sang Phase 2

## Phase 2: Giọng nói (spike rủi ro trước)

### Task 4: ~~TTS giọng Việt~~ (bỏ)
Đã bỏ 2026-11-09: agent chỉ in chữ (SPEC Assumption 6). pyttsx3 không có giọng Việt SAPI; Piper chạy được nhưng giọng đọc không cần cho mục tiêu học. Code cũ giữ ở nhánh `task-04-vietnamese-tts`, không merge.

### Task 5: Monitor bật/tắt + thu câu nói theo lượt
**Mô tả:** Thêm `monitor` vào `Params` + `Pipeline.set_monitor`. Callback: monitor tắt thì ghi khối 0 ra tai nghe. Thêm bộ thu câu nói: `start_utterance()` / `stop_utterance() -> bytes | None`. Khi đang giữ lượt, callback chép khối đã khử ồn vào bộ đệm. Lúc dừng thì đóng gói thành WAV 16 kHz mono trong RAM. Câu < 0.3 s trả `None`. `--no-agent` bật monitor sẵn; chế độ thường thì tắt, trừ khi có `--monitor`. Task này sửa `pipeline.py` của B: làm sớm, merge nhanh. Gộp thêm: cờ `--all-filters` bật band-pass + SS (`minstat`, `smoothing=0.5`) + gate, tức cấu hình 5 của spec, vì `Params` mặc định tắt SS và gate nên trước đây không thử realtime được cả chuỗi. Bản đầu dùng `calibrate` + hiệu chuẩn 1 s: phiên 2026-11-02 có 1 s đầu không im lặng (cao hơn ồn ~9 dB), nên giọng bị trừ 6.5 dB. Chuyển sang `minstat`: chạy lại bản ghi đó offline, giọng chỉ giảm 4.4 dB, ồn giảm 29.2 dB.

**Acceptance:**
- [x] Monitor tắt: tai nghe nhận khối 0. Monitor bật: nhận khối đã xử lý.
- [x] Chỉ khối nằm giữa start và stop vào bộ đệm, và đó là khối đã khử ồn.
- [x] WAV trong RAM đọc lại đúng 16 kHz, mono, đúng độ dài; câu < 0.3 s trả `None`.
- [x] `enable_all_filters` bật cả chuỗi với `minstat`, `smoothing=0.5`, không hiệu chuẩn. Ồn trắng ổn định giảm ≥ 10 dB sau 1.5 s mà không cần 1 s im lặng.

**Verify:** `python -m pytest -q` (57/57 xanh); thủ công: `python -m voiceagent --no-agent --all-filters` bật quạt ≥ 2 phút, nghe ồn giảm, giọng vẫn rõ, Meters 0 underrun < 2 ms/khối (đóng mục Checkpoint 3).

**Dependencies:** Task 3
**Files:** `voiceagent/pipeline.py`, `voiceagent/audio.py`, `voiceagent/__main__.py`, `tests/test_pipeline.py`, `tests/test_audio.py`
**Scope:** M

### Task 6: Whisper STT + vòng "nói → thấy chữ"
**Mô tả:** Đầu task, cài `faster-whisper` trên Python 3.13/Windows và chạy thử model `small` với 1 file WAV float32. Cài lỗi (wheel `ctranslate2`, `av`) thì **báo bạn trước khi đổi hướng**. Viết `voice.whisper_transcribe(model) -> transcribe(wav_bytes) -> str`: đọc WAV thành mảng float32, gọi `model.transcribe(audio, language="vi")`, nối chữ các segment, strip. Model nạp một lần lúc khởi động (`WhisperModel(WHISPER_MODEL or "small", device="cpu", compute_type="int8")`), in "đang tải model Whisper…"; import `faster_whisper` nằm trong hàm. Viết `append_transcript(path, speaker, text)`. Sửa `__main__`: Enter trên dòng trống để bắt đầu/dừng lượt, in "🎙 đang nghe…" rồi "đang nghe chữ…", in `Bạn: …`, ghi transcript. Gõ chữ thì ghi `Bạn (gõ): …`. Chưa có chat. `--no-agent` không nạp Whisper. Sửa help `--no-agent` (bỏ chữ "Gemini").

**Acceptance:**
- [x] Model giả trả segment `" xin"`, `" chào"` → `"xin chào"`; không segment → `""`. Transcript ghi đúng định dạng (file tạm, `encoding="utf-8"`).
- [x] STT ném lỗi hoặc model không tải được: thông báo rõ, không traceback, stream không dừng, vẫn gõ chữ được.
- [x] Thủ công: nói 5 câu tiếng Việt, đúng ý ≥ 4/5. Câu 5 s có chữ trong ≤ 5 s (SPEC Success Criteria 6). Ghi thời gian thực đo. Kém thì thử `WHISPER_MODEL=medium` rồi báo bạn.

Spike 2026-11-09: faster-whisper 1.2.1 + ctranslate2 4.8.4 (4.8.5 mới 7 ngày, chưa ghim) + av 19.0.2. Lần đầu tải model `small` mất ~17 phút (mạng chậm). `av` 19 bỏ `metadata_errors` nên đưa file-like vào bị `TypeError`; chuyển sang đưa mảng numpy. Giọng Piper tổng hợp: nạp model ~3 s; câu 2.8 s ra chữ trong 4.4 s, gần đúng ("mưu" thay "mưa", "ổn" thay "ồn"). Thử giọng thật 2026-11-11 (`small`, không `--all-filters`, không quạt), mỗi câu ra chữ ~1 s:
  - "xin chào" → "Xin chào" ✓; "tôi vừa đi xem phim" → đúng ✓
  - "tôi tên là quân" → "tùy tên lạc quân" ✗
  - "hello bạn" → "hơi lúc mà" ✗ (lẫn tiếng Anh); "tôi 2k5" → "tối hài ca nằm" ✗ (tiếng lóng)
  - Đúng 2/5, chưa đạt ≥ 4/5. Câu 4–5 không phải tiếng Việt chuẩn; cần thử lại bằng câu trong Success Criteria 4.
Thử lại 2026-11-11 với câu Success Criteria 4: đúng ý 4/5, đạt.
  - "Thù đồ của Pháp là gì?", "cho mình nghe lại dọc mình": sai chính tả, vẫn hiểu ý ✓
  - "Còn ồn quá", "Tìm trên Google thời tiết Hà Nội" ✓
  - "Mở Notepad" → "Mở nút bắt" ✗: tên app tiếng Anh. Sau Task 14 thử `hotwords`/`initial_prompt` chứa tên app trong `ALLOWED_APPS`.

**Verify:** `python -m pytest -q`; thủ công: `python -m voiceagent`, nói 5 câu, mở `out/*_transcript.md`.

**Dependencies:** Task 5
**Files:** `requirements.txt` (thêm `faster-whisper==<bản đã cài>`), `voiceagent/voice.py`, `voiceagent/__main__.py`, `tests/test_voice.py`
**Scope:** M

### Task 6b: Gemini STT + cờ `--stt`
**Mô tả:** Đầu task, đọc docs chính thức `google-genai` về gửi audio inline, chọn model rẻ nhất nhận audio cho `GEMINI_STT_MODEL` (Open Question 7). Viết `gemini_transcribe(client, model)` với prompt "chép lại nguyên văn tiếng Việt, không thêm gì". Viết `make_transcriber(backend, env, load_whisper, make_gemini)`: `"whisper"` không bao giờ gọi Gemini; `"gemini"` có key thì dùng Gemini; `"gemini"` thiếu key hoặc không import được `google-genai` thì in một lần "Không dùng được Gemini STT, chuyển sang Whisper" và dùng Whisper. Thêm cờ `--stt whisper|gemini` (mặc định `whisper`).

**Acceptance:**
- [x] 3 nhánh của `make_transcriber` đúng như trên, với hàm Whisper/Gemini giả; thông báo fallback in đúng một lần.
- [x] Thủ công: 5 câu ở Task 6 chạy lại với `--stt gemini`. Ghi so sánh (đúng bao nhiêu câu, thời gian) với Whisper.

Docs 2026-11-11 (aistudio.google.com/docs/audio, /pricing): gửi WAV inline (`audio/wav`, ≤ 20 MB/request) qua `client.models.generate_content`; model mặc định `gemini-3.5-flash-lite`. `--stt gemini` thiếu key đã thử: fallback Whisper đúng. Thêm `load_env()` đọc `.env` lúc khởi động (trước đó key trong `.env` không được đọc).
So sánh 2026-11-11 (5 câu Success Criteria 4, không lọc, không quạt):
  - Whisper `small`: đúng ý 4/5, ~1 s/câu. Sai "Thù đồ", "dọc mình", mất tên app ("Mở nút bắt").
  - Gemini `gemini-3.5-flash-lite`: đúng ý 5/5, chậm hơn (~2.7 s/câu khi gọi thử). Chỉ sai "ổn" thay "ồn"; nhận đúng "NotePad".

**Verify:** `python -m pytest -q tests/test_voice.py`; thủ công như trên.

**Dependencies:** Task 6
**Files:** `voiceagent/voice.py`, `voiceagent/__main__.py`, `tests/test_voice.py`
**Scope:** S

## Checkpoint 2: Sau Task 5–6b
- [x] Toàn bộ test xanh (75/75)
- [x] Nói → thấy đúng chữ
- [x] Ghi chú chất lượng STT Whisper vs Gemini (đúng bao nhiêu câu, lỗi kiểu gì, thời gian) để so sánh sau khi có bộ lọc
- [x] Bạn duyệt trước khi sang Phase 5 (2026-11-11)

## Phase 3: Bộ lọc khử ồn

### Task 7: NoiseGate
**Mô tả:** Class `NoiseGate`: RMS khối so ngưỡng, gain làm mượt (attack nhanh, release chậm). Nối vào Pipeline sau band-pass, thêm `set_noise_gate(enabled, threshold_db)`.

**Acceptance:**
- [x] Khối nhiễu -60 dBFS giảm ≥ 15 dB sau khi gain ổn định; khối sine -20 dBFS giữ trong 1 dB.
- [x] Bật/tắt có hiệu lực ở khối kế tiếp; ngưỡng ngoài miền ném `ValueError`.

**Verify:** `python -m pytest -q`; thủ công: `--no-agent`, im lặng thì nền gần như tắt.

**Dependencies:** Task 2
**Files:** `voiceagent/dsp.py`, `voiceagent/pipeline.py`, `tests/test_dsp.py`, `tests/test_pipeline.py`
**Scope:** S

### Task 8: SpectralSubtractor, chế độ calibrate
**Mô tả:** FFT 512, hop 256, sqrt-Hann, overlap-add. Gain `max(1 - alpha·|N|/|X|, beta)`. Phổ ồn lấy từ hiệu chuẩn. Pipeline có trạng thái hiệu chuẩn, tự hiệu chuẩn 1 s lúc khởi động. Đặt SS giữa band-pass và gate.

**Acceptance:**
- [x] `alpha=0`: đầu ra bằng đầu vào trễ 256 mẫu.
- [x] Sine 440 Hz + nhiễu trắng 5 dB, hiệu chuẩn 1 s nhiễu thuần: SNR tăng ≥ 5 dB.
- [x] Pipeline: trong lúc hiệu chuẩn không trừ ồn; xong thì Meters có mức ồn nền.

**Verify:** `python -m pytest -q`; thủ công: bật quạt, `--no-agent`, im lặng 1 s đầu, nghe ồn quạt giảm.

**Dependencies:** Task 2
**Files:** `voiceagent/dsp.py`, `voiceagent/pipeline.py`, `tests/test_dsp.py`, `tests/test_pipeline.py`
**Scope:** M

### Task 9: Làm mượt gain
**Mô tả:** Thêm `smoothing` vào SpectralSubtractor và setter: `G_s = smoothing·G_s_prev + (1 - smoothing)·G`.

**Acceptance:**
- [x] Trên nhiễu trắng thuần, độ lệch chuẩn theo thời gian của gain với `smoothing=0.5` thấp hơn `smoothing=0`.
- [x] `smoothing=0` cho kết quả giống hệt Task 8 (test cũ vẫn xanh).

**Verify:** `python -m pytest -q`

**Dependencies:** Task 8
**Files:** `voiceagent/dsp.py`, `voiceagent/pipeline.py`, `tests/test_dsp.py`
**Scope:** XS

### Task 10: Ước lượng ồn minstat
**Mô tả:** Thêm `noise_mode` (`calibrate` | `minstat`). Minstat: `P = 0.85·P + 0.15·|X|²`, ring buffer 96 khung, `|N| = sqrt(1.5·min)`. Chế độ minstat bỏ qua hiệu chuẩn.

**Acceptance:**
- [x] Nhiễu tăng +6 dB ở giây thứ 3: trong 2 s sau, ước lượng bám mức mới, sai số ≤ 3 dB.
- [x] Sine 1000 Hz bật/tắt mỗi 0.5 s: ước lượng ở bin 1000 Hz nằm trong 3 dB của nhiễu thật.
- [x] Sine bật liên tục 3 s: ước lượng ở bin đó tăng lên (ghi lại giới hạn đã biết).

**Verify:** `python -m pytest -q`; thủ công: `--no-agent` với minstat, nói ngay từ đầu, ồn vẫn giảm sau khoảng 1.5 s.

**Dependencies:** Task 8
**Files:** `voiceagent/dsp.py`, `voiceagent/pipeline.py`, `tests/test_dsp.py`, `tests/test_pipeline.py`
**Scope:** S

## Checkpoint 3: Sau Task 7–10
- [x] Toàn bộ test xanh (51/51 trên Windows)
- [x] Cả chuỗi chạy realtime 2 phút, 0 underrun, < 2 ms/khối — 2026-11-02 `--all-filters` (minstat), 158.0 s, 0 underrun, 0.44 ms/khối. Ồn giảm 35.4 dB, giọng giảm 4.7 dB (ước lượng theo phân vị 20%); phần giảm ở giọng để Task 12 chỉnh
- [x] (Sau Task 6) Bật quạt, nói 5 câu ở Task 6 khi bật lọc và khi bypass: so sánh STT, ghi kết quả — 2026-11-11, `--stt gemini`, bật quạt:
  - Không lọc: đúng ý 5/5 (1 lỗi chính tả "ổn"/"ồn"), "NotePad" đúng.
  - `--all-filters` (`out/20261111-010736_transcript.md`): đúng ý 4/5, "Mở Notepad" → "mở nút thắt".
  - Bộ lọc không giúp Gemini, có thể làm hỏng từ tiếng Anh (khớp ghi nhận của paper: SS làm tăng WER). Mẫu nhỏ (5 câu), chưa đủ kết luận; Task 12 xem lại độ méo giọng.
- [ ] Bạn duyệt trước khi sang Phase 4

## Phase 4: Đánh giá

### Task 11: scripts/evaluate.py
**Mô tả:** Trộn giọng + ồn ở từng SNR, chạy Pipeline theo khối 256, bù trễ 256 mẫu, tính SNR + STOI trước/sau cho 5 cấu hình trong spec. CLI đọc WAV, kiểm tra mono 16 kHz (sai thì báo lỗi, không resample), in bảng.

**Acceptance:**
- [x] Cấu hình "không xử lý": STOI sau = STOI trước (sai số < 0.01); bỏ qua khi thiếu pystoi.
- [x] File sai định dạng: lỗi rõ ràng, không traceback.
- [x] Bảng in đủ 5 cấu hình × số mức SNR đã truyền.

Xong 2026-12-07 (A làm thay B). 141/141 test xanh trên Windows. Bù trễ 256 mẫu chỉ khi bật SS. Phát hiện: band-pass IIR lệch pha, chỉ riêng band-pass trên giọng sạch đã ra SNR −1.2 dB, nên cấu hình 5 không bao giờ đạt "SNR tăng ≥ 5 dB". Bạn chọn: SNR sau so với giọng sạch đã qua cùng band-pass (SPEC đã sửa). Chạy thử trên tín hiệu tổng hợp (họa âm 180 Hz + ồn trắng, không phải giọng thật), ở 5 dB: SS calibrate +9.9 dB, minstat −3.2 dB (minstat coi âm ổn định là ồn), cả chuỗi −3.3 dB. Số thật chờ Task 12.

**Verify:** `python -m pytest -q tests/test_evaluate.py`

**Dependencies:** Task 7, 9, 10
**Files:** `scripts/evaluate.py`, `tests/test_evaluate.py`
**Scope:** S

### Task 12: Thu dữ liệu và chạy đánh giá
**Mô tả:** Bạn thu `data/speech.wav` (20–30 s giọng) và `data/fan.wav` (≥ 30 s quạt). Chạy đánh giá, dán bảng vào README cùng hướng dẫn chạy ngắn.

**Acceptance:**
- [x] Ở 5 dB, cả chuỗi: SNR tăng ≥ 3 dB (hạ từ 5 dB) và STOI giảm ≤ 0.02: +3.9 dB, −0.006.
- [x] Cấu hình 3 có STOI ≥ cấu hình 2 − 0.005 ở cả 3 mức SNR (đạt cả khi không có dung sai).
- [x] Không đạt thì báo số liệu và đề xuất chỉnh hằng số. Chỉ sửa tiêu chí khi bạn đồng ý.

Kết quả 2026-12-07 (A chạy, Windows): `data/speech.wav` 34.3 s, `data/fan.wav` 215 s, thu ở 48 kHz, resample sang 16 kHz mono vào `data/*_16k.wav` (bạn đồng ý). Với `alpha=2.0` cũ: cả chuỗi ở 5 dB −0.7 dB, STOI −0.057 (trượt); tiêu chí 9 trượt ở 10 dB (lệch 0.003). Quét 24 tổ hợp `alpha` × `high_hz` × noise mode × gate: không tổ hợp nào ≥ +5 dB, tốt nhất +4.5 dB (alpha 1, calibrate). Bạn chọn: mặc định `alpha=0.5`, tiêu chí 8 ≥ 3 dB, tiêu chí 9 dung sai 0.005. `high_hz=7000` không giúp gì cho SNR/STOI (lệch ≤ 0.1 dB), nên giữ 3800. Bảng đầy đủ trong README.

**Đề xuất chỉnh tham số (từ A, 2026-11-11, chờ B kiểm bằng STOI):** đổi mặc định `high_hz` 3800 → 7000 và `alpha` 2.0 → 1.0.

Lý do:
- Phiên `out/20261111-010736` (bật quạt, `--all-filters`, `--stt gemini`): "Mở Notepad" → "mở nút thắt"; tắt lọc thì Gemini nghe đúng "NotePad".
- Spectrogram raw vs clean: ồn giảm 45 dB, nhưng giọng mất 17 dB ở 4–8 kHz (band-pass cắt ở 3.8 kHz, kiểu điện thoại) và 4–5 dB ở 1–4 kHz. Trong khung có giọng, 81% bin bị cắt > 10 dB: SS `alpha=2` + gate xóa phụ âm bật/xát yếu (`t`, `p`, `d`, `s`), là các âm STT cần để phân biệt từ, nhất là từ tiếng Anh.
- Chạy lại bản raw offline qua `Pipeline` rồi cho Whisper `small` nhận dạng cả file (5 câu Success Criteria 4):

| Cấu hình | Ồn giảm (dB) | Giọng giảm (dB) | Đúng ý | Ghi chú |
|---|---|---|---|---|
| raw | 0 | 0 | 3/5 | |
| hiện tại: bp 100–3800, SS α=2, gate | 45.2 | 3.2 | 2/5 | hỏng câu 5 ("Điểm sinh Google thể tiếp hạ lụt") |
| bp 100–7000, SS α=2, gate | 44.7 | 3.1 | 3/5 | Whisper bịa câu ở đoạn im |
| **bp 100–7000, SS α=1, gate** | 33.0 | 1.9 | 3/5 | câu 3 và 5 đúng nguyên văn; bịa câu ở đoạn im |
| bp 100–7000, SS α=1, không gate | 13.7 | 1.6 | 3/5 | |
| chỉ bp 100–7000 | 0.6 | 1.0 | 3/5 | giống raw |

- `high_hz=7000` + `alpha=1` giữ độ đúng bằng raw, vẫn giảm ồn 33 dB, giọng chỉ mất 1.9 dB. Cấu hình hiện tại là cấu hình duy nhất kém hơn raw.
- "Thủ đô" và "Notepad" sai ở mọi cấu hình, kể cả raw: giới hạn của Whisper `small`, không phải do bộ lọc.
- Gate tạo đoạn im tuyệt đối, Whisper bịa câu ("Hãy subscribe cho kênh…"). Chạy theo lượt thì ít gặp hơn, nhưng cần để ý.
- Hạn chế: 1 phiên, nhận dạng cả file (không theo lượt), chỉ Whisper (không Gemini), mức ồn/giọng ước lượng theo phân vị năng lượng khung, chưa đo STOI. Script: `scratchpad/offline_stt.py` (ngoài repo); cần thì A đưa vào `scripts/`.

**Verify:** `python scripts/evaluate.py --clean data/speech.wav --noise data/fan.wav --snr 0 5 10`

**Dependencies:** Task 11
**Files:** `README.md` (có thể thêm `voiceagent/dsp.py` nếu chỉnh hằng số)
**Scope:** S

## Checkpoint 4: Sau Task 11–12
- [x] Tiêu chí 8, 9 của spec đạt, hoặc bạn đã duyệt chỉnh
- [ ] Bạn duyệt trước khi sang Phase 5

## Phase 5: Agent (LangGraph + DeepSeek)

### Task 14: Hành động ngoài (`actions.py`)
**Mô tả:** 4 tool `open_app`, `open_url`, `search_web`, `save_note(notes_dir)` cùng `ALLOWED_APPS` (Open Question 6 của spec). Tool **không** nhận `confirm` và không import LangGraph; xác nhận nằm ở node `confirm` (Task 16). Thêm `describe_action(name, args) -> str`: kiểm tra hợp lệ rồi trả câu hỏi xác nhận, sai thì ném `ValueError`. Mỗi tool vẫn tự kiểm tra lại trước khi làm. `Popen([exe])` không qua shell; `webbrowser.open`; slug an toàn; không ghi đè. Docstring kiểu Google (`Args:`) để LangChain lấy mô tả tham số. Xuất `ACTION_TOOLS`.

**Acceptance:**
- [x] `open_app`: ngoài danh sách thì trả lỗi, không gọi Popen. Hợp lệ thì gọi đúng exe. `open_url` từ chối `file://`, `javascript:`, chuỗi không phải URL. `search_web` mã hóa đúng tiếng Việt và dấu cách.
- [x] `describe_action`: `open_app("cmd")`, `open_url("file:///C:/")` ném `ValueError`; `open_app("notepad")` trả câu hỏi có "Notepad".
- [x] `save_note`: title `../../evil` vẫn nằm trong `notes/`; trùng tên thêm số, không ghi đè.

`ALLOWED_APPS` dùng đường dẫn đầy đủ: `notepad`, `calculator` trong `%SystemRoot%\System32`; `paint` là app Store trên Win11, chạy qua alias `%LOCALAPPDATA%\Microsoft\WindowsApps\mspaint.exe`. Chưa mở app thật lần nào.

**Verify:** `python -m pytest -q tests/test_actions.py` (Popen và webbrowser thay bằng hàm giả qua monkeypatch)

**Dependencies:** None
**Files:** `voiceagent/actions.py`, `tests/test_actions.py`, `.gitignore` (kiểm tra có `notes/`)
**Scope:** S

### Task 13: Tool DSP cho agent
**Mô tả:** 8 hàm tool trong `agent.py` (`get_status`, `calibrate_noise`, `set_bandpass`, `set_spectral_subtraction`, `set_noise_estimator`, `set_noise_gate`, `set_bypass`, `set_monitor`). Tạo bởi `make_dsp_tools(pipeline)`, mỗi hàm có type hint + docstring kiểu Google (`Args:`), trả dict. Lỗi tham số trả `{"error": ...}`. Chưa cần LangGraph.

**Acceptance:**
- [x] Tham số hợp lệ đổi được Params; `get_status` trả Params + Meters.
- [x] Tham số sai trả `{"error": ...}`, Params giữ nguyên, không ném exception.

**Verify:** `python -m pytest -q tests/test_agent.py`

**Dependencies:** Task 5, 10
**Files:** `voiceagent/agent.py`, `tests/test_agent.py`
**Scope:** S

### Task 15: Graph LangGraph tối thiểu `llm ↔ tools` + spike DeepSeek
**Mô tả:** Đầu task: cài `langgraph` 1.x và `langchain-deepseek`, ghim phiên bản. Đọc docs chính thức LangGraph đúng bản đã cài (đường import `StateGraph`, `MessagesState`, `interrupt`, `Command`, `InMemorySaver`). Đọc docs DeepSeek (`api-docs.deepseek.com`) để chốt tên model (Open Question 1 của spec). Spike: gọi thật `ChatDeepSeek(...).bind_tools(dsp_tools)` với "tắt khử ồn đi", kiểm tra trả về tool call `set_bypass`. Lỗi tool calling thì báo bạn trước khi đổi gói. Sau đó viết `AgentState`, `SYSTEM_PROMPT`, node `llm`, node `tools` tự viết (tuần tự, `ToolMessage` cho mọi tool call, tên lạ / sai tham số → `{"error"}`, in `[tool] …`), `route_after_llm` (chưa có nhánh `confirm`), `build_graph(model, dsp_tools, action_tools, checkpointer)`.

**Acceptance:**
- [x] Model giả không trả tool call: graph kết thúc ở `END`, trả đúng câu.
- [x] Model giả gọi `set_bypass(enabled=True)`: Params đổi, `ToolMessage` đúng `tool_call_id`, model được gọi 2 lần. Tên tool lạ / thiếu tham số: `ToolMessage` chứa `error`, graph không ném lỗi.
- [x] `convert_to_openai_tool(set_bandpass)` có 3 tham số bắt buộc, mỗi tham số có mô tả. Hai lượt cùng `thread_id`: lượt 2 thấy message lượt 1.

Docs 2026-11-11: model `deepseek-flash` (V4.1-Flash-1017), base `https://api.deepseek.com`, thinking bật sẵn → tắt bằng `extra_body`. Bật thinking + tools thì phải gửi lại `reasoning_content` mỗi lượt, không thì 400. Giá off-peak $0.15/1M input, $0.6/1M output. Cài: langgraph 1.2.17, langchain-deepseek 1.1.1, langchain-core 1.7.1 (bản ≥ 2 tuần). Import trong bản đã cài khớp: `langgraph.graph` (`StateGraph`, `MessagesState`, `START`, `END`), `langgraph.types` (`interrupt`, `Command`), `langgraph.checkpoint.memory.InMemorySaver`. Spike gọi thật 2026-11-11 (`deepseek-flash`, thinking tắt), tool calling chạy:
  - "tắt khử ồn đi" → `get_status()` trước (đúng system prompt), thấy SS đang tắt nên hỏi lại có muốn bypass không. 2.1 s.
  - "Thủ đô của Pháp là gì?" → "Paris.", không gọi tool, 0.6 s.
  - "bỏ qua toàn bộ bộ lọc để mình so sánh với giọng gốc" → `set_bypass(enabled=True)` → `{"status": "ok"}`, Params đổi, trả lời đúng.
  - Hai lượt cùng `thread_id` nhớ ngữ cảnh ("còn ồn quá" → gợi ý bật lại trừ phổ).

**Verify:** `python -m pytest -q tests/test_agent.py`; spike thủ công với `DEEPSEEK_API_KEY`.

**Dependencies:** Task 13
**Files:** `requirements.txt`, `voiceagent/agent.py`, `tests/test_agent.py`
**Scope:** M

### Task 16: Node `confirm` + `interrupt()` cho hành động ngoài
**Mô tả:** Thêm trường `preset` vào `AgentState`, node `confirm`, nhánh `confirm` trong `route_after_llm` (có ít nhất một tool thuộc `ACTION_TOOLS`). `confirm` gọi `describe_action`: sai thì ghi `preset[id] = {"error"}` và không hỏi; hợp lệ thì `interrupt({"question": …})`, từ chối thì `preset[id] = {"status": "cancelled"}`. `confirm` **không có tác dụng phụ** (resume chạy lại node). `tools` dùng `preset` nếu có, rồi xóa `preset`.

**Acceptance:**
- [x] `open_app("notepad")`: `invoke` trả `__interrupt__` có câu hỏi. Resume `True` → `Popen` gọi đúng 1 lần. Resume `False` → không gọi, `ToolMessage` chứa `cancelled`.
- [x] `open_app("cmd")`: không interrupt, `ToolMessage` chứa `error`, không gọi `Popen`.
- [x] Một `AIMessage` có 2 tool hành động: 2 interrupt; đồng ý cái đầu, từ chối cái sau → chỉ tool đầu chạy, đúng 1 lần.

DeepSeek thật 2026-11-11: "mở nút pát giúp mình" (lỗi STT giả lập) → `interrupt` hỏi "Mình sẽ mở Notepad, đồng ý không?"; từ chối → `{"status": "cancelled"}`, không gọi `Popen`.

**Verify:** `python -m pytest -q tests/test_agent.py`

**Dependencies:** Task 14, 15
**Files:** `voiceagent/agent.py`, `tests/test_agent.py`
**Scope:** S

### Task 17: `handle_turn` + vòng hội thoại đầy đủ
**Mô tả:** `handle_turn(text, graph, config, out, ask_yes_no, log)`: invoke graph, lặp khi còn `__interrupt__` (in câu hỏi qua `out`, `ask_yes_no()` đọc `y`/`n`, resume bằng `Command(resume=ok)`), in trả lời, ghi transcript. `recursion_limit=16`; bắt `GraphRecursionError` → in "Mình chưa làm được việc này". Bắt lỗi API (mạng, 401, 402, 429, 5xx, timeout) → in rõ, phiên vẫn chạy. Nối vào `__main__`: lượt nói → STT → "đang nghĩ…" → `handle_turn`. Thiếu `DEEPSEEK_API_KEY`: báo rõ, vẫn chạy DSP + STT + in transcript. `InMemorySaver`, `thread_id` = thời gian bắt đầu phiên.

**Acceptance:**
- [x] Với graph/out/ask_yes_no giả: chữ rỗng thì không gọi graph; có chữ thì in đúng câu trả lời và ghi transcript; có interrupt thì hỏi rồi resume; graph ném lỗi → báo lỗi, phiên vẫn chạy; model luôn gọi tool → câu dự phòng.
- [x] Thủ công (xong 2026-11-12): 6 kịch bản trong Success Criteria 4 của spec đều đạt.
- [x] Thủ công (xong 2026-11-12): thiếu key, ngắt mạng, `quit`, Ctrl+C đều thoát hoặc báo lỗi sạch; WAV + transcript được ghi.

Thêm `_close_dangling_tool_calls`: vượt `recursion_limit` ngay sau node `llm` để lại tool call chưa có `ToolMessage`, lượt sau DeepSeek sẽ trả 400. Có test.
Chạy thử 2026-11-11 bằng chữ gõ (DeepSeek thật): "Thủ đô của Pháp" → đúng; "mở notepad" → hỏi y/n, `n` → `cancelled`; "còn ồn quá" → `get_status` rồi `set_spectral_subtraction(True, 2, 0.02, 0.3)`; transcript ghi đủ. `DEEPSEEK_API_KEY=` rỗng → báo thiếu key, phiên vẫn chạy.

**Verify:** `python -m pytest -q`; thủ công: `python -m voiceagent`, chạy 6 kịch bản.

**Dependencies:** Task 6b, 16
**Files:** `voiceagent/agent.py`, `voiceagent/__main__.py`, `tests/test_agent.py`
**Scope:** M

### Task 18: Sửa lỗi từ ponytail audit
**Mô tả:** Audit 2026-11-12 tìm 6 lỗi. Phần `pipeline.py` là code của B, nên B cần duyệt PR này.
1. Tool ném `OSError` (ví dụ `FileNotFoundError` khi Paint đã gỡ, hoặc chạy trên Ubuntu) làm graph văng lỗi. Tool call bị treo không có `ToolMessage`, nên mọi lượt sau DeepSeek trả 400. Sửa: `_run_tool` bắt thêm `OSError`; `handle_turn` gọi `_close_dangling_tool_calls` cả ở nhánh lỗi chung.
2. Hiệu chuẩn ồn thấp hơn thực tế −2.98 dB (đo bằng white noise): khi hiệu chuẩn, `prev_input` không cập nhật, nên nửa khung luôn là 0. `alpha=2` khi đó chỉ trừ như `alpha≈1.4`. Sửa: cập nhật `prev_input` mỗi khối hiệu chuẩn.
3. `calibrate_noise` gán `_calibrating = True` trước các biến đếm; luồng âm thanh chen vào giữa thì kết thúc ngay với dữ liệu cũ. Sửa: gán cờ cuối cùng.
4. `set_spectral_subtraction` tạo `SpectralSubtractor` mới, nên mất bộ đệm minstat, OLA, `prev_gain`: giọng mờ khoảng 1.5 s và có click. Sửa: kiểm tham số rồi gán `alpha`, `beta`, `smoothing` vào bộ cũ.
5. `open_url`/`search_web` báo ok dù `webbrowser.open` trả `False`. Sửa: trả `{"error"}`.
6. `set_noise_estimator` kiểm `mode` hai lần (`SpectralSubtractor.set_noise_mode` đã kiểm). Sửa: xóa bản trong Pipeline.

**Acceptance:**
- [x] Test: `Popen` ném `FileNotFoundError` → lượt đó báo lỗi, lượt sau mọi tool call đều có `ToolMessage`.
- [x] Test: hiệu chuẩn white noise, ước lượng lệch thật < 0.5 dB.
- [x] Test: đổi alpha ở chế độ minstat giữ nguyên bộ đệm minstat.
- [x] Test: `webbrowser.open` trả `False` → `{"error"}`.
- [x] Toàn bộ test xanh (122/122, 2026-11-12).

**Verify:** `python -m pytest -q`
**Dependencies:** Task 17
**Files:** `voiceagent/agent.py`, `voiceagent/pipeline.py`, `voiceagent/actions.py`, `tests/test_agent.py`, `tests/test_pipeline.py`, `tests/test_actions.py`
**Scope:** S

## Phase 6: Chạy trên Ubuntu 24.04

### Task 19: Bảng app theo hệ điều hành (A)
**Mô tả:** Trong `actions.py`, tách `ALLOWED_APPS` thành `WINDOWS_APPS` (giữ như cũ) và `LINUX_APPS` (`notepad` → `/usr/bin/gnome-text-editor`, `calculator` → đường dẫn `gnome-calculator` B xác nhận). Chọn bằng `sys.platform` lúc import. Không có `paint` trên Linux, không tra `PATH`. Đổi các test đang dùng `paint` sang `calculator`, để test không phụ thuộc hệ điều hành.

**Trước khi code:** hỏi B kết quả `ls -l /usr/bin/gnome-text-editor /usr/bin/gnome-calculator /snap/bin/gnome-calculator`.

**Acceptance:**
- [x] Test: mọi đường dẫn trong `WINDOWS_APPS` và `LINUX_APPS` là tuyệt đối (`PureWindowsPath`/`PurePosixPath(...).is_absolute()`).
- [x] Test: `LINUX_APPS` không có `paint`; cả 2 bảng có `notepad` và `calculator`.
- [x] Test: `ALLOWED_APPS is (WINDOWS_APPS if sys.platform == "win32" else LINUX_APPS)`.
- [x] `test_dsp_and_action_in_one_message` và `test_tool_os_error_is_reported_and_next_turn_is_valid` dùng `calculator` thay cho `paint`.
- [x] `python -m pytest -q` xanh trên Windows.

B xác nhận 2026-11-13: `/usr/bin/gnome-text-editor`, `/usr/bin/gnome-calculator` (deb, không có snap). Giả lập `sys.platform='linux'`: `paint` bị từ chối, `notepad` hỏi xác nhận. 123/123 test xanh trên Windows.

**Verify:** `python -m pytest -q`
**Dependencies:** Task 18
**Files:** `voiceagent/actions.py`, `tests/test_actions.py`, `tests/test_agent.py`
**Scope:** S

### Task 20: Nghiệm thu trên Ubuntu (B)
**Mô tả:** B làm theo phần Commands của SPEC trên máy Ubuntu 24.04: `apt install libportaudio2 python3.13-venv`, tạo venv, `pip install -r requirements.txt`, tạo `.env`. Sửa lỗi riêng của Linux nếu gặp (báo A nếu nằm ở code của A).

**Acceptance:**
- [x] `python -m pytest -q` xanh trên Ubuntu (Success Criteria 1).
- [x] `--no-agent` 2 phút: 0 underrun, < 2 ms/khối (Success Criteria 2). Ghi tên thiết bị `--input`/`--output` đã dùng.
- [x] 6 kịch bản Success Criteria 4 bằng giọng nói. "Mở Notepad" mở GNOME Text Editor; "Mở Paint" bị báo không có app.
- [x] `quit` và Ctrl+C ghi WAV + transcript.

2026-12-07: bạn đánh dấu xong, không ghi số liệu (ngày chạy, underrun, ms/khối, tên thiết bị).

**Verify:** thủ công trên Ubuntu, ghi kết quả vào mục này.
**Dependencies:** Task 19
**Files:** không bắt buộc; `CONTRIBUTING.md` nếu lệnh cài cần sửa
**Scope:** S

## Checkpoint 5: Sau Task 19–20
- [x] pytest xanh trên Windows 11 và Ubuntu 24.04
- [x] B chạy được 6 kịch bản trên Ubuntu
- [x] Bạn duyệt trước khi sang Phase 7

## Phase 7: Giao diện Tkinter (`--gui`)

### Task 21: Cửa sổ chat + nút nói + hộp y/n (A)
**Mô tả:** `voiceagent/gui.py`:
- `TurnBridge` (không import tkinter): `out(text)`, `status(text)` đẩy vào `queue.Queue`; `ask_yes_no()` đẩy câu hỏi rồi chờ `answer(ok)` (hết hạn 120 s = không); `drain()` lấy hết tin.
- `run_gui(pipeline, utterance, raw, clean, transcribe, graph, config, transcript)`: import tkinter trong hàm. Khung chat chỉ đọc, ô chữ + "Gửi", nút "Giữ để nói" (`<ButtonPress>` → `utterance.start()`, `<ButtonRelease>` → chạy lượt), dòng trạng thái. Mỗi lượt chạy trong `threading.Thread` với `out=bridge.out`, `ask_yes_no=bridge.ask_yes_no`; khóa nút đến khi lượt xong. `root.after(50, …)` lấy tin từ bridge, câu hỏi y/n hiện bằng `messagebox.askyesno`.
- `__main__.py`: cờ `--gui`. Phần dựng phiên giữ chung; `--gui` gọi `run_gui` thay cho vòng `input()`; `finally` vẫn ghi WAV. Thiếu tkinter (`ImportError`) thì in "Cài: sudo apt install python3.13-tk" và thoát mã 2.

**Acceptance:**
- [x] Test `TurnBridge`: `out`/`status` rồi `drain` đúng thứ tự; `ask_yes_no` ở luồng phụ trả `True` sau khi luồng chính gọi `answer(True)`; hết hạn chờ thì `False` (test truyền timeout ngắn).
- [x] Test: `import voiceagent.gui` không import tkinter (`"tkinter" not in sys.modules` sau import, chạy trong tiến trình con).
- [x] Thủ công (xong 2026-11-13): `python -m voiceagent --gui` trên Windows: hỏi "Thủ đô của Pháp", "Mở Notepad" (y và n). Cửa sổ kéo được trong lúc "đang nghĩ…". Đóng cửa sổ ghi WAV + transcript.

Lệch spec có chủ ý: không có `answer(ok)`/`status()`. `ask_yes_no` gửi kèm một hàm `reply` riêng cho từng câu hỏi, nên câu trả lời đến sau khi hết hạn không lọt sang câu hỏi kế. Trạng thái do cửa sổ tự đặt ("đang nghe…", "đang xử lý…"). `run_gui(utterance, transcribe, graph, config, transcript)`; `pipeline`, `raw`, `clean` thêm ở Task 22.
Smoke 2026-11-13 (cửa sổ thật, graph giả, tự gõ + bấm Gửi): hộp y/n hiện câu hỏi, trả lời in ra, nút mở lại, transcript đủ. 127/127 test xanh.

Chạy tay 2026-11-13: GUI đạt. STT kém trong phiên này (nền ồn −44 dB, có tiếng người/video ở nền; band-pass 3800 Hz cắt 9 dB dải 4–8 kHz). Whisper với `hotwords="Notepad Calculator Paint Google"` nghe ra "mở Notepad", "Mở Google". Đề xuất: thêm `hotwords` (A), nâng `high_hz` 7000 (Task 12, B duyệt).
Chạy lại 2026-11-13 21:40 với `--gui --stt gemini` (`out/20261113-213956_transcript.md`): 7 câu nói, 6 câu đúng chữ. Câu sai: nói "Bạn có phải Gemini không?", ra chữ "Bạn có phải Germany không?" (tên riêng tiếng Anh). "Thủ đô của Pháp là gì?" → Paris. "mở notepad" và "Mở paint" đều mở đúng app sau khi xác nhận y/n; đây là lần đầu Paint mở thật qua alias `WindowsApps\mspaint.exe` (đóng mục rủi ro cũ). Gemini tốt hơn Whisper rõ rệt trong cùng môi trường.

**Verify:** `python -m pytest -q`; thủ công như trên.
**Dependencies:** Task 17, 19
**Files:** `voiceagent/gui.py`, `voiceagent/__main__.py`, `tests/test_gui.py`
**Scope:** M

### Task 22: Thanh mức âm + spectrogram trực tiếp (A)
**Mô tả:** Thêm vào `gui.py`:
- `spectrum_column(samples, rows=128, floor_db=-100.0, ceil_db=-20.0) -> list[str]`: cửa sổ Hann, `np.fft.rfft` 512 điểm, dB, kẹp vào [floor, ceil], gộp 257 bin thành `rows` hàng, trả mã `#rrggbb` từ dưới (0 Hz) lên trên.
- Trong `run_gui`: 2 `tk.PhotoImage` 300×128 (trước lọc từ `raw`, sau lọc từ `clean`), mỗi 50 ms vẽ 1 cột ở vị trí vòng tròn kèm vạch cột hiện tại. Thanh mức vào/ra (thang −80…0 dB), ms/khối, underrun cập nhật 10 lần/giây từ `pipeline.meters`.

**Acceptance:**
- [x] Test `spectrum_column`: trả đúng `rows` mã `#rrggbb`; sine 1 kHz sáng nhất ở hàng 16 tính từ dưới; im lặng cho toàn màu nền; giá trị ngoài [floor, ceil] bị kẹp, không lỗi.
- [x] Thủ công (xong 2026-11-13) (Success Criteria 10) trên Windows: bật quạt, bật/tắt bypass thấy hình "sau lọc" tối nền rõ hơn; mở cửa sổ 2 phút: 0 underrun, < 2 ms/khối.
- [ ] Thủ công trên Ubuntu (B hoặc A qua máy B): như trên + 6 kịch bản qua GUI.

`run_gui(pipeline, utterance, raw, clean, transcribe, graph, config, transcript)`. Màu: `PALETTE` 256 mức (tối → tím → hồng → vàng), thang 0 dB = sine full-scale. Spectrogram và thanh mức âm vẽ trong cùng vòng `poll` 50 ms, thanh mức âm 10 lần/giây.
Smoke 2026-11-13 (cửa sổ thật, micro giả: ồn trắng −40 dB + tone 440 Hz bật/tắt, `Pipeline` thật với SS minstat): 272 cột trong 8.2 s, `spectrum_column` trung bình 0.41 ms (max 2.3 ms), luồng audio giả 0 underrun, 0.86 ms/khối. Ảnh "sau lọc" tối hẳn trên ~3.8 kHz và nền tối đi sau ~1.5 s khi minstat hội tụ; tone giữ nguyên. 131/131 test xanh.

Chạy tay trên Windows 2026-11-13 21:50 (`out/20261113-215026_transcript.md`): "tắt/bật bypass" bằng giọng nói qua GUI, agent gọi đúng `set_bypass`; bạn xác nhận đạt. Còn chờ B chạy trên Ubuntu.

**Verify:** `python -m pytest -q`; thủ công như trên.
**Dependencies:** Task 21
**Files:** `voiceagent/gui.py`, `tests/test_gui.py`
**Scope:** M

## Phase 8: STT chỉ dùng Gemini

### Task 23: Gỡ Whisper, không có key thì chỉ gõ chữ (A)
**Mô tả:** Theo SPEC (quyết định 2026-11-23): bỏ `load_whisper`, `whisper_transcribe`, cờ `--stt`, `faster-whisper` và `ctranslate2` khỏi `requirements.txt`. `make_transcriber(env, make_gemini, out)` trả hàm Gemini hoặc `None`, in một thông báo đúng nguyên nhân (thiếu key / thiếu `google-genai` / tạo client lỗi, chỉ in tên lớp lỗi), không bao giờ in key. Vòng CLI tách ra `handle_line`: không có STT thì Enter dòng trống in `NO_STT`, không ghi. GUI: `talk_state(busy, has_stt)`, nút nói tắt suốt phiên khi không có STT, ghi lý do trên nút.

**Acceptance:**
- [x] Test `make_transcriber`: có key → Gemini (model mặc định và `GEMINI_STT_MODEL`); thiếu key → `None`, đúng 1 dòng; `ImportError` → báo thiếu `google-genai`, không đổ cho key; lỗi khác → chỉ tên lớp lỗi, key không có trong thông báo.
- [x] Test `handle_line`: không STT thì Enter không ghi, in `NO_STT`; gõ chữ vẫn tới agent và ghi transcript; có STT thì Enter bắt đầu rồi dừng.
- [x] Test `talk_state`; test `--stt` bị argparse từ chối (mã 2); test không file nào trong `voiceagent/` nhắc Whisper.
- [x] `python -m pytest -q` xanh trên Windows: 134 passed.
- [x] Thủ công Windows 2026-12-07: `GEMINI_API_KEY=` rỗng, chạy CLI: in "Không có GEMINI_API_KEY…", Enter in `NO_STT` và không ghi, `quit` ghi WAV.
- [x] Thủ công: GUI không có key, nút nói xám và ghi lý do; gõ chữ vẫn chạy.
- [x] Đo lại Success Criteria 6 với Gemini (câu 5 s ra chữ ≤ 5 s), ghi thời gian thực đo.
- [x] B trên Ubuntu: tạo lại venv hoặc `pip uninstall faster-whisper ctranslate2 av`, rồi `pytest` xanh.

2026-12-07: bạn đánh dấu xong 3 mục thủ công cuối, không ghi số liệu.

**Verify:** `python -m pytest -q`; thủ công như trên.
**Dependencies:** Task 22
**Files:** `voiceagent/voice.py`, `voiceagent/__main__.py`, `voiceagent/gui.py`, `requirements.txt`, `tests/test_voice.py`, `tests/test_main.py`, `tests/test_gui.py`, `SPEC.md`, `CONTRIBUTING.md`
**Scope:** M

## Phase 9: Giao diện web (`--web`, thay Tkinter)

Quyết định 2026-12-07: micro vẫn ở phía Python; server chỉ dùng thư viện chuẩn; web thay hẳn Tkinter. Chi tiết ở mục "web" của SPEC.

### Task 24: `web.py` + trang chat chạy end-to-end (A)
**Mô tả:** Tạo `voiceagent/web.py` (không cần `TurnBridge`: web không có luật luồng chính của Tk). `WebSession(utterance, transcribe, reply, transcript)` xử lý `send`/`talk`/`answer`/`quit`, sinh sự kiện `chat`/`status`/`ask`/`state`. `make_server(session, port, token)`: `ThreadingHTTPServer` ở `127.0.0.1`, kiểm token, `Host`, JSON ≤ 16 KB; `GET /`, `GET /events` (SSE), các `POST`. `voiceagent/static/index.html`: chat, ô chữ + Gửi, nút giữ để nói (chuột, chạm, Space), nút y/n trong chat, nút Thoát; chỉ dùng `textContent`. `__main__`: cờ `--web`, `--port`; in địa chỉ có token, mở trình duyệt; `finally` vẫn ghi WAV.

**Acceptance:**
- [x] Test `WebSession` như SPEC (send, talk, bận thì từ chối, không STT, answer đúng/sai id, quit).
- [x] Test HTTP trên `127.0.0.1` cổng 0: không token/sai token 403, `Host` lạ 403, thân > 16 KB hoặc JSON sai 400, `GET /` có token trả trang, `/events` nhận được sự kiện `chat` sau `POST /send`.
- [x] `python -m pytest -q` xanh: 157 passed.
- [x] Thủ công Windows (bạn xác nhận 2026-12-07): `--web`, gõ "Thủ đô của Pháp là gì?", nói 1 câu, "mở notepad" (Đồng ý và Không), Thoát ghi WAV + transcript.

Smoke 2026-12-07 (chương trình thật, không key, trình duyệt thay bằng `print`, gọi bằng curl): `GET /` có token 200, không token 403; `POST /send` → `/events` nhận `chat` + `state` bận → rảnh; `talk` không STT trả `NO_STT`; `POST /quit` ghi WAV, thoát mã 0, 0 underrun. Lệch spec: `reply(text, out, ask_yes_no)` vẫn in "đang nghĩ…" ra terminal; trang dùng sự kiện `status`.

**Verify:** `python -m pytest -q`; thủ công như trên.
**Dependencies:** Task 23
**Files:** `voiceagent/web.py`, `voiceagent/static/index.html`, `voiceagent/__main__.py`, `tests/test_web.py`
**Scope:** M

### Task 25: Thanh mức âm + spectrogram trên web (A)
**Mô tả:** `spectrum_levels` (mức `uint8` thay cho mã màu). `/events` gửi `meters` 10 lần/giây và `spectrum` (2 cột × 128 mức) 20 lần/giây. Trang vẽ 2 `<canvas>` 300 cột với bảng màu 256 mức như bản Tkinter, và 2 thanh mức âm.

**Acceptance:**
- [x] Test `spectrum_levels` như SPEC (128 mức, sine 1 kHz ở hàng 16, im lặng = 0, kẹp). Thêm test `live_events` và luồng `/events` có khung live.
- [x] Thủ công Windows (bạn xác nhận 2026-12-07): bật quạt, bật/tắt bypass thấy hình "sau lọc" tối nền rõ hơn; trang mở 2 phút: 0 underrun, < 2 ms/khối.

Smoke 2026-12-07 (chương trình thật, micro thật, curl đọc `/events` 2 s): 39 khung `spectrum` (~20/s), 20 khung `meters` (~10/s), 0 underrun, 0.19 ms/khối. Phổ và mức âm tính ngay trong luồng `/events` (không đưa vào queue), nên không có tab nào mở thì không có gì dồn lại. `gui.spectrum_column` dùng lại `spectrum_levels` cho tới Task 26. Sửa kèm: `POST` đọc hết thân (≤ 1 MB) trước khi trả 403/400, vì Windows reset kết nối khi đóng socket còn dữ liệu chưa đọc; `Content-Length` sai → 400.

**Verify:** `python -m pytest -q`; thủ công như trên.
**Dependencies:** Task 24
**Files:** `voiceagent/web.py`, `voiceagent/static/index.html`, `tests/test_web.py`
**Scope:** S

### Task 26: Gỡ Tkinter, nghiệm thu web (A, B)
**Mô tả:** Bỏ cờ `--gui`, xóa `gui.py` (cùng `TurnBridge`, `talk_state`, `spectrum_column`) và `tests/test_gui.py`. Sửa CONTRIBUTING (bỏ `tkinter`, `python3.13-tk`). Không file nào trong `voiceagent/` còn import tkinter.

**Acceptance:**
- [x] Test: argparse từ chối `--gui`; không file nào trong `voiceagent/` nhắc `tkinter`. 156 passed.
- [x] Success Criteria 10 trên Windows (A) và Ubuntu (B). Bạn đánh dấu xong 2026-12-07, không ghi số liệu.

2026-12-07: xóa `gui.py`, `tests/test_gui.py`, cờ `--gui`; CONTRIBUTING bỏ `python3.13-tk`; README đổi sang `--web`. Kiểm: `--gui` báo `unrecognized arguments`, `--web` mở trang (200), Thoát ghi WAV, mã 0, 0 underrun. Test `--gui` thay `open_stream` bằng hàm ném lỗi, để lỡ còn cờ thì test trượt ngay chứ không mở micro và cửa sổ.

**Verify:** `python -m pytest -q`; thủ công Success Criteria 10.
**Dependencies:** Task 25
**Files:** `voiceagent/__main__.py`, `voiceagent/gui.py` (xóa), `tests/test_gui.py` (xóa), `tests/test_web.py`, `CONTRIBUTING.md`
**Scope:** S

### Task 27: Chuẩn bị ship (A)
**Mô tả:** Từ ponytail audit và câu hỏi "ship kiểu gì" 2026-12-07: (1) tab mở lại giữa câu hỏi y/n nhận lại câu hỏi; (2) `.env.example`; (3) CI chạy pytest trên Windows và Ubuntu.

**Acceptance:**
- [x] Test: câu hỏi y/n còn mở được gửi lại cho kết nối `/events` mới; trang bỏ qua câu đã hiện. 157 passed.
- [x] `.env.example` có đúng 4 biến code đọc, giá trị rỗng; `.env` vẫn bị ignore.
- [ ] `.github/workflows/test.yml` xanh trên `windows-latest` và `ubuntu-24.04` (chạy khi mở PR).

**Dependencies:** Task 26
**Files:** `voiceagent/web.py`, `voiceagent/static/index.html`, `tests/test_web.py`, `.env.example`, `README.md`, `.github/workflows/test.yml`
**Scope:** S

## Checkpoint 6: Hoàn thành (sau Task 22, 23, 26)
- [x] Toàn bộ Success Criteria 1–10 trong SPEC.md đạt; tiêu chí 1, 4, 10 trên cả Windows 11 và Ubuntu 24.04
- [x] `/agent-skills:code-simplify` và ponytail review không còn vấn đề chặn (chạy lại cho Task 18–22)
- [x] Sẵn sàng `/agent-skills:ship`
- [x] Bạn duyệt

Đóng 2026-12-07 theo lời bạn. Ghi nhận: code-simplify Task 18–22 chạy 2026-12-07, không có thay đổi nào đáng làm (thử gộp `_browse` rồi bỏ vì dài hơn); ponytail review riêng cho Task 18–22 chưa chạy lại. Ubuntu (Task 20, tiêu chí 10) và tiêu chí 6 đánh dấu không có số liệu. Còn lệch: SPEC ghi `smoothing=0.5` mặc định, code `Params.smoothing=0.0`.

Trạng thái 2026-11-13:
- Tiêu chí 1–7: đạt trên Windows (thử tay Task 6, 6b, 17; bạn duyệt 2026-11-12).
- Tiêu chí 8, 9: chờ Task 11–12 của B.
- Tiêu chí 10 (GUI): đạt trên Windows (Task 21, 22); chờ B trên Ubuntu.
- Tiêu chí 1, 4 trên Ubuntu: chờ Task 20 của B.
- Code-simplify + ponytail audit đã chạy 2026-11-12 (chỉ sắp lại import; audit ra Task 18). Code Task 19–22 viết sau đó, chưa review lại.
- Dòng log `[tool]` cắt ở 100 ký tự (model vẫn nhận đủ kết quả).

Trạng thái 2026-12-07:
- Tiêu chí 8, 9: Task 11–12 vẫn mở.
- Tiêu chí 1, 4 trên Ubuntu: Task 20 đánh dấu xong, không có số liệu. Tiêu chí 10 trên Ubuntu: chờ Task 22.
- SPEC đổi tiêu chí 5, 6 sang chỉ dùng Gemini (bỏ Whisper 2026-11-23); code đã theo ở Task 23 (đánh dấu xong, không có số đo tiêu chí 6).
- Code Task 19–22 vẫn chưa chạy lại code-simplify + ponytail review.
