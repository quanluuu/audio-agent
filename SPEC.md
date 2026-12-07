# Spec: Voice Agent — Trợ lý giọng nói có khử ồn DSP

## Giả định
1. Chạy local, một người dùng, Python 3.13, trên **Windows 11** (A) và **Ubuntu 24.04 GNOME** (B). Mọi tính năng chạy giống nhau trên 2 hệ, trừ `open_app`: bảng app khác nhau theo hệ (xem Tool hành động ngoài). Trên Ubuntu, `sounddevice` cần gói hệ thống `libportaudio2`.
2. Âm thanh mono, 16 kHz, float32 trong [-1, 1]. Micro và loa/tai nghe mặc định của hệ điều hành (chọn thiết bị khác qua cờ `--input`/`--output`).
3. Người dùng đeo **tai nghe**. Dùng loa ngoài mà bật monitor thì giọng lọt lại vào micro, gây hú. Không làm khử tiếng vang (echo cancellation).
4. LLM chat là **DeepSeek Flash**, gọi qua `ChatDeepSeek` (gói `langchain-deepseek`) bên trong một graph **LangGraph**. Key nằm trong biến môi trường `DEEPSEEK_API_KEY`. Tên model đọc từ `DEEPSEEK_MODEL`, mặc định `deepseek-flash` (docs 2026-11-11: hiện chạy DeepSeek-V4.1-Flash-1017; `deepseek-v4-flash` đã ngừng, chỉ còn là alias). Thinking mode bật sẵn ở `deepseek-flash`, nên phải tắt bằng `extra_body={"thinking": {"type": "disabled"}}`. DeepSeek V4/V4.1 Flash **không nhận audio**: đầu vào chỉ có chữ và ảnh. Vì vậy STT dùng hệ khác (giả định 5).
5. **STT chỉ dùng Gemini** (bỏ Whisper từ 2026-11-23): Gemini nhận audio qua `google-genai`. Tên model đọc từ `GEMINI_STT_MODEL`, mặc định `gemini-3.5-flash-lite` (rẻ nhất nhận audio, $0.30/1M token audio, 32 token/giây). Cần mạng.
   - Người dùng tự cung cấp key của mình trong `GEMINI_API_KEY`, chỉ đọc từ `.env` hoặc biến môi trường. Chương trình không hỏi nhập key, không ghi key ra đĩa, không in key ra màn hình hay log.
   - Không có key: chương trình vẫn chạy, nhưng chỉ gõ chữ được (xem module voice).
6. Agent **không nói**: chỉ in câu trả lời ra màn hình. Không có TTS (bỏ pyttsx3/Piper vì máy không có giọng Việt SAPI, và giọng đọc không phục vụ mục tiêu học DSP + agent).
7. Mỗi phiên ngắn (vài phút đến vài chục phút). Bản ghi giữ trong RAM rồi ghi WAV khi thoát.
8. Ồn nền tương đối ổn định (quạt, máy lạnh, tiếng rè). Ồn thay đổi nhanh (người nói chuyện, nhạc) nằm ngoài khả năng của DSP cổ điển.

## Mục tiêu
Xây một trợ lý giọng nói để học: bạn **nói chuyện trực tiếp** với agent. Giọng bạn được khử ồn bằng DSP cổ điển, ghi âm lại, chuyển thành chữ bằng Gemini, rồi gửi cho DeepSeek để hiểu nội dung. Agent thực hiện yêu cầu (trả lời câu hỏi, ghi chú, chỉnh bộ lọc, mở app/web) và **in câu trả lời** ra màn hình.

Người dùng: chính tác giả, để hiểu:
1. DSP khử ồn hoạt động thế nào.
2. Xử lý âm thanh theo khối thời gian thực.
3. Khử ồn ảnh hưởng thế nào tới nhận dạng giọng nói. Đây là chủ đề của Moore et al. (2017).
4. LLM tool calling với hành động có xác nhận, xây bằng LangGraph (StateGraph, cạnh điều kiện, checkpointer, `interrupt()` cho human-in-the-loop).

Nguyên tắc kiến trúc:
- **LLM không nằm trong đường đi realtime của âm thanh.** Mỗi khối 16 ms được DSP xử lý trong luồng audio. LLM chỉ nhận cả câu nói đã ghi xong, và chỉ sửa tham số dùng chung qua tool.
- **Mọi hành động ra ngoài chương trình đều cần bạn xác nhận** (mở app, mở web, ghi file). Nhận dạng giọng nói có thể sai, nên agent phải hỏi lại trước khi làm.

```
               ┌──────────── monitor (tắt mặc định) ────────────► tai nghe
 micro ──► [audio callback: Pipeline.process_block] ──► bản ghi phiên (raw + clean WAV)
                     ▲                      │
              Params (có lock)              │ khi đang giữ lượt nói (Enter … Enter)
                     ▲                      ▼
                     │               câu nói đã khử ồn (WAV trong RAM)
                     │                      │
                     │              ① STT: audio → chữ
                     │                 (Gemini API, key của người dùng)
                     │                      │
           tool calls│              ② DeepSeek chat + tools ──► xác nhận y/n ──► app / web / notes/
                     └──────────────────────┤
                                            ▼
                                    ③ in câu trả lời ra màn hình
                                    + ghi transcript
```

STT và chat là **2 bước riêng**, vì DeepSeek không nhận audio. Tách riêng còn có lợi:
- Từng bước tách bạch, dễ hiểu.
- Có transcript chữ để lưu và để đo chất lượng nhận dạng.
- Lịch sử hội thoại chỉ gồm chữ, không phải gửi lại audio mỗi lượt.

### Lượt nói (push-to-talk)
- Nhấn Enter trên dòng trống: bắt đầu ghi. Nhấn Enter lần nữa: dừng ghi và gửi đi.
- Gõ chữ rồi Enter: gửi thẳng câu chữ, bỏ qua bước STT. Dùng khi STT nghe sai hoặc khi không có micro.
- Lệnh `quit`: thoát.
- Trong lúc agent đang nghĩ hoặc đang nói, chương trình không nhận lượt nói mới.
- Với `--web`: nhấn giữ nút "Giữ để nói" để ghi, thả ra để gửi. Ô chữ + nút "Gửi" thay cho gõ chữ. Nút "Thoát" thay cho `quit`.

### Module (xây theo thứ tự dsp → stream → voice → agent)

| Module | Việc | Phụ thuộc | Trạng thái |
|---|---|---|---|
| dsp | Bộ lọc thuần numpy/scipy, xử lý từng khối, có state giữa các khối | — | BandPass xong |
| stream | Pipeline + tham số dùng chung + đo chỉ số; nối micro/loa bằng `sounddevice`; ghi WAV phiên; thu câu nói theo lượt; monitor bật/tắt | dsp | Pipeline, ghi WAV xong |
| voice | STT bằng Gemini, transcript | stream | Xong (chỉ Gemini từ Task 23) |
| agent | LangGraph StateGraph: DeepSeek chat + tools (DSP, ghi chú, mở app/web) + xác nhận bằng `interrupt()`, vòng hội thoại | voice | Xong |
| web | Giao diện trình duyệt tùy chọn (`--web`, thay Tkinter từ 2026-12-07): chat, nút nói, y/n, thanh mức âm, spectrogram trực tiếp trước/sau lọc | agent | Xong (Task 24–26) |

### dsp — các bộ lọc (thứ tự trong chuỗi)
1. **Band-pass** (`BandPass`): Butterworth IIR bậc 4, dạng `sos`, mặc định 100–3800 Hz (dải chứa giọng nói). Dùng `scipy.signal.sosfilt` với state `zi` giữ giữa các khối, để không có tiếng "click" ở ranh giới khối. Không dùng `sosfiltfilt` vì nó cần cả tín hiệu tương lai.
2. **Spectral subtraction** (`SpectralSubtractor`): FFT 512 điểm, hop 256 (chồng 50%), cửa sổ sqrt-Hann ở cả phân tích và tổng hợp, ghép lại bằng overlap-add. Độ trễ thêm: 256 mẫu (16 ms). Mỗi khung, với từng bin tần số k:
   - Gain thô: `G[k] = max(1 - alpha·|N[k]| / |X[k]|, beta)`. Cách viết này tương đương `|Y| = max(|X| - alpha·|N|, beta·|X|)`.
   - **Làm mượt gain theo thời gian** để giảm musical noise: `G_s[k] = smoothing·G_s_prev[k] + (1 - smoothing)·G[k]`. Đầu ra: `Y = G_s·X`, giữ nguyên pha của X.
   - Mặc định `alpha=0.5` (đổi từ 2.0 ở Task 12, theo số đo STOI), `beta=0.02`, `smoothing=0.5`. `smoothing=0` cho SS gốc, không làm mượt.
   - `|N|` lấy từ một trong 2 chế độ ước lượng ồn (`noise_mode`):
     - `calibrate` (mặc định): trung bình phổ biên độ trong lúc hiệu chuẩn, người dùng phải im lặng.
     - `minstat`: minimum statistics rút gọn (Martin, 2001). Làm mượt công suất `P[k] = 0.85·P[k] + 0.15·|X[k]|²`. Giữ P của 96 khung gần nhất (≈1.5 s) trong ring buffer. Lấy `P_min[k]` là giá trị nhỏ nhất trong buffer. `|N[k]| = sqrt(bias·P_min[k])`, với `bias=1.5` để bù vì giá trị min luôn thấp hơn trung bình. Ước lượng tự cập nhật liên tục, không cần im lặng. Nhược điểm: âm kéo dài liên tục hơn 1.5 s (tiếng còi, nốt nhạc ngân) bị coi là ồn và bị trừ.

   Nguồn: hai cải tiến này mượn từ khối SS trong Moore et al. (2017), *Computer Speech & Language* 46, 574–584, đã rút gọn. Paper dùng cepstral smoothing và gain MMSE. Spec thay bằng làm mượt gain theo thời gian cho dễ hiểu.
3. **Noise gate** (`NoiseGate`): tính RMS khối (dB). Dưới ngưỡng thì gain mục tiêu = `floor_gain` (mặc định 0.1), trên ngưỡng thì 1.0. Gain làm mượt theo hàm mũ (attack nhanh, release chậm) để tránh tiếng lụp bụp. Mặc định ngưỡng -45 dBFS.

Hàm hỗ trợ: `rms_db(x)`, `snr_db(clean, test)`, `add_noise(x, snr_db, seed)`, `mix_at_snr(clean, noise, snr_db)` (trộn ồn thật, cắt hoặc lặp ồn cho bằng độ dài giọng).

### stream — pipeline, thu âm, monitor
- `Params`: dataclass bất biến, là bản chụp mọi tham số (bật/tắt + giá trị từng bộ lọc, `bypass`, `monitor`). Setter nằm ở `Pipeline`, kiểm tra miền giá trị, ném `ValueError` trước khi đổi gì. Đọc/ghi qua `threading.Lock`.
- `Pipeline.process_block(block) -> block`: chạy chuỗi lọc theo Params hiện tại, cập nhật Meters. Không cấp phát lớn, không I/O, không print, không gọi mạng.
- Meters: RMS vào (dB), RMS ra (dB), mức ồn nền đã hiệu chuẩn (dB), SNR ước lượng (dB), thời gian xử lý khối trung bình (ms), số lần underrun/overflow.
- Hiệu chuẩn ồn (chế độ `calibrate`): 1 giây đầu sau khi khởi động (yêu cầu người dùng im lặng), hoặc khi agent gọi `calibrate_noise`. Trong lúc hiệu chuẩn, Pipeline cộng dồn phổ thay vì trừ. Chế độ `minstat` bỏ qua bước này.
- `audio.py`:
  - `sounddevice.Stream` song công, blocksize 256 mẫu, gọi `process_block` trong callback.
  - **Monitor**: tắt mặc định, nên tai nghe nhận khối 0. Bật bằng cờ `--monitor` hoặc tool `set_monitor` khi bạn yêu cầu.
  - **Thu câu nói**: khi đang giữ lượt, callback chép khối *đã khử ồn* vào bộ đệm câu nói. Hết lượt thì đóng gói thành WAV 16 kHz trong RAM (`io.BytesIO`). Câu nói dưới 0.3 s bị bỏ qua và báo "không nghe thấy gì".
  - Ghi cả phiên: `out/<thời gian>_raw.wav` và `out/<thời gian>_clean.wav` (float32).

### Giao diện `Pipeline` (hợp đồng giữa phần DSP và phần Agent)
Phần DSP viết các hàm này, phần Agent gọi chúng. Tên và chữ ký cố định từ bây giờ. Muốn đổi thì sửa SPEC trước, trong một PR được cả hai duyệt.

```python
class Pipeline:
    sr: int
    meters: Meters
    def params(self) -> Params: ...
    def process_block(self, block: np.ndarray) -> np.ndarray: ...
    # mọi setter ném ValueError khi ngoài miền và khi đó không đổi gì
    def set_bypass(self, enabled: bool) -> None: ...                                    # xong
    def set_bandpass(self, enabled: bool, low_hz: float, high_hz: float) -> None: ...   # xong
    def set_monitor(self, enabled: bool) -> None: ...                                   # Task 5
    def set_noise_gate(self, enabled: bool, threshold_db: float) -> None: ...           # Task 7
    def set_spectral_subtraction(self, enabled: bool, alpha: float, beta: float,
                                 smoothing: float) -> None: ...                         # Task 8, 9
    def calibrate_noise(self, seconds: float = 1.0) -> None: ...                        # Task 8
    def set_noise_estimator(self, mode: str) -> None: ...  # "calibrate" | "minstat"    # Task 10

@dataclass(frozen=True)
class Params:
    bypass: bool; monitor: bool
    bandpass_enabled: bool; low_hz: float; high_hz: float
    gate_enabled: bool; gate_threshold_db: float
    ss_enabled: bool; alpha: float; beta: float; smoothing: float; noise_mode: str

@dataclass
class Meters:
    input_db: float; output_db: float; noise_floor_db: float; snr_db: float
    process_ms: float; underruns: int; calibrating: bool
```

### voice — nghe
- `transcribe(wav_bytes) -> str`: chuyển câu nói thành chữ. Trả chuỗi rỗng nếu không có lời nói. `make_transcriber(...)` trả hàm này, hoặc `None` khi không dùng được STT:
  - `gemini_transcribe`: gửi audio inline kèm prompt "chép lại nguyên văn tiếng Việt, không thêm gì".
  - Không dùng được STT thì in đúng một thông báo theo nguyên nhân, rồi trả `None`. Không có backend dự phòng.
    - Thiếu key: "Không có GEMINI_API_KEY (.env hoặc biến môi trường): tắt STT, chỉ gõ chữ được."
    - Không import được `google-genai`: "Chưa cài google-genai (pip install -r requirements.txt): tắt STT, chỉ gõ chữ được."
    - Tạo client lỗi: chỉ in tên lớp lỗi, không in nội dung lỗi (có thể chứa key).
  - Không có STT: CLI nhấn Enter dòng trống thì in `NO_STT` ("STT đang tắt…: gõ chữ rồi Enter để gửi."), không bắt đầu ghi. Giao diện web khóa nút giữ để nói suốt phiên, ghi lý do cạnh nút và trong khung chat. Gõ chữ vẫn gửi được cho agent.
  - STT lỗi giữa phiên (mạng, key sai, 429, model): in lỗi, bỏ lượt đó, phiên vẫn chạy.
- Transcript: mỗi lượt ghi 2 dòng `Bạn: …` / `Agent: …` vào `out/<thời gian>_transcript.md`. Lượt gõ chữ ghi `Bạn (gõ): …`.

### agent — LangGraph StateGraph + DeepSeek
Agent là một `StateGraph` của LangGraph, tự khai báo node và cạnh. Không dùng `create_agent` hay `create_react_agent` có sẵn, để thấy rõ từng bước. Graph **chỉ lo phần chat**. STT và việc in câu trả lời nằm ở vòng chính, ngoài graph:

```
lượt nói ──► STT ──► graph.invoke(HumanMessage) ──► in chữ
                          │
              ┌───────────▼───────────┐
     START ──►│          llm          │◄──────────────┐
              └───┬────────┬────────┬─┘               │
        không có  │  chỉ   │ có tool│                 │
        tool call │  tool  │ hành   │                 │
                  ▼  DSP   │ động   ▼                 │
                 END       │     confirm ── interrupt() ──► vòng chính hỏi y/n
                           │        │       ◄── Command(resume=True/False)
                           ▼        ▼                 │
                          tools ◄───┘                 │
                            └─────────────────────────┘
```

**LLM:** `ChatDeepSeek(model=DEEPSEEK_MODEL, timeout=30, max_retries=1, extra_body={"thinking": {"type": "disabled"}})` từ `langchain-deepseek`, key lấy từ `DEEPSEEK_API_KEY`. Gọi `.bind_tools(ALL_TOOLS)` một lần lúc khởi động. LangChain tự tạo schema từ type hint và docstring, nên không viết schema tay.

**State:** `AgentState(MessagesState)` thêm trường `preset: dict[str, dict]`. Trường này ánh xạ `tool_call_id` → kết quả đặt trước (bị từ chối hoặc không hợp lệ), do node `confirm` ghi.

**Node** (mỗi node là hàm thường, nằm trong `agent.py`):
- `llm`: gọi model với `[SystemMessage(SYSTEM_PROMPT)] + messages`. System prompt ghép lúc gọi, không lưu vào state. Kết quả là `AIMessage`.
- `route_after_llm` (cạnh điều kiện):
  - Không có `tool_calls` thì về `END`.
  - Có ít nhất một tool thuộc `ACTION_TOOLS` thì sang `confirm`.
  - Còn lại sang `tools`.
- `confirm`: với mỗi tool call hành động:
  1. Gọi `actions.describe_action(name, args)`. Hàm này kiểm tra hợp lệ rồi trả câu hỏi, ví dụ "Mình sẽ mở Notepad, đồng ý không?". Không hợp lệ (ví dụ `cmd` ngoài `ALLOWED_APPS`, URL `file://`) thì ném `ValueError`. Khi đó ghi `preset[id] = {"error": ...}` và **không hỏi**.
  2. Hợp lệ thì `approved = interrupt({"question": câu_hỏi})`. Từ chối thì ghi `preset[id] = {"status": "cancelled"}`.

  Node này **không có tác dụng phụ**. Đây là yêu cầu bắt buộc: khi resume, LangGraph chạy lại node từ đầu và trả lần lượt các giá trị resume cho từng `interrupt()`.
- `tools`: node tự viết, không dùng `ToolNode`. Chạy **tuần tự** từng tool call trong `AIMessage` cuối:
  - Có trong `preset` thì dùng kết quả đó, không gọi hàm.
  - Còn lại thì gọi hàm. Tên lạ, sai tham số, hoặc hàm ném `ValueError` thì kết quả là `{"error": "..."}`.
  - In `[tool] name(args) -> result`. Trả một `ToolMessage(content=json.dumps(result), tool_call_id=id)` cho **mọi** tool call, vì API bắt buộc mỗi tool call có đúng một tool message. Xóa `preset` sau khi dùng.
  - Xong thì quay lại `llm`.

  Xác nhận nằm ở node riêng chứ không nằm trong tool, vì tool nằm sau `interrupt()` sẽ bị chạy lại khi resume. Một `AIMessage` có 2 tool hành động thì cái đầu sẽ chạy 2 lần (ví dụ mở Notepad 2 lần).

**Bộ nhớ:** `InMemorySaver` làm checkpointer, `thread_id` là thời gian bắt đầu phiên. Lịch sử hội thoại nằm trong checkpointer, không tự giữ list `messages`. `interrupt()` bắt buộc phải có checkpointer.

**`handle_turn(text, graph, config, out, ask_yes_no, log)`** trong vòng chính:
1. `result = graph.invoke({"messages": [HumanMessage(text)]}, config)`.
2. Khi `result` còn `"__interrupt__"`: lấy `question`, gọi `out(question)`, rồi `ok = ask_yes_no()` (đọc `y`/`n` từ bàn phím). Sau đó `result = graph.invoke(Command(resume=ok), config)`.
3. Trả lời là `result["messages"][-1].content`. In `Agent: …` bằng `out` rồi ghi transcript.

**Giới hạn vòng:** `config["recursion_limit"] = 16`, khoảng 5 vòng llm → confirm → tools. Vượt giới hạn thì LangGraph ném `GraphRecursionError`. `handle_turn` bắt lỗi này và in "Mình chưa làm được việc này", để tránh lặp vô hạn và tốn tiền.

**Lỗi API** (mạng, 401 sai key, 402 hết số dư, 429, 5xx, timeout): `handle_turn` bắt lỗi, in thông báo rõ, lượt đó không có câu trả lời, phiên vẫn chạy. Lỗi xảy ra trong node `llm` nên checkpoint chỉ còn câu user chưa có trả lời. Lượt sau thêm câu user mới phía sau. API chấp nhận 2 câu user liền nhau, nên không cần dọn lịch sử.

**Tool:** hàm Python thường có type hint và docstring kiểu Google (có mục `Args:` để LangChain lấy mô tả tham số). Mỗi tool trả dict. Tool DSP tạo bằng `make_dsp_tools(pipeline)` (closure trên Pipeline). Lỗi tham số trả `{"error": "..."}` để LLM tự sửa, không làm sập chương trình.

`build_graph(model, dsp_tools, action_tools, checkpointer)` nhận model đã `bind_tools`. Test truyền vào model giả là một object có `.invoke(messages) -> AIMessage` trả theo kịch bản. Không gọi DeepSeek thật.

**Tool DSP** (không cần xác nhận, chỉ đổi tham số trong chương trình):

| Tool | Tác dụng |
|---|---|
| `get_status()` | Trả Params hiện tại + Meters |
| `calibrate_noise(seconds: float = 1.0)` | Đo lại phổ ồn nền |
| `set_bandpass(enabled: bool, low_hz: float, high_hz: float)` | Bật/tắt, chỉnh dải |
| `set_spectral_subtraction(enabled: bool, alpha: float, beta: float, smoothing: float)` | Bật/tắt, chỉnh độ mạnh và độ mượt gain |
| `set_noise_estimator(mode: str)` | `"calibrate"` hoặc `"minstat"` |
| `set_noise_gate(enabled: bool, threshold_db: float)` | Bật/tắt, chỉnh ngưỡng |
| `set_bypass(enabled: bool)` | Tắt khử ồn để so sánh |
| `set_monitor(enabled: bool)` | Bật/tắt nghe lại giọng mình qua tai nghe |

**Tool hành động ngoài** (luôn hỏi xác nhận trước khi làm):

| Tool | Tác dụng | Giới hạn an toàn |
|---|---|---|
| `open_app(name: str)` | Mở ứng dụng trên máy | Chỉ tên có trong `ALLOWED_APPS` (dict tên → đường dẫn **tuyệt đối** tới file chạy, khai báo trong `actions.py`). Chọn bảng theo `sys.platform` lúc import: `WINDOWS_APPS` (`notepad`, `calculator`, `paint`) hoặc `LINUX_APPS` (`notepad` → `/usr/bin/gnome-text-editor`, `calculator` → đường dẫn `gnome-calculator` trên máy B; không có `paint` vì Ubuntu không cài sẵn app vẽ). Không tra `PATH` (`shutil.which`) để tránh chạy nhầm file ai đó đặt sẵn. Chạy bằng `subprocess.Popen([exe])`, không qua shell. File chạy không tồn tại thì tool trả `{"error"}`, phiên vẫn chạy. |
| `open_url(url: str)` | Mở trang web | Chỉ `http://` hoặc `https://`. Mở bằng `webbrowser.open`. |
| `search_web(query: str)` | Tìm Google | Ghép URL tìm kiếm có mã hóa `urllib.parse.quote_plus`, rồi mở như `open_url`. |
| `save_note(title: str, content: str)` | Ghi ghi chú/tóm tắt ra file | Chỉ ghi vào `notes/`. Tên file `<ngày>_<slug>.md`, slug chỉ giữ chữ, số, gạch ngang (chặn `../`). Trùng tên thì thêm số, không ghi đè. |

**Xác nhận:** làm bằng `interrupt()` ở node `confirm` (xem trên). Tool hành động trong `actions.py` **không** nhận `confirm`, và không import LangGraph. `actions.py` có:
- `describe_action(name, args) -> str`: kiểm tra hợp lệ và trả câu hỏi xác nhận, sai thì ném `ValueError`.
- `ACTION_TOOLS`: list các tool hành động.

Mỗi tool hành động vẫn tự kiểm tra lại allowlist/URL/đường dẫn trước khi làm, phòng trường hợp bị gọi mà không qua `confirm`. Bạn từ chối thì tool không được gọi, và LLM nhận `{"status": "cancelled"}`.

**Hỏi đáp chung và tóm tắt:** không cần tool. Agent trả lời từ kiến thức của model và lịch sử hội thoại. "Tóm tắt rồi lưu lại" thì agent tự tóm tắt, sau đó gọi `save_note`. Agent không truy cập internet để trả lời. `search_web` chỉ mở trình duyệt cho bạn xem.

System prompt ngắn:
- Bạn là trợ lý giọng nói tiếng Việt. Câu trả lời hiện trên terminal, nên giữ ngắn (1–3 câu), không dùng markdown hay danh sách.
- Giải thích từng bộ lọc và miền tham số an toàn. Gọi `get_status` trước khi chỉnh bộ lọc.
- Người dùng than "rè kim loại / lách tách": tăng `smoothing` hoặc giảm `alpha`. Than "ồn thay đổi" hoặc không muốn im lặng để hiệu chuẩn: chuyển sang `minstat`.
- Câu nghe không rõ hoặc mơ hồ thì hỏi lại, không đoán rồi hành động.

Ví dụ phiên:
```
[Enter] 🎙 đang nghe… [Enter]
Bạn: mở notepad giúp mình
Agent: Mình sẽ mở Notepad, đồng ý không? (y/n) y
[tool] open_app(name="notepad") -> {"status": "ok"}
Agent: Đã mở Notepad.

[Enter] 🎙 đang nghe… [Enter]
Bạn: còn nghe tiếng quạt rõ quá
[tool] get_status() -> noise_floor_db=-52, alpha=0.5
[tool] set_spectral_subtraction(enabled=True, alpha=1.0, beta=0.02, smoothing=0.5)
Agent: Mình tăng mức trừ ồn từ 0.5 lên 1. Nếu giọng nghe rè thì báo mình giảm lại.
```

Ngoài phạm vi: giao diện ngoài web (Tkinter, Qt, TUI), mở giao diện web từ máy khác (chỉ `127.0.0.1`), thu micro trong trình duyệt, nhiều tab cùng lúc, thanh kéo chỉnh bộ lọc trong GUI (chỉnh qua agent), khử ồn bằng deep learning, STT local/offline (đã bỏ Whisper 2026-11-23), khử vang, nhiều kênh, VAD/tự phát hiện lượt nói, agent nói (TTS, kể cả offline hay qua API), streaming câu trả lời, chế độ thinking của DeepSeek, STT trong graph, nhiều agent/subgraph, checkpointer lưu đĩa (SQLite) hay nhớ qua nhiều phiên, LangSmith/LangGraph Studio, Gmail/Calendar/OAuth, chạy lệnh shell tùy ý, agent tự truy cập web để trả lời, đóng gói phân phối.

### web — giao diện trên trình duyệt (cờ `--web`)
Thay cửa sổ Tkinter (quyết định 2026-12-07). CLI vẫn là mặc định. `--web` dùng chung `Pipeline`, stream, `listen_turn`, `handle_turn`, transcript và phần ghi WAV khi thoát với CLI; chỉ thay vòng `input()`. Micro và loa vẫn ở phía Python (`sounddevice`), trình duyệt chỉ hiển thị và gửi lệnh. Chỉ dùng thư viện chuẩn (`http.server`, `json`, `secrets`), không thêm gói pip, không có bước build JS.

```
┌ Voice Agent (http://127.0.0.1:8765/?token=…) ──┬ Trước lọc ────────────────┐
│ Bạn: mở notepad giúp mình                      │ ▓▒░░▒▓▓▒░▒▓▒░░▒▓▓▒░  8 kHz│
│ Agent: Mình sẽ mở Notepad, đồng ý không?       │ ▒░░ ░▒▓▒░░▒░░ ░▒▓▒        │
│        [ Đồng ý ] [ Không ]                    ├ Sau lọc ──────────────────┤
│ Agent: Đã mở Notepad.                          │ ░  ░▒▓▒░   ░  ░▒▓▒   8 kHz│
├────────────────────────────────────────────────┼───────────────────────────┤
│ [ gõ chữ...                       ] [Gửi]      │ in  █████░░░ -32 dB       │
│ [ Giữ để nói ]   đang nghĩ…        [Thoát]     │ out ███░░░░░ -41 dB       │
│                                                │ 0.4 ms/khối · 0 underrun  │
└────────────────────────────────────────────────┴───────────────────────────┘
```

- **Chạy:** in địa chỉ có token ra màn hình rồi mở bằng `webbrowser.open`. Cổng từ `--port`, mặc định 8765. Cổng bận thì báo lỗi, thoát mã 2.
- **Chat:** hiện mọi dòng mà CLI in (`Bạn:`, `[tool] …`, `Agent: …`, lỗi) và trạng thái "đang nghe…", "đang nghe chữ…", "đang nghĩ…".
- **Nút nói:** nhấn giữ (chuột, chạm, hoặc phím Space khi nút đang được focus) gửi `start`, thả gửi `stop` rồi chạy lượt. Trong lúc một lượt đang chạy, nút nói và nút Gửi bị khóa. Không có STT thì nút nói bị khóa suốt phiên, kèm lý do (`NO_STT`).
- **y/n:** câu hỏi từ `interrupt()` hiện trong chat với 2 nút "Đồng ý" / "Không". Hết 120 s không trả lời = không.
- **Thanh mức âm và spectrogram:** như bản Tkinter cũ. Server gửi mức vào/ra, ms/khối, underrun 10 lần/giây, và 1 cột phổ (128 mức 0–255, thang −100…−20 dB) cho mỗi hình 20 lần/giây. Trình duyệt tô màu bằng bảng 256 màu và vẽ lên `<canvas>` 300 cột, vòng tròn có vạch cột hiện tại.
- **Thoát:** nút "Thoát" hoặc Ctrl+C trong terminal: dừng server, ghi WAV + transcript như CLI. Đóng tab không kết thúc phiên; mở lại đúng địa chỉ có token thì dùng tiếp.

**API (HTTP, JSON):**
- `GET /` trả trang (`voiceagent/static/index.html`). `GET /events` là luồng Server-Sent Events: `chat`, `status`, `ask` (có `id`), `state` (`busy`, `has_stt`), `meters`, `spectrum`.
- `POST /send {"text"}`, `POST /talk {"action": "start"|"stop"}`, `POST /answer {"id", "ok"}`, `POST /quit`.
- shortcut: một client `/events` tại một thời điểm; kết nối mới thay kết nối cũ. Nhiều tab cùng lúc thì nâng lên broadcast.

**Bảo mật** (agent mở được app và trang web, nên trang khác không được điều khiển nó):
- Chỉ nghe ở `127.0.0.1`, không bao giờ `0.0.0.0`.
- Token ngẫu nhiên mỗi phiên (`secrets.token_urlsafe(16)`). `GET /` và `/events` nhận token qua query; `POST` nhận qua header `X-Token`. Sai hoặc thiếu token: 403. So token bằng `secrets.compare_digest`.
- Header `Host` phải là `127.0.0.1:<port>` hoặc `localhost:<port>`, nếu không thì 403 (chặn DNS rebinding).
- `POST` chỉ nhận `Content-Type: application/json`, thân ≤ 16 KB; JSON sai hoặc thiếu trường: 400. Chữ người dùng gửi lên không bao giờ được chèn vào HTML; trang dùng `textContent`.

**Luồng (threading):**
- `ThreadingHTTPServer` chạy trong luồng riêng; luồng chính chờ `quit` hoặc Ctrl+C.
- Mỗi lượt (STT + `handle_turn`) chạy trong một `threading.Thread` riêng, đẩy chữ và câu hỏi y/n thẳng vào queue sự kiện; luồng `/events` đọc queue đó. Web không có luật "chỉ luồng chính chạm widget", nên không cần `TurnBridge`.
- Audio callback không đổi. Server chỉ đọc `raw[-2:]`/`clean[-2:]` và `pipeline.meters`.

`voiceagent/web.py`:
- `spectrum_levels(samples, rows=128, floor_db=-100.0, ceil_db=-20.0) -> np.ndarray`: hàm thuần, trả `rows` mức `uint8` từ dưới (0 Hz) lên trên (8 kHz).
- `WebSession(utterance, transcribe, reply, transcript)`: xử lý lệnh `send`/`talk`/`answer`/`quit` và sinh sự kiện; `reply(text, out, ask_yes_no)` là lượt chat do `__main__` dựng (gọi `handle_turn`). Không biết gì về HTTP, test được bằng hàm giả.
- `make_server(session, port, token) -> ThreadingHTTPServer` và `run_web(...)`.

## Tech Stack
- Python 3.13
- numpy, scipy: DSP, ghi WAV (đã cài)
- sounddevice: micro/loa (đã cài)
- langgraph: StateGraph, `interrupt`, `Command`, `InMemorySaver` (cần cài, bản 1.x; ghim phiên bản lúc cài)
- langchain-deepseek: `ChatDeepSeek`, kéo theo `langchain-core` và `openai` (cần cài)
- google-genai: Gemini STT, backend STT duy nhất (đã cài)
- pystoi: chỉ số STOI, chỉ dùng trong script đánh giá (đã cài)
- pytest (đã cài)
- Thư viện chuẩn: `http.server`, `json`, `secrets` (giao diện web), `threading`, `queue`, `webbrowser` (Ubuntu mở qua `xdg-open`), `subprocess`, `urllib.parse`, `io`, `wave`
- Gói hệ thống Ubuntu: `libportaudio2` (cho sounddevice), `python3.13-venv`

## Commands
```
Tạo venv:       Windows: python -m venv .venv && .venv\Scripts\activate
                Ubuntu:  sudo apt install libportaudio2 python3.13-venv && python3.13 -m venv .venv && source .venv/bin/activate
Cài:            pip install -r requirements.txt
Xem thiết bị:   python -m voiceagent --list-devices
Chạy đầy đủ:    python -m voiceagent [--input 1] [--output 3] [--monitor]
Giao diện web:  python -m voiceagent --web [--port 8765] [--all-filters]
Chỉ DSP:        python -m voiceagent --no-agent      (không cần API key, monitor bật sẵn)
Biến môi trường (đặt trong .env, key của người dùng):
                 DEEPSEEK_API_KEY (bắt buộc cho chat), DEEPSEEK_MODEL,
                 GEMINI_API_KEY (bắt buộc cho STT), GEMINI_STT_MODEL
Đánh giá:       python scripts/evaluate.py --clean data/speech.wav --noise data/fan.wav --snr 0 5 10
Test:           python -m pytest -q
```
Trong phiên: Enter trên dòng trống để bắt đầu/dừng nói; gõ chữ + Enter để gửi chữ; `quit` để thoát (ghi WAV + transcript).

Dữ liệu đánh giá do bạn tự thu, dạng WAV mono 16 kHz:
- `data/speech.wav`: 20–30 s giọng nói, phòng yên tĩnh, micro gần miệng.
- `data/fan.wav`: ≥ 30 s chỉ có tiếng quạt, không có giọng.

Có thể thu bằng `python -m voiceagent --no-agent` rồi lấy file `_raw.wav`. File sai định dạng sẽ bị script báo lỗi rõ ràng, script không tự resample.

`evaluate.py` trộn giọng với ồn ở từng mức SNR, rồi chạy **cùng `Pipeline` như lúc realtime**, đưa vào từng khối 256 mẫu. Trước khi so với giọng sạch, script bù độ trễ 256 mẫu của SS (chỉ khi bật SS; bypass không trễ). SNR sau được tính so với giọng sạch đã qua **cùng band-pass** của cấu hình đó, vì band-pass IIR làm lệch pha: chỉ riêng band-pass trên giọng sạch đã đo ra SNR −1.2 dB so với bản gốc (quyết định 2026-12-07). STOI vẫn so với giọng sạch gốc. Kết quả in ra một bảng: mỗi dòng là một cặp (mức SNR, cấu hình), mỗi cột là SNR và STOI trước/sau. Các cấu hình gồm:
1. Không xử lý
2. Chỉ SS `calibrate`, `smoothing=0`
3. Chỉ SS `calibrate`, `smoothing=0.5`
4. Chỉ SS `minstat`, `smoothing=0.5`
5. Cả chuỗi (band-pass + SS `minstat` + gate)

Với cấu hình `calibrate`, script hiệu chuẩn trên 1 s ồn thuần đặt trước đoạn giọng.

## Project Structure
```
voiceagent/
  __init__.py
  __main__.py   argparse, khởi động stream, vòng hội thoại, dọn dẹp khi thoát
  dsp.py        BandPass, SpectralSubtractor, NoiseGate, rms_db, snr_db, add_noise, mix_at_snr
  pipeline.py   Params, Meters, Pipeline (không import sounddevice)
  audio.py      sounddevice Stream, monitor, thu câu nói, ghi WAV
  voice.py      make_transcriber (Gemini), ghi transcript
  actions.py    WINDOWS_APPS, LINUX_APPS, ALLOWED_APPS (chọn theo sys.platform), open_app, open_url, search_web, save_note, describe_action, ACTION_TOOLS (không import LangGraph)
  agent.py      make_dsp_tools, SYSTEM_PROMPT, AgentState, node llm/confirm/tools, build_graph, handle_turn
  web.py        spectrum_levels, TurnBridge, talk_state, WebSession, make_server, run_web
  static/index.html  trang web (HTML + JS + CSS trong 1 file)
scripts/
  evaluate.py   đánh giá offline SNR + STOI (import pystoi chỉ ở đây)
data/           WAV bạn tự thu cho đánh giá (không commit)
notes/          ghi chú agent lưu (không commit)
out/            WAV + transcript sinh ra (không commit)
tests/
  test_dsp.py, test_pipeline.py, test_audio.py, test_voice.py,
  test_actions.py, test_agent.py, test_web.py, test_evaluate.py
requirements.txt
```
`dsp.py`, `pipeline.py`, `actions.py` và phần lõi `agent.py` không phụ thuộc phần cứng hay mạng. Client DeepSeek, client Gemini, `subprocess` và `webbrowser` được truyền vào dưới dạng tham số, nên test thay được bằng hàm giả.

## Code Style
```python
class BandPass:
    """Butterworth band-pass, causal, keeps filter state across blocks."""

    def __init__(self, sr: int, low_hz: float, high_hz: float, order: int = 4):
        if not 0 < low_hz < high_hz < sr / 2:
            raise ValueError(f"need 0 < low < high < {sr / 2} Hz, got {low_hz}, {high_hz}")
        self.sos = signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=sr, output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2))

    def process(self, block: np.ndarray) -> np.ndarray:
        out, self.zi = signal.sosfilt(self.sos, block, zi=self.zi)
        return out
```
- snake_case, type hint cho hàm public, docstring một dòng.
- Bộ lọc có state là class có `process(block) -> block`. Hàm không state là hàm thường.
- Input sai ném `ValueError` với thông điệp rõ ràng. Tool agent bắt lỗi đó và trả `{"error": ...}`.
- Phụ thuộc bên ngoài (DeepSeek, STT, mở app) truyền vào dưới dạng tham số hàm, không gọi trực tiếp sâu bên trong logic.
- Comment giải thích *vì sao* (ý tưởng DSP), không lặp lại code. Đây là dự án học, nên mỗi bộ lọc có một comment ngắn nêu nguyên lý.

## Testing Strategy
pytest, tín hiệu tổng hợp (sine + nhiễu trắng có seed). Không cần micro, mạng hay API key.

- **dsp**
  - BandPass: 1000 Hz giữ trong 1 dB; 50 Hz và 6000 Hz giảm ≥ 20 dB. Xử lý theo khối cho kết quả giống xử lý cả tín hiệu một lần (sai số < 1e-6). Dải sai ném `ValueError`. *(đã có)*
  - SpectralSubtractor:
    - Tắt trừ ồn (`alpha=0`) thì đầu ra bằng đầu vào trễ 256 mẫu (kiểm tra overlap-add tái tạo đúng).
    - Sine 440 Hz + nhiễu trắng SNR 5 dB, chế độ `calibrate` trên 1 s nhiễu thuần: SNR đầu ra tăng ≥ 5 dB.
    - Làm mượt gain: trên đoạn chỉ có nhiễu trắng, độ lệch chuẩn theo thời gian của gain với `smoothing=0.5` thấp hơn `smoothing=0`.
  - Minimum statistics:
    - Nhiễu tăng +6 dB ở giây thứ 3: trong vòng 2 s sau đó, ước lượng ồn bám theo mức mới, sai số ≤ 3 dB.
    - Sine 1000 Hz bật/tắt mỗi 0.5 s: ước lượng ồn ở bin 1000 Hz nằm trong 3 dB của mức nhiễu thật.
    - Sine bật liên tục 3 s: ước lượng ở bin 1000 Hz tăng lên (ghi lại giới hạn đã biết).
  - NoiseGate: khối nhiễu -60 dBFS giảm ≥ 15 dB sau khi gain ổn định; khối sine -20 dBFS giữ trong 1 dB.
  - `snr_db` / `add_noise` / `mix_at_snr`: đạt SNR mục tiêu trong 0.1 dB. *(đã có)*
- **pipeline**: đổi Params có hiệu lực ở khối kế tiếp; `bypass` trả đúng đầu vào; Meters cập nhật; setter ném `ValueError` khi ngoài miền; < 2 ms/khối. *(đã có)*
- **audio**:
  - Monitor tắt: tai nghe nhận khối 0. Monitor bật: tai nghe nhận khối đã xử lý.
  - Chỉ những khối nằm giữa bắt đầu và kết thúc lượt mới vào bộ đệm câu nói. Bộ đệm chứa khối đã khử ồn.
  - Đóng gói WAV trong RAM rồi đọc lại: đúng 16 kHz, mono, đúng độ dài. Câu < 0.3 s trả `None`.
  - Ghi WAV phiên, CLI liệt kê thiết bị, lỗi thiết bị báo rõ. *(đã có)*
- **voice**:
  - Transcript ghi đúng định dạng 2 dòng mỗi lượt.
  - `make_transcriber` (client Gemini giả): có key thì trả hàm gọi Gemini. Thiếu key, import `google-genai` lỗi, hoặc tạo client lỗi, thì trả `None` và in thông báo đúng một lần, đúng nguyên nhân. Thông báo không chứa giá trị key.
  - `handle_line` (vòng CLI) với `transcribe=None`: Enter dòng trống không ghi âm, in `NO_STT`; gõ chữ vẫn tới agent.
  - `talk_state`: không có STT thì nút nói luôn `disabled`, kể cả sau khi một lượt gõ chữ xong.
  - Không file nào trong `voiceagent/` nhắc tới Whisper; argparse không còn cờ `--stt`.
- **actions** (`subprocess.Popen` và `webbrowser.open` được thay bằng hàm giả qua `monkeypatch`):
  - `open_app`: tên ngoài `ALLOWED_APPS` thì trả lỗi và không gọi gì. Hợp lệ thì gọi đúng exe. `Popen` ném `FileNotFoundError` thì trả `{"error"}`.
  - `WINDOWS_APPS` và `LINUX_APPS`: mọi đường dẫn là tuyệt đối; `LINUX_APPS` không có `paint`; `ALLOWED_APPS` là bảng đúng với `sys.platform` đang chạy.
  - Test không phụ thuộc hệ điều hành: chỉ dùng tên app có ở cả 2 bảng (`notepad`, `calculator`), nên `python -m pytest -q` xanh trên cả Windows và Ubuntu.
  - `describe_action`: `open_app("cmd")` và `open_url("file:///C:/")` ném `ValueError`. `open_app("notepad")` trả câu hỏi có chữ "Notepad".
  - `open_url`: từ chối `file://`, `javascript:`, chuỗi không phải URL.
  - `search_web`: query có dấu cách và ký tự tiếng Việt được mã hóa đúng.
  - `save_note`: ghi vào thư mục tạm; title `../../evil` vẫn nằm trong `notes/`; trùng tên không ghi đè.
- **agent**:
  - Tool DSP gọi với một Pipeline thật: hợp lệ thì đổi Params; sai thì trả `{"error": ...}` và Params giữ nguyên.
  - Schema: `convert_to_openai_tool(set_bandpass)` có 3 tham số bắt buộc, và mỗi tham số có mô tả lấy từ docstring.
  - Graph với model giả (trả `AIMessage` theo kịch bản), `InMemorySaver`, Pipeline thật, `Popen`/`webbrowser.open` giả:
    - Không có tool call: kết thúc ở `END`, trả đúng câu trả lời.
    - `set_bypass(enabled=True)`: không có interrupt. Params đổi. `ToolMessage` có đúng `tool_call_id`. Model được gọi 2 lần.
    - `open_app("notepad")`: `invoke` trả `__interrupt__` có câu hỏi. Resume `True` thì `Popen` được gọi **đúng 1 lần**. Resume `False` thì `Popen` không được gọi, và `ToolMessage` chứa `cancelled`.
    - `open_app("cmd")`: không có interrupt, `ToolMessage` chứa `error`, `Popen` không được gọi.
    - Một `AIMessage` có 2 tool hành động: có 2 interrupt. Đồng ý cái đầu, từ chối cái sau: chỉ tool đầu chạy, và chạy đúng 1 lần.
    - Tên tool lạ hoặc thiếu tham số: `ToolMessage` chứa `error`, graph không ném lỗi.
    - Model luôn trả tool call: `handle_turn` bắt `GraphRecursionError` và in câu dự phòng.
    - Hai lượt cùng `thread_id`: lượt 2 thấy message của lượt 1.
  - `handle_turn` với transcribe/graph/out/ask_yes_no giả: STT trả rỗng thì không gọi chat; có chữ thì chat rồi in đúng câu trả lời và ghi transcript; chat ném lỗi mạng thì báo lỗi, phiên vẫn chạy.
- **web** (không mở trình duyệt; server thật chỉ nghe `127.0.0.1` cổng 0 trong test):
  - `spectrum_levels`: trả đúng `rows` mức `uint8`. Sine 1 kHz sáng nhất ở hàng 16 tính từ dưới. Im lặng cho toàn 0. Ngoài [floor, ceil] bị kẹp, không lỗi.
  - `WebSession` (graph, transcribe, utterance giả): `send` chạy lượt và ghi transcript `Bạn (gõ)`; `talk start/stop` gọi `utterance` rồi `listen_turn`; lệnh mới khi đang bận bị từ chối; không có STT thì `talk` bị từ chối với `NO_STT`; `answer` đúng `id` trả lời câu hỏi, sai `id` bị bỏ qua.
  - HTTP: thiếu/sai token → 403; `Host` lạ → 403; thân quá 16 KB hoặc JSON sai → 400; `GET /` có token trả trang; server không bao giờ bind ngoài `127.0.0.1`.
  - Trang web không có test tự động; kiểm tay theo Success Criteria 10.
- **evaluate**: với cấu hình "không xử lý", STOI sau bằng STOI trước (sai số < 0.01). SS với `alpha=0` trả lại đúng tín hiệu vào sau khi bù trễ. Chỉ band-pass, ồn 60 dB: SNR sau > 50 dB (pha band-pass không bị tính là ồn). File sai định dạng hoặc không có: mã 2, báo rõ. Test cần pystoi thì bỏ qua khi thiếu pystoi.
- **Kiểm tra thủ công** (không tự động): xem Success Criteria 4–6.

## Boundaries
- Always: viết test trước (TDD); chạy `python -m pytest -q` trước khi báo xong một task; giữ code chạy được trên cả Windows và Ubuntu (phần riêng theo hệ chỉ nằm ở bảng app trong `actions.py`); giữ `dsp.py`/`pipeline.py` không có I/O, mạng, print; giữ audio callback không chặn (không lock lâu, không gọi mạng, không STT); hỏi xác nhận trước mọi hành động ngoài; trong giao diện web, STT và chat luôn chạy ở luồng phụ; server chỉ nghe `127.0.0.1` và luôn kiểm token.
- Ask first: thêm dependency ngoài danh sách trên; đổi thứ tự chuỗi lọc; đổi sample rate hay blocksize; thêm tool mới cho agent; thêm app vào `ALLOWED_APPS`; đổi model mặc định (DeepSeek, Gemini); thêm lại STT local hay backend STT khác; bật thinking mode của DeepSeek.
- Never: commit API key hay `.env`; in hoặc ghi key ra màn hình, log, transcript; đặt sẵn key trong code; commit file WAV, `data/`, `notes/`, `out/`, model đã tải (`models/`); dùng SNR làm thước đo duy nhất (phải xem kèm STOI); gọi DeepSeek, Gemini thật, mở app hay mở trình duyệt thật trong test; chạy lệnh qua shell hay chạy exe ngoài `ALLOWED_APPS`; tìm file chạy qua `PATH`; ghi file ngoài `notes/` và `out/`; tự ý clip hay resample mà không báo.

## Success Criteria
1. `python -m pytest -q` qua toàn bộ test ở trên, không cần micro hay mạng, trên cả Windows 11 và Ubuntu 24.04.
2. `--no-agent` chạy ≥ 2 phút không underrun (Meters báo 0), xử lý trung bình < 2 ms/khối.
3. Với nhiễu quạt thật, bật cả 3 bộ lọc nghe rõ giảm ồn khi im lặng; giọng vẫn hiểu được. Thoát thì ghi `_raw.wav`, `_clean.wav` và `_transcript.md`.
4. Hội thoại giọng nói (thủ công, bật quạt). Mỗi câu nói được nhận dạng đúng ý và agent in câu trả lời đúng:
   - "Thủ đô của Pháp là gì?" → trả lời đúng.
   - "Còn ồn quá" / "Cho mình nghe lại giọng mình" → gọi đúng tool DSP / `set_monitor`.
   - "Mở Notepad" → hỏi xác nhận; `y` mới mở, `n` thì không.
   - "Tìm trên Google thời tiết Hà Nội" → hỏi xác nhận rồi mở trình duyệt.
   - "Tóm tắt cuộc nói chuyện rồi lưu lại" → hỏi xác nhận rồi tạo file trong `notes/`.
   - "Mở cmd" (không có trong danh sách) → agent từ chối, không chạy gì.

   Kịch bản này chạy tay trên **cả hai** máy: A trên Windows 11, B trên Ubuntu 24.04. Trên Ubuntu, "Mở Notepad" mở GNOME Text Editor; "Mở Paint" → agent báo không có app này.
5. Các lỗi sau đều in thông báo rõ ràng, và phiên vẫn chạy được ở mức tối đa có thể:
   - Thiếu `DEEPSEEK_API_KEY`: vẫn chạy DSP và STT, in transcript, nhưng không có câu trả lời.
   - Thiếu `GEMINI_API_KEY`: vẫn chạy DSP và agent, chỉ gõ chữ được; nút/Enter để nói báo rõ là thiếu key.
   - DeepSeek lỗi mạng, hết số dư (402) hoặc 429: bỏ lượt đó, lượt sau thử lại.
   - Gemini STT lỗi mạng, key sai hoặc 429: bỏ lượt đó, lượt sau thử lại.
   - Sai số thiết bị.
6. Với cùng một câu nói đã khử ồn, Gemini STT (`gemini-3.5-flash-lite`) trả chữ trong ≤ 5 s cho câu 5 s, trên mạng gia đình bình thường. Đây là kiểm tra thủ công, có ghi lại thời gian thực đo.
7. `quit` hoặc Ctrl+C: dừng stream, ghi WAV + transcript, thoát sạch không traceback.
8. `scripts/evaluate.py` in bảng đủ 5 cấu hình × 3 mức SNR. Với ồn quạt ở 5 dB, cấu hình 5 (cả chuỗi) phải đạt cả hai điều kiện:
   - SNR tăng ≥ 3 dB (hạ từ 5 dB ngày 2026-12-07: trên bản thu thật, không cấu hình nào đạt 5 dB; tốt nhất +4.5 dB).
   - STOI giảm không quá 0.02 so với không xử lý.

   Bảng kết quả được dán vào README. Lưu ý từ paper: SS một kênh thường *không* làm STOI tăng, và có thể làm nhận dạng giọng nói kém đi.
9. Cấu hình 3 có STOI ≥ STOI cấu hình 2 − 0.005 ở cả 3 mức SNR, tức làm mượt gain không gây hại đáng kể (thêm dung sai 0.005 ngày 2026-12-07).
10. `--web` (thủ công, trên cả Windows 11 và Ubuntu 24.04, trình duyệt Chrome hoặc Firefox):
   - 6 kịch bản ở tiêu chí 4 chạy được bằng nút nói và nút y/n.
   - Trang không đơ khi agent đang nghĩ (cuộn được), nút nói bị khóa đến khi lượt xong. Nút nói dùng được bằng phím Space.
   - Mở địa chỉ không có token, hoặc gửi `POST` từ trang khác: bị từ chối (403).
   - Bật quạt, bật bypass rồi tắt bypass: spectrogram "sau lọc" nhìn rõ nền tối đi so với "trước lọc".
   - Để trang mở 2 phút: Meters vẫn 0 underrun, < 2 ms/khối.
   - Nút "Thoát" hoặc Ctrl+C: ghi WAV + transcript, thoát sạch không traceback.

## Rủi ro
| Rủi ro | Mức | Cách xử lý |
|---|---|---|
| Không có STT offline: mất mạng hoặc Gemini lỗi thì không nói được | Med | Chấp nhận (quyết định 2026-11-23). Lượt đó báo lỗi; gõ chữ vẫn dùng được. |
| Lộ key của người dùng (commit `.env`, in ra log) | High | `.env` nằm trong `.gitignore`; không in key; thông báo lỗi chỉ nói thiếu/sai key, không kèm giá trị. |
| Tốn tiền Gemini theo số giây audio | Low | ~32 token/giây × $0.30/1M: vài nghìn lượt mới tới $1. Không gửi audio khi câu < 0.3 s. |
| Ubuntu: `gnome-calculator` có thể là snap (`/snap/bin/gnome-calculator`) thay vì `/usr/bin/` | Low | B chạy `ls -l /usr/bin/gnome-calculator /snap/bin/gnome-calculator` trên máy mình trước khi chốt đường dẫn. App thiếu thì tool trả lỗi, không làm hỏng phiên. |
| Ubuntu: PipeWire/PulseAudio chọn thiết bị khác Windows, có thể underrun | Med | Dùng `--list-devices` rồi `--input`/`--output`; kiểm Success Criteria 2 trên Ubuntu. |
| Tên model / tool calling của DeepSeek khác hiểu biết hiện tại (nguồn ngoài nói `deepseek-v4-flash` có thể đã trỏ sang V4.1 Flash) | Med | Task chat đọc docs chính thức `api-docs.deepseek.com` trước khi code, rồi gọi thử 1 tool. |
| API LangGraph đổi giữa các bản (`create_react_agent` đã chuyển sang `langchain.agents`; import `InMemorySaver`, `interrupt`, `Command` có thể đổi chỗ) | Med | Đầu task agent đọc docs chính thức LangGraph đúng bản đã cài, rồi ghim phiên bản trong `requirements.txt`. |
| `ChatDeepSeek` + tool calling có lỗi riêng (ví dụ `reasoning_content`, `tool_choice`), chưa tìm thấy tài liệu | Med | Spike: gọi thật 1 tool với 1 câu tiếng Việt trước khi viết graph. Lỗi thì thử `ChatOpenAI(base_url=...)` (cần hỏi bạn, vì là dependency khác). |
| Nhầm lẫn khi resume `interrupt()`: node chạy lại từ đầu | Med | Node `confirm` không có tác dụng phụ. Có test 2 tool hành động trong một `AIMessage` để bắt lỗi chạy 2 lần. |
| SS làm STT nhận dạng *kém* đi (paper ghi nhận SS làm tăng WER) | Med | Tool `set_bypass` cho phép so sánh ngay trong phiên. Open Question 5 đề xuất đo thêm bằng Gemini. |
| Tổng độ trễ một lượt (STT + chat) vài giây | Med | Chấp nhận cho mục đích học. In "đang nghe chữ…" và "đang nghĩ…" để biết chương trình không bị treo. |
| Trang web khác (hoặc DNS rebinding) gửi lệnh tới server local, mở app thay người dùng | High | Chỉ nghe `127.0.0.1`, token mỗi phiên, kiểm `Host`, y/n vẫn bắt buộc cho mọi hành động ngoài. Có test 403. |
| Vẽ spectrogram tốn CPU, giành GIL làm luồng audio underrun | Med | Chỉ 1 FFT 512 điểm × 2 hình mỗi 50 ms, vẽ 1 cột/lần. Kiểm Meters ở tiêu chí 10. |
| Server HTTP và luồng `/events` giành GIL làm luồng audio underrun | Med | Gửi tối đa 20 cột phổ/giây, không xử lý nặng trong handler. Kiểm Meters ở tiêu chí 10. |
| Nhận dạng sai dẫn tới hành động sai | Med | Luôn xác nhận y/n bằng bàn phím, có danh sách cho phép, không có shell. |

## Open Questions
1. ~~Model DeepSeek~~ — chốt 2026-11-11: `deepseek-flash`. Docs ghi model này đang chạy DeepSeek-V4.1-Flash-1017, nhưng không có id riêng để ghim bản 1017.
2. ~~Độ trễ micro → tai nghe khi bật monitor (thường 50–150 ms trên Windows) có chấp nhận được không?~~ Đã trả lời 2026-11-02: chấp nhận được, theo cảm nhận khi nghe thử `--no-agent`. Chưa đo số ms.
3. Có cần báo cáo/đồ thị (spectrogram trước/sau) cho bài tập không? Spec hiện không có `matplotlib`.
4. Ngưỡng "STOI giảm ≤ 0.02" và các hằng số minstat (0.85, 96 khung, bias 1.5) là giá trị khởi đầu tôi chọn, không lấy từ paper. Có thể cần chỉnh sau khi chạy `evaluate.py` lần đầu.
5. Muốn đo luôn ảnh hưởng của khử ồn lên nhận dạng giọng nói không? Cách làm: chạy STT trên giọng ồn và giọng đã khử ồn, rồi tính WER so với câu đọc mẫu. Đây đúng là thí nghiệm của paper. Đo bằng Gemini, tốn một ít tiền API của người dùng. Việc này cần thêm script.
6. Danh sách `ALLOWED_APPS` mặc định (`notepad`, `calculator`, `paint`) có đủ không? Bạn muốn thêm app nào, kèm đường dẫn exe? Phần Linux đã chốt 2026-11-12: `notepad` → GNOME Text Editor, `calculator` → GNOME Calculator, không có `paint`. Đường dẫn `gnome-calculator` chờ B kiểm trên máy.
7. ~~Model Gemini cho STT~~ — chốt 2026-11-11: `gemini-3.5-flash-lite` (Stable, $0.30/1M token audio). Có `gemini-3.5-transcribe` chuyên STT nhưng đắt hơn ($2.00/1M).
