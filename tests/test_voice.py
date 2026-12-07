import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.io import wavfile

import voiceagent

from voiceagent.voice import DEFAULT_GEMINI_STT_MODEL, append_transcript, gemini_transcribe, listen_turn, make_transcriber


def wav(samples):
    buf = io.BytesIO()
    wavfile.write(buf, 16000, np.asarray(samples, np.float32))
    return buf.getvalue()


WAV = wav([0.1, -0.1, 0.2])


def test_append_transcript_writes_utf8_lines(tmp_path):
    path = tmp_path / "t_transcript.md"
    append_transcript(path, "Bạn", "xin chào")
    append_transcript(path, "Bạn (gõ)", "tạm biệt")
    assert path.read_text(encoding="utf-8") == "Bạn: xin chào\nBạn (gõ): tạm biệt\n"


def test_listen_turn_prints_and_logs_text(tmp_path):
    path, lines = tmp_path / "t.md", []
    assert listen_turn(b"RIFF", lambda wav: "xin chào", path, out=lines.append) == "xin chào"
    assert "Bạn: xin chào" in lines
    assert path.read_text(encoding="utf-8") == "Bạn: xin chào\n"


def test_listen_turn_stt_error_is_reported_not_raised(tmp_path):
    def broken(wav):
        raise RuntimeError("model gone")

    path, lines = tmp_path / "t.md", []
    assert listen_turn(b"RIFF", broken, path, out=lines.append) == ""
    assert any("model gone" in line for line in lines)
    assert not path.exists()


def test_listen_turn_without_stt_asks_to_type(tmp_path):
    lines = []
    assert listen_turn(b"RIFF", None, tmp_path / "t.md", out=lines.append) == ""
    assert any("gõ chữ" in line for line in lines)


def test_listen_turn_skips_short_or_silent_utterance(tmp_path):
    path, lines = tmp_path / "t.md", []
    assert listen_turn(None, lambda wav: "x", path, out=lines.append) == ""
    assert listen_turn(b"RIFF", lambda wav: "", path, out=lines.append) == ""
    assert not path.exists()


class FakeClient:
    def __init__(self, text):
        self.text, self.calls = text, []
        self.models = self

    def generate_content(self, model, contents):
        self.calls.append((model, contents))
        return SimpleNamespace(text=self.text)


def test_gemini_sends_inline_wav_with_prompt():
    client = FakeClient(" xin chào \n")
    assert gemini_transcribe(client, "m1")(WAV) == "xin chào"
    model, (prompt, part) = client.calls[0]
    assert model == "m1" and "tiếng Việt" in prompt
    assert part == {"inline_data": {"data": WAV, "mime_type": "audio/wav"}}


def test_gemini_empty_response_gives_empty_string():
    assert gemini_transcribe(FakeClient(None), "m1")(WAV) == ""


def test_key_uses_gemini_default_model():
    clients = []

    def make_gemini(key):
        clients.append((key, FakeClient("b")))
        return clients[-1][1]

    t = make_transcriber({"GEMINI_API_KEY": "k"}, make_gemini)
    assert t(WAV) == "b"
    assert clients[0][0] == "k"
    assert clients[0][1].calls[0][0] == DEFAULT_GEMINI_STT_MODEL


def test_gemini_model_comes_from_env():
    client = FakeClient("b")
    make_transcriber({"GEMINI_API_KEY": "k", "GEMINI_STT_MODEL": "m2"}, lambda key: client)(WAV)
    assert client.calls[0][0] == "m2"


def test_no_key_gives_none_and_says_so_once():
    def no_gemini(key):
        raise AssertionError("must not build a Gemini client without a key")

    lines = []
    assert make_transcriber({}, no_gemini, out=lines.append) is None
    assert len(lines) == 1 and "GEMINI_API_KEY" in lines[0]


def test_client_error_gives_none_and_never_prints_the_key():
    key = "AIzaSECRET123"

    def broken(k):
        raise ValueError(f"bad api_key={k}")

    lines = []
    assert make_transcriber({"GEMINI_API_KEY": key}, broken, out=lines.append) is None
    assert len(lines) == 1 and "ValueError" in lines[0]
    assert key not in lines[0]


def test_import_error_is_not_blamed_on_the_key():
    def broken(key):
        raise ImportError("No module named 'google.genai'")

    lines = []
    assert make_transcriber({"GEMINI_API_KEY": "k"}, broken, out=lines.append) is None
    assert "google-genai" in lines[0] and "Không có GEMINI_API_KEY" not in lines[0]


def test_no_whisper_left_in_the_package():
    for path in Path(voiceagent.__file__).parent.glob("*.py"):
        assert "whisper" not in path.read_text(encoding="utf-8").lower(), path.name
