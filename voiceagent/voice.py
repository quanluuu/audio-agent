"""Listening (STT) and the session transcript."""

from pathlib import Path
from typing import Callable

DEFAULT_GEMINI_STT_MODEL = "gemini-3.5-flash-lite"  # cheapest stable model with audio input (2026-11)
NO_STT = "STT đang tắt (xem thông báo lúc khởi động): gõ chữ rồi Enter để gửi."
GEMINI_PROMPT = "Chép lại nguyên văn lời nói tiếng Việt trong đoạn audio. Không thêm gì khác."


def gemini_transcribe(client, model: str) -> Callable[[bytes], str]:
    """Return transcribe(wav_bytes) -> text, sending the WAV inline to Gemini."""

    def transcribe(wav_bytes: bytes) -> str:
        part = {"inline_data": {"data": wav_bytes, "mime_type": "audio/wav"}}
        response = client.models.generate_content(model=model, contents=[GEMINI_PROMPT, part])
        return (response.text or "").strip()

    return transcribe


def _make_gemini(key: str):
    from google import genai  # optional package: missing means no STT, typing still works
    return genai.Client(api_key=key)


def make_transcriber(env, make_gemini=_make_gemini, out=print) -> Callable[[bytes], str] | None:
    """Return Gemini transcribe(wav_bytes) -> text, or None (with one message) when STT is not usable."""
    key = env.get("GEMINI_API_KEY")
    if not key:
        out("Không có GEMINI_API_KEY (.env hoặc biến môi trường): tắt STT, chỉ gõ chữ được.")
        return None
    try:
        client = make_gemini(key)
    except ImportError:
        out("Chưa cài google-genai (pip install -r requirements.txt): tắt STT, chỉ gõ chữ được.")
        return None
    except Exception as e:  # only the type: SDK messages could one day echo the key
        out(f"Không tạo được client Gemini ({type(e).__name__}): tắt STT, chỉ gõ chữ được.")
        return None
    return gemini_transcribe(client, env.get("GEMINI_STT_MODEL") or DEFAULT_GEMINI_STT_MODEL)


def append_transcript(path, speaker: str, text: str) -> None:
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(f"{speaker}: {text}\n")


def listen_turn(wav: bytes | None, transcribe, transcript, out=print) -> str:
    """Transcribe one utterance, print it and log it. Returns the text ("" if nothing). Never raises."""
    if wav is None:
        out("Câu quá ngắn, bỏ qua.")
        return ""
    if transcribe is None:
        out(NO_STT)
        return ""
    out("đang nghe chữ…")
    try:
        text = transcribe(wav)
    except Exception as e:  # network/model failure: drop this turn, keep the session alive
        out(f"Lỗi STT: {e}")
        return ""
    if not text:
        out("(không nghe được lời nào)")
        return ""
    out(f"Bạn: {text}")
    append_transcript(transcript, "Bạn", text)
    return text
