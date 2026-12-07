"""Browser UI (--web): a localhost-only stdlib HTTP server. The mic stays in Python; the page only shows and sends commands."""

import itertools
import json
import queue
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from voiceagent.voice import NO_STT, append_transcript, listen_turn

PAGE = Path(__file__).parent / "static" / "index.html"
MAX_BODY = 16 * 1024


class WebSession:
    """Turn logic behind the page, with no HTTP in it. Commands return None when accepted, else a reason."""

    def __init__(self, utterance, transcribe, reply, transcript, timeout: float = 120.0):
        self.utterance, self.transcribe, self.reply, self.transcript = utterance, transcribe, reply, transcript
        self.timeout = timeout
        self.events = queue.Queue()  # (kind, data) for the /events stream
        self.done = threading.Event()
        self.busy = self.recording = False
        self.turn_thread = None
        self.client = 0  # newest /events connection wins
        self._lock = threading.Lock()  # busy/recording: two POSTs may arrive at once
        self._asks = {}
        self._ids = itertools.count(1)
        self._last = ""

    def state(self) -> dict:
        return {"busy": self.busy, "has_stt": self.transcribe is not None}

    def emit(self, kind: str, data) -> None:
        self.events.put((kind, data))

    def out(self, text: str) -> None:
        self._last = text
        self.emit("chat", text)

    def ask_yes_no(self) -> bool:
        """Block the turn until the page answers this question's id; no answer within timeout counts as no."""
        qid, answer = next(self._ids), queue.Queue(maxsize=1)
        self._asks[qid] = answer
        self.emit("ask", {"id": qid, "text": self._last})
        try:
            return bool(answer.get(timeout=self.timeout))
        except queue.Empty:
            return False
        finally:
            self._asks.pop(qid, None)

    def send(self, text: str):
        text = text.strip()
        if not text:
            return "Câu trống."
        with self._lock:
            if self.busy or self.recording:
                return "Đang bận, chờ lượt này xong."
            self.busy = True
        self.out(f"Bạn (gõ): {text}")
        append_transcript(self.transcript, "Bạn (gõ)", text)
        self._start(text=text)
        return None

    def talk(self, action: str):
        with self._lock:
            if action == "start":
                if self.transcribe is None:
                    return NO_STT
                if self.busy or self.recording:
                    return "Đang bận, chờ lượt này xong."
                self.recording = True
                self.utterance.start()
                self.emit("status", "đang nghe…")
                return None
            if action == "stop":
                if not self.recording:
                    return "Chưa bắt đầu nói."
                self.recording, self.busy = False, True
                wav = self.utterance.stop()
            else:
                return f"Lệnh lạ: {action}"
        self._start(wav=wav)
        return None

    def answer(self, qid: int, ok: bool):
        answer = self._asks.pop(qid, None)
        if answer is None:
            return "Câu hỏi này đã hết hạn hoặc đã được trả lời."
        answer.put(ok)
        return None

    def quit(self) -> None:
        self.done.set()

    def _start(self, **kw) -> None:
        self.emit("state", self.state())
        self.turn_thread = threading.Thread(target=self._turn, kwargs=kw, daemon=True)
        self.turn_thread.start()

    def _turn(self, wav=None, text=None) -> None:
        try:
            if wav is not None:
                text = listen_turn(wav, self.transcribe, self.transcript, out=self.out)
            if text:
                self.emit("status", "đang nghĩ…")
                self.reply(text, self.out, self.ask_yes_no)
        except Exception as e:  # a broken turn must not leave the page locked
            self.out(f"Lỗi: {e}")
        finally:
            self.busy = False
            self.emit("status", "")
            self.emit("state", self.state())


def make_server(session: WebSession, port: int, token: str) -> ThreadingHTTPServer:
    """HTTP server on 127.0.0.1 only. Every request needs the session token and a localhost Host header."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # keep the terminal for the session, not access logs
            pass

        def _send(self, status: int, body: bytes = b"", content_type: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: dict) -> None:
            self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"))

        def _allowed(self, given) -> bool:
            port_ = self.server.server_address[1]
            host_ok = self.headers.get("Host") in (f"127.0.0.1:{port_}", f"localhost:{port_}")  # blocks DNS rebinding
            return host_ok and secrets.compare_digest(str(given or ""), token)

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            if not self._allowed(parse_qs(url.query).get("token", [""])[0]):
                return self._json(403, {"error": "forbidden"})
            if url.path == "/":
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if url.path == "/events":
                return self._stream()
            self._json(404, {"error": "not found"})

        def _stream(self) -> None:
            session.client += 1
            me = session.client
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            events = [("state", session.state())]
            try:
                while me == session.client and not session.done.is_set():
                    for kind, data in events:
                        self.wfile.write(f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode())
                    self.wfile.flush()
                    try:
                        events = [session.events.get(timeout=15)]
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")  # finds a closed tab within 15 s
                        events = []
                    if me != session.client:
                        for item in events:  # a newer tab took over: hand the event on
                            session.events.put(item)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # tab closed; the session keeps running

        def do_POST(self) -> None:
            if not self._allowed(self.headers.get("X-Token")):
                return self._json(403, {"error": "forbidden"})
            length = int(self.headers.get("Content-Length") or 0)
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json" or length > MAX_BODY:
                return self._json(400, {"error": "cần JSON ≤ 16 KB"})
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
                route = {
                    "/send": lambda: session.send(str(body["text"])),
                    "/talk": lambda: session.talk(str(body["action"])),
                    "/answer": lambda: session.answer(int(body["id"]), bool(body["ok"])),
                    "/quit": session.quit,
                }.get(self.path)
                if route is None:
                    return self._json(404, {"error": "not found"})
                error = route()
            except (ValueError, KeyError, TypeError):
                return self._json(400, {"error": "JSON sai hoặc thiếu trường"})
            self._json(409 if error else 200, {"error": error} if error else {"ok": True})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True  # open /events streams must not block shutdown
    return server


def run_web(session: WebSession, port: int, open_browser) -> None:
    """Serve the page until Thoát or Ctrl+C. Raises OSError when the port is taken."""
    token = secrets.token_urlsafe(16)
    server = make_server(session, port, token)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/?token={token}"
    print(f"Giao diện web: {url}")
    open_browser(url)
    try:
        while not session.done.wait(0.5):  # short waits keep Ctrl+C working on Windows
            pass
    finally:
        server.shutdown()
        server.server_close()
