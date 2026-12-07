import http.client
import json
import threading

import numpy as np
import pytest

from voiceagent.voice import NO_STT
from voiceagent.pipeline import Meters
from voiceagent.web import WebSession, live_events, make_server, spectrum_levels

TOKEN = "t0k"


class FakeUtterance:
    def __init__(self):
        self.started = 0

    def start(self):
        self.started += 1

    def stop(self):
        return b"RIFF"


def drain(session):
    items = []
    while not session.events.empty():
        items.append(session.events.get_nowait())
    return items


def chats(events):
    return [data for kind, data in events if kind == "chat"]


def make_session(tmp_path, transcribe=lambda wav: "xin chào", reply=None, timeout=5.0):
    replies = []

    def default_reply(text, out, ask_yes_no):
        replies.append(text)
        out(f"Agent: đã nghe '{text}'")

    s = WebSession(FakeUtterance(), transcribe, reply or default_reply, tmp_path / "t.md", timeout=timeout)
    return s, replies


def finish(session):
    session.turn_thread.join(5)
    assert not session.turn_thread.is_alive()


def test_send_runs_a_turn_and_logs_typed_text(tmp_path):
    s, replies = make_session(tmp_path)
    assert s.send("chào bạn") is None
    finish(s)
    assert replies == ["chào bạn"]
    events = drain(s)
    assert "Bạn (gõ): chào bạn" in chats(events) and "Agent: đã nghe 'chào bạn'" in chats(events)
    assert ("state", {"busy": False, "has_stt": True}) == [e for e in events if e[0] == "state"][-1]
    assert (tmp_path / "t.md").read_text(encoding="utf-8") == "Bạn (gõ): chào bạn\n"


def test_empty_text_is_refused(tmp_path):
    s, replies = make_session(tmp_path)
    assert s.send("   ")
    assert replies == [] and s.turn_thread is None


def test_talk_start_then_stop_transcribes_and_replies(tmp_path):
    s, replies = make_session(tmp_path)
    assert s.talk("start") is None
    assert s.utterance.started == 1
    assert s.talk("stop") is None
    finish(s)
    assert replies == ["xin chào"]
    assert "Bạn: xin chào" in chats(drain(s))


def test_stop_without_start_is_refused(tmp_path):
    s, _ = make_session(tmp_path)
    assert s.talk("stop")
    assert s.talk("sideways")


def test_talk_without_stt_is_refused_with_reason(tmp_path):
    s, _ = make_session(tmp_path, transcribe=None)
    assert s.talk("start") == NO_STT
    assert s.utterance.started == 0
    assert s.state() == {"busy": False, "has_stt": False}


def test_new_command_while_busy_is_refused(tmp_path):
    gate = threading.Event()

    def slow_reply(text, out, ask_yes_no):
        gate.wait(5)

    s, _ = make_session(tmp_path, reply=slow_reply)
    assert s.send("một") is None
    assert s.send("hai")
    assert s.talk("start")
    gate.set()
    finish(s)
    assert s.send("ba") is None
    finish(s)


def test_answer_with_the_right_id_resolves_the_question(tmp_path):
    answers = []

    def asking_reply(text, out, ask_yes_no):
        out("Agent: Mình sẽ mở Notepad, đồng ý không? (y/n)")
        answers.append(ask_yes_no())

    s, _ = make_session(tmp_path, reply=asking_reply)
    s.send("mở notepad")
    kind, ask = s.events.get(timeout=5)
    while kind != "ask":
        kind, ask = s.events.get(timeout=5)
    assert "Notepad" in ask["text"]
    assert s.answer(ask["id"] + 99, True)  # wrong id: refused, question still open
    assert s.answer(ask["id"], True) is None
    finish(s)
    assert answers == [True]
    assert s.answer(ask["id"], False)  # already answered


def test_unanswered_question_times_out_as_no(tmp_path):
    answers = []
    s, _ = make_session(tmp_path, reply=lambda text, out, ask: answers.append(ask()), timeout=0.05)
    s.send("mở notepad")
    finish(s)
    assert answers == [False]


def test_quit_sets_the_event(tmp_path):
    s, _ = make_session(tmp_path)
    s.quit()
    assert s.done.is_set()


# --- HTTP ---------------------------------------------------------------

@pytest.fixture
def server(tmp_path):
    s, replies = make_session(tmp_path)
    srv = make_server(s, 0, TOKEN)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, s, replies
    srv.shutdown()
    srv.server_close()


def request(srv, method, path, body=None, token=TOKEN, host=None, content_type="application/json"):
    port = srv.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Host": host or f"127.0.0.1:{port}"}
    if token is not None:
        headers["X-Token"] = token
    if body is not None:
        headers["Content-Type"] = content_type
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, data


def test_server_binds_loopback_only(server):
    srv, _, _ = server
    assert srv.server_address[0] == "127.0.0.1"


def test_page_needs_the_token(server):
    srv, _, _ = server
    assert request(srv, "GET", "/")[0] == 403
    assert request(srv, "GET", "/?token=wrong")[0] == 403
    status, page = request(srv, "GET", f"/?token={TOKEN}")
    assert status == 200 and b"<html" in page.lower()


def test_post_needs_the_token(server):
    srv, _, replies = server
    body = json.dumps({"text": "xin chào"})
    assert request(srv, "POST", "/send", body, token=None)[0] == 403
    assert request(srv, "POST", "/send", body, token="wrong")[0] == 403
    assert replies == []


def test_foreign_host_is_refused(server):
    srv, _, _ = server
    assert request(srv, "GET", f"/?token={TOKEN}", host="evil.example:80")[0] == 403
    assert request(srv, "POST", "/send", json.dumps({"text": "x"}), host="evil.example:80")[0] == 403


def test_bad_bodies_are_refused(server):
    srv, _, replies = server
    assert request(srv, "POST", "/send", "{not json")[0] == 400
    assert request(srv, "POST", "/send", json.dumps({"txt": "x"}))[0] == 400
    assert request(srv, "POST", "/send", json.dumps({"text": "x" * 17000}))[0] == 400
    assert request(srv, "POST", "/send", "text=x", content_type="application/x-www-form-urlencoded")[0] == 400
    assert request(srv, "POST", "/nope", json.dumps({}))[0] == 404
    assert replies == []


def test_send_over_http_reaches_the_events_stream(server):
    srv, session, replies = server
    port = srv.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", f"/events?token={TOKEN}", headers={"Host": f"127.0.0.1:{port}"})
    stream = conn.getresponse()
    assert stream.status == 200 and stream.getheader("Content-Type") == "text/event-stream"
    assert request(srv, "POST", "/send", json.dumps({"text": "xin chào"}))[0] == 200
    lines = []
    while not any("Agent: đã nghe" in line for line in lines):
        lines.append(stream.readline().decode("utf-8"))
    assert any(line.startswith("event: chat") for line in lines)
    conn.close()


def test_busy_is_a_conflict(server):
    srv, session, _ = server
    session.busy = True
    status, data = request(srv, "POST", "/send", json.dumps({"text": "x"}))
    assert status == 409 and "error" in json.loads(data)


# --- meters + spectrogram -------------------------------------------------

def sine(freq, amp=0.5, n=512, sr=16000):
    return (amp * np.sin(2 * np.pi * freq * np.arange(n) / sr)).astype(np.float32)


def test_spectrum_levels_shape_and_range():
    levels = spectrum_levels(sine(1000))
    assert levels.shape == (128,) and levels.dtype == np.uint8


def test_spectrum_levels_puts_1khz_at_row_16_from_bottom():
    levels = spectrum_levels(sine(1000, amp=0.001))  # -60 dB: below the ceiling
    assert int(np.argmax(levels)) == 16


def test_spectrum_levels_silence_is_zero_and_loud_is_clamped():
    assert not spectrum_levels(np.zeros(512, np.float32)).any()
    assert spectrum_levels(sine(1000, amp=100.0))[16] == 255
    assert spectrum_levels(np.zeros(100, np.float32)).shape == (128,)  # short input is padded


class FakePipeline:
    meters = Meters(input_db=-30.0, output_db=-40.0, process_ms=0.4, underruns=2)


def test_live_events_spectrum_every_tick_meters_every_other():
    raw, clean = [sine(1000, n=256)] * 2, [np.zeros(256, np.float32)] * 2
    first = dict(live_events(FakePipeline, raw, clean, 0))
    assert len(first["spectrum"]["raw"]) == 128 and not any(first["spectrum"]["clean"])
    assert first["meters"] == {"in": -30.0, "out": -40.0, "ms": 0.4, "underruns": 2}
    assert [kind for kind, _ in live_events(FakePipeline, raw, clean, 1)] == ["spectrum"]


def test_live_events_waits_for_two_blocks():
    assert [kind for kind, _ in live_events(FakePipeline, [np.zeros(256)], [], 0)] == ["meters"]


def test_events_stream_carries_live_frames(tmp_path):
    s, _ = make_session(tmp_path)
    s.live = lambda tick: [("meters", {"tick": tick})]
    srv = make_server(s, 0, TOKEN)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", f"/events?token={TOKEN}", headers={"Host": f"127.0.0.1:{port}"})
    stream = conn.getresponse()
    lines = [stream.readline().decode("utf-8") for _ in range(9)]
    assert sum(line.startswith("event: meters") for line in lines) >= 2
    conn.close()
    srv.shutdown()
    srv.server_close()


def test_reopened_tab_gets_the_open_question_again(tmp_path):
    asked = threading.Event()

    def asking_reply(text, out, ask_yes_no):
        out("Agent: Mình sẽ mở Notepad, đồng ý không? (y/n)")
        asked.set()
        ask_yes_no()

    s, _ = make_session(tmp_path, reply=asking_reply)
    srv = make_server(s, 0, TOKEN)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    s.send("mở notepad")
    assert asked.wait(5)
    drain(s)  # the first tab took these and died with them
    port = srv.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", f"/events?token={TOKEN}", headers={"Host": f"127.0.0.1:{port}"})
    stream = conn.getresponse()
    lines = [stream.readline().decode("utf-8") for _ in range(6)]
    assert "event: ask\n" in lines
    assert any("Notepad" in line for line in lines)
    qid = json.loads(next(line for line in lines if line.startswith("data: {\"id\""))[6:])["id"]
    assert s.answer(qid, False) is None
    finish(s)
    conn.close()
    srv.shutdown()
    srv.server_close()
