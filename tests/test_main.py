import sys

import pytest

from voiceagent.__main__ import NO_STT, handle_line, load_env


class FakeUtterance:
    def __init__(self):
        self.started = 0

    def start(self):
        self.started += 1

    def stop(self):
        return None


def test_load_env_reads_keys_without_overriding_shell(tmp_path):
    path = tmp_path / ".env"
    path.write_text('# comment\nGEMINI_API_KEY="abc"\n\nDEEPSEEK_MODEL = deepseek-flash\nSHELL_SET=file', encoding="utf-8")
    env = {"SHELL_SET": "shell"}
    load_env(path, env)
    assert env == {"GEMINI_API_KEY": "abc", "DEEPSEEK_MODEL": "deepseek-flash", "SHELL_SET": "shell"}


def test_load_env_missing_file_is_fine(tmp_path):
    env = {}
    load_env(tmp_path / "nope", env)
    assert env == {}


def test_stt_flag_is_gone(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["voiceagent", "--stt", "gemini"])
    from voiceagent.__main__ import main
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2


def test_enter_without_stt_does_not_record(tmp_path):
    utterance, lines, sent = FakeUtterance(), [], []
    recording = handle_line("", False, utterance, None, tmp_path / "t.md", sent.append, out=lines.append)
    assert recording is False and utterance.started == 0
    assert lines == [NO_STT] and sent == []


def test_typed_text_without_stt_reaches_agent(tmp_path):
    path, sent = tmp_path / "t.md", []
    handle_line("xin chào", False, FakeUtterance(), None, path, sent.append, out=lambda s: None)
    assert sent == ["xin chào"]
    assert path.read_text(encoding="utf-8") == "Bạn (gõ): xin chào\n"


def test_enter_with_stt_starts_then_stops_recording(tmp_path):
    utterance, sent = FakeUtterance(), []
    stt = lambda wav: "x"
    assert handle_line("", False, utterance, stt, tmp_path / "t.md", sent.append, out=lambda s: None) is True
    assert utterance.started == 1
    assert handle_line("", True, utterance, stt, tmp_path / "t.md", sent.append, out=lambda s: None) is False
    assert sent == [""]  # stop() gave None: too short, listen_turn returns ""


def test_gui_flag_is_gone(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["voiceagent", "--gui"])
    import voiceagent.__main__ as cli

    def no_stream(*a, **k):  # fail fast instead of opening the mic and a window
        raise AssertionError("--gui was accepted")

    monkeypatch.setattr(cli, "open_stream", no_stream)
    main = cli.main
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2


def test_no_tkinter_left_in_the_package():
    from pathlib import Path

    import voiceagent
    for path in Path(voiceagent.__file__).parent.glob("*.py"):
        assert "tkinter" not in path.read_text(encoding="utf-8").lower(), path.name
