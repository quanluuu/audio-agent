"""CLI entry: python -m voiceagent [--list-devices] [--input N] [--output N] [--no-agent] [--monitor] [--all-filters] [--gui] [--web [--port N]]"""

import argparse
import os
import sys
import time
import webbrowser
from pathlib import Path

import sounddevice as sd

from voiceagent.actions import ACTION_TOOLS
from voiceagent.audio import UtteranceRecorder, open_stream, save_recording
from voiceagent.pipeline import Pipeline
from voiceagent.voice import NO_STT, append_transcript, listen_turn, make_transcriber


def format_status(pipeline: Pipeline) -> str:
    m = pipeline.meters
    return (f"in {m.input_db:6.1f} dB | out {m.output_db:6.1f} dB | "
            f"xử lý {m.process_ms:.2f} ms/khối | underrun {m.underruns}")


def enable_all_filters(pipeline: Pipeline) -> None:
    """Turn on band-pass + spectral subtraction (minstat, smoothing 0.5) + gate: spec evaluation config 5."""
    p = pipeline.params()
    pipeline.set_bandpass(True, p.low_hz, p.high_hz)
    # minstat tracks the noise floor continuously, so no silent first second is needed
    pipeline.set_noise_estimator("minstat")
    pipeline.set_spectral_subtraction(True, p.alpha, p.beta, 0.5)
    pipeline.set_noise_gate(True, p.gate_threshold_db)


def load_env(path=".env", env=os.environ) -> None:
    """Read KEY=value lines from .env into env. Variables already set in the shell win."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return
    for line in lines:
        key, sep, value = line.partition("=")
        if sep and not key.strip().startswith("#"):
            env.setdefault(key.strip(), value.strip().strip("'\""))


def ask_yes_no() -> bool:
    """Read y/n from the keyboard; end of input counts as no."""
    while True:
        try:
            answer = input("> ").strip().lower()
        except EOFError:
            return False
        if answer in ("y", "yes", "c", "có"):
            return True
        if answer in ("n", "no", "k", "không"):
            return False
        print("Gõ y hoặc n.")


def handle_line(line: str, recording: bool, utterance, transcribe, transcript, reply, out=print) -> bool:
    """One CLI line: typed text goes to the agent, an empty line starts/stops a spoken turn. Returns recording."""
    if line:
        append_transcript(transcript, "Bạn (gõ)", line)
        reply(line)
        return recording
    if transcribe is None:
        out(NO_STT)
        return False
    if not recording:
        utterance.start()
        out("🎙 đang nghe… (Enter để dừng)")
        return True
    reply(listen_turn(utterance.stop(), transcribe, transcript, out=out))
    return False


def make_agent(pipeline: Pipeline, env):
    """Build the chat graph, or return None (with a message) when DeepSeek is not usable."""
    if not env.get("DEEPSEEK_API_KEY"):
        print("Thiếu DEEPSEEK_API_KEY: vẫn chạy khử ồn + STT + transcript, nhưng agent không trả lời.")
        return None
    try:
        from langgraph.checkpoint.memory import InMemorySaver

        from voiceagent.agent import build_graph, make_dsp_tools, make_model
        return build_graph(make_model(env), make_dsp_tools(pipeline), ACTION_TOOLS, InMemorySaver())
    except Exception as e:  # missing package or bad config: keep the DSP/STT session usable
        print(f"Không khởi động được agent ({e}). Vẫn chạy khử ồn + STT.")
        return None


def main() -> int:
    parser = argparse.ArgumentParser(prog="voiceagent", description="Khử ồn giọng nói thời gian thực.")
    parser.add_argument("--list-devices", action="store_true", help="in danh sách thiết bị âm thanh rồi thoát")
    parser.add_argument("--input", type=int, help="số thiết bị micro (xem --list-devices)")
    parser.add_argument("--output", type=int, help="số thiết bị loa/tai nghe")
    parser.add_argument("--no-agent", action="store_true", help="chỉ chạy DSP, không STT, không agent (monitor bật sẵn)")
    parser.add_argument("--monitor", action="store_true", help="nghe lại giọng mình qua tai nghe")
    parser.add_argument("--all-filters", action="store_true",
                        help="bật cả band-pass + spectral subtraction (minstat) + noise gate")
    parser.add_argument("--gui", action="store_true", help="mở cửa sổ (Tkinter) thay cho dòng lệnh")
    parser.add_argument("--web", action="store_true", help="mở giao diện trên trình duyệt (chỉ 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="cổng cho --web (mặc định 8765)")
    args = parser.parse_args()
    load_env()

    if args.list_devices:
        print(sd.query_devices())
        return 0
    if args.gui:
        try:
            import tkinter  # noqa: F401  checked before the stream opens, so nothing needs cleanup
        except ImportError:
            print("Thiếu tkinter. Cài: sudo apt install python3.13-tk", file=sys.stderr)
            return 2

    pipeline = Pipeline()
    pipeline.set_monitor(args.monitor or args.no_agent)
    if args.all_filters:
        enable_all_filters(pipeline)
    raw, clean = [], []
    utterance = UtteranceRecorder(pipeline.sr)
    try:
        stream = open_stream(pipeline, raw, clean, args.input, args.output, utterance)
    except (sd.PortAudioError, ValueError) as e:
        print(f"Lỗi thiết bị âm thanh (input={args.input}, output={args.output}): {e}", file=sys.stderr)
        print("Chạy `python -m voiceagent --list-devices` để xem số thiết bị.", file=sys.stderr)
        return 2

    stamp = time.strftime("%Y%m%d-%H%M%S")
    transcript = Path("out") / f"{stamp}_transcript.md"
    transcript.parent.mkdir(exist_ok=True)
    transcribe, graph = None, None
    if not args.no_agent:
        transcribe = make_transcriber(os.environ)
        graph = make_agent(pipeline, os.environ)
    # memory lives in the checkpointer under one thread per session; 16 steps ~ 5 llm/confirm/tools rounds
    config = {"configurable": {"thread_id": stamp}, "recursion_limit": 16}

    def reply(text: str, out=print, ask=ask_yes_no) -> None:
        if graph is None or not text:
            return
        print("đang nghĩ…")
        from voiceagent.agent import handle_turn
        handle_turn(text, graph, config, out=out, ask_yes_no=ask,
                    log=lambda who, t: append_transcript(transcript, who, t))

    if args.web:
        print("Đang chạy giao diện web. Nút Thoát hoặc Ctrl+C để thoát.")
    elif args.gui:
        print("Đang chạy cửa sổ. Đóng cửa sổ để thoát.")
    elif args.no_agent:
        print("Đang chạy. Đeo tai nghe để tránh hú. Enter: xem chỉ số, quit: thoát.")
    else:
        print("Đang chạy. Enter: bắt đầu/dừng nói, gõ chữ rồi Enter: gửi chữ, status: chỉ số, quit: thoát.")
    recording, code = False, 0
    try:
        with stream:
            if args.web:
                from voiceagent.web import WebSession, live_events, run_web
                session = WebSession(utterance, transcribe, reply, transcript)
                session.live = lambda tick: live_events(pipeline, raw, clean, tick)
                try:
                    run_web(session, args.port, webbrowser.open)
                except OSError as e:  # port taken
                    print(f"Không mở được cổng {args.port} ({e}). Thử --port khác.", file=sys.stderr)
                    code = 2
            elif args.gui:
                from voiceagent.gui import run_gui
                run_gui(pipeline, utterance, raw, clean, transcribe, graph, config, transcript)
            while not (args.gui or args.web):
                try:
                    line = input("> ").strip()
                except EOFError:
                    break
                if line.lower() == "quit":
                    break
                if args.no_agent or line.lower() == "status":
                    print(format_status(pipeline))
                else:
                    recording = handle_line(line, recording, utterance, transcribe, transcript, reply)
    except KeyboardInterrupt:
        print()
    finally:
        raw_path, clean_path = save_recording(raw, clean, "out", pipeline.sr, stamp)
        print(f"Đã ghi {raw_path} và {clean_path}")
        print(format_status(pipeline))
    return code


if __name__ == "__main__":
    sys.exit(main())
