"""Offline evaluation: SNR + STOI before/after the realtime Pipeline, 5 configs x SNR levels (SPEC Success Criteria 8, 9).

python scripts/evaluate.py --clean data/speech.wav --noise data/fan.wav --snr 0 5 10
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # `python scripts/evaluate.py` runs from scripts/
from voiceagent.__main__ import enable_all_filters  # noqa: E402
from voiceagent.dsp import snr_db  # noqa: E402
from voiceagent.pipeline import Pipeline  # noqa: E402

SR = 16000
BLOCK = 256
HOP_DELAY = 256  # SS overlap-add hands back each block one hop late


def _ss_only(mode: str, smoothing: float):
    def setup(p: Pipeline) -> None:
        q = p.params()
        p.set_bandpass(False, q.low_hz, q.high_hz)
        p.set_noise_estimator(mode)
        p.set_spectral_subtraction(True, q.alpha, q.beta, smoothing)
        if mode == "calibrate":
            p.calibrate_noise(1.0)  # runs on the 1 s of pure noise placed before the speech
    return setup


CONFIGS = [
    ("1 không xử lý", lambda p: p.set_bypass(True)),
    ("2 SS calibrate, smoothing 0", _ss_only("calibrate", 0.0)),
    ("3 SS calibrate, smoothing 0.5", _ss_only("calibrate", 0.5)),
    ("4 SS minstat, smoothing 0.5", _ss_only("minstat", 0.5)),
    ("5 cả chuỗi", enable_all_filters),
]


def run_pipeline(setup, lead: np.ndarray, x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Feed lead + x through a fresh Pipeline in 256-sample blocks; return the part aligned with x."""
    p = Pipeline(sr)
    setup(p)
    delay = HOP_DELAY if p.params().ss_enabled and not p.params().bypass else 0
    signal = np.concatenate([lead, x]).astype(np.float32)
    signal = np.pad(signal, (0, delay + (-(len(signal) + delay)) % BLOCK))
    out = np.concatenate([p.process_block(signal[i:i + BLOCK]) for i in range(0, len(signal), BLOCK)])
    start = len(lead) + delay
    return out[start:start + len(x)]


def snr_reference(setup, clean: np.ndarray, sr: int = SR) -> np.ndarray:
    """Clean speech through the config's band-pass, if any: the IIR phase shift must not count as noise."""
    p = Pipeline(sr)
    setup(p)
    q = p.params()
    if q.bypass or not q.bandpass_enabled:
        return clean
    return run_pipeline(lambda r: r.set_bandpass(True, q.low_hz, q.high_hz), np.zeros(sr), clean, sr)


def evaluate(clean: np.ndarray, noise: np.ndarray, snrs, sr: int = SR) -> list[dict]:
    """One row per (SNR, config). SNR after is against the band-passed clean speech; STOI against the original."""
    from pystoi import stoi  # evaluation-only dependency

    clean = clean.astype(np.float64)
    noise = np.resize(noise, sr + len(clean)).astype(np.float64)  # np.resize loops a short noise file
    refs = {name: snr_reference(setup, clean, sr).astype(np.float64) for name, setup in CONFIGS}
    rows = []
    for snr in snrs:
        # scale on the speech part only, so the requested SNR is exact where it is measured
        gain = np.sqrt(np.sum(clean**2) / (np.sum(noise[sr:] ** 2) * 10 ** (snr / 10)))
        lead, mixed = gain * noise[:sr], clean + gain * noise[sr:]
        before = (snr_db(clean, mixed), stoi(clean, mixed, sr))
        for name, setup in CONFIGS:
            out = run_pipeline(setup, lead, mixed, sr).astype(np.float64)
            rows.append({"snr": snr, "config": name, "snr_before": before[0], "snr_after": snr_db(refs[name], out),
                         "stoi_before": before[1], "stoi_after": stoi(clean, out, sr)})
    return rows


def load_wav(path) -> np.ndarray:
    """Read a mono 16 kHz WAV as float32. Raises ValueError on any other format; never resamples."""
    try:
        rate, data = wavfile.read(path)
    except (OSError, ValueError) as e:
        raise ValueError(f"{path}: không đọc được WAV ({e})") from None
    if rate != SR:
        raise ValueError(f"{path}: cần 16000 Hz, file là {rate} Hz (script không resample)")
    if data.ndim != 1:
        raise ValueError(f"{path}: cần mono, file có {data.shape[1]} kênh")
    if np.issubdtype(data.dtype, np.integer):
        data = data / float(np.iinfo(data.dtype).max)
    return data.astype(np.float32)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Đo SNR + STOI của Pipeline trên giọng sạch trộn ồn.")
    ap.add_argument("--clean", required=True, help="giọng sạch, mono 16 kHz")
    ap.add_argument("--noise", required=True, help="ồn thuần (quạt), mono 16 kHz")
    ap.add_argument("--snr", type=float, nargs="+", default=[0.0, 5.0, 10.0], help="các mức SNR đầu vào (dB)")
    args = ap.parse_args(argv)
    try:
        clean, noise = load_wav(args.clean), load_wav(args.noise)
    except ValueError as e:
        print(f"Lỗi: {e}", file=sys.stderr)
        return 2

    print("| SNR vào | Cấu hình | SNR trước | SNR sau | ΔSNR | STOI trước | STOI sau | ΔSTOI |")
    print("|---|---|---|---|---|---|---|---|")
    for r in evaluate(clean, noise, args.snr):
        print(f"| {r['snr']:g} | {r['config']} | {r['snr_before']:.1f} | {r['snr_after']:.1f} | "
              f"{r['snr_after'] - r['snr_before']:+.1f} | {r['stoi_before']:.3f} | {r['stoi_after']:.3f} | "
              f"{r['stoi_after'] - r['stoi_before']:+.3f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
