import numpy as np
import pytest
from scipy.io import wavfile

from scripts.evaluate import CONFIGS, evaluate, main, run_pipeline

SR = 16000


def speechlike(seconds=3.0, seed=0):
    """Harmonic tone with a 4 Hz syllable envelope: enough structure for STOI."""
    t = np.arange(int(seconds * SR)) / SR
    tone = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((180, 360, 720, 1440, 2880), 1))
    envelope = 0.5 * (1 + np.sin(2 * np.pi * 4 * t)) ** 2
    rng = np.random.default_rng(seed)
    return (0.1 * tone * envelope + 0.002 * rng.standard_normal(len(t))).astype(np.float32)


def noise(seconds=2.0, seed=1):
    return (0.05 * np.random.default_rng(seed).standard_normal(int(seconds * SR))).astype(np.float32)


def test_ss_delay_is_compensated():
    def passthrough_ss(p):  # alpha=0: SS only delays by one hop, it must come back aligned
        p.set_bandpass(False, 100.0, 3800.0)
        p.set_spectral_subtraction(True, 0.0, 0.02, 0.0)

    x = speechlike(1.0)
    y = run_pipeline(passthrough_ss, np.zeros(SR, np.float32), x, SR)
    assert len(y) == len(x)
    np.testing.assert_allclose(y, x, atol=1e-5)


def test_no_processing_keeps_stoi():
    pytest.importorskip("pystoi")
    rows = evaluate(speechlike(), noise(), [5.0], SR)
    row = next(r for r in rows if r["config"] == CONFIGS[0][0])
    assert abs(row["stoi_after"] - row["stoi_before"]) < 0.01
    assert abs(row["snr_after"] - row["snr_before"]) < 0.01


def test_bandpass_phase_is_not_counted_as_noise(monkeypatch):
    pytest.importorskip("pystoi")
    monkeypatch.setattr("scripts.evaluate.CONFIGS", [("bp", lambda p: None)])  # default Pipeline = band-pass only
    row = evaluate(speechlike(), noise(), [60.0], SR)[0]
    assert row["snr_after"] > 50  # against the raw clean signal it reads about -1 dB


def test_table_has_every_config_at_every_snr(tmp_path, capsys):
    pytest.importorskip("pystoi")
    clean, fan = tmp_path / "speech.wav", tmp_path / "fan.wav"
    wavfile.write(clean, SR, speechlike())
    wavfile.write(fan, SR, noise())
    assert main(["--clean", str(clean), "--noise", str(fan), "--snr", "0", "5"]) == 0
    out = capsys.readouterr().out
    for name, _ in CONFIGS:
        assert out.count(name) == 2, name
    assert len(CONFIGS) == 5


@pytest.mark.parametrize("rate, data, word", [
    (44100, np.zeros(SR, np.float32), "16000"),
    (SR, np.zeros((SR, 2), np.float32), "mono"),
])
def test_wrong_format_is_a_clear_error(tmp_path, capsys, rate, data, word):
    bad, fan = tmp_path / "bad.wav", tmp_path / "fan.wav"
    wavfile.write(bad, rate, data)
    wavfile.write(fan, SR, noise())
    assert main(["--clean", str(bad), "--noise", str(fan)]) == 2
    err = capsys.readouterr().err
    assert word in err and "Traceback" not in err


def test_missing_file_is_a_clear_error(tmp_path, capsys):
    assert main(["--clean", str(tmp_path / "nope.wav"), "--noise", str(tmp_path / "nope.wav")]) == 2
    assert "nope.wav" in capsys.readouterr().err
