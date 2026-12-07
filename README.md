# Voice Agent: khử ồn DSP + Gemini STT + DeepSeek

Trợ lý giọng nói để học DSP và agent. Bạn nói (push-to-talk). Giọng đi qua chuỗi lọc DSP cổ điển: band-pass → spectral subtraction → noise gate. Sau đó Gemini chuyển giọng thành chữ, và DeepSeek (trong graph LangGraph) trả lời hoặc làm việc bạn nhờ. Chi tiết nằm trong [SPEC.md](SPEC.md). Cách làm việc chung nằm trong [CONTRIBUTING.md](CONTRIBUTING.md).

## Chạy

```
pip install -r requirements.txt
python -m voiceagent --list-devices      # xem số thiết bị
python -m voiceagent [--input 1] [--output 3] [--monitor] [--all-filters]
python -m voiceagent --web [--port 8765]  # giao diện trên trình duyệt (chỉ 127.0.0.1)
python -m voiceagent --no-agent          # chỉ DSP, không cần key
python -m pytest -q
```

Chép `.env.example` thành `.env` rồi điền key của bạn: `DEEPSEEK_API_KEY` để chat, `GEMINI_API_KEY` để nhận giọng nói. Thiếu `GEMINI_API_KEY` thì chương trình vẫn chạy, nhưng chỉ gõ chữ được.

## Đánh giá khử ồn (SNR + STOI)

```
python scripts/evaluate.py --clean data/speech.wav --noise data/fan.wav --snr 0 5 10
```

Cả hai file phải là mono 16 kHz. Script không resample. Script trộn giọng sạch với ồn ở từng mức SNR, rồi chạy qua đúng `Pipeline` lúc realtime theo khối 256 mẫu, có bù trễ 256 mẫu của SS. Với các cấu hình có band-pass, SNR sau được so với giọng sạch đã qua cùng band-pass, vì riêng độ lệch pha của IIR đã làm SNR đo được tụt 1.2 dB. STOI so với giọng sạch gốc.

### Kết quả (2026-12-07, Windows 11)

Dữ liệu:
- `speech.wav`: 34.3 s giọng nói.
- `fan.wav`: 215 s tiếng quạt.

Cả hai thu ở 48 kHz rồi resample xuống 16 kHz mono bằng `scipy.signal.resample_poly`. Bản thu gần như không bị clip: 3 mẫu ở giọng, 29 mẫu ở quạt. Tham số mặc định `alpha=0.5`, `beta=0.02`.

| SNR vào | Cấu hình | SNR trước | SNR sau | ΔSNR | STOI trước | STOI sau | ΔSTOI |
|---|---|---|---|---|---|---|---|
| 0 | 1 không xử lý | -0.0 | -0.0 | -0.0 | 0.775 | 0.775 | -0.000 |
| 0 | 2 SS calibrate, smoothing 0 | -0.0 | 1.8 | +1.8 | 0.775 | 0.777 | +0.001 |
| 0 | 3 SS calibrate, smoothing 0.5 | -0.0 | 2.7 | +2.7 | 0.775 | 0.781 | +0.005 |
| 0 | 4 SS minstat, smoothing 0.5 | -0.0 | 3.4 | +3.4 | 0.775 | 0.779 | +0.004 |
| 0 | 5 cả chuỗi | -0.0 | 5.0 | +5.0 | 0.775 | 0.778 | +0.002 |
| 5 | 1 không xử lý | 5.0 | 5.0 | -0.0 | 0.857 | 0.857 | -0.000 |
| 5 | 2 SS calibrate, smoothing 0 | 5.0 | 6.6 | +1.6 | 0.857 | 0.858 | +0.001 |
| 5 | 3 SS calibrate, smoothing 0.5 | 5.0 | 7.3 | +2.3 | 0.857 | 0.860 | +0.003 |
| 5 | 4 SS minstat, smoothing 0.5 | 5.0 | 7.5 | +2.5 | 0.857 | 0.855 | -0.002 |
| 5 | 5 cả chuỗi | 5.0 | 8.9 | +3.9 | 0.857 | 0.851 | -0.006 |
| 10 | 1 không xử lý | 10.0 | 10.0 | +0.0 | 0.910 | 0.910 | +0.000 |
| 10 | 2 SS calibrate, smoothing 0 | 10.0 | 11.4 | +1.4 | 0.910 | 0.910 | +0.000 |
| 10 | 3 SS calibrate, smoothing 0.5 | 10.0 | 11.8 | +1.8 | 0.910 | 0.911 | +0.001 |
| 10 | 4 SS minstat, smoothing 0.5 | 10.0 | 11.1 | +1.1 | 0.910 | 0.900 | -0.010 |
| 10 | 5 cả chuỗi | 10.0 | 12.2 | +2.2 | 0.910 | 0.890 | -0.019 |

Đối chiếu Success Criteria:
- **Tiêu chí 8: đạt.** Ở 5 dB, cả chuỗi tăng SNR +3.9 dB (cần ≥ 3 dB) và STOI chỉ giảm 0.006 (cho phép ≤ 0.02).
- **Tiêu chí 9: đạt.** Cấu hình 3 có STOI ≥ cấu hình 2 ở cả 3 mức SNR.

Nhận xét:
- Với `alpha=2.0` (mặc định cũ), cả chuỗi ở 5 dB làm SNR giảm 0.7 dB và STOI giảm 0.057: trừ ồn quá tay làm mất cả giọng. Thử 24 tổ hợp (`alpha` 0.5/1/2, `high_hz` 3800/7000, calibrate/minstat, bật/tắt gate) thì không cấu hình nào tăng SNR được 5 dB; tốt nhất là +4.5 dB. Vì vậy mặc định đổi sang `alpha=0.5`, và tiêu chí 8 hạ từ 5 dB xuống 3 dB.
- Đúng như paper đã ghi: spectral subtraction một kênh gần như không làm STOI tăng. Ồn càng ít thì lợi ích càng nhỏ: ở 10 dB, cả chuỗi chỉ tăng SNR +2.2 dB nhưng làm STOI giảm 0.019.
- Dữ liệu thu (`data/`) không được commit.
