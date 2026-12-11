#!/usr/bin/env python
"""Self checks for the whole chain. Run: python tests/run_checks.py"""

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from quiet_yeti.config import FFT_SIZE, HOP, N_BANDS, SAMPLE_RATE  # noqa: E402
from quiet_yeti.engine import Engine, MODEL_PATH  # noqa: E402
from quiet_yeti.features import FeatureExtractor  # noqa: E402
from quiet_yeti.filters import Biquad, Saturator, SoftLimiter  # noqa: E402
from quiet_yeti.model import StreamingMaskNet, TorchMaskNet  # noqa: E402
from quiet_yeti.stft import StreamingSTFT  # noqa: E402
from quiet_yeti.transient import TransientGate  # noqa: E402
from quiet_yeti.voiceprint import SpeakerGate, build_voiceprint  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + (f"   [{detail}]" if detail else ""))
    if not cond:
        FAILS.append(name)
    return cond


def load_asset(name):
    import soundfile as sf
    path = ROOT / "assets" / name
    if not path.exists():
        return None
    audio, fs = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32)


def rel_db(filt, freq, fs=SAMPLE_RATE, n=96000):
    t = np.arange(n) / fs
    x = np.sin(2 * np.pi * freq * t).astype(np.float32)
    y = filt.process(x.copy())
    seg = slice(n // 2, n)
    rms = lambda a: np.sqrt(np.mean(np.asarray(a[seg], dtype=np.float64) ** 2))
    return float(20 * np.log10(rms(y) / (rms(x) + 1e-15) + 1e-15))


def mean_gate_probability(vp, audio):
    stft = StreamingSTFT(FFT_SIZE, HOP, SAMPLE_RATE)
    feats = FeatureExtractor(SAMPLE_RATE, HOP, FFT_SIZE, N_BANDS)
    gate = SpeakerGate(vp, SAMPLE_RATE)
    from quiet_yeti.voiceprint import estimate_f0
    probs = []
    total = int(np.ceil(audio.size / HOP) * HOP)
    padded = np.zeros(total, np.float32)
    padded[:audio.size] = audio
    for start in range(0, total, HOP):
        spec = stft.push(padded[start:start + HOP])
        _, info = feats.process(spec.real ** 2 + spec.imag ** 2)
        f0, strength = estimate_f0(stft.buf)
        gain, p = gate.process(info["log_bands"], f0, strength, 1.0)
        if strength > 0.4:
            probs.append(p)
    if not probs:
        return 0.0
    return float(np.median(probs))


def main():
    rng = np.random.default_rng(0)

    # 1. STFT is exactly invertible with a known, small delay.
    st = StreamingSTFT()
    n = 49152
    x = rng.standard_normal(n).astype(np.float32)
    out = np.concatenate([st.synthesize(st.push(x[i:i + HOP])) for i in range(0, n, HOP)])
    delay = st.latency_samples
    err = float(np.max(np.abs(out[delay:] - x[:n - delay])))
    check("STFT perfect reconstruction", err < 1e-4, f"max err {err:.2e}")
    check("latency is 16 ms", delay == FFT_SIZE - HOP == 768,
          f"{1000 * delay / SAMPLE_RATE:.1f} ms")
    check("latency constant matches", delay == 768)

    # 2. Conditioning filters.
    hp = [Biquad.highpass(SAMPLE_RATE, 90.0), Biquad.highpass(SAMPLE_RATE, 90.0)]
    att40 = float(sum(rel_db(f, 40.0) for f in hp))
    check("rumble high-pass kills 40 Hz", att40 < -20.0, f"{att40:.1f} dB")
    check("high-pass keeps 1 kHz", rel_db(hp[0], 1000.0) > -0.5)
    notch = Biquad.notch(SAMPLE_RATE, 60.0, 54.0)
    check("mains hum notch at 60 Hz", rel_db(notch, 60.0) < -18.0,
          f"{rel_db(notch, 60.0):.1f} dB")
    check("hum notch leaves 1 kHz", rel_db(Biquad.notch(SAMPLE_RATE, 60.0, 54.0),
                                           1000.0) > -0.2)

    # 3. Saturator is unity-gain-ish and adds harmonics, limiter holds ceiling.
    sat = Saturator(SAMPLE_RATE, 1.0, 6.0)
    sine = (0.2 * np.sin(2 * np.pi * 220 * np.arange(48000) / SAMPLE_RATE)).astype(np.float32)
    wet = sat.process(sine)
    level_in = np.sqrt(np.mean(sine[24000:] ** 2))
    level_out = np.sqrt(np.mean(wet[24000:] ** 2))
    check("saturator preserves level", abs(20 * np.log10(level_out / level_in)) < 1.0,
          f"{20 * np.log10(level_out / level_in):.2f} dB")
    lim = SoftLimiter(SAMPLE_RATE, -1.0)
    loud = (3.0 * rng.standard_normal(48000)).astype(np.float32)
    y = np.concatenate([lim.process(loud[i:i + HOP]) for i in range(0, 48000, HOP)])
    check("limiter holds the ceiling", float(np.max(np.abs(y))) <= 0.9, f"{np.max(np.abs(y)):.3f}")

    # 4. Features are finite and noise is flat, speech is not.
    fe = FeatureExtractor(SAMPLE_RATE, HOP, FFT_SIZE, N_BANDS)
    white = rng.standard_normal(FFT_SIZE).astype(np.float32)
    fvec, info = fe.process(np.abs(np.fft.rfft(white)) ** 2)
    check("feature vector shape", fvec.shape == (99,))
    check("features finite", bool(np.isfinite(fvec).all()))
    check("white noise reads flat", info["flatness"] > 0.7, f"{info['flatness']:.2f}")
    voice = load_asset("demo_speech.wav")
    if voice is not None:
        fe2 = FeatureExtractor(SAMPLE_RATE, HOP, FFT_SIZE, N_BANDS)
        st2 = StreamingSTFT()
        flats = []
        for start in range(SAMPLE_RATE, SAMPLE_RATE + 24000, HOP):
            spec = st2.push(voice[start:start + HOP])
            _, inf = fe2.process(spec.real ** 2 + spec.imag ** 2)
            flats.append(inf["flatness"])
        check("speech reads tonal", float(np.mean(flats)) < 0.45,
              f"{np.mean(flats):.2f}")

    # 5. Torch training model and NumPy runtime model agree.
    try:
        import tempfile
        import torch
        net = TorchMaskNet.build()
        net.eval()
        torch.manual_seed(0)
        seq = torch.randn(1, 40, 99)
        with torch.no_grad():
            g_t, v_t = net(seq)
        parity = str(Path(tempfile.gettempdir()) / "qy_parity.npz")
        TorchMaskNet.export(net, parity, {"check": 1})
        params, _ = StreamingMaskNet.load_file(parity)
        sm = StreamingMaskNet(params)
        worst = 0.0
        for i in range(40):
            g, v = sm.step(seq[0, i].numpy())
            worst = max(worst, float(np.max(np.abs(g - g_t[0, i].numpy()))),
                        abs(v - float(torch.sigmoid(v_t[0, i]))))
        check("numpy GRU matches torch", worst < 1e-5, f"max diff {worst:.1e}")
    except ImportError:
        print("SKIP  torch parity (torch not installed)")

    # 6. Click gate reacts to a broadband burst and then opens again.
    gate = TransientGate(SAMPLE_RATE, HOP, -22.0)
    freqs = np.fft.rfftfreq(FFT_SIZE, 1.0 / SAMPLE_RATE)
    quiet = (np.abs(np.fft.rfft(rng.standard_normal(FFT_SIZE).astype(np.float32))) ** 2) * 0.002
    burst = (np.abs(np.fft.rfft(rng.standard_normal(FFT_SIZE).astype(np.float32))) ** 2)
    gains = []
    for i in range(100):
        g, _ = gate.process(freqs, burst if i == 25 else quiet,
                            0.95 if i == 25 else 0.1)
        gains.append(g)
    check("click gate ducks a burst", min(gains[25:]) < 0.2, f"{min(gains[25:]):.2f}")
    check("click gate opens after", gains[-1] > 0.9, f"{gains[-1]:.2f}")

    # 7. Speaker gate separates the two demo voices.
    intruder = load_asset("demo_intruder.wav")
    if voice is not None and intruder is not None:
        vp = build_voiceprint(voice, SAMPLE_RATE, "target")
        p_target = mean_gate_probability(vp, voice[:SAMPLE_RATE * 8])
        p_other = mean_gate_probability(vp, intruder[:SAMPLE_RATE * 8])
        check("voiceprint finds its own voice", p_target > 0.6, f"p={p_target:.2f}")
        check("voiceprint ducks another voice", p_target - p_other > 0.15,
              f"target {p_target:.2f} vs other {p_other:.2f}")

    # 8. Full engine: noise down, speech kept, real time.
    engine = Engine(preset="podcast")
    check("model file present", engine.model_ok, str(MODEL_PATH))
    check("model meta is coherent",
          engine.model_meta.get("sample_rate", 0) == SAMPLE_RATE
          and engine.model_meta.get("n_bands", 0) == N_BANDS)
    if engine.model_ok:
        speech = voice[:SAMPLE_RATE * 6]
        noise = rng.standard_normal(speech.size).astype(np.float32) * 0.02
        t = np.arange(speech.size) / SAMPLE_RATE
        noise += 0.02 * np.sin(2 * np.pi * 60 * t).astype(np.float32)
        clicks = np.zeros_like(speech)
        for start in (SAMPLE_RATE * 2 + 500, SAMPLE_RATE * 4 + 1200, SAMPLE_RATE * 5 + 800):
            length = 400
            clicks[start:start + length] += (rng.standard_normal(length)
                                             * np.exp(-np.linspace(0, 7, length)) * 0.5)
        mixed = speech + noise + clicks
        out = engine.process_offline(mixed)
        check("engine output finite", bool(np.isfinite(out).all()))
        # a quiet gap between utterances (0.2-0.6 s) should drop a lot
        quiet_seg = slice(int(0.2 * SAMPLE_RATE), int(0.6 * SAMPLE_RATE))
        db = lambda a: 20 * np.log10(np.sqrt(np.mean(a ** 2)) + 1e-12)
        cut = db(out[quiet_seg]) - db(mixed[quiet_seg])
        check("noise floor suppressed", cut < -6.0, f"{cut:.1f} dB")
        speech_seg = slice(int(SAMPLE_RATE * 3.2), int(SAMPLE_RATE * 3.8))
        keep = db(out[speech_seg]) - db(mixed[speech_seg])
        check("speech not over-cut", keep > -8.0, f"{keep:.1f} dB")
        check("click removed", float(np.max(np.abs(out[SAMPLE_RATE * 2 + 450:
                                                       SAMPLE_RATE * 2 + 1200]))) <
              float(np.max(np.abs(mixed[SAMPLE_RATE * 2 + 450:
                                        SAMPLE_RATE * 2 + 1200]))) * 0.8)
        t0 = time.perf_counter()
        for i in range(0, 48000 * 5, HOP):
            engine.process(mixed[i:i + HOP])
        rtf = (time.perf_counter() - t0) / 5.0
        check("real-time factor below 0.5", rtf < 0.5, f"RTF {rtf:.3f}")

        # 9. End to end same-voice gate: intruder must be ducked in the output.
        from quiet_yeti.filters import db_to_lin
        engine2 = Engine(preset="podcast")
        engine2.enroll(voice[:SAMPLE_RATE * 12])
        target_out = engine2.process_offline(voice[:SAMPLE_RATE * 5])
        engine2.reset()
        other_out = engine2.process_offline(intruder[:SAMPLE_RATE * 5])
        ratio = (np.sqrt(np.mean(other_out ** 2)) + 1e-9) / (np.sqrt(np.mean(target_out ** 2)) + 1e-9)
        check("engine ducks another speaker", ratio < 0.6, f"level ratio {ratio:.2f}")

    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED: {', '.join(FAILS)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
