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

    # 10. The tray stays small: importing it must not load NumPy or the engine.
    import json
    import os
    import shutil
    import subprocess
    import tempfile
    import urllib.error
    import urllib.request
    import wave
    import io

    probe = subprocess.run(
        [sys.executable, "-c",
         "import sys, quiet_yeti.tray, quiet_yeti.tap; "
         "print('numpy' if 'numpy' in sys.modules else 'clean')"],
        cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    check("tray imports without numpy", probe.stdout.strip() == "clean",
          probe.stdout.strip() or probe.stderr.strip()[-160:])

    # 11. The access gate starts on request and stops when the listener leaves.
    from quiet_yeti.tap import AccessGate, TapServer, make_session
    from quiet_yeti.settings import Settings as QySettings

    class FakeSession:
        fs = SAMPLE_RATE

        def __init__(self):
            self.running = False
            self.stopped = False

        def start(self):
            self.running = True
            return self

        def stop(self):
            self.running = False
            self.stopped = True

        def health(self):
            return {"source": "fake"}

        def alive(self):
            return self.running

    made = []

    def fake_factory():
        made.append(FakeSession())
        return made[-1]

    gate = AccessGate(fake_factory, idle_timeout=0.4)
    check("gate is idle before a request", gate.state == "idle" and not made)
    session = gate.acquire()
    check("gate starts on request", gate.state == "active" and session.running)
    gate.release()
    time.sleep(1.2)
    check("gate stops when idle", gate.state == "idle" and made[0].stopped)
    gate.hold(30)
    gate.acquire()
    gate.release()
    time.sleep(0.8)
    check("hold keeps the chain on", gate.state == "active")
    gate.stop_now()
    time.sleep(0.6)
    check("stop now releases it", gate.state == "idle")
    gate.shutdown()

    # 12. The local endpoint: key, WAV output, real chain, unload again.
    tmp_home = Path(tempfile.mkdtemp(prefix="qy_tap_"))
    settings = QySettings(preset="podcast", device="", token="test-key",
                          path=tmp_home / "config.json")
    gate2 = AccessGate(lambda: make_session(settings, demo=True, enroll=False),
                       idle_timeout=0.6)
    tap = TapServer(gate2, settings, port=0, demo=True).start()
    base = f"http://127.0.0.1:{tap.port}"
    try:
        health = json.loads(urllib.request.urlopen(base + "/health", timeout=5).read())
        check("tap reports idle without starting",
              health["state"] == "idle" and health["key_required"],
              f"state {health['state']}")
        code = 0
        try:
            urllib.request.urlopen(base + "/wav?seconds=0.2", timeout=5)
        except urllib.error.HTTPError as exc:
            code = exc.code
        check("tap refuses a missing key", code == 401, f"HTTP {code}")
        request = urllib.request.Request(base + "/wav?seconds=0.4")
        request.add_header("X-Quiet-Yeti-Key", "test-key")
        data = urllib.request.urlopen(request, timeout=30).read()
        with wave.open(io.BytesIO(data), "rb") as fh:
            frames = fh.getnframes()
            rate = fh.getframerate()
        check("tap returns cleaned audio", data[:4] == b"RIFF" and rate == SAMPLE_RATE
              and frames >= int(0.3 * SAMPLE_RATE), f"{frames / rate:.2f} s")
        check("tap started the chain", gate2.state == "active", gate2.state)
        bad = 0
        try:
            urllib.request.urlopen(base + "/wav?seconds=abc&token=test-key", timeout=5)
        except urllib.error.HTTPError as exc:
            bad = exc.code
        check("tap rejects bad seconds", bad == 400, f"HTTP {bad}")
        from quiet_yeti.sink import iter_blocks
        blocks = list(iter_blocks(base, "test-key", 0.3))
        total = sum(b.size for b in blocks)
        check("pcm stream arrives in 20 ms blocks",
              blocks and blocks[0].size == 960
              and 0.25 * SAMPLE_RATE <= total <= 0.5 * SAMPLE_RATE,
              f"{total} samples")
        from quiet_yeti.audio_io import find_output
        check("output lookup misses safely", find_output("no such speaker 9x") is None)
        asked = []
        tap.on_shutdown = lambda: asked.append(True)
        shut = urllib.request.Request(base + "/shutdown")
        shut.add_header("X-Quiet-Yeti-Key", "test-key")
        urllib.request.urlopen(shut, timeout=5).read()
        time.sleep(0.2)
        check("tap can ask the tray to stop", bool(asked), f"{asked}")
        time.sleep(1.6)
        check("tap unloads the model when idle",
              gate2.state == "idle" and gate2.engine() is None, gate2.state)
        gate2.shutdown()
        refused = False
        try:
            gate2.acquire()
        except RuntimeError as exc:
            refused = "shutting down" in str(exc)
        check("gate refuses work after shutdown", refused)
    finally:
        tap.stop()
        gate2.shutdown()
        shutil.rmtree(tmp_home, ignore_errors=True)

    # 13. Installer: files, login item and Apps & features entry, then removal.
    from quiet_yeti.cli import build_parser
    sub = build_parser()._subparsers._group_actions[0].choices
    check("cli has tray, install and tap",
          {"tray", "install", "uninstall", "autostart", "tap"} <= set(sub))

    if os.name == "nt":
        from quiet_yeti import install as installer
        from quiet_yeti.settings import Settings as InstSettings
        home = Path(tempfile.mkdtemp(prefix="qy_install_")) / "QuietYeti"
        os.environ["QUIET_YETI_ID"] = "QuietYetiCheck"
        try:
            installer.install(home, autostart=True, shortcut=False, start=False)
            check("install copies the program",
                  (home / "quiet_yeti" / "engine.py").exists()
                  and (home / "models" / "quiet_yeti.npz").exists())
            check("install adds a login item", installer.autostart_enabled(),
                  installer.autostart_value()[-60:])
            check("login item points into the folder",
                  str(home).lower() in installer.autostart_value().lower())
            check("install writes a key and a config",
                  bool(InstSettings.load(home / "config.json").token))
            check("install shows up in apps and features",
                  str(installer.uninstall_entry().get("DisplayName", ""))
                  .startswith("Quiet Yeti"))
            check("install records its folder",
                  installer.read_install_home() == home)
            link = installer.create_shortcut(home, name="Quiet Yeti Check")
            check("install makes a Start menu shortcut",
                  link is not None and link.exists())
            check("shortcut can be removed", installer.remove_shortcut("Quiet Yeti Check")
                  and not link.exists())
            installer.uninstall(home, shortcut=False)
            check("uninstall removes the login item", not installer.autostart_enabled())
            check("uninstall removes the apps entry", not installer.uninstall_entry())
            check("uninstall deletes the folder", not home.exists())
        finally:
            os.environ.pop("QUIET_YETI_ID", None)
            shutil.rmtree(home.parent, ignore_errors=True)
    else:
        print("SKIP  installer (Windows only)")

    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED: {', '.join(FAILS)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
