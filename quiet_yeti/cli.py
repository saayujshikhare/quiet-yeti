"""Command line entry points."""

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .audio_io import find_input, list_devices, record, run_live, start_dashboard
from .config import BLOCK, PRESETS, SAMPLE_RATE
from .engine import Engine

ROOT = Path(__file__).resolve().parent.parent
PROFILE_DIR = ROOT / "profiles"


def _load_wav(path: str) -> tuple[np.ndarray, int]:
    import soundfile as sf
    audio, fs = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.astype(np.float32), fs


def _save_wav(path: str, audio: np.ndarray, fs: int):
    import soundfile as sf
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(audio, -1.0, 1.0), fs, subtype="PCM_24")


def _device_arg(value: str | None):
    if value is None or value == "":
        return None
    if value.isdigit():
        return int(value)
    idx = find_input(value)
    if idx is None:
        raise SystemExit(f"no input device matched {value!r}: run 'devices'")
    return idx


def _open_engine(args) -> Engine:
    profile = Path(args.profile).expanduser() if getattr(args, "profile", None) else None
    if profile and not profile.exists():
        raise SystemExit(f"profile not found: {profile}")
    engine = Engine(preset=args.preset, model_path=args.model or None,
                    profile_path=profile)
    if not engine.model_ok:
        print(f"warning: model file missing ({engine.model_path}); "
              "the denoiser is bypassed. Run tools/train.py or use --model.",
              file=sys.stderr)
    return engine


def cmd_devices(args):
    for dev in list_devices():
        mark = "in " if dev["inputs"] else "   "
        print(f"{dev['index']:3d} {mark}{dev['name']}  "
              f"({dev['hostapi']}, {dev['rate']:.0f} Hz)")
    best = find_input("yeti")
    if best is not None:
        print(f"\nBlue Yeti looks like device {best}.")


def cmd_run(args):
    engine = _open_engine(args)
    device = _device_arg(args.device)
    out_dev = int(args.output_device) if args.output_device else None
    if args.dashboard:
        server = start_dashboard(engine, port=args.port, host="127.0.0.1",
                                 presets=PRESETS)
        print(f"dashboard: {server.url}")
    try:
        print(f"listening on device {device if device is not None else 'default'}"
              f"  preset={engine.preset.name}  profile="
              f"{engine.profile.name if engine.profile else 'off'}")
        print("speak normally. headphones recommended. Ctrl+C to stop.")
        result = run_live(engine, device=device, output_device=out_dev,
                          out_path=args.out, seconds=args.seconds)
    except RuntimeError as exc:
        raise SystemExit(str(exc))
    print(f"\n{result['frames'] / SAMPLE_RATE:.1f} s processed, "
          f"{result['xruns']} dropouts, RTF {result['engine_rtf']:.3f}")
    if result.get("input_name"):
        print(f"opened {result['input_name']} -> {result['output_name']}")
        print(f"device buffers {result['device_latency_ms']:.0f} ms "
              "+ 16 ms chain")
    if args.out:
        if result.get("write_error"):
            print(f"error: could not write {args.out}: {result['write_error']}",
                  file=sys.stderr)
        else:
            print(f"wrote {args.out}")


def cmd_enroll(args):
    profile = Path(args.profile or (PROFILE_DIR / f"{args.name}.json")).expanduser()
    engine = Engine(preset=args.preset, model_path=args.model or None)
    device = _device_arg(args.device)
    print(f"Recording {args.seconds:.0f} s. Read a paragraph at normal volume, "
          "about 20 cm from the mic.")
    for n in (3, 2, 1):
        print(f"  starting in {n}...", flush=True)
        time.sleep(1.0)
    print("  RECORDING")
    audio = record(float(args.seconds), device=device)
    if float(np.max(np.abs(audio))) < 1e-4:
        raise SystemExit("recording is silent: check the input device and mic gain")
    try:
        vp = engine.enroll(audio)
    except ValueError as exc:
        raise SystemExit(str(exc))
    profile.parent.mkdir(parents=True, exist_ok=True)
    vp.name = args.name
    vp.save(str(profile))
    print(f"saved {profile}  ({vp.voiced_s:.1f} s of voiced speech, "
          f"pitch {vp.f0_med:.0f} Hz, template match {vp.sim_mean:.2f})")


def cmd_offline(args):
    engine = _open_engine(args)
    audio, fs = _load_wav(args.input)
    if fs != SAMPLE_RATE:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(fs, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, fs // g).astype(np.float32)
        print(f"resampled {fs} -> {SAMPLE_RATE} Hz")
    t0 = time.time()
    out = engine.process_offline(audio)
    dt = time.time() - t0
    _save_wav(args.output, out, SAMPLE_RATE)
    rtf = dt / max(audio.size / SAMPLE_RATE, 1e-6)
    in_db = 20 * np.log10(np.sqrt(np.mean(audio ** 2)) + 1e-9)
    out_db = 20 * np.log10(np.sqrt(np.mean(out ** 2)) + 1e-9)
    print(f"wrote {args.output}  {audio.size / SAMPLE_RATE:.1f} s  "
          f"level {in_db:.1f} -> {out_db:.1f} dBFS  RTF {rtf:.3f}")


def cmd_demo(args):
    """Run the whole chain on a synthetic 'Blue Yeti in a room' signal.

    Useful to check the dashboard and the meters without a microphone.
    """
    from .demo import DemoSource
    engine = _open_engine(args)
    source = DemoSource(SAMPLE_RATE, model_ok=engine.model_ok)
    if engine.gate is None:
        try:
            engine.enroll(source.enroll_audio(10.0))
            print("enrolled the demo speaker so the voice gate is active")
        except ValueError as exc:
            print(f"demo voiceprint skipped: {exc}")
    stop = threading.Event()

    def pump():
        period = BLOCK / SAMPLE_RATE
        next_t = time.perf_counter()
        while not stop.is_set():
            engine.process(source.next_block())
            next_t += period
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)

    thread = threading.Thread(target=pump, daemon=True)
    thread.start()
    server = start_dashboard(engine, port=args.port, host=args.host,
                             source=source.state, presets=PRESETS)
    print(f"dashboard: http://{args.host}:{args.port}/")
    print("synthetic input: speech + hiss + hum + desk knocks + clicks")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        stop.set()
        server.stop()
        print("stopped")


def cmd_noise(args):
    """Record this room so a retrained model can learn its actual noise."""
    out = Path(args.output or (PROFILE_DIR / "room_noise.wav")).expanduser()
    device = _device_arg(args.device)
    print(f"Recording {args.seconds:.0f} s of room noise. Stay quiet, keep the "
          "mic where you use it.")
    time.sleep(1.0)
    audio = record(float(args.seconds), device=device)
    _save_wav(str(out), audio, SAMPLE_RATE)
    level = 20 * np.log10(np.sqrt(np.mean(audio ** 2)) + 1e-12)
    print(f"saved {out}  room level {level:.1f} dBFS")
    print("train with: python tools/prepare_data.py --noise-dir "
          f"{out.parent}")


def cmd_bench(args):
    from .bench import run_bench
    engine = _open_engine(args)
    report = run_bench(engine, seconds=args.seconds)
    print(json.dumps(report, indent=2))


def cmd_info(args):
    engine = Engine(preset=args.preset, model_path=args.model or None)
    meta = engine.model_meta
    print(f"model: {engine.model_path}  loaded={engine.model_ok}")
    for key, value in meta.items():
        print(f"  {key}: {value}")
    print(f"latency: {1000 * engine.stft.latency_samples / SAMPLE_RATE:.1f} ms "
          "(one analysis frame) + device buffer")
    print(f"presets: {', '.join(PRESETS)}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="quiet_yeti",
                                description="Real-time cleanup for a Blue Yeti.")
    p.add_argument("--model", default=None, help="path to a trained .npz model")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("devices", help="list audio devices")
    sp.set_defaults(func=cmd_devices)

    sp = sub.add_parser("run", help="live: mic -> cleanup -> speakers")
    sp.add_argument("--preset", default="podcast", choices=list(PRESETS))
    sp.add_argument("--device", default="yeti", help="input device name or index")
    sp.add_argument("--output-device", default=None)
    sp.add_argument("--profile", default=None, help="voiceprint json")
    sp.add_argument("--out", default=None, help="also write cleaned WAV")
    sp.add_argument("--seconds", type=float, default=None)
    sp.add_argument("--dashboard", action="store_true")
    sp.add_argument("--port", type=int, default=8765)
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("enroll", help="record your voice and save a voiceprint")
    sp.add_argument("--name", default="me")
    sp.add_argument("--profile", default=None)
    sp.add_argument("--seconds", type=float, default=20.0)
    sp.add_argument("--device", default="yeti")
    sp.add_argument("--preset", default="podcast", choices=list(PRESETS))
    sp.set_defaults(func=cmd_enroll)

    sp = sub.add_parser("offline", help="clean a WAV file")
    sp.add_argument("input")
    sp.add_argument("output")
    sp.add_argument("--preset", default="podcast", choices=list(PRESETS))
    sp.add_argument("--profile", default=None)
    sp.set_defaults(func=cmd_offline)

    sp = sub.add_parser("demo", help="run on synthetic audio with the dashboard")
    sp.add_argument("--preset", default="podcast", choices=list(PRESETS))
    sp.add_argument("--profile", default=None)
    sp.add_argument("--port", type=int, default=8765)
    sp.add_argument("--host", default="127.0.0.1")
    sp.set_defaults(func=cmd_demo)

    sp = sub.add_parser("noise", help="record this room's noise for retraining")
    sp.add_argument("--device", default="yeti")
    sp.add_argument("--seconds", type=float, default=8.0)
    sp.add_argument("--output", default=None)
    sp.set_defaults(func=cmd_noise)

    sp = sub.add_parser("bench", help="measure real-time factor and cleanup")
    sp.add_argument("--seconds", type=float, default=20.0)
    sp.add_argument("--preset", default="podcast", choices=list(PRESETS))
    sp.add_argument("--profile", default=None)
    sp.set_defaults(func=cmd_bench)

    sp = sub.add_parser("info", help="show model and latency info")
    sp.add_argument("--preset", default="podcast", choices=list(PRESETS))
    sp.set_defaults(func=cmd_info)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\nstopped")
    except SystemExit:
        raise
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
