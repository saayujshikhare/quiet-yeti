"""Device I/O: Blue Yeti in, cleaned signal out (speakers, file, dashboard)."""

import queue
import threading
import time
from pathlib import Path

import numpy as np

from .config import BLOCK, SAMPLE_RATE


def _sd():
    try:
        import sounddevice as sd
    except Exception as exc:  # pragma: no cover - depends on install
        raise RuntimeError(
            "sounddevice is not installed. Run: pip install -r requirements.txt"
        ) from exc
    return sd


def list_devices() -> list[dict]:
    sd = _sd()
    out = []
    for idx, dev in enumerate(sd.query_devices()):
        out.append({
            "index": idx,
            "name": dev["name"],
            "inputs": dev["max_input_channels"],
            "outputs": dev["max_output_channels"],
            "rate": dev["default_samplerate"],
            "hostapi": sd.query_hostapis(dev["hostapi"])["name"],
        })
    return out


def find_input(name_hint: str | None = "yeti") -> int | None:
    """Find an input device. Every word in the hint must appear in its name.

    With no hint the default input wins. Ties prefer the lower device index,
    because Windows lists the primary devices first. Returns None on no match,
    so a misspelled --device never opens a different microphone.
    """
    sd = _sd()
    words = (name_hint or "").lower().split()
    devices = sd.query_devices()
    try:
        default_in = int(sd.default.device[0])
    except (TypeError, ValueError):
        default_in = -1
    if not words:
        if 0 <= default_in < len(devices) and devices[default_in]["max_input_channels"]:
            return default_in
    best = None
    for idx, dev in enumerate(devices):
        if dev["max_input_channels"] < 1:
            continue
        if words and not all(w in dev["name"].lower() for w in words):
            continue
        api = sd.query_hostapis(dev["hostapi"])["name"].lower()
        quality = 2 if any(a in api for a in ("wasapi", "core audio", "alsa")) else 0
        if "directsound" in api:
            quality = 1
        score = 2 + quality + (1 if idx == default_in else 0)
        key = (score, -idx)
        if best is None or key > best[0]:
            best = (key, idx)
    return best[1] if best is not None else None


def find_output(name_hint: str | None) -> int | None:
    """Find an output device by name words.  None on no match.

    Ties prefer the higher-quality backend and the default device, the same rule
    as find_input.  A misspelled name never plays into a different speaker.
    """
    sd = _sd()
    words = (name_hint or "").lower().split()
    devices = sd.query_devices()
    try:
        default_out = int(sd.default.device[1])
    except (TypeError, ValueError):
        default_out = -1
    if not words:
        if 0 <= default_out < len(devices) and devices[default_out]["max_output_channels"]:
            return default_out
        return None
    best = None
    for idx, dev in enumerate(devices):
        if dev["max_output_channels"] < 1:
            continue
        if not all(w in dev["name"].lower() for w in words):
            continue
        api = sd.query_hostapis(dev["hostapi"])["name"].lower()
        quality = 2 if any(a in api for a in ("wasapi", "core audio", "alsa")) else 0
        if "directsound" in api:
            quality = 1
        score = 2 + quality + (1 if idx == default_out else 0)
        key = (score, -idx)
        if best is None or key > best[0]:
            best = (key, idx)
    return best[1] if best is not None else None


def resolve_output(input_index: int | None,
                   output_device: int | None = None) -> int | None:
    """Pick an output device on the same host API as the input.

    PortAudio cannot pair a WASAPI microphone with an MME speaker, and on
    Windows the default output often uses a different API. Choosing the default
    output of the microphone's own API avoids 'Illegal combination of I/O
    devices'. An explicit --output-device is checked, not silently changed.
    """
    sd = _sd()
    if input_index is None:
        return int(output_device) if output_device is not None else None
    api = sd.query_devices(input_index)["hostapi"]
    api_name = sd.query_hostapis(api)["name"]
    if output_device is not None:
        out = int(output_device)
        out_api = sd.query_devices(out)["hostapi"]
        if out_api != api:
            raise RuntimeError(
                f"input {input_index} is on {api_name}, output {out} is on "
                f"{sd.query_hostapis(out_api)['name']}. Use two devices from the "
                "same backend, or omit --output-device to pick a matching one.")
        return out
    try:
        default_out = int(sd.default.device[1])
    except (TypeError, ValueError):
        default_out = -1
    outputs = [idx for idx, dev in enumerate(sd.query_devices())
               if dev["max_output_channels"] > 0 and dev["hostapi"] == api]
    if default_out in outputs:
        return default_out
    if outputs:
        return outputs[0]
    raise RuntimeError(
        f"no output device on {api_name} (the microphone's audio backend). "
        "Run 'devices' and pass --output-device with one from the same backend.")


def record(seconds: float, device: int | None = None,
           fs: int = SAMPLE_RATE) -> np.ndarray:
    """Record mono float32 audio for enrollment or noise profiling."""
    sd = _sd()
    frames = int(seconds * fs)
    chunks = []
    try:
        with sd.InputStream(device=device, channels=1, samplerate=fs,
                            dtype="float32", blocksize=1024) as stream:
            remaining = frames
            while remaining > 0:
                block, overflowed = stream.read(min(1024, remaining))
                if overflowed:
                    pass
                chunks.append(block[:, 0].copy())
                remaining -= block.shape[0]
    except Exception as exc:
        raise RuntimeError(
            f"cannot record at {fs} Hz from device {device}: {exc}\n"
            "Run 'devices' to check the input device and its sample rate.") from exc
    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    return audio[:frames].astype(np.float32)


class _Writer(threading.Thread):
    def __init__(self, path: str, fs: int):
        super().__init__(daemon=True)
        self.path = path
        self.fs = fs
        self.q: queue.Queue = queue.Queue(maxsize=256)
        self.stop_flag = threading.Event()
        self.error = None

    def run(self):
        import soundfile as sf
        try:
            with sf.SoundFile(self.path, "w", samplerate=self.fs, channels=1,
                              subtype="PCM_16") as fh:
                while not (self.stop_flag.is_set() and self.q.empty()):
                    try:
                        data = self.q.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    fh.write(data)
        except Exception as exc:  # pragma: no cover - depends on the disk
            self.error = exc

    def push(self, block: np.ndarray):
        try:
            self.q.put_nowait(block.copy())
        except queue.Full:
            pass

    def finish(self):
        self.stop_flag.set()
        self.join(timeout=5.0)


def run_live(engine, device: int | None = None, output_device: int | None = None,
             out_path: str | None = None, seconds: float | None = None,
             monitor=None, fs: int = SAMPLE_RATE, callback_hook=None) -> dict:
    """Duplex stream: mic -> engine -> speakers (and optional WAV)."""
    sd = _sd()
    status = {"xruns": 0, "blocks": 0, "frames": 0, "peak": 0.0}
    writer = _Writer(out_path, fs) if out_path else None

    def callback(indata, outdata, frames, time_info, sd_status):
        if sd_status:
            status["xruns"] += 1
        y = engine.process(indata[:, 0])
        outdata[:, 0] = y
        if writer:
            writer.push(y)
        status["blocks"] += 1
        status["frames"] += frames
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        status["peak"] = max(status["peak"], peak)
        if callback_hook:
            callback_hook(engine, y)

    if device is None:
        try:
            device = int(sd.default.device[0])
        except (TypeError, ValueError):
            device = None
    out_dev = resolve_output(device, output_device)
    try:
        stream = sd.Stream(device=(device, out_dev), channels=(1, 1),
                           samplerate=fs, blocksize=BLOCK, dtype="float32",
                           latency="low", callback=callback)
    except Exception as exc:
        raise RuntimeError(
            f"cannot open audio stream (input {device}, output {out_dev}): {exc}\n"
            "Run 'devices', then pass --device N and --output-device M from the "
            "same audio backend.") from exc

    if writer:
        writer.start()
    started = time.time()
    info = {}
    try:
        with stream:
            info = {"input_latency": stream.latency[0],
                    "output_latency": stream.latency[1],
                    "device_latency_ms": round(1000.0 * sum(stream.latency), 1)}
            try:
                while True:
                    time.sleep(0.25)
                    if seconds and time.time() - started >= seconds:
                        break
            except KeyboardInterrupt:
                pass
    except Exception as exc:
        raise RuntimeError(f"audio stream failed: {exc}") from exc
    finally:
        if writer:
            writer.finish()
    if writer and writer.error is not None:
        status["write_error"] = str(writer.error)
    status.update(info)
    status["input_name"] = (f"{sd.query_devices(device)['name']} "
                            f"({sd.query_hostapis(sd.query_devices(device)['hostapi'])['name']})"
                            if device is not None else "default")
    status["output_name"] = (f"{sd.query_devices(out_dev)['name']} "
                             f"({sd.query_hostapis(sd.query_devices(out_dev)['hostapi'])['name']})"
                             if out_dev is not None else "default")
    status["engine_rtf"] = engine.rtf
    status["seconds"] = time.time() - started
    return status


def start_dashboard(engine, port: int = 8765, host: str = "127.0.0.1",
                    source=None, presets=None):
    from .server import DashboardServer
    server = DashboardServer(engine, source=source, port=port, host=host,
                             presets=presets)
    server.start()
    return server
