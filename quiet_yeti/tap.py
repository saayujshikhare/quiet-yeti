"""On-demand audio access for other programs.

The tray app does nothing while it is idle: no model in memory, no microphone
open, no audio thread.  A program asks for the cleaned signal at
http://127.0.0.1:8766/ and only then does the chain start.  When the last
listener leaves, the session stops after a grace period and the model is
released again.

Endpoints (loopback only, JSON unless stated):

    GET  /health              state, listeners, last error; never starts audio
    GET  /access              start the chain and hold it for the idle timeout
    GET  /pcm?seconds=N       raw mono PCM, 16-bit little-endian, 48 kHz
    GET  /wav?seconds=N       the same audio in a WAV file

If a key is set in the settings, /access, /pcm and /wav need it as ?token= or
in the X-Quiet-Yeti-Key header.

numpy is imported when a session starts, not at module import, so the idle tray
stays small.
"""

import hmac
import json
import logging
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .config import BLOCK, SAMPLE_RATE
from .settings import Settings

log = logging.getLogger("quiet_yeti.tap")

CHUNK = 960            # 20 ms of audio per write
MAX_SECONDS = 3600     # streamed, nothing is buffered
MAX_WAV_SECONDS = 300  # a whole WAV file sits in memory, so keep it short


# ----------------------------------------------------------------------
# audio buffer shared by the audio thread and the HTTP listeners
# ----------------------------------------------------------------------
class AudioRing:
    """Bounded float32 buffer that wakes readers when new samples arrive.

    A slow listener loses the oldest audio instead of stalling the microphone.
    """

    def __init__(self, capacity: int):
        import numpy as np
        self._np = np
        self.cap = int(capacity)
        self.buf = np.zeros(self.cap, dtype=np.float32)
        self.w = 0                       # total samples written
        self.overruns = 0
        self.closed = False
        self.cond = threading.Condition()

    def now(self) -> int:
        with self.cond:
            return self.w

    def write(self, x) -> None:
        x = self._np.asarray(x, dtype=self._np.float32).reshape(-1)
        n = x.size
        if n == 0:
            return
        with self.cond:
            if n >= self.cap:
                self.buf[:] = x[-self.cap:]
            else:
                idx = self.w % self.cap
                end = idx + n
                if end <= self.cap:
                    self.buf[idx:end] = x
                else:
                    k = self.cap - idx
                    self.buf[idx:] = x[:k]
                    self.buf[:end - self.cap] = x[k:]
            self.w += n
            self.cond.notify_all()

    def read(self, pos: int, n: int, timeout: float = 1.0):
        """Return (samples, new position).  Blocks until n new samples or timeout."""
        np = self._np
        with self.cond:
            deadline = time.monotonic() + timeout
            while self.w - pos < n and not self.closed:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self.cond.wait(left)
            if self.w - pos > self.cap:
                pos = self.w - self.cap     # listener fell behind: skip forward
                self.overruns += 1
            available = min(n, self.w - pos)
            if available <= 0:
                return np.zeros(0, dtype=np.float32), pos
            start = pos % self.cap
            if start + available <= self.cap:
                data = self.buf[start:start + available].copy()
            else:
                k = self.cap - start
                data = np.concatenate((self.buf[start:], self.buf[:available - k]))
            return data, pos + available

    def close(self):
        with self.cond:
            self.closed = True
            self.cond.notify_all()


# ----------------------------------------------------------------------
# audio sources
# ----------------------------------------------------------------------
class _MicSource:
    """Blocking reads from the default or named input device."""

    def __init__(self, device, fs: int, block: int):
        self.device = device
        self.fs = fs
        self.block = block
        self.stream = None
        self.name = "microphone"

    def open(self):
        import numpy as np
        import sounddevice as sd
        try:
            self.stream = sd.InputStream(device=self.device, channels=1,
                                         samplerate=self.fs, dtype="float32",
                                         blocksize=self.block)
            self.stream.start()
        except Exception as exc:
            raise RuntimeError(
                f"cannot open the microphone (device {self.device}): {exc}. "
                "Run 'devices' and set the input in config.json.") from exc
        try:
            self.name = sd.query_devices(self.stream.device)["name"]
        except Exception:
            self.name = f"device {self.device}"
        self._np = np

    def read(self):
        data, _overflowed = self.stream.read(self.block)
        return self._np.asarray(data[:, 0], dtype=self._np.float32)

    def close(self):
        if self.stream is not None:
            try:
                self.stream.stop()
            finally:
                self.stream.close()
                self.stream = None


class _DemoSource:
    """The synthetic room, paced to real time."""

    def __init__(self, demo, fs: int, block: int):
        self.demo = demo
        self.fs = fs
        self.block = block
        self.period = block / fs
        self.name = "demo source"
        self._next = time.perf_counter()

    def open(self):
        self._next = time.perf_counter()

    def read(self):
        self._next += self.period
        delay = self._next - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        return self.demo.next_block()

    def close(self):
        pass


class LiveSession:
    """Engine + source + ring buffer + one audio thread."""

    def __init__(self, engine, source, fs: int = SAMPLE_RATE, seconds: float = 4.0):
        self.engine = engine
        self.source = source
        self.fs = fs
        self.ring = AudioRing(int(seconds * fs))
        self.started_at = time.time()
        self.blocks = 0
        self.errors = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._pump, daemon=True,
                                        name="quiet-yeti-audio")
        self.source_name = getattr(source, "name", "unknown")

    def start(self) -> "LiveSession":
        self.source.open()
        self.started_at = time.time()
        self._thread.start()
        return self

    def _pump(self):
        while not self._stop.is_set():
            try:
                x = self.source.read()
            except Exception as exc:      # unplugged mic, closed stream
                self.errors += 1
                if self.errors == 1:
                    log.warning("audio read failed: %s", exc)
                if self.errors > 40:      # 2 s of failures: give up quietly
                    log.error("audio input is gone; stopping the session")
                    self.ring.close()
                    break
                time.sleep(0.05)
                continue
            y = self.engine.process(x)
            self.blocks += 1
            self.ring.write(y)

    def stop(self):
        self._stop.set()
        self.ring.close()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        try:
            self.source.close()
        except Exception as exc:          # pragma: no cover - device dependent
            log.warning("closing the source failed: %s", exc)

    @property
    def alive(self) -> bool:
        return self._thread.is_alive() and not self._stop.is_set()

    def health(self) -> dict:
        return {
            "source": self.source_name,
            "blocks": self.blocks,
            "errors": self.errors,
            "overruns": self.ring.overruns,
            "uptime_s": round(time.time() - self.started_at, 1),
        }


def make_session(settings: Settings, demo: bool = False,
                 enroll: bool = True) -> LiveSession:
    """Load the model and build a session.  Called on the first access only."""
    from .engine import Engine

    profile = settings.profile_path()
    if profile is not None and not profile.exists():
        log.warning("voiceprint not found: %s", profile)
        profile = None
    engine = Engine(preset=settings.preset, model_path=settings.model or None,
                    profile_path=profile)
    if not engine.model_ok:
        log.warning("model missing (%s); the denoiser is bypassed", engine.model_path)
    if demo:
        from .demo import DemoSource
        source = DemoSource(SAMPLE_RATE, model_ok=engine.model_ok)
        if enroll and engine.gate is None:
            try:
                engine.enroll(source.enroll_audio(10.0))
                log.info("demo speaker enrolled, the voice gate is active")
            except ValueError as exc:
                log.info("demo voiceprint skipped: %s", exc)
        return LiveSession(engine, _DemoSource(source, SAMPLE_RATE, BLOCK), SAMPLE_RATE)

    device = None
    if settings.device:
        from .audio_io import find_input
        device = find_input(settings.device)
        if device is None:
            raise RuntimeError(
                f"no input device matched {settings.device!r}. Run 'devices', "
                "then put a name or an index in config.json.")
    return LiveSession(engine, _MicSource(device, SAMPLE_RATE, BLOCK), SAMPLE_RATE)


# ----------------------------------------------------------------------
# lazy lifecycle
# ----------------------------------------------------------------------
class AccessGate:
    """Owns the session.  Starts it on demand, stops it when nobody listens."""

    def __init__(self, factory, idle_timeout: float = 8.0,
                 start_timeout: float = 20.0, clock=time.monotonic):
        self.factory = factory
        self.idle_timeout = float(idle_timeout)
        self.start_timeout = float(start_timeout)
        self.clock = clock
        self._lock = threading.RLock()
        self._session = None
        self._starting: threading.Event | None = None
        self._clients = 0
        self._hold_until = 0.0
        self._idle_since = clock()
        self._state = "idle"
        self._error = None
        self._sessions = 0
        self._last_stop = ""
        self._stop = threading.Event()
        self._monitor = threading.Thread(target=self._watch, daemon=True,
                                         name="quiet-yeti-gate")
        self._monitor.start()

    # -- public ----------------------------------------------------------
    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def hold(self, seconds: float) -> None:
        """Keep the chain on for a while even without listeners."""
        with self._lock:
            self._hold_until = max(self._hold_until, self.clock() + float(seconds))

    def acquire(self, timeout: float | None = None) -> LiveSession:
        """Add a listener, starting the chain if needed."""
        timeout = self.start_timeout if timeout is None else timeout
        with self._lock:
            if self._state == "closed":
                raise RuntimeError("the tray is shutting down")
            self._clients += 1
            event = self._ensure_started()
        if event is not None and not event.wait(timeout):
            self.release()
            raise TimeoutError("the audio chain did not start in time")
        with self._lock:
            if self._state == "active" and self._session is not None:
                return self._session
            self._clients = max(0, self._clients - 1)
            raise RuntimeError(self._error or f"audio chain is {self._state}")

    def release(self) -> None:
        with self._lock:
            self._clients = max(0, self._clients - 1)
            if self._clients == 0:
                self._idle_since = self.clock()

    def stop_now(self) -> None:
        """Drop every listener and stop at the next monitor tick."""
        with self._lock:
            self._clients = 0
            self._hold_until = 0.0
            self._idle_since = self.clock() - self.idle_timeout - 1.0

    def shutdown(self) -> None:
        with self._lock:
            session = self._session
            self._session = None
            self._state = "closed"
            self._clients = 0
        self._stop.set()
        if session is not None:
            self._stop_session(session)

    def engine(self):
        with self._lock:
            return self._session.engine if self._session is not None else None

    def engine_stats(self) -> dict | None:
        engine = self.engine()
        return engine.stats() if engine is not None else None

    def health(self) -> dict:
        with self._lock:
            state = self._state
            clients = self._clients
            error = self._error
            sessions = self._sessions
            hold_left = max(0.0, self._hold_until - self.clock())
            session = self._session
            last_stop = self._last_stop
        out = {
            "state": state,
            "listeners": clients,
            "sessions_started": sessions,
            "hold_s_left": round(hold_left, 1),
            "idle_timeout_s": self.idle_timeout,
            "error": error,
            "last_stop": last_stop,
        }
        if session is not None:
            out["session"] = session.health()
            out["engine"] = session.engine.stats()
        return out

    # -- internals -------------------------------------------------------
    def _ensure_started(self):
        """Call with the lock held.  Returns an Event if a start is in flight."""
        if self._state == "active" and self._session is not None:
            return None
        if self._state == "starting" and self._starting is not None:
            return self._starting
        self._state = "starting"
        self._error = None
        event = threading.Event()
        self._starting = event
        threading.Thread(target=self._start, args=(event,), daemon=True,
                         name="quiet-yeti-start").start()
        return event

    def _start(self, event: threading.Event) -> None:
        try:
            session = self.factory()
            session = session.start()
        except Exception as exc:
            log.error("starting the audio chain failed: %s", exc)
            with self._lock:
                self._session = None
                self._state = "error"
                self._error = str(exc)
                self._idle_since = self.clock()
                self._starting = None
            event.set()
            return
        with self._lock:
            self._session = session
            self._state = "active"
            self._sessions += 1
            self._error = None
            self._starting = None
        event.set()                       # never leave a caller waiting
        log.info("audio chain started on %s",
                 getattr(session, "source_name", "audio source"))

    def _watch(self) -> None:
        while not self._stop.wait(0.25):
            with self._lock:
                if self._state not in ("active", "error"):
                    continue
                if self._clients:
                    continue
                deadline = max(self._hold_until, self._idle_since + self.idle_timeout)
                if self.clock() < deadline:
                    continue
                session = self._session
                self._session = None
                self._state = "idle"
                self._last_stop = time.strftime("%H:%M:%S")
            if session is not None:
                self._stop_session(session)

    @staticmethod
    def _stop_session(session) -> None:
        try:
            session.stop()
        except Exception as exc:          # pragma: no cover - device dependent
            log.warning("stopping the session failed: %s", exc)
        log.info("audio chain stopped, model released")


# ----------------------------------------------------------------------
# local HTTP endpoint
# ----------------------------------------------------------------------
class TapServer:
    """Loopback HTTP endpoint that turns a request into a running chain."""

    def __init__(self, gate: AccessGate, settings: Settings,
                 port: int | None = None, host: str = "127.0.0.1",
                 demo: bool = False):
        self.gate = gate
        self.settings = settings
        self.host = host
        self.demo = demo
        self.httpd = None
        self.thread = None
        self.on_shutdown = None       # set by the tray; /shutdown calls it
        self._port = int(port if port is not None else settings.port)

    # -- lifecycle -------------------------------------------------------
    def start(self) -> "TapServer":
        server = self

        class Handler(_TapHandler):
            app = server

        self.httpd = ThreadingHTTPServer((self.host, self._port), Handler)
        self.httpd.daemon_threads = True
        self._port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       daemon=True, name="quiet-yeti-tap")
        self.thread.start()
        log.info("listening on http://%s:%d/", self.host, self._port)
        return self

    def stop(self) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None

    @property
    def port(self) -> int:
        return self._port

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self._port}/"

    # -- data ------------------------------------------------------------
    @staticmethod
    def _seconds(query: dict, default: float, cap: float) -> float:
        raw = query.get("seconds", [default])[0]
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ValueError("seconds must be a number") from None
        if value <= 0:
            raise ValueError("seconds must be above zero")
        return min(value, cap)

    def snapshot(self) -> dict:
        from . import __version__
        engine = self.gate.engine()
        model = (Path(engine.model_path).stem if engine is not None
                 else Path(self.settings.model).stem if self.settings.model
                 else "quiet_yeti")
        data = {
            "app": "Quiet Yeti",
            "version": __version__,
            "demo": self.demo,
            "port": self._port,
            "preset": self.settings.preset,
            "model": model,
            "key_required": bool(self.settings.token),
            "endpoints": ["/health", "/access", "/pcm?seconds=30", "/wav?seconds=5"],
        }
        data.update(self.gate.health())
        data["model"] = model
        return data

    def wav_bytes(self, seconds: float) -> bytes:
        import io
        import wave

        import numpy as np

        session = self.gate.acquire()
        try:
            need = int(max(0.05, min(seconds, MAX_WAV_SECONDS)) * session.fs)
            pos = session.ring.now()
            chunks = []
            deadline = time.monotonic() + seconds + 10.0
            while need > 0 and time.monotonic() < deadline:
                data, pos = session.ring.read(pos, min(need, CHUNK * 2), timeout=1.0)
                if data.size == 0:
                    continue
                chunks.append(data)
                need -= data.size
        finally:
            self.gate.release()
        audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
        pcm = np.clip(audio, -1.0, 1.0)
        pcm = (pcm * 32767.0).astype("<i2").tobytes()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as fh:
            fh.setnchannels(1)
            fh.setsampwidth(2)
            fh.setframerate(session.fs)
            fh.writeframes(pcm)
        return buf.getvalue()


class _TapHandler(BaseHTTPRequestHandler):
    app: TapServer
    protocol_version = "HTTP/1.1"
    server_version = "QuietYeti"

    def log_message(self, *args):
        pass

    # -- helpers ---------------------------------------------------------
    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self, query: dict) -> bool:
        key = self.app.settings.token
        if not key:
            return True
        given = (query.get("token", [""])[0]
                 or self.headers.get("X-Quiet-Yeti-Key", ""))
        return hmac.compare_digest(given, key)

    def _query(self):
        return parse_qs(urlparse(self.path).query)

    # -- routes ----------------------------------------------------------
    def do_GET(self):
        path = urlparse(self.path).path
        query = self._query()
        try:
            if path in ("/", "/health"):
                self._json(200, self.app.snapshot())
                return
            if path in ("/access", "/pcm", "/wav", "/shutdown") \
                    and not self._authorized(query):
                self._json(401, {"error": "key required",
                                 "hint": "add ?token=... or X-Quiet-Yeti-Key"})
                return
            if path == "/access":
                self._access()
                return
            if path == "/pcm":
                self._pcm(query)
                return
            if path == "/wav":
                self._wav(query)
                return
            if path == "/shutdown":
                if self.app.on_shutdown is None:
                    self._json(409, {"error": "nothing to stop"})
                    return
                self._json(200, {"ok": True})
                threading.Thread(target=self.app.on_shutdown, daemon=True).start()
                return
            self._json(404, {"error": "not found",
                             "endpoints": self.app.snapshot()["endpoints"]})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except ValueError as exc:
            try:
                self._json(400, {"error": str(exc)})
            except OSError:
                pass
        except (RuntimeError, TimeoutError) as exc:
            try:
                self._json(503, {"error": str(exc), "state": self.app.gate.state})
            except OSError:
                pass

    def do_POST(self):
        self.do_GET()

    def _access(self):
        self.app.gate.hold(self.app.settings.idle_timeout_s)
        try:
            session = self.app.gate.acquire()
        finally:
            self.app.gate.release()
        self._json(200, {
            "ok": True,
            "sample_rate": session.fs,
            "channels": 1,
            "format": "s16le",
            "pcm": f"http://{self.app.host}:{self.app.port}/pcm",
            "latency_ms": 1000.0 * 768 / session.fs,
            "state": self.app.gate.state,
        })

    def _pcm(self, query):
        import numpy as np
        seconds = self.app._seconds(query, MAX_SECONDS, MAX_SECONDS)
        session = self.app.gate.acquire()
        self.send_response(200)
        self.send_header("Content-Type", "audio/L16; rate=48000; channels=1")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        pos = session.ring.now()
        remaining = int(seconds * session.fs)
        try:
            while remaining > 0:
                data, pos = session.ring.read(pos, min(remaining, CHUNK), timeout=1.0)
                if data.size == 0:
                    if not session.alive:
                        break
                    continue
                pcm = np.clip(data, -1.0, 1.0)
                self.wfile.write((pcm * 32767.0).astype("<i2").tobytes())
                remaining -= data.size
        finally:
            self.app.gate.release()

    def _wav(self, query):
        seconds = self.app._seconds(query, 5.0, MAX_WAV_SECONDS)
        body = self.app.wav_bytes(seconds)
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)
