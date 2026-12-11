"""The resident tray app.

Sits in the notification area and does almost nothing.  It owns the local
endpoint (tap.py) and the access gate, which starts the chain only when a
program asks for the cleaned audio.  The menu can hold the chain open, open the
dashboard, copy the access key and turn the login item on or off.
"""

import argparse
import logging
import logging.handlers
import os
import subprocess
import threading
import webbrowser
from pathlib import Path
from types import SimpleNamespace

from . import __version__, install, paths
from .config import N_BANDS, PRESETS
from .settings import Settings
from .tap import AccessGate, TapServer, make_session

log = logging.getLogger("quiet_yeti")

ICON_IDLE = "tray_idle.png"
ICON_ACTIVE = "tray_active.png"
DASHBOARD_HOLD_S = 600.0


# ----------------------------------------------------------------------
# logging
# ----------------------------------------------------------------------
def setup_logging(path: Path | None = None, level: int = logging.INFO):
    target = path or paths.log_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("quiet_yeti")
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.handlers.RotatingFileHandler(
        target, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"))
    root.addHandler(handler)
    return target


# ----------------------------------------------------------------------
# what the dashboard needs from an engine that may be asleep
# ----------------------------------------------------------------------
class _Facade:
    """Duck-typed engine for the dashboard, so it also works while idle."""

    def __init__(self, gate: AccessGate, settings: Settings):
        self.gate = gate
        self.settings = settings

    @property
    def preset(self):
        return SimpleNamespace(name=self.settings.preset,
                               voice_enabled=True)

    @property
    def model_ok(self) -> bool:
        return self.model_path.exists()

    @property
    def model_path(self) -> Path:
        if self.settings.model:
            return Path(self.settings.model)
        return paths.bundle_root() / "models" / "quiet_yeti.npz"

    @property
    def gate(self):
        return self if self.settings.profile else None

    def stats(self) -> dict:
        stats = self.gate.engine_stats()
        if stats is None:
            stats = {
                "in_db": -120.0, "out_db": -120.0, "noise_db": -120.0,
                "gain_db": 0.0, "voice": 0.0, "voice_gain_db": 0.0,
                "presence": 0.0, "click": False, "rtf": 0.0,
                "bands_db": [-120.0] * N_BANDS, "gains_db": [0.0] * N_BANDS,
                "latency_ms": 16.0, "model_ok": True, "frames": 0, "f0": 0.0,
            }
        stats["asleep"] = self.gate.state == "idle"
        return stats

    def set_preset(self, name: str):
        if name not in PRESETS:
            raise KeyError(f"unknown preset {name!r}")
        self.settings.preset = name
        self.settings.save()
        engine = self.gate.engine()
        if engine is not None:
            engine.set_preset(name)
        log.info("preset -> %s", name)

    def update(self, **params):
        engine = self.gate.engine()
        if engine is not None:
            engine.update(**params)


# ----------------------------------------------------------------------
# tray app
# ----------------------------------------------------------------------
class TrayApp:
    def __init__(self, settings: Settings, gate: AccessGate, server: TapServer,
                 demo: bool = False):
        self.settings = settings
        self.gate = gate
        self.server = server
        self.demo = demo
        self.icon = None
        self.dashboard = None
        self._done = threading.Event()
        self._closing = False
        self._last_state = None
        self._images = {}
        # --uninstall asks a running tray to leave before it deletes the files
        server.on_shutdown = self._remote_quit

    # -- icon art --------------------------------------------------------
    def _image(self, state: str):
        name = ICON_ACTIVE if state in ("active", "starting") else ICON_IDLE
        if name in self._images:
            return self._images[name]
        path = paths.asset_path(name)
        image = None
        try:
            from PIL import Image
            if path.exists():
                image = Image.open(path).convert("RGBA")
            else:
                image = Image.new("RGBA", (64, 64), (16, 24, 30, 255))
        except Exception as exc:      # pragma: no cover - pillow missing
            log.warning("cannot load the tray icon: %s", exc)
        self._images[name] = image
        return image

    # -- menu ------------------------------------------------------------
    def _menu(self):
        import pystray
        return pystray.Menu(
            pystray.MenuItem(self._status_text, None, enabled=False),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Start now (10 min)", self._hold,
                             enabled=lambda item: self.gate.state not in ("active",)),
            pystray.MenuItem("Stop now", self._stop_now,
                             enabled=lambda item: self.gate.state != "idle"),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Open dashboard", self._open_dashboard, default=True),
            pystray.MenuItem("Copy access key", self._copy_key),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Start at login", self._toggle_autostart,
                             checked=lambda item: install.autostart_enabled()),
            pystray.MenuItem("Open app folder", self._open_folder),
            pystray.MenuItem("Open log", self._open_log),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Exit", self._quit),
        )

    def _status_text(self, item=None) -> str:
        state = self.gate.state
        label = {"idle": "idle — waiting for a program",
                 "starting": "starting…",
                 "active": "cleaning — in use",
                 "error": "error — see the log",
                 "closed": "stopped"}.get(state, state)
        return f"Quiet Yeti — {label}"

    # -- menu actions ----------------------------------------------------
    def _hold(self, icon=None, item=None):
        self.gate.hold(DASHBOARD_HOLD_S)
        log.info("held open for %d s", int(DASHBOARD_HOLD_S))
        threading.Thread(target=self._wake, daemon=True,
                         name="quiet-yeti-wake").start()

    def _wake(self):
        try:
            self.gate.acquire()
            self.gate.release()
        except Exception as exc:
            log.error("cannot start the chain: %s", exc)
        self._refresh()

    def _remote_quit(self):
        log.info("a program asked the tray to stop (uninstall)")
        threading.Thread(target=self._quit, daemon=True).start()

    def _stop_now(self, icon=None, item=None):
        self.gate.stop_now()
        log.info("stop requested")

    def _open_dashboard(self, icon=None, item=None):
        try:
            if self.dashboard is None:
                from .server import DashboardServer
                facade = _Facade(self.gate, self.settings)
                port = self.settings.port + 1
                self.dashboard = DashboardServer(
                    facade, port=port, host="127.0.0.1", presets=PRESETS).start()
                log.info("dashboard on %s", self.dashboard.url)
            self.gate.hold(DASHBOARD_HOLD_S)
            threading.Thread(target=self._wake, daemon=True,
                             name="quiet-yeti-wake").start()
            webbrowser.open(self.dashboard.url)
        except Exception as exc:
            log.error("cannot open the dashboard: %s", exc)

    def _copy_key(self, icon=None, item=None):
        text = self.settings.token or self.server.url
        try:
            subprocess.run(["clip.exe"], input=text.encode("ascii", "ignore"),
                           check=False,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            log.info("access key copied")
        except OSError as exc:
            log.warning("cannot copy the key: %s", exc)

    def _toggle_autostart(self, icon=None, item=None):
        try:
            if install.autostart_enabled():
                install.disable_autostart()
                log.info("start at login off")
            else:
                install.enable_autostart(paths.home_dir())
                log.info("start at login on")
        except Exception as exc:
            log.error("cannot change start at login: %s", exc)

    def _open_folder(self, icon=None, item=None):
        _open(paths.home_dir())

    def _open_log(self, icon=None, item=None):
        _open(paths.log_path())

    def _quit(self, icon=None, item=None):
        if self._closing:
            return
        self._closing = True
        log.info("exit requested")
        self.gate.shutdown()
        if self.dashboard is not None:
            self.dashboard.stop()
        self.server.stop()
        self._done.set()
        if self.icon is not None:
            self.icon.stop()

    # -- state -> icon ---------------------------------------------------
    def _refresh(self):
        state = self.gate.state
        if state == self._last_state or self.icon is None:
            return
        self._last_state = state
        try:
            self.icon.icon = self._image(state)
            self.icon.title = f"Quiet Yeti — {state}"
            self.icon.update_menu()
        except Exception as exc:      # pragma: no cover - shell dependent
            log.debug("icon update failed: %s", exc)

    def _watch(self):
        while not self._done.wait(0.5):
            self._refresh()

    # -- run -------------------------------------------------------------
    def run(self, headless: bool = False, quit_after: float | None = None) -> int:
        try:
            self.server.start()
        except OSError as exc:
            log.error("cannot listen on port %d: %s", self.server.port, exc)
            if headless:
                return 1
        log.info("tray ready: home=%s port=%d demo=%s idle_timeout=%.1f s",
                 paths.home_dir(), self.server.port, self.demo,
                 self.settings.idle_timeout_s)
        if quit_after:
            threading.Timer(float(quit_after), self._quit).start()
        try:
            if headless:
                self._done.wait()
            else:
                import pystray
                self.icon = pystray.Icon("quiet_yeti", self._image("idle"),
                                         "Quiet Yeti", menu=self._menu())
                threading.Thread(target=self._watch, daemon=True,
                                 name="quiet-yeti-icon").start()
                self.icon.run(setup=lambda icon: setattr(icon, "visible", True))
        except KeyboardInterrupt:
            pass
        finally:
            if not self._closing:
                self._quit()
        return 0


def _open(path: Path) -> None:
    try:
        if install.is_windows():
            os.startfile(str(path))       # noqa: S606 - opens the user's folder
        else:
            webbrowser.open(path.as_uri())
    except OSError as exc:
        log.warning("cannot open %s: %s", path, exc)


def build_app(settings: Settings, demo: bool = False, port: int | None = None) -> TrayApp:
    gate = AccessGate(lambda: make_session(settings, demo=demo),
                      idle_timeout=settings.idle_timeout_s)
    server = TapServer(gate, settings, port=port, demo=demo)
    return TrayApp(settings, gate, server, demo=demo)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="quiet_yeti tray",
        description="Resident tray app. It starts the chain only on request.")
    p.add_argument("--home", default=None, help="data folder (default: %%LOCALAPPDATA%%\\QuietYeti)")
    p.add_argument("--headless", action="store_true", help="no icon, for tests and servers")
    p.add_argument("--demo", action="store_true", help="synthetic audio instead of the mic")
    p.add_argument("--port", type=int, default=None, help="local access port")
    p.add_argument("--quit-after", type=float, default=None, help="exit after N seconds")
    p.add_argument("--no-instance", action="store_true", help="allow a second tray")
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.home:
        os.environ["QUIET_YETI_HOME"] = str(Path(args.home).expanduser().resolve())
    setup_logging(level=getattr(logging, str(args.log_level).upper(), logging.INFO))
    log.info("Quiet Yeti %s starting (pid %d)", __version__, os.getpid())

    settings = Settings.load()
    if not settings.path.exists():
        settings.ensure_token()
        settings.save()
    if settings.preset not in PRESETS:
        settings.preset = "podcast"

    if not args.no_instance:
        handle = install.acquire_instance(f"tray-{args.port or settings.port}")
        if handle is None:
            log.info("another tray is already running")
            return 0

    app = build_app(settings, demo=args.demo, port=args.port)
    return app.run(headless=args.headless, quit_after=args.quit_after)


if __name__ == "__main__":
    raise SystemExit(main())
