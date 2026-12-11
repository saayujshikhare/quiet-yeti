"""Entry point of the packaged QuietYeti.exe.

The exe is built for the notification area, so it has no console.  Install and
uninstall still need to say something when they fail: a message box does that,
and --no-dialog keeps the tests quiet.
"""

import argparse
import os
import sys
from pathlib import Path

from . import __version__


def _dialog(text: str, title: str = "Quiet Yeti") -> None:
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, title, 0x10)
    except Exception:
        pass


def _quiet_streams() -> None:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="QuietYeti",
        description="Quiet Yeti: clean microphone input, started on demand.")
    p.add_argument("--version", action="store_true")
    p.add_argument("--install", action="store_true", help="install and start")
    p.add_argument("--uninstall", action="store_true", help="remove startup and files")
    p.add_argument("--tray", action="store_true", help="run in the tray (default)")
    p.add_argument("--home", default=None, help="data folder")
    p.add_argument("--no-start", action="store_true", help="install without starting")
    p.add_argument("--no-autostart", action="store_true", help="install without a login item")
    p.add_argument("--no-shortcut", action="store_true", help="no Start menu shortcut")
    p.add_argument("--keep-files", action="store_true", help="uninstall without deleting files")
    p.add_argument("--no-dialog", action="store_true", help="never show a message box")
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    _quiet_streams()
    # Unknown flags belong to the tray (--headless, --demo, --port, ...).
    args, _unknown = _parser().parse_known_args(argv)

    if args.version:
        return 0

    if args.home:
        os.environ["QUIET_YETI_HOME"] = str(Path(args.home).expanduser().resolve())

    from . import install
    from .tray import setup_logging

    home = Path(args.home).expanduser().resolve() if args.home else None
    setup_logging(path=(home / "quiet_yeti.log") if home else None,
                  level=10 if args.log_level.upper() == "DEBUG" else 20)

    if args.install or args.uninstall:
        try:
            if args.uninstall:
                report = install.uninstall(
                    home, keep_files=args.keep_files,
                    shortcut=not args.no_shortcut)
            else:
                report = install.install(
                    home, autostart=not args.no_autostart,
                    shortcut=not args.no_shortcut, start=not args.no_start)
        except Exception as exc:
            if not args.no_dialog:
                _dialog(f"Quiet Yeti failed:\n\n{exc}")
            return 1
        if not args.no_dialog and args.install:
            _dialog("Quiet Yeti is installed.\n\n"
                    "It runs in the notification area and starts cleaning when "
                    "a program asks for audio.\n\n"
                    f"Folder: {report['home']}")
        return 0

    from .tray import main as tray_main
    rest = [a for a in argv if a not in ("--tray", "--no-dialog")]
    return tray_main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
