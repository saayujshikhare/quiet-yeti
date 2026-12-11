"""Where the installed app keeps its files.

The code and the model may live in a read-only bundle; the settings, the log,
the voiceprints and the recordings belong to the user.  Kept apart so an
executable can be updated without touching them.

The folder is %LOCALAPPDATA%\\QuietYeti by default.  QUIET_YETI_HOME overrides
it, which the tests and a portable copy use.
"""

import os
from pathlib import Path

APP_NAME = "QuietYeti"
EXE_NAME = "QuietYeti.exe"
LAUNCHER_NAME = "QuietYeti.pyw"


def bundle_root() -> Path:
    """The folder that holds the package and its models."""
    return Path(__file__).resolve().parent.parent


def home_dir() -> Path:
    env = os.environ.get("QUIET_YETI_HOME")
    if env:
        return Path(env).expanduser().resolve()
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return Path(base) / APP_NAME


def config_path(home: str | Path | None = None) -> Path:
    return Path(home).expanduser().resolve() / "config.json" if home \
        else home_dir() / "config.json"


def log_path(home: str | Path | None = None) -> Path:
    return Path(home).expanduser().resolve() / "quiet_yeti.log" if home \
        else home_dir() / "quiet_yeti.log"


def asset_path(name: str) -> Path:
    return bundle_root() / "assets" / name
