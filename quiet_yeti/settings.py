"""The resident app's small JSON settings file.

Defaults are chosen for the Blue Yeti on this laptop: the microphone is found
by name, the cleaner waits 8 s for a new listener before it unloads, and the
local endpoint asks for a key so a web page cannot pull the microphone.
"""

import json
import secrets
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .paths import config_path

DEFAULT_PORT = 8766


@dataclass
class Settings:
    preset: str = "podcast"
    device: str = "yeti"           # input device name hint; "" means default
    profile: str | None = None     # voiceprint json, absolute or in the home
    model: str | None = None       # empty: the bundled model
    port: int = DEFAULT_PORT
    idle_timeout_s: float = 8.0    # grace period after the last listener
    token: str = ""                # empty: the endpoint needs no key
    path: Path | None = field(default=None, repr=False, compare=False)

    # -- files -----------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path | None = None) -> "Settings":
        target = Path(path) if path else config_path()
        data = {}
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        allowed = {f.name for f in fields(cls) if f.name != "path"}
        obj = cls(**{k: v for k, v in data.items() if k in allowed})
        obj.path = target
        return obj

    def save(self, path: str | Path | None = None):
        target = Path(path) if path else (self.path or config_path())
        self.path = target
        target.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        data.pop("path", None)
        target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return target

    # -- helpers ---------------------------------------------------------
    def ensure_token(self) -> str:
        if not self.token:
            self.token = secrets.token_hex(8)
        return self.token

    def profile_path(self) -> Path | None:
        """Resolve the voiceprint. Relative names live next to the settings."""
        if not self.profile:
            return None
        p = Path(self.profile).expanduser()
        if p.is_absolute():
            return p
        base = (self.path.parent if self.path else Path.cwd())
        return base / p
