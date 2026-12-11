"""Small local dashboard: live meters, band gains, knobs.

Standard library only (http.server + server-sent events), so it adds no
dependencies and starts instantly.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parent / "web"


class DashboardServer:
    def __init__(self, engine, source=None, port: int = 8765,
                 host: str = "127.0.0.1", presets=None):
        self.engine = engine
        self.source = source
        self.port = port
        self.host = host
        self.presets = presets
        self.httpd = None
        self.thread = None

    def snapshot(self) -> dict:
        stats = self.engine.stats()
        if self.source is not None:
            stats.update(self.source())
        stats["model"] = (self.engine.model_path.stem
                          if self.engine.model_ok else "no model")
        stats["preset"] = self.engine.preset.name
        stats["gate_on"] = bool(self.engine.gate is not None
                                and self.engine.preset.voice_enabled)
        return stats

    def start(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _send(self, code, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else body.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                path = self.path.split("?")[0]
                if path in ("/", "/index.html"):
                    try:
                        html = (WEB_DIR / "index.html").read_bytes()
                    except OSError:
                        self._send(500, "dashboard file missing", "text/plain")
                        return
                    self._send(200, html, "text/html; charset=utf-8")
                    return
                if path == "/api/stats":
                    self._send(200, json.dumps(outer.snapshot()))
                    return
                if path == "/api/presets":
                    names = list((outer.presets or {}).keys())
                    self._send(200, json.dumps({"presets": names}))
                    return
                self._send(404, json.dumps({"error": "not found"}))

            def do_POST(self):
                path = self.path.split("?")[0]
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    payload = json.loads(raw or b"{}")
                except json.JSONDecodeError:
                    self._send(400, json.dumps({"error": "bad json"}))
                    return
                try:
                    if path == "/api/preset":
                        name = str(payload.get("name", ""))
                        outer.engine.set_preset(name)
                        self._send(200, json.dumps({"ok": True}))
                        return
                    if path == "/api/params":
                        params = {}
                        for key in ("warmth", "denoise_db", "voice_db", "deess",
                                    "low_shelf_db", "air_db", "transient_db"):
                            if key in payload:
                                params[key] = float(payload[key])
                        if "voice_enabled" in payload:
                            params["voice_enabled"] = bool(payload["voice_enabled"])
                        outer.engine.update(**params)
                        self._send(200, json.dumps({"ok": True}))
                        return
                except Exception as exc:
                    self._send(400, json.dumps({"error": str(exc)}))
                    return
                self._send(404, json.dumps({"error": "not found"}))

        self.httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def stop(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
