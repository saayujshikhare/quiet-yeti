"""Build dist/QuietYeti.exe.  Needs: pip install -r requirements-build.txt

The exe is one file and has no console.  It runs the tray by default and
accepts --install / --uninstall for the installer.
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    if not (ROOT / "assets" / "quiet_yeti.ico").exists():
        subprocess.run([sys.executable, str(ROOT / "tools" / "make_icons.py")],
                       check=True, cwd=ROOT)
    spec = ROOT / "build_files" / "quiet_yeti.spec"
    print(f"building {spec.name} ...")
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
                    "--distpath", str(ROOT / "dist"),
                    "--workpath", str(ROOT / "build"), str(spec)],
                   check=True, cwd=ROOT)
    exe = ROOT / "dist" / "QuietYeti.exe"
    if not exe.exists():
        print("build finished without dist/QuietYeti.exe", file=sys.stderr)
        return 1
    print(f"{exe}  {exe.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
