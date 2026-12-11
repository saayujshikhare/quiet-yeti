# -*- mode: python ; coding: utf-8 -*-
"""One-file, windowed build of the tray app and its installer."""

from pathlib import Path

ROOT = Path(SPECPATH).parent          # noqa: F821 - set by PyInstaller
ASSETS = ROOT / "assets"

a = Analysis(
    [str(ROOT / "build_files" / "entry.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[
        (str(ROOT / "models"), "models"),
        (str(ASSETS), "assets"),
        (str(ROOT / "quiet_yeti" / "web"), "quiet_yeti/web"),
    ],
    hiddenimports=["pystray._win32"],
    hookspath=[],
    runtime_hooks=[],
    excludes=["torch", "torchaudio", "tkinter", "matplotlib", "pytest",
              "IPython"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="QuietYeti",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    icon=str(ASSETS / "quiet_yeti.ico"),
    version=str(ROOT / "build_files" / "version_info.txt"),
)
