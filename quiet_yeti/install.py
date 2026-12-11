"""Install, uninstall and start-at-login for the tray app.

Per user only, so no administrator rights: everything lives under
%LOCALAPPDATA%\\QuietYeti and HKEY_CURRENT_USER.

    QuietYeti.exe --install            copy the app, add startup, run in the tray
    QuietYeti.exe --uninstall          remove startup and the files
    QuietYeti.exe --tray               what the startup entry runs

The tests use QUIET_YETI_ID to write their own registry entries, so a check
never touches the real install.
"""

import os
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

from . import __version__
from . import paths
from .settings import Settings

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall"
APP_KEY = r"Software"

DISPLAY_NAME = "Quiet Yeti"


def app_id() -> str:
    """Registry name for this install.  Tests set QUIET_YETI_ID."""
    return os.environ.get("QUIET_YETI_ID") or "QuietYeti"


def is_windows() -> bool:
    return os.name == "nt"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def require_windows() -> None:
    if not is_windows():
        raise RuntimeError("install, uninstall and start-at-login are Windows only")


# ----------------------------------------------------------------------
# paths and launch commands
# ----------------------------------------------------------------------
def installed_program(home: str | Path) -> Path:
    home = Path(home)
    exe = home / paths.EXE_NAME
    if exe.exists():
        return exe
    return home / paths.LAUNCHER_NAME


def launch_args(home: str | Path) -> list[str]:
    """The command line that starts the tray from an installed folder."""
    home = Path(home).expanduser().resolve()
    if (home / paths.EXE_NAME).exists():
        return [str(home / paths.EXE_NAME), "--tray", "--home", str(home)]
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    if not pythonw.exists():
        pythonw = Path(sys.executable)
    return [str(pythonw), str(home / paths.LAUNCHER_NAME),
            "--tray", "--home", str(home)]


def launch_command(home: str | Path) -> str:
    return subprocess.list2cmdline(launch_args(home))


# ----------------------------------------------------------------------
# copy the program
# ----------------------------------------------------------------------
def _src_root() -> Path:
    return paths.bundle_root()


def copy_program(home: str | Path) -> bool:
    """Copy the executable (frozen) or the package (source).  True if copied."""
    home = Path(home).expanduser().resolve()
    home.mkdir(parents=True, exist_ok=True)
    if is_frozen():
        import time
        target = home / paths.EXE_NAME
        source = Path(sys.executable).resolve()
        if source == target:
            return False
        for attempt in range(20):
            try:
                shutil.copy2(source, target)
                return True
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.25)          # the old tray is still closing
        return False
    src = _src_root()
    if src == home:
        return False
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".venv", "profiles",
                                    "build", "dist")
    shutil.copytree(src / "quiet_yeti", home / "quiet_yeti",
                    dirs_exist_ok=True, ignore=ignore)
    for name in ("models", "assets"):
        if (src / name).exists():
            shutil.copytree(src / name, home / name, dirs_exist_ok=True, ignore=ignore)
    write_launcher(home)
    return True


def write_launcher(home: str | Path) -> Path:
    """A .pyw entry point, so the startup entry opens no console window."""
    home = Path(home).expanduser().resolve()
    target = home / paths.LAUNCHER_NAME
    target.write_text(
        "# Quiet Yeti launcher. Created by --install.\n"
        "import os\n"
        "import sys\n"
        "\n"
        "here = os.path.dirname(os.path.abspath(__file__))\n"
        "os.environ.setdefault(\"QUIET_YETI_HOME\", here)\n"
        "sys.path.insert(0, here)\n"
        "\n"
        "from quiet_yeti.tray import main  # noqa: E402\n"
        "\n"
        "raise SystemExit(main([\"--home\", here] + sys.argv[1:]))\n",
        encoding="utf-8", newline="\n")
    return target


# ----------------------------------------------------------------------
# registry: start at login
# ----------------------------------------------------------------------
def enable_autostart(home: str | Path) -> str:
    require_windows()
    import winreg
    command = launch_command(home)
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0,
                        winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, app_id(), 0, winreg.REG_SZ, command)
    return command


def disable_autostart() -> bool:
    require_windows()
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0,
                            winreg.KEY_SET_VALUE) as key:
            winreg.DeleteValue(key, app_id())
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return False


def autostart_enabled() -> bool:
    if not is_windows():
        return False
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_READ) as key:
            value, _kind = winreg.QueryValueEx(key, app_id())
            return bool(value)
    except OSError:
        return False


def autostart_value() -> str:
    if not is_windows():
        return ""
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_READ) as key:
            value, _kind = winreg.QueryValueEx(key, app_id())
            return str(value)
    except OSError:
        return ""


# ----------------------------------------------------------------------
# registry: where it is, and Apps & features
# ----------------------------------------------------------------------
def write_install_home(home: str | Path) -> None:
    require_windows()
    import winreg
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER,
                            f"{APP_KEY}\\{app_id()}", 0, winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, "home", 0, winreg.REG_SZ, str(Path(home)))
        winreg.SetValueEx(key, "version", 0, winreg.REG_SZ, __version__)


def read_install_home() -> Path | None:
    if not is_windows():
        return None
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, f"{APP_KEY}\\{app_id()}",
                            0, winreg.KEY_READ) as key:
            value, _kind = winreg.QueryValueEx(key, "home")
            return Path(value)
    except OSError:
        return None


def delete_install_home() -> None:
    if not is_windows():
        return
    import winreg
    try:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, f"{APP_KEY}\\{app_id()}")
    except OSError:
        pass


def _uninstall_key() -> str:
    return f"{UNINSTALL_KEY}\\{app_id()}"


def write_uninstall_entry(home: str | Path) -> None:
    require_windows()
    import winreg
    home = Path(home)
    program = installed_program(home)
    uninstall = subprocess.list2cmdline(
        launch_args(home) + ["--uninstall", "--home", str(home)])
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, _uninstall_key(), 0,
                            winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, "DisplayName", 0, winreg.REG_SZ,
                          f"{DISPLAY_NAME} {__version__}")
        winreg.SetValueEx(key, "DisplayVersion", 0, winreg.REG_SZ, __version__)
        winreg.SetValueEx(key, "Publisher", 0, winreg.REG_SZ, DISPLAY_NAME)
        winreg.SetValueEx(key, "InstallLocation", 0, winreg.REG_SZ, str(home))
        winreg.SetValueEx(key, "DisplayIcon", 0, winreg.REG_SZ, str(program))
        winreg.SetValueEx(key, "UninstallString", 0, winreg.REG_SZ, uninstall)
        winreg.SetValueEx(key, "InstallDate", 0, winreg.REG_SZ,
                          date.today().strftime("%Y%m%d"))
        winreg.SetValueEx(key, "NoModify", 0, winreg.REG_DWORD, 1)
        winreg.SetValueEx(key, "NoRepair", 0, winreg.REG_DWORD, 1)


def uninstall_entry() -> dict:
    if not is_windows():
        return {}
    import winreg
    out = {}
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _uninstall_key(), 0,
                            winreg.KEY_READ) as key:
            for i in range(winreg.QueryInfoKey(key)[1]):
                name, value, _kind = winreg.EnumValue(key, i)
                out[name] = value
    except OSError:
        return {}
    return out


def delete_uninstall_entry() -> None:
    if not is_windows():
        return
    import winreg
    try:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, _uninstall_key())
    except OSError:
        pass


# ----------------------------------------------------------------------
# Start menu shortcut
# ----------------------------------------------------------------------
def start_menu_shortcut(name: str = DISPLAY_NAME) -> Path:
    return (Path(os.environ.get("APPDATA", Path.home())) / "Microsoft" / "Windows"
            / "Start Menu" / "Programs" / f"{name}.lnk")


def create_shortcut(home: str | Path, name: str = DISPLAY_NAME) -> Path | None:
    """Make a Start menu shortcut with the Windows Script Host, no extra module."""
    if not is_windows():
        return None
    home = Path(home)
    target = installed_program(home)
    args = subprocess.list2cmdline(launch_args(home)[1:])
    icon = target if target.suffix.lower() == ".exe" else str(home / "assets" / "quiet_yeti.ico")
    link = start_menu_shortcut(name)
    link.parent.mkdir(parents=True, exist_ok=True)
    script = Path(os.environ.get("TEMP", ".")) / f"quiet_yeti_shortcut_{os.getpid()}.ps1"

    def q(value) -> str:
        return str(value).replace("'", "''")

    script.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut("
        f"'{q(link)}')\n"
        f"$s.TargetPath = '{q(target)}'\n"
        f"$s.Arguments = '{q(args)}'\n"
        f"$s.WorkingDirectory = '{q(home)}'\n"
        f"$s.IconLocation = '{q(icon)}'\n"
        "$s.Description = 'Quiet Yeti - clean microphone input'\n"
        "$s.Save()\n", encoding="utf-8")
    try:
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-File", str(script)],
            check=True, capture_output=True, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise RuntimeError(f"could not create the Start menu shortcut: {detail}") from exc
    finally:
        script.unlink(missing_ok=True)
    return link


def remove_shortcut(name: str = DISPLAY_NAME) -> bool:
    link = start_menu_shortcut(name)
    try:
        link.unlink()
        return True
    except OSError:
        return False


# ----------------------------------------------------------------------
# install / uninstall / start
# ----------------------------------------------------------------------
def install(home: str | Path | None = None, autostart: bool = True,
            shortcut: bool = True, start: bool = True) -> dict:
    """Copy the app into place, add startup, and (by default) run it now."""
    require_windows()
    home = Path(home).expanduser().resolve() if home else paths.home_dir()
    if home == _src_root() and not is_frozen():
        raise RuntimeError("the install folder must be different from the source folder")
    home.mkdir(parents=True, exist_ok=True)

    # An upgrade replaces the exe, and Windows locks a running exe.
    if (home / "config.json").exists():
        stop_tray(home)
    copied = copy_program(home)

    settings = Settings.load(home / "config.json")
    if not settings.path.exists():
        settings.profile = None
        settings.model = None
    settings.ensure_token()
    settings.save(home / "config.json")

    (home / "profiles").mkdir(exist_ok=True)

    write_install_home(home)
    if autostart:
        enable_autostart(home)
    else:
        disable_autostart()
    if shortcut:
        create_shortcut(home)
    write_uninstall_entry(home)

    started = False
    if start:
        started = start_app(home)
    return {"home": str(home), "command": launch_command(home),
            "copied": copied, "started": started,
            "autostart": autostart_enabled(), "shortcut": shortcut}


def start_app(home: str | Path) -> bool:
    """Start the tray without a console window and without waiting."""
    args = launch_args(home)
    flags = 0
    if is_windows():
        flags = (getattr(subprocess, "DETACHED_PROCESS", 0)
                 | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                 | getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        subprocess.Popen(args, cwd=str(Path(home)), close_fds=True,
                         creationflags=flags, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except OSError:
        return False


def _ask_shutdown(url: str, token: str, timeout: float) -> bool:
    from urllib.request import Request, urlopen
    request = Request(url)
    if token:
        request.add_header("X-Quiet-Yeti-Key", token)
    try:
        with urlopen(request, timeout=timeout) as answer:
            return answer.status == 200
    except Exception:
        return False


def stop_tray(home: str | Path, timeout: float = 4.0) -> bool:
    """Ask the running tray to exit, so its folder can be removed."""
    import time

    from .settings import Settings

    home = Path(home)
    settings = Settings.load(home / "config.json")
    url = f"http://127.0.0.1:{settings.port}/shutdown"
    if not _ask_shutdown(url, settings.token, 1.0):
        return False                  # not running, or another port
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        time.sleep(0.15)
        if not _ask_shutdown(url, settings.token, 0.5):
            return True               # the listener is gone: it exited
    return False


def uninstall(home: str | Path | None = None, keep_files: bool = False,
              shortcut: bool = True) -> dict:
    """Remove startup, the Start menu link, the registry entries and the files."""
    require_windows()
    home = Path(home).expanduser().resolve() if home else (
        read_install_home() or paths.home_dir())
    removed_autostart = disable_autostart()
    removed_shortcut = remove_shortcut() if shortcut else False
    stopped = False if keep_files else stop_tray(home)
    delete_uninstall_entry()
    delete_install_home()

    deleted = False
    scheduled = False
    if not keep_files and home.exists():
        if running_from(home):
            scheduled = schedule_delete(home)
        else:
            shutil.rmtree(home, ignore_errors=True)
            deleted = not home.exists()
    return {"home": str(home), "autostart": removed_autostart,
            "shortcut": removed_shortcut, "deleted": deleted,
            "scheduled": scheduled, "stopped": stopped}


def running_from(home: str | Path) -> bool:
    """True if this process lives in the folder that is being removed."""
    home = Path(home).resolve()
    here = Path(sys.executable).resolve()
    if here.parent == home:
        return True
    try:
        return Path(__file__).resolve().is_relative_to(home)
    except AttributeError:                # Python 3.8
        return str(Path(__file__).resolve()).startswith(str(home))


def schedule_delete(home: str | Path) -> bool:
    """Delete a folder after this process exits (it holds its own exe open).

    A small batch file does the wait and the delete.  Passing the same command
    straight to cmd.exe breaks when the path has spaces and quotes.
    """
    if not is_windows():
        return False
    import tempfile

    home = Path(home)
    script = Path(tempfile.gettempdir()) / f"quiet_yeti_remove_{os.getpid()}.cmd"
    try:
        script.write_text(
            "@echo off\r\n"
            "ping -n 3 127.0.0.1 >nul\r\n"
            f'rmdir /s /q "{home}"\r\n'
            'del "%~f0"\r\n',
            encoding="utf-8", newline="")
        subprocess.Popen(["cmd.exe", "/c", str(script)], close_fds=True,
                         creationflags=(getattr(subprocess, "DETACHED_PROCESS", 0)
                                        | getattr(subprocess, "CREATE_NO_WINDOW", 0)),
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        return True
    except OSError:
        script.unlink(missing_ok=True)
        return False


# ----------------------------------------------------------------------
# one tray per user
# ----------------------------------------------------------------------
def acquire_instance(name: str | None = None):
    """Return a handle if this is the first tray, else None."""
    if not is_windows():
        return object()
    import ctypes
    kernel32 = ctypes.windll.kernel32
    mutex = f"Local\\{app_id()}-{name or 'tray'}"
    handle = kernel32.CreateMutexW(None, False, mutex)
    already = kernel32.GetLastError() == 183      # ERROR_ALREADY_EXISTS
    if already:
        kernel32.CloseHandle(handle)
        return None
    return handle
