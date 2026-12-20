"""席を外したとき・止めたいときの扱い。

- AwayTracker: 人がしばらく見えなければ「離席中」とみなし、確認の間隔をのばす
- ScreenLockWatcher: GNOME の画面ロック中かどうかを調べる(ロック中はカメラごと止める)
- PidFile / stop_running: 端末を使わずに、動いているアプリを止めるための仕組み
- notify: デスクトップ通知(端末なしで起動したときに状態を知らせるため)
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional


class AwayTracker:
    """人が見えない時間が after_seconds 続いたら離席中とし、確認を away_interval 秒おきにする。"""

    def __init__(self, after_seconds: float, normal_interval: float, away_interval: float):
        self.after = after_seconds
        self.normal_interval = normal_interval
        self.away_interval = away_interval
        self.away = False
        self._last_seen: Optional[float] = None
        self._started: Optional[float] = None

    @property
    def interval(self) -> float:
        return self.away_interval if self.away else self.normal_interval

    def update(self, now: float, seen: bool) -> Optional[str]:
        """状態が変わったときだけ "away"(離席になった)/"back"(戻った)を返す。"""
        if self._started is None:
            self._started = now
        if seen:
            self._last_seen = now
            if self.away:
                self.away = False
                return "back"
            return None
        since = self._last_seen if self._last_seen is not None else self._started
        if not self.away and self.after > 0 and now - since >= self.after:
            self.away = True
            return "away"
        return None

    def reset(self, now: float) -> None:
        """画面ロックから戻ったときなど、見えない時間の数え直し。"""
        self.away = False
        self._last_seen = None
        self._started = now


GNOME_LOCK_QUERY = ["gdbus", "call", "--session", "--dest", "org.gnome.ScreenSaver",
                    "--object-path", "/org/gnome/ScreenSaver",
                    "--method", "org.gnome.ScreenSaver.GetActive"]


def _run_query(cmd: list[str]) -> Optional[str]:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


class ScreenLockWatcher:
    """画面ロック中かを数秒おきに調べる。GNOME 以外などで調べられなければ自動で無効になる。"""

    def __init__(self, enabled: bool = True, check_seconds: float = 3.0,
                 runner: Callable[[list[str]], Optional[str]] = _run_query):
        self.enabled = enabled and (runner is not _run_query or shutil.which("gdbus") is not None)
        self.check_seconds = check_seconds
        self._runner = runner
        self._last_check = float("-inf")
        self._locked = False
        self._failures = 0

    def is_locked(self, now: float) -> bool:
        if not self.enabled:
            return False
        if now - self._last_check < self.check_seconds:
            return self._locked
        self._last_check = now
        out = self._runner(GNOME_LOCK_QUERY)
        if out is None:
            self._failures += 1
            if self._failures >= 3:
                self.enabled = False  # 調べられない環境なので、以後はロックを見ない
            self._locked = False
            return False
        self._failures = 0
        self._locked = "true" in out.lower()
        return self._locked


def notify(title: str, body: str = "") -> None:
    """デスクトップ通知を出す(notify-send が無ければ端末に表示するだけ)。"""
    print(f"{title} {body}".strip())
    if shutil.which("notify-send"):
        try:
            subprocess.Popen(["notify-send", "-a", "姿勢チェック", title, body],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass


def _alive(pid: int) -> bool:
    """その番号のプロセスが、このアプリとして動いているか。"""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return True
    return b"main.py" in cmdline  # 番号が別のプログラムに再利用されていたら無関係とみなす


class PidFile:
    """動作中のプロセス番号をファイルに書き、二重起動を防ぎ、停止コマンドから見つけられるようにする。"""

    def __init__(self, path: Path):
        self.path = path

    def running_pid(self) -> Optional[int]:
        try:
            pid = int(self.path.read_text().strip())
        except (OSError, ValueError):
            return None
        return pid if pid != os.getpid() and _alive(pid) else None

    def acquire(self) -> bool:
        if self.running_pid() is not None:
            return False
        self.path.write_text(str(os.getpid()))
        return True

    def release(self) -> None:
        try:
            if self.path.read_text().strip() == str(os.getpid()):
                self.path.unlink()
        except OSError:
            pass


def stop_running(pid_file: PidFile, wait_seconds: float = 5.0) -> bool:
    """動いているアプリに終了の合図(SIGTERM)を送り、止まるまで少し待つ。止めたら True。"""
    pid = pid_file.running_pid()
    if pid is None:
        return False
    os.kill(pid, signal.SIGTERM)
    end = time.monotonic() + wait_seconds
    while time.monotonic() < end and _alive(pid):
        time.sleep(0.1)
    return True
