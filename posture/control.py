"""見張り中のアプリと、トレイアイコンやコマンドのやりとり。

見張り(run)とトレイアイコンは別のプロセスで動きます。トレイは GTK を使うので、
カメラのループと同じプロセスにすると、どちらかが止まったときにもう一方も固まるためです。
2 つは次の 2 つのファイルだけでやりとりします(どちらもアプリのフォルダの中)。

- status.json: 見張りの今の状態。見張り側が書き、トレイが 1 秒ごとに読む
- control/: トレイやコマンドからの指示。1 つの指示 = 1 つの小さなファイルで、見張り側が読んだら消す

このモジュールは標準ライブラリだけを使います。トレイは仮想環境ではなく
Ubuntu 標準の python3(GTK が入っている)で動かすので、OpenCV などを読み込まないためです。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
PID_PATH = ROOT / "posture.pid"
STATUS_PATH = ROOT / "status.json"
CONTROL_DIR = ROOT / "control"
ICON_DIR = Path(__file__).resolve().parent / "icons"

# 受け付ける指示。これ以外の名前のファイルは無視して消す
COMMANDS = ("pause", "resume", "preview-on", "preview-off", "calibrate")


def send_command(name: str, control_dir: Path = CONTROL_DIR) -> Path:
    """指示を 1 つ置く。見張り側はおよそ 1 秒以内に読み取る。"""
    if name not in COMMANDS:
        raise ValueError(f"知らない指示です: {name}")
    control_dir.mkdir(parents=True, exist_ok=True)
    # 時刻を名前の先頭に付け、置いた順に処理されるようにする
    path = control_dir / f"{time.time_ns():020d}-{name}"
    tmp = path.with_name("." + path.name)
    tmp.write_text(name)
    os.replace(tmp, path)  # 書きかけのファイルを読まれないよう、書き終えてから名前を付ける
    return path


def take_commands(control_dir: Path = CONTROL_DIR) -> list[str]:
    """置かれた指示を古い順に返し、ファイルは消す。"""
    try:
        files = sorted(p for p in control_dir.iterdir() if not p.name.startswith("."))
    except OSError:
        return []
    names = []
    for p in files:
        name = p.name.split("-", 1)[-1]
        try:
            p.unlink()
        except OSError:
            continue
        if name in COMMANDS:
            names.append(name)
    return names


def clear_commands(control_dir: Path = CONTROL_DIR) -> None:
    """起動時に、前回の残りの指示を捨てる(止まっている間に押されたものを後から実行しないため)。"""
    take_commands(control_dir)


def write_status(data: dict, path: Path = STATUS_PATH) -> None:
    """今の状態を書く。途中まで書いたファイルを読まれないよう、別名で書いてから置き換える。"""
    data = dict(data, pid=os.getpid(), updated=time.time())
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    os.replace(tmp, path)


def read_status(path: Path = STATUS_PATH) -> Optional[dict]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def remove_status(path: Path = STATUS_PATH) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def monitor_gone(status: Optional[dict], now: float, stale_seconds: float = 15.0,
                 alive=pid_alive) -> bool:
    """見張りが終わっているか(トレイが自分も終わるかの判断に使う)。

    状態ファイルが無い・書いたプロセスがもういない・長いあいだ更新されていない、のどれかなら終わったとみなす。
    """
    if not status:
        return True
    pid = status.get("pid")
    if not isinstance(pid, int) or not alive(pid):
        return True
    return now - float(status.get("updated", 0)) > stale_seconds


# 状態ごとの、トレイのアイコンと説明
STATES = {
    "starting": ("posture-idle", "起動中"),
    "good": ("posture-good", "見張り中(良い姿勢)"),
    "bad": ("posture-bad", "姿勢が崩れています"),
    "no_person": ("posture-idle", "人が見えません"),
    "away": ("posture-idle", "離席中(確認をゆっくりにしています)"),
    "paused": ("posture-paused", "一時停止中(カメラは止まっています)"),
    "locked": ("posture-paused", "画面ロック中(カメラは止まっています)"),
    "calibrating": ("posture-calib", "基準姿勢を記録中"),
}


def describe(status: Optional[dict]) -> tuple[str, str]:
    """状態ファイルの中身から、(アイコン名, 説明文) を決める。"""
    if not status:
        return STATES["starting"]
    icon, text = STATES.get(str(status.get("state")), STATES["starting"])
    if status.get("state") == "bad" and status.get("bad_seconds"):
        text += f"({status['bad_seconds']:.0f} 秒)"
    return icon, text
