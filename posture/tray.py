"""画面上部のトレイアイコン(Ubuntu の AppIndicator)。

見張り(python main.py run)が自動で起動します。単体では
    /usr/bin/python3 -m posture.tray
で動きます(アプリのフォルダで実行)。

仮想環境の Python ではなく、Ubuntu 標準の python3 で動かします。トレイに必要な
GTK と AppIndicator の Python 用部品(python3-gi など)は apt で入るもので、
pip で仮想環境に入れようとするとビルドが必要になり手間が大きいためです。
このファイルは標準ライブラリと GTK だけを使い、OpenCV や MediaPipe は読み込みません。
"""
from __future__ import annotations

import os
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from posture.control import (ICON_DIR, PID_PATH, describe, monitor_gone,  # noqa: E402
                             read_status, send_command)
from posture.session import PidFile, notify  # noqa: E402

APT_HINT = ("sudo apt install python3-gi gir1.2-gtk-3.0 gir1.2-ayatanaappindicator3-0.1 "
            "を実行すると表示できるようになります。見張りはそのまま続きます")


def load_gtk():
    """GTK と AppIndicator を読み込む。無ければ理由の文を返す。"""
    try:
        import gi
    except ImportError:
        return None, None, None, "python3-gi(GTK を Python から使う部品)が見つかりません"
    try:
        gi.require_version("Gtk", "3.0")
        from gi.repository import GLib, Gtk
    except (ValueError, ImportError):
        return None, None, None, "GTK 3 の部品(gir1.2-gtk-3.0)が見つかりません"
    # Ubuntu 22.04 以降は Ayatana 版、それより古いものは元の AppIndicator3
    for name in ("AyatanaAppIndicator3", "AppIndicator3"):
        try:
            gi.require_version(name, "0.1")
            module = __import__("gi.repository", fromlist=[name])
            return Gtk, GLib, getattr(module, name), None
        except (ValueError, ImportError, AttributeError):
            continue
    return None, None, None, "AppIndicator の部品(gir1.2-ayatanaappindicator3-0.1)が見つかりません"


class Tray:
    def __init__(self, Gtk, GLib, AppIndicator):
        self.Gtk, self.GLib = Gtk, GLib
        self.started = time.time()
        self.status = None
        ind = AppIndicator.Indicator.new(
            "posture-camera", "posture-idle", AppIndicator.IndicatorCategory.APPLICATION_STATUS)
        ind.set_icon_theme_path(str(ICON_DIR))  # 同梱の色付きアイコンを名前で使えるようにする
        ind.set_status(AppIndicator.IndicatorStatus.ACTIVE)
        ind.set_title("姿勢チェック")
        self.indicator = ind

        menu = Gtk.Menu()
        self.state_item = Gtk.MenuItem(label="起動中")
        self.state_item.set_sensitive(False)  # 状態の表示だけ(押せない)
        self.pause_item = Gtk.MenuItem(label="一時停止")
        self.pause_item.connect("activate", self.on_pause)
        self.preview_item = Gtk.MenuItem(label="映像を表示")
        self.preview_item.connect("activate", self.on_preview)
        calib_item = Gtk.MenuItem(label="基準姿勢を記録し直す")
        calib_item.connect("activate", lambda *_: send_command("calibrate"))
        stop_item = Gtk.MenuItem(label="姿勢チェックを停止")
        stop_item.connect("activate", self.on_stop)
        for item in (self.state_item, Gtk.SeparatorMenuItem(), self.pause_item, self.preview_item,
                     calib_item, Gtk.SeparatorMenuItem(), stop_item):
            menu.append(item)
        menu.show_all()
        ind.set_menu(menu)

        GLib.timeout_add_seconds(1, self.refresh)
        # 停止の合図(SIGTERM)や Ctrl+C で、GTK のループをきれいに終える
        for sig in (signal.SIGTERM, signal.SIGINT):
            GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, sig, self.quit)
        self.refresh()

    def refresh(self) -> bool:
        self.status = read_status()
        now = time.time()
        # 起動直後は状態ファイルがまだ無いことがあるので、少し待ってから判断する
        if now - self.started > 10 and monitor_gone(self.status, now):
            return self.quit()
        icon, text = describe(self.status)
        self.indicator.set_icon_full(icon, text)
        self.state_item.set_label(text)
        paused = bool(self.status and self.status.get("state") == "paused")
        self.pause_item.set_label("再開" if paused else "一時停止")
        preview = bool(self.status and self.status.get("preview"))
        self.preview_item.set_label("映像を閉じる" if preview else "映像を表示")
        return True  # True を返すと 1 秒後にまた呼ばれる

    def on_pause(self, *_):
        paused = bool(self.status and self.status.get("state") == "paused")
        send_command("resume" if paused else "pause")

    def on_preview(self, *_):
        preview = bool(self.status and self.status.get("preview"))
        send_command("preview-off" if preview else "preview-on")

    def on_stop(self, *_):
        pid = PidFile(PID_PATH).running_pid()
        if pid is not None:
            os.kill(pid, signal.SIGTERM)  # 見張りが止まると、次の refresh でトレイも終わる

    def quit(self, *_) -> bool:
        self.Gtk.main_quit()
        return False


def main() -> int:
    Gtk, GLib, AppIndicator, problem = load_gtk()
    if problem:
        notify("トレイアイコンを出せませんでした", f"{problem}。{APT_HINT}")
        return 2
    Tray(Gtk, GLib, AppIndicator)
    Gtk.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
