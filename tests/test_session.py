"""離席・画面ロック・停止の仕組みのテスト(カメラなし)。

    python -m unittest discover -s tests -v
"""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from posture.session import AwayTracker, PidFile, ScreenLockWatcher, stop_running  # noqa: E402


class AwayTrackerTests(unittest.TestCase):
    def test_slows_down_after_absence_and_recovers(self):
        a = AwayTracker(after_seconds=180, normal_interval=0.5, away_interval=5)
        self.assertIsNone(a.update(0, True))
        self.assertIsNone(a.update(100, False))
        self.assertEqual(a.interval, 0.5)
        self.assertEqual(a.update(180, False), "away")
        self.assertEqual(a.interval, 5)
        self.assertIsNone(a.update(200, False))       # 2 回目は知らせない
        self.assertEqual(a.update(210, True), "back")
        self.assertEqual(a.interval, 0.5)

    def test_short_absence_is_not_away(self):
        a = AwayTracker(180, 0.5, 5)
        a.update(0, True)
        a.update(60, False)
        self.assertIsNone(a.update(120, True))
        self.assertFalse(a.away)

    def test_counts_from_start_if_never_seen(self):
        a = AwayTracker(180, 0.5, 5)
        a.update(10, False)
        self.assertEqual(a.update(190, False), "away")


class ScreenLockTests(unittest.TestCase):
    def test_reads_gnome_answer_and_caches(self):
        answers = ["(true,)\n", "(false,)\n"]
        calls = []

        def runner(cmd):
            calls.append(cmd)
            return answers[len(calls) - 1]

        w = ScreenLockWatcher(True, check_seconds=3, runner=runner)
        self.assertTrue(w.is_locked(0))
        self.assertTrue(w.is_locked(1))     # 3 秒以内は前回の結果を使う
        self.assertFalse(w.is_locked(4))
        self.assertEqual(len(calls), 2)

    def test_disables_itself_when_unavailable(self):
        w = ScreenLockWatcher(True, check_seconds=0, runner=lambda cmd: None)
        for t in range(3):
            self.assertFalse(w.is_locked(t))
        self.assertFalse(w.enabled)

    def test_can_be_turned_off(self):
        w = ScreenLockWatcher(False, runner=lambda cmd: "(true,)")
        self.assertFalse(w.is_locked(0))


class PidFileTests(unittest.TestCase):
    def test_acquire_release_and_stop(self):
        with tempfile.TemporaryDirectory() as d:
            pid_path = Path(d) / "posture.pid"
            # 動作中のアプリの代わりに、名前に main.py を含むプロセスを起動する
            script = Path(d) / "main.py"
            script.write_text("import time\nwhile True: time.sleep(0.1)\n")
            proc = subprocess.Popen([sys.executable, str(script)])
            try:
                time.sleep(0.3)
                pid_path.write_text(str(proc.pid))
                self.assertEqual(PidFile(pid_path).running_pid(), proc.pid)
                self.assertFalse(PidFile(pid_path).acquire())   # 二重起動しない
                self.assertTrue(stop_running(PidFile(pid_path), wait_seconds=3))
                proc.wait(timeout=3)
            finally:
                if proc.poll() is None:
                    proc.kill()
            self.assertIsNone(PidFile(pid_path).running_pid())
            self.assertFalse(stop_running(PidFile(pid_path)))   # 動いていなければ何もしない
            pf = PidFile(pid_path)
            self.assertTrue(pf.acquire())                       # 古いファイルは上書きして使える
            self.assertEqual(pid_path.read_text(), str(os.getpid()))
            pf.release()
            self.assertFalse(pid_path.exists())


class ConfigFallbackTests(unittest.TestCase):
    def test_creates_config_from_example_and_falls_back(self):
        from posture import app
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            saved = app.CONFIG_PATH, app.EXAMPLE_CONFIG_PATH
            app.CONFIG_PATH, app.EXAMPLE_CONFIG_PATH = d / "config.toml", d / "config.example.toml"
            try:
                app.EXAMPLE_CONFIG_PATH.write_text("[judge]\nhold_seconds = 3.0\n")
                cfg = app.load_config(None)                 # 見本からコピーして作る
                self.assertTrue(app.CONFIG_PATH.exists())
                self.assertEqual(cfg.get("judge", "hold_seconds"), 3.0)
                app.CONFIG_PATH.write_text("[judge]\nhold_seconds = 8.0\n")
                app.EXAMPLE_CONFIG_PATH.write_text("[judge]\nhold_seconds = 1.0\n")
                self.assertEqual(app.load_config(None).get("judge", "hold_seconds"), 8.0)  # 自分の設定が優先
                app.CONFIG_PATH.unlink()
                app.EXAMPLE_CONFIG_PATH.unlink()
                cfg = app.load_config(None)                 # どちらも無ければ初期値
                self.assertEqual(cfg.get("judge", "hold_seconds", 5.0), 5.0)
                app.CONFIG_PATH.write_text("[judge\n")
                with self.assertRaises(SystemExit):          # 書き間違いは分かる文で止まる
                    app.load_config(None)
            finally:
                app.CONFIG_PATH, app.EXAMPLE_CONFIG_PATH = saved


if __name__ == "__main__":
    unittest.main()
