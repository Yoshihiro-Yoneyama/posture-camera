"""見張りとトレイのやりとり(指示ファイル・状態ファイル)のテスト。GTK もカメラも使いません。

    python -m unittest discover -s tests -v
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from posture import control  # noqa: E402


class CommandTests(unittest.TestCase):
    def test_commands_come_back_in_order_and_are_removed(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            control.send_command("pause", d)
            control.send_command("preview-on", d)
            control.send_command("resume", d)
            self.assertEqual(control.take_commands(d), ["pause", "preview-on", "resume"])
            self.assertEqual(control.take_commands(d), [])     # 1 回読んだら消える

    def test_unknown_commands_are_refused_and_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            with self.assertRaises(ValueError):
                control.send_command("rm -rf", d)
            (d / "00000000000000000001-shutdown").write_text("x")   # 知らない名前のファイル
            (d / ".00000000000000000002-pause").write_text("x")     # 書きかけ(先頭が .)
            self.assertEqual(control.take_commands(d), [])
            self.assertFalse((d / "00000000000000000001-shutdown").exists())
            self.assertTrue((d / ".00000000000000000002-pause").exists())

    def test_missing_directory_is_fine(self):
        self.assertEqual(control.take_commands(Path("/nonexistent/control")), [])

    def test_clear_drops_old_commands(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            control.send_command("calibrate", d)
            control.clear_commands(d)
            self.assertEqual(control.take_commands(d), [])


class StatusTests(unittest.TestCase):
    def test_write_read_remove(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "status.json"
            control.write_status({"state": "good", "preview": False}, path)
            st = control.read_status(path)
            self.assertEqual(st["state"], "good")
            self.assertEqual(st["pid"], os.getpid())
            self.assertIn("updated", st)
            control.remove_status(path)
            self.assertIsNone(control.read_status(path))
            control.remove_status(path)                        # 無くてもエラーにならない

    def test_broken_file_reads_as_none(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "status.json"
            path.write_text("{broken")
            self.assertIsNone(control.read_status(path))

    def test_monitor_gone(self):
        alive = lambda pid: pid == 123  # noqa: E731
        st = {"pid": 123, "updated": 100.0}
        self.assertFalse(control.monitor_gone(st, 105, alive=alive))
        self.assertTrue(control.monitor_gone(st, 200, alive=alive))          # 長く更新されていない
        self.assertTrue(control.monitor_gone({"pid": 9, "updated": 100.0}, 101, alive=alive))
        self.assertTrue(control.monitor_gone(None, 0, alive=alive))
        self.assertTrue(control.monitor_gone({"updated": 100.0}, 101, alive=alive))

    def test_describe(self):
        self.assertEqual(control.describe(None)[0], "posture-idle")
        self.assertEqual(control.describe({"state": "good"})[0], "posture-good")
        icon, text = control.describe({"state": "bad", "bad_seconds": 4.2})
        self.assertEqual(icon, "posture-bad")
        self.assertIn("4 秒", text)
        self.assertEqual(control.describe({"state": "paused"})[0], "posture-paused")
        self.assertEqual(control.describe({"state": "???"})[0], "posture-idle")

    def test_every_state_has_an_icon_file(self):
        for icon, _ in control.STATES.values():
            self.assertTrue((control.ICON_DIR / f"{icon}.png").exists(), icon)

    def test_status_is_plain_json(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "status.json"
            control.write_status({"state": "calibrating"}, path)
            json.loads(path.read_text())


class TrayImportTests(unittest.TestCase):
    def test_tray_module_needs_no_opencv(self):
        """トレイは仮想環境の外の python3 で動くので、OpenCV などを読み込んではいけない。"""
        import subprocess
        code = ("import sys; sys.modules['cv2'] = None; sys.modules['mediapipe'] = None; "
                "sys.modules['numpy'] = None; import posture.tray")
        root = Path(__file__).resolve().parent.parent
        out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)


if __name__ == "__main__":
    unittest.main()
