"""カメラなしで判定ロジックを確かめるテスト。作った座標を使います。

    python -m unittest discover -s tests -v
"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from posture.geometry import (  # noqa: E402
    LEFT_EAR, LEFT_HIP, LEFT_SHOULDER, NOSE, RIGHT_EAR, RIGHT_HIP, RIGHT_SHOULDER,
    AngleSmoother, Baseline, Point, PostureMonitor, calibration_quality, compute_angles, judge,
    make_baseline, summarize)

W, H = 640, 480


def side_view(neck_deg, torso_deg, facing=1, side="left", hip_visible=True):
    """指定した角度で座っている人の横向きランドマークを作る(画素で組み立ててから 0〜1 に直す)。"""
    lms = [Point(0.5, 0.5, 0.0) for _ in range(33)]
    hip = (320.0, 400.0)
    torso_len, neck_len = 180.0, 70.0
    t = math.radians(torso_deg)
    shoulder = (hip[0] + facing * torso_len * math.sin(t), hip[1] - torso_len * math.cos(t))
    n = math.radians(neck_deg)
    ear = (shoulder[0] + facing * neck_len * math.sin(n), shoulder[1] - neck_len * math.cos(n))
    nose = (ear[0] + facing * 25, ear[1] + 5)

    def p(xy, vis=0.95):
        return Point(xy[0] / W, xy[1] / H, vis)

    ear_i, sh_i, hip_i = ((LEFT_EAR, LEFT_SHOULDER, LEFT_HIP) if side == "left"
                          else (RIGHT_EAR, RIGHT_SHOULDER, RIGHT_HIP))
    lms[ear_i] = p(ear)
    lms[sh_i] = p(shoulder)
    lms[hip_i] = p(hip, 0.9 if hip_visible else 0.1)
    lms[NOSE] = p(nose)
    return lms


class AngleTests(unittest.TestCase):
    def test_upright_is_near_zero(self):
        a = compute_angles(side_view(0, 0), W, H)
        self.assertAlmostEqual(a.neck_deg, 0, places=3)
        self.assertAlmostEqual(a.torso_deg, 0, places=3)

    def test_forward_lean_is_positive_for_both_facings(self):
        for facing in (1, -1):
            a = compute_angles(side_view(30, 15, facing=facing), W, H)
            self.assertEqual(a.facing, facing)
            self.assertAlmostEqual(a.neck_deg, 30, places=3)
            self.assertAlmostEqual(a.torso_deg, 15, places=3)

    def test_leaning_back_is_negative(self):
        a = compute_angles(side_view(5, -10), W, H)
        self.assertAlmostEqual(a.torso_deg, -10, places=3)

    def test_aspect_ratio_is_handled(self):
        # 横長の画像でも、画素で 45° なら 45° と出ること
        a = compute_angles(side_view(45, 0), W, H)
        self.assertAlmostEqual(a.neck_deg, 45, places=3)

    def test_picks_visible_side(self):
        a = compute_angles(side_view(10, 5, side="right"), W, H)
        self.assertEqual(a.side, "right")

    def test_hidden_hip_gives_no_torso(self):
        a = compute_angles(side_view(10, 5, hip_visible=False), W, H)
        self.assertIsNone(a.torso_deg)
        self.assertAlmostEqual(a.neck_deg, 10, places=3)

    def test_no_person(self):
        lms = [Point(0.5, 0.5, 0.0) for _ in range(33)]
        self.assertIsNone(compute_angles(lms, W, H))


class JudgeTests(unittest.TestCase):
    base = Baseline(neck_deg=10, torso_deg=2)

    def judge(self, neck, torso, use_torso=True):
        return judge(compute_angles(side_view(neck, torso), W, H), self.base, 12, 10, use_torso)

    def test_good_posture(self):
        self.assertFalse(self.judge(15, 5).is_bad)

    def test_head_forward(self):
        j = self.judge(30, 4)
        self.assertTrue(j.is_bad)
        self.assertEqual(j.reasons, ("neck",))

    def test_torso_forward(self):
        j = self.judge(12, 20)
        self.assertEqual(j.reasons, ("torso",))

    def test_torso_ignored_when_disabled(self):
        self.assertFalse(self.judge(12, 20, use_torso=False).is_bad)

    def test_leaning_back_is_not_bad(self):
        self.assertFalse(self.judge(-10, -20).is_bad)


class HysteresisTests(unittest.TestCase):
    base = Baseline(neck_deg=10, torso_deg=2)

    def j(self, neck, was_bad):
        a = compute_angles(side_view(neck, 2), W, H)
        return judge(a, self.base, 12, 10, True, was_bad=was_bad, hysteresis=3)

    def test_stays_bad_until_clearly_better(self):
        # しきい値は 10+12=22°。悪い状態からは 19° を下回るまで悪いまま
        self.assertFalse(self.j(21, was_bad=False).is_bad)
        self.assertTrue(self.j(21, was_bad=True).is_bad)
        self.assertFalse(self.j(18, was_bad=True).is_bad)


class CalibrationQualityTests(unittest.TestCase):
    def test_stable_recording_is_ok(self):
        samples = [compute_angles(side_view(10 + d, 3), W, H) for d in (0, 0.5, -0.5, 1, -1, 0)]
        q = calibration_quality(samples, attempts=6)
        self.assertTrue(q.ok)
        self.assertEqual(q.detection_rate, 1.0)

    def test_low_detection_and_wobble_are_reported(self):
        samples = [compute_angles(side_view(n, 3), W, H) for n in (0, 5, 15, 25)]
        q = calibration_quality(samples, attempts=10)
        self.assertFalse(q.ok)
        self.assertEqual(len(q.problems), 2)

    def test_summarize(self):
        st = summarize(list(range(101)))
        self.assertEqual((st["p50"], st["p90"], st["max"]), (50, 90, 100))


class LogRotationTests(unittest.TestCase):
    def test_keeps_only_latest_files(self):
        import tempfile
        from posture.app import Config, new_log_file
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for i in range(12):
                (d / f"angles-20261220-0000{i:02d}.csv").write_text("x")
            new = new_log_file(Config({"log": {"dir": str(d), "keep_files": 10}}))
            new.write_text("x")
            files = sorted(d.glob("angles-*.csv"))
            self.assertEqual(len(files), 10)
            self.assertIn(new, files)
            self.assertNotIn(d / "angles-20261220-000000.csv", files)


class MonitorTests(unittest.TestCase):
    def test_alert_after_hold_then_cooldown(self):
        m = PostureMonitor(hold_seconds=5, cooldown_seconds=30)
        fired = [t for t in range(0, 70) if m.update(float(t), True)]
        self.assertEqual(fired, [5, 35, 65])

    def test_good_posture_resets_hold(self):
        m = PostureMonitor(hold_seconds=5, cooldown_seconds=30)
        for t in range(0, 4):
            self.assertFalse(m.update(float(t), True))
        m.update(4.0, False)
        fired = [t for t in range(5, 15) if m.update(float(t), True)]
        self.assertEqual(fired, [10])

    def test_short_dropout_keeps_hold_long_absence_resets(self):
        m = PostureMonitor(hold_seconds=5, cooldown_seconds=30, missing_grace_seconds=2)
        m.update(0.0, True)
        m.update(1.0, None)            # 1 秒だけ見失う
        self.assertTrue(m.update(5.0, True))
        m2 = PostureMonitor(hold_seconds=5, cooldown_seconds=30, missing_grace_seconds=2)
        m2.update(0.0, True)
        m2.update(4.0, None)           # 4 秒いなかった
        self.assertFalse(m2.update(5.0, True))


class SmoothingAndBaselineTests(unittest.TestCase):
    def test_single_spike_is_ignored(self):
        s = AngleSmoother(3)
        s.add(compute_angles(side_view(10, 0), W, H))
        s.add(compute_angles(side_view(10, 0), W, H))
        a = s.add(compute_angles(side_view(60, 0), W, H))
        self.assertAlmostEqual(a.neck_deg, 10, places=3)

    def test_baseline_median(self):
        samples = [compute_angles(side_view(n, 3), W, H) for n in (8, 10, 12, 40)]
        b = make_baseline(samples)
        self.assertAlmostEqual(b.neck_deg, 11, places=3)
        self.assertAlmostEqual(b.torso_deg, 3, places=3)

    def test_baseline_without_hip(self):
        samples = [compute_angles(side_view(10, 3, hip_visible=False), W, H) for _ in range(3)]
        self.assertIsNone(make_baseline(samples).torso_deg)


if __name__ == "__main__":
    unittest.main()
