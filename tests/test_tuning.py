"""数日分の記録からしきい値を決める仕組みのテスト(カメラなし)。

    python -m unittest discover -s tests -v
"""
import csv
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from posture import tuning  # noqa: E402
from posture.tuning import JudgeParams, Row  # noqa: E402


def rows_from(devs, start=1000.0, step=0.5):
    """(首のずれ, 胴体のずれ) の並びから、0.5 秒おきの記録を作る。None は人が見えない。"""
    out = []
    for i, d in enumerate(devs):
        t = start + i * step
        if d is None:
            out.append(Row(t, False, None, None))
        else:
            out.append(Row(t, True, d[0], d[1]))
    return out


PARAMS = JudgeParams(neck_margin=8, torso_margin=7, hysteresis=3, hold=3, cooldown=30, grace=2)


class ReplayTests(unittest.TestCase):
    def test_counts_alert_after_hold_and_respects_cooldown(self):
        # 10 秒良い姿勢 → 40 秒ずっと首が 10° 前 → 10 秒良い姿勢
        devs = [(0, 0)] * 20 + [(10, 0)] * 80 + [(0, 0)] * 20
        res = tuning.replay([rows_from(devs)], PARAMS)
        # 3 秒で 1 回目、その 30 秒後に 2 回目
        self.assertEqual(res.alerts, 2)
        self.assertAlmostEqual(res.present_seconds, 59.5, places=1)
        self.assertAlmostEqual(res.bad_seconds, 40.0, places=1)

    def test_short_slouch_does_not_alert(self):
        devs = [(0, 0)] * 10 + [(10, 0)] * 4 + [(0, 0)] * 10   # 2 秒だけ
        self.assertEqual(tuning.replay([rows_from(devs)], PARAMS).alerts, 0)

    def test_hysteresis_keeps_bad_until_well_below(self):
        # 9° で悪い → 6° に戻っても(8-3=5 より上なので)悪いのまま
        devs = [(9, 0)] * 2 + [(6, 0)] * 10
        res = tuning.replay([rows_from(devs)], PARAMS)
        self.assertEqual(res.alerts, 1)

    def test_torso_alone_can_alert_and_can_be_ignored(self):
        devs = [(0, 9)] * 10
        self.assertEqual(tuning.replay([rows_from(devs)], PARAMS).alerts, 1)
        no_torso = JudgeParams(8, 7, use_torso=False, hold=3)
        self.assertEqual(tuning.replay([rows_from(devs)], no_torso).alerts, 0)

    def test_gap_splits_segments(self):
        first = rows_from([(10, 0)] * 4, start=0)          # 2 秒悪い
        second = rows_from([(10, 0)] * 4, start=100)       # 起動し直して 2 秒悪い
        segs = tuning.split_segments(first + second)
        self.assertEqual(len(segs), 2)
        # つなげて 4 秒と数えないので鳴らない
        self.assertEqual(tuning.replay(segs, PARAMS).alerts, 0)

    def test_absent_rows_are_not_counted_as_time(self):
        devs = [(0, 0)] * 4 + [None] * 4 + [(0, 0)] * 4
        res = tuning.replay([rows_from(devs)], PARAMS)
        self.assertAlmostEqual(res.present_seconds, 3.5, places=1)


class SuggestTests(unittest.TestCase):
    def make_day(self):
        # 1 時間: ほとんど良い姿勢(ずれ 0〜4°)、ときどき 20 秒の猫背(ずれ 12°)を 10 回
        import random
        rnd = random.Random(1)
        devs = []
        for block in range(10):
            devs += [(rnd.uniform(0, 4), rnd.uniform(0, 3)) for _ in range(680)]
            devs += [(12 + rnd.uniform(-1, 1), 5) for _ in range(40)]
        return [rows_from(devs)]

    def test_picks_strictest_margin_under_target(self):
        segs = self.make_day()
        sug = tuning.suggest(segs, PARAMS, target_per_hour=12)
        self.assertIsNotNone(sug.best)
        self.assertLessEqual(sug.best.result.alerts_per_hour, 12)
        # 普段のぶれ(〜4°)より上、猫背(〜12°)より下に収まる
        self.assertGreater(sug.best.neck_margin, 3.9)
        self.assertLess(sug.best.neck_margin, 11.5)
        # 一段だけ厳しくすると目標を超える(=いちばん厳しいものを選んでいる)
        stricter = [c for c in sug.table if c.percentile < sug.best.percentile]
        for c in stricter:
            self.assertGreaterEqual(c.neck_margin, tuning.MIN_NECK_MARGIN)

    def test_respects_minimum_margins(self):
        devs = [(0.1, 0.1)] * 2000
        sug = tuning.suggest([rows_from(devs)], PARAMS, target_per_hour=100)
        self.assertEqual(sug.best.neck_margin, tuning.MIN_NECK_MARGIN)
        self.assertEqual(sug.best.torso_margin, tuning.MIN_TORSO_MARGIN)

    def test_no_suggestion_when_target_cannot_be_met(self):
        # どのしきい値でも、分布のいちばん上の 10 回(5 秒続く)は超えるので必ず 1 回は鳴る
        devs = [(i % 50, i % 40) for i in range(2000)] + [(100, 100)] * 10
        sug = tuning.suggest([rows_from(devs)], PARAMS, target_per_hour=0)
        self.assertIsNone(sug.best)
        self.assertTrue(sug.table)

    def test_no_torso_data_gives_neck_only(self):
        devs = [(i % 10, None) for i in range(2000)]
        sug = tuning.suggest([rows_from(devs)], PARAMS, target_per_hour=50)
        self.assertIsNone(sug.best.torso_margin)


class LogFileTests(unittest.TestCase):
    def write_csv(self, path, rows, with_ts=True):
        fields = ["time", "ts", "state", "neck_dev", "torso_dev"] if with_ts else \
            ["time", "state", "neck_dev", "torso_dev"]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: v for k, v in r.items() if k in fields})

    def test_reads_new_and_old_format(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rows = [{"time": "2026-12-20 10:00:00", "ts": "1766224800.50", "state": "good",
                     "neck_dev": "1.50", "torso_dev": ""},
                    {"time": "2026-12-20 10:00:01", "ts": "1766224801.00", "state": "no_person",
                     "neck_dev": "", "torso_dev": ""}]
            self.write_csv(d / "angles-20261220-100000.csv", rows)
            self.write_csv(d / "angles-20261219-100000.csv", rows, with_ts=False)
            files = tuning.find_logs([d])
            self.assertEqual(len(files), 2)
            new = tuning.read_log(d / "angles-20261220-100000.csv")
            self.assertEqual(new[0].t, 1766224800.5)
            self.assertTrue(new[0].present)
            self.assertIsNone(new[0].torso_dev)
            self.assertFalse(new[1].present)
            old = tuning.read_log(d / "angles-20261219-100000.csv")
            self.assertEqual(len(old), 2)                     # ts 列が無くても時刻から読める

    def test_find_logs_filters_by_age(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            old, new = d / "angles-1.csv", d / "angles-2.csv"
            old.write_text("time\n")
            new.write_text("time\n")
            past = time.time() - 10 * 86400
            os.utime(old, (past, past))
            self.assertEqual(tuning.find_logs([d], since=time.time() - 86400), [new])

    def test_prune_by_days_size_and_count(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            now = time.time()
            for i in range(6):
                f = d / f"angles-2026121{i}-000000.csv"
                f.write_bytes(b"x" * 1024 * 400)              # 0.4 MB
                t = now - (6 - i) * 86400
                os.utime(f, (t, t))
            removed = tuning.prune_logs(d, keep_days=4.5, now=now)
            self.assertEqual(len(removed), 2)                 # 5 日前と 6 日前
            removed = tuning.prune_logs(d, max_total_mb=1.0, now=now)
            self.assertEqual(len(removed), 2)                 # 1.6 MB → 0.8 MB まで古い順に
            removed = tuning.prune_logs(d, keep_files=2, reserve=1, now=now)
            self.assertEqual(len(removed), 1)                 # 新しく作る 1 つを含めて 2 つ
            left = sorted(p.name for p in d.glob("angles-*.csv"))
            self.assertEqual(left, ["angles-20261215-000000.csv"])

    def test_zero_means_no_limit(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for i in range(3):
                (d / f"angles-{i}.csv").write_text("x")
            self.assertEqual(tuning.prune_logs(d), [])

    def test_daily_breakdown_splits_at_midnight(self):
        from datetime import datetime
        start = datetime(2026, 12, 20, 23, 59, 50).timestamp()
        segs = [rows_from([(0, 0)] * 40, start=start)]   # 20 秒で日付をまたぐ
        days = tuning.daily_breakdown(segs, PARAMS)
        self.assertEqual([d for d, _ in days], ["2026-12-20", "2026-12-21"])


EXAMPLE = """[camera]
index = 0

[judge]
neck_margin_deg = 8.0   # 首のしきい値
torso_margin_deg = 7.0  # 胴体のしきい値
hold_seconds = 3.0

[log]
enabled = true
"""


class ConfigUpdateTests(unittest.TestCase):
    def test_replaces_only_judge_values_and_keeps_comments(self):
        out = tuning.update_judge_values(EXAMPLE, {"neck_margin_deg": 9.5, "torso_margin_deg": 6.0})
        self.assertIn("neck_margin_deg = 9.5   # 首のしきい値", out)
        self.assertIn("torso_margin_deg = 6.0  # 胴体のしきい値", out)
        cfg = tomllib.loads(out)
        self.assertEqual(cfg["judge"]["hold_seconds"], 3.0)
        self.assertEqual(cfg["log"]["enabled"], True)
        self.assertEqual(out.count("\n"), EXAMPLE.count("\n"))

    def test_adds_missing_keys_inside_judge(self):
        text = "[judge]\nhold_seconds = 3.0\n\n[log]\nenabled = true\n"
        out = tuning.update_judge_values(text, {"neck_margin_deg": 9.0})
        cfg = tomllib.loads(out)
        self.assertEqual(cfg["judge"]["neck_margin_deg"], 9.0)
        self.assertNotIn("neck_margin_deg", cfg["log"])

    def test_creates_judge_section_when_missing(self):
        out = tuning.update_judge_values("[log]\nenabled = true", {"neck_margin_deg": 9.0})
        self.assertEqual(tomllib.loads(out)["judge"]["neck_margin_deg"], 9.0)

    def test_does_not_touch_same_key_in_other_section(self):
        text = "[other]\nneck_margin_deg = 1.0\n[judge]\nneck_margin_deg = 8.0\n"
        cfg = tomllib.loads(tuning.update_judge_values(text, {"neck_margin_deg": 10.0}))
        self.assertEqual(cfg["other"]["neck_margin_deg"], 1.0)
        self.assertEqual(cfg["judge"]["neck_margin_deg"], 10.0)

    def test_apply_keeps_backup(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.toml"
            path.write_text(EXAMPLE)
            backup = tuning.apply_to_config(path, {"neck_margin_deg": 10.0})
            self.assertEqual(backup.read_text(), EXAMPLE)
            self.assertEqual(tomllib.loads(path.read_text())["judge"]["neck_margin_deg"], 10.0)

    def test_example_config_round_trips(self):
        root = Path(__file__).resolve().parent.parent
        text = (root / "config.example.toml").read_text()
        cfg = tomllib.loads(tuning.update_judge_values(text, {"neck_margin_deg": 9.5}))
        self.assertEqual(cfg["judge"]["neck_margin_deg"], 9.5)
        self.assertEqual(cfg["judge"]["torso_margin_deg"], tomllib.loads(text)["judge"]["torso_margin_deg"])


if __name__ == "__main__":
    unittest.main()
