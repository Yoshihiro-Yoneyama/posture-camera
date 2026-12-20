"""アプリ本体: カメラから画像を取り、姿勢を判定し、悪い姿勢が続いたら音を鳴らす。

映像はこの PC の中だけで処理し、どこにも送りません(保存もしません)。
"""
from __future__ import annotations

import csv
import json
import shutil
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:
    import tomllib  # Python 3.11 以降
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import cv2

from .alert import SoundAlert
from .detector import PoseDetector, ensure_model
from .session import AwayTracker, PidFile, ScreenLockWatcher, notify, stop_running
from .geometry import (SIDES, AngleSmoother, Baseline, Judgement, Point, PostureAngles,
                       PostureMonitor, calibration_quality, compute_angles, judge,
                       make_baseline, summarize)

ROOT = Path(__file__).resolve().parent.parent
PID_PATH = ROOT / "posture.pid"


@dataclass
class Config:
    raw: dict

    def get(self, section: str, key: str, default=None):
        # 古い config.toml に無い項目は default を使うので、設定ファイルを作り直さなくても動く
        return self.raw.get(section, {}).get(key, default)

    def path(self, section: str, key: str, default: str) -> Path:
        p = Path(str(self.get(section, key, default))).expanduser()
        return p if p.is_absolute() else ROOT / p


CONFIG_PATH = ROOT / "config.toml"
EXAMPLE_CONFIG_PATH = ROOT / "config.example.toml"


def load_config(path: Optional[Path]) -> Config:
    """設定を読む。config.toml が無ければ見本(config.example.toml)から作る。

    config.toml は自分で調整するファイルなので zip や GitHub には入れず、
    見本だけを配ります。こうすると新しい版に入れ替えても自分の設定が上書きされません。
    """
    if path is None:
        path = CONFIG_PATH
        if not path.exists():
            if EXAMPLE_CONFIG_PATH.exists():
                shutil.copyfile(EXAMPLE_CONFIG_PATH, path)
                notify("設定ファイルを作りました", f"{path} を初期値で作りました。必要なら値を調整してください")
            else:
                notify("設定ファイルが見つかりません", "すべて初期値で動かします")
                return Config({})
    try:
        with open(path, "rb") as f:
            return Config(tomllib.load(f))
    except tomllib.TOMLDecodeError as e:
        sys.exit(f"{path.name} の書き方に誤りがあります: {e}")


def open_camera(cfg: Config) -> cv2.VideoCapture:
    index = int(cfg.get("camera", "index", 0))
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)  # Linux 標準のカメラ機能(V4L2)で開く
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"カメラ {index} を開けませんでした。config.toml の [camera] index を確認してください。"
                 " (v4l2-ctl --list-devices で番号を確認できます)")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cfg.get("camera", "width", 640)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cfg.get("camera", "height", 480)))
    cap.set(cv2.CAP_PROP_FPS, int(cfg.get("camera", "fps", 10)))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 古いフレームを溜めない
    zoom = int(cfg.get("camera", "zoom", -1))
    if zoom >= 0 and not cap.set(cv2.CAP_PROP_ZOOM, zoom):
        print("このカメラはアプリからのズーム変更に対応していないようです。")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"カメラ {index}: {w}x{h} で取得しています")
    return cap


def make_detector(cfg: Config, video: bool) -> PoseDetector:
    model = ensure_model(str(cfg.get("detection", "model", "lite")), ROOT / "models")
    return PoseDetector(model, video=video)


def draw_overlay(frame, landmarks: Optional[list[Point]], angles: Optional[PostureAngles],
                 judgement: Optional[Judgement], status: str) -> None:
    """プレビュー用に、耳・肩・腰の線と角度を描く(OpenCV の文字は英数字のみ)。"""
    h, w = frame.shape[:2]
    color = (0, 0, 255) if judgement and judgement.is_bad else (0, 200, 0)
    if landmarks and angles:
        pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in SIDES[angles.side]]
        ear, shoulder, hip = pts
        cv2.line(frame, shoulder, ear, color, 3)
        if angles.torso_deg is not None:
            cv2.line(frame, hip, shoulder, color, 3)
        for p in pts:
            cv2.circle(frame, p, 6, color, -1)
    lines = [status]
    if angles:
        torso = "-" if angles.torso_deg is None else f"{angles.torso_deg:+.1f}"
        lines.append(f"neck {angles.neck_deg:+.1f}  torso {torso}  ({angles.side})")
    if judgement:
        td = "-" if judgement.torso_dev is None else f"{judgement.torso_dev:+.1f}"
        lines.append(f"diff neck {judgement.neck_dev:+.1f}  torso {td}")
    k = max(1.0, w / 640)  # 解像度が高いときは文字と線も大きくする
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (10, int((25 + 25 * i) * k)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * k, color, max(2, int(2 * k)))


def load_baseline(cfg: Config) -> Optional[Baseline]:
    path = cfg.path("calibration", "baseline_file", "baseline.json")
    if not path.exists():
        return None
    return Baseline.from_dict(json.loads(path.read_text()))


WINDOW = "posture-camera"
_window_ready = False


def _show(frame, preview: bool, scale: float = 0.6) -> bool:
    """プレビューを表示し、q か Esc が押されたら False を返す。"""
    global _window_ready
    if not preview:
        return True
    if not _window_ready:
        # WINDOW_NORMAL にすると、ウィンドウの端をドラッグして拡大縮小できる
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        h, w = frame.shape[:2]
        cv2.resizeWindow(WINDOW, int(w * scale), int(h * scale))
        _window_ready = True
    cv2.imshow(WINDOW, frame)
    return (cv2.waitKey(1) & 0xFF) not in (ord("q"), 27)


def calibrate(cfg: Config, preview: bool) -> None:
    """良い姿勢を数秒間記録して、その角度を基準として保存する。"""
    seconds = float(cfg.get("calibration", "seconds", 5.0))
    min_vis = float(cfg.get("detection", "min_visibility", 0.5))
    if PidFile(PID_PATH).running_pid() is not None:
        notify("姿勢チェックが動いています", "カメラを使うので、先に停止してから基準を記録してください")
        sys.exit(1)
    notify("基準姿勢を記録します", f"背筋を伸ばして座ってください。3 秒後から {seconds:.0f} 秒間記録します")
    time.sleep(3)
    cap = open_camera(cfg)
    samples: list[PostureAngles] = []
    attempts = 0
    with make_detector(cfg, video=True) as det:
        print(f"記録中({seconds:.0f} 秒)。そのまま動かないでください。")
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            ok, frame = cap.read()
            if not ok:
                continue
            lms = det.detect(frame, int(time.monotonic() * 1000))
            attempts += 1
            h, w = frame.shape[:2]
            angles = compute_angles(lms, w, h, min_vis) if lms else None
            if angles:
                samples.append(angles)
            draw_overlay(frame, lms, angles, None, "CALIBRATING")
            if not _show(frame, preview, float(cfg.get("camera", "preview_scale", 0.6))):
                break
    cap.release()
    cv2.destroyAllWindows()
    baseline = make_baseline(samples)
    if baseline is None:
        sys.exit("耳と肩が検出できませんでした。カメラが体の真横を映しているか確認してください。")
    quality = calibration_quality(samples, attempts,
                                  float(cfg.get("calibration", "min_detection_rate", 0.7)),
                                  float(cfg.get("calibration", "max_spread_deg", 4.0)))
    path = cfg.path("calibration", "baseline_file", "baseline.json")
    data = baseline.to_dict()
    data["quality"] = {"detection_rate": quality.detection_rate,
                       "neck_spread": quality.neck_spread, "torso_spread": quality.torso_spread}
    path.write_text(json.dumps(data, indent=2))
    torso = "腰が見えないため記録なし" if baseline.torso_deg is None else f"{baseline.torso_deg:+.1f}°"
    print(f"基準姿勢を保存しました({len(samples)} フレーム): 首 {baseline.neck_deg:+.1f}°, 胴体 {torso}")
    ts = "-" if quality.torso_spread is None else f"{quality.torso_spread:.1f}°"
    print(f"記録の質: 検出率 {quality.detection_rate:.0%}, ぶれ 首 {quality.neck_spread:.1f}° / 胴体 {ts}")
    if quality.ok:
        notify("基準姿勢を記録しました", f"首 {baseline.neck_deg:+.1f}°, 胴体 {torso}")
    else:
        for problem in quality.problems:
            print("注意: " + problem)
        notify("基準姿勢の記録が不安定でした", "やり直しをおすすめします: " + " / ".join(quality.problems))
    print(f"保存先: {path}")


def run(cfg: Config, preview: bool, log: bool = False) -> None:
    """常駐して姿勢を見張る。Ctrl+C、`python main.py stop`、停止ランチャー(プレビュー中は q)で終了。"""
    baseline = load_baseline(cfg)
    if baseline is None:
        notify("基準姿勢がありません", "先に「基準姿勢を記録」を実行してください")
        sys.exit(1)
    pid_file = PidFile(PID_PATH)
    if not pid_file.acquire():
        notify("姿勢チェックはすでに動いています")
        return
    # 停止コマンドからの SIGTERM を Ctrl+C と同じ扱いにして、後片付けしてから終わる
    signal.signal(signal.SIGTERM, _raise_interrupt)

    interval = float(cfg.get("detection", "interval_seconds", 0.5))
    min_vis = float(cfg.get("detection", "min_visibility", 0.5))
    neck_margin = float(cfg.get("judge", "neck_margin_deg", 12.0))
    torso_margin = float(cfg.get("judge", "torso_margin_deg", 10.0))
    use_torso = bool(cfg.get("judge", "use_torso", True))
    hysteresis = float(cfg.get("judge", "hysteresis_deg", 3.0))
    scale = float(cfg.get("camera", "preview_scale", 0.6))
    smoother = AngleSmoother(int(cfg.get("detection", "smoothing_samples", 3)))
    monitor = PostureMonitor(float(cfg.get("judge", "hold_seconds", 5.0)),
                             float(cfg.get("judge", "cooldown_seconds", 30.0)),
                             float(cfg.get("judge", "missing_grace_seconds", 2.0)))
    away = AwayTracker(float(cfg.get("away", "after_minutes", 3.0)) * 60, interval,
                       float(cfg.get("away", "check_interval_seconds", 5.0)))
    lock = ScreenLockWatcher(bool(cfg.get("away", "pause_when_locked", True)))
    alert = SoundAlert(str(cfg.get("alert", "sound_file", "")),
                       str(cfg.get("alert", "command", "")), cache_dir=ROOT / "models")
    print(f"音: {alert.describe()}")
    log_path = None
    if log or bool(cfg.get("log", "enabled", False)):
        log_path = new_log_file(cfg.path("log", "dir", "logs"),
                                int(cfg.get("log", "keep_files", 10)))
    logger = AngleLogger(log_path) if log_path else None
    if logger:
        print(f"角度を記録します: {log_path}")

    cap = open_camera(cfg)
    notify("姿勢チェックを始めました", "止めるときはアプリ一覧の「姿勢チェックを停止」")
    last_infer = float("-inf")
    lms = angles = judgement = None
    status = "WAITING"
    last_print = ""
    try:
        with make_detector(cfg, video=True) as det:
            while True:
                now = time.monotonic()
                # 画面ロック中はカメラを解放して何もしない(カメラのランプも消える)
                if lock.is_locked(now):
                    if cap is not None:
                        cap.release()
                        cap = None
                        smoother.clear()
                        monitor.bad_since = None
                        judgement = None
                        print(time.strftime("%H:%M:%S"), "画面ロック中のため一時停止します")
                    time.sleep(1.0)
                    continue
                if cap is None:
                    cap = open_camera(cfg)
                    away.reset(time.monotonic())
                    print(time.strftime("%H:%M:%S"), "ロックが解除されたので再開します")

                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                now = time.monotonic()
                if now - last_infer >= away.interval:
                    last_infer = now
                    lms = det.detect(frame, int(now * 1000))
                    h, w = frame.shape[:2]
                    raw = compute_angles(lms, w, h, min_vis) if lms else None
                    change = away.update(now, raw is not None)
                    if change == "away":
                        print(time.strftime("%H:%M:%S"),
                              f"離席中とみなし、確認を {away.away_interval:.0f} 秒おきにします")
                    elif change == "back":
                        print(time.strftime("%H:%M:%S"), "戻ってきたので、通常の間隔に戻します")
                    if raw is None:
                        angles = judgement = None
                        smoother.clear()
                        should_alert = monitor.update(now, None)
                        status = "AWAY" if away.away else "NO PERSON"
                    else:
                        angles = smoother.add(raw)
                        was_bad = judgement.is_bad if judgement else False
                        judgement = judge(angles, baseline, neck_margin, torso_margin, use_torso,
                                          was_bad=was_bad, hysteresis=hysteresis)
                        should_alert = monitor.update(now, judgement.is_bad)
                        status = (f"BAD {monitor.bad_duration(now):.0f}s" if judgement.is_bad
                                  else "GOOD")
                    if logger:
                        logger.write(raw, angles, judgement, should_alert)
                    if should_alert:
                        alert.play()
                        print(time.strftime("%H:%M:%S"), "姿勢が崩れています。背筋を伸ばしましょう。")
                    msg = _status_line(status, judgement)
                    if not preview and msg != last_print:
                        print(msg)
                        last_print = msg
                if preview:
                    draw_overlay(frame, lms, angles, judgement, status)
                if not _show(frame, preview, scale):
                    break
                if not preview:
                    # プレビューなしのときは次の推論まで待って CPU を休ませる(ロックは 1 秒ごとに確認)
                    wait = away.interval - (time.monotonic() - last_infer)
                    time.sleep(min(1.0, max(0.0, wait * 0.9)))
    except KeyboardInterrupt:
        pass
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        if logger:
            logger.close()
            print(f"角度の記録を保存しました: {log_path}(集計は python main.py analyze-log {log_path})")
        pid_file.release()
        notify("姿勢チェックを終了しました")


def _raise_interrupt(*_) -> None:
    raise KeyboardInterrupt


def stop() -> None:
    """動いている姿勢チェックを止める(停止ランチャーから呼ばれる)。"""
    if stop_running(PidFile(PID_PATH)):
        print("停止の合図を送りました。")
    else:
        notify("姿勢チェックは動いていません")


LOG_FIELDS = ["time", "state", "side", "neck_raw", "torso_raw", "neck_deg", "torso_deg",
              "neck_dev", "torso_dev", "alert"]


def new_log_file(log_dir: Path, keep_files: int) -> Path:
    """起動ごとに新しい CSV を作り、古いものは keep_files 個だけ残して消す。

    1 つのファイルに足し続けるとどこまでも大きくなるので、
    「1 回の起動 = 1 ファイル」にして、ファイルの数で上限をかけます。
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    old = sorted(log_dir.glob("angles-*.csv"))
    for f in old[:max(0, len(old) - max(0, keep_files - 1))]:
        f.unlink()
    return log_dir / time.strftime("angles-%Y%m%d-%H%M%S.csv")


class AngleLogger:
    """推定のたびに角度を CSV に 1 行ずつ書く。しきい値を実データから決めるため。"""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=LOG_FIELDS)
        self._w.writeheader()

    def write(self, raw: Optional[PostureAngles], angles: Optional[PostureAngles],
              j: Optional[Judgement], alerted: bool) -> None:
        def r(v):
            return "" if v is None else f"{v:.2f}"
        state = "no_person" if j is None else ("bad" if j.is_bad else "good")
        self._w.writerow({
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "state": state,
            "side": raw.side if raw else "",
            "neck_raw": r(raw.neck_deg if raw else None),
            "torso_raw": r(raw.torso_deg if raw else None),
            "neck_deg": r(angles.neck_deg if angles else None),
            "torso_deg": r(angles.torso_deg if angles else None),
            "neck_dev": r(j.neck_dev if j else None), "torso_dev": r(j.torso_dev if j else None),
            "alert": int(alerted),
        })
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def analyze_log(path: Path) -> None:
    """記録した CSV から、基準からのずれの分布を出す。"""
    neck, torso, states = [], [], {"good": 0, "bad": 0, "no_person": 0}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            states[row["state"]] = states.get(row["state"], 0) + 1
            if row["neck_dev"]:
                neck.append(float(row["neck_dev"]))
            if row["torso_dev"]:
                torso.append(float(row["torso_dev"]))
    total = sum(states.values())
    if not total:
        sys.exit("記録が空です。")
    print(f"記録 {total} 回: 良い {states['good']} / 悪い {states['bad']} / 人が見えない {states['no_person']}")
    for name, values in (("首", neck), ("胴体", torso)):
        st = summarize(values)
        if st:
            print(f"{name}のずれ(度): 中央値 {st['p50']:+.1f}, 90% {st['p90']:+.1f}, "
                  f"99% {st['p99']:+.1f}, 最大 {st['max']:+.1f}")
    print("良い姿勢のつもりで座っていた時間の記録なら、99% の値に 2° ほど足した値をしきい値"
          "(neck_margin_deg / torso_margin_deg)にすると、誤って鳴ることが減ります。")


def _status_line(status: str, j: Optional[Judgement]) -> str:
    """端末に出す 1 行。状態が変わったときだけ出す。"""
    if status == "NO PERSON":
        return "人が見えません"
    if status == "AWAY":
        return "離席中"
    if status == "GOOD":
        return "良い姿勢"
    reasons = {"neck": "首が前に出ています", "torso": "上体が前に傾いています"}
    return "悪い姿勢: " + "、".join(reasons[r] for r in j.reasons)


def check_image(cfg: Config, image_path: Path, out: Optional[Path]) -> None:
    """1 枚の画像で角度を確かめる(カメラなしで動作確認するため)。"""
    frame = cv2.imread(str(image_path))
    if frame is None:
        sys.exit(f"画像を読み込めませんでした: {image_path}")
    min_vis = float(cfg.get("detection", "min_visibility", 0.5))
    with make_detector(cfg, video=False) as det:
        lms = det.detect(frame)
    h, w = frame.shape[:2]
    angles = compute_angles(lms, w, h, min_vis) if lms else None
    if angles is None:
        print("耳と肩を検出できませんでした。")
        return
    torso = "なし(腰が見えない)" if angles.torso_deg is None else f"{angles.torso_deg:+.1f}°"
    print(f"使った側: {angles.side} / 向き: {'右' if angles.facing > 0 else '左'}")
    print(f"首の前傾: {angles.neck_deg:+.1f}° / 胴体の前傾: {torso}")
    judgement = None
    baseline = load_baseline(cfg)
    if baseline:
        judgement = judge(angles, baseline, float(cfg.get("judge", "neck_margin_deg", 12.0)),
                          float(cfg.get("judge", "torso_margin_deg", 10.0)),
                          bool(cfg.get("judge", "use_torso", True)))
        print("判定: " + ("悪い姿勢" if judgement.is_bad else "良い姿勢"))
    if out:
        draw_overlay(frame, lms, angles, judgement, "IMAGE")
        cv2.imwrite(str(out), frame)
        print(f"線を描いた画像を保存しました: {out}")


def test_sound(cfg: Config) -> None:
    alert = SoundAlert(str(cfg.get("alert", "sound_file", "")),
                       str(cfg.get("alert", "command", "")), cache_dir=ROOT / "models")
    print(f"音: {alert.describe()}")
    alert.play()
    time.sleep(1.0)
