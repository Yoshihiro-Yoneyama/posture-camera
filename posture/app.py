"""アプリ本体: カメラから画像を取り、姿勢を判定し、悪い姿勢が続いたら音を鳴らす。

映像はこの PC の中だけで処理し、どこにも送りません(保存もしません)。
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import signal
import subprocess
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
from . import tuning
from .control import (PID_PATH, ROOT, clear_commands, remove_status, send_command,
                      take_commands, write_status)
from .session import AwayTracker, PidFile, ScreenLockWatcher, notify, stop_running
from .geometry import (SIDES, AngleSmoother, Baseline, Judgement, Point, PostureAngles,
                       PostureMonitor, calibration_quality, compute_angles, judge,
                       make_baseline)

TRAY_LOG = ROOT / "tray.log"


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


class PreviewWindow:
    """プレビュー画面。見張りの途中で開いたり閉じたりできる(トレイの「映像を表示」から)。"""

    def __init__(self, scale: float = 0.6, enabled: bool = False):
        self.scale = scale
        self.enabled = enabled
        self._open = False
        self._opened_at = 0.0

    def show(self, frame) -> str:
        """表示して、"ok" / "quit"(q か Esc)/ "closed"(× で閉じられた)を返す。"""
        if not self.enabled:
            return "ok"
        if not self._open:
            # WINDOW_NORMAL にすると、ウィンドウの端をドラッグして拡大縮小できる
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            h, w = frame.shape[:2]
            cv2.resizeWindow(WINDOW, int(w * self.scale), int(h * self.scale))
            self._open = True
            self._opened_at = time.monotonic()
        cv2.imshow(WINDOW, frame)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            return "quit"
        # 開いた直後はまだ「見えている」と返さない環境があるので、1 秒たってから確かめる
        if time.monotonic() - self._opened_at > 1.0:
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return "closed"
            except cv2.error:
                return "closed"
        return "ok"

    def close(self) -> None:
        self.enabled = False
        if self._open:
            try:
                cv2.destroyWindow(WINDOW)
                cv2.waitKey(1)  # 閉じる処理を画面に反映させる
            except cv2.error:
                pass
            self._open = False


def finish_calibration(cfg: Config, samples: list[PostureAngles], attempts: int) -> Optional[Baseline]:
    """集めた角度から基準姿勢を作って保存し、記録の質を知らせる。作れなければ None。"""
    baseline = make_baseline(samples)
    if baseline is None:
        return None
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
    return baseline


CALIBRATION_FAILED = "耳と肩が検出できませんでした。カメラが体の真横を映しているか確認してください。"


def calibrate(cfg: Config, preview: bool) -> None:
    """良い姿勢を数秒間記録して、その角度を基準として保存する。"""
    if PidFile(PID_PATH).running_pid() is not None:
        # 見張り中ならカメラを持っているのはそちらなので、見張り側に記録し直してもらう
        send_command("calibrate")
        print("見張り中のアプリに、基準姿勢の記録を頼みました。")
        return
    seconds = float(cfg.get("calibration", "seconds", 5.0))
    min_vis = float(cfg.get("detection", "min_visibility", 0.5))
    notify("基準姿勢を記録します", f"背筋を伸ばして座ってください。3 秒後から {seconds:.0f} 秒間記録します")
    time.sleep(3)
    cap = open_camera(cfg)
    view = PreviewWindow(float(cfg.get("camera", "preview_scale", 0.6)), preview)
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
            if view.show(frame) != "ok":
                break
    cap.release()
    view.close()
    if finish_calibration(cfg, samples, attempts) is None:
        sys.exit(CALIBRATION_FAILED)


class Recalibration:
    """見張りを止めずに基準姿勢を取り直す(トレイの「基準姿勢を記録し直す」)。

    lead 秒の準備時間のあと、seconds 秒間の角度を集めます。
    """

    def __init__(self, now: float, seconds: float, lead: float = 3.0):
        self.start = now + lead
        self.end = self.start + seconds
        self.samples: list[PostureAngles] = []
        self.attempts = 0
        self.opened_preview = False

    def recording(self, now: float) -> bool:
        return now >= self.start

    def add(self, now: float, angles: Optional[PostureAngles]) -> None:
        if not self.recording(now):
            return
        self.attempts += 1
        if angles:
            self.samples.append(angles)

    def done(self, now: float) -> bool:
        return now >= self.end

    def label(self, now: float) -> str:
        if not self.recording(now):
            return f"CALIBRATION IN {self.start - now:.0f}s - SIT UP STRAIGHT"
        return f"CALIBRATING {self.end - now:.0f}s"


def start_tray(cfg: Config) -> Optional[subprocess.Popen]:
    """トレイアイコンを別プロセスで起動する。使えない環境なら None(見張りはそのまま続ける)。"""
    if not bool(cfg.get("tray", "enabled", True)):
        return None
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return None  # 画面の無い環境(SSH など)では出さない
    py = str(cfg.get("tray", "python", "/usr/bin/python3"))
    if not shutil.which(py):
        notify("トレイアイコンを出せませんでした", f"{py} が見つかりません。見張りはそのまま続きます")
        return None
    with open(TRAY_LOG, "w") as log:
        # Ubuntu 標準の python3 で動かす(GTK の部品は仮想環境ではなく PC 側に入っているため)
        return subprocess.Popen([py, "-m", "posture.tray"], cwd=ROOT, stdout=log,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)


def run(cfg: Config, preview: bool, log: bool = False) -> None:
    """常駐して姿勢を見張る。Ctrl+C、`python main.py stop`、停止ランチャー、トレイの「停止」で終了。"""
    baseline = load_baseline(cfg)
    if baseline is None:
        notify("基準姿勢がありません", "先に「基準姿勢を記録」を実行してください")
        sys.exit(1)
    pid_file = PidFile(PID_PATH)
    if not pid_file.acquire():
        if preview:
            send_command("preview-on")  # すでに動いていれば、そちらで映像を開く
        else:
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
    calib_seconds = float(cfg.get("calibration", "seconds", 5.0))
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
    if log or bool(cfg.get("log", "enabled", True)):
        log_path = new_log_file(cfg)
    logger = AngleLogger(log_path) if log_path else None
    if logger:
        print(f"角度を記録します: {log_path}")

    clear_commands()  # 止まっている間に置かれた古い指示は捨てる
    view = PreviewWindow(float(cfg.get("camera", "preview_scale", 0.6)), preview)
    state = "starting"
    published: tuple = ()
    last_publish = float("-inf")

    def publish(now: float, bad_seconds: float = 0.0) -> None:
        """トレイが読む状態ファイルを、変わったとき(と 5 秒ごと)に書き直す。"""
        nonlocal published, last_publish
        key = (state, view.enabled, int(bad_seconds))
        if key != published or now - last_publish >= 5.0:
            write_status({"state": state, "preview": view.enabled, "bad_seconds": bad_seconds})
            published, last_publish = key, now

    publish(time.monotonic())
    tray = start_tray(cfg)

    def tray_alive() -> bool:
        return tray is not None and tray.poll() is None

    def reset_judging() -> None:
        nonlocal judgement
        smoother.clear()
        monitor.bad_since = None
        judgement = None

    cap = open_camera(cfg)
    notify("姿勢チェックを始めました",
           "止めるときはトレイアイコンか、アプリ一覧の「姿勢チェックを停止」")
    last_infer = float("-inf")
    lms = angles = judgement = None
    status = "WAITING"
    last_print = ""
    paused = False
    recal: Optional[Recalibration] = None
    try:
        with make_detector(cfg, video=True) as det:
            while True:
                now = time.monotonic()
                # トレイやコマンドからの指示を処理する
                for cmd in take_commands():
                    if cmd == "pause" and not paused:
                        paused = True
                        recal = None
                        notify("姿勢チェックを一時停止しました", "カメラも止めています。再開はトレイアイコンから")
                    elif cmd == "resume" and paused:
                        paused = False
                        notify("姿勢チェックを再開しました")
                    elif cmd == "preview-on":
                        view.enabled = True
                    elif cmd == "preview-off":
                        view.close()
                    elif cmd == "calibrate" and recal is None:
                        paused = False
                        recal = Recalibration(now, calib_seconds)
                        if not view.enabled:
                            view.enabled = recal.opened_preview = True  # 映り方を確かめられるよう映像を出す
                        notify("基準姿勢を記録し直します",
                               f"背筋を伸ばして座ってください。3 秒後から {calib_seconds:.0f} 秒間記録します")

                # 一時停止中・画面ロック中はカメラを解放して何もしない(カメラのランプも消える)
                locked = lock.is_locked(now)
                if paused or locked:
                    if recal is not None:
                        recal = None
                        notify("基準姿勢の記録を取りやめました", "画面がロックされたためです。前の基準のまま続けます")
                    if cap is not None:
                        cap.release()
                        cap = None
                        view.close()
                        reset_judging()
                        print(time.strftime("%H:%M:%S"),
                              "一時停止します" if paused else "画面ロック中のため一時停止します")
                    state = "paused" if paused else "locked"
                    publish(now)
                    time.sleep(0.5 if paused else 1.0)
                    continue
                if cap is None:
                    cap = open_camera(cfg)
                    away.reset(time.monotonic())
                    print(time.strftime("%H:%M:%S"), "再開します")

                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                now = time.monotonic()

                if recal is not None:
                    # 基準の取り直し中は、毎フレーム推定して角度を集める(鳴らさない)
                    lms = det.detect(frame, int(now * 1000))
                    h, w = frame.shape[:2]
                    raw = compute_angles(lms, w, h, min_vis) if lms else None
                    recal.add(now, raw)
                    state = "calibrating"
                    publish(now)
                    if recal.done(now):
                        new = finish_calibration(cfg, recal.samples, recal.attempts)
                        if new is None:
                            notify("基準姿勢を記録できませんでした", CALIBRATION_FAILED + " 前の基準のまま続けます")
                        else:
                            baseline = new
                        reset_judging()
                        if recal.opened_preview:
                            view.close()
                        recal = None
                        last_infer = float("-inf")
                        continue
                    draw_overlay(frame, lms, raw, None, recal.label(now))
                    if view.show(frame) != "ok":
                        view.close()
                    continue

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
                        state = "away" if away.away else "no_person"
                    else:
                        angles = smoother.add(raw)
                        was_bad = judgement.is_bad if judgement else False
                        judgement = judge(angles, baseline, neck_margin, torso_margin, use_torso,
                                          was_bad=was_bad, hysteresis=hysteresis)
                        should_alert = monitor.update(now, judgement.is_bad)
                        status = (f"BAD {monitor.bad_duration(now):.0f}s" if judgement.is_bad
                                  else "GOOD")
                        state = "bad" if judgement.is_bad else "good"
                    publish(now, monitor.bad_duration(now) if state == "bad" else 0.0)
                    if logger:
                        logger.write(raw, angles, judgement, should_alert)
                    if should_alert:
                        alert.play()
                        print(time.strftime("%H:%M:%S"), "姿勢が崩れています。背筋を伸ばしましょう。")
                    msg = _status_line(status, judgement)
                    if not view.enabled and msg != last_print:
                        print(msg)
                        last_print = msg
                if view.enabled:
                    draw_overlay(frame, lms, angles, judgement, status)
                    result = view.show(frame)
                    if result != "ok":
                        if tray_alive():
                            view.close()  # トレイがあれば映像だけ閉じ、見張りは続ける
                        else:
                            break         # トレイが無いときは、これまでどおり q で終了
                    continue
                # プレビューなしのときは次の推論まで待って CPU を休ませる(指示とロックは 1 秒以内に確認)
                wait = away.interval - (time.monotonic() - last_infer)
                time.sleep(min(1.0, max(0.0, wait * 0.9)))
    except KeyboardInterrupt:
        pass
    finally:
        if cap is not None:
            cap.release()
        view.close()
        cv2.destroyAllWindows()
        if logger:
            logger.close()
            print(f"角度の記録を保存しました: {log_path}(集計は python main.py analyze-log)")
        if tray_alive():
            tray.terminate()
        remove_status()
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


def pause(resume: bool = False) -> None:
    """動いている姿勢チェックを一時停止・再開する(トレイが出せないときの代わり)。"""
    if PidFile(PID_PATH).running_pid() is None:
        notify("姿勢チェックは動いていません")
        return
    send_command("resume" if resume else "pause")
    print("再開を頼みました。" if resume else "一時停止を頼みました。")


LOG_FIELDS = ["time", "ts", "state", "side", "neck_raw", "torso_raw", "neck_deg", "torso_deg",
              "neck_dev", "torso_dev", "alert"]


def new_log_file(cfg: Config) -> Path:
    """起動ごとに新しい CSV を作り、古いものは設定の上限に合わせて消す。

    1 つのファイルに足し続けるとどこまでも大きくなるので、「1 回の起動 = 1 ファイル」にして、
    日数(keep_days)・合計の大きさ(max_total_mb)・ファイル数(keep_files)で上限をかけます。
    """
    log_dir = cfg.path("log", "dir", "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    tuning.prune_logs(log_dir, keep_files=int(cfg.get("log", "keep_files", 0)),
                      keep_days=float(cfg.get("log", "keep_days", 14)),
                      max_total_mb=float(cfg.get("log", "max_total_mb", 100)), reserve=1)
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
        now = time.time()
        self._w.writerow({
            "time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            "ts": f"{now:.2f}", "state": state,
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


def _fmt_margin(v: Optional[float]) -> str:
    return "-" if v is None else f"{v:.1f}°"


def analyze_logs(cfg: Config, paths: list[Path], days: Optional[float], target: float,
                 apply: bool, config_path: Path) -> None:
    """数日分の記録をまとめて集計し、しきい値を提案する(--apply のときだけ config.toml に書く)。"""
    paths = paths or [cfg.path("log", "dir", "logs")]
    since = time.time() - days * 86400 if days else None
    files = tuning.find_logs(paths, since)
    if not files:
        sys.exit("記録が見つかりません。config.toml の [log] enabled = true にして、しばらく使ってから実行してください。")
    rows = []
    for f in files:
        rows.extend(r for r in tuning.read_log(f) if since is None or r.t >= since)
    if not rows:
        sys.exit("指定した期間の記録がありません。")
    segments = tuning.split_segments(rows)
    base = tuning.JudgeParams(
        neck_margin=float(cfg.get("judge", "neck_margin_deg", 12.0)),
        torso_margin=float(cfg.get("judge", "torso_margin_deg", 10.0)),
        use_torso=bool(cfg.get("judge", "use_torso", True)),
        hysteresis=float(cfg.get("judge", "hysteresis_deg", 3.0)),
        hold=float(cfg.get("judge", "hold_seconds", 5.0)),
        cooldown=float(cfg.get("judge", "cooldown_seconds", 30.0)),
        grace=float(cfg.get("judge", "missing_grace_seconds", 2.0)))
    print(f"集計しています({len(files)} ファイル, {len(rows)} 行)...")
    current = tuning.replay(segments, base)
    if not current.present_seconds:
        sys.exit("人が映っていた記録がありません。")
    first, last = min(r.t for r in rows), max(r.t for r in rows)
    print(f"期間: {time.strftime('%m/%d', time.localtime(first))}〜"
          f"{time.strftime('%m/%d', time.localtime(last))}"
          f"、人が映っていた時間 {current.present_seconds / 3600:.1f} 時間")
    if current.present_seconds < 3600:
        print("注意: 記録が 1 時間未満なので、下の提案は目安です。数日分たまってから見直してください。")

    neck, torso = tuning.distribution(segments)
    for name, st in (("首", neck), ("胴体", torso)):
        if st:
            print(f"{name}のずれ(度): 中央値 {st['p50']:+.1f}, 90% {st['p90']:+.1f}, "
                  f"99% {st['p99']:+.1f}, 最大 {st['max']:+.1f}")

    print(f"\n今の設定(首 {base.neck_margin:.1f}°, 胴体 {base.torso_margin:.1f}°, "
          f"{base.hold:.0f} 秒続いたら鳴らす)だった場合:")
    for day, res in tuning.daily_breakdown(segments, base):
        if res.present_seconds >= 60:
            print(f"  {day}: {res.present_seconds / 3600:4.1f} 時間, {res.alerts:3d} 回"
                  f"(1 時間あたり {res.alerts_per_hour:4.1f} 回), 悪い姿勢の割合 {res.bad_ratio:.0%}")
    print(f"  合計: 1 時間あたり {current.alerts_per_hour:.1f} 回, 悪い姿勢の割合 {current.bad_ratio:.0%}")

    sug = tuning.suggest(segments, base, target)
    print("\nしきい値を変えた場合(ずれの分布の何 % の位置をしきい値にするか):")
    print("  位置    首      胴体    1 時間あたり   悪い姿勢の割合")
    for c in sug.table:
        mark = "  ← 提案" if sug.best and c.percentile == sug.best.percentile else ""
        print(f"  {c.percentile:4.1f}%  {_fmt_margin(c.neck_margin):>6}  {_fmt_margin(c.torso_margin):>6}"
              f"  {c.result.alerts_per_hour:6.1f} 回      {c.result.bad_ratio:4.0%}{mark}")

    if sug.best is None:
        print(f"\n1 時間あたり {target:g} 回以下になるしきい値は見つかりませんでした。"
              "hold_seconds を長くするか、基準姿勢を記録し直してから、もう一度集計してください。")
        return
    values = {"neck_margin_deg": sug.best.neck_margin}
    if sug.best.torso_margin is not None:
        values["torso_margin_deg"] = sug.best.torso_margin
    text = ", ".join(f"{k} = {v:.1f}" for k, v in values.items())
    print(f"\n提案: {text}")
    print(f"(1 時間あたり {target:g} 回以下に収まる中で、いちばん厳しい値です。"
          "目標の回数は --target で変えられます)")
    if not apply:
        print("config.toml に書き込むときは、同じコマンドに --apply を付けて実行してください。")
        return
    if not config_path.exists():
        sys.exit(f"{config_path} が見つかりません。")
    backup = tuning.apply_to_config(config_path, values)
    print(f"{config_path.name} に書き込みました(元の中身は {backup.name} に残しています)。")
    if PidFile(PID_PATH).running_pid() is not None:
        print("見張り中のアプリは古い値のままなので、一度停止して起動し直してください。")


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
