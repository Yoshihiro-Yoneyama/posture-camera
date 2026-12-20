"""姿勢の角度計算と判定ロジック。

カメラや MediaPipe に依存しない純粋な計算だけを置いています。
そのためカメラが無くても、作った座標でテストできます。
"""
from __future__ import annotations

import math
import statistics
from collections import deque
from dataclasses import dataclass
from typing import Optional, Sequence

# MediaPipe Pose のランドマーク番号(33 点のうち使うものだけ)
NOSE = 0
LEFT_EAR, RIGHT_EAR = 7, 8
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_HIP, RIGHT_HIP = 23, 24

# 体の左右それぞれで使う (耳, 肩, 腰)
SIDES = {
    "left": (LEFT_EAR, LEFT_SHOULDER, LEFT_HIP),
    "right": (RIGHT_EAR, RIGHT_SHOULDER, RIGHT_HIP),
}


@dataclass(frozen=True)
class Point:
    """画像上の 1 点。x, y は画像の幅・高さを 1 とした値(y は下向きが正)。"""

    x: float
    y: float
    visibility: float = 1.0


@dataclass(frozen=True)
class PostureAngles:
    """1 フレーム分の姿勢の角度。どちらも「前に倒れている」方向が正。"""

    side: str                    # 使った側 ("left" / "right")
    neck_deg: float              # 肩→耳 の線が垂直から前に倒れている角度
    torso_deg: Optional[float]   # 腰→肩 の線が垂直から前に倒れている角度。腰が見えなければ None
    facing: int                  # +1: 画像の右を向いている, -1: 左を向いている


@dataclass(frozen=True)
class Baseline:
    """キャリブレーションで記録した「良い姿勢」の角度。"""

    neck_deg: float
    torso_deg: Optional[float]

    def to_dict(self) -> dict:
        return {"neck_deg": self.neck_deg, "torso_deg": self.torso_deg}

    @classmethod
    def from_dict(cls, d: dict) -> "Baseline":
        return cls(neck_deg=float(d["neck_deg"]),
                   torso_deg=None if d.get("torso_deg") is None else float(d["torso_deg"]))


@dataclass(frozen=True)
class Judgement:
    is_bad: bool
    neck_dev: float              # 基準からのずれ(度)。正なら基準より前に倒れている
    torso_dev: Optional[float]
    reasons: tuple[str, ...]


def choose_side(landmarks: Sequence[Point], min_visibility: float) -> Optional[str]:
    """カメラによく映っている側(左右)を選ぶ。耳と肩が見えていない側は使わない。"""
    best_side, best_score = None, -1.0
    for side, (ear, shoulder, hip) in SIDES.items():
        if min(landmarks[ear].visibility, landmarks[shoulder].visibility) < min_visibility:
            continue
        score = (landmarks[ear].visibility + landmarks[shoulder].visibility
                 + landmarks[hip].visibility) / 3
        if score > best_score:
            best_side, best_score = side, score
    return best_side


def forward_angle(lower: Point, upper: Point, width: int, height: int, facing: int) -> float:
    """lower→upper の線が垂直からどれだけ前に倒れているか(度)。

    座標は 0〜1 なので、そのままだと横長の画像で角度が歪みます。
    画素数(width, height)を掛けてから角度を出します。
    """
    dx = (upper.x - lower.x) * width
    dy = (lower.y - upper.y) * height  # 画像の y は下向きなので、上向きを正にする
    return math.degrees(math.atan2(dx * facing, dy))


def estimate_facing(landmarks: Sequence[Point], side: str, min_visibility: float) -> int:
    """顔がどちらを向いているか。鼻が耳より右にあれば右向き。

    鼻が見えないときは、耳が肩より前に出ているとみなして耳と肩の位置から決めます。
    """
    ear, shoulder, _ = SIDES[side]
    nose = landmarks[NOSE]
    if nose.visibility >= min_visibility and abs(nose.x - landmarks[ear].x) > 1e-6:
        return 1 if nose.x > landmarks[ear].x else -1
    return 1 if landmarks[ear].x >= landmarks[shoulder].x else -1


def compute_angles(landmarks: Sequence[Point], width: int, height: int,
                   min_visibility: float = 0.5) -> Optional[PostureAngles]:
    """ランドマーク 33 点から首と胴体の角度を求める。人が見えなければ None。"""
    if len(landmarks) < 25:
        return None
    side = choose_side(landmarks, min_visibility)
    if side is None:
        return None
    ear, shoulder, hip = (landmarks[i] for i in SIDES[side])
    facing = estimate_facing(landmarks, side, min_visibility)
    neck = forward_angle(shoulder, ear, width, height, facing)
    torso = (forward_angle(hip, shoulder, width, height, facing)
             if hip.visibility >= min_visibility else None)
    return PostureAngles(side=side, neck_deg=neck, torso_deg=torso, facing=facing)


def is_bad_from_devs(neck_dev: float, torso_dev: Optional[float], neck_margin: float,
                     torso_margin: float, use_torso: bool = True, was_bad: bool = False,
                     hysteresis: float = 0.0) -> bool:
    """基準からのずれだけで良い/悪いを決める(ログの再生でも同じ判定を使うため分けてある)。"""
    return bool(_reasons(neck_dev, torso_dev, neck_margin, torso_margin, use_torso,
                         hysteresis if was_bad else 0.0))


def _reasons(neck_dev: float, torso_dev: Optional[float], neck_margin: float,
             torso_margin: float, use_torso: bool, shift: float) -> tuple[str, ...]:
    reasons = []
    if neck_dev > neck_margin - shift:
        reasons.append("neck")
    if use_torso and torso_dev is not None and torso_dev > torso_margin - shift:
        reasons.append("torso")
    return tuple(reasons)


def judge(angles: PostureAngles, baseline: Baseline, neck_margin: float,
          torso_margin: float, use_torso: bool = True, was_bad: bool = False,
          hysteresis: float = 0.0) -> Judgement:
    """基準姿勢と比べて、前に倒れすぎていれば悪い姿勢とする。

    後ろにもたれる(ずれが負)のは猫背ではないので悪い姿勢にしません。
    was_bad=True のときは、しきい値から hysteresis 度だけ戻るまで「悪い」のままにします。
    境目付近で良い/悪いが行ったり来たりするのを防ぐためです(ヒステリシス)。
    """
    neck_dev = angles.neck_deg - baseline.neck_deg
    torso_dev = None
    if use_torso and angles.torso_deg is not None and baseline.torso_deg is not None:
        torso_dev = angles.torso_deg - baseline.torso_deg
    reasons = _reasons(neck_dev, torso_dev, neck_margin, torso_margin, use_torso,
                       hysteresis if was_bad else 0.0)
    return Judgement(is_bad=bool(reasons), neck_dev=neck_dev, torso_dev=torso_dev,
                     reasons=reasons)


class AngleSmoother:
    """直近 n 回の角度の中央値を返す。1 回だけの誤検出で鳴らないようにするため。"""

    def __init__(self, samples: int = 3):
        self._buf: deque[PostureAngles] = deque(maxlen=max(1, samples))

    def add(self, angles: PostureAngles) -> PostureAngles:
        self._buf.append(angles)
        neck = statistics.median(a.neck_deg for a in self._buf)
        torsos = [a.torso_deg for a in self._buf if a.torso_deg is not None]
        torso = statistics.median(torsos) if torsos and angles.torso_deg is not None else None
        return PostureAngles(side=angles.side, neck_deg=neck, torso_deg=torso,
                             facing=angles.facing)

    def clear(self) -> None:
        self._buf.clear()


def make_baseline(samples: Sequence[PostureAngles]) -> Optional[Baseline]:
    """キャリブレーション中に集めた角度の中央値を基準姿勢にする。"""
    if not samples:
        return None
    neck = statistics.median(s.neck_deg for s in samples)
    torsos = [s.torso_deg for s in samples if s.torso_deg is not None]
    # 腰が半分以上のフレームで見えていたときだけ胴体の基準を作る
    torso = statistics.median(torsos) if len(torsos) >= len(samples) / 2 else None
    return Baseline(neck_deg=neck, torso_deg=torso)


@dataclass(frozen=True)
class CalibrationQuality:
    """基準記録がうまくいったかの目安。"""

    detection_rate: float          # 推定した回数のうち、耳と肩が取れた割合
    neck_spread: float             # 首の角度のばらつき(四分位範囲, 度)
    torso_spread: Optional[float]  # 胴体の角度のばらつき。腰が見えなければ None
    problems: tuple[str, ...]      # 問題の説明(空なら OK)

    @property
    def ok(self) -> bool:
        return not self.problems


def _iqr(values: Sequence[float]) -> float:
    """四分位範囲。外れ値に引っ張られにくいばらつきの指標。"""
    if len(values) < 4:
        return 0.0
    q = statistics.quantiles(values, n=4)
    return q[2] - q[0]


def calibration_quality(samples: Sequence[PostureAngles], attempts: int,
                        min_rate: float = 0.7, max_spread: float = 4.0) -> CalibrationQuality:
    """記録中に体がよく見えていたか、姿勢が安定していたかを調べる。"""
    rate = len(samples) / attempts if attempts else 0.0
    neck_spread = _iqr([s.neck_deg for s in samples])
    torsos = [s.torso_deg for s in samples if s.torso_deg is not None]
    torso_spread = _iqr(torsos) if len(torsos) >= len(samples) / 2 and torsos else None
    problems = []
    if rate < min_rate:
        problems.append(f"耳と肩が取れたのは {rate:.0%} だけでした。カメラの位置や明るさを見直してください")
    if neck_spread > max_spread:
        problems.append(f"首の角度が {neck_spread:.1f}° ぶれていました。記録中は動かないでください")
    if torso_spread is not None and torso_spread > max_spread:
        problems.append(f"胴体の角度が {torso_spread:.1f}° ぶれていました")
    return CalibrationQuality(rate, neck_spread, torso_spread, tuple(problems))


def summarize(values: Sequence[float]) -> Optional[dict]:
    """ログの値の分布(中央値と上位の値)。しきい値を決める参考にする。"""
    if not values:
        return None
    vals = sorted(values)

    def pct(p: float) -> float:
        return vals[min(len(vals) - 1, int(round(p / 100 * (len(vals) - 1))))]

    return {"n": len(vals), "p50": pct(50), "p90": pct(90), "p99": pct(99), "max": vals[-1]}


class PostureMonitor:
    """「悪い姿勢が hold 秒続いたら鳴らす。鳴らしたら cooldown 秒は鳴らさない」を管理する。"""

    def __init__(self, hold_seconds: float, cooldown_seconds: float,
                 missing_grace_seconds: float = 2.0):
        self.hold = hold_seconds
        self.cooldown = cooldown_seconds
        self.grace = missing_grace_seconds
        self.bad_since: Optional[float] = None
        self.last_alert: Optional[float] = None
        self.last_seen: Optional[float] = None

    def update(self, now: float, is_bad: Optional[bool]) -> bool:
        """now 時点の判定を渡す。is_bad=None は「人が見えない」。鳴らすべきなら True。"""
        if is_bad is None:
            # 少し見失っただけなら続きとして扱い、長く見えなければリセット
            if self.last_seen is None or now - self.last_seen > self.grace:
                self.bad_since = None
            return False
        self.last_seen = now
        if not is_bad:
            self.bad_since = None
            return False
        if self.bad_since is None:
            self.bad_since = now
        if now - self.bad_since < self.hold:
            return False
        if self.last_alert is not None and now - self.last_alert < self.cooldown:
            return False
        self.last_alert = now
        return True

    def bad_duration(self, now: float) -> float:
        return 0.0 if self.bad_since is None else now - self.bad_since
