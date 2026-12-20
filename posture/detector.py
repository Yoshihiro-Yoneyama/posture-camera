"""MediaPipe Pose Landmarker で画像から体のランドマーク(33 点)を取り出す部分。

MediaPipe の新しい版では昔の `mp.solutions.pose` が無くなっているので、
現行の Tasks API (`PoseLandmarker`) を使います。これはモデルファイル(.task)が別途必要です。
"""
from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from .geometry import Point

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_{name}/float16/latest/pose_landmarker_{name}.task")
MODEL_NAMES = ("lite", "full", "heavy")


def ensure_model(name: str, models_dir: Path) -> Path:
    """モデルファイルが無ければ Google の公開 URL から 1 回だけダウンロードする。"""
    if name not in MODEL_NAMES:
        raise ValueError(f"model は {MODEL_NAMES} のどれかにしてください: {name!r}")
    path = models_dir / f"pose_landmarker_{name}.task"
    if path.exists():
        return path
    models_dir.mkdir(parents=True, exist_ok=True)
    url = MODEL_URL.format(name=name)
    print(f"モデルをダウンロードしています: {url}")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(path)
    print(f"保存しました: {path}")
    return path


class PoseDetector:
    """1 枚の画像(OpenCV の BGR 配列)から 1 人分のランドマークを返す。"""

    def __init__(self, model_path: Path, video: bool = True):
        mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=mode,
            num_poses=1,
        )
        self._video = video
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, bgr, timestamp_ms: int = 0) -> Optional[list[Point]]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._video:
            # VIDEO モードでは時刻が必ず増えていく必要がある
            timestamp_ms = max(timestamp_ms, self._last_ts + 1)
            self._last_ts = timestamp_ms
            result = self._landmarker.detect_for_video(image, timestamp_ms)
        else:
            result = self._landmarker.detect(image)
        if not result.pose_landmarks:
            return None
        return [Point(lm.x, lm.y, lm.visibility if lm.visibility is not None else 0.0)
                for lm in result.pose_landmarks[0]]

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
