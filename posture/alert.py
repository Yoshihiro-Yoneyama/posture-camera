"""音で知らせる部分。追加のライブラリを使わず、Linux に入っている再生コマンドを呼びます。"""
from __future__ import annotations

import math
import shlex
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Optional

# PipeWire / PulseAudio / ALSA の順に探す(多くのデスクトップ Linux はどれかが入っています)
PLAYERS = (["pw-play"], ["paplay"], ["aplay", "-q"])


def make_beep_wav(path: Path, sample_rate: int = 22050) -> Path:
    """「ピッ、ポッ」と 2 音鳴るビープ音の WAV ファイルを作る(初回だけ)。"""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = bytearray()
    for freq, dur in ((880, 0.18), (0, 0.06), (660, 0.25)):
        n = int(sample_rate * dur)
        for i in range(n):
            # 端を少しずつ大きく・小さくしてプツッという音を防ぐ
            env = min(1.0, i / 300, (n - i) / 300)
            v = 0.4 * env * math.sin(2 * math.pi * freq * i / sample_rate) if freq else 0.0
            frames += struct.pack("<h", int(v * 32767))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(bytes(frames))
    return path


class SoundAlert:
    def __init__(self, sound_file: str = "", command: str = "", cache_dir: Path = Path(".")):
        self.sound = Path(sound_file).expanduser() if sound_file else make_beep_wav(
            cache_dir / "beep.wav")
        self.player = self._find_player(command)
        self._proc: Optional[subprocess.Popen] = None

    @staticmethod
    def _find_player(command: str) -> Optional[list[str]]:
        if command:
            args = shlex.split(command)
            return args if shutil.which(args[0]) else None
        for args in PLAYERS:
            if shutil.which(args[0]):
                return list(args)
        return None

    def describe(self) -> str:
        if self.player:
            return f"{' '.join(self.player)} で {self.sound} を再生"
        return "再生コマンドが見つからないため、端末のベル音で代用"

    def play(self) -> None:
        """音を鳴らす。再生の終わりは待たない(その間も検知を止めないため)。"""
        if self._proc is not None and self._proc.poll() is None:
            return  # まだ前の音が鳴っている
        if self.player and self.sound.exists():
            try:
                self._proc = subprocess.Popen(self.player + [str(self.sound)],
                                              stdout=subprocess.DEVNULL,
                                              stderr=subprocess.DEVNULL)
                return
            except OSError:
                pass
        # 最後の手段: 端末のベル(端末の設定によっては鳴りません)
        sys.stdout.write("\a")
        sys.stdout.flush()
