"""数日分の角度の記録から、しきい値(neck_margin_deg / torso_margin_deg)を決める手助け。

考え方:
1. 記録には、推定のたびの「基準からのずれ」(neck_dev / torso_dev)が残っています。
2. その記録を、いろいろなしきい値で「もしこの設定だったら何回鳴ったか」を再生(リプレイ)して数えます。
   鳴らす条件は本番と同じ(hold_seconds 続いたら鳴る、cooldown_seconds は鳴らさない、ヒステリシスあり)です。
3. 首と胴体のしきい値は、それぞれ自分のずれの分布の同じ割合(例: 85% 点)にそろえます。
   こうすると、首と胴体のどちらか片方だけが厳しすぎることを防げます。
4. 「1 時間あたりの回数が目標以下」になる中で、いちばん厳しい(小さい)しきい値を提案します。

カメラや OpenCV は使わない純粋な計算なので、テストで確かめられます。
"""
from __future__ import annotations

import csv
import re
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Sequence

from .geometry import PostureMonitor, is_bad_from_devs, summarize

# これより間があいたら、別の区切り(起動し直し・ロック・一時停止など)とみなす
GAP_SECONDS = 10.0
# 推定 1 回が表す時間の上限(離席中は 5 秒おきなので、それ以上は数えない)
MAX_STEP_SECONDS = 5.0
# 小さすぎるしきい値はカメラの推定のぶれだけで鳴ってしまうので、これより下は提案しない
MIN_NECK_MARGIN = 4.0
MIN_TORSO_MARGIN = 3.0


@dataclass(frozen=True)
class Row:
    t: float                    # 時刻(秒)
    present: bool               # 人が見えていたか
    neck_dev: Optional[float]
    torso_dev: Optional[float]


def _parse_time(row: dict) -> Optional[float]:
    if row.get("ts"):
        try:
            return float(row["ts"])
        except ValueError:
            pass
    try:  # 古い記録には ts 列が無く、秒単位の時刻だけがある
        return datetime.strptime(row["time"], "%Y-%m-%d %H:%M:%S").timestamp()
    except (KeyError, ValueError):
        return None


def _f(v: Optional[str]) -> Optional[float]:
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def read_log(path: Path) -> list[Row]:
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            t = _parse_time(r)
            if t is None:
                continue
            neck = _f(r.get("neck_dev"))
            rows.append(Row(t, r.get("state") in ("good", "bad") and neck is not None,
                            neck, _f(r.get("torso_dev"))))
    return rows


def find_logs(paths: Sequence[Path], since: Optional[float] = None) -> list[Path]:
    """ファイルかフォルダのリストから、angles-*.csv を集める(since より古いものは除く)。"""
    found = []
    for p in paths:
        if p.is_dir():
            found.extend(sorted(p.glob("angles-*.csv")))
        elif p.exists():
            found.append(p)
    if since is not None:
        found = [p for p in found if p.stat().st_mtime >= since]
    return sorted(set(found))


def split_segments(rows: Sequence[Row], gap: float = GAP_SECONDS) -> list[list[Row]]:
    """間があいたところで区切る。区切りをまたいで「悪い姿勢が続いた」と数えないため。"""
    segments: list[list[Row]] = []
    for r in sorted(rows, key=lambda r: r.t):
        if not segments or r.t - segments[-1][-1].t > gap:
            segments.append([])
        segments[-1].append(r)
    return segments


@dataclass(frozen=True)
class ReplayResult:
    alerts: int
    present_seconds: float   # 人が見えていた時間
    bad_seconds: float       # そのうち「悪い姿勢」と判定された時間

    @property
    def alerts_per_hour(self) -> float:
        return self.alerts / (self.present_seconds / 3600) if self.present_seconds else 0.0

    @property
    def bad_ratio(self) -> float:
        return self.bad_seconds / self.present_seconds if self.present_seconds else 0.0


@dataclass(frozen=True)
class JudgeParams:
    neck_margin: float
    torso_margin: float
    use_torso: bool = True
    hysteresis: float = 3.0
    hold: float = 5.0
    cooldown: float = 30.0
    grace: float = 2.0


def replay(segments: Sequence[Sequence[Row]], p: JudgeParams) -> ReplayResult:
    """記録を、指定したしきい値で判定し直して、鳴る回数と悪い姿勢の時間を数える。"""
    alerts = 0
    present = bad = 0.0
    for seg in segments:
        monitor = PostureMonitor(p.hold, p.cooldown, p.grace)
        was_bad = False
        for i, r in enumerate(seg):
            step = min(MAX_STEP_SECONDS, seg[i + 1].t - r.t) if i + 1 < len(seg) else 0.0
            if not r.present:
                was_bad = False
                monitor.update(r.t, None)
                continue
            is_bad = is_bad_from_devs(r.neck_dev, r.torso_dev, p.neck_margin, p.torso_margin,
                                      p.use_torso, was_bad, p.hysteresis)
            was_bad = is_bad
            if monitor.update(r.t, is_bad):
                alerts += 1
            present += step
            if is_bad:
                bad += step
    return ReplayResult(alerts, present, bad)


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    return sorted_vals[min(len(sorted_vals) - 1, int(round(q / 100 * (len(sorted_vals) - 1))))]


def _round_half(v: float) -> float:
    return round(v * 2) / 2


@dataclass(frozen=True)
class Candidate:
    percentile: float
    neck_margin: float
    torso_margin: Optional[float]
    result: ReplayResult


def margins_at(neck: Sequence[float], torso: Sequence[float], q: float) -> tuple[float, Optional[float]]:
    """ずれの分布の q% 点を、首・胴体それぞれのしきい値にする(0.5° 刻み・下限あり)。"""
    nm = max(MIN_NECK_MARGIN, _round_half(_percentile(neck, q)))
    tm = max(MIN_TORSO_MARGIN, _round_half(_percentile(torso, q))) if torso else None
    return nm, tm


@dataclass(frozen=True)
class Suggestion:
    best: Optional[Candidate]       # 目標を満たす中でいちばん厳しいもの
    table: list[Candidate]          # 参考に見せる候補(厳しい順)
    current: ReplayResult           # 今の設定だったらどうだったか


def suggest(segments: Sequence[Sequence[Row]], base: JudgeParams,
            target_per_hour: float) -> Suggestion:
    """目標の回数(1 時間あたり)以下で鳴る、いちばん厳しいしきい値を探す。"""
    rows = [r for seg in segments for r in seg if r.present]
    neck = sorted(r.neck_dev for r in rows)
    torso = sorted(r.torso_dev for r in rows if r.torso_dev is not None) if base.use_torso else []
    current = replay(segments, base)
    if not neck:
        return Suggestion(None, [], current)

    cache: dict[float, Candidate] = {}

    def evaluate(q: float) -> Candidate:
        if q not in cache:
            nm, tm = margins_at(neck, torso, q)
            params = JudgeParams(nm, tm if tm is not None else base.torso_margin, base.use_torso,
                                 base.hysteresis, base.hold, base.cooldown, base.grace)
            cache[q] = Candidate(q, nm, tm, replay(segments, params))
        return cache[q]

    # しきい値を大きくするほど鳴る回数は減るので、0.5% 刻みで二分探索する(全部試すと遅いため)
    steps = [50 + 0.5 * i for i in range(100)]   # 50%〜99.5%
    lo, hi = 0, len(steps) - 1
    best = None
    if evaluate(steps[hi]).result.alerts_per_hour <= target_per_hour:
        while lo < hi:
            mid = (lo + hi) // 2
            if evaluate(steps[mid]).result.alerts_per_hour <= target_per_hour:
                hi = mid
            else:
                lo = mid + 1
        best = evaluate(steps[lo])
    table_qs = [70.0, 80.0, 90.0, 95.0, 99.0]
    if best:
        table_qs.append(best.percentile)
    table = sorted({evaluate(q).percentile: evaluate(q) for q in table_qs}.values(),
                   key=lambda c: c.percentile)
    return Suggestion(best, table, current)


def update_judge_values(text: str, values: dict[str, float]) -> str:
    """config.toml の文面の [judge] の中の値だけを書き換える(コメントや他の行はそのまま残す)。

    行が無ければ [judge] の最後に足し、[judge] 自体が無ければ末尾に作ります。
    """
    lines = text.splitlines(keepends=True)
    start = end = None
    for i, line in enumerate(lines):
        stripped = line.strip()
        if re.match(r"^\[judge\]\s*(#.*)?$", stripped):
            start = i
        elif start is not None and end is None and re.match(r"^\[.+\]", stripped):
            end = i
    if start is None:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += "\n"
        lines += ["\n", "[judge]\n"]
        start, end = len(lines) - 1, len(lines)
    if end is None:
        end = len(lines)
    remaining = dict(values)
    for i in range(start + 1, end):
        m = re.match(r"^(\s*)([A-Za-z_]+)(\s*=\s*)([^#\n]*?)(\s*#.*)?(\r?\n)?$", lines[i])
        if m and m.group(2) in remaining:
            v = remaining.pop(m.group(2))
            lines[i] = (f"{m.group(1)}{m.group(2)}{m.group(3)}{v:.1f}"
                        f"{m.group(5) or ''}{m.group(6) or ''}")
    if remaining:
        insert_at = end
        while insert_at - 1 > start and not lines[insert_at - 1].strip():
            insert_at -= 1  # [judge] の最後の値のすぐ後ろ(空行の前)に足す
        if lines[insert_at - 1] and not lines[insert_at - 1].endswith("\n"):
            lines[insert_at - 1] += "\n"
        lines[insert_at:insert_at] = [f"{k} = {v:.1f}\n" for k, v in remaining.items()]
    return "".join(lines)


def apply_to_config(config_path: Path, values: dict[str, float]) -> Path:
    """config.toml に書き込む。書く前の中身は config.toml.bak に残す(元に戻せるように)。"""
    backup = config_path.with_name(config_path.name + ".bak")
    shutil.copyfile(config_path, backup)
    config_path.write_text(update_judge_values(config_path.read_text(), values))
    return backup


def prune_logs(log_dir: Path, keep_files: int = 0, keep_days: float = 0,
               max_total_mb: float = 0, now: Optional[float] = None,
               reserve: int = 0) -> list[Path]:
    """古い記録を消して、溜まりすぎないようにする。0 の項目は制限なし。消したファイルを返す。

    reserve: これから新しく作るファイルの数(ファイル数の上限にそれを含めるため)。
    """
    now = time.time() if now is None else now
    files = sorted(log_dir.glob("angles-*.csv"))  # 名前に日時が入っているので、名前順 = 古い順
    removed = []

    def drop(f: Path) -> None:
        try:
            f.unlink()
            removed.append(f)
        except OSError:
            pass

    if keep_days > 0:
        for f in list(files):
            if now - f.stat().st_mtime > keep_days * 86400:
                drop(f)
                files.remove(f)
    if keep_files > 0:
        while files and len(files) + reserve > keep_files:
            drop(files.pop(0))
    if max_total_mb > 0:
        limit = max_total_mb * 1024 * 1024
        sizes = {f: f.stat().st_size for f in files}
        while files and sum(sizes[f] for f in files) > limit:
            drop(files.pop(0))
    return removed


def daily_breakdown(segments: Sequence[Sequence[Row]], p: JudgeParams) -> list[tuple[str, ReplayResult]]:
    """日ごとに、今の設定だったら何回鳴ったかを出す(日によって差があるかを見るため)。"""
    by_day: dict[str, list[list[Row]]] = {}
    for seg in segments:
        current_day = None
        for r in seg:
            day = datetime.fromtimestamp(r.t).strftime("%Y-%m-%d")
            if day != current_day:  # 日付が変わったら(または区切りの最初は)新しい区切りにする
                by_day.setdefault(day, []).append([])
                current_day = day
            by_day[day][-1].append(r)
    return [(day, replay(segs, p)) for day, segs in sorted(by_day.items())]


def distribution(segments: Iterable[Sequence[Row]]) -> tuple[Optional[dict], Optional[dict]]:
    rows = [r for seg in segments for r in seg if r.present]
    return (summarize([r.neck_dev for r in rows]),
            summarize([r.torso_dev for r in rows if r.torso_dev is not None]))
