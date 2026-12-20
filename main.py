"""姿勢検知カメラアプリの入口。

    python main.py calibrate [--preview]   良い姿勢を基準として記録する
    python main.py run [--preview]         姿勢を見張り、崩れたら音で知らせる
    python main.py run --log               角度を logs/ に CSV で記録しながら見張る
    python main.py analyze-log [--days 7] [--apply]  数日分の記録を集計し、しきい値を提案する
    python main.py pause / resume          動いている見張りを一時停止・再開する
    python main.py check-image 画像 [--out 出力画像]   1 枚の画像で角度を確かめる
    python main.py stop                    動いている見張りを止める
    python main.py test-sound              通知音だけ鳴らしてみる
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# どこから実行しても posture パッケージを読めるようにする
sys.path.insert(0, str(Path(__file__).resolve().parent))

from posture.session import notify  # noqa: E402  (軽いモジュールなので先に読む)

ROOT = Path(__file__).resolve().parent
ERROR_LOG = ROOT / "error.log"


def main() -> None:
    """ランチャーから起動すると端末が無いので、エラーは通知と error.log で知らせる。"""
    try:
        _main()
    except KeyboardInterrupt:
        pass
    except SystemExit as e:
        # sys.exit("メッセージ") で終わったときは、その文を通知する
        if isinstance(e.code, str):
            notify("姿勢チェックを開始できませんでした", e.code)
            raise SystemExit(1)
        raise
    except Exception:
        import traceback
        detail = traceback.format_exc()
        ERROR_LOG.write_text(detail)
        last = detail.strip().splitlines()[-1]
        notify("姿勢チェックでエラーが起きました", f"{last}(詳しくは {ERROR_LOG})")
        sys.stderr.write(detail)
        raise SystemExit(1)


def _main() -> None:
    parser = argparse.ArgumentParser(description="横から見た姿勢を見張って、猫背が続いたら音で知らせます")
    parser.add_argument("--config", type=Path, help="設定ファイル(省略時は config.toml。無ければ config.example.toml から作る)")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("calibrate", "良い姿勢を基準として記録する"),
                            ("run", "姿勢を見張り、崩れたら音で知らせる")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--preview", action="store_true", help="カメラ映像と判定を画面に表示する")
        if name == "run":
            p.add_argument("--log", action="store_true", help="角度を logs/ に CSV で記録する(起動ごとに 1 ファイル)")
    p = sub.add_parser("check-image", help="1 枚の画像で角度を確かめる")
    p.add_argument("image", type=Path)
    p.add_argument("--out", type=Path, help="線を描いた画像の保存先")
    p = sub.add_parser("analyze-log", help="数日分の記録を集計し、しきい値を提案する")
    p.add_argument("paths", type=Path, nargs="*",
                   help="記録のファイルかフォルダ(省略時は logs/ の全部)")
    p.add_argument("--days", type=float, help="直近の何日分を使うか(省略時は全部)")
    p.add_argument("--target", type=float, default=4.0,
                   help="1 時間に何回まで鳴ってよいか(初期値 4)。この回数以下でいちばん厳しい値を提案します")
    p.add_argument("--apply", action="store_true", help="提案した値を config.toml に書き込む")
    sub.add_parser("stop", help="動いている見張りを止める")
    sub.add_parser("pause", help="動いている見張りを一時停止する(カメラも止まる)")
    sub.add_parser("resume", help="一時停止した見張りを再開する")
    sub.add_parser("test-sound", help="通知音だけ鳴らす")
    args = parser.parse_args()

    from posture import app  # カメラや MediaPipe を読み込むので、エラーを通知できるようここで読む

    if args.command == "stop":
        app.stop()  # 止めるだけなら設定ファイルは要らない
        return
    if args.command in ("pause", "resume"):
        app.pause(resume=args.command == "resume")
        return
    cfg = app.load_config(args.config)
    if args.command == "analyze-log":
        app.analyze_logs(cfg, args.paths, args.days, args.target, args.apply,
                         args.config or app.CONFIG_PATH)
        return
    if args.command == "calibrate":
        app.calibrate(cfg, args.preview)
    elif args.command == "run":
        app.run(cfg, args.preview, args.log)
    elif args.command == "check-image":
        app.check_image(cfg, args.image, args.out)
    elif args.command == "test-sound":
        app.test_sound(cfg)


if __name__ == "__main__":
    main()
