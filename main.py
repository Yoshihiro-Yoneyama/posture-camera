"""姿勢検知カメラアプリの入口。

    python main.py calibrate [--preview]   良い姿勢を基準として記録する
    python main.py run [--preview]         姿勢を見張り、崩れたら音で知らせる
    python main.py run --log               角度を logs/ に CSV で記録しながら見張る
    python main.py analyze-log logs/angles-….csv  記録した角度のずれの分布を見る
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
    p = sub.add_parser("analyze-log", help="記録した角度のずれの分布を見る")
    p.add_argument("csv", type=Path)
    sub.add_parser("stop", help="動いている見張りを止める")
    sub.add_parser("test-sound", help="通知音だけ鳴らす")
    args = parser.parse_args()

    from posture import app  # カメラや MediaPipe を読み込むので、エラーを通知できるようここで読む

    if args.command == "stop":
        app.stop()  # 止めるだけなら設定ファイルは要らない
        return
    if args.command == "analyze-log":
        app.analyze_log(args.csv)
        return
    cfg = app.load_config(args.config)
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
