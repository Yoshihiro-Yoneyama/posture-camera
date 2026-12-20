#!/usr/bin/env bash
# アプリ一覧(GNOME の「アプリを表示」)に、姿勢チェックの起動・停止・基準記録のランチャーを登録します。
#
#   bash scripts/install-launcher.sh               ランチャーを登録する
#   bash scripts/install-launcher.sh --autostart   さらに、ログイン時に自動で起動する
#   bash scripts/install-launcher.sh --uninstall   登録したものをすべて消す
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"   # このスクリプトの 1 つ上 = アプリのフォルダ
PY="$APP_DIR/.venv/bin/python"                # README の手順で作った仮想環境の Python
DEST="$HOME/.local/share/applications"        # 自分のユーザー用のランチャー置き場(sudo 不要)
AUTOSTART="$HOME/.config/autostart"           # ここに置いたランチャーはログイン時に起動される

if [ "${1:-}" = "--uninstall" ]; then
  rm -f "$DEST"/posture-camera*.desktop "$AUTOSTART"/posture-camera.desktop
  command -v update-desktop-database >/dev/null && update-desktop-database "$DEST" || true
  echo "ランチャーを削除しました。"
  exit 0
fi

if [ ! -x "$PY" ]; then
  echo "仮想環境が見つかりません: $PY"
  echo "README の「セットアップ」で .venv を作ってから、もう一度実行してください。"
  exit 1
fi

mkdir -p "$DEST"
RUN="\"$PY\" \"$APP_DIR/main.py\""

cat > "$DEST/posture-camera.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=姿勢チェック
Comment=横から見た姿勢を見張って、猫背が続いたら音で知らせます
Exec=$RUN run
Path=$APP_DIR
Icon=camera-web
Terminal=false
Categories=Utility;
Actions=pause;resume;preview;calibrate;stop;

[Desktop Action pause]
Name=一時停止
Exec=$RUN pause

[Desktop Action resume]
Name=再開
Exec=$RUN resume

[Desktop Action stop]
Name=停止
Exec=$RUN stop

[Desktop Action calibrate]
Name=基準姿勢を記録
Exec=$RUN calibrate --preview

[Desktop Action preview]
Name=映像を見ながら起動
Exec=$RUN run --preview
DESKTOP

cat > "$DEST/posture-camera-stop.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=姿勢チェックを停止
Comment=動いている姿勢チェックを止めます
Exec=$RUN stop
Path=$APP_DIR
Icon=process-stop
Terminal=false
Categories=Utility;
DESKTOP

cat > "$DEST/posture-camera-calibrate.desktop" <<DESKTOP
[Desktop Entry]
Type=Application
Name=姿勢チェックの基準を記録
Comment=良い姿勢を基準として記録し直します
Exec=$RUN calibrate --preview
Path=$APP_DIR
Icon=camera-web
Terminal=false
Categories=Utility;
DESKTOP

command -v update-desktop-database >/dev/null && update-desktop-database "$DEST" || true
echo "ランチャーを登録しました: 姿勢チェック / 姿勢チェックを停止 / 姿勢チェックの基準を記録"

if [ "${1:-}" = "--autostart" ]; then
  mkdir -p "$AUTOSTART"
  cp "$DEST/posture-camera.desktop" "$AUTOSTART/posture-camera.desktop"
  echo "ログイン時に自動で起動するようにしました(やめるときは --uninstall か、$AUTOSTART/posture-camera.desktop を消す)。"
fi
