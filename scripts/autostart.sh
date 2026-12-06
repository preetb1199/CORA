#!/usr/bin/env bash
# Make the study survive logout/reboot/crashes.
#   bash scripts/autostart.sh install   configs/final.yaml   # macOS: LaunchAgent (starts now + at every login)
#   bash scripts/autostart.sh uninstall configs/final.yaml
# Linux fallback: a crontab @reboot entry + immediate nohup start.
set -euo pipefail
ACTION="${1:-install}"; CONFIG="${2:-configs/final.yaml}"
cd "$(dirname "$0")/.."
ROOTDIR="$(pwd)"
PY="$ROOTDIR/.venv/bin/python"; [ -x "$PY" ] || PY="$(command -v python3)"
NAME=$("$PY" -c "import yaml;print(yaml.safe_load(open('$CONFIG'))['name'])")
LABEL="com.cora.study.$NAME"
mkdir -p "results/$NAME"
if [[ "$(uname)" == "Darwin" ]]; then
  PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
  if [[ "$ACTION" == "uninstall" ]]; then
    launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || launchctl unload "$PLIST" 2>/dev/null || true
    rm -f "$PLIST"; echo "Autostart removed ($LABEL)"; exit 0
  fi
  mkdir -p "$HOME/Library/LaunchAgents"
  cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array>
    <string>/usr/bin/caffeinate</string><string>-dims</string>
    <string>$PY</string><string>$ROOTDIR/scripts/supervise.py</string><string>--config</string><string>$CONFIG</string>
  </array>
  <key>WorkingDirectory</key><string>$ROOTDIR</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ThrottleInterval</key><integer>120</integer>
  <key>ProcessType</key><string>Background</string>
  <key>StandardOutPath</key><string>$ROOTDIR/results/$NAME/supervisor.log</string>
  <key>StandardErrorPath</key><string>$ROOTDIR/results/$NAME/supervisor.log</string>
  <key>EnvironmentVariables</key><dict><key>PATH</key><string>$ROOTDIR/.tools/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string></dict>
</dict></plist>
PL
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
  launchctl bootstrap "gui/$(id -u)" "$PLIST" 2>/dev/null || launchctl load "$PLIST"
  echo "Autostart installed and started ($LABEL). It restarts after crashes, logout and reboot until the study finishes."
else
  ENTRY="@reboot cd $ROOTDIR && nohup $PY scripts/supervise.py --config $CONFIG >> results/$NAME/supervisor.log 2>&1 # $LABEL"
  if [[ "$ACTION" == "uninstall" ]]; then
    (crontab -l 2>/dev/null | grep -v "# $LABEL") | crontab - 2>/dev/null || true; echo "Autostart removed"; exit 0
  fi
  if (crontab -l 2>/dev/null | grep -v "# $LABEL"; echo "$ENTRY") | crontab - 2>/dev/null; then
    REBOOT="with @reboot autostart"
  else
    REBOOT="(no crontab: after a reboot re-run this script)"
  fi
  nohup "$PY" scripts/supervise.py --config "$CONFIG" >> "results/$NAME/supervisor.log" 2>&1 < /dev/null &
  echo "Started supervisor (pid $!) $REBOOT."
fi
