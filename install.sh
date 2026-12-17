#!/usr/bin/env bash
set -euo pipefail

INSTALL_DIR="${HUSHTYPE_DIR:-$HOME/hushtype}"
BIN_DIR="$HOME/.local/bin"

echo "Installing HushType into $INSTALL_DIR ..."
mkdir -p "$INSTALL_DIR" "$BIN_DIR"

# Copy files if run from a cloned repo
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "$SCRIPT_DIR" != "$INSTALL_DIR" ]; then
  cp "$SCRIPT_DIR"/*.py "$SCRIPT_DIR/requirements.txt" "$SCRIPT_DIR/vocab.example.txt" "$INSTALL_DIR/"
fi
[ ! -f "$INSTALL_DIR/vocab.txt" ] && cp "$INSTALL_DIR/vocab.example.txt" "$INSTALL_DIR/vocab.txt"

# Create Python 3.11/3.12 virtualenv
PY_BIN="$(command -v python3.12 || command -v python3.11 || command -v python3)"
"$PY_BIN" -m venv "$INSTALL_DIR/.venv"
"$INSTALL_DIR/.venv/bin/pip" install --upgrade pip
"$INSTALL_DIR/.venv/bin/pip" install -r "$INSTALL_DIR/requirements.txt"

# Create CLI launchers
cat <<LAUNCH > "$BIN_DIR/hushtype"
#!/usr/bin/env bash
pkill -f "$INSTALL_DIR/menubar_app.py" 2>/dev/null || true
sleep 0.3
HF_HUB_DISABLE_XET=1 nohup "$INSTALL_DIR/.venv/bin/python" "$INSTALL_DIR/menubar_app.py" >/tmp/hushtype.log 2>/tmp/hushtype.err &
echo "HushType started. Look for 🎙️ in your top menu bar."
LAUNCH

cat <<LAUNCH > "$BIN_DIR/hushtype-enroll"
#!/usr/bin/env bash
exec "$INSTALL_DIR/.venv/bin/python" "$INSTALL_DIR/enroll_voice.py" "\$@"
LAUNCH

cat <<LAUNCH > "$BIN_DIR/hushtype-record"
#!/usr/bin/env bash
exec "$INSTALL_DIR/.venv/bin/python" "$INSTALL_DIR/record_dataset.py" "\$@"
LAUNCH

chmod +x "$BIN_DIR/hushtype" "$BIN_DIR/hushtype-enroll" "$BIN_DIR/hushtype-record"

echo ""
echo "✅ HushType installed!"
echo "Make sure ~/.local/bin is in your PATH, then run:"
echo "  hushtype          # Start menu-bar app (tap/hold Right Option to whisper)"
echo "  hushtype-enroll   # Optional: enroll your voiceprint (~2 min) to ignore other voices"
echo ""
echo "First run downloads local Parakeet-TDT-0.6B (~450 MB). Grant Terminal Accessibility + Input Monitoring + Microphone permissions when prompted."
