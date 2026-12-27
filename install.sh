#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${SAIL_REPO_URL:-https://github.com/madhyn/sail.git}"
INSTALL_DIR="${SAIL_HOME:-$HOME/.local/share/sail}"
BIN_DIR="$HOME/.local/bin"

mkdir -p "$BIN_DIR" "$(dirname "$INSTALL_DIR")"

if [ -d "$INSTALL_DIR/.git" ]; then
    echo "[sail] atualizando em $INSTALL_DIR..."
    git -C "$INSTALL_DIR" pull --ff-only
else
    echo "[sail] clonando $REPO_URL..."
    git clone "$REPO_URL" "$INSTALL_DIR"
fi

echo "[sail] criando venv..."
python3 -m venv "$INSTALL_DIR/.venv"
"$INSTALL_DIR/.venv/bin/pip" install -q --upgrade pip
"$INSTALL_DIR/.venv/bin/pip" install -q -e "$INSTALL_DIR"

CMD_NAME="sail"
if command -v sail >/dev/null 2>&1 && ! grep -q "sail_cli" "$(command -v sail)" 2>/dev/null; then
    echo "[sail] 'sail' ja existe no sistema (ex.: Laravel Sail) -> instalando como 'sail-ai'"
    CMD_NAME="sail-ai"
fi

cat > "$BIN_DIR/$CMD_NAME" <<EOF
#!/usr/bin/env bash
exec "$INSTALL_DIR/.venv/bin/python" -m sail_cli.main "\$@"
EOF
chmod +x "$BIN_DIR/$CMD_NAME"

echo "[sail] pronto! execute: $CMD_NAME  (ou: $CMD_NAME --yolo)"
