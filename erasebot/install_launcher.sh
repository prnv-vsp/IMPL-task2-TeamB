#!/usr/bin/env bash
# Create EraseBot.desktop (double-click launcher) for this checkout, here and in the app menu.
# The launcher needs the absolute path, so every teammate runs this once after cloning.
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
write() {
    cat > "$1" <<DESKTOP
[Desktop Entry]
Type=Application
Name=EraseBot Studio
Comment=Draw and erase on the whiteboard with the Franka FR3
Exec="$DIR/start_erasebot.sh"
Icon=applications-graphics
Terminal=false
Categories=Development;
DESKTOP
    chmod +x "$1"
    gio set "$1" metadata::trusted true 2>/dev/null || true
}
write "$DIR/EraseBot.desktop"
mkdir -p "$HOME/.local/share/applications"
write "$HOME/.local/share/applications/erasebot-studio.desktop"
echo "Launcher created: $DIR/EraseBot.desktop (double-click it) and 'EraseBot Studio' in the app menu."
