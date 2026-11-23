#!/usr/bin/env bash
# For a PC without internet: download every Python package EraseBot needs, for THAT PC's Python version,
# on a machine with internet. Copy the folder to the PC (USB stick) and run setup_pc.sh there: it installs from it.
#
#   ./make_offline_bundle.sh 3.10          # Python version of the target PC (python3 --version); default 3.10
#   -> offline_wheels/py310/  (copy it into erasebot/ on the target PC, same place)
#
# The download runs with a real Python of that version (fetched with uv if needed): pip only gets the
# version-dependent packages (e.g. exceptiongroup for 3.10) right when it runs on the target version itself.
# Linux x86_64 only (like the lab PCs). pylibfranka's wheels need glibc >= 2.34 (Ubuntu 22.04 or newer).
cd "$(dirname "$(readlink -f "$0")")" || exit 1
VER="${1:-3.10}"
TAG="py${VER/./}"
DEST="offline_wheels/$TAG"
HOST=".venv/bin/python"
[ -x "$HOST" ] || HOST=python3

TPY=$($HOST -m uv python find "$VER" 2>/dev/null)
if [ -z "$TPY" ]; then
    echo "Getting a Python $VER for the download (uv)..."
    $HOST -m pip install -q uv && $HOST -m uv python install "$VER" >/dev/null && TPY=$($HOST -m uv python find "$VER")
fi
[ -n "$TPY" ] || { echo "FAILED: no Python $VER (and uv could not get one)"; exit 1; }
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
"$TPY" -m venv "$TMP/venv" && "$TMP/venv/bin/python" -m pip install -q --upgrade pip || { echo "FAILED: venv"; exit 1; }
PIP=("$TMP/venv/bin/python" -m pip download -q --only-binary=:all: -d "$DEST"
     --platform manylinux_2_34_x86_64 --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64
     --platform manylinux2014_x86_64 --platform manylinux1_x86_64 --platform linux_x86_64)
rm -rf "$DEST"
mkdir -p "$DEST"
echo "Downloading the UI packages for Python $VER into $DEST ..."
"${PIP[@]}" -r requirements.txt || { echo "FAILED: UI packages"; exit 1; }
for pkg in $(grep -v '^\s*#' requirements-robot.txt | grep -v '^\s*$'); do
    if "${PIP[@]}" "$pkg"; then echo "  ok   $pkg"; else echo "  skip $pkg (no wheel for Python $VER)"; fi
done
"${PIP[@]}" pip setuptools wheel >/dev/null 2>&1
echo "Done: $(ls "$DEST" | wc -l) files, $(du -sh "$DEST" | cut -f1)."
echo "Copy the folder 'erasebot/$DEST' to the same place on the target PC, then run ./setup_pc.sh there."
