#!/usr/bin/env bash
# Start EraseBot Studio in the background and open it in the browser.
# Already running: restarts it if the code changed since it started (e.g. after git pull), else just opens it.
#   ./start_erasebot.sh --restart     always restart
# First start: creates .venv and installs requirements. Log: logs/streamlit.log. Stop: ./stop_erasebot.sh
cd "$(dirname "$(readlink -f "$0")")" || exit 1
PORT="${ERASEBOT_PORT:-8501}"
URL="http://localhost:$PORT"
LOG=logs/streamlit.log
mkdir -p logs

fail() {
    echo "$1" >&2
    notify-send "EraseBot Studio" "$1" 2>/dev/null || true
    exit 1
}
up() { (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; }      # no curl needed

STAMP=logs/server.started
code_changed() {         # any app file newer than the running server's start?
    [ ! -f "$STAMP" ] && return 0
    [ -n "$(find app erasebot ../impedance_sim config -newer "$STAMP" \( -name '*.py' -o -name '*.html' -o -name '*.yaml' -o -name '*.json' \) -print -quit 2>/dev/null)" ]
}
if up; then
    if [ "$1" = "--restart" ] || code_changed; then
        why="the code changed since it started"; [ "$1" = "--restart" ] && why="--restart"
        echo "Restarting EraseBot Studio ($why)..."
        PORT="$PORT" ./stop_erasebot.sh >/dev/null
        for _ in $(seq 20); do up || break; sleep 0.25; done
    else
        xdg-open "$URL" >/dev/null 2>&1 &
        echo "EraseBot Studio already runs on $URL (no code changes; ./start_erasebot.sh --restart to restart)"
        exit 0
    fi
fi
if [ ! -x .venv/bin/streamlit ]; then
    echo "First start: creating .venv and installing requirements (a few minutes)..."
    notify-send "EraseBot Studio" "First start: installing, this takes a few minutes..." 2>/dev/null || true
    python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
        || fail "Python 3.10 or newer is needed (python3 --version)."
    rm -rf .venv
    python3 -m venv .venv >>"$LOG" 2>&1 \
        || fail "Could not create .venv: install it with  sudo apt install python3-venv  (see erasebot/$LOG)"
    .venv/bin/pip install -q --upgrade pip >>"$LOG" 2>&1
    .venv/bin/pip install -r requirements.txt >>"$LOG" 2>&1 \
        || { tail -15 "$LOG" >&2; fail "Installing the UI requirements failed (last lines of erasebot/$LOG above)"; }
    missing=""
    for pkg in $(grep -v '^\s*#' requirements-robot.txt | grep -v '^\s*$'); do
        echo "  optional: $pkg"
        .venv/bin/pip install "$pkg" >>"$LOG" 2>&1 || missing="$missing $pkg"
    done
    if [ -n "$missing" ]; then
        echo "WARNING: not installed:$missing (see erasebot/$LOG). The app starts without them:" >&2
        echo "  pyrealsense2 = real camera, mujoco = simulation, pylibfranka = real robot." >&2
    fi
fi
echo "=== $(date) start on port $PORT" >>"$LOG"
touch "$STAMP"
nohup setsid .venv/bin/streamlit run app/streamlit_app.py --server.port "$PORT" --server.headless true \
    >>"$LOG" 2>&1 < /dev/null &
for _ in $(seq 90); do
    sleep 0.5
    if up; then
        xdg-open "$URL" >/dev/null 2>&1 &
        echo "EraseBot Studio runs on $URL (stop it with ./stop_erasebot.sh)"
        exit 0
    fi
done
tail -15 "$LOG" >&2
fail "EraseBot Studio did not start (last lines of erasebot/$LOG above)"
