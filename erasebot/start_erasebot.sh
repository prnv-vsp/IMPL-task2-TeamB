#!/usr/bin/env bash
# Start EraseBot Studio in the background and open it in the browser.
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
up() { curl -s -o /dev/null "$URL"; }

if up; then
    xdg-open "$URL" >/dev/null 2>&1 &
    exit 0
fi
if [ ! -x .venv/bin/streamlit ]; then
    notify-send "EraseBot Studio" "First start: installing, this takes a minute..." 2>/dev/null || true
    { python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt; } >>"$LOG" 2>&1 \
        || fail "Install failed, see erasebot/$LOG"
fi
echo "=== $(date) start on port $PORT" >>"$LOG"
nohup setsid .venv/bin/streamlit run app/streamlit_app.py --server.port "$PORT" --server.headless true \
    >>"$LOG" 2>&1 < /dev/null &
for _ in $(seq 60); do
    sleep 0.5
    if up; then
        xdg-open "$URL" >/dev/null 2>&1 &
        echo "EraseBot Studio runs on $URL (stop it with ./stop_erasebot.sh)"
        exit 0
    fi
done
fail "EraseBot Studio did not start, see erasebot/$LOG"
