#!/usr/bin/env bash
# Start EraseBot Studio and open it in the browser. First start: creates .venv and installs requirements.
set -e
cd "$(dirname "$(readlink -f "$0")")"
PORT="${ERASEBOT_PORT:-8501}"
if [ ! -x .venv/bin/streamlit ]; then
    echo "First start: creating .venv and installing requirements (takes a minute)..."
    python3 -m venv .venv
    .venv/bin/pip install -q -r requirements.txt
fi
if curl -s -o /dev/null "http://localhost:$PORT"; then
    echo "EraseBot Studio is already running on port $PORT."
    xdg-open "http://localhost:$PORT" >/dev/null 2>&1 || true
    exit 0
fi
(sleep 3; xdg-open "http://localhost:$PORT" >/dev/null 2>&1 || true) &
echo "EraseBot Studio on http://localhost:$PORT  (close this window or press Ctrl-C to stop it)"
exec .venv/bin/streamlit run app/streamlit_app.py --server.port "$PORT" --server.headless true
