#!/usr/bin/env bash
# Stop the EraseBot Studio server: whatever streamlit serves on the port (from any checkout, however started).
PORT="${ERASEBOT_PORT:-8501}"
stopped=""
pkill -f "streamlit run .*streamlit_app.py.*--server.port $PORT" && stopped=1
if command -v fuser >/dev/null && fuser -s "$PORT/tcp" 2>/dev/null; then       # anything else still on the port
    fuser -k -TERM "$PORT/tcp" >/dev/null 2>&1 && stopped=1
fi
for _ in $(seq 20); do (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null || break; sleep 0.25; done
if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
    command -v fuser >/dev/null && fuser -k -KILL "$PORT/tcp" >/dev/null 2>&1
    sleep 0.5
fi
[ -n "$stopped" ] && echo "Stopped EraseBot Studio on port $PORT." || echo "EraseBot Studio was not running on port $PORT."
