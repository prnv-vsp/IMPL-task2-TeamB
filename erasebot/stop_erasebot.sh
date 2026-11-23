#!/usr/bin/env bash
# Stop the EraseBot Studio server started by start_erasebot.sh.
PORT="${ERASEBOT_PORT:-8501}"
if pkill -f "streamlit run app/streamlit_app.py --server.port $PORT"; then
    echo "Stopped EraseBot Studio on port $PORT."
else
    echo "EraseBot Studio was not running on port $PORT."
fi
