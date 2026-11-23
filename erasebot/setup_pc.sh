#!/usr/bin/env bash
# One-time setup of a fresh PC (e.g. the robot's interface PC) for EraseBot Studio.
#
#   cd erasebot && ./setup_pc.sh            # asks for the sudo password only if system packages are missing
#
# 1. system packages (apt): python3-venv, python3-pip, git - only the missing ones
# 2. .venv with the UI packages (requirements.txt) - must work
# 3. robot / camera / simulation packages (requirements-robot.txt) one by one - the app also runs without them
# 4. a check of what works, and the double-click launcher
# Run it again any time: it skips what is already there. ./setup_pc.sh --fresh rebuilds the .venv.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
LOG=logs/setup.log
mkdir -p logs
: > "$LOG"
ok()   { echo "  [ok]   $*"; }
warn() { echo "  [warn] $*"; }
die()  { echo "  [FAIL] $*"; echo "Details: erasebot/$LOG"; exit 1; }

echo "== 1/4 System"
PY="${PYTHON:-python3}"                        # PYTHON=/path/to/python3.x ./setup_pc.sh to pick one
command -v $PY >/dev/null || die "python3 is not installed: sudo apt install python3"
$PY -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
    || die "Python $($PY -V 2>&1 | cut -d' ' -f2) is too old: 3.10 or newer is needed (Ubuntu 22.04 has 3.10)."
ok "$($PY -V)"
need=""
$PY -c 'import ensurepip, venv' 2>/dev/null || need="$need python3-venv"
$PY -m pip --version >/dev/null 2>&1 || need="$need python3-pip"
command -v git >/dev/null || need="$need git"
if [ -n "$need" ]; then
    echo "  installing:$need (needs your sudo password)"
    if sudo apt-get update >>"$LOG" 2>&1 && sudo apt-get install -y $need >>"$LOG" 2>&1; then
        ok "installed$need"
    else
        warn "could not install$need with apt (no sudo?)"
    fi
fi

echo "== 2/4 Python environment (.venv)"
[ "$1" = "--fresh" ] && rm -rf .venv
if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c 'import sys' 2>/dev/null; then
    rm -rf .venv
    if ! $PY -m venv .venv >>"$LOG" 2>&1; then
        warn "python3 -m venv failed, trying virtualenv without sudo"
        $PY -m pip install --user -q virtualenv >>"$LOG" 2>&1 && $PY -m virtualenv .venv >>"$LOG" 2>&1 \
            || die "Could not create .venv. Ask an admin for:  sudo apt install python3-venv"
    fi
fi
ok ".venv ($(.venv/bin/python -V))"
PYTAG="py$(.venv/bin/python -c 'import sys; print(f"{sys.version_info[0]}{sys.version_info[1]}")')"
PIPX=""
if [ -d "offline_wheels/$PYTAG" ]; then                 # made with make_offline_bundle.sh on a PC with internet
    PIPX="--no-index --find-links offline_wheels/$PYTAG"
    ok "installing offline from offline_wheels/$PYTAG"
fi
.venv/bin/python -m pip install -q $PIPX --upgrade pip >>"$LOG" 2>&1
echo "  installing the UI packages (a minute)..."
.venv/bin/python -m pip install $PIPX -r requirements.txt >>"$LOG" 2>&1 \
    || { tail -5 "$LOG"; die "UI packages failed (the lines above say why). No internet on this PC? Either connect it (Wi-Fi / proxy:
         export https_proxy=http://PROXY:PORT), or on a PC with internet run  ./make_offline_bundle.sh $(.venv/bin/python -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')
         and copy erasebot/offline_wheels/$PYTAG here (USB stick), then run ./setup_pc.sh again."; }
ok "UI packages"

echo "== 3/4 Robot, camera, simulation (optional)"
for pkg in $(grep -v '^\s*#' requirements-robot.txt | grep -v '^\s*$'); do
    if .venv/bin/python -m pip install $PIPX "$pkg" >>"$LOG" 2>&1; then ok "$pkg"; else warn "$pkg not installed"; fi
done

echo "== 4/4 Check"
.venv/bin/python - <<'EOF'
import os, sys
sys.path.insert(0, ".")
def check(name, fn):
    try:
        print(f"  [ok]   {name}: {fn() or 'ok'}")
    except Exception as e:                       # noqa: BLE001
        print(f"  [warn] {name}: {type(e).__name__}: {e}")
check("UI", lambda: __import__("streamlit").__version__ and "streamlit " + __import__("streamlit").__version__)
def cam():
    import pyrealsense2 as rs
    n = len(rs.context().query_devices())
    return f"{n} RealSense camera(s) found" if n else "pyrealsense2 ok, no camera plugged in"
check("camera", cam)
def sim():
    from erasebot.robot import link
    link.sim_robot_class()
    return "MuJoCo + FR3 models ok"
check("simulation", sim)
check("robot library", lambda: "pylibfranka ok" if __import__("pylibfranka") else "")
rt = "PREEMPT_RT" in os.uname().version
import resource
rtprio = resource.getrlimit(resource.RLIMIT_RTPRIO)[0]
print(f"  [{'ok' if rt and rtprio > 0 else 'warn'}]   real-time: kernel {'PREEMPT_RT' if rt else 'NOT real-time'}, "
      f"rtprio limit {rtprio}" + ("" if rt and rtprio > 0 else "  (see setup_realtime.sh)"))
EOF
if [ ! -d "$HOME/franka_models/mujoco_menagerie/franka_fr3" ]; then
    echo "  For the simulation, get the robot models once (needs git):"
    echo "    mkdir -p ~/franka_models && cd ~/franka_models && git clone --depth 1 --filter=blob:none --sparse \\"
    echo "      https://github.com/google-deepmind/mujoco_menagerie.git && cd mujoco_menagerie && \\"
    echo "      git sparse-checkout set franka_fr3 franka_emika_panda"
fi
./install_launcher.sh >/dev/null 2>&1 && ok "launcher: double-click erasebot/EraseBot.desktop, or ./start_erasebot.sh"
echo "Done. Start:  ./start_erasebot.sh   (http://localhost:8501)"
