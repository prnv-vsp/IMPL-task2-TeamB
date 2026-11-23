#!/usr/bin/env bash
# One-time setup on the robot PC (Franka's documented real-time permissions): run with sudo, then log out and in.
#   sudo ./setup_realtime.sh
# Afterwards `ulimit -r` prints 99. Needs a PREEMPT_RT kernel to be useful: uname -v | grep PREEMPT_RT
set -e
USER_NAME="${SUDO_USER:-$USER}"
groupadd -f realtime
usermod -aG realtime "$USER_NAME"
LIMITS=/etc/security/limits.conf
grep -q '^@realtime - rtprio' "$LIMITS" || echo '@realtime - rtprio 99' >> "$LIMITS"
grep -q '^@realtime - memlock' "$LIMITS" || echo '@realtime - memlock unlimited' >> "$LIMITS"
echo "Done: $USER_NAME is in the realtime group. Log out and in, then check: ulimit -r (expect 99)."
uname -v | grep -q PREEMPT_RT && echo "Kernel: PREEMPT_RT ok." || echo "WARNING: this kernel is not PREEMPT_RT (uname -v)."
