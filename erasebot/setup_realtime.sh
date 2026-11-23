#!/usr/bin/env bash
# One-time setup on the robot PC: real-time permissions (Franka's docs) and the CPU governor 'performance'.
# Run with sudo, then log out and in.
#   sudo ./setup_realtime.sh
# Afterwards `ulimit -r` prints 99. Needs a PREEMPT_RT kernel to be useful: uname -v | grep PREEMPT_RT
set -e
USER_NAME="${SUDO_USER:-$USER}"
groupadd -f realtime
usermod -aG realtime "$USER_NAME"
LIMITS=/etc/security/limits.conf
grep -q '^@realtime - rtprio' "$LIMITS" || echo '@realtime - rtprio 99' >> "$LIMITS"
grep -q '^@realtime - memlock' "$LIMITS" || echo '@realtime - memlock unlimited' >> "$LIMITS"
# CPU governor 'performance' on every core, now and after every reboot (it resets to powersave otherwise).
# Yash's bring-up: with powersave the 1 kHz loop broke off (communication_constraints_violation).
cat > /etc/systemd/system/cpu-performance.service <<'UNIT'
[Unit]
Description=CPU governor performance (Franka FR3 1 kHz control loop)
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/bin/sh -c 'for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > "$g"; done'
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now cpu-performance.service >/dev/null 2>&1 \
    && echo "CPU governor: performance (now and after reboots): $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)" \
    || echo "WARNING: could not set the CPU governor (no cpufreq?)"
echo "Done: $USER_NAME is in the realtime group. Log out and in, then check: ulimit -r (expect 99)."
uname -v | grep -q PREEMPT_RT && echo "Kernel: PREEMPT_RT ok." || echo "WARNING: this kernel is not PREEMPT_RT (uname -v)."
