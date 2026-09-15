#!/usr/bin/env bash
# Install pixi env + enable hand boot-pose systemd unit.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v pixi >/dev/null 2>&1; then
  echo "pixi not found. Installing via official installer..."
  curl -fsSL https://pixi.sh/install.sh | bash
  # shellcheck disable=SC1091
  if [[ -f "${HOME}/.pixi/bin/pixi" ]]; then
    export PATH="${HOME}/.pixi/bin:${PATH}"
  elif [[ -f "${HOME}/.bashrc" ]]; then
    # installer usually appends PATH here
    set +u
    # shellcheck disable=SC1090
    source "${HOME}/.bashrc"
    set -u
    export PATH="${HOME}/.pixi/bin:${PATH}"
  fi
fi

if ! command -v pixi >/dev/null 2>&1; then
  echo "pixi still not on PATH. Open a new shell or: export PATH=\"\$HOME/.pixi/bin:\$PATH\"" >&2
  exit 127
fi

for f in \
  "$ROOT/scripts/boot_hand_pose.sh" \
  "$ROOT/scripts/boot_hand_pose.py" \
  "$ROOT/scripts/install_boot_pose_service.sh"
do
  [[ -f "$f" ]] && chmod +x "$f"
done
# Optional (full-repo only)
[[ -f "$ROOT/scripts/run_on_robot.sh" ]] && chmod +x "$ROOT/scripts/run_on_robot.sh"

echo "pixi install (hardware env)..."
pixi install --manifest-path "$ROOT/pixi.toml"
pixi run --manifest-path "$ROOT/pixi.toml" sync

SERVICE_USER="${SUDO_USER:-$USER}"
SERVICE_HOME="$(getent passwd "$SERVICE_USER" | cut -d: -f6)"
SERVICE_GROUP="$(id -gn "$SERVICE_USER")"
# Prefer dialout for /dev/ttyUSB*; fall back to primary group.
if getent group dialout >/dev/null 2>&1; then
  SERVICE_GROUP=dialout
fi

UNIT_DST=/etc/systemd/system/hand-boot-pose.service
echo "writing $UNIT_DST for user=$SERVICE_USER home=$SERVICE_HOME root=$ROOT"
sudo tee "$UNIT_DST" >/dev/null <<EOF
[Unit]
Description=Humanoid hand boot pose (Dynamixel current-based position)
After=network-online.target
After=dev-ttyUSB0.device
Wants=dev-ttyUSB0.device

[Service]
Type=oneshot
User=${SERVICE_USER}
Group=${SERVICE_GROUP}
WorkingDirectory=${ROOT}
Environment=HOME=${SERVICE_HOME}
Environment=PATH=${SERVICE_HOME}/.pixi/bin:${SERVICE_HOME}/.local/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=${ROOT}/scripts/boot_hand_pose.sh
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable hand-boot-pose.service

if ! id -nG "$SERVICE_USER" | tr ' ' '\n' | grep -qx dialout; then
  echo "note: add $SERVICE_USER to dialout for serial access:"
  echo "  sudo usermod -aG dialout $SERVICE_USER  # then re-login"
fi

echo
echo "done."
echo "  env check:  pixi run sync"
echo "  pose now:   pixi run boot-pose-now"
echo "  start unit: sudo systemctl start hand-boot-pose.service"
echo "  logs:       journalctl -u hand-boot-pose.service -e"
echo "  disable:    sudo systemctl disable --now hand-boot-pose.service"
