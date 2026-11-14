#!/usr/bin/env bash
# Install for the current user; replaces the two legacy tactile boot publishers.
set -eo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
  "") start_service=true ;;
  --no-start) start_service=false ;;
  *) echo "Usage: bash install_sensor_service.sh [--no-start]" >&2; exit 2 ;;
esac
if [[ "$(id -u)" == 0 ]]; then
  echo 'Run as igrisc, without sudo (this installs a user service).' >&2
  exit 2
fi
if [[ "$script_dir" != "$HOME/workspace/tactile" ]]; then
  echo 'This unit expects ~/workspace/tactile; update the unit paths before installing elsewhere.' >&2
  exit 2
fi
bash "$script_dir/run_sensors.sh" --check
unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
mkdir -p "$unit_dir"
unit_path="$unit_dir/five-sensors.service"
if [[ -f "$unit_path" ]] && ! cmp -s "$script_dir/systemd/five-sensors.service" "$unit_path"; then
  cp -p "$unit_path" "$unit_path.backup.$(date -u +%Y%m%dT%H%M%S)"
fi
install -m 644 "$script_dir/systemd/five-sensors.service" "$unit_path"
# Register the known WantedBy=default.target units on disk. User-mode
# systemctl enable/disable may require D-Bus even with --no-reload; this offline
# install changes only the permitted user configuration, not running services.
/usr/bin/python3 - "$unit_dir" <<'PY'
from pathlib import Path
import sys
unit_dir = Path(sys.argv[1])
wants = unit_dir / 'default.target.wants'
wants.mkdir(exist_ok=True)
for name in ('rcv-tactile-left.service', 'rcv-tactile-right.service'):
    link = wants / name
    if link.is_symlink():
        link.unlink()
        print('Disabled boot link:', name)
    elif link.exists():
        raise SystemExit(f'Refusing to remove a non-symlink: {link}')
link = wants / 'five-sensors.service'
target = unit_dir / 'five-sensors.service'
if link.is_symlink():
    if link.resolve() != target.resolve():
        raise SystemExit(f'Unexpected existing unit link: {link}')
elif link.exists():
    raise SystemExit(f'Refusing to replace a non-symlink: {link}')
else:
    link.symlink_to(target)
print('Enabled boot link: five-sensors.service')
PY
service_user="$(id -un)"
if [[ ! -f "/var/lib/systemd/linger/$service_user" ]]; then
  echo "Boot without login still requires: sudo loginctl enable-linger $service_user" >&2
  exit 1
fi
echo 'Installed and enabled five-sensors.service; login-free boot (linger) is enabled.'
if [[ "$start_service" == true ]]; then
  systemctl --user daemon-reload
  systemctl --user restart five-sensors.service
  systemctl --user --no-pager --full status five-sensors.service
else
  echo 'Not started. Run on the PC: systemctl --user daemon-reload && systemctl --user start five-sensors.service'
fi
