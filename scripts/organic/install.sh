#!/usr/bin/env bash
# Install, update or remove the organic recorder (docs/organic.md). Run as root, e.g. from Windows:
#   wsl -d Ubuntu-24.04 -u root -- bash /mnt/d/DDP/DDP/scripts/organic/install.sh OWNER
#   wsl -d Ubuntu-24.04 -u root -- bash /mnt/d/DDP/DDP/scripts/organic/install.sh --uninstall
# Copies the recorder out of the repository into root-owned places, so root never runs code that
# the owner (or an agent running as the owner) can edit. Rerun after changing the recorder or the
# probes. Uninstalling keeps the recorded data in /var/lib/ddp-organic.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
lib=/usr/local/lib/ddp-organic
base=/var/lib/ddp-organic
unit=/etc/systemd/system/ddp-organic.service
[ "$(id -u)" = 0 ] || { echo "run as root" >&2; exit 1; }

if [ "${1:-}" = "--uninstall" ]; then
  systemctl disable --now ddp-organic 2>/dev/null || true
  rm -f "$unit" /usr/local/bin/ddp-organic
  rm -rf "$lib"
  systemctl daemon-reload
  echo "removed; recorded data kept in $base"
  exit 0
fi

owner=${1:?usage: install.sh OWNER | --uninstall}
id "$owner" > /dev/null
command -v bpftrace > /dev/null || { echo "bpftrace not installed" >&2; exit 1; }
[ "$(cat /proc/1/comm)" = systemd ] || { echo "systemd is not running (wsl.conf [boot] systemd=true)" >&2; exit 1; }

install -d -o root -g root -m 0755 "$lib"
install -o root -g root -m 0644 "$here/recorder.py" "$lib/recorder.py"
cat "$repo/scripts/ebpf/trace.bt" "$here/who.bt" > "$lib/organic.bt.new"
chown root:root "$lib/organic.bt.new" && chmod 0644 "$lib/organic.bt.new"
mv "$lib/organic.bt.new" "$lib/organic.bt"
install -o root -g root -m 0755 "$here/ddp-organic" /usr/local/bin/ddp-organic
install -d -o root -g "$owner" -m 0750 "$base" "$base/traces"
install -d -o "$owner" -g "$owner" -m 0700 "$base/control"
sed "s/@OWNER@/$owner/" "$here/ddp-organic.service" > "$unit"
chmod 0644 "$unit"
systemctl daemon-reload
systemctl enable ddp-organic > /dev/null 2>&1
systemctl restart ddp-organic
echo "installed from $(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo '?'); status: ddp-organic status"
