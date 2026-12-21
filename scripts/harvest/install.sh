#!/usr/bin/env bash
# Install, update or remove the harvester (docs/harvest.md). Run as root, e.g. from Windows:
#   wsl -d Ubuntu-24.04 -u root -- bash /mnt/d/DDP/DDP/scripts/harvest/install.sh OWNER
#   wsl -d Ubuntu-24.04 -u root -- bash /mnt/d/DDP/DDP/scripts/harvest/install.sh --uninstall
# Needs the organic recorder (scripts/organic/install.sh): it records what the harvester runs.
# Creates the sandbox user ddpharvest (no sudo, no agent logins; /mnt is private to the owner
# through wsl.conf's umask=077) and installs Go and Rust so all five languages can build.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
lib=/usr/local/lib/ddp-harvest
base=/var/lib/ddp-harvest
unit=/etc/systemd/system/ddp-harvest.service
user=ddpharvest
[ "$(id -u)" = 0 ] || { echo "run as root" >&2; exit 1; }

if [ "${1:-}" = "--uninstall" ]; then
  systemctl disable --now ddp-harvest 2>/dev/null || true
  pkill -KILL -u "$user" 2>/dev/null || true
  rm -f "$unit" /usr/local/bin/ddp-harvest
  rm -rf "$lib"
  systemctl daemon-reload
  echo "removed; records kept in $base, user $user kept (userdel -r $user to remove)"
  exit 0
fi

owner=${1:?usage: install.sh OWNER | --uninstall}
id "$owner" > /dev/null
systemctl is-active --quiet ddp-organic || { echo "install the organic recorder first" >&2; exit 1; }

# Strangers' code runs as $user: no other home may be readable by others (agent session logs).
for h in /home/*/; do chmod o-rwx "$h"; done
if ! id "$user" > /dev/null 2>&1; then
  useradd --create-home --shell /bin/bash "$user"
  passwd -l "$user" > /dev/null
fi
chmod 0700 "/home/$user"
if [ -n "$(ls -A /etc/sudoers.d 2>/dev/null)" ] && grep -rqs "$user" /etc/sudoers.d; then
  echo "refusing: $user appears in /etc/sudoers.d" >&2; exit 1
fi

need=()
command -v go > /dev/null || need+=(golang-go)
command -v setpriv > /dev/null || need+=(util-linux)
command -v curl > /dev/null || need+=(curl)
if [ ${#need[@]} -gt 0 ]; then
  DEBIAN_FRONTEND=noninteractive apt-get install -y -q "${need[@]}" > /dev/null
fi
# Current stable Rust in the sandbox's own home: Ubuntu's cargo is too old for edition-2024
# crates. Go fetches newer toolchains itself (GOTOOLCHAIN=auto in harvester.py).
if [ ! -x "/home/$user/.cargo/bin/cargo" ]; then
  setpriv --reuid="$user" --regid="$user" --init-groups --reset-env \
    env -C "/home/$user" HOME="/home/$user" PATH=/usr/bin:/bin \
    sh -c 'curl --proto =https --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal --no-modify-path' > /dev/null
fi

for t in node npm python3 git make gcc go; do
  PATH=/usr/local/bin:/usr/bin:/bin command -v "$t" > /dev/null || echo "warning: $t not on the system PATH" >&2
done

install -d -o root -g root -m 0755 "$lib"
install -o root -g root -m 0644 "$here/harvester.py" "$lib/harvester.py"
install -o root -g root -m 0644 "$here/repos.txt" "$lib/repos.txt"
install -o root -g root -m 0755 "$here/ddp-harvest" /usr/local/bin/ddp-harvest
install -d -o root -g "$owner" -m 0750 "$base"
install -d -o "$owner" -g "$owner" -m 0700 "$base/control"
sed "s/@OWNER@/$owner/" "$here/ddp-harvest.service" > "$unit"
chmod 0644 "$unit"
systemctl daemon-reload
systemctl enable ddp-harvest > /dev/null 2>&1
systemctl restart ddp-harvest
echo "installed; status: ddp-harvest status"
