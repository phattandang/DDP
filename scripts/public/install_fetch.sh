#!/usr/bin/env bash
# Run fetch_tc.sh as a service, so it resumes after reboots (docs/public-data.md). Run as root:
#   wsl -d Ubuntu-24.04 -u root -- bash /mnt/d/DDP/DDP/scripts/public/install_fetch.sh OWNER
# The service runs as OWNER from a copy in OWNER's home, and exits once every file is converted.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
owner=${1:?usage: install_fetch.sh OWNER}
home=$(getent passwd "$owner" | cut -d: -f6)
base=$(cd "$here/../.." && pwd)/data/public/darpa_tc_e3
install -o "$owner" -g "$owner" -m 0755 "$here/fetch_tc.sh" "$home/tc_pipeline.sh"
cat > /etc/systemd/system/ddp-tc-fetch.service <<UNIT
[Unit]
Description=ddp-lab: fetch and convert DARPA TC E3 traces (docs/public-data.md)
After=network-online.target
Wants=network-online.target

[Service]
User=$owner
ExecStart=/usr/bin/bash -c 'exec /usr/bin/bash $home/tc_pipeline.sh >> $base/pipeline.log 2>&1'
Nice=19
Restart=on-failure
RestartSec=300

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable ddp-tc-fetch > /dev/null 2>&1
systemctl restart ddp-tc-fetch
echo "installed; log: $base/pipeline.log"
