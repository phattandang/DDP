#!/usr/bin/env bash
# Upload or update a private Kaggle dataset from a folder.
# Usage: scripts/kaggle/push_dataset.sh data/processed/v1 "message"
set -euo pipefail

dir="${1:?usage: push_dataset.sh <folder> [message]}"
msg="${2:-update}"

if [ ! -f "$dir/dataset-metadata.json" ]; then
  echo "Missing $dir/dataset-metadata.json. Copy scripts/kaggle/dataset-metadata.template.json there and edit it." >&2
  exit 1
fi

# Try a new version first; if the dataset does not exist yet, create it (private by default).
if ! kaggle datasets version -p "$dir" -m "$msg" --dir-mode zip; then
  kaggle datasets create -p "$dir" --dir-mode zip
fi
