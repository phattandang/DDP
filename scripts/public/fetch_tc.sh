#!/usr/bin/env bash
# Download DARPA TC E3 files from Google Drive and convert each when complete.
# Popular Drive files hit a download quota ("Quota exceeded" page). Respect it: ordinary
# whole-file requests (resuming a partial file), and retry each refused file hourly.
set -u
base=/mnt/d/DDP/DDP/data/public/darpa_tc_e3
out=/mnt/d/DDP/DDP/data/raw/public
files=(
  "theia3 ta1-theia-e3-official-3 1dWJecuLXZMksKAPo8348Q6L5DiccsS1u 38217897"
  "theia1r ta1-theia-e3-official-1r 10cecNtR3VsHfV0N-gNEeoVeB89kCnse5 1167693020"
  "theia6r ta1-theia-e3-official-6r 1Kadc6CUTb4opVSDE4x6RFFnEy0P1cRp0 1546028723"
  "trace1 ta1-trace-e3-official-1 1GG1aUnPjjzzdbxznVTN8X6oVfA-K4oIV 1281892428"
)
log() { echo "$(date '+%F %T') $*"; }

piece_of() {  # name id size -> 0 got a piece, 1 refused
  local name=$1 id=$2 size=$3 d="$base/$1" f="$base/$1/$1.json.tar.gz"
  mkdir -p "$d"
  local have=0; [ -f "$f" ] && have=$(stat -c %s "$f")
  local chunk="$d/.chunk" meta range=()
  [ "$have" -gt 0 ] && range=(-r "$have-")
  meta=$(curl -sSL "${range[@]}" -o "$chunk" -w '%{http_code} %{content_type}' --max-time 14400 \
    "https://drive.usercontent.google.com/download?id=$id&export=download&confirm=t")
  local code=${meta%% *} ctype=${meta#* } got=0
  [ -f "$chunk" ] && got=$(stat -c %s "$chunk")
  local ok=206; [ "$have" -eq 0 ] && ok=200
  if [ "$code" != "$ok" ] || [[ "$ctype" == text/html* ]] || [ "$got" -eq 0 ]; then
    rm -f "$chunk"; return 1
  fi
  cat "$chunk" >> "$f"; rm -f "$chunk"
  return 0
}

convert() {  # source name
  local src=$1 name=$2
  log "$name: converting"
  rm -rf "${out:?}/$src"
  ( cd /tmp && . ~/.venvs/ddp/bin/activate && nice -n 19 agent-trace tc-sessions --source "$src" \
      --input "$base/$name/$name.json.tar.gz" --out "$out/$src" ) > "$base/$name/convert.json" 2> "$base/$name/convert.err" \
    && { touch "$out/.$src.done"; log "$name: converted $(tr -d '\n ' < "$base/$name/convert.json")"; } \
    || log "$name: convert FAILED, see convert.err"
}

start_next() {  # two conversions at a time, in the background
  while [ ${#queue[@]} -gt 0 ] && [ "$(jobs -rp | wc -l)" -lt 2 ]; do
    local s n
    read -r s n <<< "${queue[0]}"; queue=("${queue[@]:1}")
    convert "$s" "$n" &
  done
}

log "pipeline start (round-robin)"
mkdir -p "$out"
# A shutdown leaves markers and a half-fetched piece behind: requeue, and keep what arrived
# (a quota page is about 2 KB, so anything over 1 MiB is file data).
rm -f "$base"/*/.queued
for c in "$base"/*/.chunk; do
  [ -f "$c" ] || continue
  d=${c%/.chunk}
  [ "$(stat -c %s "$c")" -gt 1048576 ] && cat "$c" >> "$d/${d##*/}.json.tar.gz"
  rm -f "$c"
done
queue=()
idle=0
while :; do
  left=0; gotany=0
  for entry in "${files[@]}"; do
    read -r src name id size <<< "$entry"
    f="$base/$name/$name.json.tar.gz"
    have=0; [ -f "$f" ] && have=$(stat -c %s "$f")
    if [ "$have" -eq "$size" ]; then
      if [ ! -f "$out/.$src.done" ] && [ ! -f "$base/$name/.queued" ]; then
        log "$name: downloaded"; touch "$base/$name/.queued"; queue+=("$src $name")
      fi
      continue
    fi
    [ "$have" -gt "$size" ] && { log "$name: oversize, restarting"; rm -f "$f"; }
    left=$((left + 1))
    if piece_of "$name" "$id" "$size"; then
      gotany=1; now=$(stat -c %s "$f")
      log "$name: $((now >> 20)) / $((size >> 20)) MiB"
    fi
  done
  start_next
  if [ "$left" -eq 0 ] && [ ${#queue[@]} -eq 0 ]; then break; fi
  if [ "$left" -eq 0 ]; then
    sleep 60  # only conversions left
  elif [ "$gotany" -eq 0 ]; then
    idle=$((idle + 1))
    log "all $left unfinished files refused (quota); retry in 1 h, pass $idle"
    for _ in $(seq 60); do  # an hour, but keep the queued conversions going meanwhile
      sleep 60
      start_next
    done
  else
    idle=0
  fi
done
wait
rm -f "$base"/*/.queued
log "pipeline done"
