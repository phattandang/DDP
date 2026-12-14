#!/usr/bin/env bash
# Group k-fold of the baseline model: every workload is tested once, out of fold.
#
#   scripts/agent_trace/cv.sh fold RAW NAME MASK K [build-dataset args...]
#       build fold K's dataset, train, evaluate on its test split
#   scripts/agent_trace/cv.sh pool NAME
#       pool runs/cv/NAME_f*/eval_test.json into runs/cv/NAME_pooled.json
#   scripts/agent_trace/cv.sh heldout NAME TAG RAW K [heldout-dataset args...]
#       score new runs RAW with fold K's trained model: only the runs whose workload fold K held
#       out (prepare.build_heldout), into runs/cv/NAME_TAG_fK; then `pool NAME_TAG`
#
# e.g. for k in 0 1 2 3 4; do scripts/agent_trace/cv.sh fold data/raw/v1 v1_identity identity $k; done
#      scripts/agent_trace/cv.sh fold data/raw/v1 v1_shuffled none 0 --permute-seed 1   # control
# Folds are independent: run them in parallel (one torch thread each scales better on a laptop
# CPU than one run on all cores; set TORCH_THREADS). The split depends only on the raw data,
# N_FOLDS and SEED, never on the mask, so pooled reports of two masks pair up session by session.
# Config: configs/agent_trace/baseline.yaml; EXTRA="train.epochs=5 ..." adds train overrides.
# e.g. a held-out agent: for k in 0 1 2 3 4; do scripts/agent_trace/cv.sh heldout v1_launch codex \
#        data/raw/v1_codex $k --map-group agent_codex_=agent_claude_; done
set -euo pipefail
cmd=$1
shift
cfg=configs/agent_trace/baseline.yaml
n_folds=${N_FOLDS:-5}
seed=${SEED:-0}

case $cmd in
fold)
  raw=$1 name=$2 mask=$3 k=$4
  shift 4
  data=data/processed/cv/${name}_f$k
  out=runs/cv/${name}_f$k
  mkdir -p "$out"
  export OMP_NUM_THREADS=${TORCH_THREADS:-1} MKL_NUM_THREADS=${TORCH_THREADS:-1}
  agent-trace build-dataset --raw "$raw" --out "$data" --mask "$mask" \
    --n-folds "$n_folds" --fold "$k" --seed "$seed" "$@" > "$out/build.log"
  overrides=(--override "data.processed_dir=$data" --override "train.out_dir=$out"
             --override "eval.n_boot=0")
  for o in ${EXTRA:-}; do overrides+=(--override "$o"); done
  agent-trace train --config "$cfg" "${overrides[@]}" > "$out/train.log" 2>&1
  agent-trace eval --config "$cfg" "${overrides[@]}" --ckpt "$out/final.pt" --split test \
    > "$out/eval.log" 2>&1
  echo "[cv] $name fold $k done"
  ;;
heldout)
  name=$1 tag=$2 raw=$3 k=$4
  shift 4
  data=data/processed/cv/${name}_${tag}_f$k
  out=runs/cv/${name}_${tag}_f$k
  mkdir -p "$out"
  export OMP_NUM_THREADS=${TORCH_THREADS:-1} MKL_NUM_THREADS=${TORCH_THREADS:-1}
  agent-trace heldout-dataset --raw "$raw" --source "data/processed/cv/${name}_f$k" \
    --out "$data" "$@" > "$out/build.log"
  overrides=(--override "data.processed_dir=$data" --override "train.out_dir=$out"
             --override "eval.n_boot=0")
  for o in ${EXTRA:-}; do overrides+=(--override "$o"); done
  agent-trace eval --config "$cfg" "${overrides[@]}" --ckpt "runs/cv/${name}_f$k/final.pt" \
    --split test > "$out/eval.log" 2>&1
  echo "[cv] $name $tag fold $k done"
  ;;
pool)
  name=$1
  reports=()
  for ((k = 0; k < n_folds; k++)); do reports+=("runs/cv/${name}_f$k/eval_test.json"); done
  agent-trace pool "${reports[@]}" --out "runs/cv/${name}_pooled.json" > /dev/null
  echo "[cv] $name pooled: runs/cv/${name}_pooled.json"
  ;;
*)
  echo "usage: $0 fold RAW NAME MASK K [args...] | pool NAME | heldout NAME TAG RAW K [args...]" >&2
  exit 2
  ;;
esac
