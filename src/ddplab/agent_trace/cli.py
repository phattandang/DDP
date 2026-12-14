"""Command line entry point.

    agent-trace synth --out data/raw/synth            # fake traces to test the pipeline
    agent-trace build-dataset --raw data/raw/synth --out data/processed/synth_v1
    agent-trace train --config configs/agent_trace/baseline.yaml
    torchrun --nproc_per_node=2 -m ddplab.agent_trace.cli train --config ...   # DDP
    agent-trace eval --config ... --ckpt runs/baseline/final.pt --split test
    agent-trace collect --label agent --category agent --workload NAME -- <cmd>   # Linux VM only
    agent-trace run-matrix --out data/raw/v1 --dry-run   # collect scripts/workloads/matrix.yaml

torch is imported lazily so synth/build-dataset/collect work without it.
"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "collect":
        from ddplab.agent_trace.collect import main as collect_main

        return collect_main(argv[1:])
    if argv and argv[0] == "run-matrix":
        from ddplab.agent_trace.matrix import main as matrix_main

        return matrix_main(argv[1:])

    ap = argparse.ArgumentParser(prog="agent-trace")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="generate synthetic traces (pipeline test only)")
    s.add_argument("--out", required=True)
    s.add_argument("--n-workloads", type=int, default=6)
    s.add_argument("--runs-per-workload", type=int, default=3)
    s.add_argument("--seed", type=int, default=0)

    b = sub.add_parser("build-dataset", help="raw runs -> processed dataset")
    b.add_argument("--raw", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--max-len", type=int, default=512)
    b.add_argument("--stride", type=int, default=256)
    b.add_argument("--min-freq", type=int, default=2)
    b.add_argument("--split-by", default="workload", choices=["workload", "host", "session"])
    b.add_argument("--seed", type=int, default=0)

    for name in ("train", "eval"):
        t = sub.add_parser(name)
        t.add_argument("--config", required=True)
        t.add_argument("--override", action="append", default=[], help="dotted, e.g. train.lr=0.0003")
        if name == "eval":
            t.add_argument("--ckpt", required=True)
            t.add_argument("--split", default="test", choices=["val", "test"])

    args = ap.parse_args(argv)

    if args.cmd == "synth":
        from ddplab.agent_trace.synth import generate

        runs = generate(args.out, args.n_workloads, args.runs_per_workload, args.seed)
        print(f"wrote {len(runs)} synthetic runs to {args.out}")
        print("NOTE: synthetic data tests plumbing only; scores on it mean nothing.")
        return 0

    if args.cmd == "build-dataset":
        from ddplab.agent_trace.prepare import build_dataset

        manifest = build_dataset(
            args.raw, args.out, args.max_len, args.stride, args.min_freq, args.split_by, args.seed
        )
        print(json.dumps(manifest, indent=2))
        return 0

    from ddplab.config import load_config

    cfg = load_config(args.config, args.override)
    if args.cmd == "train":
        from ddplab.agent_trace.run import train

        train(cfg)
    else:
        from ddplab.agent_trace.run import evaluate

        evaluate(cfg, args.ckpt, args.split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
