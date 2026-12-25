"""Command line entry point.

    agent-trace synth --out data/raw/synth            # fake traces to test the pipeline
    agent-trace build-dataset --raw data/raw/synth --out data/processed/synth_v1
    agent-trace build-dataset --raw data/raw/v1 --out ... --mask identity --n-folds 5 --fold 0
    agent-trace pool runs/x_f*/eval_test.json --out runs/x_pooled.json   # out-of-fold report
    agent-trace compare runs/a_pooled.json runs/b_pooled.json             # paired test
    agent-trace rules --raw data/raw/v1 --out runs/rules                  # one-feature baselines
    agent-trace heldout-dataset --raw data/raw/v1_codex --source data/processed/cv/x_f0 \
        --out data/processed/cv/x_codex_f0 --map-group agent_codex_=agent_claude_   # new runs
    agent-trace build-pretrain --raw data/raw/harvest data/raw/public/* --mask neutral \
        --out data/processed/pretrain_neutral   # unlabelled sessions, for task.mode pretrain
    agent-trace build-dataset ... --vocab-from data/processed/pretrain_neutral   # to fine-tune
    agent-trace train --config configs/agent_trace/baseline.yaml
    torchrun --nproc_per_node=2 -m ddplab.agent_trace.cli train --config ...   # DDP
    agent-trace eval --config ... --ckpt runs/baseline/final.pt --split test
    agent-trace collect --label agent --category agent --workload NAME -- <cmd>   # Linux VM only
    agent-trace run-matrix --out data/raw/v1 --dry-run   # collect scripts/workloads/matrix.yaml
    agent-trace organic-sessions --out data/raw/organic   # sessions from the organic recorder
    agent-trace harvest-sessions --out data/raw/harvest   # the harvester's pretraining sessions
    agent-trace tc-sessions --input X.json.tar.gz --out data/raw/public/X --source X   # DARPA TC

torch is imported lazily so synth/build-dataset/collect work without it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from ddplab.agent_trace.tokenization import MASKS


def _read_json(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            out.append(json.load(f))
    return out


def _group_map(pairs: list[str]) -> dict[str, str]:
    """--map-group OLD=NEW options -> {old prefix: new prefix}."""
    out = {}
    for p in pairs:
        old, sep, new = p.partition("=")
        if not sep or not old:
            raise SystemExit(f"--map-group needs OLD=NEW, got {p!r}")
        out[old] = new
    return out


def _write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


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
    b.add_argument("--raw", required=True, nargs="+", help="one collection or several")
    b.add_argument("--out", required=True)
    b.add_argument("--map-group", action="append", default=[], metavar="OLD=NEW",
                   help="rename workloads by prefix, e.g. to join the agents' runs of one task")
    b.add_argument("--max-len", type=int, default=512)
    b.add_argument("--stride", type=int, default=256)
    b.add_argument("--min-freq", type=int, default=2)
    b.add_argument("--split-by", default="workload", choices=["workload", "host", "session"])
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--mask", default="none", choices=list(MASKS), help="see tokenization.py")
    b.add_argument("--n-folds", type=int, default=0, help="group k-fold instead of one split")
    b.add_argument("--fold", type=int, default=0, help="with --n-folds: the fold to test on")
    b.add_argument("--permute-seed", type=int, default=None, help="shuffle labels (control)")
    b.add_argument("--vocab-from", default=None, metavar="DIR",
                   help="start from this pretraining dataset's vocabulary (to fine-tune its model)")

    bp = sub.add_parser("build-pretrain", help="harvest and public runs -> pretraining dataset")
    bp.add_argument("--raw", required=True, nargs="+", help="e.g. data/raw/harvest data/raw/public/*")
    bp.add_argument("--out", required=True)
    bp.add_argument("--mask", default="none", choices=list(MASKS), help="see tokenization.py")
    bp.add_argument("--max-len", type=int, default=512)
    bp.add_argument("--min-freq", type=int, default=5)
    bp.add_argument("--max-similar", type=int, default=4, help="windows kept per kind of activity")
    bp.add_argument("--max-windows", type=int, default=64, help="windows kept per session")
    bp.add_argument("--val-frac", type=float, default=0.1)
    bp.add_argument("--seed", type=int, default=0)
    bp.add_argument("--workers", type=int, default=1)

    h = sub.add_parser("heldout-dataset", help="encode new runs for a trained fold's model")
    h.add_argument("--raw", required=True, help="new runs, e.g. data/raw/v1_codex")
    h.add_argument("--source", required=True, help="processed dataset the model trained on")
    h.add_argument("--out", required=True)
    h.add_argument("--map-group", action="append", default=[], metavar="OLD=NEW",
                   help="rename workloads by prefix to the source's, e.g. agent_codex_=agent_claude_")

    p = sub.add_parser("pool", help="pool per-fold test reports into one, with CIs and slices")
    p.add_argument("reports", nargs="+", help="eval_test.json of every fold")
    p.add_argument("--out", required=True)
    p.add_argument("--n-boot", type=int, default=1000)

    c = sub.add_parser("compare", help="paired test of two pooled reports on the same sessions")
    c.add_argument("old")
    c.add_argument("new")

    r = sub.add_parser("rules", help="one-feature rules on the same folds (baselines to beat)")
    r.add_argument("--raw", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--n-folds", type=int, default=5)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--n-boot", type=int, default=1000)
    r.add_argument("--test-raw", default=None, help="score these runs instead (held-out folds)")
    r.add_argument("--map-group", action="append", default=[], metavar="OLD=NEW")

    o = sub.add_parser("organic-sessions", help="cut the organic recorder's traces into runs")
    o.add_argument("--traces", default="/var/lib/ddp-organic/traces")
    o.add_argument("--out", required=True, help="e.g. data/raw/organic (private: real work)")
    o.add_argument("--owner", default=None, help="whose sessions to keep (default: you)")
    o.add_argument("--gap-min", type=float, default=10.0, help="idle gap that ends a segment")
    o.add_argument("--max-min", type=float, default=60.0, help="longest segment")
    o.add_argument("--min-events", type=int, default=50)

    hv = sub.add_parser("harvest-sessions", help="cut the harvester's sessions out of the traces")
    hv.add_argument("--traces", default="/var/lib/ddp-organic/traces")
    hv.add_argument("--runs", default="/var/lib/ddp-harvest/runs.jsonl")
    hv.add_argument("--out", required=True, help="e.g. data/raw/harvest")

    tc = sub.add_parser("tc-sessions", help="convert DARPA TC (CDM JSON) Linux traces")
    tc.add_argument("--input", required=True, help=".json.tar.gz or .json from TC Engagement 3")
    tc.add_argument("--out", required=True, help="e.g. data/raw/public/theia_5m")
    tc.add_argument("--source", required=True, help="short name used in run ids, e.g. theia5m")
    tc.add_argument("--gap-min", type=float, default=10.0)
    tc.add_argument("--max-min", type=float, default=60.0)
    tc.add_argument("--min-events", type=int, default=50)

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
            args.raw,
            args.out,
            args.max_len,
            args.stride,
            args.min_freq,
            args.split_by,
            args.seed,
            mask=args.mask,
            n_folds=args.n_folds,
            fold=args.fold,
            permute_seed=args.permute_seed,
            vocab_from=args.vocab_from,
            group_map=_group_map(args.map_group),
        )
        print(json.dumps(manifest, indent=2))
        return 0

    if args.cmd == "build-pretrain":
        from ddplab.agent_trace.pretrain import build_pretrain

        manifest = build_pretrain(
            args.raw,
            args.out,
            args.mask,
            args.max_len,
            args.min_freq,
            args.max_similar,
            args.max_windows,
            args.val_frac,
            seed=args.seed,
            workers=args.workers,
        )
        print(json.dumps(manifest, indent=2))
        return 0

    if args.cmd == "heldout-dataset":
        from ddplab.agent_trace.prepare import build_heldout

        manifest = build_heldout(args.raw, args.out, args.source, _group_map(args.map_group))
        print(json.dumps(manifest, indent=2))
        return 0

    if args.cmd == "pool":
        from ddplab.agent_trace.report import pool_reports

        rep = pool_reports(_read_json(args.reports), n_boot=args.n_boot)
        _write_json(args.out, rep)
        print(json.dumps({k: v for k, v in rep.items() if k != "sessions"}, indent=2))
        return 0

    if args.cmd == "compare":
        from ddplab.agent_trace.report import compare_reports

        old, new = _read_json([args.old, args.new])
        print(json.dumps(compare_reports(old, new), indent=2))
        return 0

    if args.cmd == "rules":
        from ddplab.agent_trace.rules import rule_reports

        reps = rule_reports(args.raw, args.n_folds, args.seed, args.n_boot, args.test_raw,
                            _group_map(args.map_group))  # fmt: skip
        for name, rep in reps.items():
            _write_json(f"{args.out}/{name}.json", rep)
            m = rep["at_threshold"]
            print(f"{name:12s} recall {m['recall']:.3f}  fpr {m['fpr']:.3f}")
        return 0

    if args.cmd == "harvest-sessions":
        from ddplab.agent_trace.harvest import extract_marked

        print(json.dumps(extract_marked(args.traces, args.runs, args.out), indent=2))
        return 0

    if args.cmd == "tc-sessions":
        from ddplab.agent_trace.public_tc import convert

        counts = convert(args.input, args.out, args.source, args.gap_min * 60,
                         args.max_min * 60, args.min_events)  # fmt: skip
        print(json.dumps(counts, indent=2))
        return 0

    if args.cmd == "organic-sessions":
        import getpass
        import pwd

        from ddplab.agent_trace.organic import extract

        pw = pwd.getpwnam(args.owner or getpass.getuser())
        counts = extract(args.traces, args.out, pw.pw_uid, pw.pw_dir, 60 * args.gap_min,
                         60 * args.max_min, args.min_events)  # fmt: skip
        print(json.dumps(counts, indent=2))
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
