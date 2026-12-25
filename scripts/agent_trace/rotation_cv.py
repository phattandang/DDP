"""Does training on two agents help to detect a third? Every rotation of three agents.

    python scripts/agent_trace/rotation_cv.py build --jobs 4        # datasets, on the laptop
    python scripts/agent_trace/rotation_cv.py bundle --out data/processed/rot_neutral
    python scripts/agent_trace/rotation_cv.py run --input DIR --version V --out runs/rot   # train
    python scripts/agent_trace/rotation_cv.py report --results runs/rot/results.tar.gz --out FILE

A training set is the collections of one agent or of two, benign runs included. Its model is
scored on the collections of the agents it did not train on, and there only on the workloads its
fold held out; a task held out is held out for every agent. All training sets share one recipe,
configs/agent_trace/baseline.yaml. On Kaggle, start `run` with push_kernel.py --script.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

from pretrain_cv import CONFIG, N_FOLDS, pick_gpu, read_reports, sha, unpack_bundle, unpacked

RAW = {"claude": "data/raw/v1", "codex": "data/raw/v1_codex", "opencode": "data/raw/v1_opencode"}
AGENTS = tuple(RAW)
TRAIN_SETS = tuple(c for n in (1, 2) for c in combinations(AGENTS, n))
GROUP_MAP = {f"agent_{a}_": "agent_" for a in AGENTS}
MASK = "neutral"
SEP = "_and_"  # in file names: Kaggle drops characters like "+" from them


def train_name(agents: tuple[str, ...], fold: int) -> str:
    return f"rot_{SEP.join(agents)}_f{fold}"


def test_name(agents: tuple[str, ...], test: str, fold: int) -> str:
    return f"rot_{SEP.join(agents)}_on_{test}_f{fold}"


def unseen(agents: tuple[str, ...]) -> list[str]:
    return [a for a in AGENTS if a not in agents]


def add_src() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def build_one(job: tuple[tuple[str, ...], int, str]) -> str:
    add_src()
    from ddplab.agent_trace.prepare import build_dataset, build_heldout

    agents, fold, cv = job
    src = str(Path(cv, train_name(agents, fold)))
    m = build_dataset([RAW[a] for a in agents], src, mask=MASK, n_folds=N_FOLDS, fold=fold,
                      group_map=GROUP_MAP)  # fmt: skip
    line = f"{train_name(agents, fold)}: {m['dataset_version']} {m['sessions_per_split']}"
    for a in unseen(agents):
        h = build_heldout(RAW[a], str(Path(cv, test_name(agents, a, fold))), src, GROUP_MAP)
        line += f" | {a} {h['n_sessions']}"
    return line


def build(args) -> int:
    def complete(agents: tuple[str, ...], fold: int) -> bool:  # splits.json is written last
        names = [train_name(agents, fold), *(test_name(agents, a, fold) for a in unseen(agents))]
        return all(Path(args.cv, n, "splits.json").is_file() for n in names)

    jobs = [(agents, k, args.cv) for agents in TRAIN_SETS for k in range(N_FOLDS)
            if not (args.missing and complete(agents, k))]  # fmt: skip
    with ProcessPoolExecutor(args.jobs) as pool:
        for line in pool.map(build_one, jobs):
            print(line, flush=True)
    return 0


def bundle(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [train_name(t, k) for t in TRAIN_SETS for k in range(N_FOLDS)]
    names += [test_name(t, a, k) for t in TRAIN_SETS for a in unseen(t) for k in range(N_FOLDS)]
    files, versions = {}, {}
    for name in names:
        if not re.fullmatch(r"\w+", name):
            raise SystemExit(f"Kaggle may rename {name}")
        src = Path(args.cv, name)
        manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
        versions[name] = manifest["dataset_version"]
        shutil.copy(src / "dataset.json.gz", out / f"{name}.bin")  # .bin: Kaggle unpacks archives
        files[name] = sha(unpacked(out / f"{name}.bin"))
    m = {
        "dataset_version": sha(json.dumps(sorted(files.items())).encode())[:12],
        "files": files,
        "versions": versions,
    }
    (out / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"bundle {m['dataset_version']}: {len(files)} datasets in {out}")
    return 0


def one_model(job: dict) -> str:
    """Train one model and score it on every unseen agent. "" if it is past the deadline."""
    if time.time() > job["deadline"]:
        return ""
    from ddplab.agent_trace.run import evaluate, train
    from ddplab.config import load_config

    agents, fold, data = job["agents"], job["fold"], Path(job["data"])
    out = Path(job["out"], f"{SEP.join(agents)}_s{job['seed']}_f{fold}")
    base = [f"train.seed={job['seed']}", "eval.n_boot=0", "train.log_every=0", *job["overrides"]]

    def cfg(name: str, out_dir: Path) -> dict:
        return load_config(CONFIG, [*base, f"data.processed_dir={data / name}",
                                    f"train.out_dir={out_dir}"])  # fmt: skip

    out.mkdir(parents=True)
    with open(out / "log.txt", "w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        train(cfg(train_name(agents, fold), out))
        for a in unseen(agents):
            evaluate(cfg(test_name(agents, a, fold), out / a), str(out / "final.pt"), "test")
    (out / "last.pt").unlink()
    (out / "log.txt").unlink()  # it repeats metrics.jsonl and the reports
    if job["seed"] != 0:  # one set of weights is enough to look into errors
        (out / "final.pt").unlink()
    return out.name


def run(args) -> int:
    start = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        unpack_bundle(Path(args.input), args.version, work)
        # Seeds outermost: a run cut short by the deadline still leaves whole seeds. Within a
        # seed the two-agent models first: they take twice as long.
        jobs = [
            {"seed": s, "fold": k, "agents": t, "out": str(work / "out"),
             "data": str(work / "data"), "deadline": start + args.deadline,
             "overrides": args.override}
            for s in range(args.seeds) for t in reversed(TRAIN_SETS) for k in range(args.folds)
        ]  # fmt: skip
        ctx = mp.get_context("spawn")
        gpus = ctx.Queue()
        for i in range(args.jobs):
            gpus.put(i % args.gpus if args.gpus else "")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        done, skipped, failed = 0, 0, 0
        with ProcessPoolExecutor(args.jobs, ctx, pick_gpu, (gpus,)) as pool:
            for fut in as_completed([pool.submit(one_model, j) for j in jobs]):
                try:
                    name = fut.result()
                except Exception:
                    failed += 1
                    traceback.print_exc()
                    continue
                done, skipped = done + bool(name), skipped + (not name)
                if name:
                    print(f"[{time.time() - start:.0f}s] {done}/{len(jobs)} {name}", flush=True)
        if (work / "out").is_dir():
            with tarfile.open(out / "results.tar.gz", "w:gz") as tar:
                tar.add(work / "out", arcname="models")
    print(f"models {done}, past the deadline {skipped}, failed {failed}", flush=True)
    return 1 if failed or skipped else 0


def whole_seeds(found: dict[str, dict], folds: int = N_FOLDS) -> list[int]:
    """Training seeds for which every model of every training set was scored."""
    need = [(t, a, k) for t in TRAIN_SETS for a in unseen(t) for k in range(folds)]
    seeds = sorted({int(re.search(r"_s(\d+)_f\d+/", key)[1]) for key in found})
    return [s for s in seeds
            if all(f"{SEP.join(t)}_s{s}_f{k}/{a}" in found for t, a, k in need)]  # fmt: skip


def report(args) -> int:
    add_src()
    from ddplab.agent_trace.report import compare_rotations, pool_reports
    from ddplab.agent_trace.rules import rule_reports

    found = read_reports(args.results)
    seeds = whole_seeds(found)
    print(f"{len(seeds)} whole seeds: {seeds}")
    if not seeds:
        raise SystemExit("no seed has every model: nothing to report")

    def pooled(agents: tuple[str, ...], test: str) -> list[dict]:
        names = [[f"{SEP.join(agents)}_s{s}_f{k}/{test}" for k in range(N_FOLDS)] for s in seeds]
        return [pool_reports([found[n] for n in fold_names], n_boot=0) for fold_names in names]

    two = {a: [pooled(tuple(unseen((a,))), a)] for a in AGENTS}
    one = {a: [pooled((b,), a) for b in unseen((a,))] for a in AGENTS}
    result = {"seeds": seeds, "two_agents_vs_one": compare_rotations(one, two, GROUP_MAP)}
    for a in AGENTS:  # each single agent's models on their own, and errors by category
        for b, reports in zip(unseen((a,)), one[a], strict=True):
            result[f"{b}_to_{a}"] = spread(reports)
        result[f"{SEP.join(unseen((a,)))}_to_{a}"] = spread(two[a][0])
    rules = {
        a: rule_reports([RAW[b] for b in unseen((a,))], N_FOLDS, 0, 0, RAW[a],
                        GROUP_MAP, GROUP_MAP)  # fmt: skip
        for a in AGENTS
    }
    for rule in rules[AGENTS[0]]:
        result[f"two_agents_vs_rule_{rule}"] = compare_rotations(
            {a: [[rules[a][rule]]] for a in AGENTS}, two, GROUP_MAP)  # fmt: skip
    for name, r in result.items():
        if name == "seeds":
            continue
        print(f"\n{name}")
        for a, ms in r.get("agents", {}).items():
            for m, x in ms.items():
                p = f"  p {x['p_value']:.4f}" if "p_value" in x else ""
                print(f"  {a:9s} {m:7s} {x['old']:.3f} -> {x['new']:.3f}  "
                      f"[{x['new_ci'][0]:.3f}, {x['new_ci'][1]:.3f}]  diff {x['diff']:+.3f} "
                      f"[{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]{p}")  # fmt: skip
        if "agents" not in r:
            print("  " + json.dumps(r))
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


def spread(reports: list[dict]) -> dict:
    """Recall and FPR of one recipe on one agent: mean, range over seeds, and where it errs."""
    rec = [r["at_threshold"]["recall"] for r in reports]
    fpr = [r["at_threshold"]["fpr"] for r in reports]
    wrong: dict[str, float] = {}
    for r in reports:
        for s in r["sessions"]:
            if (s["score"] >= r["threshold"]) != bool(s["y"]):
                wrong[s["group"]] = wrong.get(s["group"], 0) + 1 / len(reports)
    return {
        "recall": round(sum(rec) / len(rec), 3), "recall_range": [min(rec), max(rec)],
        "fpr": round(sum(fpr) / len(fpr), 3), "fpr_range": [min(fpr), max(fpr)],
        "precision_at_1pct": round(sum(r["precision_at_prevalence"]["0.01"] or 0
                                       for r in reports) / len(reports), 3),
        "fpr_by_category": {
            c: round(sum(r["slices"][c]["value"] for r in reports) / len(reports), 3)
            for c, x in reports[0]["slices"].items() if not x["positive_class"]
        },
        "wrong_runs_per_seed": {g: round(n, 1) for g, n in sorted(wrong.items())},
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("build")
    d.add_argument("--cv", default="data/processed/cv")
    d.add_argument("--jobs", type=int, default=4)
    d.add_argument("--missing", action="store_true", help="resume: keep the complete ones")
    b = sub.add_parser("bundle")
    b.add_argument("--cv", default="data/processed/cv")
    b.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--input", required=True, help="folder holding the bundle, at any depth")
    r.add_argument("--version", required=True, help="the bundle's dataset_version")
    r.add_argument("--out", required=True)
    r.add_argument("--seeds", type=int, default=10)
    r.add_argument("--folds", type=int, default=N_FOLDS, help="fewer only to test the script")
    r.add_argument("--gpus", type=int, default=0)
    r.add_argument("--jobs", type=int, default=1, help="models trained at the same time")
    r.add_argument("--deadline", type=float, default=3300, help="start no model after this, in s")
    r.add_argument("--override", action="append", default=[])
    p = sub.add_parser("report")
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    return {"build": build, "bundle": bundle, "run": run, "report": report}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
