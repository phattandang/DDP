"""Does pretraining help detection? Fine-tuned against from-scratch models on the same folds.

    python scripts/agent_trace/pretrain_cv.py bundle --out data/processed/ft_neutral \
        --init runs/kaggle/.../final.pt                 # pack the 20 fold datasets
    python scripts/agent_trace/pretrain_cv.py run --input DIR --version V --out runs/ft   # train
    python scripts/agent_trace/pretrain_cv.py report --results runs/ft/results.tar.gz --out FILE
    python scripts/agent_trace/pretrain_cv.py run --suite why ...    # why the arms differ
    python scripts/agent_trace/pretrain_cv.py why --results MAIN.tar.gz WHY.tar.gz --out FILE

`bundle` expects the datasets of docs/pretraining.md ("The comparison") in data/processed/cv.
`run` trains every (seed, fold, direction, arm) with configs/agent_trace/baseline.yaml, one
process per model, and scores each model on its own test fold and on the other agent's. The two
arms differ in task.init_from alone. On Kaggle, start it with push_kernel.py --script.
torch is imported in the workers only, after each has picked its GPU.
"""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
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
from pathlib import Path

# direction -> (training set, the other agent's sessions), names under data/processed/cv
DIRECTIONS = {
    "claude_to_codex": ("v1_pre", "v1_pre_codex"),
    "codex_to_claude": ("v1codex_pre", "v1codex_pre_claude"),
}
ARMS = ("scratch", "pretrained")
N_FOLDS = 5
# suite -> {condition: which models to train, and what to change for both arms}. "drop" removes
# one event type from every session, in training and test alike.
A_ONLY = ("claude_to_codex",)
SUITES = {
    "main": {"": {}},
    "why": {
        "no_home.": {"directions": A_ONLY, "drop": "open:home_other"},
        "no_tmp.": {"directions": A_ONLY, "drop": "open:tmp"},
        "long.": {"directions": A_ONLY, "arms": ("scratch",), "overrides": ["train.epochs=30"]},
    },
}
CONFIG = "configs/agent_trace/baseline.yaml"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def unpacked(path: Path) -> bytes:
    """Contents of a dataset file, whether or not the host has decompressed it."""
    data = path.read_bytes()
    return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data


def bundle(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files, versions, pretrained = {}, {}, set()
    for name in [n for pair in DIRECTIONS.values() for n in pair]:
        for k in range(N_FOLDS):
            src = Path(args.cv, f"{name}_f{k}")
            manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
            versions[f"{name}_f{k}"] = manifest["dataset_version"]
            if manifest.get("vocab_from"):
                pretrained.add(manifest["vocab_from"])
            # .bin: Kaggle unpacks archives it recognises by name
            shutil.copy(src / "dataset.json.gz", out / f"{name}_f{k}.bin")
            files[f"{name}_f{k}"] = sha(unpacked(out / f"{name}_f{k}.bin"))
    if len(pretrained) != 1:
        raise SystemExit(f"the folds must share one pretraining vocabulary, got {pretrained}")
    init = sha(Path(args.init).read_bytes())
    manifest = {
        "dataset_version": sha(json.dumps([sorted(files.items()), init]).encode())[:12],
        "init_sha256": init,
        "files": files,
        "versions": versions,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"bundle {manifest['dataset_version']}: {len(files)} datasets in {out}")
    return 0


def unpack_bundle(root: Path, version: str, work: Path) -> dict:
    """Check every dataset against the bundle's hashes, lay them out in work/data and return the
    bundle's manifest."""
    manifests = [p for p in root.rglob("manifest.json") if p.is_file()]
    if len(manifests) != 1:
        raise SystemExit(f"expected one manifest.json under {root}, found {manifests}")
    m = json.loads(manifests[0].read_text(encoding="utf-8"))
    if m["dataset_version"] != version:
        raise SystemExit(f"bundle {m['dataset_version']}, not {version}")
    for name, want in m["files"].items():
        data = unpacked(manifests[0].parent / f"{name}.bin")
        if sha(data) != want:
            raise SystemExit(f"{name} differs from the bundled dataset")
        (work / "data" / name).mkdir(parents=True)
        with gzip.open(work / "data" / name / "dataset.json.gz", "wb", 1) as f:
            f.write(data)
    return m


def find_inputs(root: Path, version: str, work: Path, init: str | None) -> Path:
    """Unpack the bundle and return the pretrained weights, checked against its hash."""
    m = unpack_bundle(root, version, work)
    weights = [Path(init)] if init else [p for p in root.rglob("final.pt") if p.is_file()]
    for p in weights:
        if sha(p.read_bytes()) == m["init_sha256"]:
            return p
    raise SystemExit(f"no final.pt with the bundle's hash among {weights}")


def drop_event(src: Path, dst: Path, token: str) -> None:
    """Copy a dataset without one event type. Sessions, windows and splits stay the same."""
    with gzip.open(src / "dataset.json.gz", "rt", encoding="utf-8") as f:
        data = json.load(f)
    gone = data["vocab_ev"].index(token)
    for it in data["items"]:
        keep = [i for i, e in enumerate(it["ev"]) if e != gone] or [0]
        for key in ("ev", "comm", "dt"):
            it[key] = [it[key][i] for i in keep]
    dst.mkdir(parents=True)
    with gzip.open(dst / "dataset.json.gz", "wt", 1, encoding="utf-8") as f:
        json.dump(data, f)


def pick_gpu(gpus) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus.get())
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def one_model(job: dict) -> str:
    """Train one model and score it on both test sets. Returns its name, or "" past the deadline."""
    if time.time() > job["deadline"]:
        return ""
    from ddplab.agent_trace.run import evaluate, train
    from ddplab.config import load_config

    train_name, cross_name = DIRECTIONS[job["direction"]]
    name = f"{job['condition']}{job['direction']}_{job['arm']}_s{job['seed']}_f{job['fold']}"
    out, data = Path(job["out"], name), Path(job["data"])
    base = [f"train.seed={job['seed']}", "eval.n_boot=0", "train.log_every=0", *job["overrides"]]
    if job["arm"] == "pretrained":
        base.append(f"task.init_from={job['init']}")

    def cfg(name: str, out_dir: Path) -> dict:
        paths = [f"data.processed_dir={data / (name + '_f' + str(job['fold']))}",
                 f"train.out_dir={out_dir}"]  # fmt: skip
        return load_config(CONFIG, base + paths)

    out.mkdir(parents=True)
    with open(out / "log.txt", "w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        train(cfg(train_name, out))
        evaluate(cfg(train_name, out / "own"), str(out / "final.pt"), "test")
        evaluate(cfg(cross_name, out / "cross"), str(out / "final.pt"), "test")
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
        init = find_inputs(Path(args.input), args.version, work, args.init)
        # seeds outermost: a run cut short by the deadline still leaves whole seeds
        suite = SUITES[args.suite]
        for cond, c in suite.items():
            if "drop" in c:
                for name in [n for d in c["directions"] for n in DIRECTIONS[d]]:
                    for k in range(args.folds):
                        drop_event(work / "data" / f"{name}_f{k}",
                                   work / f"data_{cond}" / f"{name}_f{k}", c["drop"])  # fmt: skip
        jobs = [
            {"seed": s, "fold": k, "direction": d, "arm": a, "condition": cond,
             "out": str(work / "out"), "init": str(init), "deadline": start + args.deadline,
             "data": str(work / (f"data_{cond}" if "drop" in c else "data")),
             "overrides": [*c.get("overrides", []), *args.override]}
            for s in range(args.seeds) for k in range(args.folds) for cond, c in suite.items()
            for d in c.get("directions", DIRECTIONS) for a in c.get("arms", ARMS)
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


def read_reports(path: str) -> dict[str, dict]:
    """"model/test set" -> report, from a results.tar.gz."""
    found = {}
    with tarfile.open(path) as tar:
        for member in tar:
            if member.name.endswith("/eval_test.json"):
                _, model, test, _ = member.name.split("/")
                found[f"{model}/{test}"] = json.load(tar.extractfile(member))
    return found


def why(args) -> int:
    """How each condition of the "why" suite changes Codex recall, against the main run."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from ddplab.agent_trace.report import compare_contrasts, pool_reports

    found = {**read_reports(args.results[0]), **read_reports(args.results[1])}
    seeds = sorted({int(re.search(r"_s(\d+)_f\d+/", k)[1]) for k in found if k[:3] == "no_"})
    arms = {
        f"{cond}{a}": [
            pool_reports([found[f"{cond}{A_ONLY[0]}_{a}_s{s}_f{k}/cross"] for k in range(N_FOLDS)],
                         n_boot=0) for s in seeds]
        for cond, a in [("", "scratch"), ("", "pretrained"), ("long.", "scratch"),
                        *[(c, a) for c in ("no_home.", "no_tmp.") for a in ARMS]]
    }  # fmt: skip
    gap = {c: {f"{c}scratch": 1, f"{c}pretrained": -1} for c in ("", "no_home.", "no_tmp.")}

    def minus(x: dict, y: dict) -> dict:
        return {k: x.get(k, 0) - y.get(k, 0) for k in {**x, **y}}

    contrasts = {
        "gap": gap[""],
        "gap closed by hiding home reads": minus(gap[""], gap["no_home."]),
        "gap closed by hiding tmp reads": minus(gap[""], gap["no_tmp."]),
        "home closes more than tmp": minus(gap["no_tmp."], gap["no_home."]),
        "pretrained gains, home reads hidden": {"no_home.pretrained": 1, "pretrained": -1},
        "pretrained gains, tmp reads hidden": {"no_tmp.pretrained": 1, "pretrained": -1},
        "scratch, 30 epochs minus 10": {"long.scratch": 1, "scratch": -1},
    }
    r = compare_contrasts(arms, contrasts)
    for name, m in r["models"].items():
        print(f"  {name:20s} recall {m['recall']:.3f}  fpr {m['fpr']:.3f}")
    for name, x in r["contrasts"].items():
        print(f"  {name:38s} {x['value']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]  "
              f"p {x['p_value']:.4f}")  # fmt: skip
    Path(args.out).write_text(json.dumps(r, indent=2), encoding="utf-8")
    return 0


def report(args) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from ddplab.agent_trace.report import compare_seeds, pool_reports

    found = read_reports(args.results)
    seeds = sorted({int(re.search(r"_s(\d+)_f\d+/", k)[1]) for k in found})
    result = {}
    for d in DIRECTIONS:
        for test in ("cross", "own"):
            arms = {
                a: [pool_reports([found[f"{d}_{a}_s{s}_f{k}/{test}"] for k in range(N_FOLDS)],
                                 n_boot=0) for s in seeds]
                for a in ARMS
            }  # fmt: skip
            r = compare_seeds(arms["scratch"], arms["pretrained"])
            result[f"{d}/{test}"] = r
            print(f"\n{d} / {test}  ({r['n_seeds']} seeds, {r['n_sessions']} sessions)")
            for m in ("recall", "fpr", "pr_auc"):
                x = r[m]
                p = "" if x["p_value"] is None else f"  p {x['p_value']:.4f}"
                print(f"  {m:7s} scratch {x['old']:.3f}  pretrained {x['new']:.3f}  "
                      f"diff {x['diff']:+.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]{p}")  # fmt: skip
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bundle")
    b.add_argument("--cv", default="data/processed/cv")
    b.add_argument("--init", required=True, help="the pretrained final.pt; only its hash is kept")
    b.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--input", required=True, help="folder holding the bundle, at any depth")
    r.add_argument("--version", required=True, help="the bundle's dataset_version")
    r.add_argument("--init", default=None, help="pretrained weights (default: found in --input)")
    r.add_argument("--out", required=True)
    r.add_argument("--suite", default="main", choices=list(SUITES))
    r.add_argument("--seeds", type=int, default=10)
    r.add_argument("--folds", type=int, default=N_FOLDS, help="fewer only to test the script")
    r.add_argument("--gpus", type=int, default=0)
    r.add_argument("--jobs", type=int, default=1, help="models trained at the same time")
    r.add_argument("--deadline", type=float, default=2400, help="start no model after this, in s")
    r.add_argument("--override", action="append", default=[])
    p = sub.add_parser("report")
    p.add_argument("--results", required=True)
    p.add_argument("--out", required=True)
    w = sub.add_parser("why")
    w.add_argument("--results", required=True, nargs=2, help="of the main and the why suite")
    w.add_argument("--out", required=True)
    args = ap.parse_args()
    return {"bundle": bundle, "run": run, "report": report, "why": why}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
