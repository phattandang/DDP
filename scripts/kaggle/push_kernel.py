"""Start a private Kaggle run of kernel_train.py on 2x T4 (docs/kaggle.md). Uses GPU quota.

    python scripts/kaggle/push_kernel.py --owner NAME --name gpu-smoke \
        --config configs/agent_trace/baseline.yaml --override train.amp=fp16
    python scripts/kaggle/push_kernel.py --owner NAME --name train-pretrain-neutral \
        --config configs/agent_trace/pretrain.yaml --dataset ddp-pretrain-neutral \
        --processed data/processed/pretrain_neutral
    python scripts/kaggle/push_kernel.py --owner NAME --name finetune-cv \
        --script "scripts/agent_trace/pretrain_cv.py run --jobs 4" --dataset ddp-ft-neutral \
        --processed data/processed/ft_neutral --kernel ddp-train-pretrain-neutral

--script runs that script in place of a training; --kernel attaches the output of an earlier run.
The run uses HEAD, which must be pushed. --dataset is the slug of an uploaded dataset, and
--processed its local folder: the run stops if the dataset version there differs. --dry-run
writes the kernel folder and stops.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/phattandang/DDP.git"
PLACEHOLDER = "JOB = {}  # push_kernel.py replaces this line\n"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=HERE, check=True, capture_output=True,
                          text=True).stdout.strip()  # fmt: skip


def write_kernel(folder: Path, owner: str, job: dict) -> None:
    code = (HERE / "kernel_train.py").read_text(encoding="utf-8")
    if code.count(PLACEHOLDER) != 1:
        raise SystemExit("kernel_train.py has no JOB line to fill")
    code = code.replace(PLACEHOLDER, f"JOB = {job!r}\n")
    (folder / "kernel_train.py").write_text(code, encoding="utf-8")
    meta = {
        "id": f"{owner}/ddp-{job['name']}",
        "title": f"ddp-{job['name']}",
        "code_file": "kernel_train.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,  # to clone the repo
        "dataset_sources": [f"{owner}/{job['dataset']}"] if job["dataset"] else [],
        "competition_sources": [],
        "kernel_sources": [f"{owner}/{k}" for k in job["kernels"]],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", required=True, help="Kaggle username")
    ap.add_argument("--name", required=True, help="run name, lower case with dashes")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--config")
    what.add_argument("--script", help="script of this repo and its arguments; needs --dataset")
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--dataset", default=None, help="slug of the uploaded dataset")
    ap.add_argument("--processed", default=None, help="its local folder")
    ap.add_argument("--kernel", action="append", default=[], help="slug of an earlier run")
    ap.add_argument("--timeout", type=int, default=3 * 3600, help="seconds; bounds the quota spent")
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--kaggle", default="kaggle", help="path of the CLI")
    ap.add_argument("--dry-run", default=None, metavar="DIR", help="write the kernel there only")
    a = ap.parse_args()
    if bool(a.dataset) != bool(a.processed):
        ap.error("--dataset and --processed go together")
    if a.script and not a.dataset:
        ap.error("--script needs --dataset")

    commit = git("rev-parse", "HEAD")
    if not a.dry_run and not git("branch", "-r", "--contains", commit):
        raise SystemExit("HEAD is not pushed: Kaggle could not check it out")
    version = None
    if a.processed:
        manifest = Path(a.processed, "manifest.json").read_text(encoding="utf-8")
        version = json.loads(manifest)["dataset_version"]
    job = {"name": a.name, "repo": REPO, "commit": commit, "config": a.config, "gpus": a.gpus,
           "overrides": a.override, "dataset": a.dataset, "dataset_version": version,
           "script": shlex.split(a.script or ""), "kernels": a.kernel}  # fmt: skip
    if a.dry_run:
        Path(a.dry_run).mkdir(parents=True, exist_ok=True)
        write_kernel(Path(a.dry_run), a.owner, job)
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        write_kernel(Path(tmp), a.owner, job)
        return subprocess.run([a.kaggle, "kernels", "push", "-p", tmp, "--accelerator",
                               "NvidiaTeslaT4", "-t", str(a.timeout)]).returncode  # fmt: skip


if __name__ == "__main__":
    raise SystemExit(main())
