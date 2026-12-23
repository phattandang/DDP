"""Runs on Kaggle: train one config on every GPU there, or run one script of the repo. Pushed by
push_kernel.py, which fills JOB.

Only the standard library until the repo is cloned, at a fixed commit, into /tmp: what is left in
/kaggle/working is the kernel's output, and that should be the run directory alone.
"""

import gzip
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

JOB = {}  # push_kernel.py replaces this line

INPUT = Path(os.environ.get("KERNEL_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("KERNEL_WORK", "/kaggle/working"))
TMP = Path(os.environ.get("KERNEL_TMP", "/tmp/ddp"))


def sh(*cmd, **kw):
    print("+", *cmd, flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def find_dataset() -> Path:
    """The folder of the attached dataset. Kaggle may have unpacked dataset.json.gz: repack it."""
    manifests = [p for p in INPUT.rglob("manifest.json") if p.is_file()]
    if len(manifests) != 1:
        raise SystemExit(f"expected one dataset under {INPUT}, found {manifests}")
    src = manifests[0].parent
    if (src / "dataset.json.gz").is_file():
        return src
    plain = [p for p in src.rglob("dataset.json*") if p.is_file()]
    if len(plain) != 1:
        raise SystemExit(f"no dataset.json.gz in {src}: {sorted(src.rglob('*'))}")
    out = TMP / "dataset"
    out.mkdir(parents=True, exist_ok=True)
    with open(plain[0], "rb") as a, gzip.open(out / "dataset.json.gz", "wb", 1) as b:
        shutil.copyfileobj(a, b)
    shutil.copy(manifests[0], out)
    return out


def wait_for_network(host: str = "github.com", tries: int = 6) -> None:
    for i in range(tries):
        try:
            socket.getaddrinfo(host, 443)
            return
        except OSError as e:
            print(f"cannot resolve {host} (try {i + 1}/{tries}): {e}", flush=True)
            time.sleep(10)
    raise SystemExit("no internet: is the Kaggle account phone-verified?")


def main():
    import torch

    gpus = torch.cuda.device_count()
    print("torch", torch.__version__, "| gpus", [torch.cuda.get_device_name(i) for i in range(gpus)])
    if gpus != JOB["gpus"]:
        raise SystemExit(f"expected {JOB['gpus']} GPUs, got {gpus}: stopping before using quota")

    wait_for_network()
    repo = TMP / "repo"
    sh("git", "clone", "-q", JOB["repo"], repo)
    sh("git", "checkout", "-q", JOB["commit"], cwd=repo)
    env = {**os.environ, "PYTHONPATH": str(repo / "src")}
    cli = ("-m", "ddplab.agent_trace.cli")
    out = WORK / "runs" / JOB["name"]

    if JOB.get("script"):  # it checks its inputs against the version itself
        sh(sys.executable, *JOB["script"], "--input", INPUT, "--version", JOB["dataset_version"],
           "--out", out, "--gpus", gpus, env=env, cwd=repo)  # fmt: skip
        print("JOB DONE", JOB["name"], flush=True)
        return

    if JOB["dataset"]:
        data = find_dataset()
        manifest = json.loads((data / "manifest.json").read_text())
        if manifest["dataset_version"] != JOB["dataset_version"]:
            raise SystemExit(f"dataset {manifest['dataset_version']}, not {JOB['dataset_version']}")
        print("dataset", manifest["dataset_version"], json.dumps(manifest.get("val_loss_baselines")))
    else:  # smoke test: plumbing only, the scores mean nothing
        raw, data = TMP / "synth", TMP / "synth_v1"
        sh(sys.executable, *cli, "synth", "--out", raw, env=env, cwd=repo)
        sh(sys.executable, *cli, "build-dataset", "--raw", raw, "--out", data, env=env, cwd=repo,
           stdout=subprocess.DEVNULL)  # fmt: skip

    args = ["--config", JOB["config"]]
    for o in (f"data.processed_dir={data}", f"train.out_dir={out}", *JOB["overrides"]):
        args += ["--override", o]
    sh(sys.executable, "-m", "torch.distributed.run", "--standalone",
       f"--nproc_per_node={max(gpus, 1)}", *cli, "train", *args, env=env, cwd=repo)  # fmt: skip
    if not JOB["dataset"]:
        sh(sys.executable, *cli, "eval", *args, "--ckpt", out / "final.pt", env=env, cwd=repo)
    if not (out / "final.pt").is_file():
        raise SystemExit("no final.pt")
    print((out / "metrics.jsonl").read_text())
    print("JOB DONE", JOB["name"], flush=True)


if __name__ == "__main__":
    main()
