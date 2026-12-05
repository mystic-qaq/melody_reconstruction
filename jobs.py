"""Launch the training grid on the local GPUs and wait for every job.

Each job is one (encoding, condition, seed) cell.  The scheduler keeps a fixed number of
jobs alive, assigns the GPUs with the most free memory, and retries a job on a different
device if it dies of an out-of-memory error.  Logs go to ``logs/<name>.log``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

EPOCHS = 240
SEEDS = (4721, 4722)

MAIN = [
    (f"{kind}_{'P' if condition else 'A'}_s{seed}",
     ["--kind", kind, "--seed", str(seed)] + (["--condition"] if condition else []))
    for seed in SEEDS for kind in ("gene", "event") for condition in (True, False)
]

EXTRA = [
    # Does the transposition augmentation, undirected by any condition, flatten the key?
    ("gene_P_aug0_s4721", ["--kind", "gene", "--condition", "--seed", "4721", "--augment", "0"]),
    # Capacity ladder at matched epochs; the main model is the w256d6h8 point.
    ("gene_P_w96d3_s4721", ["--kind", "gene", "--condition", "--seed", "4721",
                            "--width", "96", "--depth", "3", "--heads", "4"]),
    ("gene_P_w128d4_s4721", ["--kind", "gene", "--condition", "--seed", "4721",
                             "--width", "128", "--depth", "4", "--heads", "4"]),
    ("gene_P_w384d6_s4721", ["--kind", "gene", "--condition", "--seed", "4721",
                             "--width", "384", "--depth", "6", "--heads", "8"]),
    # (kept in the list for completeness; the paper only needs the small end of the ladder)
]


def gpu_memory() -> dict[int, int]:
    """Free memory in MiB for every visible device."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.total,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return {0: 10**6}
    table = {}
    for line in out.strip().splitlines():
        index, total, used = (int(part) for part in line.split(","))
        table[index] = total - used
    return table


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--only", default="", help="comma separated job names")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--need", type=int, default=6000,
                        help="minimum free memory in MiB required to start a job")
    arguments = parser.parse_args(argv)

    jobs = MAIN + EXTRA
    if arguments.only:
        wanted = {name.strip() for name in arguments.only.split(",") if name.strip()}
        jobs = [job for job in jobs if job[0] in wanted]
    root = Path(__file__).resolve().parent
    (root / "logs").mkdir(exist_ok=True)
    (root / "runs").mkdir(exist_ok=True)

    pending = list(jobs)
    running: dict[str, tuple[subprocess.Popen, int]] = {}
    attempts: dict[str, int] = {}
    failures = []
    print(f"{len(pending)} jobs, concurrency {arguments.concurrency}", flush=True)
    while pending or running:
        memory = gpu_memory()
        busy = {gpu for _, gpu in running.values()}
        free = sorted((-left, index) for index, left in memory.items()
                      if index not in busy and left >= arguments.need)
        while pending and len(running) < arguments.concurrency and free:
            _, gpu = free.pop(0)
            name, extra = pending.pop(0)
            command = [arguments.python, "-u", "train.py", "--epochs", str(arguments.epochs),
                       "--out", f"runs/{name}", "--resume"] + extra
            if arguments.dry_run:
                print(f"[dry] gpu {gpu} ({memory[gpu]} MiB free) {' '.join(command)}")
                continue
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            log = open(root / "logs" / f"{name}.log", "w", encoding="utf-8")
            process = subprocess.Popen(command, cwd=root, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT)
            running[name] = (process, gpu)
            attempts[name] = attempts.get(name, 0) + 1
            print(f"start {name} on gpu {gpu} ({memory[gpu]} MiB free)", flush=True)
        if arguments.dry_run:
            pending.clear()
        time.sleep(20)
        for name, (process, gpu) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            del running[name]
            text = (root / "logs" / f"{name}.log").read_text(encoding="utf-8", errors="replace")
            if code == 0:
                print(f"done  {name} (gpu {gpu})", flush=True)
            elif "out of memory" in text.lower() and attempts[name] < 3:
                print(f"retry {name}: out of memory on gpu {gpu}", flush=True)
                pending.insert(0, next(job for job in jobs if job[0] == name))
            else:
                print(f"FAIL  {name} (gpu {gpu}, exit {code})", flush=True)
                failures.append(name)
    print(json.dumps({"failures": failures, "attempts": attempts}, ensure_ascii=False), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
