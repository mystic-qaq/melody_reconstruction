"""Run the post-training pipeline for every finished checkpoint, one job per GPU.

Each job is generation, then reconstruction, then the generation metrics.  Controllability
is added for the four seed-4721 models, and the classical baselines run once on the CPU.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

RUNS = ("gene_P_s4721", "gene_A_s4721", "gene_P_s4722", "gene_A_s4722",
        "event_P_s4721", "event_A_s4721", "event_P_s4722", "event_A_s4722")
EXTRA = ("gene_P_aug0_s4721", "gene_P_w96d3_s4721", "gene_P_w128d4_s4721")
CONTROL = ("gene_P_s4721", "gene_A_s4721", "event_P_s4721", "event_A_s4721")


def free_memory() -> dict[int, int]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.total,memory.used",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return {0: 10**6}
    table = {}
    for line in out.strip().splitlines():
        index, total, used = (int(part) for part in line.split(","))
        table[index] = total - used
    return table


def pipeline(root: Path, name: str, python: str) -> str:
    checkpoint = f"runs/{name}/checkpoint.pt"
    out = f"output/{name}"
    extra = " --ngram" if name.startswith("gene") else ""
    steps = [f"{python} -u sample.py --checkpoint {checkpoint} --out {out} --count 256",
             f"{python} -u evaluate.py --checkpoint {checkpoint} --out {out} --repeats 4{extra}",
             f"{python} -u gen_eval.py --input {out} --out {out}"]
    if name in CONTROL:
        steps.append(f"{python} -u controllability.py --checkpoint {checkpoint} --out output")
    return " && ".join(steps)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--need", type=int, default=8000)
    parser.add_argument("--only", default="")
    parser.add_argument("--extras", action="store_true")
    arguments = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    names = list(RUNS) + (list(EXTRA) if arguments.extras else [])
    if arguments.only:
        wanted = {name.strip() for name in arguments.only.split(",")}
        names = [name for name in names if name in wanted]
    pending, running, failures = list(names), {}, []  # name -> (process, gpu)
    print(f"{len(pending)} pipelines", flush=True)
    while pending or running:
        memory = free_memory()
        busy = {gpu for _, gpu in running.values()}
        free = sorted((-left, index) for index, left in memory.items()
                      if index not in busy and left >= arguments.need)
        while pending and free:
            _, gpu = free.pop(0)
            name = pending.pop(0)
            log = open(root / "logs" / f"eval_{name}.log", "w", encoding="utf-8")
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            process = subprocess.Popen(["bash", "-lc", pipeline(root, name, arguments.python)],
                                       cwd=root, env=environment, stdout=log,
                                       stderr=subprocess.STDOUT)
            running[name] = (process, gpu)
            print(f"start {name} on gpu {gpu}", flush=True)
        time.sleep(15)
        for name, (process, gpu) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            del running[name]
            if code == 0:
                print(f"done  {name} (gpu {gpu})", flush=True)
            else:
                failures.append(name)
                print(f"FAIL  {name} (gpu {gpu}, exit {code})", flush=True)
    print(f"failures: {failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
