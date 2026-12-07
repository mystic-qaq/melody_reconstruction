"""Regenerate the exact command line of every run from its checkpoint.

The previous project's appendix quoted a training command that omitted ``--lr 0.0008``, so
following it did not reproduce the paper.  Here the command is rebuilt from the config that
the checkpoint itself carries, and the table is written by this script rather than by hand.
"""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path


def command(config: dict, checkpoint: Path) -> str:
    parts = ["python", "train.py", "--kind", config["encoding"]]
    if config["condition"]:
        parts.append("--condition")
    parts += ["--seed", str(config["seed"]), "--epochs", str(config.get("epochs", 0))]
    parts += ["--batch-size", str(config["batch_size"]), "--lr", f"{config['lr']:g}"]
    parts += ["--weight-decay", f"{config['weight_decay']:g}", "--ema", f"{config['ema']:g}"]
    arch = config["arch"]
    parts += ["--width", str(arch["width"]), "--depth", str(arch["depth"]),
              "--heads", str(arch["heads"]), "--dropout", f"{arch['dropout']:g}"]
    parts += ["--augment", str(config["augment"])]
    parts += ["--out", f"runs/{checkpoint.parent.name}"]
    return " ".join(shlex.quote(part) for part in parts)


def main(arguments) -> None:
    rows = []
    for path in sorted(arguments.output.glob("*/history.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows.append((payload["run"], command(payload["config"], path)))
    if not rows:
        raise SystemExit("no history.json found")
    body = "\n".join(
        "\\texttt{\\small " + name.replace("_", "\\_") + "} & \\texttt{\\scriptsize " +
        command_text.replace("_", "\\_") + "} \\\\" for name, command_text in rows)
    text = f"""\\begin{{table}}[htbp]
\\centering
\\caption{{每个运行的训练命令，由检查点内的 config 反向生成（\\code{{paper/commands.py}}），
不是手写。}}
\\label{{tab:commands}}
\\begin{{tabular}}{{@{{}}>{{\\raggedright\\arraybackslash}}p{{0.22\\linewidth}}>{{\\raggedright\\arraybackslash}}p{{0.72\\linewidth}}@{{}}}}
\\toprule
运行 & 命令 \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    arguments.out.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(rows)} commands written to {arguments.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--out", type=Path, default=Path("paper/tables/tab_commands.tex"))
    main(parser.parse_args())
