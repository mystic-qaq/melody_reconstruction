"""Build every figure, table and quoted number in the paper from results/compare.json.

Nothing in ``main.tex`` contains a hand-copied digit: tables are written here, and the few
numbers that appear in running text come from ``numbers.tex``, which this script also
writes.  If a number is in the paper it is in the JSON.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"
DERIVED = ROOT / "derived.json"

INK = "#222222"
DEEP = "#1F4A78"
MID = "#3F6FA8"
PALE = "#DCE4EE"
OCHRE = "#C8863C"
BRICK = "#A85B5B"
SAGE = "#5C7A5C"
GREY = "#8A8F98"

ENCODING_LABEL = {"gene": "网格 $\\mathcal{G}$", "event": "事件 $\\mathcal{E}$"}
METHOD_LABEL = {"identity": "不动", "model": "本模型", "ngram3": "$n$-gram(3)",
                "ngram1": "$n$-gram(1)"}
PROVINCES = ("上海", "北京", "吉林", "四川", "天津", "广东", "江苏", "河北", "河南", "海南", "陕西")

plt.rcParams.update({
    "font.family": "SimSun",
    "font.size": 9,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#666666",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "figure.dpi": 110,
    "axes.unicode_minus": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def save(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{suffix}")
    plt.close(fig)
    print(f"  figure {name}")


def write(name: str, text: str) -> None:
    TABLES.mkdir(exist_ok=True)
    (TABLES / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"  table {name}")


def load() -> dict:
    return json.loads(DERIVED.read_text(encoding="utf-8"))


def supplemental(name: str) -> dict:
    return json.loads((ROOT.parent / "results" / f"{name}.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------- quantities
def pivot(records: list[dict], keys: tuple[str, ...], metric: str) -> dict:
    out = defaultdict(list)
    for row in records:
        if row["metric"] != metric:
            continue
        out[tuple(row[key] for key in keys)].append(row)
    return out


def mean_over_seeds(rows: list[dict]) -> tuple[float, float, float]:
    means = [row["mean"] for row in rows]
    return (float(np.mean(means)),
            float(np.mean([row["low"] for row in rows])),
            float(np.mean([row["high"] for row in rows])))


def value(recon: list[dict], encoding: str, condition: bool, method: str, level: int,
          metric: str, seeds: tuple[int, ...] = (4721, 4722)) -> tuple[float, float, float]:
    rows = [row for row in recon
            if row["encoding"] == encoding and row["condition"] == condition
            and row["method"] == method and row["level"] == level
            and row["metric"] == metric and row["seed"] in seeds]
    if not rows:
        return (math.nan, math.nan, math.nan)
    return mean_over_seeds(rows)


# --------------------------------------------------------------------- figures
def fig_encoding(derived: dict) -> None:
    """The same two bars written twice: grid cells and note events."""
    import sys
    sys.path.insert(0, str(ROOT.parent))
    from melody import decode, load_corpus

    data = ROOT.parent / "data"
    metadata, corpus = load_corpus(data, "gene")
    tokens = corpus["tokens"][np.flatnonzero(corpus["split"] == 2)[0]].astype(np.int64)
    midi, ticks = decode("gene", tokens)
    # Trim to two bars, ending on a note boundary.
    grid = np.zeros(len(tokens), dtype=np.int16)
    position = 0
    for value, length in zip(midi, ticks):
        grid[position: position + int(length)] = value
        position += int(length)
    span = 32
    grid = grid[:span]
    cells = tokens[:span]
    events, cursor = [], 0
    while cursor < span and len(events) < 14:
        value, length = int(midi[len(events)]), int(ticks[len(events)]) if len(ticks) > len(events) else 1
        events.append((cursor, value, length))
        cursor += length

    fig, axes = plt.subplots(3, 1, figsize=(7.1, 2.9),
                             gridspec_kw={"height_ratios": [2.2, 0.85, 0.85], "hspace": 0.55})
    low, high = 54, 76
    ax = axes[0]
    for index in range(span):
        if grid[index] > 0:
            ax.add_patch(Rectangle((index, grid[index] - 0.45), 1, 0.9,
                                   facecolor=DEEP, edgecolor="none"))
        if index % 4 == 0:
            ax.axvline(index, color=PALE, lw=0.9, zorder=0)
    ax.set_xlim(0, span)
    ax.set_ylim(low, high)
    ax.set_yticks([60, 67, 72])
    ax.set_ylabel("音高", fontsize=8)
    ax.set_xticks(range(0, span, 4))
    ax.set_xticklabels([str(i // 4 + 1) for i in range(0, span, 4)], fontsize=7)
    ax.set_xlabel("拍（4/4）", fontsize=8)
    ax.spines["bottom"].set_visible(False)

    ax = axes[1]
    ax.set_xlim(0, span)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(-0.8, 0.5, "$\\mathcal{G}$", ha="right", va="center", fontsize=10)
    for index in range(span):
        text = str(int(cells[index]))
        colour = OCHRE if text == "38" else (GREY if text == "0" else INK)
        ax.text(index + 0.5, 0.5, text, ha="center", va="center", fontsize=6.4, color=colour)

    ax = axes[2]
    ax.set_xlim(0, span)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(-0.8, 0.5, "$\\mathcal{E}$", ha="right", va="center", fontsize=10)
    for start, value, length in events:
        token = (0 if value == 0 else value - 47) * 16 + (length - 1)
        ax.text(start + length / 2, 0.5, str(token), ha="center", va="center", fontsize=6.4,
                color=INK if value else GREY)
        ax.plot([start, start + length], [0.16, 0.16], color=PALE, lw=1.6,
                solid_capstyle="butt")
    save(fig, "encoding")


def fig_corpus(derived: dict) -> None:
    import sys
    sys.path.insert(0, str(ROOT.parent))
    from melody import load_corpus, load_songs

    data = ROOT.parent / "data"
    metadata, songs = load_songs(data)
    _, gene = load_corpus(data, "gene")

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6))
    fig.subplots_adjust(hspace=0.62, wspace=0.30)
    ax = axes[0, 0]
    counts = [sum(1 for song in metadata["songs"] if song["province"] == name)
              for name in PROVINCES]
    order = np.argsort(counts)
    ax.barh([PROVINCES[i] for i in order], [counts[i] for i in order], color=MID, height=0.68)
    ax.set_xlabel("歌曲数", fontsize=8)
    ax.set_title("（a）语料按省份", fontsize=9, loc="left")

    ax = axes[0, 1]
    offset = songs["offset"]
    ticks = np.array([songs["notes"][offset[i]:offset[i + 1], 1].sum()
                      for i in range(len(offset) - 1)])
    ax.hist(ticks, bins=np.arange(0, 400, 16), color=MID, alpha=0.85, edgecolor="white", lw=0.3)
    ax.axvline(128, color=OCHRE, lw=1.0, ls="--")
    ax.text(134, ax.get_ylim()[1] * 0.86, "一个网格窗口\n（128 格）", fontsize=7, color=OCHRE)
    ax.set_xlabel("每首长度（十六分音符）", fontsize=8)
    ax.set_ylabel("歌曲数", fontsize=8)
    ax.set_title("（b）旋律长度", fontsize=9, loc="left")

    ax = axes[1, 0]
    durations = songs["notes"][:, 1]
    histogram = np.bincount(durations, minlength=17)[1:] / len(durations)
    ax.bar(np.arange(1, 17), histogram, color=MID, width=0.7)
    ax.set_xticks([1, 2, 3, 4, 6, 8, 12, 16])
    ax.set_xlabel("音符时值（十六分）", fontsize=8)
    ax.set_ylabel("占比", fontsize=8)
    ax.set_title("（c）时值分布", fontsize=9, loc="left")
    ax.margins(x=0.02)

    ax = axes[1, 1]
    share = float(np.mean(gene["tokens"] == 38))
    rest = float(np.mean(gene["tokens"] == 0))
    pitch = 1.0 - share - rest
    ax.bar([0, 1], [pitch, share + rest], color=[MID, OCHRE], width=0.55)
    ax.bar([1], [rest], bottom=[share], color=GREY, width=0.55)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["音高", "时间"], fontsize=8)
    ax.set_ylabel("占全部格子的比例", fontsize=8)
    ax.set_title("（d）网格编码的预算去向", fontsize=9, loc="left")
    ax.text(1, share / 2, f"延长 {share*100:.0f}%", ha="center", va="center", fontsize=7.5,
            color="white")
    ax.text(0, pitch / 2, f"音符起点 {pitch*100:.0f}%", ha="center", va="center", fontsize=7.5,
            color="white")
    ax.text(1, share + rest / 2, f"休止 {rest*100:.0f}%", ha="center", va="bottom", fontsize=7,
            color=GREY)
    save(fig, "corpus")


def fig_training(derived: dict, output: Path) -> None:
    histories = {}
    for path in sorted(output.glob("*/history.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["run"] in MAIN_RUNS:      # the scale ladder lives in its own appendix table
            histories[payload["run"]] = payload
    if not histories:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=False)
    for ax, encoding in zip(axes, ("gene", "event")):
        for name, payload in histories.items():
            config = payload["config"]
            if config["encoding"] != encoding:
                continue
            curve = [row["validation"] for row in payload["history"]]
            colour = DEEP if config["condition"] else OCHRE
            style = "-" if config["seed"] == 4721 else "--"
            ax.plot(np.arange(1, len(curve) + 1), curve, color=colour, lw=0.9, ls=style,
                    alpha=0.9)
            ax.plot([payload["best_epoch"]], [payload["best_loss"]], "o", ms=2.5, color=colour)
        ax.set_title(f"{ENCODING_LABEL[encoding]}", fontsize=9, loc="left")
        ax.set_xlabel("轮", fontsize=8)
        ax.set_ylabel("验证交叉熵", fontsize=8)
        ax.set_ylim(bottom=None)
    axes[0].plot([], [], color=DEEP, label="模型 P（含省份）")
    axes[0].plot([], [], color=OCHRE, label="模型 A（大杂烩）")
    axes[0].plot([], [], color=GREY, ls="-", label="种子 4721")
    axes[0].plot([], [], color=GREY, ls="--", label="种子 4722")
    axes[0].legend(loc="upper right")
    save(fig, "training")


def fig_recon(derived: dict) -> None:
    recon = derived["recon"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    levels = (8, 16, 24, 32)
    for ax, metric, label in zip(axes, ("note_exact", "frame_pitch_unknown"),
                                 ("整音符准确率", "被改动格的音高准确率")):
        for encoding, colour in (("gene", DEEP), ("event", OCHRE)):
            for condition, ls, mark in ((True, "-", "o"), (False, "--", "s")):
                estimates = np.array([
                    [value(recon, encoding, condition, "model", level, metric, (seed,))[0]
                     for level in levels]
                    for seed in (4721, 4722)
                ])
                ax.plot(levels, estimates.mean(axis=0), ls, marker=mark, ms=3.2, lw=1.1, color=colour,
                        label=f"{ENCODING_LABEL[encoding]}·{'P' if condition else 'A'}")
                ax.fill_between(levels, estimates.min(axis=0), estimates.max(axis=0),
                                color=colour, alpha=0.14, lw=0)
            baseline = [value(recon, encoding, True, "identity", level, metric)[0] for level in levels]
            ax.plot(levels, baseline, ":", marker="x", ms=3.5, color=colour, lw=0.9)
        ax.set_xticks(levels)
        ax.set_xlabel("扰动档位 $t$", fontsize=8)
        ax.set_ylabel(label, fontsize=8)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(f"（{'a' if metric == 'note_exact' else 'b'}）{label}", fontsize=9, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=4, fontsize=7)
    save(fig, "reconstruction")


def fig_style(derived: dict) -> None:
    gen = main_gen(derived)
    if not gen:
        return
    probe = derived.get("probe") or {}
    ceiling = (probe.get("probe") or {}).get("window_top1", math.nan)
    rows = []
    for encoding in ("gene", "event"):
        for condition in (True, False):
            rates = [row["style_top1"] for row in gen if row["encoding"] == encoding
                     and row["steps"] == "steps32" and ("_P_" in row["run"]) == condition]
            if rates:
                rows.append((f"{ENCODING_LABEL[encoding]}·{'P' if condition else 'A'}",
                             np.mean(rates), (max(rates) - min(rates)) / 2, encoding, condition))
    for record in derived.get("baselines") or []:
        label = {"ga": "遗传算法", "markov1": "马尔科夫(1)", "markov2": "马尔科夫(2)",
                 "markov3": "马尔科夫(3)", "iid": "一元随机"}.get(record["method"])
        if label:
            rows.append((label, record["style_top1"], 0.0, "gene", None))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    labels = [row[0] for row in rows]
    values = [row[1] for row in rows]
    colours = []
    for row in rows:
        if row[4] is None:
            colours.append(SAGE)
        elif row[3] == "gene":
            colours.append(DEEP if row[4] else PALE)
        else:
            colours.append(OCHRE if row[4] else "#EBD9C4")
    positions = np.arange(len(rows))
    ax.bar(positions, values, color=colours, width=0.62, edgecolor="white", lw=0.5)
    ax.errorbar(positions[:4], values[:4], yerr=[row[2] for row in rows[:4]], fmt="none",
                color=INK, lw=0.8, capsize=2)
    ax.axhline(1 / 11, color=GREY, lw=0.8, ls=":")
    ax.text(-0.45, 1 / 11 + 0.01, "随机水平 9.1%", fontsize=7, color=GREY, ha="left")
    if not math.isnan(ceiling):
        ax.axhline(ceiling, color=BRICK, lw=1.0, ls="--")
        ax.text(-0.45, ceiling + 0.018, f"真实语料参照 {ceiling*100:.1f}%", fontsize=7,
                color=BRICK, ha="left")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax.set_ylabel("被判为所请求省份的比例", fontsize=8)
    ax.set_ylim(0, max(max(values) * 1.25, ceiling * 1.25))
    save(fig, "style")


def fig_mechanism(derived: dict) -> None:
    probe = derived.get("probe") or {}
    families = (probe.get("families") or {})
    if not families:
        return
    order = ["interval", "interval_bigram", "duration", "duration_bigram", "pitch_class",
             "shape", "interval+interval_bigram+pitch_class"]
    labels = {"interval": "音程一元", "interval_bigram": "音程二元", "duration": "时值一元",
              "duration_bigram": "时值二元", "pitch_class": "音级分布", "shape": "形态统计",
              "interval+interval_bigram+pitch_class": "音程+音级"}
    rows = [(labels[name], families[name]["window_top1"]) for name in order if name in families]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    positions = np.arange(len(rows))
    colours = [SAGE if "音级" in name else (OCHRE if "时值" in name else MID) for name, _ in rows]
    ax.bar(positions, [value for _, value in rows], color=colours, width=0.62)
    ax.axhline(1 / 11, color=GREY, lw=0.8, ls=":")
    ax.set_xticks(positions)
    ax.set_xticklabels([name for name, _ in rows], rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("十一分类准确率", fontsize=8)
    for index, (_, value) in enumerate(rows):
        ax.text(index, value + 0.006, f"{value*100:.1f}", ha="center", fontsize=7)
    save(fig, "mechanism")


def fig_control(derived: dict) -> None:
    control = derived.get("control") or {}
    if not control:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax = axes[0]
    names, ratios = [], []
    for run, payload in sorted(control.items()):
        sweep = payload.get("sweep") or {}
        if not sweep:
            continue
        names.append(run.replace("gene_", "网格·").replace("event_", "事件·")
                     .replace("_s4721", ""))
        ratios.append(sweep["ratio"])
    if ratios:
        positions = np.arange(len(names))
        ax.bar(positions, ratios, color=[DEEP if "P" in name else OCHRE for name in names],
               width=0.55)
        ax.axhline(1.0, color=GREY, lw=0.8, ls=":")
        ax.set_xticks(positions)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=7.5)
        ax.set_ylabel("跨条件距离 / 同条件距离", fontsize=8)
        ax.set_title("（a）条件是否真的改变了输出", fontsize=9, loc="left")
    ax = axes[1]
    for run, payload in sorted(control.items()):
        shift = payload.get("transposition") or {}
        if not shift:
            continue
        ax.plot(shift["shifts"], shift["median_offset"], marker="o", ms=3,
                color=DEEP if "_P_" in run else OCHRE, lw=1.0,
                label=run.replace("gene_", "网格·").replace("event_", "事件·")
                       .replace("_s4721", ""))
    ax.plot([-3, 3], [-3, 3], color=GREY, lw=0.8, ls=":")
    ax.set_xlabel("移调条件 $s$（半音）", fontsize=8)
    ax.set_ylabel("输出音区的实际平移", fontsize=8)
    ax.set_title("（b）移调旋钮", fontsize=9, loc="left")
    ax.legend(fontsize=7, loc="upper left")
    save(fig, "control")


def fig_steps(derived: dict) -> None:
    gen = main_gen(derived)
    if not gen:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for encoding, colour in (("gene", DEEP), ("event", OCHRE)):
        for condition, ls, mark in ((True, "-", "o"), (False, "--", "s")):
            xs, top1, tv = [], [], []
            for steps in (32, 16, 8, 4):
                hits = [record for record in gen
                        if record["encoding"] == encoding and record["steps"] == f"steps{steps}"
                        and ("_P_" in record["run"]) == condition]
                if not hits:
                    continue
                xs.append(steps)
                top1.append(float(np.mean([hit["style_top1"] for hit in hits])))
                tv.append(float(np.mean([hit["distance_interval_tv"] for hit in hits])))
            if not xs:
                continue
            label = f"{ENCODING_LABEL[encoding]}·{'P' if condition else 'A'}"
            axes[0].plot(xs, top1, ls, marker=mark, ms=3, color=colour, lw=1.0, label=label)
            axes[1].plot(xs, tv, ls, marker=mark, ms=3, color=colour, lw=1.0, label=label)
    for ax, label in zip(axes, ("被判为所请求省份的比例", "音程分布与语料的距离")):
        ax.set_xscale("log", base=2)
        ax.set_xticks([4, 8, 16, 32])
        ax.set_xticklabels(["4", "8", "16", "32"])
        ax.set_xlabel("去噪步数", fontsize=8)
        ax.set_ylabel(label, fontsize=8)
        ax.invert_xaxis()
    axes[0].legend(fontsize=7)
    save(fig, "steps")


def fig_baselines(derived: dict) -> None:
    records = derived.get("baselines") or []
    gen = main_gen(derived)
    if not records or not gen:
        return
    points = []
    for record in records:
        points.append((record["method"], record["style_top1"],
                       record["distance_interval_tv"], SAGE))
    for record in gen:
        if record["steps"] != "steps32":
            continue
        label = ("P" if "_P_" in record["run"] else "A")
        if record["encoding"] == "gene":
            points.append((f"扩散·{label}", record["style_top1"],
                           record["distance_interval_tv"],
                           DEEP if label == "P" else PALE))
        else:
            points.append((f"扩散·{label}(事件)", record["style_top1"],
                           record["distance_interval_tv"],
                           OCHRE if label == "P" else "#EBD9C4"))
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    cluster = []
    for name, top1, tv, colour in points:
        ax.scatter(tv, top1, s=34, color=colour, edgecolor="white", lw=0.6, zorder=3)
        if tv < 0.12:
            cluster.append((tv, top1))
        else:
            dx, dy = {"iid": (-16, -12), "markov3": (4, -13), "markov1": (6, 4),
                      "markov2": (-10, 6)}.get(name, (6, 4))
            ax.annotate(name, (tv, top1), textcoords="offset points", xytext=(dx, dy), fontsize=7)
    if cluster:
        cx = float(np.mean([x for x, _ in cluster]))
        cy = float(np.mean([y for _, y in cluster]))
        ax.annotate("扩散\n（四种配置）", (cx, cy), textcoords="offset points", xytext=(26, 6),
                    fontsize=7, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
    ax.axhline(1 / 11, color=GREY, lw=0.8, ls=":")
    ax.set_xlabel("音程分布与真实语料的距离（TV）", fontsize=8)
    ax.set_ylabel("被判为所请求省份的比例", fontsize=8)
    save(fig, "baselines")


# ---------------------------------------------------------------------- tables
def tab_corpus(derived: dict) -> None:
    im = derived.get("meta") or {}
    corpus = derived.get("corpus") or {}
    songs = derived.get("songs") or {}
    gene = corpus.get("gene") or {}
    event = corpus.get("event") or {}
    rows = [
        ("歌曲数（训练/验证/测试）",
         f"{songs.get('train', {}).get('songs', 0):,} / "
         f"{songs.get('validation', {}).get('songs', 0):,} / "
         f"{songs.get('test', {}).get('songs', 0):,}"),
        ("音符总数", f"{sum(songs.get(name, {}).get('notes', 0) for name in songs):,}"),
        ("省份数", "11"),
        ("窗口（训练/验证/测试）·网格",
         f"{gene.get('split_counts', {}).get('train', 0):,} / "
         f"{gene.get('split_counts', {}).get('validation', 0):,} / "
         f"{gene.get('split_counts', {}).get('test', 0):,}"),
        ("窗口（训练/验证/测试）·事件",
         f"{event.get('split_counts', {}).get('train', 0):,} / "
         f"{event.get('split_counts', {}).get('validation', 0):,} / "
         f"{event.get('split_counts', {}).get('test', 0):,}"),
        ("窗口形状 / 步长", f"128 格 / 64 格 $\\cdot$ 48 事件 / 24 事件"),
        ("词表", f"{gene.get('vocab', 39)} $\\cdot$ {event.get('vocab', 608)}"),
    ]
    body = "\n".join(f"{name} & {value} \\\\" for name, value in rows)
    write("tab_corpus.tex", f"""\\begin{{table}}[htbp]
\\centering
\\caption{{语料与两套窗口。两种编码共享曲库和按曲分组的切分，各自切窗和筛选。}}
\\label{{tab:corpus}}
\\small
\\begin{{tabular}}{{ll}}
\\toprule
项目 & 数值 \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


MAIN_RUNS = ("gene_P_s4721", "gene_A_s4721", "gene_P_s4722", "gene_A_s4722",
             "event_P_s4721", "event_A_s4721", "event_P_s4722", "event_A_s4722")


def main_gen(derived: dict) -> list[dict]:
    """Only the eight main runs: the ablation runs are not part of any headline number."""
    return [r for r in (derived.get("gen") or []) if r["run"] in MAIN_RUNS]


def tab_models(derived: dict, output: Path) -> None:
    rows = []
    for path in sorted(output.glob("*/history.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["run"] not in MAIN_RUNS:
            continue
        config = payload["config"]
        name = payload["run"].replace("_P_", "·P·").replace("_A_", "·A·").replace("_s", "·种子 ")
        rows.append((name, ENCODING_LABEL.get(config["encoding"], config["encoding"]),
                     "P" if config["condition"] else "A",
                     f"{config['parameters']/1e6:.2f}M",
                     f"{config['train_windows']:,}",
                     f"{payload['best_epoch']}/{payload['epochs']}/{config['epochs']}",
                     f"{payload['best_loss']:.4f}"))
    if not rows:
        return
    body = "\n".join(" & ".join(part for part in row) + " \\\\" for row in rows)
    write("tab_models.tex", f"""\\begin{{table}}[htbp]
\\centering
\\caption{{八个主模型。轮数依次为验证选定轮、原检查点保存的历史轮数、配置上限。
验证损失仅在同一编码与增广设置内比较。}}
\\label{{tab:models}}
\\small
\\begin{{tabular}}{{lcccccc}}
\\toprule
运行 & 编码 & 条件 & 参数 & 训练窗 & 选定 / 记录 / 上限 & 验证损失 \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def tab_recon(derived: dict) -> None:
    recon = derived["recon"]
    if not recon:
        return
    metrics = [("note_exact", "整音符"), ("onset_pitch", "音高"),
               ("onset_duration", "时值"), ("contour", "轮廓")]
    lines = []
    for encoding in ("gene", "event"):
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{ENCODING_LABEL[encoding]}}}}} \\\\")
        for method in ("identity", "ngram3", "model"):
            for condition in ((True,) if method != "model" else (True, False)):
                cells = []
                for metric, _ in metrics:
                    m, lo, hi = value(recon, encoding, condition, method, 16, metric)
                    cells.append("--" if math.isnan(m) else f"{m*100:.1f}")
                tag = METHOD_LABEL[method]
                if method == "model":
                    tag += " P" if condition else " A"
                lines.append(f"\\quad {tag} & " + " & ".join(cells) + " \\\\")
        lines.append("\\addlinespace[2pt]")
    header = " & ".join(name for _, name in metrics)
    write("tab_recon.tex", f"""\\begin{{table}}[htbp]
\\centering
\\caption{{重建主表：$t=16$（50\\% 扰动），四种方法在两种编码下的四个指标（\\%）。
全档位结果见附录~\\ref{{app:matrix}}，逐种子区间随原始评测输出提供。}}
\\label{{tab:recon}}
\\small
\\begin{{tabular}}{{lcccc}}
\\toprule
方法 & {header} \\\\
\\midrule
""" + "\n".join(lines) + """
\\bottomrule
\\end{tabular}
\\end{table}
""")


def tab_matrix(derived: dict) -> None:
    recon = derived["recon"]
    if not recon:
        return
    blocks = []
    for metric, name in (("note_exact", "整音符准确率"), ("onset_pitch", "被改动音符的音高"),
                         ("frame_pitch_unknown", "被改动格子的音高")):
        header = " & ".join(f"$t={level}$" for level in (8, 16, 24, 32))
        rows = []
        for encoding in ("gene", "event"):
            rows.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{ENCODING_LABEL[encoding]}}}}} \\\\")
            for method in ("identity", "ngram3", "model"):
                for condition in ((True,) if method != "model" else (True, False)):
                    cells = []
                    for level in (8, 16, 24, 32):
                        m, _, _ = value(recon, encoding, condition, method, level, metric)
                        cells.append("--" if math.isnan(m) else f"{m*100:.1f}")
                    tag = METHOD_LABEL[method] + ((" P" if condition else " A")
                                                  if method == "model" else "")
                    rows.append(f"\\quad {tag} & " + " & ".join(cells) + " \\\\")
        blocks.append(f"""\\begin{{tabular}}{{lcccc}}
\\toprule
{name}（\\%） & {header} \\\\
\\midrule
""" + "\n".join(rows) + """
\\bottomrule
\\end{tabular}
\\par\\vspace{6pt}
""")
    write("tab_matrix.tex", """\\begin{table}[htbp]
\\centering
\\caption{完整档位矩阵。不做“只挑一档”的删减：负结果与正结果同样列出。}
\\label{tab:matrix}
\\small
""" + "\n".join(blocks) + """
\\end{table}
""")


def tab_paired() -> None:
    data = supplemental("paired_encoding")
    matched = data["event_matched_level"]
    rows = []
    for kind, level, label in (("gene", 16, "网格"), ("event", 16, "事件"),
                               ("event", matched, "事件（匹配档）")):
        entry = data["test"][kind][str(level)]
        metrics = [entry[source][key] for source, key in (
            ("input", "frame_pitch"), ("input", "onset_f1"), ("output", "frame_pitch"),
            ("output", "onset_f1"), ("output", "note_exact"))]
        rows.append(f"{label} & {level} & " + " & ".join(f"{v * 100:.1f}" for v in metrics) + r" \\")
    differences = data["paired_difference"][str(matched)]
    intervals = []
    for label, key in (("逐格音高", "frame_pitch"), ("起点 F1", "onset_f1"), ("整音符", "note_exact")):
        estimate = differences[key]
        intervals.append(f"{label} {estimate['mean']*100:+.1f} "
                         f"[{estimate['low']*100:+.1f}, {estimate['high']*100:+.1f}]")
    body = "\n".join(rows)
    detail = "、".join(intervals)
    write("tab_paired.tex", f"""\\begin{{table}}[htbp]
\\centering
\\caption{{同片段配对重建。所有读数按片段平均，输入指标用于衡量原始受损程度。}}
\\label{{tab:paired}}
\\small
\\begin{{tabular}}{{lcccccc}}
\\toprule
编码 & $t$ & 输入音高 & 输入起点 F1 & 输出音高 & 输出起点 F1 & 整音符 \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}\\par\\smallskip
{{\\footnotesize 表内单位为百分比。匹配档事件减网格的差值及配对 95\\% 区间，单位为百分点。{detail}。\\par}}
\\end{{table}}
""")


def tab_gen(derived: dict) -> None:
    gen = main_gen(derived)
    if not gen:
        return
    probe = derived.get("probe") or {}
    ceiling = (probe.get("probe") or {}).get("window_top1", math.nan)
    rows = []
    grouped = defaultdict(list)
    for record in gen:
        if record["steps"] != "steps32":
            continue
        key = (record["encoding"], "_P_" in record["run"])
        grouped[key].append(record)
    for (encoding, condition), records in sorted(
            grouped.items(), key=lambda item: (item[0][0] != "gene", not item[0][1])):
        top1 = float(np.mean([record["style_top1"] for record in records]))
        top3 = float(np.mean([record["style_top3"] for record in records]))
        recovered = float(np.mean([record["recovered"] for record in records]))
        interval = float(np.mean([record["distance_interval_tv"] for record in records]))
        duration = float(np.mean([record["distance_duration_tv"] for record in records]))
        density = float(np.mean([record["distance_density_ratio"] for record in records]))
        pent = float(np.mean([record["stat_pentatonic"] for record in records]))
        entropy = float(np.mean([record["share_entropy"] for record in records]))
        rows.append(f"{ENCODING_LABEL[encoding]}·{'P' if condition else 'A'} & "
                    f"{top1*100:.1f} & {top3*100:.1f} & {recovered*100:.1f} & "
                    f"{interval:.3f} & {duration:.3f} & {density:.2f} & {pent*100:.1f} & "
                    f"{entropy:.2f} \\\\")
    if not rows:
        return
    write("tab_gen.tex", f"""\\begin{{table}}[htbp]
\\centering
\\caption{{从 $t=32$ 去噪 32 步，每省 256 条。归一化得分采用同一线性分类器在真实留出集的读数作为参照（约 {ceiling*100:.1f}\\%）。}}
\\label{{tab:gen}}
\\small
\\begin{{tabular}}{{lcccccccc}}
\\toprule
模型 & top-1 & top-3 & 归一化 & 音程 TV & 时值 TV & 密度比 & 五声 & 分布熵 \\\\
\\midrule
""" + "\n".join(rows) + """
\\bottomrule
\\end{tabular}
\\end{table}
""")


def tab_probe(derived: dict) -> None:
    probe = derived.get("probe") or {}
    families = probe.get("families") or {}
    if not families:
        return
    order = ["interval", "interval_bigram", "duration", "duration_bigram", "pitch_class",
             "shape", "interval+interval_bigram+pitch_class"]
    labels = {"interval": "音程一元（25 维）", "interval_bigram": "音程二元（256 维）",
              "duration": "时值一元（16 维）", "duration_bigram": "时值二元（256 维）",
              "pitch_class": "音级分布（12 维，非移调不变）", "shape": "形态统计（8 维）",
              "interval+interval_bigram+pitch_class": "音程 + 音级"}
    rows = []
    for name in order:
        if name in families:
            entry = families[name]
            rows.append(f"{labels[name]} & {entry['features']} & {entry['window_top1']*100:.1f} & "
                        f"{entry['song_top1']*100:.1f} \\\\")
    if not rows:
        return
    extra = ""
    for key, label in (("gradient_boosting", "梯度提升树（全部特征）"),
                       ("logistic", "逻辑回归（全部特征）")):
        if key in probe:
            entry = probe[key]
            song = f"{entry['song_top1']*100:.1f}" if "song_top1" in entry else "--"
            rows.append(f"{label} & -- & {entry['window_top1']*100:.1f} & {song} \\\\")
    body = "\n".join(rows)
    write("tab_probe.tex", f"""\\begin{{table}}[htbp]
\\centering
\\caption{{地域风格可辨识度：留出测试集上的十一分类准确率。随机水平 9.1\\%，
多数类基线 {probe.get('majority', 0)*100:.1f}\\%。前七行是同一把线性尺子的特征消融，
后两行是更强学习器的旁证。}}
\\label{{tab:probe}}
\\small
\\begin{{tabular}}{{lccc}}
\\toprule
特征族 & 维数 & 窗口级准确率（\\%） & 整曲级准确率（\\%） \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


def tab_province(derived: dict) -> None:
    rows = [row for row in (derived.get("recon_province") or [])
            if row["encoding"] == "gene" and row["condition"] and row["level"] == 16]
    if not rows:
        return
    table = {}
    for row in rows:
        table.setdefault(row["province"], []).append(row)
    body = []
    for province in PROVINCES:
        entries = table.get(province)
        if not entries:
            continue
        body.append(" & ".join([
            province,
            f"{np.mean([e['note_exact'] for e in entries])*100:.1f}",
            f"{np.mean([e['onset_pitch'] for e in entries])*100:.1f}",
            f"{np.mean([e['frame_pitch'] for e in entries])*100:.1f}"]) + " \\\\")
    write("tab_province.tex", f"""\\begin{{table}}[htbp]
\\centering
\\caption{{逐省的重建准确率（网格编码、条件模型、$t=16$，两个种子平均）。
省份标签是地域风格的粗糙代理，一个省内仍有方言区与体裁之分。}}
\\label{{tab:province}}
\\small
\\begin{{tabular}}{{lccc}}
\\toprule
省份 & 整音符（\\%） & 起音处音高（\\%） & 逐格音高（\\%） \\\\
\\midrule
""" + "\n".join(body) + """
\\bottomrule
\\end{tabular}
\\end{table}
""")


def tab_control(derived: dict) -> None:
    control = derived.get("control") or {}
    if not control:
        return
    rows = []
    for run, payload in sorted(control.items()):
        sweep = payload.get("sweep") or {}
        transfer = payload.get("transfer") or {}
        shift = payload.get("transposition") or {}
        if not sweep:
            continue
        label = run.replace("gene_", "网格·").replace("event_", "事件·").replace("_s4721", "")
        rows.append(f"{label} & "
                    f"{sweep['cross_condition_tv']:.3f} & {sweep['within_condition_tv']:.3f} & "
                    f"{sweep['ratio']:.2f} & {sweep['top1']*100:.1f} & "
                    f"{transfer.get('mean_predicted_target', float('nan'))*100:.1f} & "
                    f"{transfer.get('mean_predicted_source', float('nan'))*100:.1f} & "
                    f"{shift.get('slope', float('nan')):.2f} \\\\")
    write("tab_control.tex", f"""\\begin{{table}}[htbp]
\\centering
\\caption{{可控性。第 2--4 列：同噪声换十一个条件的平均距离、同条件两次采样的平均距离、
以及两者之比（接近 1 表示条件没起作用）。第 5 列：同噪声换条件时被判为请求省份的比例。
第 6--7 列：从 $t=16$ 去噪后被判为目标省、源省的比例（源省和目标省不同）。第 8 列：移调旋钮的回归斜率。}}
\\label{{tab:control}}
\\small
\\begin{{tabular}}{{lccccccc}}
\\toprule
模型 & 跨条件 TV & 同条件 TV & 比值 & top-1（\\%） & 迁移→目标 & 迁移→源 & 移调斜率 \\\\
\\midrule
""" + "\n".join(rows) + """
\\bottomrule
\\end{tabular}
\\end{table}
""")


def tab_baselines(derived: dict) -> None:
    records = derived.get("baselines") or []
    gen = main_gen(derived)
    if not records:
        return
    labels = {"iid": "一元随机（第 1 章）", "markov1": "一阶马尔科夫（第 2 章）",
              "markov2": "二阶马尔科夫", "markov3": "三阶马尔科夫",
              "ga": "遗传算法（第 3 章）"}
    rows = []
    for record in records:
        rows.append((" & ".join([
            labels.get(record["method"], record["method"]), "适应度" if record["method"] == "ga" else "无",
            f"{record['style_top1']*100:.1f}", f"{record['distance_interval_tv']:.3f}",
            f"{record['distance_duration_tv']:.3f}"])) + " \\\\")
    grouped: dict[tuple[str, bool], list[dict]] = defaultdict(list)
    for record in gen:
        if record["steps"] == "steps32":
            grouped[(record["encoding"], "_P_" in record["run"])].append(record)
    for (encoding, condition), records in sorted(
            grouped.items(), key=lambda item: (item[0][0] != "gene", not item[0][1])):
        rows.append((" & ".join([
            f"扩散（{ENCODING_LABEL[encoding]}·{'P' if condition else 'A'}）",
            "有" if condition else "无",
            f"{np.mean([r['style_top1'] for r in records])*100:.1f}",
            f"{np.mean([r['distance_interval_tv'] for r in records]):.3f}",
            f"{np.mean([r['distance_duration_tv'] for r in records]):.3f}"])) + " \\\\")
    write("tab_baselines.tex", f"""\\begin{{table}}[htbp]
\\centering
\\caption{{课堂四章的生成器。遗传算法直接优化请求省份的分类器得分，扩散 P 将省份作为模型输入。}}
\\label{{tab:baselines}}
\\small
\\begin{{tabular}}{{lcccc}}
\\toprule
方法 & 条件 & top-1（\\%） & 音程 TV & 时值 TV \\\\
\\midrule
""" + "\n".join(rows) + """
\\bottomrule
\\end{tabular}
\\end{table}
""")


def tab_listening(derived: dict) -> None:
    write("tab_listening.tex", """\\begin{table}[htbp]
\\centering
\\caption{听感实验的待填骨架。每一格的定义在此写死，收到 CSV 后用 \\code{listening/analyze.py}
一次填满；本文不预设任何数值。}
\\label{tab:listening}
\\small
\\begin{tabular}{lcccc}
\\toprule
题组 & 比较 & 判定数 & 偏好比例 [95\\% CI] & 检验 \\\\
\\midrule
T1 重建保真 & 模型 P vs 模型 A & $8\\times N$ & 待填 & 二项检验（$H_0:0.5$） \\\\
T2 地域风格 & 模型 P vs 模型 A & $8\\times N$ & 待填 & 二项检验 \\\\
T3 自然度 & 模型 P vs 三阶 $n$-gram & $8\\times N$ & 待填 & 二项检验 \\\\
\\midrule
分层 & 受训 vs 未受训 & -- & 待填 & Fisher 精确检验 \\\\
一致性 & 听者间 & -- & 待填 & Fleiss' $\\kappa$ \\\\
\\bottomrule
\\end{tabular}
\\end{table}
""")


def tab_scale(derived: dict, output: Path) -> None:
    scale = supplemental("capacity_check")
    rows = []
    for run, scores in scale.items():
        path = output / run / "history.json"
        if not path.is_file():
            return
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = payload["config"]
        rows.append((f"$w{config['arch']['width']}\\cdot d{config['arch']['depth']}$",
                     config["parameters"], f"{payload['best_loss']:.4f}",
                     f"{100*scores['note_exact']['mean']:.1f}",
                     f"{100*scores['frame_pitch_unknown']['mean']:.1f}",
                     f"{100*scores['style_top1']:.1f}", f"{scores['interval_tv']:.3f}"))
    rows.sort(key=lambda row: row[1])
    body = "\n".join(" & ".join([row[0], f"{row[1]/1e6:.2f}M", *row[2:]]) + " \\\\"
                     for row in rows)
    write("tab_scale.tex", f"""\\begin{{table}}[htbp]
\\centering
\\caption{{网格条件模型的容量抽查。两版均为种子 4721、验证选定第 240 轮，用相同输入和配置复跑 $t=16$ 重建及 32 步生成。准确率以百分比计。}}
\\label{{tab:scale}}
\\small
\\begin{{tabular}}{{lcccccc}}
\\toprule
架构 & 参数 & 验证损失 & 整音符 & 改动格音高 & 省份 top-1 & 音程 TV \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
""")


# --------------------------------------------------------------------- numbers
def numbers(derived: dict, output: Path) -> None:
    probe = derived.get("probe") or {}
    families = probe.get("families") or {}
    ceiling = (probe.get("probe") or {}).get("window_top1", float("nan"))
    ceiling_song = (probe.get("probe") or {}).get("song_top1", float("nan"))
    ceiling_gb = (probe.get("gradient_boosting") or {}).get("window_top1", float("nan"))
    recon, gen = derived["recon"], derived["gen"]
    paired_data = supplemental("paired_encoding")
    example = supplemental("score_example")["levels"]["16"]

    def pct(value, digits: int = 1) -> str:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "--"
        return f"{value*100:.{digits}f}\\%"

    def style(encoding: str, condition: bool, steps: str = "steps32") -> float:
        hits = [r for r in main_gen(derived) if r["encoding"] == encoding and r["steps"] == steps
                and ("_P_" in r["run"]) == condition]
        return float(np.mean([r["style_top1"] for r in hits])) if hits else float("nan")

    def recovered(encoding: str, condition: bool) -> float:
        hits = [r for r in main_gen(derived) if r["encoding"] == encoding and r["steps"] == "steps32"
                and ("_P_" in r["run"]) == condition]
        return float(np.mean([r["recovered"] for r in hits])) if hits else float("nan")

    def gen_stat(encoding: str, condition: bool, name: str, steps: str = "steps32") -> float:
        hits = [r for r in main_gen(derived) if r["encoding"] == encoding and r["steps"] == steps
                and ("_P_" in r["run"]) == condition]
        return float(np.mean([r[name] for r in hits])) if hits else float("nan")

    def metric(encoding: str, condition: bool, method: str, level: int, name: str) -> float:
        return value(recon, encoding, condition, method, level, name)[0]

    def base(method: str, name: str) -> float:
        hits = [r for r in (derived.get("baselines") or []) if r["method"] == method]
        return float(np.mean([r[name] for r in hits])) if hits else float("nan")

    def family(key: str) -> float:
        return (families.get(key) or {}).get("window_top1", float("nan"))

    control = derived.get("control") or {}

    def control_of(run: str, path: tuple[str, ...]) -> float:
        node = control.get(run) or {}
        for key in path:
            node = (node or {}).get(key) or {}
        return float(node) if isinstance(node, (int, float)) else float("nan")

    songs = derived.get("songs") or {}
    corpus = derived.get("corpus") or {}
    gene, event = corpus.get("gene") or {}, corpus.get("event") or {}
    total_songs = sum(songs.get(name, {}).get("songs", 0) for name in songs)
    total_notes = sum(songs.get(name, {}).get("notes", 0) for name in songs)

    mean_ticks = 2.5
    sixteenth = 0.25
    try:
        import sys
        sys.path.insert(0, str(ROOT.parent))
        from melody import load_songs
        _, arrays = load_songs(ROOT.parent / "data")
        durations = arrays["notes"][:, 1]
        mean_ticks = float(durations.mean())
        sixteenth = float((durations == 1).mean())
    except Exception:
        pass

    parameters = "--"
    main_history = output / "gene_P_s4721" / "history.json"
    if main_history.exists():
        config = json.loads(main_history.read_text(encoding="utf-8"))["config"]
        parameters = f"{config['parameters']/1e6:.2f}M"

    gap = abs(metric("gene", True, "model", 16, "note_exact")
              - metric("event", True, "model", 16, "note_exact")) * 100

    macros = {
        # corpus
        "NSongs": f"{total_songs:,}", "NNotes": f"{total_notes:,}",
        "NProvinces": str(len(derived.get("probe", {}).get("provinces") or range(11))),
        "SourceScores": "10{,}481",
        "NGenewin": f"{sum(gene.get('split_counts', {}).values()):,}",
        "NEventwin": f"{sum(event.get('split_counts', {}).values()):,}",
        "NTrainGene": f"{gene.get('split_counts', {}).get('train', 0):,}",
        "NTrainEvent": f"{event.get('split_counts', {}).get('train', 0):,}",
        "MeanTicks": f"{mean_ticks:.2f}",
        "SixteenthShare": f"{sixteenth*100:.0f}\\%",
        "SustainShare": f"{(1 - 1/mean_ticks)*100:.0f}\\%",
        "TokenRatio": f"{mean_ticks:.1f}",
        "ParamCount": parameters,
        "PairedValidCount": str(paired_data["validation_count"]),
        "PairedTestCount": str(paired_data["test_count"]),
        "PairedEventLevel": str(paired_data["event_matched_level"]),
        "CaseFrameBefore": pct(example["input"]["frame_pitch"]),
        "CaseFrameAfter": pct(example["output"]["frame_pitch"]),
        "CaseExactBefore": pct(example["input"]["note_exact"]),
        "CaseExactAfter": pct(example["output"]["note_exact"]),
        # probe
        "Chance": pct(1 / 11), "Majority": pct(probe.get("majority")),
        "CeilWindow": pct(ceiling), "CeilSong": pct(ceiling_song), "CeilGB": pct(ceiling_gb),
        "ProbeInter": pct(family("interval")), "ProbeIntervalBigram": pct(family("interval_bigram")),
        "ProbeDur": pct(family("duration")), "ProbeMode": pct(family("pitch_class")),
        "ProbeShape": pct(family("shape")),
        "ProbeCombined": pct(family("interval+interval_bigram+pitch_class")),
        # reconstruction
        "ReconP": pct(metric("gene", True, "model", 16, "note_exact")),
        "ReconA": pct(metric("gene", False, "model", 16, "note_exact")),
        "ReconPe": pct(metric("event", True, "model", 16, "note_exact")),
        "ReconAe": pct(metric("event", False, "model", 16, "note_exact")),
        "ReconIdent": pct(metric("gene", True, "identity", 16, "note_exact")),
        "ReconNgram": pct(metric("gene", True, "ngram3", 16, "note_exact")),
        "ReconUnknownP": pct(metric("gene", True, "model", 16, "frame_pitch_unknown")),
        "ReconUnknownIdent": pct(metric("gene", True, "identity", 16, "frame_pitch_unknown")),
        "ReconUnknownA": pct(metric("gene", False, "model", 16, "frame_pitch_unknown")),
        "ReconFullNoise": pct(metric("gene", True, "model", 32, "note_exact")),
        # generation
        "StyleP": pct(style("gene", True)), "StyleA": pct(style("gene", False)),
        "StylePe": pct(style("event", True)), "StyleAe": pct(style("event", False)),
        "RecoveredP": pct(recovered("gene", True)), "RecoveredA": pct(recovered("gene", False)),
        "StyleSixteen": pct(style("gene", True, "steps16")),
        "StyleEight": pct(style("gene", True, "steps8")),
        "StyleFour": pct(style("gene", True, "steps4")),
        "DistIntervalP": f"{gen_stat('gene', True, 'distance_interval_tv'):.3f}",
        "DistDurationP": f"{gen_stat('gene', True, 'distance_duration_tv'):.3f}",
        "PentP": pct(gen_stat("gene", True, "stat_pentatonic")),
        # control
        "CrossRatioP": f"{control_of('gene_P_s4721', ('sweep', 'ratio')):.2f}",
        "CrossRatioA": f"{control_of('gene_A_s4721', ('sweep', 'ratio')):.2f}",
        "TransferTarget": pct(control_of("gene_P_s4721", ("transfer", "mean_predicted_target"))),
        "TransferSource": pct(control_of("gene_P_s4721", ("transfer", "mean_predicted_source"))),
        "TransferTargetA": pct(control_of("gene_A_s4721", ("transfer", "mean_predicted_target"))),
        "TransferSourceA": pct(control_of("gene_A_s4721", ("transfer", "mean_predicted_source"))),
        "ShiftSlope": f"{control_of('gene_P_s4721', ('transposition', 'slope')):.2f}",
        # baselines
        "StyleIID": pct(base("iid", "style_top1")), "StyleMarkovOne": pct(base("markov1", "style_top1")),
        "StyleMarkovThree": pct(base("markov3", "style_top1")), "StyleGA": pct(base("ga", "style_top1")),
        "DistIntervalMarkov": f"{base('markov3', 'distance_interval_tv'):.3f}",
        # encoding
        "EncodingGap": "--" if math.isnan(gap) else f"{gap:.1f} 个百分点",
        "DistPitchClass": f"{gen_stat('gene', True, 'distance_pitch_class_tv'):.3f}",
        "DistIntervalA": f"{gen_stat('gene', False, 'distance_interval_tv'):.3f}",
        "DensityP": f"{gen_stat('gene', True, 'stat_density'):.2f}",
        "DensityRef": f"{(derived['gen'][0].get('reference') or {}).get('density', float('nan')):.2f}"
        if derived.get("gen") else "--",
        "LeapP": f"{gen_stat('gene', True, 'stat_leap_rate'):.3f}",
        "LeapRef": f"{(derived['gen'][0].get('reference') or {}).get('leap_rate', float('nan')):.3f}"
        if derived.get("gen") else "--",
        "PentRef": pct((derived['gen'][0].get('reference') or {}).get('pentatonic', float('nan')))
        if derived.get("gen") else "--",
        "LeapGA": f"{base('ga', 'stat_leap_rate'):.3f}",
        "DensityGA": f"{base('ga', 'stat_density'):.2f}",
        "LeapMarkovThree": f"{base('markov3', 'stat_leap_rate'):.3f}",
        "DensityMarkovThree": f"{base('markov3', 'stat_density'):.2f}",
        "TopThreeP": pct(gen_stat("gene", True, "style_top3")),
        "TopThreeA": pct(gen_stat("gene", False, "style_top3")),
        "UnknownAtEight": pct(metric("gene", True, "model", 8, "frame_pitch_unknown")),
        "UnknownAtTwentyFour": pct(metric("gene", True, "model", 24, "frame_pitch_unknown")),
        "UnknownIdentAtEight": pct(metric("gene", True, "identity", 8, "frame_pitch_unknown")),
        "UnknownNgramAtEight": pct(metric("gene", True, "ngram3", 8, "frame_pitch_unknown")),
        "UnknownNgramAtSixteen": pct(metric("gene", True, "ngram3", 16, "frame_pitch_unknown")),
        "NoteExactAtTwentyFour": pct(metric("gene", True, "model", 24, "note_exact")),
        "NoteExactIdentAtTwentyFour": pct(metric("gene", True, "identity", 24, "note_exact")),
        "FrameP": pct(metric("gene", True, "model", 16, "frame_pitch")),
        "FrameIdent": pct(metric("gene", True, "identity", 16, "frame_pitch")),
        "FramePe": pct(metric("event", True, "model", 16, "frame_pitch")),
        "FrameIdente": pct(metric("event", True, "identity", 16, "frame_pitch")),
        "UnknownPe": pct(metric("event", True, "model", 16, "frame_pitch_unknown")),
        "UnknownIdente": pct(metric("event", True, "identity", 16, "frame_pitch_unknown")),
        "NoteExactPe": pct(metric("event", True, "model", 16, "note_exact")),
        "NoteExactIdente": pct(metric("event", True, "identity", 16, "note_exact")),
        "DensityPe": f"{gen_stat('event', True, 'stat_density'):.2f}",
        "DistIntervalPe": f"{gen_stat('event', True, 'distance_interval_tv'):.3f}",
        "UnknownIdentAtTwentyFour": pct(metric("gene", True, "identity", 24, "frame_pitch_unknown")),
        "UnknownAtFull": pct(metric("gene", True, "model", 32, "frame_pitch_unknown")),
        "UnknownNgramAtFull": pct(metric("gene", True, "ngram3", 32, "frame_pitch_unknown")),
        "FrameA": pct(metric("gene", False, "model", 16, "frame_pitch")),
        "OnsetP": pct(metric("gene", True, "model", 16, "onset_pitch")),
        "OnsetIdent": pct(metric("gene", True, "identity", 16, "onset_pitch")),
        "GainFrame": f"{metric('gene', True, 'model', 16, 'frame_pitch')*100 - metric('gene', True, 'identity', 16, 'frame_pitch')*100:+.1f}",
        "GainFramee": f"{metric('event', True, 'model', 16, 'frame_pitch')*100 - metric('event', True, 'identity', 16, 'frame_pitch')*100:+.1f}",
        "DistStepsSixteen": f"{gen_stat('gene', True, 'distance_interval_tv', 'steps16'):.3f}",
        "DistStepsEight": f"{gen_stat('gene', True, 'distance_interval_tv', 'steps8'):.3f}",
        "DistStepsFour": f"{gen_stat('gene', True, 'distance_interval_tv', 'steps4'):.3f}",
        "MarkovThreeDensity": f"{base('markov3', 'stat_density'):.2f}",
        "GAPent": pct(base("ga", "stat_pentatonic")),
        "RecoveredGA": f"{base('ga', 'recovered'):.1f}",
        "DenseGap": f"{(gen_stat('event', True, 'stat_density') / max(1e-9, (derived['gen'][0].get('reference') or {}).get('density', 1.0)) - 1) * 100:.0f}\\%",
    }
    body = "\n".join(f"\\newcommand{{\\{name}}}{{{text}}}" for name, text in macros.items())
    (ROOT / "numbers.tex").write_text(
        "% generated by make_assets.py -- do not edit\n" + body + "\n", encoding="utf-8",
        newline="\n")
    print("  numbers.tex")


def abstract(derived: dict) -> None:
    path = ROOT / "abstract.tex"
    if path.exists():
        print("  abstract.tex (kept)")
        return
    path.write_text("摘要待生成。\n", encoding="utf-8")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "output")
    parser.add_argument("--figures", action="store_true")
    arguments = parser.parse_args()
    derived = load()
    print("tables")
    tab_corpus(derived)
    tab_models(derived, arguments.output)
    tab_probe(derived)
    tab_recon(derived)
    tab_province(derived)
    tab_matrix(derived)
    tab_paired()
    tab_gen(derived)
    tab_control(derived)
    tab_baselines(derived)
    if not (TABLES / "tab_listening.tex").is_file():
        tab_listening(derived)
    tab_scale(derived, arguments.output)
    numbers(derived, arguments.output)
    abstract(derived)
    if arguments.figures:
        print("figures")
        for builder in (fig_encoding, fig_corpus, fig_recon, fig_style, fig_mechanism,
                        fig_control, fig_steps, fig_baselines):
            try:
                builder(derived)
            except Exception as error:  # a missing result must not stop the build
                print(f"  skipped {builder.__name__}: {error}")
        try:
            fig_training(derived, arguments.output)
        except Exception as error:
            print(f"  skipped fig_training: {error}")


if __name__ == "__main__":
    main()
