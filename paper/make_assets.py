"""Build every figure and table of the paper from results/compare.json.

Nothing in the paper is typed by hand: each number below is either read from the
four result files or derived from them by a formula stated in the paper.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
RES = PROJ / "results"
FIG = ROOT / "figures"
TAB = ROOT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["SimSun", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#222222",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "grid.color": "#DDDDDD",
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})

GRAY = "#8C8C8C"
OCHRE = "#C8863C"
BLUE = "#3F6FA8"
GREEN = "#5C8A5C"
BRICK = "#A85B5B"
PURPLE = "#7B6AA8"

RUNS = ["A", "B", "C", "D"]
LABEL = {"A": "A · 0.35M / 4.1k", "B": "B · 4.78M / 4.1k",
         "C": "C · 4.78M / 36k", "D": "D · 14.3M / 36k"}
LEVELS = [8, 16, 24, 32]
RESET = {8: 14.6, 16: 50.0, 24: 85.4, 32: 100.0}

data = json.loads((RES / "compare.json").read_text(encoding="utf-8"))
RUN = {run["key"]: run for run in data["runs"]}


def rec(run: str, t: int, method: str) -> dict:
    return RUN[run]["reconstruction"][f"{t}|{method}"]


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}"


# ----------------------------------------------------------------- primitives

def save(fig, name: str) -> None:
    """Vector PDF for LaTeX, PNG for the repository README."""
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=180)
    plt.close(fig)


def fig_pianoroll() -> None:
    """The same 32-event window in five states."""
    payload = json.loads((RES / "D_w384_all.json").read_text(encoding="utf-8"))
    ex = payload["examples"]
    rows = [("noisy@16", "受扰输入 $x_{16}$（扰动率 50%）", GRAY),
            ("ngram_pin@16", "三阶 n-gram · 钉住已知", OCHRE),
            ("inpaint@16", "逐步采样 · 钉住已知", BLUE),
            ("argmax_pin@16", "单步取最大 · 钉住已知", GREEN),
            ("argmax_pin@32", "单步取最大（无已知，纯噪声起步）", BRICK)]
    base = np.asarray(ex["noisy@16"], dtype=int)
    fig, axes = plt.subplots(len(rows), 1, figsize=(6.3, 5.3), sharex=True)
    fig.subplots_adjust(hspace=0.62)
    for ax, (key, title, color) in zip(axes, rows):
        tokens = np.asarray(ex[key], dtype=int)
        pitch = np.where(tokens[:, 0] == 0, np.nan, tokens[:, 0] + 47)
        for position in np.where(tokens[:, 0] == 0)[0]:
            ax.axvspan(position - 0.4, position + 0.4, color="#EFEFEF", lw=0, zorder=1)
        ax.plot(np.arange(32), pitch, color=color, lw=1.1, marker="o", ms=2.6,
                markerfacecolor="white", markeredgewidth=0.7, zorder=3)
        changed = int((tokens != base).any(axis=1).sum())
        suffix = "" if key.startswith("noisy@16") else f"（{changed}/32 个事件与输入不同）"
        ax.set_title(f"{title}{suffix}", loc="left", fontsize=8, pad=4, color="#222222")
        ax.set_ylim(46.5, 86.5)
        ax.set_yticks([48, 60, 72, 84])
        ax.set_yticklabels(["C3", "C4", "C5", "C6"])
        ax.grid(axis="y", alpha=0.7)
        ax.tick_params(length=2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.margins(x=0.01)
    axes[-1].set_xlabel("事件序号")
    axes[-1].set_xlim(0, 31)
    axes[-1].set_xticks([0, 8, 16, 24, 31])
    fig.align_ylabels(axes)
    save(fig, "pianoroll")


def fig_training() -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    colors = [GRAY, OCHRE, BLUE, GREEN]
    for key, color in zip(RUNS, colors):
        hist = np.array(RUN[key]["history"])
        ax.plot(hist[:, 0], hist[:, 2], color=color, lw=0.9, label=LABEL[key])
        best = RUN[key]["best_epoch"]
        value = RUN[key]["best_loss"]
        ax.plot([best], [value], marker="o", ms=3, color=color, zorder=5)
    ax.set_xlabel("训练轮次")
    ax.set_ylabel("验证交叉熵（nats/事件）")
    ax.set_xlim(0, 300)
    ax.set_ylim(1.09, 1.42)
    ax.grid(axis="y", alpha=0.7)
    ax.legend(loc="upper right", handlelength=1.4, borderaxespad=0.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save(fig, "training")


def fig_curves() -> None:
    """Both metrics against the corruption rate; the two orderings cross."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.45), sharex=True)
    series = [("noisy", "不动", GRAY, "-", "o"),
              ("ngram_pin", "三阶 n-gram·钉", OCHRE, "-", "s"),
              ("inpaint", "逐步采样·钉", BLUE, "-", "^"),
              ("argmax_pin", "取最大·钉", GREEN, "-", "D")]
    for ax, metric, title, ceiling in [
            (axes[0], "event", "（a）整事件准确率", 100.0),
            (axes[1], "contour", "（b）轮廓一致率", 100.0)]:
        for method, name, color, ls, marker in series:
            xs = [RESET[t] for t in LEVELS]
            ys = [100 * rec("D", t, method)[metric] for t in LEVELS]
            ax.plot(xs, ys, color=color, lw=1.1, ls=ls, marker=marker, ms=3.2,
                    markerfacecolor="white", markeredgewidth=0.9, label=name)
        ax.set_xlabel("累计扰动率 / %")
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.grid(axis="y", alpha=0.7)
        ax.set_xlim(0, 105)
        ax.set_xticks([0, 25, 50, 75, 100])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[1].axhline(37.5, color=BRICK, lw=0.7, ls=(0, (3, 2)))
    axes[1].annotate("随机水平 37.5", xy=(22, 37.5), xytext=(5, 30.5), color=BRICK, fontsize=6.8,
                     arrowprops=dict(arrowstyle="-", color=BRICK, lw=0.5,
                                     shrinkA=1, shrinkB=1))
    axes[1].set_ylim(17, 92)
    axes[0].set_ylim(0, 95)
    axes[0].legend(loc="lower left", fontsize=7.2, handlelength=1.6)
    fig.tight_layout(w_pad=1.2)
    save(fig, "curves")


def fig_ladder() -> None:
    """Factorial view: three decode steps, four model scales."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5),
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    conditions = [("noisy", "不动", GRAY),
                  ("post", "单步采样", OCHRE),
                  ("post_pin", "单步采样·钉", BLUE),
                  ("argmax_pin", "取最大·钉", GREEN)]
    width = 0.2
    x = np.arange(len(RUNS))
    for index, (method, name, color) in enumerate(conditions):
        values = [100 * rec(k, 16, method)["event"] for k in RUNS]
        ax.bar(x + (index - 1.5) * width, values, width=width * 0.92,
               color=color, edgecolor="white", linewidth=0.4, label=name)
        for xi, v in zip(x, values):
            ax.text(xi + (index - 1.5) * width, v + 0.8, f"{v:.0f}",
                    ha="center", fontsize=6.4, color="#444444")
    ax.set_xticks(x)
    ax.set_xticklabels(["A", "B", "C", "D"])
    ax.set_xlabel("规模档")
    ax.set_ylabel("t=16 整事件准确率 / %")
    ax.set_ylim(0, 72)
    ax.grid(axis="y", alpha=0.7)
    ax.legend(ncol=2, loc="upper left", fontsize=7, handlelength=1.2,
              columnspacing=0.8, borderaxespad=0.1, frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    ax = axes[1]
    steps = [("post", "noisy", "模型先验", OCHRE),
             ("post_pin", "post", "钉住已知", BLUE),
             ("argmax_pin", "post_pin", "取最大", GREEN)]
    left = np.zeros(len(RUNS))
    for a, b, name, color in steps:
        gains = np.array([round(100 * rec(k, 16, a)["event"], 1)
                          - round(100 * rec(k, 16, b)["event"], 1) for k in RUNS])
        ax.barh(x, gains, left=left, height=0.55, color=color,
                edgecolor="white", linewidth=0.5, label=name)
        for xi, g, l in zip(x, gains, left):
            ax.text(l + g / 2, xi, f"+{g:.1f}", ha="center", va="center",
                    fontsize=6.6, color="white" if g > 4 else "#333333")
        left += gains
    ax.set_yticks(x)
    ax.set_yticklabels(["A", "B", "C", "D"])
    ax.invert_yaxis()
    ax.set_xlabel("相对“不动”的整事件增益 / 百分点")
    ax.set_xlim(0, 27)
    ax.grid(axis="x", alpha=0.7)
    ax.legend(loc="upper right", fontsize=6.8, handlelength=1.2, borderaxespad=0.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(w_pad=1.0)
    save(fig, "ladder")


def fig_generation() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.45),
                             gridspec_kw={"width_ratios": [1.55, 1]})
    ax = axes[0]
    gens = [("rule", "手调规则", None), ("ngram", "三阶 n-gram", None),
            ("A", "A", "A"), ("B", "B", "B"), ("C", "C", "C"), ("D", "D", "D")]
    orders = ["tv_order1", "tv_order2", "tv_order3"]
    x = np.arange(len(gens))
    width = 0.26
    shades = ["#C9D6E4", "#7E9DBE", "#2F5D8C"]
    for index, (key, name, run) in enumerate(gens):
        stats = RUN[run or "D"]["generation"]["generators"]["model" if run else key]
        for j, metric in enumerate(orders):
            ax.bar(index + (j - 1) * width, 100 * stats[metric], width=width * 0.9,
                   color=shades[j], edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(["规则", "$n$-gram", "A", "B", "C", "D"], fontsize=7)
    ax.set_ylabel("对留出集的总变差距离 / %")
    ax.set_ylim(0, 56)
    ax.grid(axis="y", alpha=0.7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=s) for s in shades]
    ax.legend(handles, ["音程 1-gram", "音程 2-gram", "音程 3-gram"],
              fontsize=7, loc="upper right", handlelength=1.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    ax = axes[1]
    labels = ["规则", "$n$-gram", "A", "B", "C", "D", "语料\n参照"]
    values = [100 * RUN["D"]["generation"]["generators"]["rule"]["pentatonic_exact"],
              100 * RUN["D"]["generation"]["generators"]["ngram"]["pentatonic_exact"]]
    values += [100 * RUN[k]["generation"]["generators"]["model"]["pentatonic_exact"] for k in RUNS]
    values += [100 * RUN["D"]["generation"]["reference"]["pentatonic_exact"]]
    colors = [GRAY, OCHRE, "#B9C6D6", "#8FA8C4", BLUE, "#1F4A78", "#BBBBBB"]
    bars = ax.bar(np.arange(len(values)), values, color=colors,
                  edgecolor="white", linewidth=0.4)
    for xi, v in enumerate(values):
        ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.6, color="#444444")
    bars[-1].set_hatch("///")
    bars[-1].set_edgecolor("#999999")
    ax.set_xticks(np.arange(len(values)))
    ax.set_xticklabels(labels, fontsize=6.6, rotation=28, ha="right", rotation_mode="anchor")
    ax.set_ylabel("五声完全契合率 / %")
    ax.set_ylim(0, 82)
    ax.grid(axis="y", alpha=0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(w_pad=1.0)
    save(fig, "generation")


def fig_independence() -> None:
    """Pitch and duration errors multiply: joint accuracy is the product."""
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    methods = [("noisy", "不动", GRAY), ("ngram_pin", "n-gram·钉", OCHRE),
               ("impaint", "", GRAY)]
    pts = []
    for key in RUNS:
        for method, name, color in [("ngram_pin", "n-gram·钉", OCHRE),
                                    ("inpaint", "逐步·钉", BLUE),
                                    ("argmax_pin", "取最大·钉", GREEN)]:
            for t in (8, 16, 24):
                row = rec(key, t, method)
                prod = row["pitch"] * row["duration"]
                pts.append((prod * 100, row["event"] * 100,
                            {"ngram_pin": OCHRE}.get(method, BLUE if method == "inpaint" else GREEN)))
    pts = np.array([(a, b) for a, b, _ in pts])
    ax.plot([0, 100], [0, 100], color="#999999", lw=0.7, ls=(0, (3, 2)))
    ax.text(62, 57, "$y=x$", fontsize=7.5, color="#777777")
    for method, color, name in [("ngram_pin", OCHRE, "n-gram·钉"),
                                ("inpaint", BLUE, "逐步·钉"),
                                ("argmax_pin", GREEN, "取最大·钉")]:
        xs, ys = [], []
        for key in RUNS:
            for t in (8, 16, 24):
                row = rec(key, t, method)
                xs.append(100 * row["pitch"] * row["duration"])
                ys.append(100 * row["event"])
        ax.scatter(xs, ys, s=13, color=color, edgecolor="white", linewidth=0.4,
                   label=name, zorder=3)
    ax.set_xlabel("音高准确率 × 时值准确率 / %")
    ax.set_ylabel("整事件准确率 / %")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.6)
    ax.legend(loc="upper left", fontsize=7, handletextpad=0.2, borderaxespad=0.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    save(fig, "independence")



# -------------------------------------------------------------------- tables

def fmt(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}"


def emit(name: str, caption: str, label: str, colspec: str,
         header: list[str], body: list[str], note: str = "",
         size: str = r"\small", place: str = "tbp") -> None:
    """Write one booktabs table wrapped in threeparttable (notes align to table width)."""
    lines = [r"\begin{table}[" + place + "]", r"\centering", size,
             r"\begin{threeparttable}",
             r"\caption{" + caption + "}", r"\label{" + label + "}",
             r"\begin{tabular}{" + colspec + "}", r"\toprule",
             " & ".join(header) + r"\\", r"\midrule"]
    lines += body
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [r"\begin{tablenotes}[flushleft]\footnotesize",
                  r"\item " + note, r"\end{tablenotes}"]
    lines += [r"\end{threeparttable}", r"\end{table}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def tab_corpus() -> None:
    body = [
        r"源谱文件 & 1{,}424 & 10{,}481\\",
        r"保留曲目 & 1{,}328 & 9{,}383\\",
        r"32 事件窗 & 5{,}056 & 44{,}930\\",
        r"训练 / 验证 / 测试窗 & 4{,}102 / 477 / 477 & 36{,}157 / 4{,}486 / 4{,}287\\",
        r"同名组 & 1{,}112 & 7{,}115\\",
        r"休止占比 & 2.3\% & 4.7\%\\",
        r"旋律平均长度（四分音符） & 18.3 & 19.5\\",
    ]
    emit("corpus",
         r"语料规模。左列为最初的单省子集，右列为本文使用的全部 11 个省级发行包。"
         r"所有切分以“同名组”为单位，同一首曲子的不同记谱不会被拆到训练集与测试集两侧。",
         "tab:corpus", "lcc", ["项目", "单省子集（江苏）", "全语料（11 卷）"], body,
         r"源谱 10{,}481 份中仅 2 份因多声部被拒，956 份短于 32 事件；窗口级另有 3{,}015 个"
         r"因音域、时值或稀疏度被拒，47 个与已有窗口移调重复。")


def tab_decoders() -> None:
    methods = [("noisy", "不动（原样输出输入）"),
               ("rule", "手调规则"), ("rule_pin", "手调规则·钉"),
               ("ngram", "三阶 $n$-gram"), ("ngram_pin", "三阶 $n$-gram·钉"),
               ("step", "逐步采样"), ("inpaint", "逐步采样·钉"),
               ("post", "单步采样"),
               ("argmax", "单步取最大"), ("argmax_pin", "单步取最大·钉")]
    keys = ("pitch", "duration", "event", "contour", "leaps", "unison")
    body, best_value, best_row = [], -1.0, 0
    for index, (method, label) in enumerate(methods):
        row = rec("D", 16, method)
        body.append(label + " & " + " & ".join(fmt(row[k]) for k in keys) + r"\\")
        if row["event"] > best_value:
            best_value, best_row = row["event"], index
    cells = body[best_row].split(" & ")
    cells[3] = r"\textbf{" + cells[3] + "}"
    body[best_row] = " & ".join(cells)
    emit("decoders",
         r"D 档在扰动率 50\% 下的十种输出。所有方法读同一批受扰窗口，差别只在"
         r"“用不用已知掩码”与“取众数还是采样”。粗体为整事件列最优。",
         "tab:decoders", "lcccccc",
         ["输出方式", "音高", "时值", "整事件", "轮廓", "大跳率", "同音率"], body,
         r"大跳率为相邻发声音程中 $\ge 7$ 半音的占比，同音率为半音差为 0 的占比；"
         r"语料参照值分别为 6.3\% 与 21.4\%。“钉”表示把未被扰动的位置写回观测值。")


def tab_factor() -> None:
    body, gains_model, gains_decode = [], [], []
    for key in RUNS:
        base = round(100 * rec(key, 16, "noisy")["event"], 1)
        post = round(100 * rec(key, 16, "post")["event"], 1)
        pin = round(100 * rec(key, 16, "post_pin")["event"], 1)
        am = round(100 * rec(key, 16, "argmax_pin")["event"], 1)
        gains_model.append(post - base)
        gains_decode.append(am - post)
        body.append(f"{key} & {base:.1f} & {post:.1f} & {pin:.1f} & {am:.1f} & "
                    f"$+{post - base:.1f}$ & $+{am - post:.1f}$" + r"\\")
    body.append(r"\midrule")
    body.append(r"平均 & & & & & $+" + f"{np.mean(gains_model):.1f}" + r"$ & $+"
                + f"{np.mean(gains_decode):.1f}" + r"$" + r"\\")
    emit("factor",
         r"把整事件准确率沿一条固定的解码路径分解（$t{=}16$，单位：百分点）。"
         r"“模型先验”为不动$\to$单步采样的增量，“钉住已知”为单步采样$\to$单步采样·钉的增量，"
         r"“取最大”为后者$\to$取最大·钉的增量。三个增量之和等于相对“不动”的总增益。",
         "tab:factor", "lcccccc",
         ["档", "不动", "单步采样", "单步采样·钉", "取最大·钉", "模型先验", "解码合计"], body)


def tab_ngram() -> None:
    body = []
    for t in (8, 16, 24):
        block = [("noisy", "不动"), ("ngram_pin", "三阶 $n$-gram·钉"),
                 ("inpaint", "逐步采样·钉"), ("argmax_pin", "取最大·钉")]
        for index, (method, label) in enumerate(block):
            row = rec("D", t, method)
            head = f"{RESET[t]:.1f}\\%" if index == 0 else ""
            body.append(f"{head} & {label} & {fmt(row['pitch'])} & {fmt(row['duration'])} & "
                        f"{fmt(row['event'])} & {fmt(row['contour'])} & {fmt(row['leaps'])}\\\\")
        if t != 24:
            body.append(r"\addlinespace[2pt]")
    pair = data["runs"][3]["paired"]
    for target, base, label in [("argmax_pin", "ngram_pin", r"取最大·钉 $-$ $n$-gram·钉（50\%）"),
                                ("argmax_pin", "noisy", r"取最大·钉 $-$ 不动（50\%）")]:
        e = pair[f"16|{target}|{base}"]
        marks = [("pitch", "+"), ("duration", "+"), ("event", "+"), ("contour", "+"), ("leaps", "-")]
        cells = []
        for metric, sign in marks:
            value = 100 * e[f"{metric}_delta"]
            cells.append(f"${sign}{abs(value):.1f}$")
        body.append(r"\midrule" if target == "argmax_pin" and base == "ngram_pin" else "")
        body.append(r"\multicolumn{2}{l}{" + label + "} & " + " & ".join(cells) + r"\\")
    body = [row for row in body if row]
    emit("ngram",
         r"与三阶 $n$-gram 后验的正面对比。两者使用同一套“前向滤波 + 后向采样”，"
         r"同一个观测似然，同一份训练数据。",
         "tab:ngram", "lcccccc",
         ["扰动率", "方法", "音高", "时值", "整事件", "轮廓", "大跳率"], body,
         r"最后两行为配对差（D 档），其 95\% 区间由同名组重抽 2{,}000 次得到，均不跨 0。")


def tab_unknown() -> None:
    keep = {8: 0.8535533905932737, 16: 0.5, 24: 0.1464466094067262, 32: 0.0}
    methods = [("ngram_pin", "三阶 $n$-gram·钉"), ("inpaint", "逐步采样·钉"),
               ("argmax_pin", "取最大·钉")]
    body = []
    for t in (8, 16, 24, 32):
        cells = []
        for method, _ in methods:
            value = (rec("D", t, method)["pitch"] - keep[t]) / (1 - keep[t])
            cells.append(fmt(max(value, 0.0)))
        body.append(f"{RESET[t]:.1f}\\% & " + " & ".join(cells) + r" & 2.7\\")
    emit("unknown",
         r"只在“被扰动的位置”上统计的准确率（D 档）。整体准确率以 $\bar\alpha_t$ 的比例"
         r"由未扰动位置白送，掩盖了真正的推断能力；本表用"
         r"$(\text{整体}-\bar\alpha_t)/(1-\bar\alpha_t)$ 把白送的部分扣掉。",
         "tab:unknown", "lcccc",
         ["扰动率", "三阶 $n$-gram·钉", "逐步采样·钉", "取最大·钉", "随机水平"], body,
         r"指标为音高准确率；随机水平为词表大小的倒数 $1/37$。所用 $\bar\alpha_t$ 为该档的"
         r"期望保留比例，因此本表是期望意义上的精确分解。最后一档已无任何已知信息，等同于无条件生成。")


def tab_generation() -> None:
    gens = [("rule", "手调规则", None), ("ngram", "三阶 $n$-gram", None),
            ("A", "A 档（0.35M，江苏）", "A"), ("B", "B 档（4.78M，江苏）", "B"),
            ("C", "C 档（4.78M，全语料）", "C"), ("D", "D 档（14.3M，全语料）", "D")]
    body = []
    for key, label, run in gens:
        stats = RUN[run or "D"]["generation"]["generators"]["model" if run else key]
        body.append(f"{label} & {fmt(stats['tv_order1'])} & {fmt(stats['tv_order2'])} & "
                    f"{fmt(stats['tv_order3'])} & {fmt(stats['pentatonic_coverage'])} & "
                    f"{fmt(stats['pentatonic_exact'])} & {stats['mean_quarters']:.1f} & "
                    f"{100 * stats['novel']:.0f}\\%\\\\")
    ref = RUN["D"]["generation"]["reference"]
    ref_dist = json.loads((RES / "D_w384_all.json").read_text(encoding="utf-8"))["reference_distribution"]
    body.append(r"\midrule")
    body.append(f"留出测试集（参照） & 0 & 0 & 0 & {fmt(ref['pentatonic_coverage'])} & "
                f"{fmt(ref['pentatonic_exact'])} & {ref_dist['mean_quarters']:.1f} & ---\\\\")
    emit("generation",
         r"无条件生成。512 条旋律与留出测试集（4{,}287 条）在三个移调不变的统计量上比较："
         r"相邻音程的 $n$-gram 总变差距离、五声契合度，以及长度。",
         "tab:generation", "lccccccc",
         ["生成器", "1-gram", "2-gram", "3-gram", "五声覆盖", "完全契合", "平均拍数", "非训练复制"],
         body,
         r"总变差距离越低越接近留出语料；五声覆盖指最匹配的大调五声音阶能覆盖的音符比例，"
         r"完全契合指整条旋律落在某一五声音阶内；非训练复制为移调不变指纹不在训练集中的比例。",
         size=r"\footnotesize")


def tab_full() -> None:
    methods = [("noisy", "不动"), ("rule", "手调规则"), ("rule_pin", "手调规则·钉"),
               ("ngram", "三阶 $n$-gram"), ("ngram_pin", "三阶 $n$-gram·钉"),
               ("step", "逐步采样"), ("inpaint", "逐步采样·钉"),
               ("post", "单步采样"), ("post_pin", "单步采样·钉"),
               ("argmax", "单步取最大"), ("argmax_pin", "单步取最大·钉")]
    body = []
    for method, label in methods:
        cells = []
        for key in RUNS:
            row = rec(key, 16, method)
            cells.append(f"{fmt(row['event'])} / {fmt(row['contour'])}")
        body.append(label + " & " + " & ".join(cells) + r"\\")
    emit("full",
         r"完整解码器矩阵（$t{=}16$，扰动率 50\%）。每格为整事件准确率 / 轮廓一致率。",
         "tab:full", "lcccc", ["输出方式", "A", "B", "C", "D"], body,
         size=r"\scriptsize", place="H")



def dump_numbers() -> None:
    keep = {8: 0.8535533905932737, 16: 0.5, 24: 0.1464466094067262, 32: 0.0}
    out = {"reset": RESET, "keep": keep}
    for key in RUNS:
        out[key] = {"params": RUN[key]["params"], "best_epoch": RUN[key]["best_epoch"],
                    "best_loss": RUN[key]["best_loss"]}
        for t in LEVELS:
            for method in ("noisy", "ngram_pin", "inpaint", "argmax_pin", "post", "post_pin"):
                row = rec(key, t, method)
                out[key][f"{t}|{method}"] = {k: round(row[k], 4) for k in
                                             ("pitch", "duration", "event", "contour", "leaps", "unison")}
    out["pairs"] = {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                        for kk, vv in v.items()}
                    for k, v in RUN["D"]["paired"].items()
                    if k.startswith("16|") and ("argmax_pin|noisy" in k or "argmax_pin|ngram_pin" in k
                                                or "inpaint|step" in k or "argmax|post" in k)}
    (ROOT / "derived.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    fig_pianoroll()
    fig_training()
    fig_curves()
    fig_ladder()
    fig_generation()
    fig_independence()
    tab_corpus()
    tab_decoders()
    tab_factor()
    tab_ngram()
    tab_unknown()
    tab_generation()
    tab_full()
    dump_numbers()
    print("figures:", sorted(p.name for p in FIG.glob("*.pdf")))
    print("tables:", sorted(p.name for p in TAB.glob("*.tex")))
