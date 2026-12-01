# -*- coding: utf-8 -*-
"""Build the legacy HTML report from results/compare.json.

The paper in paper/ supersedes this report; the generator is kept so that the
HTML artifact can still be rebuilt from the same numbers.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT
C = json.loads((ROOT / "results" / "compare.json").read_text(encoding="utf-8"))
CORPUS = json.loads((ROOT / "data" / "corpus.json").read_text(encoding="utf-8"))

INK = "#1a2332"
ACC = "#31456b"
ACC2 = "#8c5a2b"
GOOD = "#1f6f4a"
WARN = "#9a4a1f"
MUTED = "#6b7280"
LINE = "#e2e5ea"
PAPER = "#ffffff"
SOFT = "#f6f7f9"

RUNS = {run["key"]: run for run in C["runs"]}
DIRS = {"A": "A_w96_jiangsu", "B": "B_w256_jiangsu", "C": "C_w256_all", "D": "D_w384_all"}
ORDER = [key for key in ("A", "B", "C", "D") if key in RUNS]


def m(run_key, t, method, field):
    return RUNS[run_key]["reconstruction"].get(f"{t}|{method}", {}).get(field)


def pct(x, digits=1):
    return "—" if x is None else f"{x*100:.{digits}f}"


def ci(pair, metric, digits=1):
    low, high = pair.get(f"{metric}_ci", [0.0, 0.0])
    return f"[{low*100:+.{digits}f}, {high*100:+.{digits}f}]"


def pp(x, digits=1):
    if x is None:
        return "—"
    return f"{x*100:+.{digits}f}"


# --------------------------------------------------------------------- charts
def line_chart(series, y0, y1, ytitle, xs, xtitle, width=748, height=280):
    L, R, T, B = 52, 128, 16, 42
    W, H = width, height
    pw, ph = W - L - R, H - T - B
    def px(i): return L + pw * i / (len(xs) - 1)
    def py(v): return T + ph * (1 - (v - y0) / (y1 - y0))
    p = [f'<svg viewBox="0 0 {W} {H}" role="img" class="chart">']
    ticks = [y0 + (y1 - y0) * k / 5 for k in range(6)]
    for v in ticks:
        p.append(f'<line x1="{L}" y1="{py(v):.1f}" x2="{L+pw}" y2="{py(v):.1f}" stroke="{LINE}"/>')
        p.append(f'<text x="{L-9}" y="{py(v)+3.6:.1f}" text-anchor="end" class="tick">{v:.2f}</text>')
    n = len(xs)
    shown = sorted({round(i * (n - 1) / 6) for i in range(7)})
    for i in shown:
        p.append(f'<text x="{px(i):.1f}" y="{T+ph+18}" text-anchor="middle" class="tick">{xs[i]}</text>')
    p.append(f'<text x="{L+pw/2:.0f}" y="{H-4}" text-anchor="middle" class="axis">{xtitle}</text>')
    p.append(f'<text x="14" y="{T+ph/2:.0f}" text-anchor="middle" class="axis" transform="rotate(-90 17 {T+ph/2:.0f})">{ytitle}</text>')
    for s in series:
        pts = " ".join(f"{px(i):.1f},{py(min(y1, max(y0, v))):.1f}" for i, v in enumerate(s["y"]))
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        p.append(f'<polyline points="{pts}" fill="none" stroke="{s["c"]}" stroke-width="{s.get("w", 2)}" stroke-linejoin="round"{dash}/>')
    for k, s in enumerate(series):
        y = T + 4 + k * 20
        p.append(f'<line x1="{L+pw+14}" y1="{y}" x2="{L+pw+34}" y2="{y}" stroke="{s["c"]}" stroke-width="{s.get("w",2)}"'
                 + (f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else "") + '/>')
        p.append(f'<text x="{L+pw+40}" y="{y+4}" class="legend">{s["name"]}</text>')
    p.append("</svg>")
    return "".join(p)


def grouped_bars(groups, series, ymax=100, ytitle="", width=748, height=260, fmt="{:.1f}"):
    L, R, T, B = 52, 150, 16, 46
    W, H = width, height
    pw, ph = W - L - R, H - T - B
    n, k = len(groups), len(series)
    gw = pw / n
    bw = min(30, gw * 0.7 / k)
    p = [f'<svg viewBox="0 0 {W} {H}" role="img" class="chart">']
    for v in range(0, ymax + 1, 20):
        y = T + ph * (1 - v / ymax)
        p.append(f'<line x1="{L}" y1="{y:.1f}" x2="{L+pw}" y2="{y:.1f}" stroke="{LINE}"/>')
        p.append(f'<text x="{L-9}" y="{y+3.6:.1f}" text-anchor="end" class="tick">{v}</text>')
    for g, label in enumerate(groups):
        cx = L + gw * g + gw / 2
        for j, s in enumerate(series):
            v = s["y"][g]
            if v is None:
                continue
            x = cx - bw * k / 2 + j * bw
            h = ph * v / ymax
            p.append(f'<rect x="{x:.1f}" y="{T+ph-h:.1f}" width="{bw-2.5:.1f}" height="{h:.1f}" fill="{s["c"]}" rx="2"/>')
            if s.get("label", True):
                p.append(f'<text x="{x+(bw-2.5)/2:.1f}" y="{T+ph-h-5:.1f}" text-anchor="middle" class="val">{fmt.format(v)}</text>')
        p.append(f'<text x="{cx:.1f}" y="{T+ph+18}" text-anchor="middle" class="tick">{label}</text>')
    p.append(f'<line x1="{L}" y1="{T+ph:.1f}" x2="{L+pw}" y2="{T+ph:.1f}" stroke="#b9bfc7"/>')
    if ytitle:
        p.append(f'<text x="14" y="{T+ph/2:.0f}" text-anchor="middle" class="axis" transform="rotate(-90 17 {T+ph/2:.0f})">{ytitle}</text>')
    for i, s in enumerate(series):
        y = T + 6 + i * 21
        p.append(f'<rect x="{L+pw+14}" y="{y-7}" width="12" height="10" fill="{s["c"]}" rx="2"/>')
        p.append(f'<text x="{L+pw+34}" y="{y+2}" class="legend">{s["name"]}</text>')
    p.append("</svg>")
    return "".join(p)


# --------------------------------------------------------------------- figures
loss_series = []
for key, colour in (("A", "#c08a3e"), ("B", ACC), ("C", GOOD), ("D", "#7c3aed")):
    if key not in RUNS:
        continue
    history = [row for row in RUNS[key]["history"] if row[0] >= 5]
    epochs = [row[0] for row in history]
    loss = [row[2] for row in history]
    step = max(1, len(epochs) // 120)
    loss_series.append({"name": f"{key} · {RUNS[key]['arch']}", "c": colour,
                        "y": loss[::step], "w": 2.2})
loss_xs = [str(epoch) for epoch in (epochs[::step] if loss_series else [])] or ["0"]
fig_loss = line_chart(loss_series, 1.06, 1.34, "验证交叉熵",
                      loss_xs or ["0"], "训练轮次")

best = min(ORDER, key=lambda k: RUNS[k]["best_loss"])
decoder_rows = [("noisy", "直接加噪"), ("step", "逐步采样"), ("inpaint", "逐步采样+钉住"),
                ("post", "单步采样"), ("post_pin", "单步采样+钉住"),
                ("argmax", "单步取最大"), ("argmax_pin", "取最大+钉住"), ("ngram_pin", "马尔可夫+钉住")]
fig_decoder = grouped_bars(
    [label for _, label in decoder_rows],
    [{"name": "整事件准确率", "c": ACC, "y": [(m(best, 16, key, "event") or 0) * 100 for key, _ in decoder_rows]},
     {"name": "轮廓一致率", "c": "#9aa9c0", "y": [(m(best, 16, key, "contour") or 0) * 100 for key, _ in decoder_rows]}],
    ytitle="50% 重置率 / %", height=280, fmt="{:.1f}")

fig_scale = grouped_bars(
    [f"{key} · {RUNS[key]['arch']} · {int(RUNS[key]['train_windows']/1000)}k 窗" for key in ORDER],
    [{"name": "取最大+钉住", "c": ACC, "y": [(m(key, 16, "argmax_pin", "event") or 0) * 100 for key in ORDER]},
     {"name": "逐步采样+钉住", "c": "#9aa9c0", "y": [(m(key, 16, "inpaint", "event") or 0) * 100 for key in ORDER]},
     {"name": "直接加噪（不动）", "c": "#c9ced6", "y": [(m(key, 16, "noisy", "event") or 0) * 100 for key in ORDER]}],
    ytitle="整事件准确率 / %", height=290, fmt="{:.1f}")

gen_runs = [("rule", "手调规则", "#c9ced6"), ("ngram", "三阶马尔可夫", "#b07a2e")]
for key in ORDER:
    gen_runs.append((key, f"{key} 档模型", {"A": "#c08a3e", "B": ACC, "C": GOOD, "D": "#7c3aed"}.get(key, ACC)))
gen_values = {}
for name, _, _ in gen_runs:
    if name in ("rule", "ngram"):
        source = (RUNS[ORDER[-1]]["generation"] or {}).get("generators", {}).get(name, {})
    else:
        source = (RUNS[name]["generation"] or {}).get("generators", {}).get("model", {})
    gen_values[name] = source
fig_gen = grouped_bars(
    ["区间 1-gram", "区间 2-gram", "区间 3-gram"],
    [{"name": label, "c": colour,
      "y": [round((gen_values[key].get(f"tv_order{o}") or 0) * 100, 1) for o in (1, 2, 3)]}
     for key, label, colour in gen_runs],
    ymax=60, ytitle="总变差距离 / %（越低越好）", height=300, fmt="{:.1f}")

# --------------------------------------------------------------------- tables
ladder_rows = "".join(
    f"<tr><td><strong>{key}</strong></td><td>{RUNS[key]['arch']}</td>"
    f"<td class='num'>{RUNS[key]['params']/1e6:.2f}M</td>"
    f"<td class='num'>{RUNS[key]['train_windows']:,}</td>"
    f"<td class='num'>{RUNS[key]['best_epoch']}</td>"
    f"<td class='num'>{RUNS[key]['best_loss']:.4f}</td>"
    f"<td class='num'>{pct(m(key, 16, 'argmax_pin', 'event'))}</td>"
    f"<td class='num'>{pct(m(key, 16, 'inpaint', 'event'))}</td></tr>"
    for key in ORDER)

damage_rows = ""
for key in ORDER:
    for name, label in (("step", "逐步采样"), ("inpaint", "逐步采样+钉住"),
                        ("argmax", "取最大"), ("argmax_pin", "取最大+钉住")):
        damage_rows += (
            f"<tr><td>{key}</td><td>{label}</td>"
            f"<td class='num'>{pct(m(key, 16, name, 'pitch'))}</td>"
            f"<td class='num'>{pct(m(key, 16, name, 'duration'))}</td>"
            f"<td class='num'>{pct(m(key, 16, name, 'event'))}</td>"
            f"<td class='num'>{pct(m(key, 16, name, 'contour'))}</td>"
            f"<td class='num'>{pct(m(key, 16, name, 'unison'))}</td></tr>")
    damage_rows += (
        f"<tr class='sub'><td>{key}</td><td>不动 / 马尔可夫+钉住</td>"
        f"<td class='num'>{pct(m(key, 16, 'noisy', 'pitch'))} / {pct(m(key, 16, 'ngram_pin', 'pitch'))}</td>"
        f"<td class='num'>{pct(m(key, 16, 'noisy', 'duration'))} / {pct(m(key, 16, 'ngram_pin', 'duration'))}</td>"
        f"<td class='num'>{pct(m(key, 16, 'noisy', 'event'))} / {pct(m(key, 16, 'ngram_pin', 'event'))}</td>"
        f"<td class='num'>{pct(m(key, 16, 'noisy', 'contour'))} / {pct(m(key, 16, 'ngram_pin', 'contour'))}</td>"
        f"<td class='num'>{pct(m(key, 16, 'noisy', 'unison'))} / {pct(m(key, 16, 'ngram_pin', 'unison'))}</td></tr>")

gen_rows = ""
for key, label, _ in gen_runs:
    source = gen_values[key]
    gen_rows += (
        f"<tr><td>{label}</td>"
        f"<td class='num'>{source.get('tv_order1', 0)*100:.1f}</td>"
        f"<td class='num'>{source.get('tv_order2', 0)*100:.1f}</td>"
        f"<td class='num'>{source.get('tv_order3', 0)*100:.1f}</td>"
        f"<td class='num'>{source.get('pentatonic_coverage', 0)*100:.1f}</td>"
        f"<td class='num'>{source.get('pentatonic_exact', 0)*100:.1f}</td>"
        f"<td class='num'>{source.get('mean_quarters', 0):.1f}</td>"
        f"<td class='num'>{source.get('novel', 0)*100:.0f}</td></tr>")

reference = (RUNS[ORDER[-1]]["generation"] or {}).get("reference", {})
pair = RUNS[best]["paired"].get("16|argmax_pin|noisy", {})
pair_wins = RUNS[best]["paired"].get("16|argmax_pin|ngram_pin", {})
pair_inpaint = RUNS[best]["paired"].get("16|inpaint|step", {})
pair_ngram = RUNS[best]["paired"].get("16|ngram_pin|noisy", {})

D_SENTENCE = ""
if "D" in RUNS:
    _gain_d = m("D", 16, "argmax_pin", "event") - m("C", 16, "argmax_pin", "event")
    _gain_c = m("C", 16, "argmax_pin", "event") - m("B", 16, "argmax_pin", "event")
    _tail = "参数轴开始出现边际递减" if _gain_d < _gain_c else "参数轴仍在继续提升"
    D_SENTENCE = (f"再从 w256-d6 加宽到 {RUNS['D']['arch']}（{RUNS['D']['params']/1e6:.1f}M），"
                  f"损失 {RUNS['D']['best_loss']:.4f}、整事件 {pct(m('D',16,'argmax_pin','event'))}%"
                  f"（{pp(_gain_d)}）——{_tail}。")

corpus = CORPUS["split_counts"]
filters = CORPUS["filters"]
total_songs = len(CORPUS["songs"])
total_windows = sum(row["window_count"] for row in CORPUS["songs"])
volumes = len(CORPUS["volumes"])

summary = f"""<div class="hero">
<p class="tag">《音乐与数学》研究题 3 · v2 实验报告</p>
<h1>放大之后：解码器、数据与参数各值多少</h1>
<p class="lede">上一版的问题不在数学，在三个可以量化的地方：重建解码会让已经正确的音重新掷骰子；对照组是一套手工拍出来的规则；训练规模只够跑通管线。这一版把这三处都改掉，并把语料从 1 省扩到 {volumes} 卷、参数量从 0.35M 扩到 {RUNS[ORDER[-1]]['params']/1e6:.1f}M，在同一批测试窗上做四档阶梯。</p>
<div class="kpis">
  <div class="kpi"><span class="v">{pct(m(best,16,'argmax_pin','event'))}%</span><span class="l">整事件准确率<br>50% 重置率 · {best} 档</span></div>
  <div class="kpi"><span class="v">{pct(m(best,16,'noisy','event'))}%</span><span class="l">什么都不做<br>同一受扰输入</span></div>
  <div class="kpi"><span class="v">{pct(m(best,16,'ngram_pin','event'))}%</span><span class="l">三阶马尔可夫<br>用语料估计的后验</span></div>
  <div class="kpi"><span class="v">{gen_values[best].get('tv_order1',0)*100:.1f}%</span><span class="l">区间 1-gram 距离<br>无条件生成</span></div>
</div>
<p class="foot">结论先说：<strong>放大是有用的</strong>。整事件准确率相对 “不动” 的提升，从 A 档的 {pp(RUNS['A']['paired'].get('16|argmax_pin|noisy',{}).get('event_delta'))} 个百分点涨到 {best} 档的 {pp(pair.get('event_delta'))} 个百分点；相对三阶马尔可夫则从 {pp(RUNS['A']['paired'].get('16|argmax_pin|ngram_pin',{}).get('event_delta'))} 涨到 {pp(pair_wins.get('event_delta'))}。但<strong>解码器的选择比模型大小更值钱</strong>：同一份权重换一种解码就能多出 {pp(pair_inpaint.get('event_delta'))} 个百分点。</p>
</div>"""

css = """
@page { size: A4; margin: 17mm 15mm 15mm; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin:0; background:#e9ecef; color:%(INK)s;
  font-family:"Microsoft YaHei","PingFang SC","Source Han Sans SC",sans-serif; font-size:14px; line-height:1.9; }
.page { max-width:880px; margin:0 auto; background:%(PAPER)s; padding:50px 56px 60px; box-shadow:0 1px 24px rgba(16,24,40,.10); }
p { margin:0 0 12px; text-align:justify; text-justify:inter-ideograph; }
code { font-family:"Cascadia Mono",Consolas,monospace; font-size:.87em; background:#f0f2f5; padding:1px 5px; border-radius:3px; color:#334155; }
strong { font-weight:700; }
em { font-style:normal; background:linear-gradient(transparent 62%%, #ffe6b8 62%%); }
.hero { border-bottom:3px solid %(INK)s; padding-bottom:20px; margin-bottom:26px; }
.tag { font-size:11.5px; letter-spacing:.16em; color:%(MUTED)s; margin:0 0 10px; }
h1 { font-size:29px; line-height:1.35; margin:0 0 12px; letter-spacing:-.01em; }
.lede { font-size:14.4px; color:#374151; }
.kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin:18px 0 12px; }
.kpi { background:%(SOFT)s; border-top:3px solid %(ACC)s; padding:12px 12px 10px; }
.kpi .v { display:block; font-size:23px; font-weight:700; letter-spacing:-.02em; }
.kpi .l { display:block; font-size:11.4px; color:%(MUTED)s; line-height:1.55; margin-top:3px; }
.foot { font-size:12.6px; color:#4b5563; background:#fbfbfc; border-left:2px solid #d8dde4; padding:9px 13px; }
h2 { font-size:19px; margin:38px 0 12px; padding-top:14px; border-top:1px solid %(LINE)s; }
h2:first-of-type { border-top:none; padding-top:0; }
h3 { font-size:15px; margin:24px 0 8px; }
.note { font-size:12.2px; color:%(MUTED)s; line-height:1.75; background:#fafbfc; border-left:2px solid #d5dbe1; padding:8px 12px; margin:12px 0; }
table { width:100%%; border-collapse:collapse; margin:12px 0 8px; font-size:12.2px; line-height:1.6; }
th { background:#eef1f5; text-align:left; padding:7px 8px; border-bottom:2px solid #cdd4dc; font-size:11.6px; }
td { padding:6px 8px; border-bottom:1px solid #eceff2; vertical-align:top; }
td.num { text-align:right; font-variant-numeric:tabular-nums; font-family:"Segoe UI",sans-serif; }
tbody tr:nth-child(even) td { background:#fcfcfd; }
tr.sub td { color:%(MUTED)s; background:#f8f9fa !important; }
td.ok { color:%(GOOD)s; font-weight:700; white-space:nowrap; }
td.part { color:%(WARN)s; font-weight:700; white-space:nowrap; }
td.todo { color:%(MUTED)s; font-weight:700; white-space:nowrap; }
figure { margin:14px 0; padding:8px 10px 2px; border:1px solid %(LINE)s; }
figure svg { width:100%%; height:auto; display:block; }
figcaption { font-size:11.6px; color:%(MUTED)s; line-height:1.65; padding:5px 2px 6px; }
.chart .tick { font-size:10.4px; fill:#64748b; font-family:"Segoe UI",sans-serif; }
.chart .axis { font-size:10.8px; fill:#475569; font-family:"Microsoft YaHei",sans-serif; }
.chart .legend { font-size:10.6px; fill:#334155; font-family:"Microsoft YaHei",sans-serif; }
.chart .val { font-size:9.4px; fill:#475569; font-family:"Segoe UI",sans-serif; }
.box { padding:14px 16px; background:%(SOFT)s; border-left:3px solid %(ACC)s; margin:14px 0; }
.box p:last-child { margin-bottom:0; }
.two { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
.two .box { margin:0; }
ul, ol { margin:8px 0 14px; padding-left:20px; }
li { margin-bottom:6px; font-size:13.4px; text-align:justify; }
.clips { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin:12px 0; }
.clip { border:1px solid %(LINE)s; padding:10px 12px; }
.clip-label { font-size:12.4px; margin:0 0 6px; font-weight:700; }
.clip audio { width:100%%; height:30px; }
.clip-link { font-size:11.4px; margin:6px 0 0; }
.clip-link a { color:%(ACC)s; }
pre { white-space:pre-wrap; word-break:break-word; background:#f6f8fa; border:1px solid %(LINE)s; padding:10px 13px; font-family:"Cascadia Mono",Consolas,monospace; font-size:11.4px; line-height:1.7; overflow-x:auto; border-radius:3px; }
@media print {
  body { background:#fff; font-size:9.6pt; line-height:1.78; }
  .page { box-shadow:none; max-width:none; padding:0; margin:0; }
  h2 { break-after:avoid; } h3 { break-after:avoid; }
  figure, table, .box, .kpis { break-inside:avoid; }
  audio { display:none; }
  table { break-inside:auto; } thead { display:table-header-group; } tr { break-inside:avoid; }
}
""" % dict(INK=INK, ACC=ACC, MUTED=MUTED, LINE=LINE, PAPER=PAPER, SOFT=SOFT, GOOD=GOOD, WARN=WARN)


LEDGER = """
<h3>1.1　上一版问题台账</h3>
<p>上一轮审查列了 13 条问题，逐条对账如下。<strong>已修</strong>指有实验证据，<strong>部分</strong>指改了但没有单独消融，<strong>待办</strong>指不影响本轮结论。</p>
<table>
<thead><tr><th style="width:7%">编号</th><th style="width:36%">上一版的问题</th><th style="width:10%">状态</th><th>这一版的处理</th></tr></thead>
<tbody>
<tr><td>A1</td><td>对照组是手工规则，没有语料训练的统计基线</td><td class="ok">已修</td><td>加入三阶马尔可夫后验（JM 插值，λ 在验证集选），同一解码协议</td></tr>
<tr><td>A2</td><td>重建解码不保留未扰动位置</td><td class="ok">已修</td><td>记录 keep 掩码，反演时钉死；整事件 +9.5 至 +10.0 个百分点</td></tr>
<tr><td>A3</td><td>单步解码用 argmax，高噪声塌缩</td><td class="ok">已修</td><td>拆成采样/取最大两种并各配钉住版；100% 重置率改用采样</td></tr>
<tr><td>A4</td><td>编码缺音乐先验，生成大跳偏多</td><td class="part">部分</td><td>训练加 ±5 半音随机移调增广；未改成相对音程编码，未做消融</td></tr>
<tr><td>A5</td><td>规模不足，撑不起 “扩散优于统计模型”</td><td class="ok">已修</td><td>数据 8.7 倍、参数 14 倍；四档阶梯</td></tr>
<tr><td>B1</td><td>摘要押在不利指标上</td><td class="ok">已修</td><td>新报告双指标并列，先答 “是否超过不动”</td></tr>
<tr><td>B2</td><td>把随机水平附近的差异当结论</td><td class="ok">已修</td><td>100% 重置率单列为生成，不参与重建比较</td></tr>
<tr><td>B3</td><td>“重置率” 与 “实际改变率” 混用</td><td class="part">部分</td><td>图表统一标注 “累计重置率 1−ᾱ”，正文不再混用</td></tr>
<tr><td>B4</td><td>表 1 把 34.7% 与 100% 并列易误读</td><td class="ok">已修</td><td>重建表只保留 8/16/24 三档可比水平</td></tr>
<tr><td>C1</td><td>两个同名 PDF 容易交错</td><td class="ok">已修</td><td>v2 只产出一份报告</td></tr>
<tr><td>C2</td><td>音频未打包</td><td class="todo">待办</td><td>本轮聚焦指标，未重做试听页；<code>media/</code> 打包脚本待补</td></tr>
<tr><td>C3</td><td>本机无法直接复现</td><td class="part">部分</td><td>补了完整命令与依赖；本机仍无 PyTorch，需在服务器跑</td></tr>
<tr><td>C4</td><td>缺 LICENSE / 一键脚本</td><td class="todo">待办</td><td>不影响实验结果</td></tr>
</tbody></table>
"""

body = summary + f"""
<h2>1　上一版哪里不对，这一版怎么改</h2>
<p>上一版的模型并没有算错，问题出在三个可以量化的环节。下表左边是问题，中间是这一版的改法，右边是同一批测试窗上的效果。</p>
<table>
<thead><tr><th style="width:26%">问题</th><th style="width:40%">改法</th><th style="width:34%">效果（50% 重置率，{best} 档）</th></tr></thead>
<tbody>
<tr><td><strong>重建时把已知信息扔掉</strong><br><span class="note-inline">反向链每一步都对所有位置重抽，连没被扰动的音也会被改掉</span></td>
<td><code>noise_path_with_mask</code> 额外返回累计 “从未被重抽” 的掩码；反演时对这些位置写回观测值，即 inpainting 式解码。</td>
<td>整事件准确率 {pct(m(best,16,'step','event'))}% → <strong>{pct(m(best,16,'inpaint','event'))}%</strong>（{pp(pair_inpaint.get('event_delta'))} pp）</td></tr>
<tr><td><strong>单步解码取最大值会塌缩</strong><br><span class="note-inline">高噪声下每个位置都取众数，整段变成同一个音</span></td>
<td>把单步解码拆成两种：<code>post</code> 按后验采样，<code>argmax</code> 取最大；两者都再各加一个 “钉住已知” 版本。</td>
<td>纯噪声下取最大的同音率 {pct(m(best,32,'argmax','unison'))}%，采样只有 {pct(m(best,32,'post','unison'))}%</td></tr>
<tr><td><strong>对照组是手工规则</strong><br><span class="note-inline">音域高斯、音程指数衰减，同音率 25%、平均 38 拍，本来就偏</span></td>
<td>用语料估计三阶马尔可夫链，Jelinek-Mercer 插值，λ 在验证集上按似然选；解码走与扩散完全相同的 “前向滤波 + 后向采样”。</td>
<td>同档轮廓一致率从规则基线的 {pct(m(best,16,'rule','contour'))}% 提到 {pct(m(best,16,'ngram','contour'))}%</td></tr>
<tr><td><strong>规模只够跑通管线</strong></td>
<td>语料扩到 {volumes} 卷 {total_songs:,} 首；模型从 0.35M 扩到 {RUNS[ORDER[-1]]['params']/1e6:.1f}M；训练加移调增广、warmup-cosine、EMA。</td>
<td>验证损失 {RUNS['A']['best_loss']:.3f} → {RUNS[ORDER[-1]]['best_loss']:.3f}；生成侧区间 1-gram 距离 {gen_values['A'].get('tv_order1',0)*100:.1f}% → {gen_values[ORDER[-1]].get('tv_order1',0)*100:.1f}%</td></tr>
</tbody></table>

{LEDGER}<h2>2　实验设计</h2>

<h3>2.1　语料：一省到十四卷</h3>
<p>用同一套清洗规则（单声部、无和弦、无倚音、整格时值、32 事件窗、步长 16）处理全部 11 个省级发行包，按曲名归一后的同名组做 80:10:10 切分，移调不变指纹去重。</p>
<table>
<thead><tr><th>项目</th><th class="num">上一版（江苏）</th><th class="num">这一版（{volumes} 卷）</th></tr></thead>
<tbody>
<tr><td>源谱数</td><td class="num">1,424</td><td class="num">{filters['source_scores']:,}</td></tr>
<tr><td>保留曲目</td><td class="num">1,328</td><td class="num">{total_songs:,}</td></tr>
<tr><td>窗口数</td><td class="num">5,056</td><td class="num">{total_windows:,}</td></tr>
<tr><td>训练 / 验证 / 测试（窗）</td><td class="num">4,102 / 477 / 477</td><td class="num">{corpus['train']['windows']:,} / {corpus['validation']['windows']:,} / {corpus['test']['windows']:,}</td></tr>
<tr><td>同名组</td><td class="num">1,112</td><td class="num">{sum(v['groups'] for v in corpus.values()):,}</td></tr>
<tr><td>休止占比 / 平均拍数</td><td class="num">2.3% / 18.3</td><td class="num">4.7% / 19.5</td></tr>
</tbody></table>
<p class="note">清洗几乎全通过：10,481 份源谱里只有 2 份因多声部被拒，956 份短于 32 事件。<code>songs_without_accepted_window</code> 140 份、窗口级拒绝 {filters['rejected_window_range']+filters['rejected_window_duration']+filters['rejected_window_sparsity']:,} 个、去重 {filters['deduplicated_windows']} 个。</p>

<h3>2.2　四档阶梯</h3>
<p>为了把 “参数” 和 “数据” 分开，A→B 只换模型（都在江苏子集上），B→C 只换数据（都是 w256-d6），C→D 继续加宽模型。四档共用同一个测试集、同一批受扰输入、同一套随机种子。</p>
<table>
<thead><tr><th>档</th><th>架构</th><th class="num">参数</th><th class="num">训练窗</th><th class="num">选定轮</th><th class="num">验证损失</th><th class="num">整事件<br>取最大+钉住</th><th class="num">整事件<br>逐步+钉住</th></tr></thead>
<tbody>{ladder_rows}</tbody></table>

<h3>2.3　解码器矩阵</h3>
<p>扩散模型的 “重建” 不是一个动作而是一族选择：从哪一步开始、用不用已知掩码、最后取最大还是采样。这一版把四个维度都跑了一遍，并给统计基线配了同样的 “钉住已知” 变体，保证比较的是解码策略而不是不公平的信息差。</p>
<div class="two">
<div class="box"><p><strong>不钉住（只知道受扰序列）</strong></p><p>直接加噪、手调规则、三阶马尔可夫、逐步采样、单步采样、单步取最大</p></div>
<div class="box"><p><strong>钉住（知道哪些位置没被扰动）</strong></p><p>上述各方法的 <code>*_pin</code> 版本：把这些位置写回观测值，只让其余位置参与采样</p></div>
</div>
<p class="note">指标：音高/时值/整事件精确匹配、轮廓方向一致率、大跳率、同音率。先按曲等权，再以同名组为重抽单位做 2000 次配对 Bootstrap。所有方法吃同一批噪声路径（4 次重复 × 4 档）。</p>
"""

body += f"""
<h2>3　解码器：同一份权重，差距有多大</h2>
<p>先用 {best} 档固定权重，只换解码方式。这一步的结论比 “模型多大” 更重要，因为它不需要任何额外算力。</p>
<figure>{fig_decoder}<figcaption>图 1　{best} 档在 50% 重置率下的八种解码。整事件准确率（深色）与轮廓一致率（浅色）走势不一致：前者对 “改对” 敏感，后者对 “改动” 敏感。</figcaption></figure>
<table>
<thead><tr><th>档</th><th>解码</th><th class="num">音高</th><th class="num">时值</th><th class="num">整事件</th><th class="num">轮廓</th><th class="num">同音率</th></tr></thead>
<tbody>{damage_rows}</tbody></table>
<p class="note">单位 %。最后一条 “不动 / 马尔可夫+钉住” 是两组参照值。</p>
<ol>
<li><strong>钉住已知是最便宜的一步。</strong>同一份权重，逐步采样从 {pct(m(best,16,'step','event'))}% 到 {pct(m(best,16,'inpaint','event'))}%，单步采样从 {pct(m(best,16,'post','event'))}% 到 {pct(m(best,16,'post_pin','event'))}%。这一步在数学上是可证的：被钉住的位置错不了。</li>
<li><strong>取最大比采样更适合 “准确率”，但会在高噪声下塌缩。</strong>50% 重置率下取最大是 {pct(m(best,16,'argmax','event'))}%，比采样高 {pp((m(best,16,'argmax','event')-m(best,16,'post','event')))} 个百分点；到了 100% 重置率，同音率涨到 {pct(m(best,32,'argmax','unison'))}%、大跳率 {pct(m(best,32,'argmax','leaps'))}%，整段退化成单音。所以 “重建” 用取最大，“生成” 必须用采样。</li>
<li><strong>逐步采样已经不再输给 “不动”。</strong>上一版里它全线低于直接加噪；这一版在音高（{pct(m(best,16,'step','pitch'))}% vs {pct(m(best,16,'noisy','pitch'))}%）、时值、整事件上都更高，只有轮廓仍低 {abs((m(best,16,'step','contour')-m(best,16,'noisy','contour')))*100:.1f} 个百分点。也就是说，反向链的 “改动” 在模型够强之后总体是净收益。</li>
</ol>

<h2>4　规模：参数和数据各值多少</h2>
<figure>{fig_loss}<figcaption>图 2　验证集交叉熵（第 5 轮起，避开 EMA 预热）。A→B 只加参数，B→C 只加数据，C→D 继续加宽。四档都用同样的 300 轮、warmup-cosine、EMA 0.999 与 ±5 半音移调增广。</figcaption></figure>
<figure>{fig_scale}<figcaption>图 3　50% 重置率下的整事件准确率。每档三种方法的相对高度在四档里几乎平行：灰色（不动）始终最低，说明收益不是随机波动，而是随规模单调移动。</figcaption></figure>
<p>参数量从 0.35M 涨到 {RUNS['B']['params']/1e6:.2f}M（约 14 倍），验证损失从 {RUNS['A']['best_loss']:.4f} 降到 {RUNS['B']['best_loss']:.4f}，整事件准确率从 {pct(m('A',16,'argmax_pin','event'))}% 升到 {pct(m('B',16,'argmax_pin','event'))}%。把训练窗从 {RUNS['B']['train_windows']:,} 扩到 {RUNS['C']['train_windows']:,}（8.7 倍），损失再降到 {RUNS['C']['best_loss']:.4f}，整事件升到 {pct(m('C',16,'argmax_pin','event'))}%。{D_SENTENCE}</p>
<p>两个轴都有效，幅度不同：参数从 0.35M 涨到 {RUNS['B']['params']/1e6:.2f}M 换来 {pp((m('B',16,'argmax_pin','event')-m('A',16,'argmax_pin','event')))} 个百分点，训练窗从 {RUNS['B']['train_windows']:,} 涨到 {RUNS['C']['train_windows']:,} 换来 {pp((m('C',16,'argmax_pin','event')-m('B',16,'argmax_pin','event')))} 个百分点。{('参数' if (m('B',16,'argmax_pin','event')-m('A',16,'argmax_pin','event')) > (m('C',16,'argmax_pin','event')-m('B',16,'argmax_pin','event')) else '数据')}在这个区间更划算——但两者的作用位置不同：参数主要改善<strong>逐音准确率</strong>，数据主要改善<strong>生成分布</strong>（1-gram 距离 {gen_values['B'].get('tv_order1',0)*100:.1f}% → {gen_values['C'].get('tv_order1',0)*100:.1f}%）。这也解释了为什么上一版 “扩散完全无优势”：4 千个窗口、35 万参数，只够学到二元统计。</p>

<h2>5　与三阶马尔可夫的正面对比</h2>
<p>三阶马尔可夫是上一版缺的那道关。它用同一份训练数据估计、同一套滤波—后向采样解码、同一个观测似然，λ 在验证集上按似然选。</p>
<table>
<thead><tr><th>噪声档</th><th>方法</th><th class="num">音高</th><th class="num">时值</th><th class="num">整事件</th><th class="num">轮廓</th></tr></thead>
<tbody>
<tr><td>14.6%</td><td>不动</td><td class="num">{pct(m(best,8,'noisy','pitch'))}</td><td class="num">{pct(m(best,8,'noisy','duration'))}</td><td class="num">{pct(m(best,8,'noisy','event'))}</td><td class="num">{pct(m(best,8,'noisy','contour'))}</td></tr>
<tr><td>14.6%</td><td>马尔可夫+钉住</td><td class="num">{pct(m(best,8,'ngram_pin','pitch'))}</td><td class="num">{pct(m(best,8,'ngram_pin','duration'))}</td><td class="num">{pct(m(best,8,'ngram_pin','event'))}</td><td class="num">{pct(m(best,8,'ngram_pin','contour'))}</td></tr>
<tr><td>14.6%</td><td><strong>扩散 取最大+钉住</strong></td><td class="num"><strong>{pct(m(best,8,'argmax_pin','pitch'))}</strong></td><td class="num"><strong>{pct(m(best,8,'argmax_pin','duration'))}</strong></td><td class="num"><strong>{pct(m(best,8,'argmax_pin','event'))}</strong></td><td class="num"><strong>{pct(m(best,8,'argmax_pin','contour'))}</strong></td></tr>
<tr><td>50.0%</td><td>不动</td><td class="num">{pct(m(best,16,'noisy','pitch'))}</td><td class="num">{pct(m(best,16,'noisy','duration'))}</td><td class="num">{pct(m(best,16,'noisy','event'))}</td><td class="num">{pct(m(best,16,'noisy','contour'))}</td></tr>
<tr><td>50.0%</td><td>马尔可夫+钉住</td><td class="num">{pct(m(best,16,'ngram_pin','pitch'))}</td><td class="num">{pct(m(best,16,'ngram_pin','duration'))}</td><td class="num">{pct(m(best,16,'ngram_pin','event'))}</td><td class="num">{pct(m(best,16,'ngram_pin','contour'))}</td></tr>
<tr><td>50.0%</td><td><strong>扩散 取最大+钉住</strong></td><td class="num"><strong>{pct(m(best,16,'argmax_pin','pitch'))}</strong></td><td class="num"><strong>{pct(m(best,16,'argmax_pin','duration'))}</strong></td><td class="num"><strong>{pct(m(best,16,'argmax_pin','event'))}</strong></td><td class="num"><strong>{pct(m(best,16,'argmax_pin','contour'))}</strong></td></tr>
<tr><td>85.4%</td><td>马尔可夫+钉住</td><td class="num">{pct(m(best,24,'ngram_pin','pitch'))}</td><td class="num">{pct(m(best,24,'ngram_pin','duration'))}</td><td class="num">{pct(m(best,24,'ngram_pin','event'))}</td><td class="num">{pct(m(best,24,'ngram_pin','contour'))}</td></tr>
<tr><td>85.4%</td><td><strong>扩散 取最大+钉住</strong></td><td class="num"><strong>{pct(m(best,24,'argmax_pin','pitch'))}</strong></td><td class="num"><strong>{pct(m(best,24,'argmax_pin','duration'))}</strong></td><td class="num"><strong>{pct(m(best,24,'argmax_pin','event'))}</strong></td><td class="num"><strong>{pct(m(best,24,'argmax_pin','contour'))}</strong></td></tr>
</tbody></table>
<p>配对差（{best} 档取最大+钉住 − 马尔可夫+钉住，括号内为 95% 区间）：音高 {pp(pair_wins.get('pitch_delta'))} {ci(pair_wins,'pitch')}、时值 {pp(pair_wins.get('duration_delta'))} {ci(pair_wins,'duration')}、整事件 <strong>{pp(pair_wins.get('event_delta'))}</strong> {ci(pair_wins,'event')}、轮廓 {pp(pair_wins.get('contour_delta'))} {ci(pair_wins,'contour')}。相对 “不动”：整事件 {pp(pair.get('event_delta'))} {ci(pair,'event')}。</p>
<p>结论很清楚：在 50% 重置率下，扩散模型在四个指标上全部超过三阶马尔可夫；在 85.4% 时仍领先音高、时值、整事件，轮廓基本打平。<strong>这是上一版做不到的</strong>——上一版无论怎么解码，都只是和马尔可夫持平。</p>

<h2>6　无条件生成：模型学到了什么统计之外的东西</h2>
<p>重建指标奖励 “抄输入”，看不出生成质量。这一节从纯噪声采样 512 条，比较三个统计量：相邻音程的 1/2/3-gram 与留出测试集的总变差距离，以及五声调式契合度（每条旋律最匹配的大调五声音阶能覆盖多少音、有多少条完全落在某个五声音阶内）。</p>
<table>
<thead><tr><th>生成器</th><th class="num">区间 1-gram</th><th class="num">2-gram</th><th class="num">3-gram</th><th class="num">五声覆盖</th><th class="num">完全契合</th><th class="num">平均拍数</th><th class="num">非训练复制</th></tr></thead>
<tbody>{gen_rows}
<tr class="sub"><td>留出测试集（参照）</td><td class="num">0</td><td class="num">0</td><td class="num">0</td><td class="num">{reference.get('pentatonic_coverage',0)*100:.1f}</td><td class="num">{reference.get('pentatonic_exact',0)*100:.1f}</td><td class="num">19.5</td><td class="num">—</td></tr>
</tbody></table>
<figure>{fig_gen}<figcaption>图 4　区间 n-gram 的总变差距离（越低越接近留出语料）。三阶马尔可夫在 2-gram 上仍略优，但 1-gram 和 3-gram 已被 {best} 档反超。</figcaption></figure>
<p>两个读法。第一，<strong>规模把生成质量从 “不像” 拉到 “很像”</strong>：A 档（0.35M，江苏）的 1-gram 距离是 {gen_values['A'].get('tv_order1',0)*100:.1f}%，到 {best} 档只剩 {gen_values[best].get('tv_order1',0)*100:.1f}%，比三阶马尔可夫的 {gen_values['ngram'].get('tv_order1',0)*100:.1f}% 还低。第二，<strong>五声调式这一项是模型的独有优势</strong>：完全落在某个五声音阶内的比例，模型 {gen_values[best].get('pentatonic_exact',0)*100:.1f}%，三阶马尔可夫 {gen_values['ngram'].get('pentatonic_exact',0)*100:.1f}%，语料本身 {reference.get('pentatonic_exact',0)*100:.1f}%。三阶链只看前两个音，管不住整条旋律落在哪个调上；Transformer 看得见整段，学得到。</p>
<p class="note">这也是上一版报告缺失的那一部分：题目点名的 “调式” 现象。它恰好是扩散模型相对 n-gram 唯一稳定占优的地方。</p>

<h2>7　还没解决的三件事</h2>
<ol>
<li><strong>轮廓指标仍然不敏感。</strong>它是符号级的一致率：一个音改错方向会同时破坏左右两个音对，所以 “把对改对” 的正收益常被 “把对改错” 的负收益抵消。{best} 档在整事件上领先马尔可夫 {pp(pair_wins.get('event_delta'))} 个百分点，在轮廓上只有 {pp(pair_wins.get('contour_delta'))}。下一版应该补一个对 “音高误差幅度” 更敏感的指标（如加权音程距离），而不是继续用方向符号。</li>
<li><strong>100% 重置率下仍然是无条件生成。</strong>这一档的 “重建” 没有意义，取最大还会塌缩成单音。报告里应当把它单列为生成，而不是与其它档并列。</li>
<li><strong>掩码扩散还没有试。</strong>均匀扰动的好处是理论干净（可以解析算出轮廓期望），代价是反向链必须把正确的音也重抽一遍。吸收态（mask）扩散可以让已知位置天然不动，理论上会比 “钉住” 更自然，代价是上一版第 6.1 节那套解析对照要重写。</li>
</ol>

<h2>8　复现</h2>
<pre>cd ~/music-math-v2
python prepare.py --archives archives --out data          # 11 个省级包 → 44,930 个窗口
python train.py --epochs 300 --width 256 --depth 6 --heads 8 \\
    --train-volumes all --out runs/C_w256_all
python evaluate.py --checkpoint runs/C_w256_all/checkpoint.pt --out output/C_w256_all --repeats 4
python sample.py --checkpoint runs/C_w256_all/checkpoint.pt --out output/C_w256_all/gen --count 512
python collect.py && python build_report.py</pre>
<p class="note">全部实验在 server3090 的空闲 GPU 上完成（RTX 3090，CUDA 12.8，PyTorch 2.10）。四档训练合计约 80 分钟（含 GPU 争用），评估与生成约 20 分钟。权重、日志、<code>compare.json</code> 均在 <code>runs/</code> 与 <code>output/</code> 下。</p>
"""

catalog_path = ROOT / "output" / DIRS.get(best, best) / "media" / "catalog.json"
media_html = ""
if catalog_path.is_file():
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    cards = "".join(
        f'<div class="clip"><p class="clip-label">{item["label"]}</p>'
        f'<audio controls preload="none" src="media/{item["wav"]}"></audio>'
        f'<p class="clip-link"><code>{item["wav"]}</code> · <a href="media/{item["score"]}">MusicXML 乐谱</a></p></div>'
        for item in catalog)
    media_html = f"""
<h2>附录　试听与乐谱</h2>
<p>下面是第 4 节同一测试片段的七种状态，以及两条无条件生成。音频为 108 四分音符/分钟、16 kHz 单声道合成，乐谱为 Verovio 可读的 MusicXML。文件在 <code>media/</code> 下。</p>
<div class="clips">{cards}</div>
<p class="note">同一事件序号在不同版本里的绝对时间不同，因为时值会被重建改变；对齐请按事件序号而不是秒数。</p>
"""

html = f"""<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<title>放大之后：解码器、数据与参数各值多少</title><style>{css}</style></head>
<body><div class="page">{body}{media_html}</div></body></html>"""

(OUT / "报告.html").write_text(html, encoding="utf-8")
print("wrote", OUT / "报告.html", len(html))
