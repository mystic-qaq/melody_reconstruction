# 从被扰动的谱面还原旋律

**解码策略与先验规模的可分离效应** ·《音乐与数学》课程研究题 3

[论文 PDF](paper/main.pdf) ｜ [LaTeX 源文件](paper/main.tex) ｜ [结果数据](results/compare.json) ｜ [试听材料](media/)

---

给定一段被随机扰动的民歌旋律，能否还原它原本的样子？在这个还原里，“模型知道多少”与
“如何使用已知信息”各自值多少？

本项目把记谱与传唱中的变形建模为一个**离散替换信道**，在 32 事件的音高—时值序列上训练
时间条件 Transformer 去噪器；在 4,287 个测试窗上，把**先验**（三阶 n-gram vs 神经去噪器）
与**解码**（是否钉住已被扰动的位置、逐步或单步、采样或取最大）当作两个独立因子来测量。

![同一段旋律在五种状态下的音高轨迹](paper/figures/pianoroll.png)

*同一 32 事件窗：受扰输入（50% 扰动）、三种钉住式重建，以及从纯噪声起步的取最大输出（塌缩成单音）。*

## 结论速览

- **50% 扰动下**，最优组合（单步取最大·钉住已知）的整事件准确率 **50.6%**，比“原样输出受扰输入”
  高 23.5 个百分点，比同一推断协议的三阶 n-gram 高 11.8 个百分点（95% 配对区间 [11.5, 12.1]）。
- **但解码比规模更值钱。** 同一份权重只换解码方式就值 13.6–14.8 个百分点，且这一收益在四档规模上
  几乎不变（与容量无交互）；而把参数扩大 40 倍、训练窗扩大 8.7 倍只换来 7.2 个百分点。
- **整体指标会骗人。** 未扰动的位置是“白送”的：50% 扰动下 66.3% 的音高准确率，扣掉白送之后
  只剩 32.6%——这才是模型在真正被扰动的音上的能力。

| 输出方式（D 档，t=16，扰动率 50%） | 音高 | 时值 | 整事件 | 轮廓 |
| --- | ---: | ---: | ---: | ---: |
| 不动（把受扰输入原样输出） | 51.3 | 53.1 | 27.2 | 55.4 |
| 三阶 n-gram · 钉住已知 | 59.9 | 64.8 | 38.8 | 56.1 |
| 逐步采样 · 钉住已知 | 62.9 | 71.5 | 45.5 | 59.1 |
| 单步取最大 · 钉住已知 | **66.3** | **75.7** | **50.6** | **62.1** |

“钉住已知”＝把未被扰动的位置在每一步写回观测值（inpainting 式解码）。完整矩阵见论文表 4、表 9。

## 论文

`paper/main.pdf`，21 页，XeLaTeX 排版。除正文外，方法节给出了替换核的三条性质及证明
（复合封闭、掩码的边缘分布、后验的两点混合），讨论节记录了三个指标各自的系统偏差。

```
摘要 → 引言 → 任务与相关工作 → 方法 → 实验设计 → 结果 → 讨论 → 结论
附录 A 完整解码器矩阵 / B 复现 / C 试听与乐谱
```

## 仓库结构

```
.
├── paper/               论文：main.tex / main.pdf / figures / tables / make_assets.py
├── results/             四档实验的完整结果；compare.json 是全文数字的唯一来源
├── media/               8 段试听音频（16 kHz）+ 对应 MusicXML 乐谱
├── docs/corpus.md       语料下载地址与 11 个发行包的 SHA-256
├── tests/               编码与扰动核的单元检查（不需要数据、不需要 GPU）
│
├── melody.py            编码、前向替换核、累计 keep 掩码、手调规则先验
├── diffusion.py         Transformer 去噪器、EMA、闭式反向步、钉住式修复
├── ngram.py             三阶 n-gram 估计、Jelinek–Mercer 插值、前向滤波 + 后向采样
├── prepare.py           MusicXML → 统一语料（含 SHA-256 校验与同名组切分）
├── train.py             训练（warmup-cosine、EMA、±5 半音移调增广）
├── evaluate.py          配对评估：11 种输出 × 4 档扰动 × 4 次重复
├── sample.py            无条件生成与分布指标（音程 n-gram、五声调式）
├── examples.py          导出 WAV 与 MusicXML
├── assets.py            合成音频、写出乐谱
├── collect.py           汇总四档结果 → results/compare.json
└── build_report.py      上一版 HTML 汇报的生成器（已被论文取代，保留以便重建）
```

## 快速开始

### 只读论文

直接打开 [`paper/main.pdf`](paper/main.pdf)。

### 复现全部图表（约 1 分钟，只需 numpy + matplotlib）

```bash
pip install numpy matplotlib
python paper/make_assets.py
```

脚本从 `results/compare.json` 重画论文的 6 张图（PDF + PNG）与 7 张表，写到 `paper/figures/`、
`paper/tables/`。正文与结果表中的数值都从这份 JSON 读出，或由文中写明的公式（如“未知位置准确率”
`(a − ᾱ_t)/(1 − ᾱ_t)`）现场算出。唯一的例外是表 1 的语料计数——它来自 `prepare.py` 写出的
`corpus.json`，因为语料不随仓库分发、无法现场重算，所以在 `make_assets.py` 里作为常量保存。

### 跑单元检查（不需要数据，不需要 GPU）

```bash
python -m unittest discover -s tests -v
```

七个检查覆盖编码往返、移调不变指纹，以及论文命题 3.1/3.2 的数值验证（某位置从未被替换的概率
等于 ᾱ_t、掩码逐层嵌套、掩码为真的位置观测值就是原值）。

### 完整复现

语料不随仓库分发，按 [`docs/corpus.md`](docs/corpus.md) 下载 11 个省级包放入 `archives/`，然后：

```bash
python prepare.py  --archives archives --out data
python train.py    --epochs 300 --width 384 --depth 8 --heads 8 \
                   --train-volumes all --out runs/D_w384_all
python evaluate.py --checkpoint runs/D_w384_all/checkpoint.pt \
                   --out output/D_w384_all --repeats 4
python sample.py   --checkpoint runs/D_w384_all/checkpoint.pt \
                   --out output/D_w384_all/gen --count 512
python examples.py --results output/D_w384_all \
                   --samples output/D_w384_all/gen/samples.npz \
                   --out output/D_w384_all/media
python collect.py
```

四档合计：训练约 80 分钟，评估与生成约 20 分钟（单张 RTX 3090，PyTorch 2.10）。A 档（0.35M）
在 CPU 上也能跑通。

### 重新编译论文

```bash
cd paper
tectonic -X compile main.tex      # 或 xelatex main.tex 两次
```

需要 XeLaTeX（中文走 `ctex` + 系统字体 SimSun / SimHei）。署名在 `main.tex` 的
`\newcommand{\paperauthor}{...}` 一行。

## 实验设置

四档规模阶梯，A→B 只换模型，B→C 只换数据，C→D 再继续加宽；四档共用同一测试集、同一批受扰输入、
同一组随机种子。

| 档 | 架构 w·d·h | 参数量 | 训练窗 | 验证损失 | 整事件（t=16） |
| --- | --- | ---: | ---: | ---: | ---: |
| A | w96·d3·h4 | 0.35M | 4,135 | 1.1880 | 43.4 |
| B | w256·d6·h8 | 4.78M | 4,135 | 1.1416 | 48.1 |
| C | w256·d6·h8 | 4.78M | 36,157 | 1.1070 | 50.1 |
| D | w384·d8·h8 | 14.26M | 36,157 | 1.1025 | 50.6 |

扰动核：每步以概率 α_t 保留原符号，否则在词表（音高 37 类含休止、时值 16 类）上均匀重抽；
ᾱ_t = cos²(πt/2T)，T = 32。四个实验档位 t = 8, 16, 24, 32 对应累计扰动率
14.6% / 50.0% / 85.4% / 100%。评测指标：音高、时值、整事件精确匹配，轮廓方向一致率，大跳率，同音率；
逐曲等权，按同名组重抽 2,000 次做配对 Bootstrap。

## 数据与许可

- **语料**：来自《中国民歌集成》数字化发行包（ACFS v261104，11 个省级卷）。版权与使用条款以上游为准，
  本仓库只提供下载指引与 SHA-256 校验，不转载任何原始谱面。
- **代码与论文**：MIT，见 [LICENSE](LICENSE)。

## 已知边界

论文第 6.5 节把这些都写进了“局限”，这里再列一遍，免得只读 README 的人误判：

- 主结果是**掩码已知**的修复（oracle-mask），不是盲修复。真实整理场景不知道哪些音是错的，
  50.6% 应读作“若掩码估得完全正确”的上界；不钉住的盲重建行在同一张表里，低 8 个百分点以上。
- 每档只训练一个随机种子，置信区间只覆盖测试集抽样，不覆盖训练随机性；C 与 D 的 0.5 个百分点不显著。
- 表示是单声部、32 事件窗，没有力度、速度、拍号；“民歌的韵味”这一层没有被建模。
- 没有做听感实验。两个指标背离时，哪个“更音乐”，需要听觉来判断，本文只能指出现象。
