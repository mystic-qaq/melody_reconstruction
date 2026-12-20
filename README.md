# 旋律的两种整数写法

**符号扩散模型中的编码、条件与地域风格** · 《音乐与数学》课程研究题 3

[论文 PDF](paper/main.pdf) ｜ [LaTeX 源文件](paper/main.tex) ｜ [结果数据](paper/derived.json) ｜ [试听材料](media/) ｜ [听感实验](listening/public/index.html)

---

把一首民歌写成一行整数，有两种写法。**网格编码**把时间切成等长的十六分格子，每格一个整数，
音符的时值靠“延长”符号堆出来；**事件编码**一个整数就是一个音符，音高与时值一起编进去。
两种写法都出现在课堂上或上一版作业里，本文把它们放进同一个扩散框架、同一份语料、同一套指标，
并且问三个问题：编码的差别值多少？给模型一个省份条件，它能不能生成出可辨认的地域风格？
在真实民歌上，这种风格本身有多可辨认？

数据集是《中国民歌集成》的十一个省级卷：10,228 首单声部民歌、100 万个音符、11 个省。
模型是均匀替换核的离散扩散。同一编码内，P 与 A 共享骨干架构，P 额外接收省份条件。
两种编码各训练两个种子。事件编码的部分检查点训练日程不同，见论文表中的选定轮、记录轮与配置上限。

![同一段旋律的两种写法](paper/figures/encoding.png)

*同一段两小节的旋律：上面是钢琴卷帘，中间是网格编码的 32 个整数（38 表示延长），
下面是事件编码的整数（音高序号 × 16 + 时值 − 1）。*

## 结论速览

- **本语料的记谱含有省份信号。** 线性分类器在真实留出集上达到 **37.6%**，梯度提升树达到 **47.2%**，随机水平为 9.1%。
- **条件注入提高了生成的省份一致性。** 网格 P 生成样本有 **22.7%** 被判为请求省份（top-3 为 50.4%），
  网格 A 为 **9.3%**。用同一个线性分类器在真实留出集的表现归一化，P 的得分为 **47.7%**。
- **省份条件改变输出。** 同噪声换十一个省份，输出之间的距离是同条件重复采样的 **1.20 倍**（网格 A 为 **0.99**）。
  从 $t=16$ 去噪做跨省迁移时，网格 P 的目标省命中率为 **16.7%**，网格 A 为 **8.5%**。网格 P 的源省命中率为 **13.2%**。
- **编码改变了噪声落在乐谱上的方式。** 匹配验证集的输入逐格音高后，在 **129 条同源乐句**上，
  事件版恢复更多逐格音高，网格版保留更多事件起点。整音符差值为 **+1.7 个百分点**，配对 95% 区间为 **−0.2 至 +3.9**。
- **重建改善了部分局部信息。** 网格 P 在 50% 扰动下的整音符准确率是 27.9%，不动为 25.8%。只看被改动格，
  网格 P 恢复 **29.9%** 的音高，三元后验基线恢复 **19.2%**。改动位置只参与评分。
- **绝对音级分布偏差较大。** 网格 P 的音程距离为 **0.042**，绝对音级距离为 **0.215**。
  后者同时受到全曲调高和音阶材料影响，可与四档谱例一起解读。

- **听感（5 名听者、120 个判定，双盲）。** 自然度强制二选一里，扩散以 **80.0%** 胜过三阶马尔科夫
  （5/5 决定性听者、8 题 8 胜，`p = 0.0625`）；地域风格配对听辨里省份条件是 **50.0%**（`p = 1.000`），
  重建保真 **62.5%**（`p = 0.125`）。5 人时听者级符号检验能取到的最小 `p` 是 0.0625，
  且 5 名听者全部未受训，这些数读作方向证据而非确证。

![重建准确率随扰动档位的变化](paper/figures/reconstruction.png)

## 论文

`paper/main.pdf` 使用 XeLaTeX 排版。主表、主图与多数实验读数由 `paper/make_assets.py` 从
`paper/derived.json` 和 `results/` 的补充实验数据生成。四档实谱根据 MusicXML 重排。

```
摘要 → 引言 → 相关方法与理论框架 → 单声部旋律的两种离散表示 → 方法
     → 实验设计 → 结果 → 讨论 → 结论
附录 A 完整扰动档位重建结果矩阵 / B 实验复现说明 / C 试听材料与双盲听感评估装置 / D 模型容量消融验证
```

## 仓库结构

```
.
├── paper/               论文：main.tex / main.pdf / figures / tables / make_assets.py
├── results/             省份可辨识度预检 + 尺子（province_probe.npz）
├── output/              每个运行的生成样本与重建指标；paper/derived.json 是全文数字的唯一来源
├── media/               9 段试听音频（22.05 kHz）与对应 MusicXML
├── listening/           双盲试听装置：public/（页面+刺激，唯一被服务的目录）、key.json（答案键）、分析与回收
├── docs/corpus.md       语料下载地址与 11 个发行包的 SHA-256
├── tests/               编码、指标、采样器与条件接线的单元检查（不需要数据，不需要 GPU）
│
├── melody.py            两种编码、词表、替换核、噪声路径
├── prepare.py           MusicXML → 每首完整音符序列（SHA-256 校验、清洗、同名组切分）
├── encode.py            音符序列 → 两种窗口语料
├── diffusion.py         条件去噪器（adaLN-zero）、EMA、闭式反向步、调度
├── train.py             训练（warmup-cosine、EMA、±5 半音移调增广并把移调量作为条件）
├── sample.py            从纯噪声生成，含去噪步数扫描
├── evaluate.py          配对重建：4 档扰动 × 4 次重复 × 多方法
├── gen_eval.py          生成的分布指标与省份一致性
├── controllability.py   同噪声换条件、风格迁移、移调旋钮
├── ngram.py             1/2/3 阶马尔科夫后验（与扩散同一个观测模型）
├── baselines.py         课堂第 1--3 章：一元、马尔科夫、遗传算法
├── style.py             固定尺子：特征 + 闭式线性探针
├── province_probe.py    可辨识度天花板与特征族消融
├── metrics.py           四层指标（格 / 音符 / 节奏 / 调式）
├── assets.py            合成音频（22.05 kHz）与 MusicXML 导出
├── make_stimuli.py      组装听感实验与试听材料
├── collect.py           汇总 → paper/derived.json
├── jobs.py / jobs_eval.py  训练与评测的调度脚本（按空闲显存分配 GPU）
└── paper/make_assets.py 从 derived.json 生成全部图、表与正文数字
```

## 快速开始

### 只读论文

直接打开 [`paper/main.pdf`](paper/main.pdf)。

### 从原始评测复核报告数值

[`results/original_evidence.zip`](results/original_evidence.zip) 保存训练历史、逐次运行的生成与重建指标、
基线、可控性实验结果和汇总用语料统计。风格迁移行采用从 $t=16$ 起步的复跑结果。
每个种子的按曲重抽区间保存在对应的 `reconstruction.json` 中。

```bash
python -m zipfile -e results/original_evidence.zip output/evidence
python collect.py --output output/evidence/output --results output/evidence/results --data output/evidence/data --out output/recollected.json
python -c "import json; from pathlib import Path; assert json.loads(Path('output/recollected.json').read_bytes()) == json.loads(Path('paper/derived.json').read_bytes())"
```

### 使用已训练的模型

[`results/checkpoints.json`](results/checkpoints.json) 列出权重文件、验证选定轮和 SHA-256。`weights/` 提供四个主配置的种子 4721 权重，
另含第二个种子和小网格 P 的补充检查点。导出文件保留原检查点的完整验证选定张量和历史，可直接推理。
本地 [`weights/main_models.zip`](weights/main_models.zip) 打包了四个主权重和各自的校验信息，可直接作为提交附件。
`weights/` 作为本地附件保存，Git 检出不会下载这些文件。

```bash
python sample.py --checkpoint weights/gene_P_s4721/checkpoint.pt --out output/rerun/gene_P_s4721 --count 256 --steps 32
python evaluate.py --checkpoint weights/gene_P_s4721/checkpoint.pt --out output/rerun/gene_P_s4721 --levels 16 --repeats 4 --ngram
python gen_eval.py --input output/rerun/gene_P_s4721 --out output/rerun/gene_P_s4721
python controllability.py --checkpoint weights/gene_P_s4721/checkpoint.pt --out output/rerun
```

`sample.py` 只需要模型权重。重建以及生成指标需要先准备语料和已附的 [`results/province_probe.npz`](results/province_probe.npz)。
在不同 GPU、PyTorch 或批大小上重新抽样时，逐样本输出可能变化。原始报告数字用上面的评测归档复核。

### 补充实验与谱例

```bash
python audit_experiments.py
python paper/case_score.py
```

同片段配对结果见 [`results/paired_encoding.json`](results/paired_encoding.json)，四档谱例见
[`media/score_example/`](media/score_example/) 及 [`results/score_example.json`](results/score_example.json)。
生成五线谱 PDF 需要 `verovio` 与 `pymupdf`。`t=16` 用 [`results/score_t16.npz`](results/score_t16.npz) 中归档的单条输出。
容量抽查用上面的推理命令分别评估 `gene_P_s4721` 和 `gene_P_w96d3_s4721`，重建统一使用 `--batch 192` 并省略 `--ngram`。
数值见 [`results/capacity_check.json`](results/capacity_check.json)。

### 重画图表

```bash
python paper/make_assets.py --figures --output output/evidence/output
```

`--output` 指向上一节解包出的评测目录。编码示意和语料统计图还需要准备后的 `data/`。

### 跑单元检查（不需要数据，不需要 GPU）

```bash
python -m unittest discover -s tests -t .
```

二十三项检查覆盖编码往返、词表覆盖、指标恒等性、五声契合度、尺子可分性、
枚举验证类别后验、反向链对完美去噪器的还原、
条件模型与非条件模型除省份表外逐张量相同、移调只动音高不动延长等。

### 完整复现

语料不随仓库分发。按 [`docs/corpus.md`](docs/corpus.md) 下载 11 个省级包放进 `archives/`，然后：

```bash
python prepare.py --archives archives --out data
python encode.py  --data data
python jobs.py                     # 8 个主模型 + 4 个附录运行，自动分配 GPU
python jobs_eval.py                # 生成、重建、指标、可控性
python baselines.py --out output/baseline
python gen_eval.py --input output/baseline --out output/baseline
python collect.py --output output --out paper/derived.json
python paper/commands.py           # 复现命令由检查点的 config 反向生成
python paper/make_assets.py --figures
cd paper && tectonic -X compile main.tex
```

八个主模型上限 240 轮（event·P·s4721 启动较早，跑到 283/350，检查点同样由验证集选出），
在 8 张 RTX 3090 上并行约 1 小时；评测与生成约 20 分钟。

### 听感实验

```bash
python -m http.server -d listening/public 8000
```

打开 `http://localhost:8000`。只服务 `listening/public/`（页面 + `stimuli.json` 音符序列）；
答案键 `listening/key.json` 在被服务目录之外，听者拿不到方法标签。
音频由 WebAudio 现场合成，所以仓库里不需要存几十兆音频。听者结束时导出 CSV 放进
`listening/responses/`，再运行 `python listening/analyze.py`（听者级符号检验、聚类自助 CI、
Fleiss κ、受训/未受训分层与 Fisher 精确检验），写出 `listening/results.json`，
论文表 9 与图 10 由它经 `paper/derived.json` 生成。本文的 5 份 CSV 已在该目录。

### 提交前检查清单

- 已在 `paper/main.tex` 首页汇总第 1 组成员姓名及实际分工，并重新编译 `paper/main.pdf`（分工依据 PR #1–#4 及仓库实验与论文记录）。
- 提交附件：[音乐与数学-第3题-组1.pdf](paper/音乐与数学-第3题-组1.pdf)（与 `paper/main.pdf` 内容完全相同；“-”为英文减号）。
- 在截止时间前（2026-12-21 周一 23:59）同时提交至教学网与课程邮箱 `musicmathspku@163.com`，邮件标题与附件名统一为 `音乐与数学-第3题-组1`。

## 实验设置

| | 编码 | 窗口 | 词表 | 训练窗 | 参数 |
| --- | --- | --- | ---: | ---: | ---: |
| 网格 P/A | 十六分格 + 延长 | 128 格（32 个四分音符） | 39 | 19,856 | 7.17M |
| 事件 P/A | 音高 × 时值 | 48 事件（约 30 个四分音符） | 608 | 21,926 | 7.44M |

扰动核：每步以概率 α_t 保留原符号，否则在词表上均匀重抽；ᾱ_t = cos²(πt/2T)，T = 32。
四个档位 t = 8/16/24/32 对应累计扰动率 14.6% / 50.0% / 85.4% / 100%。
条件 c = (扩散步 t, 实际移调量 s, 省份, 格内位置)，用 adaLN-zero 注入。
指标：格级、音符级、节奏、调式四层，外加省份一致性；逐曲等权，按曲重抽 2,000 次配对自助。

## 数据与许可

- **语料**：来自《中国民歌集成》数字化发行包（ACFS v261104，11 个省级卷）。版权与使用条款以上游为准，
  本仓库提供下载指引、SHA-256 校验值及报告使用的少量节选谱例。
- **代码与论文**：MIT，见 [LICENSE](LICENSE)。

## 已知边界

论文第 7 节把这些写进了“局限”，这里再列一遍，免得只读 README 的人误判：

- **听感样本小，且全部是未受训听者。** 5 名听者、120 个判定，均自报未受 ≥3 年音乐训练。
  听者级符号检验在这一人数下的最小 `p` 是 0.0625，所以 T3 的 80.0% 与 T1 的 62.5% 都停在“不显著”；
  T2 的 50.0% 只能读作“没有证据”，不能读作“证明听不出”。受训/未受训分层比较无法进行。
- 表示是单声部、无歌词、无装饰音、无力度与速度；“民歌的韵味”这一层没有被建模。
- 省份是“地域风格”的粗糙代理：一个省内还有方言区、体裁与题材的差异。
- 每配置两个训练种子。重建图上的阴影表示两个种子的范围，按曲自助区间另附在原始评测记录中。
- 归一化省份一致性采用同一线性分类器在真实留出集的准确率（约 37.6%）为参照。
  换用其他分类器时，需要同时重测真实和生成样本。
- 遗传算法直接以尺子为适应度，它的分数是“骗过这把尺子”的上界，不能与扩散模型的条件一致性等价看待。
