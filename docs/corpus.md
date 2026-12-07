# 数据来源与校验

## 语料

本项目**不转载**语料。全部旋律来自《中国民歌集成》的数字化发行包
（Anthology of Chinese Folk Songs，ACFS v261104），11 个省级卷：

<https://github.com/m-july/Anthology-of-Chinese-Folk-Songs/releases/tag/v261104>

下载后把 11 个 zip 原样放进仓库根目录的 `archives/`（该目录已被 `.gitignore` 忽略），再运行：

```bash
python prepare.py --archives archives --out data
```

`prepare.py` 会逐个核对下面的 SHA-256；任一不符即报错退出，不会悄悄产生半份语料。

| 文件 | SHA-256 |
| --- | --- |
| `ACFS-v261103-scores-beijing.zip` | `01636693fe96c3497565ff3bd2170ba516bad4d9f20e21f6985d69b5ffd2a94a` |
| `ACFS-v261103-scores-guangdong.zip` | `89b733cd0e1695eb80d33fb40b8432995a0eb19caa520d2f42e6f6c22e127f66` |
| `ACFS-v261103-scores-hainan.zip` | `37197c3746297c0bd2c75bf28da20a1d9a85f7b81c2974f053879f0f44639da3` |
| `ACFS-v261103-scores-hebei.zip` | `164eda0e3f59b6e189fd35e76e55232ad7316ca60900ba10a3099976298b2628` |
| `ACFS-v261103-scores-henan.zip` | `6f8d7f092646e919f68cc7bf2acc7960a8cb10ca23958f4e2d6f000749cfe020` |
| `ACFS-v261103-scores-jiangsu.zip` | `50ad059f1ba8f2c6d37ee80c4d3c132bfad735d432b4a2bd9835edd9dc9632a0` |
| `ACFS-v261103-scores-jilin.zip` | `2750cd7bfbf0f6601f27dee504e42f4b9c04c4262c15febf335b702947e9bc3e` |
| `ACFS-v261103-scores-shaanxi.zip` | `763b606a0d4d9b1d58f74bef0f355d4d4480ad9a7bd6f8ffa7c58d1ee954e769` |
| `ACFS-v261103-scores-shanghai.zip` | `97daf53687afc6d316b4b39f66d99f3b665f6172b99692b7554ca9dfe76300f1` |
| `ACFS-v261103-scores-sichuan.zip` | `90c326930ec170672a563f6708075fab3718ff8cb7a663fa6dd0f2ef620654ec` |
| `ACFS-v261103-scores-tianjin.zip` | `93a862177c9c424b03f463f7ee5c36f1e17f827c22f38dd1139beee4a9689efd` |

## 清洗规则

`prepare.py` 读 MusicXML，只保留：

- 单声部、单一 voice、无和弦（`<chord>`）、无 `backup`/`forward` 游标；
- 无装饰音（grace）、无零时值音符；
- 时值落在十六分音符网格上（换算后必须是整数）；
- 音高不是微分音；整体按八度平移后落在 C3–C6（324 首需要平移，24 首跨度超过三个八度被拒）；
- 至少 8 个十六分音符长、20 个有声音符。

超过全音符的时值会被拆成带连线的段（786 处），这样两种编码都能表示。
连音线只在两端标记配对时合并（1,178 处）；语料中另有约 49,000 个只带单侧标记的
`tie`/`tied` 标记没有合并——宁可保留成同音重复，也不冒把连奏线误并成时值的风险。

去重按“移调不变指纹”（相邻音程 + 时值）在省内进行；跨省的重复只记录不删除
（不同省唱同一首曲子是真实的，删掉反而制造标签噪声）。

按“同名组”（去掉编号与括注后的标题）做 80:10:10 切分，保证同一首曲子的不同记谱
不会横跨训练集与测试集。

产物：

- `data/songs.npz`：`notes`（int16，N×2，逐音符的音高与时值）、`offset`、`split`、`province`
- `data/songs.json`：清洗计数、切分统计、逐曲元信息，以及 `songs_sha256`
- `data/corpus_gene.npz` / `data/corpus_event.npz`：两套窗口语料（`encode.py` 生成）

`songs_sha256` 与每个窗口语料的 `corpus_sha256` 同时写进检查点，加载时会核对——
换了语料就不可能误用旧权重。

## 许可

语料的版权与使用条款以上游发行包为准。仓库提供下载指引与校验值，另附报告用于分析的少量节选谱例。
