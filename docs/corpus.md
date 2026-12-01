# 数据来源与校验

## 语料

本项目**不转载**语料。全部旋律来自《中国民歌集成》的数字化发行包（Anthology of Chinese Folk
Songs，ACFS v261104），11 个省级卷：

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

## 清洗与切分

`prepare.py` 读 MusicXML，只保留单声部、无和弦/倚音、时值落在十六分音符网格上的旋律；音高
限制在 C3–C6；按 32 事件切窗、步长 16；以「同名组」为单位做 80:10:10 切分，保证同一首曲子的
不同记谱不会跨在训练集与测试集两侧。

产物：

- `data/corpus.npz`：`tokens`（uint8，N×32×2）、`song`、`split`、`start`
- `data/corpus.json`：清洗计数、切分统计、逐曲元信息，以及 `corpus_sha256`

`corpus_sha256` 同时写进每个检查点，加载时会核对——换了语料就不可能误用旧权重。

## 许可

语料的版权与使用条款以上游发行包为准，本仓库只提供下载指引与校验值，不包含任何原始谱面。
