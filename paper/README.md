# 论文源码

`main.pdf` 是成品，`main.tex` 是源文件。这是把工程汇报体重写成的学术论文体：
摘要—引言—相关工作—方法（含命题与证明）—实验设计—结果—讨论—结论—附录—参考文献，21 页。

## 编译

```bash
tectonic -X compile main.tex        # 推荐：单文件、自动拉包
# 或：xelatex main.tex && xelatex main.tex
```

必须用 XeLaTeX / tectonic，因为中文走 `ctex` + 系统字体（SimSun / SimHei，Windows 自带）。
换到没有这两款字体的机器，改 `main.tex` 顶部的 `\setCJKmainfont` / `\setCJKsansfont` 即可
（例如 `Noto Serif SC` / `Noto Sans SC`）。

**注意**：不要用 `newpxtext` 配中文——它会破坏 fontspec 的字体查找（`\setCJKmainfont{SimSun}`
会报 font not found）。西文用 `mathpazo`（Type1 Palatino），已验证可用。

署名：把 `main.tex` 里的 `\newcommand{\paperauthor}{...}` 改成“姓名（学号）”即可。

## 重新生成图表

图与结果表都由 `../results/compare.json`（及 `../results/D_w384_all.json` 的语料分布）生成，
没有手抄的数字；表 1 的语料计数例外，它来自 `prepare.py` 的 `corpus.json`，在脚本中作常量保存：

```bash
python make_assets.py
```

- `figures/*.pdf`：给 LaTeX 用的矢量图；同名 `.png` 给仓库 README 预览
- `tables/*.tex`：booktabs 表格，正文用 `\input` 引入
- `derived.json`：正文引用的派生量（保留率、各档指标、配对差），便于核对

图 1（替换核的累计结构）是 `main.tex` 里的 TikZ，不经过 Python。
