# MOSU2 官方项目主页与 GitHub 展示仓归档

- **类型：** 官方项目主页 / 展示仓
- **项目：** MOSU2: Long-range Navigation System with Multi-modal Scene Understanding
- **主页：** https://jinggm.github.io/mosu2/
- **展示仓：** https://github.com/jingGM/mosu2
- **论文（arXiv v1）：** https://arxiv.org/abs/2611.11148
- **项目站点：** 论文 PDF、视频、架构图、定量结果、BibTeX
- **代码：** 未发现机器人导航系统的训练、推理或部署代码；仅站点 \`index.html\` 与 \`assets/\`、\`mosu2.mp4\`、\`mosu2_paper.pdf\`、\`README.md\`、\`LICENSE\` 等公开文件（核查日期 2026-11-17）。
- **核对范围：** 已通读官方站点 HTML 各区块（标题/作者、摘要、Contributions、Method、Real-world Results、Limitations、BibTeX），并核对 GitHub 根目录全部 7 个条目与 README（仅“# mosu2”）及静态站点 index.html。未声称读过展示仓中另存 PDF 或运行导航程序。
- **通读：** 已完成

## 与 arXiv 版本的显式差异

- **作者：** 项目页列 9 人（包括 Michelle Q. Wang Baldonado 与 Steve Cousins）；arXiv:2611.11148v1 列 7 人。入库的论文引文以 arXiv v1 为准，网站作者用于描述当前网页状态，不将两版混成一版。
- **结果：** 项目页写导航成功率 41%→93%，并列停止手势 0%→67%、信号路口 0%→100%；arXiv v1 Table 2 对应五组不加权均值 61.8%→94.2%、停止手势 61%→71%、信号路口 42%→100%。项目页图片与本地 PDF 可能对应不同稿次，未核实版本映射，须分别引用。
- **时序：** 项目页说 5 帧 / 2.5 s，而 arXiv v1 §4.1 写 5 帧、0.2 s 采样、覆盖 1.0 s。Wiki 采用 arXiv v1 的实验设置。
- **代码开放程度：** GitHub 链接是项目展示网站仓库，不能误标为 MOSU2 导航实现开源；截至核查日未找到可执行导航算法入口。

## 对 Wiki 的映射

- [MOSU2 论文实体](../../wiki/entities/paper-mosu2.md)
- [论文一手归档](../papers/mosu2_arxiv_2611_11148.md)

## 2026-12-24 复核

- 仍可打开官方项目页，当前 Paper (PDF) 指向 [arXiv 最新版](https://arxiv.org/pdf/2611.11148)，不是早期另存 PDF。站点 mosu2_paper.pdf 请求返回 404；当前 GitHub [固定提交 92fe443](https://github.com/jingGM/mosu2/tree/92fe44335aed5f81edf6368c445c5512942ff9d5) 根目录页面仅展示 .nojekyll、LICENSE、README.md、index.html、mosu2.mp4、assets/；assets 内为四张图片。
- README 仍为单行标题，根 LICENSE 为 Apache-2.0，index.html 无独立或嵌入脚本；仅确认当前公开展示仓的许可，不表示算法、训练、ROS 或真机导航代码已公开。
- 完整读取当前页面全部正文与表格，站点依旧列九位作者，导航均值 41%→93%、检测 58%→91%、时延 1.7→4.8s，5 帧/2.5s；论文最新版一致维持七位作者和另一组数据。因此不能以网页表替换论文表，也不把网页视频当作算法运行代码。未逐帧核验演示。
- 通过文件提交历史找到 [fbc3492 的旧 PDF](https://github.com/jingGM/mosu2/blob/fbc349220c3405167c2dd30821cff757e92df49f/mosu2_paper.pdf)：17 页，已通读全部正文、公式 1–17、图 1–10、表 1–2、结论、声明与参考文献。七人署名、Table 2 全部数字和 5 帧/0.2 s 条件均与 arXiv 一致；文件 SHA256 为 19720b4e643f689198b0cd1c1011a04941e1d505a2621491fb10b7ce67189b63，与 arXiv 三版本 PDF 均非同一字节文件。当前分支已移除该 PDF，不能把此前项目页的九人署名和另一组数字归给此 PDF。
