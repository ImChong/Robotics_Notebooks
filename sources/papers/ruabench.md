# A Real-Time Dynamic Manipulation Benchmark for Robot-Use Agents

- **作者与团队：** RUABench Team；报告列清华大学、Striding AI、无问芯穹、Sharpa、腾讯 Robotics X 等机构。
- **补充原文：** [arXiv v1](https://arxiv.org/abs/2612.25287v1) · [61 页 PDF](https://arxiv.org/pdf/2612.25287v1)，2026-12-15。SHA-256：`56c34d25e66814679c11db63161a3b806026755f4bfce6853c5d0ef4efc12970`。
- **原版项目页报告：** [作者发布的 59 页 PDF](https://ruabench.github.io/paper/RUABench.pdf) · [项目页](https://ruabench.github.io/) · [在线文档](https://ruabench.github.io/docs/)。
- **通读：** 已完成
- **新版核对范围：** 完整核对 arXiv v1 正文 §1–7、附录 A–F（含任务卡）、图 1–11 图注与表 1–22；抽查任务卡及失败案例图像。PDF 转文本出现结构警告，但分段提取和末段渲染可读取到第 61 页。
- **旧版核对范围：** 报告的任务构造、实现、评测、分析与局限，附录的冻结布局、时序协议、实验细节与任务说明；官方文档的执行完整性与指标，以及评测 CLI 与运行入口。未运行仿真或下载完整数据。
- **PDF 快照 SHA-256：** `6a9392f4a24ea046ab3728d3292f3cdc16303ed23b62a1cb4ed47cd161abf9a2`。
- **代码：** [RLinf/RUABench 固定快照](https://github.com/RLinf/RUABench/tree/4defb6d2d73bb902bf30eced3d0bfa5df0ecc8fc)，Apache-2.0；第三方内容另看其条款。
- **数据：** [RLinf/RUABench 固定快照](https://huggingface.co/datasets/RLinf/RUABench/tree/b11ad90726e4516c82d8a19a66727be421f7d787) 为公开、不门控；用匿名请求实取 [资产清单](https://huggingface.co/datasets/RLinf/RUABench/resolve/b11ad90726e4516c82d8a19a66727be421f7d787/asset/ASSET_VERSION.json)。其中 asset 子树清单列 9,343 文件和约 10.9 GB，不是整个仓库大小。文件树另有 data、data-light 和 ckpt；未批量下载。文档另列 [USD 资产](https://huggingface.co/datasets/RLinf/assets) 与 [冻结布局](https://huggingface.co/datasets/EDuoLong/RBench-Layouts)，按被测版本锁定依赖。
- **补充源码：** 固定提交 `506fcdd8f0bb1bc0c16f40fa22418201454d08b4`，核对 [worker 命令组装](https://github.com/RLinf/RUABench/blob/506fcdd8f0bb1bc0c16f40fa22418201454d08b4/ruabench/runner/evaluation/run/episode.py)与 [Anytime Score 积分](https://github.com/RLinf/RUABench/blob/506fcdd8f0bb1bc0c16f40fa22418201454d08b4/ruabench/runner/evaluation/metrics/anytime.py)，没有执行。
- **对应节点：** [RUABench](../../wiki/entities/paper-ruabench.md)。
