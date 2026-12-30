# UniDex 官方项目页

- **标题：** UniDex: A Robot Foundation Suite for Universal Dexterous Hand Control from Egocentric Human Videos
- **类型：** site
- **原始链接：** <https://unidex-ai.github.io/>
- **论文：** <https://arxiv.org/abs/2603.22264>（CVPR 2026）
- **代码：** <https://github.com/unidex-ai/UniDex>
- **模型权重与标注：** <https://huggingface.co/UniDex-ai/UniDex>（公开，含 `3-epochs.ckpt`、`32-epochs.ckpt` 及 `dataset_annotations/H2o_annotation.tar.gz`、`hot3d_prompts.tar.gz`）
- **核查日期：** 2026-12-30
- **开放状态（步骤 2.5）：** **部分开源（代码与预训练权重/语言标注公开；全量 52K 预处理点云数据集需自行下载 4 个上游数据集并执行脚本，最高约 80 TB 磁盘）**。
  - 另查 `https://huggingface.co/api/datasets/UniDex-ai/UniDex` 返回 HTTP 401（无独立公开 HF 数据集仓）。
  - GitHub `unidex-ai/UniDex` 的 `train.py` 与 `finetune.py` 首行均标有 `# ! In development, not ready for use.`，且仓库未含独立 LICENSE 文件（GitHub API `license: null`，但 README 徽章标注 MIT）。

## 关联归档

- 论文摘录：[unidex_arxiv_2603_22264.md](../papers/unidex_arxiv_2603_22264.md)
- 仓库归档：[unidex.md](../repos/unidex.md)
- wiki 实体页：[paper-unidex.md](../../wiki/entities/paper-unidex.md)
