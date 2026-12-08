# AIGeeksGroup/ReMoMask 官方实现

- **代码：** [固定提交 a4745ea](https://github.com/AIGeeksGroup/ReMoMask/tree/a4745ea61da1f990ad3206105390f3850439bfec) · [项目页](https://aigeeksgroup.github.io/ReMoMask/)。
- **论文：** [原文归档](../papers/remomask_arxiv_2508_02605.md)。
- **权重与数据库：** [官方 HF 固定版本 e4b8dd8](https://huggingface.co/AIGeeksGroup/ReMoMask/tree/e4b8dd8479e70cbe16015024e0ccbe55d923a7ab)，公开元数据未要求申请。实际列有 HumanML3D 的三阶段权重、检索权重、索引数组及归一化统计；没有把 KIT-ML 评测模型视作生成权重。未下载或执行权重。
- **核对日期及范围：** 2026-12-08 读 README、`config.py`、`build_rag_database.py`、`demo.py`、`models/rag/t2m_retriever.py` 及 Transformer、RVQ 模块入口；静态定位代码和发布目录，非实跑。
- **路径不一致：** 固定代码默认从 `Part_TMR/checkpoints/exp1/HumanML3D/.hydra/config.yaml` 读配置，而 HF 列出的对应目录为 `exp_for_mtrans`、`exp_pretrain`；不能把 README 命令视为开箱即跑。配置内的检查点路径也应按实际文件布局确认。
- **许可：** README 对代码声明 CC BY-NC-SA 4.0。依赖、动作数据与人体模型的许可独立。
