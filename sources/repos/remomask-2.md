# ReMoMask-2 官方实现

- **源码：** [固定版本 48abb7a](https://github.com/AIGeeksGroup/ReMoMask-2/tree/48abb7a65ee6e53296d788329e49374327e423f3) · [论文](../papers/remomask_2_arxiv_2609_08365.md) · [项目主页](https://aigeeksgroup.github.io/ReMoMask-2/)。
- **权重：** [作者 HF 固定版本 cee377d](https://huggingface.co/AIGeeksGroup/ReMoMask-2/tree/cee377d8361177f0eba1aff57161a20e01ca742e)，HF 元数据为公开、无需申请。对照 README，单一版本包含演示所需的 11 个预训练资产：HumanML3D 掩码模型、RVQ 模型、投影器、选项、统计量与四个检索库文件。CLIP、数据集及评估资产依 README 另取；未核实该版本发布 KIT-ML 或 SnapMoGen 生成权重。
- **入口与核对范围（2026-12-08）：** 静态审阅 `demo.py`、`models/rag/ze_retriever.py`、`build_rag_database_ze.py`、`train_query_projector.py` 和 README 资产表，复现分为建库、蒸馏查询投影器、训练或调用掩码模型。未加载权重或执行 GPU 推理。
- **许可：** [上游通知](https://github.com/AIGeeksGroup/ReMoMask-2/blob/48abb7a65ee6e53296d788329e49374327e423f3/THIRD_PARTY_NOTICES.md)声明项目源码 CC BY-NC-SA 4.0；QuaterNet 派生部分另有 CC BY-NC 4.0。检查点与数据按其上游条款核对，不标为可商用。
