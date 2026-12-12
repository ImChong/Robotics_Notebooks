# DexWeave 官方仓库

- **代码：** <https://github.com/WU-CVGL/DexWeave>
- **项目页：** <https://dexweave.github.io/>
- **论文：** <https://arxiv.org/abs/2609.34724>
- **数据：** <https://huggingface.co/datasets/naichuan04/DexWeave>
- **核查日期：** 2026-12-12
- **固定源码：** [0ff19e4](https://github.com/WU-CVGL/DexWeave/tree/0ff19e4c89582f9109642631f695c5a7cc58ad6c)，覆盖 [重定向指南](https://github.com/WU-CVGL/DexWeave/blob/0ff19e4c89582f9109642631f695c5a7cc58ad6c/retarget/README.md) 与 [main_pipeline.py](https://github.com/WU-CVGL/DexWeave/blob/0ff19e4c89582f9109642631f695c5a7cc58ad6c/retarget/scripts/main_pipeline.py) 的入口、数据集分支、初始化写档和 refine 调用。
- **开放范围：** 2026-12-03 发布独立重定向；已核对的公开路径涵盖 HUMOTO、GRAB、OMOMO 与 LAFAN1。旧快照只有数据评估与可视化；现在不能再把它说成只有两种工具。README 仍将完整源码列为待发布，未验证训练或部署。未执行任何上游脚本。
- **数据边界：** HUMOTO 735 条、GRAB 1,335 条，共 2,070 条、50 Hz；是重定向参考，非策略运行轨迹，也未定义训练/验证/测试划分。数据不包含物体网格；可视化和评估须按 README 另行获取。
- **许可：** 固定快照根 LICENSE 为 MIT，数据、物体网格和第三方机器人模型受各自条款约束。
- **相关归档：** [项目页](../sites/dexweave.md) · [论文](../papers/dexweave_arxiv_2609_34724.md)
- **知识节点：** [DexWeave](../../wiki/entities/paper-dexweave-humanoid-loco-manipulation.md)
