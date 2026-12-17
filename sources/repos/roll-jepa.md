# Roll-JEPA: Temporally Factorized Latent Prediction for Robot Manipulation

- **作者／维护者：** teee000
- **原文：** https://github.com/teee000/Roll-JEPA
- **核对范围：** 作者项目 README、框架和评测表
- **通读：** 已完成

## 阅读记录

- 数据：[ModelScope](https://modelscope.cn/models/yangfan97/roll_jepa_libero/files)，README §Data preparation 记录参考渲染与捆绑依赖的版本不同。
- 许可：已核对的源码快照未见 LICENSE。
- 方法：共享预测器分段推进潜变量；终点特征及动作头监督。
- 结果：最佳检查点在 40 个联合训练任务通过 1934/2000 次 LIBERO 仿真，长任务子集 92%；单 RTX 5090 约两小时、推理 19.88M 参数均为作者报告。
- 适用边界：未证明跨任务零样本及真机泛化；多个检查点在同一基准对比，独立复查应另留任务与初始化。

[独立详情](../../wiki/entities/project-roll-jepa.md)
