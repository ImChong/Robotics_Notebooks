# ManiCycle 官方代码

- **类型：** repo
- **链接：** [ManiCycle/manicycle](https://github.com/ManiCycle/manicycle)
- **项目页：** [ManiCycle](https://manicycle.github.io/)
- **论文：** [arXiv:2612.30834v1](https://arxiv.org/abs/2612.30834v1)
- **许可：** Apache-2.0；依赖、未提供的模型权重和工作站标定并不由此获得。
- **核对范围：** README、LICENSE、pyproject、simulation 和 hardware 文档，及 collect_demos、train_act、evaluate_act、run_wsp、libero_env、ACT 动作游标、数据、WSP 编辑、成对评测、参考 cycle、双臂和 SO-101 部署入口。静态核对，未做训练或实际控制。
- **通读：** 已完成

模拟流程先用 verified demo 训练，闭环评测可保存特征与动作时序；WSP 根据失败与成功保护轨迹拟合输出头编辑，检查重放后仍须在相同起点进行独立闭环成对比较。仓库的参考诊断接口要求调用方提供首次偏离、是否存在反复动作误差等证据，不代表自动识别一切故障。

- **对 wiki 的映射：** [ManiCycle](../../wiki/entities/paper-manicycle.md)
