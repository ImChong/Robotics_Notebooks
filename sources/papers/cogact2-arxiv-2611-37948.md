# CogACT2 论文一手来源归档

- **英文标题：** CogACT2: Pretraining Simple Vision-Language-Action Models for Strong and Generalizable Robotic Manipulation
- **中文标题：** CogACT2：以简单视觉语言动作模型预训练实现稳健、可泛化的机器人操作
- **作者：** Yaobo Liang、Lin Luo、Chengtang Yao 等；论文列出全部作者
- **机构：** 微软亚洲研究院、北京大学、清华大学、宁波东方理工大学
- **原文：** https://arxiv.org/abs/2611.37948v1
- **全文 HTML：** https://arxiv.org/html/2611.37948v1
- **PDF：** https://arxiv.org/pdf/2611.37948v1
- **项目页：** https://microsoft.github.io/CogACT2/
- **代码：** https://github.com/microsoft/cogact2
- **版本与日期：** 2026-11-27，v1
- **核对范围：** 论文 HTML 正文 §§1–7、表图与附录 A–C（ImageAct 合成、RoboTwin-Instr 和各仿真协议及详细结果）。
- **通读：** 已完成

## 核对要点

- 把多本体运动统一到参考相机坐标，动作和状态均配可用维掩码；混用坐标的对照在 RoboTwin clean-to-random、RoboTwin-Instr、RoboDojo 上均下降。
- 三类预训练样本（机器人、ImageAct、人手）采样比 15:3:1。ImageAct 随训练采样产生几何轨迹，不是物理交互数据；目标盒作为训练辅助信号而不进入推理输出。
- 2.4B 参数与 93 ms（RTX 5090、十步流匹配及优化）建立模型量级与推理基线。仿真与三套真机实验均有目标域微调；动作块计算时长不含完整执行链。
- 表 4 的 74.0% 是 clean-only 到 randomized；95.3% 是混合微调后两测试设置平均，不能直接解释为同协议提升。

## 对 wiki 的映射

- [CogACT2 详情](../../wiki/entities/paper-cogact2.md)
- [项目页核查](../sites/cogact2.md) · [源码核查](../repos/microsoft-cogact2.md)
