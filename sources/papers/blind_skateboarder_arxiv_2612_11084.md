# The Blind Skateboarder（arXiv:2612.11084v1）

- **标题：** The Blind Skateboarder: Unlocking Dexterous Robotic Skateboarding via Interactive Perception
- **作者：** Aditya Bhatt、Ansh Prakash、João Carvalho、Puze Liu、Jan Peters
- **机构：** 德国人工智能研究中心（DFKI）、达姆施塔特工业大学（TU Darmstadt）、同济大学（Tongji University）
- **arXiv：** <https://arxiv.org/abs/2612.11084>
- **PDF：** <https://arxiv.org/pdf/2612.11084v1>
- **HTML：** <https://arxiv.org/html/2612.11084v1>
- **项目页：** <https://aditya.bhatts.org/TheBlindSkateboarder/>
- **发表：** 2026-12-07 v1；arXiv 注明 CoRL 2026 Contact-Rich Loco-Manipulation workshop 接收
- **核对范围：** v1 HTML 全文 §I–IV（方法、实验、结论）、图 2–4 的图注、参考文献；无附录；项目页与 DFKI 12-21 发布全文另见下方归档。
- **通读：** 已完成
- **入库日期：** 2026-12-22

## 核心摘录（事实归纳，非原文复制）

- §I–II：八种技能各自训练 PPO；手工参考动作和五步本体历史共同约束策略。初始与最终 idle、逐步扩大随机 reset 分布，使动作策略先寻找适合该动作的足位再执行；训练特权 critic 可读滑板状态，部署 actor 不读。
- §II：关节位置、速度、惯性量、历史动作和参考轨迹进入 actor；50 Hz 输出目标关节位置。独立监督位姿 probe 仅做诊断，估计不反馈给论文中的策略。随机化电机增益、物体动力学、摩擦、传感偏差。
- §III：Isaac Lab 训练，MuJoCo 零额外微调评估；各 100 次随机起始，登板 75、manual 89、ollie 91、pop shove-it 73 次成功。终止涉及非预期触地和骨盆姿态、高度；真机八种技能均有演示，但完整定量评估尚未公布。
- 图 2：73 次成功的 pop shove-it 中，位姿 probe 的平均位置误差由约 11 cm 降到不足 2 cm；腾空时误差增加。仅成功组统计，不能外推全试验。
- 图 3：训练板加长 1 m，pop shove-it 策略在 6 s 准备窗口内约 3.3 s 找到尾部；不是后续项目页的 4.29 m Walk the Dog 实验。
- 真机 manual 单次 184 s，21 s 处发生一次短暂前轮触地。论文结束强调真机量化、序列评估尚待完成。

## 关联归档

- [官方项目与浏览器实现](../sites/blind-skateboarder-project.md)
- [前作 Blind Dexterity](blind_dexterity_arxiv_2608_29487.md)
- [The Blind Skateboarder wiki](../../wiki/entities/paper-blind-skateboarder.md)
