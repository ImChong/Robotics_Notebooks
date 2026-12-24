# ForceSteer: Force-Guided Noise and Compliance Steering for Real-World VLA Reinforcement Learning

- **类型：** paper / VLA / real-world RL / contact-rich manipulation
- **原文版本：** arXiv:2612.37085v1，2026-12-22，预印本
- **论文：** <https://arxiv.org/abs/2612.37085>
- **全文：** <https://arxiv.org/html/2612.37085v1>
- **PDF：** <https://arxiv.org/pdf/2612.37085v1>
- **作者：** Yuxuan Xiao, Changtong Chen, Yao Li, Shuai Shao, Weikai Shi, Zhimeng Zhao, Meng Wang, Ruoyu Pang, Jianmin Ji, Yanyong Zhang
- **机构：** 中国科学技术大学（University of Science and Technology of China，含苏州高等研究院）；南伊利诺伊大学爱德华兹维尔分校（Southern Illinois University Edwardsville）；Tianyi Transportation Technology Co., Ltd.（天一交通科技）
- **入库日期：** 2026-12-24
- **核对范围：** v1 HTML 全文 §§I–V、公式 1–5、图 1–4 及表 I–IV，参考文献；无单列附录。
- **通读：** 已完成
- **开源核查：** 原文与摘要页未列项目页、代码、模型或数据地址；以项目名和论文编号搜索，未验证官方实现。

## 原文要点及映射

### 1. 噪声引导网络（§III-B）

20 帧重力补偿 6D wrench 与视觉、本体状态编码后，因果 Transformer 按块生成完整噪声向量；冻结 VLA 将其映射为动作序列。SAC 的动作 critic 评估生成动作与阻尼，噪声 critic 蒸馏动作价值，允许学习在 latent noise 空间进行。

- 对 wiki 的映射：[ForceSteer](../../wiki/entities/paper-forcesteer.md)

### 2. 接触执行与人工接管（§III-C–E）

独立阻尼网络每控制步依最新 wrench 历史产生六轴对角虚拟阻尼；导纳模型输出修正末端姿态。奖惩包括成功稀疏奖、超过力/力矩阈值的平方惩罚、相邻 wrench 差分与末端 jerk。操作者接管时废弃旧动作块未执行尾部，结束后按新观测规划；自主与接管轨迹分 buffer，不需要从真人动作求逆噪声。

- 对 wiki 的映射：[ForceSteer](../../wiki/entities/paper-forcesteer.md)

### 3. 实验及边界（§IV）

Monte 双臂、每臂 7-DoF xArm、腕部 RGB-D、末端法兰 6 轴 F/T，另有头部相机；机器人运行 30 Hz。基座预测 32 步、32 维，执行块长 20；每项通常 30 次实机试验。ForceVLA 用于低接触装配，TA-VLA 用于持续施力插入；平均 SR 47.3→81.3%，低接触三任务 MaxF 25→11.2 N。MaxF 是每次试验峰值力模长、再对所有试验求均值；插入需要足够力，不能把所有 MaxF 越小越好。论文未提供独立可运行的训练代码、阈值/阻尼范围/模型配置全量复现材料。

- 对 wiki 的映射：[ForceSteer](../../wiki/entities/paper-forcesteer.md)
