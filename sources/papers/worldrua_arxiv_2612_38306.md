# WorldRUA: Zero-Shot Robot-Use Agents with a Built-in World Model

- **论文：** <https://arxiv.org/abs/2612.38306>
- **全文：** <https://arxiv.org/pdf/2612.38306v1>（v1，2026-12-23，18 页）
- **作者：** Guangyang Wu、Zhibin Qin、Wenting Luan、Xiufeng Song、Wenzhen Li、Xinchao Wang、Yongbin Zheng、Xiaohong Liu
- **机构：** 上海交通大学、新加坡国立大学、国防科技大学、上海创智学院
- **项目页：** <https://wuro-ai.github.io/WorldRUA/>
- **代码：** <https://github.com/WURO-AI/WorldRUA>
- **核对范围：** 通读 PDF §1–6、附录 A–F、图 1–7、表 1–12、公式（1）–（3）及参考文献；核对官方项目页和公开代码（见仓库归档）。未独立运行仿真或真机。
- **通读：** 已完成

## 原文要点与证据边界

- §3 的世界模型是以实体点云、位姿和误差边界构建的几何模型，不是生成视频或学习隐空间动力学的 WAM；同一个程序在模型中预演，再按可行范围执行。按任务间隙分配感知精度。
- 公式（1）–（3）：非预期接触实体的间隙 h 与不确定性裕度 ρ 对照；ρ=k(σ_j+σ_r+σ_held)，k=2。非负但小于裕度属于不确定，需从更近的相机视角刷新。接触后的估计位姿与误差界不能代替实物验证。附录 A 表5：手臂误差 0.1mm、夹爪闭合后增加 4mm、松开后增加 3mm；这些是作者经验设定。
- §4.1：RoboTwin 50 任务各 5 固定种子 clean/random，共 500 次；LIBERO-PRO LIBERO-10 位置交换 10×50，共 500 次。超时失败计入均值。附录 F：任务时钟排除仿真器额外开销，LIBERO-PRO 每环境步 40ms 仿真控制，计入等待与稳定，不是实机指令频率。
- 表2 同 Opus 5.5，ORA 85.0%、12.7 分钟，WorldRUA 90.6%、8.0 分钟；DeepSeek v4.1-Flash 对照 73.4%、16.7 分钟及 77.0%、9.5 分钟。表1 LIBERO-PRO 同 Opus 5.5 80.6%→82.0%，DeepSeek 66.4%→71.4%；Fig.3 DeepSeek 环境步 2533→1061，时间 19.2→12.9 分钟。
- 表3、附录 F：ARX X5 双臂、顶置 D435 和双腕 D405。三任务各四次、每任务四阶段；WorldRUA 完整 8/12、ORA 5/12、OpenRUA 3/12。失败后会复位再评估后续阶段，阶段成功分别 43/48、32/48、27/48，不可和完整成功混用；模型版本不完全相同。
- §5、附录 C/E：RoboTwin 500 次 3892 个程序，26000 个预演步骤中 95.3% feasible、3.5% infeasible、1.2% undecided；4672 次观察中 844 次移动腕相机。去掉世界模型后 DeepSeek 环境步 1061→2495，SR 71.4%→65.2%；去掉主动感知 SR 69.4% 且步数 915，少走不等于更可靠。
- §5.3 与附录 B/F：单工作区连续20任务，后10项平均 8.3min（无记忆）→6.5min（保留测得关节范围）→4.8min（完整场景记忆）；不是对新场景速度保证。记忆实体经头部相机验证后复用。
- 附录 D 同 Opus 5.5 额外基线 OpenRUA 74.0%（RoboTwin）/63.6%（LIBERO-PRO），不要与主表同模型 ORA 85.0%/80.6%混用。CaP-X/VoxPoser/TiPToP 也在相同任务协议下比较。

## 对 wiki 的映射

- [WorldRUA](../../wiki/entities/paper-worldrua.md)：任务相关几何误差模型、预演、主动观察、持久场景记忆及运行边界。
