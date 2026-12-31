# Humaniom-WBC: A Unified System for High-Fidelity Humanoid Whole-Body Data Collection

- **URL：** <https://logosintelligence.ai/research/humaniom-wbc/zh/> · <https://logosintelligence.ai/research/humaniom-wbc/>
- **类型：** Logos Intelligence Lab 2026 官方技术博客
- **作者：** Chun Gu、Nan Song、Juntong Zhang、Jingyu Li、Xiaofei Wei、Li Zhang
- **代码：** <https://github.com/LogosIntelligenceLab/Humaniom-WBC> · <https://github.com/LogosIntelligenceLab/Sim2real-Workbench>
- **权重：** <https://huggingface.co/SuLvXiangXin/Humaniom-WBC-G1-v1.0>
- **核对范围：** 2026-12-31 下载并通读中英文正文（中文 178 行、英文 177 行提取内容），4种控制模式、定性实机案例、SMR 重定向、风格规划、控制器训练、两张 9 控制器对照表与评分口径、采集导出、自治任务、BibTeX；未逐段播放影片，无独立真机复测。Humaniom-WBC 论文标注即将发布；SMR 为独立论文，不混为本博客。
- **通读：** 已完成

## 可核实内容

- 四种参考来源（全身跟随、风格行走、混合、上层策略）使用同一 WBC 动作契约；以 WBC 收到的全身参考作为训练标签，同步相机与实测状态，允许模式切换和人工接管。
- SMR 将人映射至公共 SMPL 模板，仿真物理专家轨迹监督因果 Transformer。对比表 SMR 全局27mm vs GMR77/NMR163，骨盆末帧19 vs75/387mm；关节超限0.01% vs 0.00%，并非每项第一，NMR 使用完整序列。风格规划从2秒参考编码，条件流匹配 Transformer 自回归生成。
- 控制器超过1,000h公开人类动作，经统一模板与重定向；共享可微世界模型、短预测反传、镜像 rollout 及一致性；4×L40S约1h达到最终跟踪回报99%+，不是全库完成率或训练结束时刻。
- Sim2Real MotionDecode 228段四组等权，作者本地评估七指标最优；位置36.27mm、朝向0.1242rad，手腕16.88mm/0.0504rad（仅移动/操作组），全局根终点0.347m（仅移动），回报1.8269、进度99.00%。128默认集位置23.36mm，回报1.9219、进度100%；PartyMimic 默认回报1.9223与朝向0.0700优于本方法。HF 卡另披露228段完整完成220，默认128/128，区别完成率与平均进度。

对应：[Humaniom-WBC](../../wiki/entities/humaniom-wbc.md)；[上层模型](openhumaniom.md)。
