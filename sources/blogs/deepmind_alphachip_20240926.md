# How AlphaChip transformed computer chip design

- **类型：** 作者原始资料
- **链接：** <https://deepmind.google/blog/how-alphachip-transformed-computer-chip-design/>
- **发布：** 2024-09-26，Anna Goldie、Azalia Mirhoseini，Google DeepMind
- **核验日期：** 2026-12-25
- **通读：** 已完成
- **核对范围：** 官方博客全正文各节、两幅 TPU 统计原图、Ariane 动画说明、原论文及代码/权重链接；图表从官方图片直接阅读，不以二手转载替代。

## 关键事实与边界

- AlphaChip 属于芯片 floorplan / macro placement 阶段，不生成 RTL，不独自完成芯片设计与签核。
- 2020预印、2021 Nature、2024命名并公开20个 TPU blocks 预训练 checkpoint。博客以往布局经验来自网络、控制器、数据缓冲等历史模块。
- 官方图1：TPU v5e 10、v5p 15、Trillium 25 个由 AlphaChip 安排的 block；第二图显示相对人类物理设计团队布局平均线长降低3.2%、4.5%、6.2%。这不是整颗芯片的 block 总数或整机吞吐增益。
- 博客还报告 Google Axion、MediaTek 等使用或扩展；作者主张、未获取独立客户 PPA 验收日志。官方描述数小时 vs 人工周/月是布局工程流程，不是所有芯片生产步骤耗时。
- 开源代码为 google-research/circuit_training；生产网表、商用 EDA、实际签核工具和专有数据不能视作全部开源。

## 知识节点

- [对应独立详情](../../wiki/entities/paper-alphachip.md)
