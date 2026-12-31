# WISP：ARM Lab 官方项目主页

- **URL：** <https://um-arm-lab.github.io/wisp/>
- **类型：** 论文正式项目页（作者团队）
- **论文：** <https://arxiv.org/abs/2612.29333v1>
- **项目版 PDF：** <https://um-arm-lab.github.io/wisp/WISP.pdf?v=121971e>
- **核验日期：** 2026-12-31
- **代码：** Coming soon，页面没有可下载代码或网络权重。
- **核对范围：** 页面公开文字全部、作者、接口 prompt 摘要、实验和扰动表、局限、引用、六项硬件演示及仿真演示入口；未逐段播放全部视频、未获得实际网络权重或执行 harness。与 arXiv 及官网项目版 PDF 对照，项目版附录表 III 新增网络宽度与参数量。
- **通读：** 已完成

## 补充核对

- 真实四指 Allegro V5（16 DoF），本地小网络使用关节测量及指尖触觉，20 Hz（50 ms）更新；相机供试验之间视觉语言模型分析，不进入当前实时策略。
- 网球案例的公开任务描述：完整保持 20 秒且净顺时针至少一圈；实验预算 20 次，实际使用 4 次。操作者重置手、放球、启动试验、掉球时终止，故不属于完全无人值守。仿真网球阈值半圈，不能把两种成功率直接等同。
- 接口示例：权重通过 `handnet.save_network` 保存；`run_trial()` 发起试验；`view_trial()` 回看；这些是公开 prompt 描述，不是可访问源码。输出前 16 维为角度目标增量，限幅后除以 24，其他通道写入有界内部记忆，除以 8。连续角度增量换算为每秒约 47.75°，与文档限速吻合。
- 代码、模型权重、完整 trace 仍待公开；表 III 是结构和参数统计，不是完整参数矩阵。没有独立真机或源码实测。

关联：[论文归档](../papers/paper-wisp-weight-space-programming.md) · [WISP 知识节点](../../wiki/entities/paper-wisp-weight-space-programming.md)。
