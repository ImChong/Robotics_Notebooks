# FA-RDP: A Frequency-Adaptive Reactive Diffusion Policy for Contact-Rich Manipulation｜论文原文核对

- **类型：** paper
- **arXiv 版本：** [2607.28596v1](https://arxiv.org/abs/2607.28596v1)
- **原文 PDF：** https://arxiv.org/pdf/2607.28596v1
- **通读：** 已完成
- **核对范围：** 正文 §I–VI、算法 1、表 I–III，PDF 无单列附录。
- **核对日期：** 2026-12-08。

## 评测与适用边界

表 I 真机箱体翻转、按钮、开关分别完成 14/20、18/20、17/20，合计 81.7%，固定频率 ImplicitRDP 为 51.7%。表 III 的高频蒸馏单独运行是 61.7%；RTX 5090 的小于 30 ms 表示高频推理延迟，不是系统端到端延迟。

**实现复核：** [公开 flow 分支固定版本](https://github.com/zhuolifeng/frequency_adaptive_policy/tree/d72be7d1c0e308e06d812c5e84bf7d9727623d3b)；包含工作区、训练启动脚本和基于 Zarr 示范的离线评估。README 指向的 ImplicitRDP 数据与检查点不等于论文 FA-RDP 全部实验产物。

本次仅核对一手论文或公开项目材料，未下载模型、执行仿真、训练或上机。

对应[知识页](../../wiki/entities/paper-fa-rdp.md)。
