# Beyond Pose Control: Anatomically Consistent Ultrasound Video Generation

- **类型：** arXiv 预印本
- **原文：** [arXiv:2611.34622v1](https://arxiv.org/abs/2611.34622v1) · [PDF](https://arxiv.org/pdf/2611.34622v1) · [HTML](https://arxiv.org/html/2611.34622v1)
- **项目主页：** [Beyond Pose Control](https://karolinezhy.github.io/BeyondPoseControl/) · [项目页核查](../sites/beyond-pose-control.md)
- **作者：** Yue Zhou、Fangxu Han、Tony Danjun Wang、Nassir Navab、Yuan Bi
- **机构：** 慕尼黑工业大学（Technical University of Munich）
- **提交日期：** 2026-11-25（v1）
- **核对范围：** v1 PDF 全文 10 页，正文第 1–5 节，算法 1、图 1–5、表 1–3；以项目页补查评测展示和发布状态。
- **通读：** 已完成

## 阅读摘记

1. §3.2：同一解剖坐标系中维护两类体积。低秩群体先验为未覆盖平面提供布局线索，潜体素记忆则按位姿累加已生成的切片特征。两者不是同一个状态。
2. §3.3–3.4：输入级通道拼接密集姿态和带遮罩的记忆；早期 Transformer 块分层接收粗先验残差。训练使用真实历史构造记忆，且先验排除该样本受试者；标准推理写回的是生成块。
3. §4：甲状腺、肾脏、腰椎以受试者划分训练和测试。表 2 将同一模型回访自己的历史与回访真实参考分开打分；重复同一错误不是准确重建。
4. §4.4–5：换采样种子可从同一首帧生成不同结构，证据限于生成表现；没有验证机器人闭环规划或真实解剖的诊断可靠性。

对应知识页：[解剖一致超声视频生成](../../wiki/entities/paper-beyond-pose-control-ultrasound.md)。
