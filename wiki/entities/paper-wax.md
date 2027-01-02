---
type: entity
project_id: wax
arxiv: "2612.06185"
status: complete
updated: 2027-01-02
tags: [paper, wam, world-model, cross-embodiment, manipulation, fudan, sjtu, hust, horizon]
project: https://sunzhihao18.github.io/WAX/
summary: "WAX 让人手与不同机器人先学相机系下可比较的末端运动，再为各机器人补上关节、夹爪或手指控制。"
original:
  - ../../sources/papers/wax-arxiv-2612-06185.md
sources:
  - ../../sources/papers/wax-arxiv-2612-06185.md
  - ../../sources/sites/wax.md
related:
  - ../methods/vla.md
  - ../methods/generative-world-models.md
authors:
  - "Zhihao Sun"
  - "Xinjiang Wang"
  - "Yujian Hu"
  - "Liu Liu"
  - "Yuhan Guo"
  - "Haoyi Jiang"
  - "Xia Chen"
  - "Taojun Ding"
  - "Zhizhong Su"
  - "Yu-Gang Jiang"
  - "Zuxuan Wu"
---

# WAX：跨本体机器人学习的世界–动作表征 | WAX: Grounding World-Action Representation for Cross-Embodiment Robot Learning

> 署名核对（2027-01-02）：[arXiv:2612.06185v1 作者元数据](https://arxiv.org/abs/2612.06185v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义
WAX 让人手与不同机器人先学相机系下可比较的末端运动，再为各机器人补上关节、夹爪或手指控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World Action Model | 联合预测未来视觉状态与控制动作 |
| EEF | End Effector | 任务空间中描述的末端执行器 |
| VAE | Variational Autoencoder | 压缩连续观察得到视频潜变量 |

## 为什么重要

相同的物体操作可能由不同关节组合完成。将关节向量补到等长并不会让它们有一样的物理意义，统一末端位姿也不足以表述手指协调。WAX 将两类监督分阶段加入。

| 项目 | 信息 |
|---|---|
| 机构 | 复旦大学可信具身智能研究院、上海交通大学、华中科技大学、地平线 |
| 论文 | arXiv:2612.06185v1，2026-12-03 |

## 核心机制

冻结因果视频编码器汇集多帧历史，首尾潜变量保留较细粒度，中间按时间偏移做多尺度压缩。视频支路不读取待生成动作；动作支路可以读取预测未来特征。先预训视频分支，再用人类和机器人数据联合学习当前相机系下的末端位姿；适配时保留 EEF 监督并加入本体专有编码器与输出头，主设定执行关节空间控制。

```mermaid
flowchart LR
  H["历史帧与当前视觉"] --> C["多尺度上下文压缩"]
  C --> V["视频分支预测未来隐特征"]
  E["人类和机器人共享末端运动"] --> A["共享动作分支"]
  V -->|单向可见| A
  J["目标本体关节与手指监督"] --> A
  A --> O["输出本体专用动作"]
```

## 源码运行时序图

**不适用**：查阅时未核实作者已发布可运行源码或模型权重；上图为论文机制。

## 工程实践

- 混合数据前对齐相机坐标、左右末端语义与参考点。
- 用目标本体自己的关节或手指标签训练输入／输出头；不能把适配后表现当作零样本执行。

## 评测与对比

- 作者使用约 10,000 小时人类数据和 250 小时机器人数据；RoboDojo 适配后成功率 22.06%、综合分 28.22，两者不是同一指标。
- HandsOn Core-50 平均成功率为 40.56%，OpenWAM 为 29.06%；Mind2Act 仅报告 Clean，不代表完整官方协议。
- DexJoCo rand-obj 的 2,000 小时人类子集消融中，先共享 EEF、后加目标关节监督得 68.5%；两阶段都混用动作表示的 A3/A4 得 64.8%/64.5%。

## 结论

跨本体共享的是末端运动语义，不是所有关节控制。

- 先验证几何语义可比，再决定哪些控制量专有。
- 分开消融历史压缩、未来特征读取和动作表示。
- 写明目标本体适配及实测协议。

## 局限与风险

基准成绩来自适配模型，不是未见机器人零样本部署。正文将更大范围真机场景与完整 Mind2Act 协议留至后续；附录 D 的未来预测示例出自训练片段。

## 关联页面

- [视觉语言动作模型](../methods/vla.md)
- [生成式世界模型](../methods/generative-world-models.md)

## 参考来源

- [论文原文归档](../../sources/papers/wax-arxiv-2612-06185.md)
- [作者项目归档](../../sources/sites/wax.md)

## 推荐继续阅读

- [WAX 附录](https://arxiv.org/html/2612.06185v1#A1)：核对任务空间与本体控制约定。
