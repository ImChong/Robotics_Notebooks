---
type: entity
tags: ['paper', 'world-model', 'wam', 'distillation', 'manipulation']
status: complete
updated: 2027-01-02
arxiv: "2609.15570"
code: https://github.com/LoveJu1y/DIDO-WAM
related:
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ./paper-wm-loco.md
  - ../overview/vla-deploy-12-papers-technology-map.md
original: ../../sources/papers/dido-wam_arxiv_2609_15570.md
sources:
  - ../../sources/papers/dido-wam_arxiv_2609_15570.md
  - ../../sources/repos/dido_wam.md
  - ../../sources/sites/dido-wam.md
  - ../../sources/blogs/wechat_embodied_station_12_papers_vla_deploy_2026-09-16.md
summary: "DIDO（arXiv:2609.15570）：把多步 WAM 去噪蒸馏为一步，用交互实体 bbox token + DINOv3 对齐，避免背景保留、接触动态丢失。"
authors:
  - "Jing Lyu"
  - "Shuanghao Bai"
  - "Runze Xiao"
  - "Zhenyu Liao"
  - "Wenxing Tan"
  - "Zihan Tang"
  - "Ruochuan Shi"
  - "Cheng Peng"
  - "Yuheng Ji"
  - "Yihao Wang"
  - "Badong Chen"
  - "Pengwei Wang"
  - "Zhongyuan Wang"
  - "Xiaoguang Zhao"
---

# DIDO（arXiv:2609.15570）

**DIDO**（*DIDO: Distilling Interaction-Centric Dynamics into One-Step Denoising for World Action Models*，[arXiv:2609.15570](https://arxiv.org/abs/2609.15570)，[项目页](https://loveju1y.github.io/DIDO/)，[代码](https://github.com/LoveJu1y/DIDO-WAM)）来自 [具身智能小站 12 篇盘点](../../sources/blogs/wechat_embodied_station_12_papers_vla_deploy_2026-09-16.md)。

> 署名核对（2027-01-02）：[arXiv:2609.15570v4 作者元数据](https://arxiv.org/abs/2609.15570v4)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

**把多步 WAM 去噪蒸馏为一步，用交互实体 bbox token + DINOv3 对齐，避免背景保留、接触动态丢失。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DIDO | Distilling Interaction-Centric Dynamics into One-Step | 本文一步蒸馏 WAM |
| WAM | World Action Model | 世界预测与动作联合建模 |
| DiT | Diffusion Transformer | 扩散 Transformer 骨干 |
| LIBERO | Lifelong Robot Learning Benchmark | 操作基准套件 |

## 为什么重要

- WAM 迭代去噪侵蚀闭环频率；简单截断易保留场景结构、丢掉夹爪—物体交互动态。
- 开源结论：**已开源**（步骤 2.5，2026-09-16）。
- 与 [12 篇技术地图](../overview/vla-deploy-12-papers-technology-map.md) 中同类工作可横向对照。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2609.15570](https://arxiv.org/abs/2609.15570) |
| **开源** | **已开源** |
| **要点** | 分布匹配外，对夹爪/目标物/交互区域做 bbox 推理 token；DINOv3 特征对齐目标物表征。 |
| **文内指标** | LIBERO 99.0%、LIBERO-Plus 76.3%、RoboTwin Clean／Rand. 宏均值 91.9%（作者报告）；含真机长程与泛化实验。 |


## 源码运行时序图

固定公开提交 [`b0096c97`](https://github.com/LoveJu1y/DIDO-WAM/blob/b0096c97d2e0d287cc249f223c074ef58d942ad3/policy/experiments/libero/eval_libero_action_worker.py)。核对 policy 下的 server–worker LIBERO 评测路线，和根 scripts/eval_libero.sh 默认一个本地试次的路线不同；worker 明确不支持同时可视化未来视频。

```mermaid
sequenceDiagram
  participant H as LIBERO action worker
  participant P as DIDOProcessor
  participant R as RemoteActionModel
  participant M as 动作服务器
  H->>M: ping
  H->>P: 从数据集统计初始化归一化
  loop 评测请求动作块
    H->>P: 打包图像与状态
    H->>R: infer_action
    R->>M: 发送动作推理请求
    M-->>R: 返回动作张量
    R-->>H: 返回动作预测
    H->>P: 动作反归一化
    H->>H: 修正夹爪约定，交给模拟执行
  end
```

## 实验与评测

v4 表 3 的 full DIDO 在 LIBERO／LIBERO-Plus 为 99.0%／76.3%，而直接截断为一步是 96.5%／66.8%；108 ms 对 Fast-WAM-IDM 871 ms 为同表端到端推理对照。表 1 的 RoboTwin clean/randomization 分别 91.7%／92.0%，平均 91.9%。

- LIBERO 99.0%、LIBERO-Plus 76.3%、RoboTwin Clean／Rand. 宏均值 91.9%（作者报告）；含真机长程与泛化实验。
- **读法：** 92.0% 只对应随机化划分，不是两个划分的宏均值。

## 与其他工作对比

- 横向索引见 [12 篇技术地图](../overview/vla-deploy-12-papers-technology-map.md)。

## 结论

**DIDO 证明一步 WAM 可行前提是蒸馏目标盯住交互实体，而非只对齐全局像素分布。**

1. 开源边界：**已开源** — 以项目页实际链接为准（入库日 2026-09-16）。
2. 核心机制：分布匹配外，对夹爪/目标物/交互区域做 bbox 推理 token；DINOv3 特征对齐目标物表征。…
3. 部署前核对任务协议与硬件条件，勿直接横比公众号摘录数字。

## 工程实践

保留机器人域四步教师、一步蒸馏及联合优化三阶段的顺序；若对比动作读出质量，固定数据与模型，分别比较同 teacher 的逐步特征读出、直接截断和蒸馏版。

## 局限与风险

夹爪和物体边界框只能提供粗粒度交互监督，在严重遮挡或形变接触时会失真。附录 C.4 的真机结果按最远完成阶段给分，不是二元成功率。

## 关联页面

- [world-action-models](../concepts/world-action-models.md)
- [generative-world-models](../methods/generative-world-models.md)
- [manipulation](../tasks/manipulation.md)
- [paper-wm-loco](./paper-wm-loco.md)

## 参考来源

- [dido-wam_arxiv_2609_15570.md](../../sources/papers/dido-wam_arxiv_2609_15570.md)
- [wechat_embodied_station_12_papers_vla_deploy_2026-09-16.md](../../sources/blogs/wechat_embodied_station_12_papers_vla_deploy_2026-09-16.md)
- [arXiv:2609.15570](https://arxiv.org/abs/2609.15570)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2609.15570)
- [项目页](https://loveju1y.github.io/DIDO/)
- [https://github.com/LoveJu1y/DIDO-WAM](https://github.com/LoveJu1y/DIDO-WAM)

