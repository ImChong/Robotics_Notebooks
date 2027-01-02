---
type: entity
project_id: flowbench
tags:
  - paper
  - benchmark
  - evaluation
status: complete
updated: 2027-01-02
arxiv: "2611.03937"
code: https://github.com/liuyifan22/FlowBench
related:
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-04-57-papers-technology-map.md
  - ../overview/hub-embodied-eval-benchmark.md
  - ../overview/embodied-station-2026-11-05-43-papers-technology-map.md
original:
  - ../../sources/papers/flowbench_arxiv_2611_03937.md
sources:
  - ../../sources/papers/flowbench_arxiv_2611_03937.md
  - ../../sources/repos/flowbench.md
  - ../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md
  - ../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md
summary: "FlowBench（arXiv:2611.03937）：围绕假设动作后的场景变化构建反事实空间推理评测，连接室内场景与桌面操作；同时训练视觉语言模型和光流预测模型，考察仿真到真实迁移。"
authors:
  - "Yifan Liu"
  - "Baihan Zhang"
  - "Khai Loong Aw"
  - "Klemen Kotar"
  - "Daniel L. K. Yamins"
institutions: [stanford]
---

# FlowBench（arXiv:2611.03937）

**FlowBench**（*FlowBench: Counterfactual Imagination Training for Spatial Intelligence*，[arXiv:2611.03937](https://arxiv.org/abs/2611.03937)，[代码](https://github.com/liuyifan22/FlowBench)）来自 [具身智能小站 2026-11-04 盘点](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)，属「评测、数据与基准」组。

> 署名核对（2027-01-02）：[arXiv:2611.03937v1 作者元数据](https://arxiv.org/abs/2611.03937v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2611.03937v1) 中明确匹配的已注册机构：Stanford University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

**围绕假设动作后的场景变化构建反事实空间推理评测，连接室内场景与桌面操作；同时训练视觉语言模型和光流预测模型，考察仿真到真实迁移。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| FlowBench | FlowBench: Counterfactual Imagination Training for Spatial Intelligence | 本文方法 / 基准的简称 |

## 为什么重要

- 预测物体移动后，空间关系会怎样。
- 开源结论：**已开源**（步骤 2.5，2026-11-04）。仓库可达（git ls-remote）。
- 同期同组工作见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2611.03937](https://arxiv.org/abs/2611.03937) |
| **开源** | **已开源** |
| **要点** | 围绕假设动作后的场景变化构建反事实空间推理评测，连接室内场景与桌面操作；同时训练视觉语言模型和光流预测模型，考察仿真到真实迁移。 |
| **文内指标** | 公众号未给具体数字，本页不引用。 |

## 源码运行时序图

以下为按仓库入口（`liuyifan22/FlowBench`）推断的通用运行链路；入库日仅核实仓库可达，未逐文件阅读，具体脚本名以 README 为准。

```mermaid
sequenceDiagram
  participant U as 用户
  participant R as liuyifan22/FlowBench
  participant E as 环境 / 数据
  participant M as 模型 / 策略
  U->>R: clone + 安装依赖（README）
  U->>E: 准备基准 / 数据集或真机接口
  U->>R: 训练或加载预训练权重
  R->>M: 构建 FlowBench 模型
  U->>R: 运行评测脚本
  R->>E: 重置环境、取观测
  E-->>M: 观测
  M-->>E: 动作 / 预测
  R-->>U: 指标与日志
```

## 实验与评测

**原文证据核对：** 合成训练可提高文生流任务的预测精度（表 3 最高 +25.2 点），但利用模型想象中间结果没有稳定提高答案表现。

- 公众号未给具体数字，本页不引用。
- **读法：** 历史索引用于导航；这里的评测口径与原文证据核对段以固定版本为准。

## 与其他工作对比

- 横向索引见 [VLM 奖励评估、动作动力学与开放权重机器人智能体：具身智能小站 11-04 期 57 篇阅读坐标](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)；同 arXiv 不重复造页。

## 结论

**预测物体移动后，空间关系会怎样：围绕假设动作后的场景变化构建反事实空间推理评测，连接室内场景与桌面操作；同时训练视觉语言模型和光流预测模型，考察仿真到真实迁移。**

1. 开源边界：**已开源** — 仓库可达（git ls-remote）。
2. 核心机制：围绕假设动作后的场景变化构建反事实空间推理评测，连接室内场景与桌面操作；同时训练视觉语言模型和光流预测模型，考察仿真到真实迁移。
3. 复现与选型前核对任务协议、硬件与基准口径，勿直接横比公众号摘录数字。

## 工程实践

先用输入变化验证看见后帧的 2A 和仅见前帧的 1A，再对比 flow 生成，不把两者当同一能力。

## 局限与风险

真实视频问答用估计深度/遮罩/轨迹，距离近似；闭源模型答题样本不同。任务只覆盖单物体刚体平移，不能证明一般旋转和形变推理。

## 关联页面

- [simulation-evaluation-infrastructure](../concepts/simulation-evaluation-infrastructure.md)
- [vla](../methods/vla.md)
- [manipulation](../tasks/manipulation.md)
- [embodied-station-2026-11-04-57-papers-technology-map](../overview/embodied-station-2026-11-04-57-papers-technology-map.md)
- [具身评测基准选型闭环（知识链）](../overview/hub-embodied-eval-benchmark.md)

## 参考来源

- [flowbench_arxiv_2611_03937.md](../../sources/papers/flowbench_arxiv_2611_03937.md)
- [wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md](../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md)
- [arXiv:2611.03937](https://arxiv.org/abs/2611.03937)

## 推荐继续阅读

- [arXiv PDF](https://arxiv.org/pdf/2611.03937)
- [https://github.com/liuyifan22/FlowBench](https://github.com/liuyifan22/FlowBench)
