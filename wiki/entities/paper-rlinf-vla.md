---
type: entity
tags:
  - paper
  - vla
  - rl
  - framework
  - tsinghua
status: complete
updated: 2027-01-02
arxiv: "2510.06710"
code: https://github.com/RLinf/RLinf
related:
  - ../methods/vla.md
  - ../overview/vla-weekly-trends-2026-08-10-part2-technology-map.md
sources:
  - ../../sources/papers/rlinf-vla_arxiv_2510_06710.md
  - ../../sources/repos/rlinf-vla.md
  - ../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part2.md
summary: "RLinf-VLA（arXiv:2510.06710）：统一 VLA+RL 训练平台：多模型、算法与仿真环境共用接口，并协同调度仿真、推理与训练算力；算法侧技术报告。"
original:
  - ../../sources/papers/rlinf-vla_arxiv_2510_06710.md
authors:
  - "Hongzhi Zang"
  - "Mingjie Wei"
  - "Si Xu"
  - "Yongji Wu"
  - "Zhen Guo"
  - "Yuanqing Wang"
  - "Hao Lin"
  - "Peihong Wang"
  - "Liangzhi Shi"
  - "Yuqing Xie"
  - "Zhexuan Xu"
  - "Zhihao Liu"
  - "Kang Chen"
  - "Wenhao Tang"
  - "Quanlu Zhang"
  - "Weinan Zhang"
  - "Chao Yu"
  - "Yu Wang"
---

# RLinf-VLA（arXiv:2510.06710）

**RLinf-VLA**（*RLinf-VLA: A Unified and Efficient Framework for Reinforcement Learning of Vision-Language-Action Models*，[arXiv:2510.06710](https://arxiv.org/abs/2510.06710)）收录于 [多模空间 · 一周 VLA 研究趋势简析（2026.08.10–08.16）第二篇](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part2.md) **架构模块** 段。

> 署名核对（2027-01-02）：[arXiv:2510.06710v3 作者元数据](https://arxiv.org/abs/2510.06710v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

**统一 VLA+RL 训练平台：多模型、算法与仿真环境共用接口，并协同调度仿真、推理与训练算力；RSS 2026 算法侧技术报告。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言多模态模型 |
| RL | Reinforcement Learning | 强化学习 |
| CoT | Chain-of-Thought | 链式推理 |

## 为什么重要

- VLA 强化学习研究分散、难公平对比；RLinf-VLA 提供统一接入与资源编排。
- 策展机构：清华大学；北京中关村学院；无问芯穹；北京大学；加州大学伯克利分校；哈尔滨工业大学；中国科学院自动化研究所
- 开源结论：**已开源**（步骤 2.5，2026-10-01）。

## 核心机制

| 项 | 内容 |
|----|------|
| **arXiv** | [2510.06710](https://arxiv.org/abs/2510.06710) |
| **开源** | **已开源** |
| **文内评测** | LIBERO、ManiSkill、RoboTwin；单臂实机 |

## 源码运行时序图

据 [官方当前启动入口](https://github.com/RLinf/RLinf/blob/main/examples/embodiment/train_embodied_agent.py) 静态核对。图只表示普通具身训练路径的启动与 worker 注入，不是论文运行日志，也不把主分支后来添加的分支当成论文配置。

```mermaid
sequenceDiagram
  participant Entry as train_embodied_agent.main
  participant Placement as Cluster / component placement
  participant ActorGroup as actor group
  participant RolloutGroup as rollout group
  participant EnvGroup as env group
  participant Runner as EmbodiedRunner
  Entry->>Placement: 读取配置并解析各组件部署位置
  Entry->>ActorGroup: create_group 后 launch
  Entry->>RolloutGroup: 依配置选后端并 launch
  Entry->>EnvGroup: create_group 后 launch
  Entry->>Runner: 注入 actor、rollout、env
  Entry->>Runner: init_workers 后 run
```

## 工程实践

先固定基座、随机种子、任务集、终止协议与采样预算，再比较组件同卡或分离。PPO 的动作级价值与动作块级价值、GRPO 的有效动作掩码和全成/全败分组过滤分别记录，避免把算法改动误算作调度收益。

## 局限与风险

不同基座的零点表现不同，不能用收益大小直接排列模型。公开代码入口已作静态检查，未运行分布式训练或复现真机成功率；复现实验需核对论文设置和当前仓库版本。

## 实验与评测

- **表 I，仿真：** OpenVLA 的 ManiSkill OOD 由 39.10% 增至 PPO 81.93%；OpenVLA-OFT 的 LIBERO 五套件均值由 42.09% 增至 GRPO 98.11%，RoboTwin 六项 24.48%→84.63%。
- **系统对照：** 图 10 的吞吐指标是集群每秒采样环境帧。流水线更深不必然更高效；CPU 仿真与动作块执行耗时会改变瓶颈。论文中的单臂实验是单独的初步 sim-to-real 验证。

## 与其他工作对比

| 对照 | 差异读法 |
|------|----------|
| [第二篇技术地图](../overview/vla-weekly-trends-2026-08-10-part2-technology-map.md) | 同批 15 篇横向索引；本文属 **架构模块** |
| [VLA 方法页](../methods/vla.md) | 单篇机制细节以原文为准 |

## 结论

**RLinf-VLA 适合作为本期「架构模块」路线的快速索引页。**

1. 核心贡献：统一 VLA+RL 训练平台：多模型、算法与仿真环境共用接口，并协同调度仿真、推理与训练算力；RSS 2026 算法侧技术报告。
2. 开源结论：**已开源** — 以项目页/仓库实际链接为准。
3. 横向对照见 [第二篇技术地图](../overview/vla-weekly-trends-2026-08-10-part2-technology-map.md)。

## 关联页面

- [VLA（Vision-Language-Action）](../methods/vla.md)
- [一周 VLA 趋势技术地图（第二篇）](../overview/vla-weekly-trends-2026-08-10-part2-technology-map.md)

## 参考来源

- [wechat_duomo_vla_weekly_trends_2026-08-10_part2.md](../../sources/blogs/wechat_duomo_vla_weekly_trends_2026-08-10_part2.md)
- [arXiv:2510.06710](https://arxiv.org/abs/2510.06710)

## 推荐继续阅读

- [VLA 方法页](../methods/vla.md)
- [arXiv PDF](https://arxiv.org/pdf/2510.06710)
