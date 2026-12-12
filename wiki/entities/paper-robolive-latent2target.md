---
type: entity
project_id: robolive-latent2target
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-12-12
arxiv: "2612.15093"
project: https://robolive-latent2target.github.io/
original:
  - ../../sources/papers/robolive-latent2target.md
sources:
  - ../../sources/papers/robolive-latent2target.md
  - ../../sources/sites/robolive-latent2target.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agentic-manipulation-policies.md
summary: "把 VLM 的低频推理、连续目标定位和机器人的高频控制分开运行。"
---

# 从 VLM 潜特征定位的实时操作 / RoboLive: Real-Time Robot Manipulation with Vision Language Models through Latent Grounding

## 一句话定义

把 VLM 的低频推理、连续目标定位和机器人的高频控制分开运行。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| VLM | Vision-Language Model | 视觉语言模型 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 伊利诺伊大学厄巴纳－香槟分校 |
| 作者或维护者 | Bingxuan Li、Yizhuo Wu、Siqi Song、Rui Yang、Tong Zhang、Huan Zhang |

把 VLM 的低频推理、连续目标定位和机器人的高频控制分开运行。

## 核心原理

事件触发 VLM 编排动作块；Latent2Target 在 prefill 后从注意力读目标，再用深度将二维坐标抬升到三维；控制器消费最新已确认目标。论文报告定位约 4–5 Hz，控制 20 Hz。 真机 xArm6 五项任务各五次，共成功 24/25，基线 25/25；成功回合耗时更短不等于成功率更高。

```mermaid
flowchart LR
  S0["VLM 按事件编排动作块"] --> S1
  S1["探针从 prefill 特征定位目标"] --> S2
  S2["深度反投影得三维位置"] --> S3
  S3["异步控制回路跟随最近目标"]
```

## 评测与证据

17 倍是对比解码边界框的目标定位速度，非机器人整机提速。LIBERO-PRO 实时协议不暂停仿真；动态抓取与零样本真机演示是另设实验。 公开项目站源码仅有网页与演示制作材料，不是控制器或探针实现。

## 与其他工作的对比

- **对比自回归解码边界框方案**：从 VLM prefill 后注意力特征直接读出目标的定位速度提升约 **17 倍**，避免逐 token 解码文本坐标带来的延迟瓶颈。
- **对比同步阻塞式 VLM 控制**：通过「事件触发 VLM 编排 + 4–5 Hz 潜特征定位 + 20 Hz 异步控制」解耦频率；真机 xArm6 五项任务成功率 **24/25**（基线 **25/25**），主要收益体现在缩短成功回合耗时而非绝对成功率提升。

## 结论

将 VLM 高层推理与高频连续目标跟踪解耦，可在保持相近任务成功率的前提下明显降低闭环响应延迟。

- 部署异步控制回路时，须同时监控观测到目标更新的延迟、目标年龄以及控制超时，避免 20 Hz 控制器消费过期目标。
- 0.22M 参数的 Latent2Target 探针仍依赖仿真标注训练，不能将其视为完全免训练方案。
- 选型时需注意当前公开站点仅含网页演示材料，未包含可运行控制器或探针训练源码。

## 工程实践

要记录观测到目标更新、目标年龄以及控制命令的频率与超时；0.22M 参数的探针仍用仿真标注训练，冻结 VLM 不代表系统完全零训练。已核对项目站点仓，本次未发现公开训练或实机源码。

### 源码运行时序图

**不适用**：已核对 arXiv:2612.15093 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 局限与风险

深度质量和目标稳定性直接影响控制；固定 20 Hz 的命令频率并不保证 20 Hz 的新感知或推理。

## 关联页面

- [方法入口：robot-agent-harness](../methods/robot-agent-harness.md)
- [交叉阅读：agentic-manipulation-policies](../methods/agentic-manipulation-policies.md)

## 参考来源

- [论文原文归档](../../sources/papers/robolive-latent2target.md)
- [官方项目入口](../../sources/sites/robolive-latent2target.md)

## 推荐继续阅读

- [RoboLive: Real-Time Robot Manipulation with Vision Language Models through Latent Grounding（arXiv HTML）](https://arxiv.org/html/2612.15093v1)
- [站点与演示制作源码（不含运行控制器）](https://github.com/robolive-latent2target/robolive-latent2target.github.io)
