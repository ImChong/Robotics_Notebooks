---
type: entity
project_id: live-rua
tags: [paper, robot-use-agent, manipulation, real-time, hkust-gz]
status: complete
updated: 2026-12-31
arxiv: "2612.34811"
project: https://boss-server-ops.github.io/LiveRUA-Page/
code: https://github.com/boss-server-ops/LiveRUA
weights: https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA
summary: "LiveRUA 用独立视觉与执行遥测监控器、可抢占运动 harness 和冻结代码规划器构成三环，通过早触发软停止与保留变量重规划处理运动中扰动。"
original:
  - ../../sources/papers/live-rua.md
sources:
  - ../../sources/papers/live-rua.md
  - ../../sources/repos/live-rua.md
  - ../../sources/sites/live-rua.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agentic-manipulation-policies.md
  - ../tasks/manipulation.md
  - ./paper-fast-rua.md
  - ./paper-thinktime-bench.md
---

# LiveRUA：实时物理交互的 Robot-Use Agent

## 一句话定义

不重训代码规划器，在运动执行期间另设视觉与遥测监控环；区分继续、回复和抢占，通过软停及保留变量的回退恢复闭环。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 使用工具编写与执行操作程序 |
| LoRA | Low-Rank Adaptation | 只训练语言骨干的低秩参数 |
| FPR | False Positive Rate | 非干扰时误触发抢占比例 |
| SSE | Server-Sent Events | 流式解析首个抢占标记 |
| ASR | Automatic Speech Recognition | 真机语音输入转文本 |

## 核心信息

| 项目 | 内容 |
| --- | --- |
| 机构 | 香港科技大学（广州）、OneRobotics |
| 作者 | Yixiang Zhu、Chenxi Xu、Jiangtao Xu、Yusong Hu、Xinyu Chen |
| 原文 | 2026-12-21 arXiv v1 |

## 为什么重要

执行中的干扰需要把监控触发、物理停稳、重规划成败分开计时与验收。

## 核心原理

- 8B JoyAI-VL 冻结视觉塔和 projector，只训87.3M/8.85B参数（0.99%，不是 FPR），32训练任务1,883片段；输入8帧、执行原语/进度/末端/夹持及话语。默认视觉轮询2Hz，1/2/4Hz混合训练减轻频率域移位。
- 冻结 Fast-RUA 9B/27B 仅在需要计划时调用，20–30Hz 执行 harness 区分静默、边动边回复、抢占。
- 首个抢占标记触发清除旧 waypoint、夹爪保持与约0.2s软停，再捕获新观测并保留变量 unwind。延迟应分解为轮询/ASR、模型触发、物理稳定三个部分。

```mermaid
flowchart LR
  A["任务与历史"] --> B["冻结规划器"]
  B --> C["可抢占运动执行"]
  C --> D["机器人与环境"]
  D --> E["视觉历史与遥测"]
  E --> F["LoRA 监控器"]
  U["用户话语"] --> F
  F -->|继续或回复| C
  F -->|抢占| G["软停与变量保留"]
  G --> B
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant R as LIBERO runner
  participant H as interruptible_follow
  participant O as LiveObserver
  participant S as simulator
  participant P as Fast-RUA harness
  R->>H: 安装运动包装与事件配置
  P->>H: 执行运动路径
  loop 控制步或事件
    H->>S: 下发并读取状态
    H->>O: observe 图像与执行遥测
    O-->>H: SILENT SPEAK 或 PREEMPT
    alt 抢占
      H->>S: soft-settle 与保持夹持
      H-->>P: PreemptError 与新反馈
    end
  end
```

参见 [76f9467](https://github.com/boss-server-ops/LiveRUA/tree/76f9467f95338a60a7f0949259410b0d5373cf0b) 的 observer.py、interruptible.py 与 benches/libero/runner.py：仿真 wrapper 在指定步或事件调用 observe，不能将其当所有路径均非阻塞。实机另有异步硬件接口；可选 planner_proxy 未用于论文评测。

## 实验与评测

| 条件 | 结果 |
| --- | --- |
| LIBERO-Live 40任务、3种子，27B | shift65/120=54.2%，switch67/120=55.8% |
| Binary-Stop+Fwd 同条件 | 45/120、46/120 |
| 8未见任务 shift | 两者均10/24 |
| LIBERO 汇总 clean steps | 0/7,911 误停 |
| RoboDojo 42任务、168回合 | 24/3,427总体误停；静态1.72%；底座静态成功11.9% |
| 6-DoF桌面真机3任务，各30次 | 90/90中断，60/60不掉落或溢洒，0/90误停 |

真机计数衡量中断及稳定制动，不是整任务重规划成功率。156.8–229ms 是从语句可用到制动派发，另加约200ms稳定、视觉2Hz最多500ms等待或语音延迟。10/24 未见 shift 与 baseline 相同，不能把整体优势当未见任务已解决。离线16kHz音频98.11%准确率、stop召回77.7%，不等于音频真机测试。

## 对比

冻结规划器加独立监控与单一模型联合训练的取舍在于分别管理执行状态、视觉历史及规划变量；论文中的二元停止基线与 LiveRUA 共用监控检查点，因此需区分语义引导的收益与模型检测本身。

## 结论

对现有 RUA，独立监控能补齐动作执行中缺失的感知与抢占，但不替代低层安全控制。

- 分别测试监控漏检、误停、真实静止时刻与后续重规划成败。
- 以实际数据新鲜度与制动完成时间衡量闭环，而非仅看首 token 延迟。
- 用实际运动阶段和历史观测消除机器人自身运动干扰。
- 遇到慢漂与不熟悉任务保留独立控制器的安全条件，不能依赖自然语言模型保证无碰撞。

## 工程实践

先用仿真或录制观测验证抢占/恢复接口、统计误停与漏检，不直接用模型回包替代硬件急停。

## 局限与风险

0.045/0.08m/s慢漂召回12.5%/0%；双RTX5090测量23.6GB monitor、31.1GB planner。公开 Apache-2.0 代码与LoRA，需独立安装 Fast-RUA harness、基座视觉模型与硬件限制；实验作者报告，本次官方 CPU 测试46/46通过，未部署。0次误停不是通用安全证书。

## 参考来源

- [论文归档](../../sources/papers/live-rua.md)
- [源码归档](../../sources/repos/live-rua.md)
- [项目页与权重](../../sources/sites/live-rua.md)

## 关联页面

- [Robot Agent Harness](../methods/robot-agent-harness.md)
- [Agentic Manipulation](../methods/agentic-manipulation-policies.md)
- [操作任务](../tasks/manipulation.md)
- [Fast-RUA](paper-fast-rua.md)
- [Agentic Robotics 纵深](../../roadmap/depth-agentic-robotics.md)

- [ThinkTime-Bench](paper-thinktime-bench.md)：对照快慢决策的预算内进度、建议延迟与阻塞时间重放。

## 推荐继续阅读

- [官方论文](https://arxiv.org/abs/2612.34811) · [官方仓库](https://github.com/boss-server-ops/LiveRUA)
