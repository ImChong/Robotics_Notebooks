---
type: entity
project_id: intact-zero
project: https://roboparty.github.io/INTACT-Zero/
code: https://github.com/Roboparty/INTACT-Zero
tags: [roboparty, jepa, world-models, sim2real, manipulation, zero-shot]
status: complete
updated: 2026-12-23
summary: "RoboParty 发布的 INTACT-zero 真机演示：约 18M 参数策略，每任务 500–1,000 条纯仿真轨迹，零真机微调；双臂 Piper 三任务共用一套策略，另有 Luna V3 单任务展示。公开仓仅为演示网站及媒体。"
original:
  - ../../sources/sites/intact-zero-official.md
sources:
  - ../../sources/sites/intact-zero-official.md
  - ../../sources/repos/intact-zero-demo-site.md
related:
  - ./paper-intact.md
  - ../methods/generative-world-models.md
  - ../methods/sim2real-transfer-workflow.md
---

# INTACT-Zero：纯仿真训练的轻量真机操作演示 | Zero-Shot Sim-to-Real Manipulation

## 一句话定义

RoboParty Lab 于 2026-12-23 展示约 18M 参数的操作策略从纯仿真示范直接迁移至真机，其中双臂 Piper 单套联合训练策略覆盖三项操作；[公开 GitHub 仓库](https://github.com/Roboparty/INTACT-Zero) 是演示页面与媒体，不是策略实现。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| INTACT | INtent-To-ACTion | 同系列意图到动作世界模型；本演示没有披露具体网络与损失 |
| JEPA | Joint-Embedding Predictive Architecture | 表征预测架构；演示中的 JEPA 字母排列也是实际任务名 |
| Sim2Real | Simulation-to-Real | 由仿真训练迁移至实际机器人 |
| GPU | Graphics Processing Unit | 作者报告 RTX 5060 策略推理耗时约 5 ms |

## 为什么重要

低延迟策略与纯仿真示范相结合，给双臂精细接触操作提供另一种工程选择。重点不只是动作能否在仿真中产生，还要核验真实物体接触、扰动后复位与再次尝试。约 5 ms 是作者报告的策略推理时延，不是 200 Hz 真机控制频率，也不是端到端任务耗时。

## 核心信息

| 项 | 核对结果 |
|---|---|
| 机构 | 机器人派对（RoboParty）Lab |
| 策略规模 | 约 18M 参数（作者报告） |
| 数据 | 每任务 500–1,000 条仿真轨迹；声明零真机数据微调 |
| 推理 | RTX 5060 约 5 ms；未公布输入输出、动作维度、推理/控制循环频率及计时协议 |
| 展示证据 | 双臂 AgileX Piper 三任务联合训练；Luna V3 耳机单任务另行展示 |
| 开源状态 | Apache-2.0 的展示站点与媒体公开；未找到单独论文、策略源码、训练配置、权重、可下载结构化轨迹 |

## 流程总览

以下仅概括官方公布的训练数据和部署流程，未把原 INTACT 的网络或损失假定为 INTACT-Zero 的已证实实现。

```mermaid
flowchart LR
  Sim["每任务 500–1,000 条仿真轨迹"] --> Train["纯仿真训练约 18M 策略"]
  Train --> Deploy["零真机微调迁移"]
  Deploy --> Piper["双臂 Piper 三任务联合策略"]
  Deploy --> Luna["Luna V3 单任务另行展示"]
  Piper --> Eval["原速实录与恢复片段"]
  Luna --> Eval
  Eval --> Limit["无公开统一协议与成功率分母"]
```

## 真机演示与评测边界

| 单任务实录（作者标注 1×） | 本体 | 时长 |
|---|---|---|
| [JEPA 字母积木排列](https://roboparty.github.io/INTACT-Zero/media/rollouts/jepa_eval.mp4) | 双臂 Piper | 19:37 |
| [双臂魔方单面旋转](https://roboparty.github.io/INTACT-Zero/media/rollouts/cube_eval.mp4) | 双臂 Piper | 20:11 |
| [白板笔立式插杯](https://roboparty.github.io/INTACT-Zero/media/rollouts/pen_eval.mp4) | 双臂 Piper | 11:50 |
| [AirPods 耳机入仓合盖](https://roboparty.github.io/INTACT-Zero/media/rollouts/airpods_rollout.mp4) | 天机 Gento Luna V3.0 | 03:37 |

[三任务联合策略实录](https://roboparty.github.io/INTACT-Zero/media/rollouts/cotrain_3tasks.mp4) 共 06:42，页面章节分别为 00:02–02:17 魔方单面旋转、02:29–03:52 插笔、04:05–06:42 积木。官方 JavaScript 标识为无剪辑多轮测试（Uncut Multi-Trial），不能理解成每项只试一次，也不能推论 Luna V3 与 Piper 共享同一权重。另有作者标注的 0:39 魔方重抓重试、0:32 人为干扰积木追踪、0:42 魔方自主连转纠错片段；没有公开试验计数、任务完成判据或对照组，不能由视频推出成功率。

## 工程实践

- 原官网四个“仿真数据”按钮打开的是仿真展示 MP4，而非动作序列、传感器数据或训练数据集下载。应分别核验可重放轨迹、任务初始分布、相机标定、动作接口、权重版本和训练配置后再讨论复现。
- 将模型单次前向耗时与观测采集、搬运、执行控制、恢复及任务完成时间分别报告；本发布没有公开这些完整时序信息。
- 如研究同一策略多任务能力，固定权重及任务提示接口，并记录每项任务独立的尝试次数、成功判据、重置和错误恢复次数。单段无剪辑视频不是标准化 benchmark。
- 源码运行时序图：**不适用**，公开站点只有页面播放器与部署配置，不是策略训练或推理运行时。

## 局限与风险

当前实现代码仅为静态站点与播放器，未披露 INTACT-Zero 的网络结构、训练损失、任务条件表示、仿真器、机器人控制接口或权重。不能直接套用旧 INTACT 论文的四任务成功率及动作接口。本次仅通读可获取的原始项目文字、源码与媒体章节配置，未逐帧观看全部 MP4 或独立运行真机。12 月 23 日作者社交平台原帖本次不可访问；没有可核验的官方证据说明此演示就是 12 月 13 日所称“彻底解决 JEPA”的新多模态成果。

## 关联页面

- [INTACT：意图到动作的无搜索世界模型](./paper-intact.md)：前序相关研究，公开训练评测栈；不可当作该演示的已确认实现。
- [生成式世界模型](../methods/generative-world-models.md)：模型表征与预测接口。
- [Sim2Real 迁移工作流](../methods/sim2real-transfer-workflow.md)：从仿真数据、策略训练到实机部署的证据边界。
- [Sim2Real 纵深路线](../../roadmap/depth-sim2real.md)：纯仿真示范的视觉与接触迁移案例。

## 参考来源

- [官方演示、一手站点源码与媒体清单核对](../../sources/sites/intact-zero-official.md)
- [官方展示网站仓库归档](../../sources/repos/intact-zero-demo-site.md)

## 推荐继续阅读

- [INTACT 规范仓](https://github.com/zju3dv/INTACT-JEPA)：作为同系列已有方法的复现起点，不是 INTACT-Zero 四个真机任务的实现。
- [无剪辑联合训练实录](https://roboparty.github.io/INTACT-Zero/media/rollouts/cotrain_3tasks.mp4)：作者标注的三任务连续多轮测试。
