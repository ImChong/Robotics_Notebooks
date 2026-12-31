---
type: entity
project_id: poderua
arxiv: "2612.45377"
project: https://chongyu-fan.netlify.app/posts/poderua/
tags: [paper, agentic, robot-use-agent, vision-language-model, manipulation, michigan-state, cisco-research]
status: complete
updated: 2026-12-31
summary: "PodeRUA 让 2B VLM 在线生成带目标像素与三维偏移的 Python 单元，以确定性几何与 IK 执行闭环；代码引擎从仿真轨迹合成训练数据，模板投机解码减小推理等待。"
original: ../../sources/papers/poderua_arxiv_2612_45377.md
sources:
  - ../../sources/papers/poderua_arxiv_2612_45377.md
  - ../../sources/sites/poderua.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ./paper-coding-wam.md
---

# PodeRUA：点选与代码驱动的轻量机器人使用智能体

## 一句话定义

2B VLM 根据视觉与指令每轮写 Python 单元，由确定性几何和控制接口执行，保留跨轮代码状态；训练数据和推理解码也使用代码模板。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RUA | Robot-Use Agent | 通过代码/工具调用机器人 |
| VLM | Vision-Language Model | 视觉语言模型 |
| TCP | Tool Center Point | 工具中心点 |
| IK | Inverse Kinematics | 逆运动学 |
| FK | Forward Kinematics | 正运动学 |
| SFT | Supervised Fine-Tuning | 监督微调 |
| SR | Success Rate | 任务成功率 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 论文 | [arXiv:2612.45377v1](https://arxiv.org/abs/2612.45377v1)，2026-12-28 |
| 作者 | Chongyu Fan、Gaowen Liu、Ramana Rao Kompella、Sijia Liu |
| 机构 | 密歇根州立大学、思科、IBM Research |
| 项目 | [PodeRUA](https://chongyu-fan.netlify.app/posts/poderua/) |
| 开放状态 | 论文与项目公开；截至12-31 作者列出的代码、模型入口实测404，暂无可复现发布证据 |

## 为什么重要

与把相机几何和 IK 一起隐含在网络权重的策略相比，模型只负责识别、目标指点、三维偏移与条件逻辑，显式工具计算物理坐标。小模型也可控制多阶段任务，不需要部署 SAM 或辅助 VLA；但仍需深度、标定和控制器。

## 核心机制

1. **工具闭环：** 每轮输入多视角 RGB、任务、TCP/夹爪状态、持久代码历史。9 个接口按论文 Table 2 计数（reset_arm/done 同组），state manager（tcp_state/gripper_state）、vision solver（observe/depth_at/deproject）、motion controller（move_ee/move_delta/set_gripper/reset_arm/done）。模型在 RGB 中写像素和相对偏移，深度仅由几何工具读。深度用9×9窗口、中位数或在20–80百分位差大于1.5cm时取20百分位；相机外参随 FK 更新。
2. **可见表面不等于接触点：** 世界点 p_s=R_cv[(u-cx)d/fx,(v-cy)d/fy,d]+t；接触点 p_c=p_s+δ，由约束 IK 求关节目标；两点反投影确定夹爪 yaw（平行夹爪对称性）。发生失败时用夹爪 holding flag 和更新的视角重新定位，旧变量留作记忆，不盲目重放旧坐标。
3. **离线代码引擎：** 按任务交互簇编写模板，从仿真特权物体/接触状态投影到像素，回查 depth、验证可见性，偏移用实测反投影表面与接触点相减。运行模板并记录图像/反馈，只留成功轨迹。恢复训练将首个闭夹时横移3.5–5.5cm制造抓空，扰动轮保留上下文但掩码损失，后续抬起、重定位、重抓有监督。
4. **精简推理：** RynnBrain1.1-2B 每 benchmark 独立 LoRA（r64、α128、20 epochs、batch32、lr3e-4）。词表缩减、分组8-bit线性权重（activation、output与视觉 encoder 16-bit），CPU 模板+n-gram draft，由 GPU greedy 验证接受匹配前缀，减少逐 token 前向。

```mermaid
flowchart TD
  T["任务、RGB、历史与状态"] --> V["PodeRUA-2B 生成 Python"]
  V --> D["像素、偏移及条件分支"]
  D --> G["读取深度、反投影、FK"]
  G --> I["目标接触点、IK"]
  I --> R["机器人执行与夹爪反馈"]
  R --> T
  R --> E["任务终止或重定位"]
  P["仿真特权轨迹"] --> C["任务簇代码引擎"]
  C --> S["正常及恢复轨迹、SFT"]
  S --> V
```

## 源码运行时序图

**不适用。** 已读论文 Appendix A–D，包括 Fig. A8 凝缩代码引擎及9个原语；官方 GitHub 与模型 collection 目前不可访问，不能将论文接口示意误称为实际可运行调用链。

## 实验与评测

| 设置 | 作者结果 |
|---|---|
| LIBERO（40任务） | 90.2% |
| LIBERO-PRO（四套扰动） | 58.7%，无 Long 为68.4%；对比端到端最高50.0%（四套） |
| RoboDojo（42双臂任务） | SR30.08%，Score35.81；Memory维度 SR52.67% |
| Franka（抽屉、放置、堆叠各30次） | 93.3%、96.7%、63.3%，平均84.4%；强基线平均70.0% |
| RTX A6000 vLLM batch1 逐轮模型耗时 | 1.17→0.96→0.66→0.22s，四种对应 LIBERO-PRO 58.5/58.6/58.4/58.3% |

真机为 Franka Research 3 + Franka Hand，两侧 ZED2i 640×360 图像/深度（GPU SGBM），腕相机320×180 RGB 无深度。用真机遥操作演示转成代码监督，再训练单个三任务 LoRA（500 steps、batch32），并非直接将纯仿真模型零样本搬到真机。运动控制接口20Hz发笛卡尔目标；固定工作空间、8cm/s 限速，与目标差超2cm或停滞停止，人类监督。逐轮0.22s、成功回合累计模型时间0.6s 都不包含物理运动、相机等待与网络开销。

## 与其他工作对比

- 在 LIBERO-PRO 四套扰动的同一口径下，论文报告 PodeRUA 为 58.7%，端到端基线最高为 50.0%。比较时应保留 Long 扰动，另列移除该扰动的结果。
- PodeRUA 在当前观测上生成像素目标和三维偏移，由几何接口与 IK 执行。Coding-WAM 用程序在物理孪生中生成参考视频，由真机世界动作模型消费参考。选型时先明确程序产物要供低层执行还是供策略作参考。[Coding-WAM](paper-coding-wam.md)

## 局限与工程实践

- 训练依赖每任务簇人工代码模板与仿真特权状态；不同 benchmark 分别训练，尚不能证明跨任意机器人泛化。
- 夹爪 holding是局部反馈，不是独立任务成功判据。真实部署需独立碰撞、位置、力控和安全边界；模型生成代码需具备执行限制与可信原语接口。
- 截至 2026-12-31 官方项目展示可访问；论文列出的 GitHub OPTML-Group/PodeRUA 与 HF OPTML-Group/poderua collection 返回404，模型搜索未发现该模型，未执行复现。

## 结论

PodeRUA 表明上层语义决策可以直接用小模型生成显式几何程序，低层确定性控制并非多余。

- 评估接触点相对于可见表面的偏移，而非只比较二维目标像素。
- 每轮据新观测与 holding flag 处理失败；记忆不能替代实时重新定位。
- 分开记录模型调用、原语执行、独立任务验收与端到端墙钟。
- 核对仿真、真机训练和部署接口，不能将三者混作零样本证据。

## 关联页面

- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [Coding-WAM](paper-coding-wam.md)：另一种程序与物理仿真结合方式。
- [智能体机器人纵深 Stage 2A](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [论文全文归档](../../sources/papers/poderua_arxiv_2612_45377.md)
- [项目页核对](../../sources/sites/poderua.md)

## 推荐继续阅读

- [原文 Appendix A–D](https://arxiv.org/html/2612.45377v1)
