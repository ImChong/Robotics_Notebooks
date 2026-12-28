---
type: entity
title: "Dataset as Policy (DaP)：通过智能体组合接触片段泛化灵巧操作"
project_id: dataset-as-policy
arxiv: "2612.14378"
project: "https://jingliangli.com/DaP/"
dataset: "https://huggingface.co/datasets/Sharpa-Robotics/SharpaDex-v1.0"
tags: [dexterous-manipulation, robot-use-agent, tactile-sensing, contact-rich-manipulation, imitation-learning, sharpa-robotics, ntu]
status: complete
updated: 2026-12-28
summary: "Sharpa Robotics 与 NTU 提出的 DaP（arXiv:2612.14378）将公开 300 h 双手 22-DoF 触觉遥操数据集 SharpaDex v1.0 按 1 N 接触变化切分为 211,647 个接触片段并构成片段图，由编码智能体检索、经双目视觉与指尖力闭环适配并补写自由运动代码；在真机 5 组未见物体/光照/八阶段任务上达 80%（vs RAX 18%、微调 π0.5 0%），也可作为自采数据引擎反哺 VLA。当前数据集公开、DaP 代码未发布。"
original:
  - ../../sources/papers/dap_arxiv_2612_14378.md
  - ../../sources/sites/dap-project-page.md
sources:
  - ../../sources/papers/dap_arxiv_2612_14378.md
  - ../../sources/sites/dap-project-page.md
  - ../../sources/blogs/wechat-alphaist-dexterous-manipulation-2026-review-2026-12-23.md
related:
  - ./sharpa-robotics.md
  - ./paper-dex-s0.md
  - ./manuprax-arc0.md
  - ../concepts/robot-use-agent.md
  - ../concepts/contact-rich-manipulation.md
  - ../concepts/tactile-sensing.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../../roadmap/depth-contact-manipulation.md
  - ../../roadmap/depth-agentic-robotics.md
---

# Dataset as Policy (DaP)：通过智能体组合接触片段泛化灵巧操作

## 一句话定义

**Dataset as Policy（DaP，arXiv:2612.14378）**是 Sharpa Robotics 与南洋理工大学（NTU）提出的免训练灵巧操作框架：它把大规模双手触觉遥操数据集切分为可复用的**接触片段图**，让编码智能体结合双目视觉几何拟合与指尖力闭环将片段适配到新物体/新场景，并编写自由运动代码串联成跨任务长程程序，同时把验证通过的执行回存为训练 VLA 的数据引擎。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DaP | Dataset as Policy | 将公开示范数据集切分为可组合接触片段、由智能体编排为策略的框架 |
| CaP | Code as Policy | 让大模型直接编写控制代码执行任务，但缺乏精细多指接触先验 |
| VLA | Vision-Language-Action | 端到端视觉-语言-动作策略（如论文中微调的 $\pi_{0.5}$ 基线） |
| RAX | Scaling Online Exploration for Robot Agents | 与 DaP 共用 Claude Opus 5.5 与同一接口、但无接触片段的对比智能体 |
| DoF | Degrees of Freedom | 自由度；平台配备两只 22-DoF 触觉灵巧手 SharpaWave |

## 核心信息

| 项 | 详情 |
|---|---|
| 论文标题 | Dataset as Policy: Generalizing Dexterity through Agentic Composition |
| 作者 | Jingliang Li, Daoyuan Zhu, Jindou Jia, Jiahua Dong, Tuo An, Yuxuan Hu, Yuman Gao, Jianfei Yang |
| 机构 | Sharpa Robotics（夏帕机器人）· Nanyang Technological University（南洋理工大学） |
| 版本 | arXiv:2612.14378v1（2026-12-09） |
| 项目页 | <https://jingliangli.com/DaP/> |
| 底层数据集 | [Sharpa-Robotics/SharpaDex-v1.0](https://huggingface.co/datasets/Sharpa-Robotics/SharpaDex-v1.0)（28,993 条示范、59 任务、300 h，公开） |
| 开源状态 | **部分开放（仅数据集已公开）**：截至 2026-12-28 项目页与 arXiv 未列出 DaP 片段切分及智能体编排源码仓库 |

## 为什么重要

端到端 VLA 策略把灵巧手指动作与训练时的物体、场景和任务序列强耦合，遇到未见物体或光照容易大幅退化；而纯代码智能体（CaP）虽泛化好，却很难在 22-DoF 接触空间里从零试出精细的多指协同。DaP 提供了一条**把“数据资产”直接变成“可编程先验”**的中间路径——不训练新策略即可零样本组合跨示范技能，并能自举采集新任务数据反哺高速执行的 VLA。

## 流程总览

```mermaid
flowchart TB
  DS["SharpaDex v1.0 (300 h, 双 22-DoF 触觉手)"] --> Seg["接触事件切分 (指尖合力上下穿越 1 N)"]
  Seg --> Graph["片段图 G=(P,E): 56,904 grasp / 99,320 manip / 55,423 release"]
  Instr["新任务指令 + 场景双目图像"] --> Agent["编码智能体 (Claude Opus 5.5)"]
  Graph -->|"按尺寸差 |s_hat - s| 与邻接检索"| Agent
  Agent -->|"路径规划 + 接触放置 oTc + 补充代码"| Vis["视觉适配: 点云几何拟合 bTo"]
  Vis --> Tac["触觉适配: 缩放各指闭合量 alpha_k 直至力平衡与正对接触"]
  Tac -->|"执行失败 + 力/图反馈"| Agent
  Tac -->|"触觉验证成功"| Mem["物体中心记忆 + 回存新片段扩充图 G"]
  Mem -->|"50 条去停顿示范"| VLA["微调 π0.5 高速执行"]
```

## 核心原理

### 1. 接触片段切分与片段图构建

- 手部状态定义为 $h=\varnothing$（空手）或 $h=(c,\mathcal{K})$（持有类别 $c$ 物体，接触指尖集合 $\mathcal{K}\subseteq\{1,\dots,5\}$）。
- 依据指尖法向合力 $\|\mathbf{f}(t)\|$ 上升/下降穿越 **1 N** 阈值自动切出三类片段：`grasp`（预塑形至首次静止指姿）、`manipulation`（按子任务标注划分）、`release`（张开至合力回落）；接近段因依赖物体原位而剔除、执行时重规划。
- **片段规模：** 从 28,993 条示范（采集于**另一台同型号机器人**、不同桌面与光照）共切出 **56,904** 个 grasp、**99,320** 个 manipulation、**55,423** 个 release 片段。同手且 $h_i^{\text{out}} \sim h_j^{\text{in}}$（同为空手或同物体类，不要求指尖集合一致）即连有向边。

### 2. 视觉-触觉双闭环适配

- **视觉几何重定位：** 在接触质心定义接触坐标系 $c$（$x$ 由拇指指尖指向其余指尖质心，$z$ 沿掌面法向正交化），存储腕部轨迹 ${}^c_w\mathbf{T}(t)$；运行时从双目视差点云拟合简单形状得物体位姿 ${}^b_o\mathbf{T}$ 与尺寸 $s$，智能体指定放置 ${}^o_c\mathbf{T}$，合成 ${}^b_w\mathbf{T}^{\text{cmd}}(t)={}^b_o\mathbf{T}{}^o_c\mathbf{T}{}^c_w\mathbf{T}(t)$。
- **触觉力闭环闭合：** 对每个接触指 $k\in\mathcal{K}$ 按 $\mathbf{q}_k^{\text{cmd}}(t)=\mathbf{q}_k^{\text{in}}+\alpha_k(\mathbf{q}_k(t)-\mathbf{q}_k^{\text{in}})$ 缩放弯曲量；先用二分法结合正运动学让指腹略贴拟合表面内侧，再受限步长递增 $\alpha_k$ 直至各接触指达到最小法向力、受力平衡且触觉形变图确认正对接触。失败则在另一放置点重试或退回智能体修订。

### 3. 智能体编排、恢复与物体中心记忆

- 无片段覆盖的运动（如搅拌、分离、归位）由智能体编写 Python 代码，所有运动在执行前过运动学可行性与碰撞检查。
- 失败时停止并把失败调用、原因、力曲线与图像交回智能体修改；成功经验**按物体而非任务**索引记忆，且验证通过的轨迹以数据集格式回存并扩充片段图。

## 实验与评测

平台为 **Sharpa North**（双 7-DoF 臂 + 7-DoF 躯干 + 双 22-DoF SharpaWave 手，指尖 30 Hz 六轴力旋量视触觉传感器，头双目与双腕 480×480@30 Hz 相机）。所有方法在每组真机任务上评测 **10 次试验**（DaP 与 RAX 评测前会在真机上先生成并修订任务程序）：

| 任务 | 考验维度 | $\pi_{0.5}$（59 任务微调） | RAX（无片段，Claude Opus 5.5） | DaP（ ours，Claude Opus 5.5） |
|---|---|---:|---:|---:|
| 拧瓶盖 · Bottle 1 | 未见瓶体 | 0/10 | 0/10 | **9/10** |
| 拧瓶盖 · Bottle 2（窄颈玻璃瓶） | 未见难瓶 | 0/10 | 0/10 | **4/10** |
| 拧瓶盖 · Bottle 3 | 未见瓶体 | 0/10 | 0/10 | **9/10** |
| 闪烁彩灯下取放 | 未见场景光照 | 0/10 | 9/10 | **10/10** |
| 八阶段盐任务（舀/倒/搅/擦/归位） | 跨源任务新长程 | 0/10 | 0/10 | **8/10** |
| **五项总平均（50 次）** | — | **0%（0/50）** | **18%（9/50）** | **80%（40/50）** |

**数据引擎验证（§3.3）：** 在未见新任务（苹果放上碗、柠檬放下碗）上 DaP 获 **10/10** 成功；剪去智能体推理停顿后存下 **50 条**验证执行微调 $\pi_{0.5}$，微调模型在真机达 **9/10** 且执行速度快于 DaP（原文未报告具体秒数表）。

## 结论

**DaP 证明把“大规模触觉示范”切分为可检索、可适配的接触片段图，能以零策略训练方式让编程智能体跨越未见物体、剧烈光照变化和跨任务长程组合的门槛。**

1. **接触片段是与 RAX 拉开差距的主因** — 二者共用同一 LLM（Claude Opus 5.5）与同一接口，但 RAX 在拧瓶盖与八阶段盐任务上为 0/10，只在容错高的取放任务拿到 9/10。
2. **微调 VLA 的零样本脆弱性明显** — 在全部 59 个源任务上微调的 $\pi_{0.5}$ 在未见物体、闪烁光照与新八阶段任务上全军覆没（0/50），但拿到 DaP 自采的 50 条同任务轨迹后即可快速学到 9/10 并消除智能体停顿延迟。
3. **跨机器采集仍可迁移** — 片段来自另一台同型号机器与不同环境布置，依赖接触中心坐标系与触觉闭环补偿偏差。
4. **注意缩写核对** — 该工作全称为 **Dataset as Policy**（并非“Demonstrations as Programs”），且窄颈玻璃瓶（4/10）暴露了小尺度接触与几何拟合的敏感性。
5. **非纯盲跑零重试** — 评测协议允许智能体在正式计次前先在真机上生成和修订程序，解读 80% 时需与在线单次零重试口径区分。

## 源码运行时序图

**不适用**：截至 2026-12-28 核查官方项目页（<https://jingliangli.com/DaP/>）与 arXiv（`2612.14378`），仅底层数据集 `Sharpa-Robotics/SharpaDex-v1.0` 已公开，DaP 接触片段切分、视觉/触觉适配及智能体编排源码尚未发布。

## 工程实践

- **关键阈值：** 片段切分使用指尖法向合力 1 N 阈值；拧瓶盖等反复扭转任务中，手腕回转前需显式核查指尖力归零（释放确认）再反转。
- **数据引擎去停顿：** 用智能体自采数据蒸馏端到端 VLA 时，必须裁剪模型思考造成的机械臂静止段，避免策略学到无意义停顿。
- **开源状态：** **部分开放**——[SharpaDex-v1.0 数据集](https://huggingface.co/datasets/Sharpa-Robotics/SharpaDex-v1.0)可获取；DaP 源码未公开（截至 2026-12-28）。

## 局限与风险

1. **依赖简单形状点云拟合：** 论文用“简单几何体”拟合双目点云获得 ${}^b_o\mathbf{T}$ 与尺寸 $s$，未覆盖高度不规则、透明或柔性物体。
2. **窄颈与光滑物体仍脆弱：** Bottle 2（窄颈玻璃瓶）仅 4/10，且各任务仅 10 次试验、无置信区间。
3. **推理停顿与耗时未量化：** 数据引擎节仅定性说明微调 $\pi_{0.5}$ 快于 DaP，未给出端到端秒数与 API 成本账单。
4. **本体同构前提：** 片段直接复用同一型号 22-DoF 触觉灵巧手数据，跨异构灵巧手的迁移尚未验证。

## 与其他工作对比

| 维度 | DaP（Sharpa / NTU） | [Dex-S0](./paper-dex-s0.md)（Amazon FAR） | [ARC-0 Preview](./manuprax-arc0.md)（机本智能） |
|---|---|---|---|
| 先验来源 | 公开 300 h 触觉示范切分的片段图 | 50–100 条/任务局部 play 示范训 DiT | 仿真 RL 训练跨物体底层控制器 |
| 接触适应 | 视觉几何拟合 + 触觉力闭环缩放 $\alpha_k$ | 裁剪腕部深度 + 本体感觉去噪修正 | 采访称当前 S0 无视觉/触觉闭环 |
| 运行时训练 | **零训练**（纯检索与程序组合） | 需训练 DiT 底层策略 | 需预训练 S0 模型 |
| 闭环反哺 | 验证轨迹回存扩充图 & 蒸馏 VLA | 暂无自举蒸馏实验 | 暂无 |

## 关联页面

- [Sharpa Robotics](./sharpa-robotics.md) — SharpaWave 灵巧手与 Sharpa 学术生态
- [Dex-S0](./paper-dex-s0.md) — 同样服务高层智能体的学习式局部灵巧控制器
- [ARC-0 Preview](./manuprax-arc0.md) — S2→S0 物体轨迹接口路线
- [机器人使用智能体（RUA）](../concepts/robot-use-agent.md) · [接触丰富操作](../concepts/contact-rich-manipulation.md) · [触觉传感](../concepts/tactile-sensing.md)
- [模仿学习](../methods/imitation-learning.md) · [机器人操作](../tasks/manipulation.md)
- [接触丰富操作纵深](../../roadmap/depth-contact-manipulation.md) · [智能体机器人纵深](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [DaP 原文全文核对（arXiv:2612.14378v1）](../../sources/papers/dap_arxiv_2612_14378.md)
- [DaP 官方项目页核查](../../sources/sites/dap-project-page.md)
- [Alphaist Partners 灵巧操作 2026 年度回顾](../../sources/blogs/wechat-alphaist-dexterous-manipulation-2026-review-2026-12-23.md)

## 推荐继续阅读

- [DaP 官方项目页](https://jingliangli.com/DaP/)
- [SharpaDex-v1.0 公开数据集（Hugging Face）](https://huggingface.co/datasets/Sharpa-Robotics/SharpaDex-v1.0)
- [DaP arXiv 论文原文](https://arxiv.org/abs/2612.14378)
