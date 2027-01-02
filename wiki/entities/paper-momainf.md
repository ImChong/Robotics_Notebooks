---
type: entity
title: "Project MoMaInf：具身智能标准化仿真沙箱 / Mobile Manipulation Infrastructure"
project_id: momainf
arxiv: "2612.35350"
project: https://acondaway.github.io/momainf-homepage/
tags: [paper, simulation, benchmark, robot-use-agent, dexterous-manipulation]
status: complete
updated: 2027-01-02
summary: "统一资产、场景、本体、任务、事件和回合规范，支持隔离沙箱中的学习、评测和拟议的能力驱动课程进化。"
sources:
  - ../../sources/papers/momainf-arxiv-2612-35350.md
  - ../../sources/sites/momainf-project.md
original:
  - ../../sources/papers/momainf-arxiv-2612-35350.md
  - ../../sources/sites/momainf-project.md
related:
  - ./paper-dexwla.md
  - ./sharpa-robotics.md
  - ../concepts/robot-use-agent.md
  - ../methods/reinforcement-learning.md
  - ../tasks/manipulation.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
authors:
  - "Congsheng Xu"
  - "Mingzhe Ye"
  - "Xiaoqian Wu"
  - "Zhihong Liu"
  - "Xiangcheng Liu"
  - "Chengrui Wu"
  - "Jianbo Zhou"
  - "Yaping Li"
  - "Yiqing Wang"
  - "Haotian He"
  - "Yi Yang"
  - "Yiyang Chen"
  - "Shuai Chen"
  - "Ziheng Xi"
  - "Jiacheng Li"
  - "Wei Xiao"
  - "Yiming Chen"
  - "Jiachun Jin"
  - "Zetong Zhou"
  - "Yifan Han"
  - "Zhe Shuai"
  - "Yitian Liu"
  - "Zhaohui Yang"
  - "Xinyan Le"
  - "Yanming Shao"
  - "Junting Chen"
  - "Zhongxi Chen"
  - "Zhixuan Liang"
  - "Qixuan Zhang"
  - "Jiawei Wang"
  - "Yihong Dong"
  - "Haonan Wang"
  - "Qi Zhang"
  - "Zhisheng Zheng"
  - "Wenchao Yue"
  - "Yao Mu"
  - "Zhijie Deng"
  - "Xiaokang Yang"
---

# Project MoMaInf：面向具身智能体的标准化仿真沙箱

[论文](https://arxiv.org/abs/2612.35350) · [全文及规范例子](https://arxiv.org/html/2612.35350v1) · [官方项目页](https://acondaway.github.io/momainf-homepage/)

> 署名核对（2027-01-02）：[arXiv:2612.35350v1 作者元数据](https://arxiv.org/abs/2612.35350v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

MoMaInf 将机器人、场景、任务、动作、可观察事件和成功判据作为独立且统一的规范，通过共享渲染的隔离物理世界，连接技能迁移、数据收集、策略评测与学习。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| CaP | Code as Policies | 代码形式的技能控制 |
| MCP | Model Context Protocol | 智能体工具与环境接口 |
| LSCR | Latched Stage Completion Ratio | 已触发阶段占比 |
| GRPO | Group Relative Policy Optimization | 组内相对回报强化学习 |
| MPM | Material Point Method | 物质点法 |

## 为什么重要

对比机器人只返回一条成功率，本系统记录带前提的物理阶段和最终稳定状态。用于平台 SDK 时，统一的事件定义能同时服务离线示范、训练奖励和独立验收；受信 evaluator 不能由运行策略直接改写。

## 核心机制

| 字段 | 内容 |
|---|---|
| 代表团队 | MoMaInf Team；Sharpa Robotics、上海交通大学；负责人 Congsheng Xu |
| 论文 | 2026-12-21 v1 |
| 本体 | 附录 B：9 类机器人，如 Sharpa D01、North POC22、AgiBot A3 Ultra、Unitree G1 |
| 开放状态 | 12月28日项目站为 Preview，公开技术报告和 64 个场景的展示目录；历史项目站曾提供接口与 CLI 示例，仍未核实可安装实现仓、数据包及许可证 |

- **Environment-ready 与 simulation-ready 的区别**：资产可被物理引擎加载只是第一步；还需可交互的空间、设备触发与反馈、可重置的任务前置状态和可执行的成功判据。资产库统一几何、质量/接触、关节轴限位和设备功能；场景库记录实例与支撑、容纳关系；任务库针对实际可达交互定义目标。报告 §1.1 描述 Newton 的液体流动、颗粒摩擦/聚集与柔性体形变，附录 B.2 示例为 implicit MPM 水壶模板；不代表所有材料模型均已开源或经过精度验证。
- 三条场景生成路径：Real2Sim 对测量物理场地，Reference2Sim 从参考图推断可交互布局，Prompt2Sim 围绕活动合成。用统一场景图（实例、位姿、支撑/容纳关系）核验可达、门抽屉活动空间、碰撞、稳定、可视性；Halton 采样初态，训练和评估分离。
- 九类规范：Asset、Continuum、Architecture、Scene、Robot、Sensors、Task、Stages & goal、Episode。项目页另标注 AssetSpec 2.1、Robot Bundle 2.0、SceneSpec 1.1、Data 2.0、MoMaInf-Bench 0.3，报告中的 Kitchen10 是具体任务版本，不能混用版本号。
- 技能库按接触、支撑、前置条件及物理效果提取遥操作、代码策略、抓握参考和人类视频；同一技能可跨场景、跨本体重规划。VLM 标注使用决策时可取得的观测，隐藏真值只用于验证。
- **CoT 自动标注的两条路径**（§2.3）：执行代码策略时产生专家解释（决策依据及结果核查）；对遥操作/增广日志可用规则引导的 VLM 离线标注。审核时允许回看后续物理反馈和仿真隐藏状态来核验结果，但解释决策的证据必须来自当时模型实际接收的视觉、触觉、历史与技能阶段。持续预训练配对动作与物理效果，SFT 对相同观测分别构造“解释+动作”和“仅动作”样本，不能把未来信息泄漏为执行时输入。
- AutoBench 由编码智能体生成任务与可执行评分器；不同阶段只在前提成立时触发并锁定，独立阶段不强制固定顺序。隔离 sandbox 每个世界自己的时钟、物理状态及 episode context；共享资产和渲染批处理；只有沙箱可 reset 和评分，核对 response 对应 episode/observation，限制动作。
- 内循环固定任务，采集并执行 GRPO；外循环冻结模型，根据五种能力（全身协调、主动感知、长时程规划、灵巧操作、语言遵循）跨任务聚合成功率、生成下一轮练习。外循环规则自进化及等预算验证方案为提议，尚非已完成的闭环效果。

### 流程总览

```mermaid
flowchart LR
  A["资产 / 场景 / 本体规范"] --> B["任务 + 事件 + 验证器"]
  B --> S["隔离沙箱 / 共享渲染"]
  P["策略与 Harness"] --> S
  S --> O["观测 + 动作日志"]
  S --> E["受信事件评分器"]
  O --> L["技能提取 / SFT / GRPO"]
  E --> L
  L --> P
  E -.拟议外循环.-> R["能力缺口 rubric"]
  R -.新增练习.-> A
```

## 评测与指标

- 固定响应策略隔离仿真/渲染开销，单 RTX4090D、每世界 CPU physics 600Hz、控制 60Hz、三相机 30Hz；64 世界聚合模拟时间吞吐是单世界 10.16 倍，峰值显存 3.14 倍。64→96 世界的另一实验渲染 FPS 增高但单回合中位耗时增加；非策略推理吞吐。
- 评分器：手物接触法向 ≥0.50N 注册 grasp、所有手物接触 <0.05N release；通常最终 hold 1s 且速度 ≤0.05 m/s，任务 05 例外 0.5s/0.10 m/s。失败含落地、超时、非有限状态、仿真警告及执行错误。微波炉任务开门与抬碗并行前置，闭门且释放静置为最终条件；按钮解锁事实与评分器是否独立验收按钮不同。
- Qwen3.8-27B warm-up 的 Kitchen10 Relaxed v1 成功率 9.0%、平均 LSCR 31.2%；单任务 01 做 20 次 GRPO 更新，每组八次尝试，256 训练起点，验证保留相同 16 个起点。不能把单任务学习解释成跨任务通用或真实机器人结果。

## Kitchen10 基线对比

- Kitchen10 v4：固定基座 Sharpa D01，控制和评分 60Hz，头/双腕图像 30Hz、动作 66 维；完整 D01 移动底座日志 74 维动作、77 维 state，附录 B.9 的记录例为 20Hz 1224 帧，不等于控制频率。训练 30k 步，每任务 100 个固定 held-out 起点，11 个基线的总体成功率 SageVLA-A2 54.9%、OpenWAM 44.1%、GR00T N1.7 32.3%、π0.5 delta 23.2%；另 DexWLA 报告比较是 12 策略，595/1000。

## 工程实践

**2026-12-28 公开资源复核**：实际下载 Preview 主页、技术报告摘要、前端 JS 及 [场景展示目录](https://acondaway.github.io/momainf-homepage/galaxy-data.json?v=film1)。JSON v1.1 共 64 条、64 个唯一 slug/场景 ID，均标记 scenespec/1.1，含平面轮廓、布局、图像和物体计数字段，3 项静态断言通过。它是预览元数据而非完整仿真资产或任务包，不能据此声称 64 个场景可直接运行；PyPI 同名项目查询返回 404，未发现可核实的官方实现入口。

同步 sandbox 等远端返回时暂停物理时间；异步设计在推理期间继续物理，延迟影响后续世界状态及交互预算。报告明确分开这两种口径；SDK 可以据此将 episode ID / observation ID、采样时刻、控制生效时刻、判据和执行失败原因写成固定证据结构，避免用响应及时替代数据新鲜或任务成功。MCP 只提供允许的观测，与 evaluator 私有物体位姿、接触信息分离。

### 源码运行时序图

**不适用**：历史项目站虽列出 CLI 命令与版本化规范，但未核实可公开安装的实现、仓库、运行依赖或数据。上图严格依据报告与项目文档。

## 局限与风险

该报告展示模拟基础设施、评分规则、部分技能转移及训练试验，不等于完整外循环的实证结果，也不等于真机部署的验证。厨房固定底座不能用来证明移动导航和移动操作联合控制性能；共享 GPU 渲染吞吐不等于每世界实时动作推理性能。

## 结论

MoMaInf 最有价值的是统一、可追溯、评测者可信的接口契约；其外循环仍待跨任务、等预算及未见场景的实证。现阶段适合作为 SDK 场景与评测接口设计参考，不能宣称已有可复现安装。

## 关联页面

- [DexWLA](./paper-dexwla.md)
- [Sharpa Robotics](./sharpa-robotics.md)
- [Robot-Use Agent](../concepts/robot-use-agent.md)
- [强化学习](../methods/reinforcement-learning.md)
- [操作任务](../tasks/manipulation.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 对照仿真策略评测的任务判据、固定起点与真机验证。
- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [技术报告归档](../../sources/papers/momainf-arxiv-2612-35350.md)
- [项目官方主页归档](../../sources/sites/momainf-project.md)

## 推荐继续阅读

- [附录 B 九类规范、附录 D 评测](https://arxiv.org/html/2612.35350v1)
- [DexWLA Kitchen10 对照](https://arxiv.org/abs/2612.35449)
