---
type: entity
project_id: scene-designer
arxiv: "2610.23121"
code: https://github.com/ZJU-OmniAI/Scene-Designer
project: https://zju-omniai.github.io/Scene-Designer/
tags: [paper, zju, scene-generation, 3d, vlm, reinforcement-learning]
status: complete
updated: 2026-12-10
summary: "用压缩的设计轨迹与分级场景偏好联合训练视觉模型，冻结批评器比较同父分支和父子改进，再用 Scene-GRPO 优化室内场景编辑。"
original:
  - ../../sources/papers/scene_designer_arxiv_2610_23121.md
sources:
  - ../../sources/papers/scene_designer_arxiv_2610_23121.md
  - ../../sources/repos/zju-omniai-scene-designer.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/robot-simulation-integration.md
  - ./paper-simsure.md
---

# Scene-Designer：学习面向智能体三维场景生成的设计能力｜Scene-Designer: Learning Design Intelligence for Agentic 3D Scene Generation

## 一句话定义

让视觉语言模型既会调用工具布置室内三维场景，也能在同一场景的候选编辑中辨别哪一步真的改善了布局。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| OTA | Observation–Thought–Action | 有效编辑动作与相应观察的设计经验 |
| OTC | Observation–Thought–Critic | 多场景比较与排序的批评经验 |
| SFT | Supervised Fine-Tuning | 两类经验联合得到 Scene-Builder |
| GRPO | Group Relative Policy Optimization | 以组内相对奖励更新编辑策略 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 浙江大学、Universal Identification Technology (Hangzhou) Co., Ltd. |
| 版本 | arXiv v1；作者项目页标注 AAAI 2027 主技术赛道 |

室内场景「不撞墙」并不等于合功能：例如连续散置几件家具可以通过碰撞检测，却无法形成可用的读书角。[机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)需要把几何硬约束与设计偏好分开；向[机器人仿真集成](../methods/robot-simulation-integration.md)交付时还要另验物性与交互。

## 核心原理

- **Scene-OTA-35K：** GPT-5.2 在 SceneSmith 上搭建场景；从人工选中的高质量样本提取轨迹，先基于几何状态和错误量筛选无效操作，再用模型核对候选是否提供必要中间状态。删除后回放验证终态一致。论文报告平均长度约 110 步降至约 30 步，最终约 1K 场景和 35K 步。
- **Scene-OTC-15K：** 对布局、功能关系和物理约束施加不同级别的扰动，得到约 15K 比较／排序样例；部分不能凭扰动程度判顺序的样例由人工标注。与 OTA 联合监督微调 Qwen3-VL-8B-Instruct，产物叫 Scene-Builder。
- **Scene-GRPO：** 策略从同一父场景采样候选动作，冻结的 Scene-Builder 副本作 Critic。兄弟场景一起排序提供相对质量信号，父子比较判断有没有实际改进；另有格式、步数和物体完整度辅助奖励。质量最好的一支继续扩展。

```mermaid
flowchart LR
  A["GPT-5.2 与 SceneSmith 建造回放"] --> B["保留必要操作，验证终态"]
  B --> C["Scene-OTA 设计经验"]
  B --> D["扰动高质量场景并标注偏好"]
  D --> E["Scene-OTC 批评经验"]
  C --> F["联合微调 Scene-Builder"]
  E --> F
  F --> G["可训练策略采样编辑分支"]
  F --> H["冻结 Critic 评估"]
  G --> I["同父分支排序与父子比较"]
  H --> I
  I --> J["Scene-GRPO 更新策略"]
```

## 源码运行时序图

核对[公开实现 0b5693e](https://github.com/ZJU-OmniAI/Scene-Designer/tree/0b5693ecdc10b2096a2dcc2a113d5bbc0e51b49d)，图示为推理入口，非训练性能复跑。

```mermaid
sequenceDiagram
  autonumber
  participant R as src.rollout_client
  participant T as src.tool_server
  participant S as 外置 SceneSmith 与渲染
  participant P as VLM 策略与可选 Critic
  R->>T: 创建 session 并进入 floor_plan
  T->>S: 建立阶段环境
  loop 平面图、家具、墙面和天花板各阶段
    R->>T: 请求阶段 observation
    T-->>R: 状态和视觉阶段的视图路径
    R->>P: 生成工具动作
    alt 家具阶段启用分支
      R->>T: branch/evaluate 多候选
      T->>S: 还原同一父状态并逐支执行
      T-->>R: 候选场景与工具反馈
      R->>P: 评价候选场景
      R->>T: branch/choose 提交选择
    else 普通步骤
      R->>T: session/step 执行工具
      T->>S: 应用场景编辑
    end
    R->>T: finalize 完结阶段
  end
```

平面图是文本入口；视觉阶段的模型观测依次是俯视、南、东、西、北视图。分支评估只开放家具阶段：服务端隔离候选的场景状态和记忆，选中后才提交。平面图结束另有 handover 将房间交给后续阶段。

## 评测与对比

论文 §4 每种房型每个方法生成 10 个场景，碰撞和越界按几何统计；真实性、功能、布局和完整性由 GPT-4 打 0–10 分。表 1 中客厅完整性为 Scene-Builder 7.8、Scene-Designer 9.0、测试时加 Critic 9.5；三者客厅的平均碰撞和越界均为零。这个对比说明偏好指标能区分已经通过几何检查的方案，不等于它验证了接触或任务执行。Scene-OTC-Bench 含 94 道两场景比较和 55 道四场景排序，用于检查评价能力。

## 工程实践

先用作者发布的 SFT 模型与工具服务测试一间房，分别记录可载入性、几何规则、目标功能和生成开销。作者仓库提供 SFT、家具 Scene-GRPO 和推理入口；权重是 **Scene-Builder**，不能据此声称复现 RL 后主表。外置 SceneSmith、几何服务与资产需另备；本次只做实现核对，未运行 GPU 或渲染。

## 局限与风险

作者的偏好评估含模型评分，场景布局指标不保证某机器人可达、无接触穿透或可完成任务。程序化候选分支与渲染也有推理成本。现有发布材料不等于从原始采集到全量训练的一键复现；不同组件、资产及权重应单独查许可。

## 结论

真正被优化的是编辑决策与逐步纠错，不是单靠模型一次输出一个最优三维房间。

- 轨迹压缩先校验最终状态不受损，再比较节省多少步。
- 将兄弟排序与父子改进分开打分，避免只在几个差方案中选相对较好的动作。
- 若把生成场景交给机器人，仍需另验碰撞体、关节与任务成功。

## 关联页面

- [Real2Sim 纵深](../../roadmap/depth-real2sim.md)

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [机器人仿真集成](../methods/robot-simulation-integration.md)
- [SimSure：交互资产可用性](./paper-simsure.md)

## 参考来源

- [论文核对档案](../../sources/papers/scene_designer_arxiv_2610_23121.md)
- [源码入口和公开范围](../../sources/repos/zju-omniai-scene-designer.md)

## 推荐继续阅读

- [作者项目页与交互演示](https://zju-omniai.github.io/Scene-Designer/)
