---
type: entity
tags: [locomotion, rl, humanoid, motion-prior, hmi-opensource-table, repo, paper, hmi-papers, nvidia, berkeley]
status: complete
updated: 2026-12-12
arxiv: "2310.04582"
code: https://github.com/ZhengyiLuo/PULSE
summary: "PULSE（arXiv:2310.04582）：把 PHC 等物理跟踪教师蒸馏为状态条件潜变量策略，下游只需输出潜动作即可复用运动技能；HMI P027 / 开源主表同入口。"
related:
  - ../tasks/humanoid-locomotion.md
  - ../methods/reinforcement-learning.md
  - ./phc.md
  - ./zhengyi-luo.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
  - ../queries/hmi-papers-coverage.md
original: ../../sources/papers/health-next200-144-pulse-physics.md
sources:
  - ../../sources/papers/health-next200-144-pulse-physics.md
  - ../../sources/repos/pulse-physics.md
  - ../../sources/repos/humanoid-motion-intelligence.md
---

# PULSE

**PULSE**（*Universal Humanoid Motion Representations for Physics-Based Control*，[arXiv:2310.04582](https://arxiv.org/abs/2310.04582)，[代码](https://github.com/ZhengyiLuo/PULSE)）收录于 HMI 开源主表与论文总索引 **P027**。本页是该论文/仓库的**唯一详情节点**（文件名历史原因含 `physics`，内容即 ZhengyiLuo/PULSE，而非无关物理引擎）。

## 一句话定义

在物理人体控制器之上学习潜在动作空间，再由高层策略组合潜变量完成目标任务；它把低层自然运动约束与任务学习分离，适合研究可复用技能表示而非直接机器人部署。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PULSE | Physics-based Universal Latent Skill Embedding | 状态条件潜变量运动表征 |
| PHC | Perpetual Humanoid Control | 常用教师跟踪系统 |
| RL | Reinforcement Learning | 下游任务在潜空间上学习 |
| VAE | Variational Autoencoder | 信息瓶颈/潜变量训练结构族 |

## 为什么重要

- **主表工程定位清晰**：该条目被放在「Locomotion与运动先验」下，说明它服务的是这条人形运动智能问题链上的具体环节，而不是泛泛的链接收藏。
- **可对照开源边界**：主表已概括其可复现范围（训练/推理/部署或仅方法页）；选型时应先读本页「开源状态」，再回官方 README / 项目页核对许可证与平台支持。
- **便于知识库交叉引用**：独立节点让路线图、对比页与 ingest 日志可以稳定链接，避免只在策展列表里「点名」却无法下钻。

## 核心原理

### 在技术路线中的位置

| 字段 | 内容 |
|------|------|
| 主表分组 | Locomotion与运动先验 |
| 官方入口 | https://github.com/ZhengyiLuo/PULSE |
| 开源状态（据主表） | 已开源（以官方仓库 README 为准） |

主表给出的技术定位可压缩为：

> 在物理人体控制器之上学习潜在动作空间，再由高层策略组合潜变量完成目标任务；它把低层自然运动约束与任务学习分离，适合研究可复用技能表示而非直接机器人部署。

阅读时建议抓住三点：**(1) 输入是什么数据或观测；(2) 输出是参考轨迹、策略、数据还是中间件能力；(3) 公开材料能否支撑训练/部署复现。**

### 流程直觉（对照主表叙事）

```mermaid
flowchart LR
  A["上游数据 / 观测 / 配置"] --> B["PULSE"]
  B --> C["下游策略 / 部署 / 评测"]
```

具体模块边界以官方文档为准；本页不替代 README。

## 工程实践

1. **先核入口类型**：若是 GitHub/Gitee 仓库，从 README 的安装、训练与部署章节入手；若是项目页/论文，先确认是否已挂代码或权重。
2. **对齐本体与接口**：人形项目需核对关节顺序、控制频率、观测契约与仿真后端（Isaac / MuJoCo 等）是否与本机栈一致。
3. **按主表定位做消融**：主表强调的可分拆实验切口（例如只换重定向约束、只换部署层）应优先验证，避免一上来全链路重训。
4. **记录开源边界**：若仅有权重、Sim2Sim 或说明文档，不要假设训练管线可复现。

| 检查项 | 建议 |
|--------|------|
| 许可与星标时效 | 以官方仓库页面为准 |
| 支持机器人 / 仿真 | 读 assets 与 task 配置 |
| 真机入口 | 查找 SDK、ROS、ONNX/JIT 导出说明 |

## 局限与风险

- **主表是策展摘要**：细节、指标与许可以一手来源为准；本页只做知识库节点与导航。
- **开源状态可能变化**：标为待发布的项目后续可能放码；已开源仓库也可能拆分或迁移路径。
- **不要与同名论文页混淆**：若本库另有 `paper-*` 深读页，以论文页承载方法细节，本实体页侧重工程入口与选型。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 用户
  participant R as ZhengyiLuo/PULSE
  participant T as 教师跟踪器/数据
  participant D as 潜变量 Decoder
  participant H as 下游任务策略
  U->>R: clone + 按 README 安装
  U->>T: 准备/加载物理跟踪教师
  U->>D: 训练或加载 latent decoder
  H->>D: 任务目标 → 潜变量 z
  D-->>H: 关节动作
```

## 结论

**PULSE 的关键是「把已会跟踪的身体能力压成可调用潜空间」，而不是再训一个更大的逐帧 tracker。**

- 下游应学习输出 z，而不是重新模仿整段参考。
- 所谓通用仍受 SMPL 仿真人与训练动作分布限制。
- 本页同时服务开源主表与论文 P027，勿再平行建页。
- 复现以官方 README 与 arXiv:2310.04582 为准。

## 关联页面

- [humanoid-locomotion](../tasks/humanoid-locomotion.md)
- [reinforcement-learning](../methods/reinforcement-learning.md)
- [PHC](./phc.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)
- [论文总索引导读](../queries/hmi-papers-coverage.md)

## 参考来源

- [固定版本原文核对](../../sources/papers/health-next200-144-pulse-physics.md)

- [PULSE 来源归档](../../sources/repos/pulse-physics.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://github.com/ZhengyiLuo/PULSE)
- [arXiv:2310.04582](https://arxiv.org/abs/2310.04582)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)

## 原文核对：评测口径

表 1 的清洗后 AMASS 测试集为 138 条，PULSE 跟踪成功 97.1%、PHC+ 99.2%；训练集为另一组 11,313 条。

PULSE 和 PHC+ 的严格模仿精度不能等同；VR 控制器试验是另一口径。
