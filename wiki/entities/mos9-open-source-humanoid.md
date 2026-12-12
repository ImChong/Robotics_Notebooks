---
type: entity
tags: [sim2real, tooling, deployment, hmi-opensource-table, repo, linux-foundation]
status: complete
updated: 2026-12-12
summary: "MOS9 开源人形机器人：机械STEP与电气工程、SocketCAN电机驱动、机器人IPC、GMR重定向、Isaac Lab AMP训练、MuJoCo验证及运行部署分布在配套仓库中。它提供RoboCup Kid-Size人形从本体设计到策略上机的工程参照，而非单一运…"
related:
  - ../concepts/sim2real.md
  - ../entities/isaac-lab.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/hmi-opensource-projects-coverage.md
sources:
  - ../../sources/repos/last500-20261212-0071-mos9-open-source-humanoid.md
  - ../../sources/repos/mos9-open-source-humanoid.md
  - ../../sources/repos/humanoid-motion-intelligence.md
original: ../../sources/repos/last500-20261212-0071-mos9-open-source-humanoid.md
---

# MOS9 开源人形机器人

[MOS9 开源人形机器人](https://github.com/THMOS2025/MOS-9-Open-Source-Humanoid-Robot) 收录于具身智能研究室 [开源项目主表](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md) 的「工程与实机部署」分组，是本库为该入口建立的独立详情节点。

## 一句话定义

机械STEP与电气工程、SocketCAN电机驱动、机器人IPC、GMR重定向、Isaac Lab AMP训练、MuJoCo验证及运行部署分布在配套仓库中。它提供RoboCup Kid-Size人形从本体设计到策略上机的工程参照，而非单一运控算法基线。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MOS9 | MOS9 | MOS9 开源人形机器人 相关缩写，详见正文 |
| Sim2Real | Simulation to Real | 仿真到真机部署主线 |
| RL | Reinforcement Learning | 训练与评测常用框架 |
| API | Application Programming Interface | 仿真/中间件编程接口 |

## 为什么重要

- **主表工程定位清晰**：该条目被放在「工程与实机部署」下，说明它服务的是这条人形运动智能问题链上的具体环节，而不是泛泛的链接收藏。
- **可对照开源边界**：主表已概括其可复现范围（训练/推理/部署或仅方法页）；选型时应先读本页「开源状态」，再回官方 README / 项目页核对许可证与平台支持。
- **便于知识库交叉引用**：独立节点让路线图、对比页与 ingest 日志可以稳定链接，避免只在策展列表里「点名」却无法下钻。

## 核心原理

### 在技术路线中的位置

| 字段 | 内容 |
|------|------|
| 主表分组 | 工程与实机部署 |
| 官方入口 | https://github.com/THMOS2025/MOS-9-Open-Source-Humanoid-Robot |
| 开源状态（据主表） | 已开源（以官方仓库 README 为准） |

主表给出的技术定位可压缩为：

> 机械STEP与电气工程、SocketCAN电机驱动、机器人IPC、GMR重定向、Isaac Lab AMP训练、MuJoCo验证及运行部署分布在配套仓库中。它提供RoboCup Kid-Size人形从本体设计到策略上机的工程参照，而非单一运控算法基线。

阅读时建议抓住三点：**(1) 输入是什么数据或观测；(2) 输出是参考轨迹、策略、数据还是中间件能力；(3) 公开材料能否支撑训练/部署复现。**

### 流程直觉（对照主表叙事）

```mermaid
flowchart LR
  A["上游数据 / 观测 / 配置"] --> B["MOS9 开源人形机器人"]
  B --> C["下游策略 / 部署 / 评测"]
```

具体模块边界以官方文档为准；本页不替代 README。

## 源码运行时序图

**不适用**（当前主入口仓库 `THMOS2025/MOS-9-Open-Source-Humanoid-Robot` 为生态聚合 hub，仓内不包含可运行的训练、推理或控制部署源码）。

- **已核查仓库证据（`THMOS2025/MOS-9-Open-Source-Humanoid-Robot` `main` 分支全量文件树）**：仅包含 `README.md`、`repos.yaml`、`scripts/clone_repos.sh`、`assets/images/mos92front.JPG` 及社区治理文档（`LICENSE`、`CONTRIBUTING.md`、`CODE_OF_CONDUCT.md`、`SECURITY.md`、`.github/`）。其中唯一脚本 `scripts/clone_repos.sh` 仅按 `repos.yaml` 拉取 9 个独立子仓库（`MOS9-hardware`、`mos9-deploy`、`robot-ipc`、`MOS9-AMP`、`botong-joystick`、`imu-n200`、`MOS-GMR`、`encos-driver`、`MOS-MatLab-Simulation`）。
- **下游可运行代码去向（仅作索引说明）**：核对 `repos.yaml` 中同组织子仓可见，AMP 策略训练与 MuJoCo sim2sim 脚本（`scripts/amp_rsl_rl/train.py`、`scripts/amp_rsl_rl/play.py`、`scripts/mos9_amp_sim2sim_mujoco.py`）位于 `THMOS2025/MOS9-AMP`，而基于 `robot-ipc` 的实机策略控制器（`controller/mos9_policy_ipc_controller.py`、`scripts/mos9_amp_deploy.py`）位于 `THMOS2025/mos9-deploy`；本节点仅对应顶层入口仓。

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

## 关联页面

- [GMR 动作重定向](../methods/motion-retargeting-gmr.md) — 了解训练前怎样把参考运动映射到 MOS9 的关节结构。
- [人形足球](../tasks/humanoid-soccer.md) — 从 RoboCup Kid-Size 任务理解本体和控制栈的使用场景。
- [sim2real](../concepts/sim2real.md)
- [isaac-lab](../entities/isaac-lab.md)
- [Humanoid Motion Intelligence](./humanoid-motion-intelligence.md)
- [开源主表覆盖索引](../queries/hmi-opensource-projects-coverage.md)

## 参考来源

- [一手原文核对](../../sources/repos/last500-20261212-0071-mos9-open-source-humanoid.md)：MOS-9 顶层仓用于串联机械、电气和部署子仓，许可证和构建材料需按实际复现的子仓核对。

- [MOS9 开源人形机器人 来源归档](../../sources/repos/mos9-open-source-humanoid.md)
- [Humanoid Motion Intelligence 仓库归档](../../sources/repos/humanoid-motion-intelligence.md)
- [开源项目主表（上游）](https://github.com/RealXiaoze/humanoid-motion-intelligence/blob/main/%E8%AE%BA%E6%96%87%E4%B8%8E%E9%A1%B9%E7%9B%AE/%E5%BC%80%E6%BA%90%E9%A1%B9%E7%9B%AE%E4%B8%BB%E8%A1%A8.md)

## 推荐继续阅读

- [官方入口](https://github.com/THMOS2025/MOS-9-Open-Source-Humanoid-Robot)
- [Humanoid Motion Intelligence 知识库实体页](./humanoid-motion-intelligence.md)
