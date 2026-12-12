---
type: entity
tags: [repo, china-embodied-opensource, open-source, project]
status: complete
updated: 2026-12-12
related:
  - ../overview/china-domestic-embodied-opensource-76-companies-technology-map.md
  - ../entities/humanoid-motion-intelligence.md
  - ../queries/china-domestic-opensource-424-coverage.md
project_id: booster-assets
code: https://github.com/BoosterRobotics/booster_assets
original:
  - ../../sources/repos/booster_assets.md
sources:
  - ../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md
  - ../../sources/repos/booster_assets.md
summary: "加速进化 开源项目 booster_assets（本体模型资产）：官方本体模型资产（URDF/MuJoCo XML），供仿真、训练与部署引用…"
institutions:
  - booster
---

# booster_assets

## 一句话定义

**booster_assets** 是 [加速进化](https://github.com/BoosterRobotics) 公开的 **本体模型资产** 开源项目：官方本体模型资产（URDF/MuJoCo XML），供仿真、训练与部署引用

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SDK | Software Development Kit | 真机控制与状态读取接口 |
| RL | Reinforcement Learning | 强化学习训练与策略优化 |
| VLA | Vision-Language-Action | 视觉–语言–动作统一策略 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机 |
| URDF | Unified Robot Description Format | 机器人描述与仿真资产 |

## 为什么重要

- 收录于 [国内具身智能开源全景（76 家 · 424 项）](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md) 的 **第一层** 分组。
- 与 [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md) 同源策展；本页为 **独立详情节点**，便于从公司清单跳到机制与入口说明。

## 核心原理

| 字段 | 内容 |
|------|------|
| 机构 | 加速进化 |
| 类别 | 本体模型资产 |
| 官方组织 | https://github.com/BoosterRobotics |

### 项目流程图

依据 [BoosterRobotics/booster_assets](https://github.com/BoosterRobotics/booster_assets) 仓库 README 与目录结构：

```mermaid
flowchart LR
  PKG["pip install -e . (pyproject.toml)"] --> PY["src/booster_assets/motions.py (K1/T1/T2_JOINT_NAMES)"]
  REPO["Booster Assets 仓库资产"] --> ROB["robots/ 本体模型"]
  REPO --> MOT["motions/ 50 Hz 重定向 CSV (7 维根位姿 + 关节弧度)"]
  ROB --> K1["K1/: 22 DoF (URDF/XML) 与 Locomotion (URDF)"]
  ROB --> T1["T1/: 23 DoF / Locomotion (URDF/XML) 与 29 DoF (URDF)"]
  ROB --> T2["T2/: T2_31dof (URDF/XML)"]
  PY --> ALIGN["按关节顺序映射运动轨迹到模型"]
  MOT --> ALIGN
  K1 --> ALIGN
  T1 --> ALIGN
  T2 --> ALIGN
```

## 工程实践

- 加载同一机型的模型文件与关节顺序表，先比对自由度、关节名称、零位方向和单位。不要把 T1 的 23 轴顺序用于 T1 29 轴变体。
- 轨迹一行前七列是根位置与 xyzw 四元数，余下为关节弧度；仓库当前示例为 50 Hz。MuJoCo 自由关节通常使用 wxyz，因此送入仿真前显式核对重排与坐标约定。

## 源码运行时序图

以下时序图基于仓库中 `pyproject.toml` 与 `src/booster_assets/motions.py` 的实际内容编写；本仓库为纯静态资产与关节顺序常量定义包，不包含独立 CLI 或仿真控制循环函数：

```mermaid
sequenceDiagram
  participant Caller as 上游仿真或训练脚本
  participant Pip as pip / setuptools.build_meta (pyproject.toml)
  participant Mod as src/booster_assets/motions.py
  participant Assets as robots/ (URDF, XML) 与 motions/ (CSV)

  Caller->>Pip: python3 -m pip install -e .
  Pip-->>Caller: 按 pyproject.toml 构建元数据安装 booster_assets 可编辑包
  Caller->>Mod: 导入 K1_JOINT_NAMES, T1_JOINT_NAMES, T2_JOINT_NAMES
  Mod-->>Caller: 返回 22 / 23 / 31 个关节名称列表 (无运行时函数调用)
  Caller->>Assets: 读取所选模型与对应动作 CSV
  Assets-->>Caller: 返回本体描述文件与 50 Hz 重定向轨迹帧 (前 7 列根位姿 + 关节弧度)
```

## 局限与风险

- 这是一套资产与常量，不是运动控制器或动作质量基准。不要把 README 里的 URDF 和 MuJoCo XML 支持扩展成 USD 已提供。
- 关节表数量与标准本体配置对应，不能替代每个变体的自由度检查；本次未运行或验收硬件。

## 关联页面

- [国内具身开源全景技术地图](../overview/china-domestic-embodied-opensource-76-companies-technology-map.md)
- [HMI 开源项目主表导读](../queries/hmi-opensource-projects-coverage.md)
- [Humanoid Motion Intelligence](../entities/humanoid-motion-intelligence.md)

- [机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：了解连杆、关节和模型资产。
- [机器人软件系统集成](../methods/robot-software-integration.md)：对照模型在软件工具链中的接入。

## 参考来源

- [booster_assets 源码归档](../../sources/repos/booster_assets.md)（<https://github.com/BoosterRobotics/booster_assets>）

- [国内具身智能开源全景（微信公众号）](../../sources/blogs/wechat_embodied_station_domestic_opensource_panorama_2026-09-06.md)

## 推荐继续阅读

- [加速进化 官方组织](https://github.com/BoosterRobotics)

## 一手源码核对（2026-12-12）

本页使用 [固定提交 `12a97516`](https://github.com/BoosterRobotics/booster_assets/tree/12a97516f57469078707afb587a5f84c1cb110d1)；许可证为 BSD-3-Clause。代码与依赖范围详见归档，未运行。
