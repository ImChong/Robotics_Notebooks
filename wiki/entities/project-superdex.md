---
type: entity
project_id: project-superdex
project: https://projectsuperdex.com/
code: https://github.com/facebookresearch/project_superdex
repository_owner: facebookresearch
tags: [entity, simulator, manipulation, dexterous, contact-rich, reinforcement-learning, teleoperation, meta, meta-ai, open-source]
status: complete
updated: 2026-12-28
related:
  - ../concepts/contact-rich-manipulation.md
  - ./dexbench.md
  - ./robocasa.md
  - ./maniskill2.md
  - ./xr-teleoperate.md
  - ../tasks/manipulation.md
  - ../methods/reinforcement-learning.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./isaac-lab.md
  - ./mujoco-playground.md
  - ../methods/ppo.md
sources:
  - ../../sources/repos/project-superdex.md
  - ../../sources/sites/projectsuperdex-com.md
original: ../../sources/repos/project-superdex.md
summary: "Meta 接触优先物理仿真、机器人 SDK、Recorder、Studio、CPU 强化学习 Lab beta 和 UE5 Teleop 统一平台；v1.2.0 发布 61 个示例实验配置。"
---

# Project SuperDex

## 一句话定义

针对多指灵巧与软体接触的统一机器人研究平台；v1.2.0（2026-12-18）让声明式任务、C++ 仿真和 CPU 策略训练、遥操作与评估形成同一工具链。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 强化学习 |
| PPO | Proximal Policy Optimization | 策略优化 |
| DAgger | Dataset Aggregation | 用教师指导学生训练 |
| MDP | Markov Decision Process | 任务抽象 |
| OSC | Operational Space Control | 操作空间控制 |
| IK | Inverse Kinematics | 逆运动学 |
| VR | Virtual Reality | 虚拟现实遥操作 |

## 核心信息

Meta Reality Labs Research（Meta），[v1.2.0 发布](https://github.com/facebookresearch/project_superdex/releases/tag/v1.2.0)；第一方 Apache-2.0。

| 模块 | 功能 |
|---|---|
| Physics | 自研接触优先物理引擎，软体、薄壳、刚体、杆与关节摩擦 |
| Robotics | 机器人组合、控制器、传感器、执行器 |
| Recorder | Rerun 记录、播放与恢复 |
| Studio | 桌面 CAD/机器人资产、场景编辑和验证 |
| Lab（beta） | JSON任务、C++ Collector、PPO / DAgger→PPO、评估 |
| Teleop | 发布 Unreal Engine 5 项目及插件，虚拟/实体遥操作工具；Quest3 端侧为实验特性 |

## 为什么重要

接触主导操作不仅依赖学习算法，还依赖软指尖、摩擦、传感器时序和观测/动作配置的正确性。一体化资产和控制规范可减少更换训练、遥操作及评估环境时的差异，但不代表 Sim2Real 已经完成。

## 核心机制与流程总览

```mermaid
flowchart TD
  A["CAD 与机器人描述"] --> B["Studio 资产和场景"]
  B --> C["Physics 和 Robotics"]
  D["任务及学习 JSON 规格"] --> E["Lab C++ Collector"]
  C --> E
  E --> F["Python PPO 或 DAgger 后 PPO"]
  F --> E
  F --> G["可保存策略"]
  G --> H["superdex_eval"]
  C --> I["UE5 Teleop 和 Recorder"]
  I --> J["回放与数据采集"]
```

Lab 按 MDP 结构在 JSON 配置观察、动作、奖励、事件、终止和课程，C++ 负责仿真、控制、DR、重置与采样；Python RSL-RL 更新，`--device cuda` 仅将算法更新移到 GPU，不将物理引擎移到 GPU。旧 Gymnasium 实现保留为 SuperDex Gym。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant E as superdex-train entry
  participant T as trainer
  participant C as C++ Collector
  participant R as common.run Runner
  participant P as PPO 或 DAgger 算法
  participant V as superdex_eval
  E->>T: 解析 lab 和 learn
  T->>C: 创建 Collector 及 EnvSpec
  T->>R: 初始化 Runner 和算法
  loop 训练迭代
    R->>C: 交接策略和 globals
    R->>C: start_window
    C-->>R: pop_event 生成 Window
    R->>P: algorithm.learn
    P-->>R: 更新网络和指标
  end
  R->>V: 导出 superdex_policy
  V-->>R: 独立固定 episode 评估
```

对应固定 tag entry.py、trainer.py、common/run.py 和 C++ eval app（最后导出后可独立使用 eval，并非必然同步调用）。

## 工程实践

- `pip install superdex-lab superdex-learning`，另外下载仓库 assets、设 SUPERDEX_ASSETS_PATH，选择 `.superdex_lab` 和可选 `.superdex_learn`；`superdex-train` 提供并发环境、线程、训练迭代，保存 .pt/.json/.superdex_policy。采用可信配置，类名字段能导入 Python 代码。
- 发布清单 **61 labs / 15任务目录**（实际核对），仓库追踪151个 .superdex_lab 文件；41条发布 recipe（36个独立 train，5个 train_from）。原始静态测试5/5通过；未完成完整原生构建/策略训练。DAgger 教师专家策略不随发行，需要按清单先训练。
- 新硬件模型 Wuji Hand2.2、I2RT YAM、Dexmate DexS、Tianji PRO/M6、Allegro V5软/刚性指尖；G1 增加 render models（不可视为真机控制验证）。OSC_V3/JSC_V3/diff-IK 可共享单一 JSON controller 规格，在支持的 ROS2 机器人上复用仍须接口、时序、限位及安全校验。
- 物理引擎默认休眠静止岛，新增 shell actor 主 API，静止判据默认0.2s；接触过滤及相关 mesh/recorder 格式更新，需要重新核查旧场景兼容。作者给出不同场景6–50%加速，部分约2倍；不可代替统一硬件基准。
- Python 标准 GIL CPython3.12+（abi3），Linux/Windows x86_64、macOS ARM（Lab wheel macOS14+）；UE5.5 Windows、Quest3 实验 UE5.8；Lab native single precision。Recorder/视频/浏览器嵌入可能需要独立组件及 CMake 构建。

## 与相关栈的对照

| 平台 | 核心用途 |
|---|---|
| SuperDex | 接触优先仿真、灵巧资产、统一控制与 CPU RL |
| MuJoCo / Isaac Lab | 通用物理与各自并行训练生态，硬件/任务性能应实测 |
| DexBench | 工业真机规格与评测，而非同一仿真平台 |
| RoboCasa / ManiSkill2 | 泛化操作任务基准，不能简单用不同场景 FPS 互比 |

## 局限与风险

- Lab beta，官方测试环境未经 Sim2Real 验证，Teleop 已发布并不代表示例策略普遍适用真机。
- 无统一已验证策略成功率或公开工业真实任务榜；训练 recipe 不是发布权重或训练重现结果。
- 第一方 Apache-2.0、资产和文档通常 CC-BY-4.0，独立可选 mesh CLI GPLv3，部分第三方组件/资产非商业或学术限定；各组件许可独立。
- 软体摩擦、休眠与接触不应仅从速度数字推断精度；旧场景检查 self-contact 和静置条件，再验证力/形变与真实数据。

## 关联页面

- [Contact-Rich Manipulation](../concepts/contact-rich-manipulation.md)
- [DexBench](dexbench.md)、[RoboCasa](robocasa.md)、[ManiSkill2](maniskill2.md)
- [XR Teleoperate](xr-teleoperate.md)、[Manipulation](../tasks/manipulation.md)
- [强化学习](../methods/reinforcement-learning.md)、[PPO](../methods/ppo.md)
- [Isaac Lab](isaac-lab.md)、[MuJoCo Playground](mujoco-playground.md)
- [具身评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)

## 参考来源

- [Project SuperDex 仓库及发布核查](../../sources/repos/project-superdex.md)
- [Project SuperDex 官网与文档](../../sources/sites/projectsuperdex-com.md)

## 推荐继续阅读

- [项目主页](https://projectsuperdex.com/)
- [v1.2.0 Release](https://github.com/facebookresearch/project_superdex/releases/tag/v1.2.0)
- [SuperDex Lab 文档](https://projectsuperdex.com/lab/docs/overview/)
