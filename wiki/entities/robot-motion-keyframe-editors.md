---

type: entity
tags: [tooling, motion-editing, keyframes, urdf, mujoco, imitation-learning, data-pipeline, nvidia, stanford]
status: complete
updated: 2026-12-10
related:
  - ./blender.md
  - ./mujoco.md
  - ./project-instinct.md
  - ./generative-motion-rig.md
  - ./paper-apollo-blender.md
  - ../concepts/motion-retargeting-pipeline.md
  - ../../roadmap/depth-motion-retargeting.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
sources:
  - ../../sources/repos/cyoahs-robot-motion-editor.md
  - ../../sources/repos/stanford-tml-robot-keyframe-kit.md
  - ../../sources/repos/project-instinct-robot-motion-editor.md
original: ../../sources/repos/cyoahs-robot-motion-editor.md
summary: "三条互补的「机器人参考运动 / 关键帧」编辑链路：浏览器内 URDF+CSV（cyoahs）、MuJoCo MJCF+物理+Viser（Stanford robot_keyframe_kit）、Flask+URDF+NPZ（Project Instinct），分别服务日志后处理、仿真内关键帧编排与学习数据曲线修整。"
---

# 机器人关键帧与运动编辑工具（选型入口）

本页把三条 **公开仓库** 上的运动编辑工具放在一起对照：它们都解决「已有轨迹 / 姿态序列 → 人工修正 → 再导出」的问题，但 **绑定仿真栈、文件格式与是否纯前端** 差异很大，选型时应先确定下游是 **真机 CSV**、**MuJoCo qpos** 还是 **NumPy 归档**。

## 一句话定义

**示教或跟踪产物的工程后处理**：在 **URDF 可视化** 或 **MuJoCo 场景** 里对关键帧与连续轨迹做增删改、平滑与重采样，再把数据送回模仿学习、跟踪奖励或部署脚本。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| URDF | Unified Robot Description Format | 统一机器人描述格式 |
| MuJoCo | Multi-Joint dynamics with Contact | 接触丰富的刚体物理仿真引擎 |
| MJCF | MuJoCo XML Format | MuJoCo 的模型与场景描述格式 |
| IK | Inverse Kinematics | 满足末端/姿态约束求解关节角的运动学逆解 |
| QP | Quadratic Programming | 将 WBC/控制问题写成二次规划的标准求解形式 |
| Retargeting | Motion Retargeting | 将人体/动物动作映射到目标机器人骨架 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |

## 为什么重要

- **模仿学习与行为克隆** 常见路径是「遥操作 / 跟踪 / 重定向 → 离线修整 → 训练」；没有趁手编辑器时，团队往往用自写脚本改 NPZ/CSV，**可重复性与协作成本高**。
- **三类工具覆盖不同栈**：纯静态站适合不外发数据；MuJoCo 集成路径适合要与 **接触 / IK / 物理步进** 对齐的编排；Flask+NPZ 路径贴近 **Project Instinct** 一类研究代码产出的数组约定。

## 核心机制：三条工具对照

| 维度 | [cyoahs/robot_motion_editor](https://github.com/cyoahs/robot_motion_editor) | [Stanford-TML/robot_keyframe_kit](https://github.com/Stanford-TML/robot_keyframe_kit) | [project-instinct/robot-motion-editor](https://github.com/project-instinct/robot-motion-editor) |
|------|----------------|---------------------|------------------------|
| **运行形态** | 纯浏览器（可托管静态页） | Python 桌面 / 服务器，`keyframe-editor` CLI | 本地 `python app.py` 启 Flask + 浏览器 |
| **机器人描述** | URDF + mesh 文件夹 | MJCF（推荐 `scene.xml`） | `static/` 下 URDF + mesh |
| **主要交换格式** | Unitree / Seed **CSV** | **joblib + LZ4** pickle（含 `qpos`、速度、site 位姿等） | **`joint_pos` / `base_pos_w` / `base_quat_w`** 的 NPZ |
| **物理与 IK** | 质心 + 支撑多边形等 **运动学可视化** | **全 MuJoCo 步进** + **Mink** QP IK | README 未宣称仿真步进；以后端读写 NPZ 为主 |
| **许可** | MIT | MIT | 以仓库 `LICENSE` 为准（README 未复述） |

## 数据流总览（主干）

```mermaid
flowchart LR
  subgraph cyoahs["cyoahs（浏览器）"]
    U1[URDF 目录]
    C1[CSV 轨迹]
  end
  subgraph rkk["robot_keyframe_kit"]
    X[MJCF scene]
    L[LZ4 运动包]
  end
  subgraph pie["PI motion editor"]
    U2[static URDF]
    N[npz 数组]
  end
  U1 --> C1
  X --> L
  U2 --> N
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant A as 浏览器用户
  participant B as RobotKeyframeEditor
  participant C as 机器人模型
  participant D as 轨迹文件
  A->>B: 加载模型并编辑关节状态
  B->>C: 更新三维姿态预览
  A->>B: 记录关键帧并设置帧率
  B->>B: 生成轨迹采样
  A->>B: 选择导出
  B->>D: 构造并下载轨迹数据
```

以 cyoahs 的网页编辑器为例。另两套编辑器有各自的输入与导出格式。

> 核对依据（2026-12-07）：[`cyoahs/robot_motion_editor@48ee549e`](https://github.com/cyoahs/robot_motion_editor/tree/48ee549e25042c9d4859139ef4ddb03f7b332701) 的 [`README.md`](https://github.com/cyoahs/robot_motion_editor/blob/48ee549e25042c9d4859139ef4ddb03f7b332701/README.md)、[`src/main.js`](https://github.com/cyoahs/robot_motion_editor/blob/48ee549e25042c9d4859139ef4ddb03f7b332701/src/main.js)、[`src/baseController.js`](https://github.com/cyoahs/robot_motion_editor/blob/48ee549e25042c9d4859139ef4ddb03f7b332701/src/baseController.js)。

## 工程实践与选型提示

- **已有 Unitree 风格日志或 Seed CSV**：优先考虑 **cyoahs** 的双视口与 CSV 互转；注意其强调 **无上传** 的隐私模型。
- **工作流已锚在 MuJoCo / Menagerie**：**robot_keyframe_kit** 提供 **镜像关节、机构检测、地面注入与 timed keyframe 序列**，并给出论文引用格式（见源文件）。
- **仓库内策略导出已是 NPZ 且需拖拽曲线**：**Project Instinct** 编辑器与 [Project Instinct](./project-instinct.md) 研究栈同源，适合作为 **NPZ 曲线编辑** 的默认参照实现。

## 局限与边界

- 三条工具链均面向 **运动学/关键帧后处理**，不替代动力学一致性精炼或真机部署前的安全校验。
- 格式与仿真栈强绑定（CSV / joblib+LZ4 / NPZ），跨栈复用仍需编写转换脚本。

## 关联页面

- [LZ4](./lz4.md) — Stanford 链 **joblib + LZ4** 运动包所用压缩库
- [MuJoCo](./mujoco.md) — MJCF 与物理引擎上下文
- [Project Instinct](./project-instinct.md) — 同源组的公开研究与工具入口
- [Motion Retargeting Pipeline](../concepts/motion-retargeting-pipeline.md) — 重定向或跟踪之后的手工修整在流水线中的位置
- [动作重定向纵深路线 Stage 4](../../roadmap/depth-motion-retargeting.md) — 本页三条编辑链路与开源重定向器一起构成的工具链选型阶段
- [Manipulation](../tasks/manipulation.md) — 操作任务里关键帧式示教与数据后处理
- [Teleoperation](../tasks/teleoperation.md) — 上游人类演示采集
- [Blender（DCC 绑定/动画/BVH 上游）](./blender.md) — 通用网格与骨骼编辑；与本页三条 **机器人专用** 编辑器互补串联
- [APOLLO Blender](./paper-apollo-blender.md) — 改的是 **出版画面**（URDD→Cycles），不是 CSV/MJCF/NPZ 训练数据
- [Generative Motion Rig（Disney）](./generative-motion-rig.md) — 艺术家端 Blender generative keyframing（闭源；对照而非替代本页工具）
- [Scheduled Inpainting / GME](./paper-scheduled-inpainting-gme.md) — 生成式 prior 下的 MoCap stitch/extend（闭源；对照本页确定性编辑）

## 推荐继续阅读

- [cyoahs 在线演示](https://motion-editor.cyoahs.dev) — 静态托管实例（以官方可用性为准）
- [robot_keyframe_kit 视频教程（YouTube）](https://www.youtube.com/watch?v=ZoRK3STKsd0) — README 嵌入的官方教程
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) — Stanford 工具 README 推荐的示例模型来源

## 参考来源

- [sources/repos/cyoahs-robot-motion-editor.md](../../sources/repos/cyoahs-robot-motion-editor.md)
- [sources/repos/stanford-tml-robot-keyframe-kit.md](../../sources/repos/stanford-tml-robot-keyframe-kit.md)
- [sources/repos/project-instinct-robot-motion-editor.md](../../sources/repos/project-instinct-robot-motion-editor.md)
