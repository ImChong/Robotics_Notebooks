---
type: entity
project_id: open-robots-glb
title: "Open Robots GLB：30 款开源机器人铰接三维资产与浏览器查看器"
tags: [robotics, urdf, gltf, glb, dataset, simulation, tooling, visualization, codepawl]
status: complete
updated: 2026-12-24
project: https://huggingface.co/spaces/codepawl/open-robots-glb-viewer
code: https://huggingface.co/spaces/codepawl/open-robots-glb-viewer/tree/main
dataset: https://huggingface.co/datasets/codepawl/open-robots-glb
summary: "CodePawl 将 30 个公开 URDF 机器人模型整理为约 88 MB 的 Web GLB 资产，保留活动关节节点、局部轴、限位与动画，提供多层级渲染资源和浏览器查看器；可视化不是完整动力学仿真，离线转换器未见公开。"
related:
  - ./robot-descriptions-py.md
  - ../comparisons/robot-description-catalogs.md
  - ../methods/robot-model-description-workflow.md
  - ../methods/robot-simulation-integration.md
sources:
  - ../../sources/datasets/open-robots-glb.md
  - ../../sources/sites/open-robots-glb-viewer.md
  - ../../sources/repos/open-robots-glb-viewer.md
original:
  - ../../sources/datasets/open-robots-glb.md
  - ../../sources/repos/open-robots-glb-viewer.md
---

# Open Robots GLB：30 款开源机器人铰接三维资产与浏览器查看器

## 一句话定义

CodePawl 整理公开 URDF 机器人模型，以 glTF 2.0 二进制 GLB 封装连杆视觉网格、关节轴心节点、轴向、限位、动画和多级压缩资产，用于跨工具的轻量三维预览与交互，而非直接替代机器人仿真物理描述。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| URDF | Unified Robot Description Format | 上游连杆、关节和物理描述 |
| glTF | GL Transmission Format | 运行时三维场景、网格与动画格式 |
| GLB | Binary glTF | 二进制容器，可自包含网格和纹理 |
| PBR | Physically Based Rendering | 基于物理的视觉材质渲染，不等于动力学 |
| LOD | Level of Detail | 多级网格简化 |
| KTX2 | Khronos Texture 2 | 可保持 GPU 压缩的纹理容器 |
| DoF | Degrees of Freedom | 本资产活动关节节点口径，未必对应真机驱动数 |

## 核心信息

| 字段 | 内容 |
|---|---|
| 发布者 / 机构 | 开源三维资产开发者（CodePawl / An Xuan），基于各机器人描述作者资料 |
| 初始发布 | 2026-11-27，非 12 月 24 日新作 |
| 在线入口 | [官方 Viewer](https://huggingface.co/spaces/codepawl/open-robots-glb-viewer) / [数据集](https://huggingface.co/datasets/codepawl/open-robots-glb) / [上游描述索引](https://github.com/robot-descriptions/robot_descriptions.py) |
| 资产种类 | 9 人形、7 四足、6 机械臂、5 双足、2 移动操作、1 双臂，共 30 |
| 许可 | 每个资产保留各自许可证（17 Apache-2.0、10 BSD-3-Clause、3 MIT）；重制材质作者标为 CC0；查看器代码无独立许可证文件，商用及再分发应逐项核对 |
| 重定向就绪度 | 已有连杆树、活动节点、轴向与限位，可作为运动重定向的可视化参考；没有跨本体关节映射、轨迹或动力学验证，不能直接用于控制策略训练。 |
| 开放范围 | 已发布 GLB、关节 JSON、许可证、Parquet、查看器源文件；未见离线转换器源码或任意 URDF 的在线转换入口 |

## 为什么重要

面向机器人网页图谱、资产管理、关节教学及数字孪生展示时，原始 URDF 往往包含相对路径、不同坐标系和各类 mesh。先转成轻量 GLB，可以使浏览器无需 ROS 环境就读取场景树和材质，并保留明确的运动学交互接口；后端物理仿真仍应使用带质量、惯量、关节约束及执行器模型的本体描述。

## 核心原理与流程总览

依据数据集 README 对已发布离线资产的描述，转换器本身暂无可核实源码：

```mermaid
flowchart TD
  src["上游 URDF 与连杆网格"] --> frame["统一坐标 Y-up 与米制"]
  frame --> pivot["活动关节轴心节点与 extras"]
  frame --> visual["网格处理与 512 px PBR 材质"]
  visual --> tier["Web / KTX2 / LOD / mobile / engine GLB"]
  pivot --> tier
  pivot --> sidecar["关节树 JSON"]
  pivot --> anim["all_joints 动画"]
  anim --> tier
  visual --> collision["独立碰撞 GLB"]
  tier --> viewer["浏览器按需加载与关节预览"]
  sidecar --> verify["独立运动学核查接口"]
  collision --> viewer
```

- 活动关节 extras.robot_joint 保存 type、axis、lower、upper、unit、parent、child 等约定；固定零位与局部变换保存在节点树，独立 JSON 可供其他工具核对。Viewer 直接取 GLB extras，sidecar 不参与该 Viewer 的运行时控制。
- URDF Z-up 转为 GLB Y-up、+Z forward、米制；作者将视觉 mesh 焊接、折角拆分并压缩，重制 PBR 材质，再生成凸碰撞形状和不同 LOD。
- 全库 30 个唯一 ID，含 Unitree H1-2、H2、R1、B2、Go2-W、LimX Oli/Luna/TRON、ANYmal D、IIT ergoCub、Enactic OpenArm v2 等。宣传中的 iCub 是 ergoCub 条目；该包不含 Unitree G1，作者意图与其 Menagerie GLB 包去重。关节计数不可直接作为电机数。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 用户浏览器
  participant UI as index.html
  participant HF as HF Dataset
  participant Loader as GLTFLoader
  participant Render as WebGLRenderer
  U->>UI: 打开 Space
  UI->>HF: fetch metadata.jsonl
  HF-->>UI: 30 条资产记录
  U->>UI: 选择机器人和层级
  UI->>Loader: openInspector / loadAsync
  Loader->>HF: 读取对应 GLB
  HF-->>Loader: GLB 二进制
  Loader-->>UI: scene 与 animations
  UI->>UI: collectJointHandles / AnimationMixer
  U->>UI: 拖动 slider 或播放
  UI->>UI: 修改局部节点变换
  UI->>Render: requestAnimationFrame 绘制
  opt 显示碰撞轮廓
    UI->>Loader: loadCollisionOverlay
    Loader->>HF: 读取独立 collision GLB
    Loader-->>UI: wireframe 场景
  end
```

实际入口是固定 Space 的 index.html；由 MeshoptDecoder、KTX2Loader 解码，由 WebGLRenderer 渲染，非仿真器。旋转关节使用零位四元数乘局部轴角旋转，平移关节在零位姿态中沿轴移动；滑动会暂停第一条预置动画。源代码最多显示 24 个关节滑块，因此 >24 DoF 的模型不是每个关节都可通过当前 UI 单独调节。碰撞 overlay 只跟随全局 Y 旋转，不逐关节同步。

## 文件规格、实验与核对

| 输出层级 | 30 款合计（作者数据） | 用途 |
|---|---:|---|
| web | 88.0 MB | meshopt + WebP，普通浏览器 |
| KTX2 | 95.7 MB | GPU 压缩纹理 |
| LOD1–3 | 93.6 MB | 远景与简化网格 |
| mobile | 36.6 MB | 移动端低细节 |
| engine | 280.9 MB | 不使用 meshopt/量化，面向离线引擎 |
| collision | 7.8 MB | 凸碰撞形状 |

作者称原始资产 762.8 MB，对应 web 88.0 MB，不含其他层级、预览、Parquet 文件，更不表示 GPU 内存占用。作者在 12 个不同三角面数量样本测得 web/KTX2/mobile 显存中位数 16.2/7.6/3.5 MiB；手机测试为桌面 RTX 3060 + CPU 4× 限速及 Fast 4G 模拟，不能视为实体手机 GPU 实测。

作者报告 30×8 层级在 three.js WebGL/WebGPU 和 Crucible 各成功加载/绘制，远程 24×8 项各 192/192。Blender 5.2 对 engine/web/collision 各 30/30；非物理一致性测试。

本次独立核对固定目录的 30 个唯一模型 ID、全部 240 个层级路径、30 个关节 JSON 和 30 个许可证文件存在；对 ANYmal D web GLB（411,684 B）解包 JSON，14 个活动 pivot 的关键字段全部吻合 sidecar，确认 all_joints 动画有 14 通道。进一步解析该模型 sidecar 指向的固定 URDF，确认 12 个腿部关节外另有 inspection payload 的 pan/tilt 两轴。对比 [Robot Description Gallery Online 固定 registry](https://github.com/ImChong/Robot_Description_Gallery_Online/blob/8c8df0b1e4c480b703aa9b46298354bb43e06724/data/robots.json) 的同名模型（另一上游提交）：其 dof=12、moving_joints=14，正说明 14 个活动节点不应直接当成控制策略 14 维动作。未逐机验算 URDF 与 GLB 运动学、不同版本资产一致性，也未运行浏览器渲染或物理仿真。

## 与其他方案对比

- [robot_descriptions.py](./robot-descriptions-py.md) 是按名获取并加载带上游版本的机器人描述，Open Robots GLB 是浏览器友好的衍生资产集。两者上下游互补，不宜把 GLB 用作动力学求解的真值。
- 与 [机器人描述目录选型](../comparisons/robot-description-catalogs.md) 的原始模型入口相比，本包偏向展示和分发，有利于缩短前端资源加载时间。
- 与 [机器人仿真环境集成](../methods/robot-simulation-integration.md) 不同，Viewer 没有物理时间步、接触求解器或执行器命令及反馈接口。

## 工程实践与局限

1. 展示项目可按 web/mobile/engine 层级选择，固定数据集版本与原仓 commit，保留作者及许可证；素材不能当作所有机器人 CAD 或原厂材质的等价替代。
2. 若在 GLB 前端与真实控制系统间映射关节，应核对名称、零位、轴向、单位、限位、fixed/mimic/连续关节处理，明确显示节点与实际驱动 ID 的区别。
3. 几何碰撞形状不自带质量、惯量、接触参数、执行器、传感器或控制环；关节拖动动画不证明动力学可信。需另建物理模型后验证，不以 GLB 渲染通过率代替 Sim2Real 结果。
4. 公开资料完整到资产文件和浏览器 Viewer；原作者未给出可下载的任意 URDF 转换器实现（固定 HF 文件清单未见）。不要把已经转换的 30 款称为网页一键转换任意机器人。
5. 可用 [three.js 示例](https://huggingface.co/datasets/codepawl/open-robots-glb) 中的 GLTFLoader、MeshoptDecoder、KTX2Loader 实现自有浏览器模型加载，完整接口见官方固定源码。

## 关联页面

- [robot_descriptions.py](./robot-descriptions-py.md)：上游描述与版本。
- [机器人描述目录选型](../comparisons/robot-description-catalogs.md)：发现与分发入口。
- [机器人模型描述与资产接入](../methods/robot-model-description-workflow.md)：视觉、运动学、碰撞和惯性分层。
- [机器人仿真环境集成](../methods/robot-simulation-integration.md)：物理闭环与可视化边界。
- [机器人建模与数字孪生纵深路线 Stage 2](../../roadmap/depth-robot-modeling-digital-twin.md)：描述格式与资产管线。

## 参考来源

- [官方资产集、版本和元数据核对](../../sources/datasets/open-robots-glb.md)
- [官方 Viewer 与开放状态](../../sources/sites/open-robots-glb-viewer.md)
- [官方 Viewer 固定源码与运行入口](../../sources/repos/open-robots-glb-viewer.md)

## 推荐继续阅读

- [官方资产 README / 文件](https://huggingface.co/datasets/codepawl/open-robots-glb)
- [官方 Viewer 固定源码](https://huggingface.co/spaces/codepawl/open-robots-glb-viewer/blob/7e66592ceb40dc43499dff45730049674af7e1fe/index.html)
