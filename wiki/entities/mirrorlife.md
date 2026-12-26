---
type: entity
project_id: mirrorlife
project: "https://mosi-ai.github.io/MirrorLife/"
code: "https://github.com/Mosi-AI/MirrorLife"
tags: [simulation, robotics, unreal-engine, scene-assets, motion-replay, embodied-ai]
status: complete
updated: 2026-12-26
summary: "MirrorLife 是以 UE5/C++ 驱动的可交互家庭虚拟世界，开放住宅、居民动作和离线 SDK；区分可重用刚体位姿回放、场景物理与尚待实现的统一机器人训练闭环。"
original: ../../sources/repos/mirrorlife.md
sources:
  - ../../sources/repos/mirrorlife.md
related:
  - ../methods/robot-model-description-workflow.md
  - ../methods/engineering-simulation-workflow.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ../methods/robot-simulation-scene-generation.md
---

# MirrorLife：可交互机器人家庭虚拟世界

## 一句话定义

MirrorLife 将一座具备室内外生活交互的虚拟住宅及机器人居民做成 Unreal 工程、浏览器串流试玩与可拆取的几何、动作、物理示例，为家庭机器人场景编辑和可复验交互提供工程素材。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| UE | Unreal Engine | 实时游戏引擎 |
| GLB | GL Transmission Format Binary | 自包含的二进制 glTF 模型与动画格式 |
| USD | Universal Scene Description | 场景描述与资产交换 |
| PBR | Physically Based Rendering | 基于物理的渲染材质 |
| SDK | Software Development Kit | 软件开发工具包 |
| VLA | Vision-Language-Action | 视觉语言动作模型 |

## 为什么重要

漂亮的住宅不一定能支撑机器人训练。该项目能让工程师分别理解视觉场景、几何与碰撞、预录刚体动作、可运行局部仿真和真正闭环策略之间的层级差异。与自动从观测生成场景的 Real2Sim 方法相比，MirrorLife 首先是一套人工制作的可编辑环境及交互原型，不能把它当作已校准真实家庭数字孪生。

## 核心原理

| 层 | 当前公开内容 | 边界 |
|---|---|---|
| 场景 | UE 5.9/C++ 住宅，world.json 布局，rigid.bin 接触，GLB、OpenUSD、PBR 材质 | 静态分包有重叠，不能直接拼全屋 |
| 动作 | 5 套开发版机器人、6 段 60 Hz 刚体世界位姿 RLC1 | 不是关节力矩、观测/动作对或硬件数据 |
| 局部物理 | C++ 乒乓球接触/飞行、巡扫、交互机制 | 六拍独立重建只比较仿真记录 |
| 交互 | UE 游戏、Pixel Streaming 2/WebRTC 浏览器串流 | 浏览器能玩不等于本地提供训练 API |
| 智能体 | 作者规划长期记忆、Agent Harness、VLA 和统一观测动作、并行训练 | 路线目标，未见完整训练闭环发布 |

RLC1 头 16 字节为签名和三个 uint32（部件数、帧数、Hz），每帧按 slot 顺序记录 7 个 float32（厘米单位世界位置 + XYZW 四元数）。给定帧 i、部件 j，偏移为 16 + 28 × (i × parts + j)。源为左手系 Z-up，转换到 glTF 的右手系 Y-up：位置 (x,z,y)/100，旋转 (-qx,-qz,-qy,qw) 再单位化。各部件本身是绝对世界位姿，不做父子链位姿相乘；位置线性插值、最短弧四元数球面插值。

## 流程总览

```mermaid
flowchart LR
  A["住宅原始几何与布局"] --> B["UE 运行时场景"]
  B --> C["碰撞、天气与设备交互"]
  C --> D["游戏或浏览器串流"]
  A --> E["GLB / USD / PBR 开发资产"]
  F["RLC1 记录的刚体位姿"] --> G["坐标转换与动画绑定"]
  E --> H["场景与居民动画 GLB"]
  G --> H
  I["独立 C++ 球路和巡扫"] --> J["离线仿真回归"]
  K["未来机器人训练接口"] -.-> C
```

## 源码运行时序图

下图依据公开 Python 轻量入口；正式 UE 游戏运行时由 Entry 创建 AQilanGameMode/AQilanPawn 后加载住宅，不能与轻量回放混为一谈。

```mermaid
sequenceDiagram
  autonumber
  participant U as Developer
  participant R as replay.py
  participant C as Clip / motion.py
  participant A as animate / glb.py
  participant S as stage.py
  participant V as GLB Viewer
  U->>R: clip / time / slot and assets
  R->>C: Read RLC1 and validate index
  C-->>R: World pose and converted glTF pose
  opt Edit motion
    R->>C: Write or read edited CSV
    R->>A: Bind clip to ordered rigid model nodes
    A-->>U: New animated actor GLB
  end
  U->>S: Room / role and optional actor
  S->>S: Read room GLB and add actor plus camera
  S-->>V: Write new self contained GLB
  Note over S,V: Kettle and scene object state stay static during tea playback
```

## 工程实践

| 发布物 | 作者文档与核验 |
|---|---|
| Windows Beta 1 | 7.47 GB ZIP、18 GB 空间、DX12 Shader Model 6；浏览器串流每次十分钟 |
| UE 工程 | v0.2.0，UE 5.9.0 Windows x64；配套 6.26 GB 下载、6.77 GB 解压，另有原始建模包 |
| 轻量 SDK | 开发数据 v0.1.1；Python 3.10+ 标准库、C++17；全套轻量包约 806.61 MiB；25 件物件、88 组 PBR、29 USD 文件 |
| 地点 | 住宅及庭院约 1,687 平方米，六区 68 视角；作者估算约 80% 环境对象可互动，非独立测得 |
| 资产许可 | 自研代码 Apache-2.0；明确标为自研的资产 CC BY 4.0，第三方、影视、游戏与引擎另核 |
| 复验 | 实际读公开 tea.bin，1021 帧、46 部件，60 Hz；4.1s slot 39 的 glTF 位置 (29.429331, 1.246519, 9.078994) m；SHA-256 与索引一致 |
| 测试 | 9 个运动及 19 个资产工具 Python 测试通过；缺 CMake，使用 g++ 直接编译并执行五个 CMake 测试入口，均退出 0 |
| 球路 | 6 次模拟回球、43 个模拟观测、774 个重建帧；实跑六次落点最大残差 0.365 mm，已知包采样最大残差 0.232 mm；仅复验模拟 |

建议从茶动作单帧和 CSV 修改开始，验证坐标、相邻帧及无覆盖导出。要评估接触操作，还要实际运行物理交互、核对碰撞几何和物体状态；不能只看动画指尖接近壶柄。

## 局限与风险

- 全屋、影视、开发资产几何与居民形象不完全相同。官网所称实机画面是住宅运行展示，不是机器人硬件试验；开发版模型也不是官方机器人 URDF 的等价替代。
- 预录 60 Hz 位姿不代表控制环频率、关节动作跟踪精度或成功率；茶示例不驱动壶、水或灶台。六次球路不是完整机器人控制评测。
- 作者报告停电模拟泵流量 7.32→4.64 L/min、每升多约 4.7 s，快速移杯约洒 24 mL，均为内部场景观察。未提供真实测量校准或跨场景有效性。
- 完整 UE 5.9 工程、外部资产和原始引擎未在本次启动；尚未验证长期记忆、VLA、并行闭环训练、真实机器人部署或 VR/外骨骼输入。

## 关联页面

- [机器人模型描述工作流](../methods/robot-model-description-workflow.md)：区分可视网格和可驱动物理模型。
- [工程仿真工作流](../methods/engineering-simulation-workflow.md)：离线局部物理验证、引擎场景和真实验收。
- [动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)：源位姿、坐标和重定向策略的区别。
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：场景资产生成和可交互运行的分层。
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)：Stage 3 的人工制作场景对照，不声称原型是自动重建孪生。

## 参考来源

- [一手项目与源码归档](../../sources/repos/mirrorlife.md)
- [官网](https://mosi-ai.github.io/MirrorLife/) · [官方 GitHub](https://github.com/Mosi-AI/MirrorLife) · [开发资产](https://huggingface.co/datasets/umiskky/MirrorLife-Assets)

## 推荐继续阅读

先检查 RLC1 坐标、GLB 动画与物件静态状态，再读场景 generation 和 engineering simulation 中关于物理闭环的验收要求。
