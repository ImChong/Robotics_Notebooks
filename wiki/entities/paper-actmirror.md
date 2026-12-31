---
type: entity
project_id: actmirror
arxiv: "2612.48047"
project: https://bear-ty.github.io/ActMirror_page/
code: https://github.com/bear-ty/ActMirror
tags: [paper, real2sim, hand-object-interaction, reconstruction, agentic-robotics, manipulation, nju]
status: complete
updated: 2026-12-31
summary: "ActMirror 用专用手部估计器与开放编程智能体从单目操作视频恢复可编辑场景、相机及手物轨迹；以独立 Episode 读回与编辑验收分离求解器和复用接口。"
original:
  - ../../sources/papers/actmirror-arxiv-2612-48047.md
sources:
  - ../../sources/papers/actmirror-arxiv-2612-48047.md
  - ../../sources/sites/actmirror-project.md
  - ../../sources/repos/actmirror.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../tasks/manipulation.md
  - ./paper-agentic-real2sim.md
  - ./paper-egohoir.md
---
# ActMirror：从单目操作视频重建可编辑 Real2Sim Episode

[论文 v1](https://arxiv.org/abs/2612.48047v1) · [项目页](https://bear-ty.github.io/ActMirror_page/) · [代码](https://github.com/bear-ty/ActMirror)

## 一句话定义

让手部专家提供可靠初始化，智能体针对每段视频自主编写和修订几何求解程序，交付求解器无关的可编辑场景与同步运动，而不是直接输出机器人策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| Real2Sim | Real to Simulation | 从真实观测生成仿真资源 |
| MANO | Model with Articulated and Non-rigid defOrmations | 参数化手模型 |
| MPJPE | Mean Per-Joint Position Error | 平均关节位置误差 |
| IoU | Intersection over Union | 交并比 |
| IK | Inverse Kinematics | 反向运动学 |

## 为什么重要

手遮住把手时，可信的手与共动物体可限定物体位姿；反过来，杯口的几何能修正单目难辨的腕深度。联合拟合不意味着输出资产绑死，换夹爪或修改场景时仍可使用独立物体轨迹。南京大学 Tianyu Xiong、Yi Lu、Qiu Shen、Xun Cao，2026-12-30 arXiv报告17页（含补充材料）。

## 核心原理

```mermaid
flowchart TD
    V["单目 RGB 内参 时间戳"] --> H["FAH-L 手部初值"]
    V --> A["多模态编程 Agent"]
    H --> A
    A --> S["建模粒度 共动约束 自编求解器"]
    S --> M["相机 手 物体及支撑场景"]
    M --> Q["新视角渲染 网格与接触检查"]
    Q -->|失败与证据| A
    Q --> E["独立可编辑 Episode"]
    E --> R["读回 编辑 时间与接触验收"]
    R --> T["另行配置抓法 碰撞物性和仿真控制器"]
```

- 对共动阶段用物体相对变换 $D_{ab,t}=T_{a,t}^{-1}T_{b,t}$ 约束遮挡目标；保存各物体世界轨迹。抓住杯口的相对接触提供深度信息，但不是从单目唯一识别质量、摩擦或隐藏表面。
- 接触诊断使用手顶点、物体局部表面见证点及距离；用三角面相交补顶点测试漏洞，细时域采样补整数帧遗漏。第一个可播放候选保留，必要时改几何、求解器、测试，而不强行拖动原本准确的手。
- 独立读回与编辑验证检查资产身份、时钟、网格、轨迹和选定根节点修改是否正确传播；几何近接不等于真实触觉、可承力抓取或任务成功。

## 工程实践：接口与验收

| 文件 | 作用 |
|---|---|
| scene.blend | 可编辑几何、相机与动画 |
| scene.json | 坐标、尺度来源、稳定ID、层级与数组映射 |
| motion.npz | 时间戳、相机内外参、手和物体轨迹、接触见证 |
| task.json | 一基含端点阶段、交互、目标与检查 |
| quality.json | 文件哈希、局限及评审证据 |
| preview.mp4 | 快速播放，不作为精准时钟 |

数据单位为米，接触距离毫米；C为OpenCV相机到世界，K为像素内参，t_ns整数纳秒；API帧从1开始、NPZ为0基。物体世界矩阵[N,4,4]，有效掩码[N]，手[N,2]有效性与 manifest 顺序；已包含父级运动，不重复乘层级。把源尺寸、重建假设、实际物性分开记录。CPU合成例子36帧、80mm、19人工接触，Blender4.3.2独立读回及临时编辑成功，未评分、无附加评审。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant A as 独立多模态 Agent
    participant C as ego3r.studio CLI
    participant F as fah_video 可选手部专家
    participant D as delivery.save/load
    participant B as episode_audit.verify 与 Blender
    A->>C: doctor / open 记录源与预算
    A->>F: --model fah --parameters
    F-->>A: seed.npz
    loop 独立编写求解器与验证代码
        A->>A: 依据视频与新视角修改场景
    end
    A->>D: save 写入六文件与哈希
    A->>C: inspect RESULT --blend
    C->>D: load 校验核心契约
    C->>B: 读回整数帧与独立编辑
    B-->>C: 结构检查报告
    C-->>A: 结构及 review 状态
```

`inspect` 不是自动生成场景的入口；进一步的 `audit/seal/pack` 和实际观察记录用于评审，不保证真实物理成功。

## 评测与对比

| 条件 | 结果与口径 |
|---|---|
| HOT3D 10×150帧，2516合格手帧 | FAH-L相机MPJPE21.38→18.27mm；PCK@50 94.93→98.03%，>100mm错误17→0；腕相对8.91→11.38mm变差 |
| 手优先消融 | 原本深度可靠2417手帧新增>50mm错误304→5；物体表面13.15 vs16.42mm |
| 编辑与回放 | 20/20对象（3000对象帧）编辑通过，9/10场景回放通过，1例时钟超2ms |
| 网格碰撞 | 有手优先初稿1123/5037→0/5037相交对（录制时刻）；鼠标单例597四分之一帧无相交；接触时序IoU92.34%、接触区域F1 48.75% |
| 留出视角 | 完整物体轮廓IoU78.49%，射线压平73.60% |
| MuJoCo 四项参数化布局 | 每项49条IK示范、100留出，初态/BC两种岭回归各100/100，近邻25–95；BC每20ms使用仿真状态，只有提杯初始开夹爪 |
| 跨视频重组提杯 | 49轨迹×11视角，3次同100布局99–100%，压平87–90%，官网形状匹配椭圆柱100% |

手优先实验每段80分钟预算、单RTX3090、独立最大推理Agent，平均63.09分钟与455680未缓存输入+输出token。有三个pilot及一个特意选择案例，后续六例固定指导；不是实时算法。移动双Panda对齐杯壶无液体仿真；抓法、碰撞代理、质量和摩擦均另配置，物体自由运行。未验证真机。独立本地合成示例读回及原始测试68通过/23跳过，未复现实验。

## 结论

ActMirror 的价值是把几何和动作拆成可读取、可编辑的数据契约，而不是把视频自动变成完整可执行任务。

- 先验收真实时间、尺度与坐标，再做动作映射和接触测试。
- 同时看相机误差与局部手部误差，别为零穿透牺牲握持几何。
- 独立编辑通过、回放一致、仿真物理成功应分别设门禁。
- 换机器人时保留对象轨迹，重新规划抓法、碰撞及物性并做留出测试。

## 局限与风险

CC BY-NC 4.0 源码不是商用开源许可；FAH、SAM3D、MANO 与数据需独立授权。开放的是重建 Skill、工具/读者、合成例及测试；未发布研究视频重建全量资产、机器人训练/评测完整复现包；全身人体与机器人手重定向计划中。单目尺度/隐藏结构仍不确定；论文报告小样本与经过人工配置的仿真，不是部署真机策略。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md) · [机器人操作](../tasks/manipulation.md)
- [Agentic Real2Sim](./paper-agentic-real2sim.md) · [EgoHOIR](./paper-egohoir.md)
- [Real2Sim 纵深 Stage 3](../../roadmap/depth-real2sim.md)

## 参考来源

- [原论文阅读记录](../../sources/papers/actmirror-arxiv-2612-48047.md)
- [官方项目页](../../sources/sites/actmirror-project.md)
- [固定源码与本地复核](../../sources/repos/actmirror.md)

## 推荐继续阅读

- [Episode v1 坐标与编辑接口](https://github.com/bear-ty/ActMirror/blob/5393d7c7d9bd2e8a44c1913fa4a3c30299e5ef04/.agents/skills/ego3r-reconstruct/references/episode.md)；先运行合成示例，再用授权视频测试独立资产、回放与接触。
