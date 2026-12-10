---
type: entity
project_id: neoworld-3
tags: [paper, sjtu, world-model, simulation]
status: complete
updated: 2026-12-10
arxiv: "2610.27690"
project: "https://neoworldproject.github.io/Studio/"
code: "https://github.com/NeoWorldProject/NeoWorldStudio"
summary: "用分层场景程序树、并行 GPU 拟合和物理检查构建可编辑的场景；同节点补全 v2 实验、资产和开放边界。"
original: ../../sources/papers/neoworld_3_arxiv_2610_27690.md
sources:
  - ../../sources/papers/neoworld_3_arxiv_2610_27690.md
  - ../../sources/sites/neoworld-3.md
  - ../../sources/datasets/neoworld-10k.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ./dataset-neoworld-10k.md
  - ../tasks/bimanual-manipulation.md
  - ./paper-neoworld-pro.md
code_scope: Studio 与 NeoSDK 当前仅公开说明文档，未公开端到端实现。
---

# NeoWorld-3：从图像到代码定义的物理世界 | From Pixels to Code-Defined Physical Worlds

## 一句话定义

NeoWorld-3 将观测重建为可编辑物体及场景程序，显式保留部件、关节、参数和位姿，再用视觉与物理证据修正。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| USD | Universal Scene Description | 场景及物理数据的交换表示 |
| URDF | Unified Robot Description Format | 刚体、碰撞和关节描述 |
| CEM | Cross-Entropy Method | 从较好候选更新采样分布 |
| RGB-D | Red, Green, Blue and Depth | 颜色与深度的观测 |

## 为什么重要

区别于只重投影视觉相似度的重建，机器人需要可碰撞、能沿关节限位运动的孪生场景。[仿真场景生成](../methods/robot-simulation-scene-generation.md) 和 [双臂操作](../tasks/bimanual-manipulation.md) 因此需要分开验证几何质量、物理一致性及任务闭环。

## 核心原理与方法

- 场景协调器管理视角、身份和共享坐标系，把对象子树分给代理；按可见证据接纳或回退变更。
- 程序暴露可编辑的几何形状参数、部件连接和位姿；NeoSDK 在 GPU 张量孪生中批量拟合轮廓、掩码与深度，之后用原生生成和渲染复核候选。
- NeoMCP 把测量、编辑和修复暴露给代理；网格连通及闭合、关节姿态采样与布局碰撞检查形成第二反馈环。

```mermaid
flowchart LR
  A["视觉与可选深度"] --> B["场景树和对象分工"]
  B --> C["参数化程序"]
  C --> D["GPU 拟合与原生核对"]
  D --> E["网格和关节检查"]
  E -->|发现问题| C
  E --> F["交互资产或孪生场景"]
```

## 工程实践

先验收单位、坐标轴、关节与原生程序输出，再看碰撞、关节组合和任务进度。静态稳定不保证接触力、质量分布或摩擦准确。Studio 与 NeoSDK 固定版本都是文档仓，无公开运行时可画；[NeoWorld-10K](./dataset-neoworld-10k.md) 另有资产发布。

### 源码运行时序图

**不适用**：官方入口 https://github.com/NeoWorldProject/NeoWorldStudio 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 实验与评测

v2 表 2 的 3DCodeBench 报告 Framed IoU 0.7310、闭合面积比例 99.1%；除执行率外，指标在成功执行资产上统计。表 3 选定 PartNet-Mobility 资产的关节类型准确率为 91.45%。表 5 的四项桌面真机任务各 10 布局，成功数为 21/40，两个基线 5/40 与 3/40；没有任务示教，但研究者事先上机打磨过程序，不代表首次上机泛化。

## 对比

[NeoWorld-Pro](./paper-neoworld-pro.md) 是单图 Blender→URDF/USD 加两级物理修复的独立论文；这里采用多视角证据与分层程序树，并另设 MuJoCo 双臂迁移评测。不能拿 Pro 的仿真指标和本论文真机成功率直接对比。

## 结论

- 编辑程序和调连续参数应在同一结构内进行。
- 图像指标、网格闭合和真机任务成功要分别读。
- 数据资产、在线工具和完整实现的开放程度不同。

## 局限

从被动图像难以识别隐藏质心、摩擦、关节极限及不可见结构；采样检查也不能证明全范围无穿模。原文的工作流和线上 [Studio](./neoworld-studio-web.md) 登录入口不等于可自部署训练栈。

## 关联页面

- [仿真场景生成](../methods/robot-simulation-scene-generation.md)
- [NeoWorld-10K](./dataset-neoworld-10k.md)
- [双臂操作](../tasks/bimanual-manipulation.md)
- [NeoWorld-Pro](./paper-neoworld-pro.md)

## 参考来源

- [一手资料：neoworld_3_arxiv_2610_27690](../../sources/papers/neoworld_3_arxiv_2610_27690.md)
- [一手资料：neoworld-3](../../sources/sites/neoworld-3.md)
- [一手资料：neoworld-10k](../../sources/datasets/neoworld-10k.md)

## 推荐继续阅读

先看 [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)，再按任务检查比例、关节、接触和仿真器的可移植性。
