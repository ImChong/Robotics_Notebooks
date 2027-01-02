---
type: entity
project_id: hy-world-3
arxiv: "2612.34622"
project: https://3d-models.hunyuan.tencent.com/world/
institutions: [tencent]
authors: [Chenjie Cao, Junta Wu, Xuhui Zuo, Yisu Zhang, Yuning Gong, Zhenwei Wang, Coopers Li, Fan Yang, Hang Cao, Jianchen Zhu, Jiaxin Lin, Jinhao Zhang, Key Zhang, Lifu Wang, Peng He, Pengfei Wang, Penghao Zhao, Rui Chen, Rui Shao, Wangchen Qin, Xiang Yuan, Yi Sun, Yifei Tang, Yifu Sun, Yihang Lian, Yonghao Tan, Yuanbo Peng, Yuxue Yang, Yuyang Yin, Tengfei Wang, Chunchao Guo, Yonglong Tian]
tags: [paper, world-models, 3dgs, spatial-memory, scene-generation, real2sim, blender, tencent]
status: complete
updated: 2027-01-02
summary: "腾讯混元 Hy-World 3 将相机索引新视角生成、参考引导高斯重建、Agent 场景拆分与网格替换组合，输出可探索和编辑的场景。几何质量仍是评测短板，代码与权重未公开。"
original:
  - ../../sources/papers/hy-world-3_arxiv_2612_34622.md
  - ../../sources/sites/hy-world-3.md
sources:
  - ../../sources/papers/hy-world-3_arxiv_2612_34622.md
  - ../../sources/sites/hy-world-3.md
related:
  - ../methods/generative-world-models.md
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/visual-3d-reconstruction.md
  - ./paper-sa-2604-14268-hy-world-2-0-a-multi-modal-world-model-for-recon.md
  - ./paper-worldverse.md
  - ./paper-sceneanything.md
---

# Hy-World 3｜高分辨率、可漫游与可编辑的三维世界

[论文 v2](https://arxiv.org/abs/2612.34622v2) · [项目主页](https://3d-models.hunyuan.tencent.com/world/) · [在线体验（需登录）](https://3d.hunyuan.tencent.com/sceneTo3D)

## 一句话定义

将视觉生成、显式 3DGS 重建和编码 Agent 的对象级编辑连成一套系统，在持久三维底图上逐步扩展空间并生成可独立移动的 mesh 资产，而不是只输出不可拆分的视频。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| 3DGS | 3D Gaussian Splatting | 高斯泼溅场景表示，承担外观渲染 |
| RoPE | Rotary Positional Encoding | 将视频时序位置迁移为相机几何位置 |
| NVS | Novel View Synthesis | 从参考观测合成新视角 |
| AR | Autoregressive | 沿用户相机轨迹自回归合成 |
| UV | U/V Texture Coordinates | 独立物体网格的纹理坐标 |

## 为什么重要

- 对比只生成连续画面的世界模型：以持久的显式场景支撑跨视角重访、编辑与合成。
- 视觉逼真与物理可用不可混淆：项目区分全局碰撞网格、参数化几何代理与可交互物体，提供面向机器人沙盒资产的候选分工。
- Agent 不必从零凭语言编造所有空间关系，可以先构造白盒布局、利用深度和影像约束生成器，再用渲染反馈检查对象放置。

## 流程总览

```mermaid
flowchart TD
  IN["文字 / 一或多张参考图 / 全景"] --> G["Generator：全景 + 透视 / 全景新视角"]
  BOX["可选：编码 Agent 白盒布局与深度"] --> G
  G --> V["有相机条件的视觉观测"]
  V --> R["Reconstructor：前馈位姿、深度、点云、高斯"]
  BOX --> R
  R --> OPT["逐地点参考引导恢复、拼全景及 3DGS 优化"]
  V -->|"外观参考而非像素真值"| OPT
  OPT --> S["可漫游 3DGS + 全局碰撞 mesh"]
  S --> C["Composer：独立背景与前景网格"]
  U["用户编辑意图"] --> C
  C --> P["代理几何约束、Hy3D 网格摆放、渲染检查"]
  P -->|"脚本修订"| C
  P --> E["光影校准与 Blender 导出"]
  S --> AR["持久场景条件 + 相机索引 AR 漫游"]
```

依据论文 Fig.1–4、§2、§4.3–4.4；AR 生成与物理引擎 rollout 不等价。

## 核心机制

1. **从时间到空间位置。** 预训练视频扩散的 temporal RoPE 随训练将位置替换为相机位置和朝向决定的索引。式 (1) 为 p_i=(1−α)t_i+αc_i，其中 α 从 0 逐步变为 1。物理邻近视角有更接近的编码，不因在序列里隔很远就失去重访关联；具体索引归一化、训练调度和推理配置未给出足以逐步复刻的完整实现。超过 1200 帧为内部生成测试。
2. **参考不是像素真值。** 生成视图本身不完全一致，直接随机拟合所有 RGB 可能平均掉高频纹理并产生鬼影。先以前馈高斯初始化，在地点 k 渲染 N 个不重叠透视视角；以邻近生成图作恢复条件，拼成该地点全景；只用恢复后的全景监督多轮优化，再进入下一点。式(2)对应此流程，而非将不一致原始图无条件当作实测标签。
3. **Composer 的编程与验证循环。** 先对齐全景与相机，以深度和参考几何校准尺度；多模态模型分离背景、补全遮挡并提取前景参考。背景重建生成 3DGS/mesh，参数化代理用于支撑与碰撞检查；Hy3D 生成带纹理物体网格，Agent 按轮廓和地标精调平移、旋转、尺度，检查悬浮、穿插。估计光源并把网格阴影投影至高斯区域，最终输出带对象 ID、变换、支撑关系的 Blender 场景。
4. **持久重访。** 场景既可局部增删和补全，也作为自回归新视角生成的空间参考。图14 的两次回访是定性序列，不是轨迹误差统计或机器人部署。

## 源码运行时序图

**不适用：** 截至 2027-01-02，官方 v3 项目页没有公开训练/推理代码、权重或评测数据；上方流程依据报告，不冒充源码调用关系。论文只承诺后续公开游戏代码与整合。前代 HY-World 2.0 已有发布，不能替代此版本实现。

## 工程实践

| 模块 | 建议的验收（工程推论，不是作者实测） |
|---|---|
| 生成和重建 | 留出真实相机与深度；分别测重投影、尺度误差、表面缺失。不把补全的遮挡区域作为已测几何 |
| 编辑拆分 | 验证同一资产 ID、变换、父支撑关系和材质跟随；编辑后检查未修改区域一致性 |
| 仿真代理 | 独立检查碰撞 mesh/代理、重叠、关节限位、质量惯量、摩擦、静/动态接触 |
| 任务层 | 另补充资产 schema、可达目标、初始分布、复位、成功判据与跨场景留出；使用仿真器实测 |

报告中 8K 指全景生成分辨率而非每个网格的精度，也不是所有渲染帧分辨率。在线产品打开后需登录；仅核实公开主页/入口，没有使用账户、生成场景或支付。官网列 TokenHub 入口，未核实具体 v3 API ID、价格及授权。

## 评测

§3 的 200 个场景包含 58% 室外、42% 室内；视觉风格中照片写实占 43.5%。作者委托独立第三方人工评测。全景生成比较同输入成对评分、场景级多数票；3D 探索按五维 1–5 分等权平均。两种协议不能混为成功率。

- 全景总偏好：对 Marble 1.1-Plus 83%，对 Hy-World 2.1 为 94%（整体投票，不是四维胜率平均）。
- 可漫游场景评分（Fig.8，原报告数值）：

| 维度 | Hy-World 3 | Hy-World 2.1 | Marble 1.1-Plus | Lyra 2.0 |
|---|---:|---:|---:|---:|
| 输入遵循 | 3.05 | 2.73 | 2.46 | 1.62 |
| 三维几何质量 | 2.66 | 2.29 | 2.33 | 1.28 |
| 视觉纹理 | 3.08 | 2.57 | 2.61 | 1.38 |
| 空间可探索性 | 3.29 | 3.01 | 3.12 | 1.67 |
| 美学 | 3.27 | 2.95 | 2.82 | 1.56 |
| 综合均分 | 3.07 | 2.71 | 2.67 | 1.50 |

用图表所列两位小数复算四组均值分别为 3.070、2.710、2.668、1.502。Hy-World 3 视觉纹理较 2.1 提升 0.51 分、几何提升 0.37 分，但几何仍低于 3 分中点。未获取评分原始样本、显著性检验或完整基准供独立复现。

## 结论

Hy-World 3 的实质进展是把生成视角、明确三维表示、细粒度编辑和 Agent 编排连起来；可探索资产仍不代表通过机器人仿真验收。

- 设计场景时将相机空间索引与持久几何作为重访锚点。
- 对合成图像使用参考引导，避免把互相矛盾的生成视图直接作为像素真值。
- 分开背景高斯、碰撞代理和可编辑对象网格。
- 编辑后的几何、动力学和任务复位须独立验收。
- 因 v3 未公开实现，当前适合作技术选型与架构比较，而不是开源复现实验清单。

## 局限与风险

- 3D 几何评分仍只有 2.66/5；人评分不是公制误差、接触力或任务成功率。
- 报告未公布完整训练数据、权重、生成时延硬件矩阵、碰撞测试及实机机器人任务统计。场景/游戏示例不是经物理校验的机器人训练场景。
- 官网单个游戏原型总成本低于20元是团队实例，不能作为模型 API 价格、开发项目通用成本或授权依据。

## 关联页面

- [HY-World 2.0](./paper-sa-2604-14268-hy-world-2-0-a-multi-modal-world-model-for-recon.md)：前代系统。
- [WorldVerse](./paper-worldverse.md)：相机位姿 RankRoPE 的独立开放权重对照。
- [SceneAnything](./paper-sceneanything.md)：视频到可编辑 Blender 场景，测量、程序化组件和独立视觉盲评。
- [生成式世界模型](../methods/generative-world-models.md)
- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)

## 推荐继续阅读

- [Real2Sim 纵深 Stage 3](../../roadmap/depth-real2sim.md)：场景孪生与环境验证。先确定每一层的交付物，再选择渲染器和物理求解器。

## 参考来源

- [Hy-World 3 原论文 v2](../../sources/papers/hy-world-3_arxiv_2612_34622.md)
- [官方项目页、在线入口与开放状态核查](../../sources/sites/hy-world-3.md)
