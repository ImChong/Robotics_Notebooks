---
type: entity
project_id: xiaomi-robotics-u1
arxiv: "2612.01730"
project: https://robotics.xiaomi.com/xiaomi-robotics-u1.html
code: https://github.com/XiaomiRobotics/Xiaomi-Robotics-U1
date: 2026-12-02
updated: 2026-12-04
status: complete
tags: [paper, xiaomi, xiaomi-robotics, multiview, autoregressive, data-augmentation]
summary: "34B 自回归模型，可按机器人状态生成头部和双腕三视图，或按指令同步编辑三路图像；生成观测用于离线增强 XR-1，不输出动作。"
original:
  - ../../sources/papers/xiaomi_robotics_u1_arxiv_2612_01730.md
sources:
  - ../../sources/papers/xiaomi_robotics_u1_arxiv_2612_01730.md
  - ../../sources/sites/xiaomi-robotics-u1.md
  - ../../sources/repos/xiaomi-robotics-u1.md
related:
  - ./xiaomi-robotics-u0.md
  - ./xiaomi-robotics-1.md
  - ../methods/generative-data-augmentation.md
  - ../methods/generative-world-models.md
  - ../../roadmap/depth-wam.md
---

# Xiaomi-Robotics-U1：具身多视角生成与编辑 | Controllable Multi-View Generation and Editing for Embodied Intelligence

## 一句话定义

Xiaomi-Robotics-U1 是小米的 34B 自回归视觉生成模型：从机器人状态生成头部和双腕三路图像，或按同一指令编辑已有三路图像，供离线策略训练使用。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| AR | Autoregressive | 条件输入与视觉输出用同一序列建模 |
| GRPO | Group Relative Policy Optimization | 用同组生成结果相对奖励优化编辑器 |
| MVC | Multi-View Consistency | 检查变更是否在不同视图的可见范围内一致 |
| OOD | Out of Distribution | 训练分布外的随机仿真环境或真机场景布局 |

## 为什么重要

单路改图容易在另外两路留下相互矛盾的物体与光照。把三路影像放入同一个生成流程，可以扩增已有示范的视觉变化，同时保留动作监督；前提是编辑没有改变动作该接触的位置或任务目标。

## 核心信息

| 项 | 内容 |
| --- | --- |
| 机构 | 小米机器人（Xiaomi Robotics） |
| 论文 | arXiv 2612.01730v2，2026-12-02 |
| 观测接口 | 头部、左腕、右腕；生成模式用机器人类型、双臂末端及夹爪状态、工作区/物体/光照/背景描述 |
| 编辑接口 | 保形迁移、替换、添加、移除、空间移动；并非任意编辑都能沿用原动作 |

## 核心机制

1. 从观测编辑、状态条件生成和通用 T2I/X2I 中共训，使用视觉分词器在统一自回归目标下预测图像 token，不使用专门的扩散去噪器。编辑数据包含教师生成、仿真重渲染以及自蒸馏样本；后训练用视觉语言模型按指令、保留、视角一致性、图像质量与物理合理性评价 GRPO 候选。
2. ScanAR 首行先逐 token 生成，再以行内可见的掩码重编码首行；随后一轮预测下一整行，按行自回归。论文把 32×32 视觉网格的推进量从 1,024 降到 64，实际时延要另计文本预填、模型计算和视觉解码。它是适配过的检查点，并非随意在标准 AR 权重上换采样参数。
3. 下游从原轨迹的同步三视图生产编辑副本，只扩大不改变任务动作的视觉变化，再以 0.5 概率替换训练帧。录制的本体状态与动作不变；部署只运行 XR-1。

```mermaid
flowchart TD
    A["三视角与指令"] --> C["共享 34B 自回归模型"]
    B["机器人状态与场景描述"] --> C
    T["多任务监督、GRPO 与自蒸馏"] --> C
    C --> D["由视觉 token 解码三路图像"]
    D --> E["筛定不改变动作语义的编辑类型"]
    F["原始轨迹、本体状态与动作"] --> G["原始与编辑观测混合后训练 XR-1"]
    E --> G
    G --> H["真机或仿真只运行 XR-1"]
```

## 实验与评测

| 实验 | 作者报告 | 适用范围 |
| --- | --- | --- |
| 表 3：图像编辑 | 指令遵循 6.75，跨视角 6.54，总分 6.56；Nano Banana 2.1 总分 6.52、原内容保留 6.74 对 U1 的 6.38 | 336 个三视图案例，单一 Gemini 4 Argon 裁判；微小分差不宜外推 |
| 附录表 12：RoboDojo | 12 项 Random 完整成功 40/900→147/900（4.4%→16.3%），Clean 221/900→220/900 | Isaac Sim 的 ARX-X5；每任务/切分 75 回合，两个任务在 Random 上仍为零 |
| 表 5：双臂真机 | OOD 5/45→37/45（11.1%→82.2%）；ID 10/15→13/15 | 五任务，每个布局三次；每项有 1–8 小时示范，仍需手动复位，不是无示范 |
| 表 6：ScanAR | 单图 57.17→4.37 秒（13.1×），编辑总分 6.56→6.28 | 一张 H20、BF16、512×512 单图，不是三相机或闭环延迟 |

## 对比

U0 是上代具身合成模型，覆盖含深度条件的视觉合成及操纵视频；U1 强化直接 RGB 三视角编辑。XR-1 才是输出动作的策略。对 U1 的评价应分别看改图质量、动作标签是否仍然正确、以及用图后训练的策略成功率。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant U as 用户
    participant C as cli.py
    participant P as prompts.py
    participant G as generation/hf.py
    participant V as processing.py
    U->>C: xr-u1-generate 输入三图与指令
    C->>P: build_task 调用 scene_edit
    P-->>C: 条件任务和采样配置
    C->>G: from_pretrained 后调用 generate
    G->>V: encode 整合文本与视觉 token
    V-->>G: 预填输入序列
    G->>G: generate_ids 运行 AR 或 ScanAR
    G->>V: postprocess 分块并解码图像
    V-->>C: 返回编辑视图
    C-->>U: 还原输入尺寸并写出 PNG
```

## 工程实践

- 首选桌布、背景、照明和不妨碍动作的干扰物，逐帧抽查末端、接触面与任务物体位置。移动或移除被操作物体时，不复用原动作标签。
- 对比相同策略、初始化、示范、训练预算及评测种子；单独给出 ID/OOD、完整成功与阶段进度。不同机器人、相机支架或显著遮挡变化需要另测。
- 官方 AR、ScanAR 和视觉分词器均可下载，仓库提供推理、服务和 FSDP2 示例。未核实完整训练语料与 GRPO 流水线，未下载权重或运行 34B；上游 11 项 prompt 测试和两种 CLI 任务构造通过。

## 局限与风险

三视图一致不是时间一致，也不是显式 3D 重建、标定或可执行物理仿真。作者仍指出原区域保真、物理可信度与跨时间一致性不足；真机试验范围有限。不要把按行解码的加速外推成机器人控制刷新率。

## 结论

U1 的主要价值是在不改变动作含义时，为已有示范增加视角一致的视觉变化。

- 保留原动作前应检查任务语义、接触几何和机器人位姿。
- 复现先从匹配相机和本体的成对观测及固定不变量入手。
- 把三个指标分开：图像编辑质量、合成时延、下游策略成功率。

## 关联页面

- [小米 U0](xiaomi-robotics-u0.md)：上代具身合成模型。
- [小米 XR-1](xiaomi-robotics-1.md)：使用增强数据后训练的动作策略。
- [生成式数据增强](../methods/generative-data-augmentation.md)：将标签不变量作为增强验收条件。
- [生成式世界模型](../methods/generative-world-models.md)：观测生成不等于动作或物理闭环。

## 参考来源

- [论文全文与附录](../../sources/papers/xiaomi_robotics_u1_arxiv_2612_01730.md)
- [官方项目与演示](../../sources/sites/xiaomi-robotics-u1.md)
- [代码及模型版本](../../sources/repos/xiaomi-robotics-u1.md)

## 推荐继续阅读

- [论文 §2.6、表 5 与附录 C–D](https://arxiv.org/html/2612.01730v2)：读清增强如何进入训练和测试分母。
