---
type: entity
project_id: paper-motif-optical-motion-capture
arxiv: "2612.28923"
project: https://motifdataset.github.io/
code: https://github.com/kyungrokrho/motif_dataset
status: complete
updated: 2026-12-19
tags: [paper, dataset, motion-capture, dexterous-hand, motion-retargeting]
summary: "MOTIF 把全身与手指光学动捕、三类语言标注和 G1 重定向结果对齐，并通过旋转修复及首帧延续优化转换质量。"
original: ../../sources/papers/motif-arxiv-2612-28923.md
sources:
  - ../../sources/papers/motif-arxiv-2612-28923.md
  - ../../sources/repos/kyungrokrho-motif-dataset.md
related:
  - ../methods/robot-motion-retargeting-workflow.md
  - ../methods/whole-body-motion-tracking.md
  - ../methods/motion-retargeting-gmr.md
  - ./bones-seed.md
  - ./paper-moom.md
---

# MOTIF：融合手指与语言标注的全身光学动捕 / MOTIF: A Language-Annotated Motion Capture Dataset with Integrated Fingers

## 一句话定义

同一段人体动作同时提供全身与手指的光学骨架、人体参数和人形机器人重定向参考；与用于视觉语言动作理解的 MotIF-1K 不是同一作品。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| BVH | Biovision Hierarchy | 原始骨架与每帧运动格式 |
| SMPL-X | SMPL eXpressive | 可包含人体与手指转动的参数化人体模型 |
| GMR | General Motion Retargeting | 作者重定向对照 |
| IK | Inverse Kinematics | 将期望姿态映射为机器人关节参考 |

## 为什么重要

人形动作库只有手腕轨迹时，「伸手」和「伸手捏住」对下游未必可区分。MOTIF 加入光学捕获的手指细节和相同时间窗的语言描述，但没有捕获物体几何或接触力，不能直接替代带物理交互的操作数据。

## 数据速查

| 维度 | 内容 |
|---|---|
| 规模 | 7,620 段、65.7 小时；7,017 段观测到手指运动 |
| 模态 | 60 Hz BVH；30 Hz SMPL-X 与 G1 + Inspire 重定向；25,992 个短片段各有三条英文描述 |
| 许可 | 数据 CC BY-NC 4.0；SMPL-X 模型单独许可，源码根目录未见许可证 |
| 重定向就绪度 | 每段可对照作者方法、GMR、OmniRetarget 三种参考；G1 每帧 60 个数是浮动基座、身体关节与含耦合的手部值，不是 60 个独立执行器 |

## 核心原理

BVH 转 SMPL-X 时借助跨片段旋转先验修复异常偏置，平滑修复区间的边缘。重定向的首帧不是直接从任意姿态解 IK，而是由 T-pose 逐步过渡到实际首帧，再丢弃虚拟帧；手部拟合腕到指尖的相对向量并保留关节限位与耦合。语言注释按录制 take 切分，避免同一录制进入不同数据划分。

```mermaid
flowchart LR
  A["光学动捕：身体与手指"] --> B["BVH 转换并修复旋转"]
  B --> C["SMPL-X 动作"]
  C --> D["T-pose 延续初始化与手指拟合"]
  D --> E["G1 + Inspire 关节参考"]
  C --> F["片段渲染和运动测量"]
  F --> G["分阶段描述与三类文本"]
```

## 实验与评测

- 旋转修复将异常关节跳跃从每 10 万步 7.65 次降至 2.71 次（786 段含异常变体的子集）。
- 全片段平均腕部朝向误差从 GMR 的 8.64° 降至 1.70°（表 7，不是首帧指标，不含手指；OmniRetarget 的部分位置、滑动与平滑指标更好）。
- 只用 MOTIF 训练的身体跟踪器在 4,809 条未见 BONES-SEED 片段的 5,000 次仿真 rollout 中完成 98.2%，SONIC 为 98.6%。这是身体跟踪完成率，不是手指精度、真机表现或灵巧操作成功率。

## 与其他工作对比

[MooM](./paper-moom.md) 是动作生成与跨机型解码模型，MOTIF 是用于提供动作及评测素材的数据和转换工作。可用 [BONES-SEED](./bones-seed.md) 做跨库测试，但不能将动作片段和控制器训练划分混报。

## 工程实践

读取器给出的是 55×3 的 SMPL-X 笛卡尔关节坐标（Z-up、米），不是 G1 的 60 标量。发布版切分在 30 Hz 网格采用左闭右开区间；遇到旧标注时，读取器把 60 Hz BVH 范围映射到相应的偶数帧。报告身体、手指、滑步及物体交互应分别验收；避免把姿态转换成功当作物理可执行。

### 源码运行时序

固定源码静态核对 `motif-inspect`，不代表已执行数据处理或训练。

```mermaid
sequenceDiagram
    participant U as motif-inspect
    participant D as MotifDataset
    participant A as 数据归档
    U->>D: 指定数据根目录和 split
    D->>A: 定位 motions.parquet 和动作注释
    U->>D: 读选定片段的 SMPL-X 关节窗口
    D->>A: 解析片段范围与动作资产
    D-->>U: 返回窗口及帧率，显示形状与描述
```

## 局限

发布入口需个性化下载链接；未下载完整数据，没有独立验证仿真或真机。MOTIF 不提供接触时序或力的真值。

## 关联

[动作重定向工作流](../methods/robot-motion-retargeting-workflow.md) · [全身动作跟踪](../methods/whole-body-motion-tracking.md) · [GMR](../methods/motion-retargeting-gmr.md)

## 结论

适合补全带手指的动作参考与语义标注；要训练抓握或物体交互，还需另建物体和接触监督。

## 参考来源与继续阅读

[论文 v1](https://arxiv.org/html/2612.28923v1) §3–5 · [官方数据入口](https://motifdataset.github.io/snu-aril-motif-download/) · [固定源码](https://github.com/kyungrokrho/motif_dataset/tree/6118264832c44dab896f80ddb4af3d43fc4d41c5)
