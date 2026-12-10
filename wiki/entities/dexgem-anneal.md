---
type: entity
project_id: dexgem-anneal
project: https://dex-gem.ai/blog/introducing-anneal/
tags: [dexgem-lab, egocentric, hand-pose, data-annotation, model]
status: complete
updated: 2026-11-30
summary: "DexGEM Anneal 基于 Cosmos 3，在同一第一视角视频窗口内联合输出双手三维姿态、米制相机轨迹与有时间戳的子任务文本。"
original: ../../sources/blogs/dexgem-introducing-anneal.md
sources:
  - ../../sources/blogs/dexgem-introducing-anneal.md
related:
  - ../methods/auto-labeling-pipelines.md
  - ../methods/robot-learning-data-pipelines.md
  - ./cosmos-3.md
  - ./paper-mint-ego-world-space-camera-hand-motion.md
---

# Anneal: One Model Annotates Egocentric Video · 第一视角视频联合标注

## 一句话定义

**Anneal** 是 DexGEM Lab 发布的第一视角视频标注模型，从同一段视频输出相机系和世界系双手姿态、米制相机轨迹，以及带时间区间的英文子任务描述。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LoRA | Low-Rank Adaptation | 冻结主干时训练的低秩适配器 |
| BA | Bundle Adjustment | 以预测轨迹初始化的额外几何优化 |
| MPJPE | Mean Per-Joint Position Error | 关节点位置平均误差，需注明坐标系和对齐方式 |
| RPE | Relative Pose Error | 相对位姿误差，本文分别报告平移和转角 |
| VLA | Vision-Language-Action | 后续拟做的视觉语言动作策略，不是当前标注产品 |

## 为什么重要

第一视角视频的数据价值取决于手、视角和语义能否对齐。同一个窗口内联合预测能减少独立检测、尺度恢复、时间轴拼接产生的误差，但不会自动消除遮挡或尺度漂移。[自动标注管线](../methods/auto-labeling-pipelines.md) 与 [机器人学习数据管线](../methods/robot-learning-data-pipelines.md) 仍需要对输出做质量审计。

## 核心信息

| 条目 | 内容 |
|---|---|
| 机构 | 灵巧通用具身操作实验室（DexGEM Lab） |
| 发布日期 | 2026-11-26 |
| 官方入口 | [技术报告](https://dex-gem.ai/blog/introducing-anneal/) · [Beta](https://anneal.dex-gem.com/) |
| 模型 | 冻结 Cosmos 3 主干，15.2B 参数；报告称训练约 81M 参数（0.53%） |
| 输出 | 相机系与世界系双手 3D、相机米制轨迹、英文子任务时间轴 |

## 核心原理

- **共享视频表征**：以 [Cosmos 3](cosmos-3.md) 的双塔为底座。生成塔的各层读取推理塔对应层的键值状态，反向不读取；相机焦距和主点偏移被编码为推理塔条件。
- **几何分支**：冻结视频编码器；生成塔在视频 latent 条件下对动作 token 去噪。读出腕姿、局部指关节偏移、相机增量和头部锚点。相机增量从单位初始位姿累积，乘到相机系关节上得到世界系预测，坐标原点并非场地绝对原点。窗口双向注意力允许使用遮挡前后信息，所以不是因果逐帧追踪。
- **语言分支**：按 2 fps 采样片段，自回归生成起止时间与英文描述。先训并合并语言适配器，再训练姿态适配器。报告的 16 秒窗口覆盖 240 帧；语言采样率不是所有几何输出的采样率。
- **可选后处理分开核算**：基于 KLT 特征轨迹的 BA 更新相机轨迹，再影响世界系手部；`Anneal + BA` 不属于原始单模型输出。

```mermaid
flowchart LR
    V["第一视角窗口与相机内参"] --> R["推理塔：条件与共享表示"]
    R --> L["英文子任务时间轴"]
    V --> F["冻结视频编码器"]
    F --> G["生成塔：动作 token 去噪"]
    R --> G
    G --> H["相机系手部姿态"]
    G --> C["米制相机增量与轨迹"]
    H --> W["组合到世界系手部姿态"]
    C --> W
```

## 实验结果与读法

| 设置 | 官方报告 | 边界 |
|---|---|---|
| 相机系手部：231 个窗口 | ARCTIC / HOT3D / EgoStandard 的 MP-p 为 15.33 / 15.22 / 9.19 mm；可见手完全匹配的帧比 100% / 99.2% / 100% | `-p` 对漏手按相机原点的标准静止姿态计罚；HOT3D 的 V-JEPA Hand MP-p 14.42 mm 更低 |
| 相机轨迹：211 个窗口 | 不拟合尺度，ARCTIC / HOT3D 的路径长度比 0.941 / 0.987。原始平移 RPE 23.7 / 20.6 mm；加 BA 后 14.4 / 13.3 mm | HOT3D 的 HaWoR 在该平移指标为 13.0 mm |
| 世界系手部：同 211 个窗口 | ARCTIC 首帧对齐 W-MPJPE 105.2 mm，加 BA 后 58.0 mm；HOT3D 加 BA 后 60.6 mm | HOT3D 同指标 HaWoR 为 54.6 mm；全轨迹对齐的 WA 与首帧对齐不能混读 |
| AnnealBench：24 段、18 类，约 40 分钟 | Anneal 80.57，FLORA 80.3，GPT-6 Astra 83.36；Anneal 服务 16 秒片段中位 6.7 秒 | 由视觉语言评委检查时间切点、粒度、内容和具体性；不是对人工事实标注的普适胜出，时延也不是同硬件离线对照 |
| 规模观察 | 数据增加到 20,000 小时，腕部位置误差 57.9→22.5 mm，手指姿态误差 12.7→6.6 mm | 为报告中的留出集标注误差，不能外推为机器人策略成功率 |

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

真实项目先用可公开样例测时间轴和坐标约定，再在获授权的素材中抽检遮挡、模糊、旁人手、镜头畸变和尺度漂移。建议分别记相机系、世界系、文本的缺失与偏差，对有 BA 和无 BA 单独归档。公测页面是托管服务入口，本次未注册或上传；没有经核对的模型源码可画执行时序。

## 局限与风险

- 输出是几何与语义标注，非接触力、物体 6D 轨迹或可直接在机器人上执行的策略。VLA、视频生成和世界动作模型属于后续规划。
- 双手都输出一个预测不等于遮挡下已获得真值；单目尺度和增量累积的误差仍会传到世界系手部。
- 未见 Anneal 权重、训练/推理代码、完整训练数据或 AnnealBench 成品的公开发布。不能把已知的 Cosmos 3 与旧版标注客户端等同于 Anneal 源码。

## 关联页面

- [自动标注管线](../methods/auto-labeling-pipelines.md) · [机器人学习数据管线](../methods/robot-learning-data-pipelines.md)
- [Cosmos 3](cosmos-3.md) · [MINT：相机与手部轨迹](paper-mint-ego-world-space-camera-hand-motion.md) · [ViDiHand](paper-vidihand.md)
- [具身数据纵深 Stage 2](../../roadmap/depth-embodied-data.md#stage-2-清洗质量与标注把脏数据变成专家轨迹)

## 参考来源

- [DexGEM 官方技术报告全文核对](../../sources/blogs/dexgem-introducing-anneal.md)

## 推荐继续阅读

- [DexGEM 的早期多阶段 Ego 标注管线](https://dex-gem.ai/blog/ego-annotation/)
