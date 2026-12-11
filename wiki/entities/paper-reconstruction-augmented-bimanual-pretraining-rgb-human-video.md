---
type: entity
project_id: reconstruction-augmented-bimanual-pretraining-rgb-human-video
tags: [paper, bimanual, manipulation, rgbd, visuomotor-pretraining]
status: complete
updated: 2026-12-10
arxiv: "2610.29716"
project: "https://spatial-dex.github.io/"
code: "https://github.com/grillab/SpatialDex"
summary: "SpatialDex 从 RGB 人类视频重建并对齐三维场景与手部运动，通过几何条件和未来几何监督预训练，再用目标机器人 RGB-D 示范微调双臂手腕与手指策略。"
original: ../../sources/papers/reconstruction-augmented-bimanual-pretraining-rgb-human-video_arxiv_2610_29716.md
sources:
  - ../../sources/papers/reconstruction-augmented-bimanual-pretraining-rgb-human-video_arxiv_2610_29716.md
  - ../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-10-19_23.md
  - ../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md
related:
  - ../overview/senlanke-weekly-2026-10-19-23-manipulation-technology-map.md
  - ../tasks/manipulation.md
  - ../methods/vla.md
  - ../overview/embodied-station-2026-10-29-58-papers-technology-map.md
  - ../tasks/bimanual-manipulation.md
---

# SpatialDex：用 RGB 人类视频重建预训练双臂灵巧操作（Reconstruction-Augmented Visuomotor Pre-Training of 3D-Grounded Bimanual Dexterity from RGB-Only Human Videos）

Xingyi He、Zhiwen Qiu、Adhitya Polavaram、Yunhao Cao 等（康奈尔大学），[arXiv:2610.29716v1](https://arxiv.org/abs/2610.29716v1)。

## 一句话定义

只需 RGB 的是预训练所用的**人类视频**。SpatialDex 从视频重建深度与手部动作，预训练后仍用目标机器人的示范适配，在部署时读取 RGB-D、指令和本体状态。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| VLM | Vision-Language Model | 为视觉分块和语言提供共享表示 |
| MANO | Model with Articulated and Non-rigid defOrmations | 三维人手形状及姿态的参数化模型 |
| RGB-D | RGB and Depth | 真机策略使用彩色和深度观测 |

## 为什么重要

同一段视频既能给出手如何移动，也能提示手在接触什么。论文消融用相同视频、动作与预训练预算，比较仅手部运动与增加重建几何的预训练，随后在相同的 RGB-D 机器人设置里微调，避免把几何预训练与部署改了传感器混在一起。

## 核心原理与方法

1. **对齐几何与动作。** VGGT-Ω 重建场景及相机；HaWoR 和 MANO 估计手腕及手网格。用手大小先验在整段视频共享一个尺度，再逐帧求刚体变换，建立同一坐标下的深度、动作与未来几何监督。
2. **融合观测并分层出动作。** 几何点经 Sonata 编码对齐回视觉分块，与 PaliGemma 初始化的视觉 token 做双门控残差融合。手腕专家先输出两侧轨迹，手指专家再以双腕计划为条件出动作。辅助头训练时预测未来几何，推理时移除。
3. **用目标构型适配。** 人体与机械手不能直接共享关节命令，机器人阶段重新处理对应的动作投影和归一化。论文模型输出 16 步，执行前 8 步后重规划；公开 Wuji 仿真循环按任务的帧间隔插值，不把物理子步频率等同于模型频率。

```mermaid
flowchart LR
  V["RGB 人体视频"] --> G["场景重建与相机估计"]
  V --> H["3D 手部估计"]
  G --> A["跨帧共享尺度与逐帧对齐"]
  H --> A
  A --> T["以深度、手动作和未来几何预训练"]
  T --> R["目标机器人 RGB-D 示范微调"]
  R --> W["预测双腕计划"]
  W --> F["以双腕为条件预测手指"]
```

## 工程实践

官方 [grillab/SpatialDex](https://github.com/grillab/SpatialDex/tree/d8355fd458690055448c295cd9452a8668914b10) 提供预训练和任务检查点入口、Wuji–Tianji 的 MuJoCo 模型与三项仿真微调/评测，以及六项 DexJoCo 仿真评测；没有据此宣称公开了六项真机部署链或完整预训练流水线。Wuji 任务权重需匹配任务归一化统计。

公开 Wuji 仿真 [run.py](https://github.com/grillab/SpatialDex/blob/d8355fd458690055448c295cd9452a8668914b10/spatialdex/eval/wuji/run.py) 与 [policy.py](https://github.com/grillab/SpatialDex/blob/d8355fd458690055448c295cd9452a8668914b10/spatialdex/eval/wuji/policy.py) 的调用链：

```mermaid
sequenceDiagram
  participant E as 仿真评测入口
  participant S as MuJoCo 场景
  participant P as WujiPolicy
  participant M as SpatialDex 模型
  E->>S: 加载评测场景
  loop 分块闭环
    S-->>E: RGB-D、内外参、双手状态
    E->>P: 提交观测与逐手指令
    P->>M: 相机坐标系的状态和有效性掩码
    M-->>P: 归一化手腕与手指动作块
    P-->>E: 反归一化并将腕部增量转回世界系
    E->>S: 插值下发目标、推进仿真
  end
  S-->>E: 返回任务成功判定
```

本地运行了 4 个合成输入 CPU 检查：Wuji 与 Allegro 的 MANO 布局打包／解包、Wuji 的相机／世界系往返、零腕部增量下保持手腕锚点并保留绝对手指目标。未运行权重、GPU、整段仿真或真机。

### 源码运行时序图

官方仓库 `grillab/SpatialDex` 提供基准运行与评测脚本 `spatialdex/eval/wuji/__main__.py`、`spatialdex/eval/dexjoco/__main__.py` 与 `spatialdex/eval/wuji/run.py`（检出入口符号 `load_config, nominal_scenes, open_video`）。

```mermaid
sequenceDiagram
    autonumber
    participant RUN as spatialdex/eval/wuji/__main__.py
    participant HARN as spatialdex/eval/dexjoco/__main__.py
    participant AGT as spatialdex/eval/wuji/run.py
    participant MET as spatialdex
    RUN->>HARN: Load benchmark manifest and task suite via load_config
    HARN->>AGT: Dispatch task observation and query nominal_scenes
    AGT-->>HARN: Output predicted action / trajectory trace
    HARN->>MET: Compute task metrics and export evaluation report
```

## 评测与对比

| 作者报告 | SpatialDex | 可比对照与条件 |
|---|---|---|
| 六项真机任务 | 49/60（81.7%） | π0.5 为 26/60（43.3%）；双 Wuji–Tianji，每项 50 条遥操作训练示范、每方法每项 10 次评测。以计数算为 38.3 个百分点 |
| 两种构型九项仿真 | 76.3% | π0.5 为 59.8%；每项 100 条训练示范。不是每项均胜，例如 Pick Bucket 为 79.3% 对 84.0% |
| 六任务受控预训练消融 | 73.1% | 只用手动作预训练 58.9%，差 14.2 个百分点；这是仿真子集，不能与九任务 76.3% 或真机相减 |

## 结论

**从纯 RGB 人类视频重建三维场景并施加未来几何监督，可为双臂灵巧操作预训练带来显著结构增益，但真机落地仍依赖 RGB-D 观测与目标本体示范微调。**

1. **同预算受控消融验证几何监督有效** — 在六项仿真任务上，加入场景重建与未来几何预训练相对仅手部动作预训练提升 14.2 个百分点（73.1% 对 58.9%）。
2. **分层手腕—手指预测需要匹配本体归一化** — 人类 MANO 动作不能零样本映射到机械手，部署时须按目标构型做动作投影、归一化统计与控制插值适配。
3. **核对数据与代码许可边界** — 公开仓库根代码为 MIT，但数据卡（CC BY-NC 4.0）门控且不含原始 RGB 视频，第三方与 Gemma 权重条款在 NOTICE 中单列。

## 局限与风险

- 共享尺度不能修复所有手姿及相机运动估计错误；部署要求可靠的深度传感，且迁移到新构型仍要示范。
- [数据卡](https://huggingface.co/datasets/grillab/spatialdex)列 1,155,175 段、31,740,090 帧重建产物；文件门控，不附原始视频，RGB 需按各原数据集条件另取。约百万预训练片段不能说成百万段独立原视频。
- 仓库根代码是 MIT；[NOTICE](https://github.com/grillab/SpatialDex/blob/d8355fd458690055448c295cd9452a8668914b10/NOTICE)列明第三方例外和 Gemma 权重条款，数据为 CC BY-NC 4.0。三者不能以根许可证统称可商用。

## 关联页面

- [双臂协调操作](../tasks/bimanual-manipulation.md)：比较交接角色与跨腕条件。
- [机器人操作](../tasks/manipulation.md)：区分单任务数据覆盖与末端执行成功。
- [VLA](../methods/vla.md)：对照几何编码、控制表示和目标构型微调。
- [Manipulation 周报技术地图](../overview/senlanke-weekly-2026-10-19-23-manipulation-technology-map.md) 与[多来源示范技术地图](../overview/embodied-station-2026-10-29-58-papers-technology-map.md)：保留原有策展入口。

## 参考来源

- [论文、作者项目及发布核对记录](../../sources/papers/reconstruction-augmented-bimanual-pretraining-rgb-human-video_arxiv_2610_29716.md)。
- [论文 v1](https://arxiv.org/html/2610.29716v1) · [作者项目](https://spatial-dex.github.io/) · [数据卡](https://huggingface.co/datasets/grillab/spatialdex)。
- [wechat_senlanke_weekly_manipulation_2026-10-19_23](../../sources/blogs/wechat_senlanke_weekly_manipulation_2026-10-19_23.md)
- [wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29](../../sources/blogs/wechat_embodied_station_58_papers_diverse_demonstrations_2026-10-29.md)

## 推荐继续阅读

先读式 (1)–(5) 和表 II、III，区分共享尺度、几何监督与硬件评测；再从仓库的仿真任务和配套归一化文件开始核对，不直接把人类视频映射到真机命令。
