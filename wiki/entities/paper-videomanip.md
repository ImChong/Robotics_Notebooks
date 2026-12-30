---
type: entity
project_id: videomanip
arxiv: "2602.09013"
project: https://videomanip.github.io
code: https://github.com/hychen-naza/VideoManip
venue: "arXiv 2026（v2 2026-02-11；摘要页未标录用会议）"
tags:
  - paper
  - dexterous-manipulation
  - human-video
  - hand-object-interaction
  - motion-retargeting
  - grasping
  - cmu
  - georgia-tech
  - stanford
topic:
  - manipulation
  - perception
status: complete
updated: 2026-12-30
original:
  - ../../sources/papers/videomanip_arxiv_2602_09013.md
sources:
  - ../../sources/papers/videomanip_arxiv_2602_09013.md
  - ../../sources/sites/videomanip.md
  - ../../sources/repos/videomanip.md
  - ../../sources/blogs/wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md
related:
  - ./paper-do-as-i-do.md
  - ./paper-deximit.md
  - ./paper-unidex.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
summary: "VideoManip（arXiv:2602.09013v2，CMU/Georgia Tech/Stanford）：仅从单段静态相机 RGB 人类视频（无穿戴设备/无预扫网格/无机器人示范）重建 3D 手–物轨迹（MoGe-2 + SAM 2 + MeshyAI + GPT-4.1/FoundationPose 尺度精修 + HaMeR + GeoCalib 重力对齐），结合 ContactOpt/DRO 抓取与 DemoGen 合成训练 DP3；仿真 20 类物体抓取 70.25%，真机 LEAP Hand 七任务平均 62.86%；官方仓仅开源重建管线，抓取与操作训练代码未发布。"
---

# VideoManip：从单段 RGB 人类视频重建 3D 手–物轨迹学习灵巧操作

**VideoManip**（*Dexterous Manipulation Policies from RGB Human Videos via 3D Hand-Object Trajectory Reconstruction*，[arXiv:2602.09013](https://arxiv.org/abs/2602.09013)，v2 2026-02-11）由 **卡内基梅隆大学（CMU）**、**佐治亚理工学院（Georgia Tech）** 与 **斯坦福大学（Stanford University）** 提出，探索在零穿戴传感器、零机器人示范微调、零预扫物体网格前提下，直接从单段 RGB 人类视频学习多指抓取与操作策略。

## 一句话定义

**一种无穿戴、纯 RGB 单视频的灵巧操作学习框架：先用 3D 视觉链重建度量尺度手–物轨迹并做 ContactOpt 接触优化与重力对齐，再拆分 DRO 抓取与 DemoGen 增广 DP3 操作策略，直接部署至真机多指手。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DRO | Dense Robot-Object (Grasp) | 通过预测手–物点云间稠密点对点距离矩阵并多边定位求解抓取的模型 |
| DP3 | 3D Diffusion Policy | 本文操作阶段采用的基于 3D 点云观测的扩散策略 |
| ContactOpt | Contact Optimization | 基于目标接触图的可微手部姿态优化器，用于消除穿模与悬空 |
| LVP | Large Video Planner | 通过视频生成模型预测人手未来动作再重定向的基线方法 |
| RGB | Red-Green-Blue Video | 无深度通道的普通单目彩色视频输入 |

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 卡内基梅隆大学（CMU）、佐治亚理工学院（Georgia Tech）、斯坦福大学（Stanford） |
| **发表** | arXiv:2602.09013v2（v1: 2026-02-09；v2: 2026-02-11；摘要页未标会议） |
| **仿真与真机** | IsaacGym 18-DoF Inspire Hand（抓取，20 物体）；7-DoF xArm + 4 指 LEAP Hand + ZED（操作，7 任务） |
| **输入条件** | 每物体/每任务仅 1 段近似静态相机 RGB 视频，无穿戴/深度/机器人示范 |
| **开源状态** | **部分开源**：[hychen-naza/VideoManip](https://github.com/hychen-naza/VideoManip) 仅发布 8 阶段重建管线；DRO 抓取与 DP3 操作管线标注 `Not yet released`；无独立 `LICENSE` 文件 |

## 为什么重要

- **零机器人示范端到端验证：** 相比需要真机微调的预训练范式（如 EgoScale、UniDex），VideoManip 证明仅凭单段 RGB 人类视频的显式 3D 重建即可训练出可用的真机多指操作策略（7 任务平均 62.86%）。
- **明确量化接触优化的价值：** 在 IsaacGym 20 类物体上，未优化直接重定向的 DRO 抓取仅 **30.7%**，经 ContactOpt 对齐接触后跃升至 **63.75%**（增补多视角视频后达 **70.25%**）。
- **野外无外参视频的轻量对齐：** 用单图 GeoCalib 估计重力方向旋转 `R_cam^grav` 对齐水平面，消融表明去掉该步骤后野外 *Pour Tea* 成功率直接归零（**0%** vs **70%**）。

## 流程总览

```mermaid
flowchart LR
  RGB["单段 RGB 人类视频\n场景内或野外静态相机"] --> MoGe["MoGe-2\n度量深度与内参"]
  RGB --> SAM["SAM 2 分割\n+ MeshyAI 图生网格"]
  RGB --> Hand["HaMeR 手部网格\n+ MoGe-2 深度修正"]
  SAM --> Scale["GPT-4.1 粗尺度\n+ FoundationPose 渲染误差精修"]
  MoGe --> Scale
  Scale --> Align["统一世界坐标系\n已知外参 或 GeoCalib 重力对齐"]
  Hand --> Align
  Align --> Split["两阶段拆解"]
  Split --> Grasp["抓取段: ContactOpt 接触优化\n→ 重定向 → DRO 距离矩阵模型"]
  Split --> Manip["操作段: DemoGen SE(3) 增广\n(1 → 1000 条) → DP3 策略"]
  Grasp --> Real["真机 xArm + LEAP Hand\n闭环执行"]
  Manip --> Real
```

## 核心原理（方法栈）

### 1）3D 手–物轨迹重建（§III-A）

1. **度量深度与内参：** MoGe-2 从 RGB 恢复度量深度与相机内参。
2. **物体网格与两阶段尺度：** SAM 2 抠图后调用 MeshyAI 生成完整网格；先询 GPT-4.1 得粗物理尺寸，再用 FoundationPose 在 `0.5×–2×` 候选缩放上最小化与 SAM 2 掩码的渲染误差。
3. **手部修正与重定向：** HaMeR 弱透视手网格用关键点处 MoGe-2 深度修正平移 `t'_z`，再通过关键点优化重定向至目标灵巧手。
4. **野外视频重力对齐：** 无外参视频从首帧用 GeoCalib 估重力旋转 `R_cam^grav` 对齐 `-z` 轴，使桌面与操作轨迹处于统一水平参考系。

### 2）ContactOpt + DRO 抓取与 DemoGen + DP3 操作（§III-B）

- **抓取段 `[t1, t2]`：** ContactOpt 预测目标接触图并最小化顶点接触差对齐人手姿态，重定向后训练 DRO 预测手–物稠密距离矩阵，通过多边定位求解 `q^grasp`。
- **操作段 `[t2, T]`：** 基于 DemoGen 的 `SE(3)` 空间等变变换从单条视频合成最多 1,000 条示范训练 DP3（动作 `Δq`）。真机执行因 LEAP Hand 遮挡物体点云，**假设抓持后手–物相对位姿固定**并随手更新物体点云。

## 实验与评测

### 仿真抓取（IsaacGym 18-DoF Inspire，20 类物体，Table I）

| 设置 | 20 物体均值 | 备注 |
|---|---:|---|
| 无 ContactOpt 优化 | 30.7% | 易穿模或未形成接触 |
| + ContactOpt（单视频/类） | 63.75% | 15 个成功物体均值 82.13% |
| + 多视角增补（5 失败类各 +2 视频） | **70.25%** | 5 失败类 8.6%→40.8%；Hand Bag 仍为 0% |

### 真机操作（xArm + LEAP Hand，7 任务各 10 次试验，Table II）

| 视频类型 | 任务 | π₀.₅-DROID | LVP(-H) | LVP | **VideoManip** |
|---|---|---:|---:|---:|---:|
| 场景内 | Pour Tea | 0/10 | 1/10 | 7/10 | **8/10** |
| 场景内 | Close Drawer | 1/10 | 2/10 | 6/10 | **9/10** |
| 场景内 | Pick&Place Can（22-DoF） | - | 0/10 | 4/10 | **5/10** |
| 野外 | Pour Tea（去重力对齐=0%） | 0/10 | 1/10 | 7/10 | **7/10** |
| 野外 | Hang Hat | 0/10 | - | 4/10 | **6/10** |
| 野外 | Screw Bulb | 1/10 | 0/10 | 1/10 | **4/10** |
| 野外 | Move Jenga Box | 0/10 | 0/10 | 2/10 | **5/10** |

- 总体平均成功率 **62.86%**；在 *Pour Tea* 的 DemoGen 消融（15 个扰动目标位置）中，合成轨迹从 1 条增至 1,000 条时成功率从 **1/15 升至 13/15**。

## 结论

**VideoManip 的核心价值在于证明单段 RGB 人类视频配合“接触优化 + 重力对齐 + 单轨迹几何增广”已能零机器人示范驱动真机多指操作，但其闭环可用性高度受限于前端视觉链与刚体抓持假设。**

1. **接触优化是抓取可用性的分水岭** — 去掉 ContactOpt 直接重定向掉点超一半（63.75%→30.7%），不可跳过。
2. **野外视频必须做重力对齐** — 去 GeoCalib 对齐后野外倒茶归零，且相机仍需近似静态。
3. **显式 3D 重建优于像素级视频规划** — 相比 LVP(-H) 在无手初帧下频现错手/幻觉夹爪，显式网格与点云监督更可控。
4. **注意真机闭环的遮挡近似** — 论文假设抓持后手–物相对变换恒定，对滑移或复杂手内重排并不适用。
5. **当前仅能复现重建半程** — 官方仓库尚未发布 DRO 抓取与 DP3 操作训练代码，且网格生成阶段依赖付费 Meshy 与 OpenAI API。

## 与其他工作对比

| 对象 | 差异 |
|---|---|
| [Do as I Do](./paper-do-as-i-do.md) | Do as I Do 在 MuJoCo Warp 中用采样式动力学优化（SPIDER + warmup）补全物理接触；VideoManip 用静态 ContactOpt 接触图优化与 DRO 抓取模型，无仿真 rollout 重定向 |
| [DexImit](./paper-deximit.md) | DexImit 面向**双手协作与长时程**任务（子任务调度 + BODex 力闭合 + cuRobo 规划）；VideoManip 聚焦单手抓取与 7 类操作，额外验证了无外参野外视频重力对齐 |
| [UniDex](./paper-unidex.md) | UniDex 依赖带深度与标注的 RGB-D 数据集预训练 3D VLA（并需真机微调）；VideoManip 单视频纯 RGB 起步且不需真机示范 |

## 源码运行时序图

以下时序图对齐官方仓库 [`hychen-naza/VideoManip`](../../sources/repos/videomanip.md) 实际脚本 `reconstruction/process_videos.sh`（未在本地运行验证）：

```mermaid
sequenceDiagram
  autonumber
  actor User as 用户 CLI
  participant Sh as reconstruction/process_videos.sh
  participant VP as utils/video_parser.py
  participant SAM as sam2/get_click_info & run_video_function
  participant MoGe as utils/moge_depth.py
  participant HaMeR as hamer/hand_detection.py
  participant Mesh as utils/img2mesh.py (付费 API)
  participant FP as foundationpose (Docker, 可选)
  participant Ret as dex_retargeting/retarget_hand_object_common_inspire.py

  User->>Sh: ./process_videos.sh [--stages ...] <object>
  Sh->>VP: frames 阶段抽帧
  Sh->>SAM: clicks 阶段记录交互点击
  Sh->>MoGe: intrinsics 阶段估深度与 cam_K.txt
  Sh->>HaMeR: hand_mesh 阶段输出 MANO 手网格
  Sh->>SAM: masks 阶段传播物体与手部掩码
  Sh->>Mesh: obj_mesh 阶段调 Meshy/OpenAI 生成网格
  opt 显式启用 obj_pose 阶段
    Sh->>FP: run_object_pos_est_in_docker.sh 估 6D 位姿
  end
  Sh->>Ret: retarget 阶段输出机器人关节轨迹
```

*注：抓取（DRO）与操作（DemoGen/DP3）训练代码尚未在仓库发布，故时序图仅覆盖已开源的 8 阶段重建管线。*

## 局限与风险

- **多阶段误差叠加：** 依赖 MoGe-2、SAM 2、MeshyAI、FoundationPose、HaMeR 串联，严重遮挡（如 Pan 手柄）或缺乏力闭合（Glasses Case、Hand Bag）会导致抓取失败。
- **静态相机与单视频限制：** 不支持移动相机与动态背景；尚未接入自动重建质量过滤模块。
- **物体遮挡近似：** 真机 DP3 执行时假设抓持后手–物刚性绑定，未显式跟踪抓持滑移或释放后的物体动态。
- **开源不完整与外部付费依赖：** 抓取与操作训练未开源；`obj_mesh` 阶段需要 `MESHY_API_KEY` 与 `OPENAI_API_KEY`；仓库无独立 `LICENSE`。

## 工程实践

| 项 | 核查结论（2026-12-30） |
|---|---|
| 官方仓库 | [hychen-naza/VideoManip](https://github.com/hychen-naza/VideoManip)（最近推送 2026-08-10，18 stars；无独立 `LICENSE`） |
| 已发布模块 | `reconstruction/` 8 阶段端到端可跑（RTX 4090 上 148 帧示例约 4 min）；`grasping/` 仅含可选 ContactOpt 封装 |
| 未发布模块 | DRO 抓取 dataset/train/eval、DemoGen 合成、DP3 训练与真机评测均标注 `Not yet released` |
| 依赖注意 | 需 MANO/HaMeR+ViTPose/SAM 2 权重；`obj_pose` 需 Docker + 外部 FoundationPose；`retarget` 需外部 DRO-Grasp URDF |
| 源码运行时序图 | 见上文（对齐 `reconstruction/process_videos.sh`） |

## 关联页面

- [具身数据纵深路线](../../roadmap/depth-embodied-data.md) — Stage 4 扩增与合成（单段 RGB 视频 → 3D 轨迹增广）
- [Do as I Do](./paper-do-as-i-do.md) — 同类单目视频路线，对比动力学重定向方案
- [DexImit](./paper-deximit.md) — 双手协作与力闭合数据生成对照
- [UniDex](./paper-unidex.md) — 多手预训练 3D VLA 对照
- [模仿学习方法页](../methods/imitation-learning.md)
- [Manipulation（操作任务）](../tasks/manipulation.md)

## 参考来源

- [videomanip_arxiv_2602_09013.md](../../sources/papers/videomanip_arxiv_2602_09013.md) — 论文 v2 HTML 全文摘录
- [videomanip.md](../../sources/sites/videomanip.md) — 官方项目页核查
- [videomanip.md（repo）](../../sources/repos/videomanip.md) — 官方 GitHub 仓库入口与开放状态核查
- [深蓝具身智能：2027 年灵巧手要铺开，得解决两件事儿](../../sources/blogs/wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md) — 二手盘点线索

## 推荐继续阅读

- [VideoManip arXiv HTML 全文](https://arxiv.org/html/2602.09013)
- [VideoManip 官方项目页](https://videomanip.github.io)
- [VideoManip 重建管线 README](https://github.com/hychen-naza/VideoManip/blob/main/reconstruction/README.md)
