---
type: entity
project_id: deximit
arxiv: "2602.10105"
project: https://mujc2021.github.io/deximit/
code: https://github.com/mujc2021/DexImit-Open
venue: "RSS 2026"
tags:
  - paper
  - dexterous-manipulation
  - bimanual
  - human-video
  - hand-object-interaction
  - data-generation
  - sim2real
  - shanghai-ai-lab
  - tsinghua
  - cuhk
  - nvidia
topic:
  - manipulation
  - teleop-data
status: complete
updated: 2026-12-30
original:
  - ../../sources/papers/deximit_arxiv_2602_10105.md
sources:
  - ../../sources/papers/deximit_arxiv_2602_10105.md
  - ../../sources/sites/deximit.md
  - ../../sources/repos/deximit-open.md
  - ../../sources/blogs/wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md
related:
  - ./paper-videomanip.md
  - ./paper-do-as-i-do.md
  - ./paper-unidex.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
summary: "DexImit（RSS 2026，arXiv:2602.10105，上海 AI Lab/清华/CUHK/NVIDIA）：无深度单目人类或生成视频经四阶段流水线（近度量 4D 重建、以动作为中心的双手调度、BODex 力闭合抓取与 cuRobo 规划、位姿/尺度/点云噪声增广）生成双手灵巧操作数据并零样本部署至 UR5e+XHands；6 任务仿真显著超越 RigVid/DexMan（Stack Six Cups 52%）；官方仓开源 15 阶段数据生成管线，未含 DP3 训练与真机部署代码。"
---

# DexImit：从单目人类视频学习双手灵巧操作

**DexImit**（*DexImit: Learning Bimanual Dexterous Manipulation from Monocular Human Videos*，[arXiv:2602.10105](https://arxiv.org/abs/2602.10105)，RSS 2026）由 **上海人工智能实验室（Shanghai AI Lab）**、**清华大学（Tsinghua University）**、**香港中文大学（CUHK）** 与 **英伟达（NVIDIA）** 提出，将互联网单目人类视频或视频生成模型产出的片段自动转化为物理可行的双手灵巧操作示范，用于零样本真机部署。

## 一句话定义

**一套面向长时程与双手协作的单目视频转机器人数据框架：以人手尺寸先验恢复近度量 4D 手–物轨迹，经 Action-Centric 调度、BODex 力闭合抓取与 cuRobo 规划产出源轨迹，再叠加位姿/尺度/视角/点云噪声增广训练零样本部署策略。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| ST2 | SpatialTracker v2 | 本文选用的单目深度估计器（在 4D 轨迹消融中显著优于 VGGT/DA3/TA） |
| FPose++ | FoundationPose++ | 物体 6D 位姿跟踪模型，结合 Cutie 提升时序连续性 |
| PCA | Principal Component Analysis | 用于 `align-render-align` 中估算人手点云与网格主轴尺度比 |
| DP3 | 3D Diffusion Policy | 在增广合成点云示范上训练的下游 3D 扩散策略 |
| VLM | Vision-Language Model | 本文使用 Qwen3-VL 做物体识别、子任务分解与可选自动过滤 |

## 核心信息

| 项 | 内容 |
|----|------|
| **机构** | 上海人工智能实验室（Shanghai AI Lab）、清华大学（Tsinghua）、香港中文大学（CUHK）、英伟达（NVIDIA） |
| **发表** | RSS 2026（项目页与仓库确认；arXiv:2602.10105v1，2026-02-10） |
| **真机平台** | 双 UR5e 机械臂 + XHands 灵巧手 + Microsoft Azure Kinect 深度相机 |
| **支持输入** | 任意视角单目 RGB 视频（含互联网视频及 Wan2.2 / Veo3 生成视频） |
| **开源状态** | **部分开源**：[mujc2021/DexImit-Open](https://github.com/mujc2021/DexImit-Open)（README 标 MIT）发布 15 阶段数据生成管线；未含 DP3 策略训练与真机部署代码 |

## 为什么重要

- **填补双手长时程数据缺口：** 相比单手操作，双手协作（固定+切割、多杯堆叠、调制饮品）难以用直接 RL 轨迹追踪完成；DexImit 以子任务调度与力闭合抓取解耦感知噪声与长程执行。
- **反直觉的关键工程结论：** 尺度增广（`[0.8, 1.2]`）时**复用原抓取和运动、仅调手指开合**，比“对每个缩放实例重新生成抓取”更稳定——后者反而引入跨示范监督冲突，导致真机掉点至不如不做尺度增广。
- **兼容生成视频数据源：** 实验验证 Veo3 等文本生视频在短时任务上具备较高可用率，为长尾操作数据供给打开新通道。

## 流程总览

```mermaid
flowchart LR
  Vid["单目 RGB 视频\n真实拍摄 / 互联网 / Wan2.2 / Veo3"] --> Recon["1. 近度量 4D 重建\nQwen3-VL + GSAM2 + ST2 + 手先验尺度\n+ SAM3D + FPose++ + WiLoR"]
  Recon --> World["桌面法向与双手平分线\n建立世界系 T_{c→w}"]
  World --> Sched["2. 子任务分解与调度\nAction-Centric Scheduling\npregrasp / grasp / motion / release"]
  Sched --> Gen["3. 源动作生成\nBODex 力闭合优化 + 姿态排序\n+ cuRobo 关键帧规划"]
  Gen --> Filter["可选: Qwen3-VL 对比回放\n自动数据过滤"]
  Filter --> Aug["4. 综合数据增广\n位姿 / 尺度[0.8,1.2] / 相机视角 / 点云噪声"]
  Aug --> Policy["DP3 策略训练\n零样本部署双 UR5e + XHands"]
```

## 核心原理（方法栈）

### 1）近度量 4D 手–物重建（§III-A）

利用人手尺寸方差小的先验，首帧用 **align-render-align**（平行射线去遮挡后比对完整网格与可见点云的 PCA 主轴长度比）求解全局尺度 `s` 将 SpatialTracker v2 深度转为近度量深度 `D̂`，再用同样步骤对齐 SAM3D 物体网格；物体与手部分别用 FoundationPose++ 与 WiLoR 追踪。最后由桌面掩码法向定 `z_w`、首帧双手垂直平分线投影定 `x_w` 构建世界系 `T_{c→w}`（默认 `x=0.6`）。

### 2）Action-Centric 双手调度（§III-B，Algorithm 1）

定义 Task `τ=(E_τ, o_τ, S_τ, k_τ)` 与子动作 `a_s ∈ {pregrasp, grasp, motion, release}`，通过按起始时间排序的优先队列动态派发多臂任务，统一支持单手、双手协作与双手异步并发长时程任务。

### 3）力闭合抓取与关键帧运动规划（§III-C）

凸包对跖点初始化后，按 BODex 目标联合最小化力旋量残差、接触距离、手物碰撞与手手穿透；候选抓取按与重建人手姿态的距离排序，并在仿真中逐一检验稳定性取首个达标解 `g*`。抓持后视手–物为刚体，以关键帧相对变换 `T_o^{t→t'}` 生成末端目标交由 cuRobo 规划。

### 4）四维综合数据增广（§III-D & Appendix A.2）

- **物体位姿**、**物体尺度 `[0.8, 1.2]`**（复用源抓取仅调手指开合）、**相机位姿**、**点云观测噪声**（*注：原文 §III-D 正文与附录 A.2 参数写法不一致：正文写随机移除 30% 点且法向 30% 扰动；附录 A.2 写保留 85% 点并用 15% 沿法向加 `σ=0.015` 噪声点补齐*）。

## 实验与评测

### 4D 物体轨迹重建消融（100 个短时任务，Table I）

TA+PCR 11% · VGGT+PCR 32% · TA+RANSAC 38% · DA3+PCR 45% · ST2+PCR 76% · **ST2+FPose++ 82%**。

### 仿真数据质量对比（每视频增广 100 条训练 DP3，Table II）

| 方法 | Put Cup | Grapefruit | Fruits | Pour | Pot | Stack Cups (6 杯) |
|---|---:|---:|---:|---:|---:|---:|
| RigVid | 96% | - | 100% | 50% | - | - |
| DexMan | 94% | 98% | - | - | - | - |
| **DexImit** | **100%** | **100%** | **100%** | **100%** | **78%** | **52%** |

- **运行效率（Table III）：** 单段 5 / 10 / 20 s 视频总耗时 **173.1 / 201.1 / 256.6 s**（3D 生成固定约 61 s，候选筛选约 29–33 s）。
- **零样本真机（§IV-D）：** 双 UR5e + XHands 评测 4 个元任务（Place Apple、Place Potato&Pepper、Place Pot、Pour Water）；消融证明去掉尺度增广、重新生成缩放抓取（`regen grasp`）与去掉点云噪声均明显掉点。

## 结论

**DexImit 把“单目视频转双手灵巧数据”做成了一套抗噪的工程流水线，其核心护城河在于“力闭合+调度解耦”与“缩放复用源抓取”这两个避免监督冲突的设计。**

1. **ST2 + FPose++ 是最关键重建组合** — 4D 物体轨迹成功率从早期方法的 11%–45% 跃升至 82%，时序深度一致性决定下游成败。
2. **缩放增广不要重生成抓取** — `regen grasp` 引入的动作多模态冲突比尺寸误差更伤模仿学习策略，复用源轨迹仅调指节是更稳妥的工程实践。
3. **长视频仍受串联误差制约** — 短时任务可高度自动化；长程任务（如 6 杯金字塔、调饮品）在无人工修正子任务/重建时可用率显著下降。
4. **单视频约 3–4 分钟** — 吞吐适合离线批量建库，固定开销主要在 SAM3D 单图 3D 生成与抓取筛选。
5. **开源范围聚焦数据端** — `DexImit-Open` 可复现到 `data_record.npz` 与 SAPIEN 回放渲染；DP3 训练与真机下发需自行衔接。

## 与其他工作对比

| 对象 | 差异 |
|---|---|
| [VideoManip](./paper-videomanip.md) | VideoManip 针对单手任务并直接用 ContactOpt + DRO 抓取 + DemoGen；DexImit 面向**双手协作与长时程**，引入 Action-Centric 调度、BODex 力闭合优化与 cuRobo 运动规划 |
| [Do as I Do](./paper-do-as-i-do.md) | Do as I Do 用 MuJoCo Warp 采样式动力学优化直接跟踪整段含噪轨迹；DexImit 通过关键帧刚体规划与子任务调度规避逐帧重建抖动 |
| [UniDex](./paper-unidex.md) | UniDex 基于带深度的 RGB-D 标注数据集预训练通用 3D VLA；DexImit 直接消费无深度单目 RGB 视频与生成视频 |

## 源码运行时序图

以下时序图对齐官方仓库 [`mujc2021/DexImit-Open`](../../sources/repos/deximit-open.md) 入口 `pipeline.sh`（未在本地运行验证）：

```mermaid
sequenceDiagram
  autonumber
  actor User as 用户 CLI
  participant Sh as pipeline.sh
  participant Recon as 阶段1-10 感知与对齐脚本
  participant FP as estimate_obj_pose.py (FPose++)
  participant Wld as compute_world_coordinates.py
  participant Pack as generate_data_with_physical_correction.py
  participant Gen as gen_traj.py (BODex/cuRobo/SAPIEN)

  User->>Sh: bash pipeline.sh [--gpu N] demo/apple [output_dir]
  Sh->>Recon: extract_frames → WiLoR → GSAM2 → ST2 → scale → sam3d → align
  Recon-->>Sh: depth_frames / masks / aligned_obj.glb / hand_poses
  Sh->>FP: 6D 物体位姿跟踪 (Cutie + FoundationPose++)
  Sh->>Wld: --obj_x 0.6 输出 T_camera_world.npy
  Sh->>Pack: 结合 rectify.json 打包世界系 data/<task>/
  Sh->>Sh: render_video.py 生成前后视角预览
  Sh->>Gen: 合成力闭合抓取 + cuRobo 规划 + SAPIEN rollout
  Gen-->>User: 输出 data_record.npz 与 data_render_<task>.mp4
```

*注：默认使用人工 JSON 标注（`label_hand_centric.json`），若取消注释 `annotate.py` 可启用 Qwen3-VL-32B 自动标注（需 2×4090 或 1×A100 80 GB）。*

## 局限与风险

- **仅限刚体与桌面场景：** SAM3D 假设物体刚体，不支持软体、铰接体与移动操作。
- **不支持复杂手内操作：** 严重遮挡下难以从单目视频准确恢复手内重排过程。
- **多模块串联误差：** 论文随机抽样 100 个失败样本做归因分析，长视频往往需要人工介入修正子任务分解或重建误差。
- **原文参数小差异：** §III-D 正文与附录 A.2 的点云噪声增广比例表述不一致，复现 DP3 训练时需自行验证超参。

## 工程实践

| 项 | 核查结论（2026-12-30） |
|---|---|
| 官方仓库 | [mujc2021/DexImit-Open](https://github.com/mujc2021/DexImit-Open)（最近推送 2026-05-17，42 stars；README 标 MIT，因含第三方子模块 GitHub 标 `NOASSERTION`） |
| 已发布内容 | 15 阶段单目视频 → 双手轨迹生成管道 + `demo/apple` 示例 |
| 未发布内容 | DP3 策略训练、大规模点云增广脚本与真机 UR5e + XHand 部署代码 |
| 算力与权重 | 手动标注需单卡 24 GB（4090/3090）；Qwen3-VL 自动标注需 2×4090 或 1×A100 80 GB；`ckpts/sam3d/` 需手动申请放置 |
| 源码运行时序图 | 见上文（对齐 `pipeline.sh`） |

## 关联页面

- [具身数据纵深路线](../../roadmap/depth-embodied-data.md) — Stage 4 扩增与合成（单目视频 → 双手灵巧轨迹）
- [VideoManip](./paper-videomanip.md) — 单手纯 RGB 视频重建与操作对照
- [Do as I Do](./paper-do-as-i-do.md) — 动力学重定向路线对照
- [UniDex](./paper-unidex.md) — 通用 3D VLA 预训练套件对照
- [模仿学习方法页](../methods/imitation-learning.md)
- [Manipulation（操作任务）](../tasks/manipulation.md)

## 参考来源

- [deximit_arxiv_2602_10105.md](../../sources/papers/deximit_arxiv_2602_10105.md) — 论文 v1 HTML 全文摘录
- [deximit.md](../../sources/sites/deximit.md) — 官方项目页核查
- [deximit-open.md](../../sources/repos/deximit-open.md) — 官方 GitHub 仓库入口与 15 阶段核查
- [深蓝具身智能：2027 年灵巧手要铺开，得解决两件事儿](../../sources/blogs/wechat_shenlan_dexterous_hand_2026_review_2027_outlook_2026-12-30.md) — 二手盘点线索

## 推荐继续阅读

- [DexImit arXiv HTML 全文](https://arxiv.org/html/2602.10105)
- [DexImit 官方项目页](https://mujc2021.github.io/deximit/)
- [DexImit-Open GitHub 仓库](https://github.com/mujc2021/DexImit-Open)
