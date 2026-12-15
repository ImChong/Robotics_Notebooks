---
type: method
tags: [perception, grasping, manipulation, point-cloud, rgbd, 6dof, deep-learning]
status: complete
updated: 2026-12-11
related:
  - ../entities/paper-f2g-pose.md
  - ../queries/robot-perception-stack-selection-loop.md
  - ../tasks/manipulation.md
  - ../entities/anygrasp.md
  - ../entities/paper-graspmf.md
  - ../entities/paper-transgraspnet.md
  - ./contact-net.md
  - ./visual-servoing.md
  - ../concepts/contact-rich-manipulation.md
  - ../queries/grasp-policy-selection.md
  - ../entities/paper-mango-grasp.md
  - ../comparisons/anygrasp-vs-graspnet.md
original:
  - ../../sources/papers/contact_graspnet_reading_arxiv_2103_14127.md
sources:
  - ../../sources/repos/anygrasp-sdk.md
  - ../../sources/papers/perception.md
  - ../../sources/papers/transgraspnet_arxiv_2607_29567.md
summary: "抓取位姿估计是把 RGBD / 点云观测映射为 6-DoF（或 7-DoF）抓取候选的感知任务，主流路线沿 GraspNet → Contact-GraspNet → GSNet/Graspness/AnyGrasp 演进，从「采样+评估」逐步走向「全场景稠密预测 + 时序关联」。"
---

# Grasp Pose Estimation（抓取位姿估计）

**抓取位姿估计 (Grasp Pose Estimation)** 解决「相机看到一堆物体，应该把夹爪放在哪、怎么转、张多大」这一感知子问题：把 **RGBD / 深度 / 点云** 观测映射为一组可执行的 **6-DoF**（位置 + 朝向）或 **7-DoF**（再加夹爪开度）**抓取候选** 与对应的 **质量分数**，作为下游规划与执行的输入。它是 [Manipulation](../tasks/manipulation.md) 闭环中「视觉 → 抓取规划」一环的核心。

## 一句话定义

> 给定一帧 RGBD/点云，**稠密**或**稀疏**地输出 $(R, t, w, q)$ 候选集合——其中 $R \in SO(3)$ 表示夹爪朝向，$t \in \mathbb{R}^3$ 表示接近点，$w$ 是夹爪开度，$q \in [0, 1]$ 是质量/可执行性分数。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| DoF | Degrees of Freedom | 自由度，人形通常 20–50+ 关节 |
| Manipulation | Robot Manipulation | 抓取、移动、操作物体的任务总称 |
| CAD | Computer-Aided Design | 计算机辅助设计，硬件结构建模 |
| SDK | Software Development Kit | 软件开发工具包 |
| RGB | Red-Green-Blue | 彩色图像通道，常与深度 (RGB-D) 配合 |
| IK | Inverse Kinematics | 满足末端/姿态约束求解关节角的运动学逆解 |
| AP | Average Precision | GraspNet 评测的平均精度指标 |
| MPPH | Mean Picks Per Hour | bin clearing 每小时平均抓取数（吞吐） |
| GPD | Grasp Pose Detection | 第一代「采样 + 打分」抓取检测方法 |

## 为什么重要

- 抓取位姿是感知到规划的接口：候选质量与覆盖度直接决定下游 IK / 避碰能否找到可执行解，以及一次抓取成功率。
- 以 Contact-GraspNet 原文为例（杂乱场景、51 个未见物体、Franka 真机）：接触点锚定的稠密生成取得 90.20% 成功率、首次尝试 84.31%，对比 6-DoF GraspNet + CollisionNet 的 80.39% / 68.63%，说明表征设计对一次抓成率影响明显。
- 单帧推理约 0.28 s（全场景），使反应式闭环抓取成为可能（原文论断）。

## 核心原理（接触点锚定表征）

以 Contact-GraspNet（arXiv:2103.14127）为例说明稠密预测的核心设计：

- **表征降维**：多数两指抓取至少一个接触点可见，故把真值抓取投影到点云接触点 $c$，抓取位置 $t_g = c + \tfrac{w}{2} b + d\,a$，旋转 $R_g = [b,\ a\times b,\ a]$（$a$ 接近向量、$b$ 基线向量、$d$ 基线到夹爪基座的固定距离）；只需估计 3-DoF 旋转与宽度，即 4-DoF 而非完整 SE(3)。
- **网络与损失**：PointNet++ U 形网络，输入 20000 点、在 2048 个最远点上预测；接触分类用 BCE（仅反传 top-512 误差点以缓解不平衡），位姿用 5 个夹爪关键点的 ADD-S 式最小距离损失并以接触置信度加权，宽度用 10 个 bin 的加权多标签 BCE。
- **数据**：ACRONYM（8872 个 ShapeNet 网格、1770 万条仿真抓取）渲染杂乱桌面点云，5 mm 内的点记为正接触点。
- **推理**：置信度阈值（0.23）+ 接触点最远点采样保证覆盖，再按可达性与碰撞选最优；可选实例分割按接触点归属过滤，对欠分割容忍。

## 任务参数化

不同方法在 **抓取表示** 上略有差异，主流约定如下：

| 维度 | 含义 | 常见取值 |
|------|------|----------|
| 接近点 $t$ | 夹爪指尖中心或掌心目标点 | 取自点云的某个 surface point |
| 朝向 $R$ | 接近方向 + 绕轴旋转 | SO(3) 全 6 自由度，或退化为「接近向量 + 平面内角度」 |
| 开度 $w$ | 夹爪闭合前的张开宽度 | 离散区间或连续值 |
| 质量 $q$ | 学习侧打分 / 可执行性 | $[0,1]$ 概率或 antipodal 几何分数 |
| 表征空间 | 抓取所在的几何位置 | **场景级（场景中任意点）** vs **物体级（已知 CAD / 掩码）** |

> **6-DoF vs 7-DoF**：在平行夹爪设定下，**6-DoF** 指位姿，**7-DoF** 是 6-DoF + 开度，多数 SDK（如 [AnyGrasp](../entities/anygrasp.md)）按 7-DoF 输出。

## 主要技术路线

抓取位姿估计的现代脉络可大致划分为三代，逐渐从 **稀疏候选 + 评估** 走向 **稠密场景预测 + 时序关联**：

### 第一代：候选采样 + 打分

- **代表**：GPD (Grasp Pose Detection)、PointNetGPD。
- **机制**：在表面点附近 **采样** 大量候选夹爪位姿（基于法向量 / 局部几何），用一个分类器/打分网络评估每个候选的可抓性。
- **问题**：候选生成与评估解耦，时间复杂度高；候选覆盖度依赖采样启发式。

### 第二代：端到端稠密预测（GraspNet 起点）

- **代表**：**GraspNet-1Billion**（Fang et al., CVPR 2020）。
- **机制**：在场景点云每个采样点上直接 **回归** 一组 6-DoF 抓取参数 + 质量分数，单次前向得到稠密候选；同时发布 GraspNet-1Billion 数据集（百万级真实标注抓取）作为评测基准。
- **意义**：把抓取检测变成「分割/回归」式的稠密任务，与 PointNet++ / 稀疏卷积主干自然对接。

### 第三代：接触一致 + 物理 / 时序约束

- **Contact-GraspNet**（NVIDIA, ICRA 2021）：以 **接触点 (contact point)** 为锚 —— 在场景中每个 3D 点上回归 **基线方向 + 接近向量 + 抓取宽度**，把抓取参数化压缩到接触面，显著降低输出维度，提升稠密预测稳定性。强调在 **杂乱堆叠** 与 **未知物体** 上的泛化。
- **GSNet / Graspness**（Wang et al., 2021；SJTU MVIG）：先学一个「**抓取适宜度热图 (graspness)**」对场景做体素级前景筛选，把后续的角度/宽度预测集中在高 graspness 区域，进一步压缩候选预算。
- **[AnyGrasp](../entities/anygrasp.md)**（Fang et al., T-RO 2023）：在 GSNet 基础上叠加 **跨帧时序关联** 与 **COG 稳定分数 + 障碍感知**，把抓取从「单帧检测」推到 **动态跟踪 + bin clearing** 端到端 SDK。

```mermaid
flowchart LR
  raw["RGBD / 深度<br/>点云"] --> bkb["3D 主干<br/>(PointNet++ / 稀疏卷积 / Minkowski)"]
  bkb --> repn{"抓取表征"}
  repn -- "采样 + 打分" --> first["GPD / PointNetGPD<br/>(第一代)"]
  repn -- "稠密 6-DoF 回归" --> graspnet["GraspNet-1Billion<br/>(第二代基线)"]
  repn -- "接触点锚定 + 局部回归" --> cgn["Contact-GraspNet<br/>(NVIDIA, ICRA 2021)"]
  repn -- "graspness 热图 + 多任务头" --> gsnet["GSNet / Graspness"]
  gsnet --> any["AnyGrasp<br/>(SDK + 时序关联)"]
  first --> down["下游：排序 → 碰撞检查 → 规划 → 执行"]
  graspnet --> down
  cgn --> down
  any --> down
```

## 输入模态与几何前处理

| 模态 | 优势 | 风险 |
|------|------|------|
| **结构光 / ToF 深度** | 直接给出 3D 几何，主流抓取数据集（GraspNet-1Billion 等）默认形态 | 反光 / 透明物体深度缺失；远距离精度下降 |
| **RGBD** | 颜色辅助语义 / 物体分割与开放词汇接入 | 需对齐 RGB 与深度内外参；模型主干更重 |
| **多视点点云融合** | 提升遮挡侧覆盖与 7-DoF 估计精度 | 需手眼标定与相对位姿，鲜见 SDK 默认配置 |
| **单目 RGB → 深度估计** | 在没有深度相机时可作为兜底，配合 AnyGrasp 等管线落地 | 单目深度噪声大；几何细节缺失会导致抓取偏移 |

常见前处理：**离群点 / 平面剔除（RANSAC 桌面分割）→ 工作空间裁剪 → 体素下采样 → 法向量估计**。这些步骤直接影响稠密预测网络的有效感受野与负样本分布。

## 训练数据与标签生成

- **GraspNet-1Billion**：约 **9 万** 张 RGBD、**100** 个物体、**百万级** 抓取标签；由 **解析 antipodal 评分** 自动生成，是第二/第三代方法的事实标准训练集。
- **ACRONYM / DexNet 系列**：早期仿真生成的大规模抓取标签库，倾向单物体设定。
- **Contact-GraspNet** 标签：在 ACRONYM 等基础上做 **接触点投影**，把抓取标注降到点级，方便稠密监督。
- **AnyGrasp** 训练数据：在 **约 144 个真实物体、268 场景** 上扩展 GraspNet-1Billion，并通过 **相邻多视点** 自构造时序关联监督。

**生成式分布支路（少步 MeanFlow · 单物体 ACRONYM）：** [GraspMF](../entities/paper-graspmf.md)（arXiv:2608.26076，Purdue）在 $\mathrm{SO}(3)\times\mathbb{R}^3$ 积群上用 **Lie Group-constrained MeanFlow** 采样平行夹爪抓取，**≤5 NFE** 对齐 SE3Dif / EquiGraspFlow 的 SR/EMD，**15.5 ms**（T=5）；与上文「候选采样+打分 / 稠密回归」正交，强调 **多模态覆盖 + 毫秒重规划**。**确认未开源**。

## 评测指标

- **AP / AP_seen / AP_similar / AP_novel**（GraspNet 标准）：按物体集合的可见性分层评估，看泛化能力。
- **Top-K 成功率**（仿真物理执行）：抓起最优 K 个候选的实际成功率，是 AP 的物理化补充。
- **MPPH (Mean Picks Per Hour)**：bin clearing 场景下的 **吞吐**，AnyGrasp 等 SDK 常报。
- **抓取稳定性**：执行后保持时长、滑移率（结合触觉反馈，参见 [Contact-Rich Manipulation](../concepts/contact-rich-manipulation.md)）。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as demo.py
  participant D as RGB-D 文件
  participant G as GraspDetector
  participant V as Open3D
  U->>G: 构造并检查 detector
  U->>D: load_point_cloud 读深度、颜色和相机内参
  D->>U: 形成相机坐标系点云与颜色
  U->>G: 传入点云及 workspace 或 steering 配置
  G->>U: 返回抓取候选
  U->>U: 对稀疏候选做 NMS 和分数排序
  opt 启用可视化
    U->>V: 显示点云与抓取夹爪几何
  end
```

以 AnyGrasp 公布的 Python 检测示例为例。模型推理封装在 GraspDetector SDK 中，图覆盖可见的输入、调用与可视化边界。

> 核对依据（2026-12-07，静态阅读）：[`graspnet/anygrasp_sdk@b8eaafc9`](https://github.com/graspnet/anygrasp_sdk/tree/b8eaafc9eca7babd5208e7a5ade3c561060be4c5) 的 [`grasp_detection/demo.py`](https://github.com/graspnet/anygrasp_sdk/blob/b8eaafc9eca7babd5208e7a5ade3c561060be4c5/grasp_detection/demo.py)、[`grasp_detection/README.md`](https://github.com/graspnet/anygrasp_sdk/blob/b8eaafc9eca7babd5208e7a5ade3c561060be4c5/grasp_detection/README.md)。

## 工程实践

- **选型落点**：未知物体、杂乱桌面、单帧深度 → 稠密接触锚定类方法（Contact-GraspNet / GraspNet 系）；需要 SDK 与时序关联 → [AnyGrasp](../entities/anygrasp.md)；选型细则见 [抓取策略选型](../queries/grasp-policy-selection.md)。
- **局部区域裁剪**：Contact-GraspNet 原文在目标物体质心周围取立方体区域（边长为最大跨度的 2 倍，限 0.3–0.6 m）以提高接触点覆盖；全场景预测的平均成功率相近但覆盖显著降低。
- **噪声训练**：原文消融显示训练时加高斯噪声对真实传感器泛化有帮助。
- **候选筛选**：置信度阈值 + 最远点采样 + 可达性 / 碰撞过滤，最后执行最高置信度者。

## 局限

- 原文失败案例：需接近最大宽度才能抓的厚物体，以及小物体，接触置信度偏低。
- 原文定位于有完整表面接触的稳定抓取，不覆盖无可见接触的抓取（如握把手）。
- 平行二指夹爪、结构化杂乱桌面设定；训练只用仿真数据，真机验证规模为 9 个场景、51 个物体（原文）。
- 本页对 GraspNet-1Billion、Graspness、AnyGrasp 的描述依据既有 wiki 内容，未在本次原文通读范围内核对。

## 继续阅读

- [AnyGrasp（抓取感知 SDK）](../entities/anygrasp.md) 与 [AnyGrasp vs GraspNet](../comparisons/anygrasp-vs-graspnet.md)：工程化与选型。
- [Query：抓取策略选型](../queries/grasp-policy-selection.md)、[GraspMF](../entities/paper-graspmf.md)（生成式分布支路）、[Visual Servoing](./visual-servoing.md)（抓取后对齐）。

## 与下游的衔接

- **碰撞与可达性过滤**：网络输出的高分候选不等于「可执行」，仍需结合机械臂 IK / 运动规划做 **可达性筛选**，常见做法是把抓取候选送入 [cuRobo](../entities/curobo.md) 或 MoveIt 做并行检查。
- **接触执行**：抓取位姿只给到「接近 + 闭合」前的目标，**最后几厘米**通常切换到 [Visual Servoing](./visual-servoing.md) / 阻抗控制（[Impedance Control](../concepts/impedance-control.md)）以吸收深度与标定误差。
- **触觉闭环**：抓握后通过触觉反馈判定滑移 / 重抓，把检测式 grasp pose 与 [Tactile Sensing](../concepts/tactile-sensing.md) 串联，构成 **完整抓取闭环**。
- **物体 6D 跟踪 vs 抓取候选**：若任务需要 **多物体在世界系的因果位姿轨迹**（含遮挡恢复与在线 mesh），而非单帧夹爪 6-DoF 候选，见 [Point2Pose](../entities/paper-point2pose.md)（无 CAD RGB-D 跟踪 + TSDF）。

## 常见误区

- **6-DoF ≠ 物理可执行**：网络打分高的候选不保证 IK 解存在或避碰通过，**显式碰撞检查仍不可省略**。
- **AP 高 ≠ 真实成功率高**：AP 评测基于离线匹配，未考虑控制误差与摩擦不确定性；仿真物理或真机试验是必要补丁。
- **稠密 ≠ 一定更好**：稠密预测的输出量大、显存高，下游排序与碰撞检查会成为瓶颈；很多场景下 **graspness 热图 + Top-K** 比裸稠密候选更工程友好。
- **平行夹爪假设**：本页谱系默认 **平行二指夹爪**；多指 / 灵巧手抓取是另一套表征（接触面分配、力闭合），见 [In-hand Reorientation](./in-hand-reorientation.md) / [Contact-Rich Manipulation](../concepts/contact-rich-manipulation.md)。

## 关联页面

- [DexNDF](../entities/paper-dexndf.md)：用物体与手型条件的关节先验修正候选，不代替接触验证。

- [F2G-Pose](../entities/paper-f2g-pose.md) — 无实例 CAD 的单帧 RGB-D 物体 6D 位姿、尺寸与补全点云，可作为抓取规划上游输入；不直接输出夹爪抓取候选。

- [Manipulation（操作任务）](../tasks/manipulation.md) — 抓取位姿估计在操作闭环中的位置
- [操作 / 抓取感知工具索引（Reference）](../../references/repos/manipulation-perception.md) — AnyGrasp SDK / GraspNet-1Billion / SAM 2 开源工具入口
- [TransGraspNet（论文实体）](../entities/paper-transgraspnet.md) — 透明含液器皿：边界/深度一致 + GraspNet 候选物理重打分（arXiv:2607.29567）
- [AnyGrasp（抓取感知 SDK）](../entities/anygrasp.md) — GraspNet 系第三代代表，工程化 SDK
- [ContactNet](./contact-net.md) — 与 Contact-GraspNet 在「接触面预测」思路上同源
- [Visual Servoing](./visual-servoing.md) — 抓取位姿之后的亚毫米级对齐方案
- [Contact-Rich Manipulation](../concepts/contact-rich-manipulation.md) — 抓握后接触阶段的执行层
- [cuRobo](../entities/curobo.md) — 抓取候选 → 规划 / 避障的下游求解器
- [Query：抓取策略选型](../queries/grasp-policy-selection.md) — 开放场景 vs 已知物体 / 稀疏 vs 稠密 / 几何 vs 学习的方案组合指南
- [AnyGrasp vs GraspNet：抓取检测家族选型对比](../comparisons/anygrasp-vs-graspnet.md) — 白盒基线 vs SDK 工程闭环、单帧 vs 跨帧、开源 vs License 三对取舍
- [MANGO-Grasp](../entities/paper-mango-grasp.md) — 多指跨手型马氏场，不是平行爪 6-DoF
- [GraspMF](../entities/paper-graspmf.md) — ACRONYM 积群 MeanFlow 生成抓取（≤5 NFE；未开源）
- [Point2Pose](../entities/paper-point2pose.md) — 无 CAD 多物体 6D 位姿跟踪与在线 TSDF（ECCV 2026；已开源）

## 参考来源

- Fang H., Wang C., Gou M., Lu C. (2020). *GraspNet-1Billion: A Large-Scale Benchmark for General Object Grasping*. CVPR.
- Sundermeyer M., Mousavian A., Triebel R., Fox D. (2021). *Contact-GraspNet: Efficient 6-DoF Grasp Generation in Cluttered Scenes*. ICRA. — <https://arxiv.org/abs/2103.14127>
- Wang C., Fang H., Gou M., et al. (2021). *Graspness Discovery in Clutters for Fast and Accurate Grasp Detection*. ICCV.
- Fang H., et al. (2023). *AnyGrasp: Robust and Efficient Grasp Perception in Spatial and Temporal Domains*. IEEE T-RO. — <https://arxiv.org/abs/2212.08333>
- [sources/repos/anygrasp-sdk.md](../../sources/repos/anygrasp-sdk.md) — GraspNet 生态资料索引
- [sources/papers/transgraspnet_arxiv_2607_29567.md](../../sources/papers/transgraspnet_arxiv_2607_29567.md) — TransGraspNet：透明实验器皿几何–物理一致抓取
- 项目页：<https://graspnet.net/>

## 从姿态估计走到接触验证

[DexReach](../entities/paper-dexreach.md) 在机械臂可达姿态上重算手指接触及可承受载荷，再规划转运和在线过滤。抓取位姿评分不等于在该姿态下能抗住任务力，也不等于全流程安全保证。
