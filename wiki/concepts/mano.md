---
type: concept
tags:
  - hand-model
  - human-body-model
  - motion-retargeting
  - dexterous-manipulation
  - parametric-model
  - hand-object-interaction
  - max-planck
status: complete
updated: 2026-12-10
original:
  - ../../sources/papers/mano_embodied_hands_arxiv_2201_02610.md
  - ../../sources/sites/mano-is-tue.md
sources:
  - ../../sources/papers/mano_embodied_hands_arxiv_2201_02610.md
  - ../../sources/sites/mano-is-tue.md
related:
  - ./smpl-x.md
  - ./motion-retargeting.md
  - ./motion-retargeting-pipeline.md
  - ../methods/uhas-unified-hand-action-space.md
  - ../methods/wilor.md
  - ../entities/dataset-ho-3d.md
  - ../entities/paper-oscar.md
  - ../entities/paper-vidihand.md
  - ../entities/paper-silhand.md
  - ../entities/paper-4d-hof.md
  - ../queries/contact-wrench-closed-loop.md
  - ../../roadmap/depth-motion-retargeting.md
summary: "MANO（Romero 等，SIGGRAPH Asia 2017）是 MPI-IS 基于 2,018 次手部 3D 扫描构建的参数化人手网格模型，以低维形状基、测地局部化姿态矫正混合形状与 PCA 姿态协同将手腕与 15 个手指关节驱动为可微网格；它既是手部数据集与视觉重建的标准输出接口，也是人→灵巧手重定向与跨本体动作空间的上游人体手部锚点，使用受限于非商业科研许可。"
---

# MANO（参数化人手网格模型）

**MANO**（*hand Model with Articulated and Non-rigid defOrmations*，Romero、Tzionas & Black，SIGGRAPH Asia 2017 / *ACM TOG* 36(6)，[arXiv:2201.02610](https://arxiv.org/abs/2201.02610)）是马克斯·普朗克智能系统研究所（MPI-IS）基于高分辨率 3D 手部扫描学习的参数化人手统计模型，用低维形状参数与关节姿态（或 PCA 协同系数）驱动可微三角网格，并可与 SMPL 全身模型拼接为 **SMPL+H**（及后继 [SMPL-X](./smpl-x.md) 的手部自由度）。

## 一句话定义

**用形状基、测地局部化姿态矫正混合形状与线性混合蒙皮（LBS）将人手形态与 15 个手指关节的弯曲压缩为低维可微参数，作为手-物交互数据集、单目手部重建与「人手→灵巧手」重定向的通用中间表征。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MANO | hand Model with Articulated and Non-rigid defOrmations | 本文定义的参数化可微手部网格与姿态模型 |
| SMPL+H | SMPL + Hands | 将 MANO 双手拼接到 SMPL 身体后的 78-DoF 全身含手模型 |
| LBS | Linear Blend Skinning | 线性混合蒙皮，按蒙皮权重把模板网格随骨骼关节旋转变形 |
| PCA | Principal Component Analysis | 主成分分析，用于构建手部形状空间与低维姿态协同流形 |
| s2m | Scan-to-Mesh error | 评估拟合精度的扫描点到网格表面距离误差（单位 mm） |

## 核心信息

| 项目 | 内容 |
|---|---|
| 原始论文 | *Embodied Hands: Modeling and Capturing Hands and Bodies Together*，*ACM TOG* 36(6):245（2017-11），[arXiv:2201.02610](https://arxiv.org/abs/2201.02610) |
| 机构 | 马克斯·普朗克智能系统研究所（MPI-IS）；Body Labs Inc.（一作工作完成于 MPI-IS） |
| 采集规模 | 31 名受试者共 2,018 次 3dMDhand 扫描（约 50,000 顶点/次，0.2 mm RMS）；人工筛查后 1,554 次配准入库 |
| 骨架自由度 | 腕部全局旋转 + 15 个手指关节（均按 3-DoF 球关节建模，全空间 45 维局部姿态；或 6/10/15 维 PCA 协同） |
| 模型版本 | v1.0（2017-11）、v1.1（2018-05，shape space 单位方差缩放）、v1.2（2019-01，修 bug 与 3D viewer） |
| 许可边界 | **仅限非商业科研/教育/艺术用途**；需用户注册签署协议后从 [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/) 下载，**禁止随第三方仓库再分发** |

## 为什么重要

- [SilHand](../entities/paper-silhand.md) 使用多视角掩码和公制投影恢复手腕位姿、AMANO 解剖参数与 MANO 形状；标注几何与真实分割的评价分开。

- **手-物数据集与视觉估计的事实接口：** 从 [HO-3D](../entities/dataset-ho-3d.md)、HRDexDB、AffordPose 到单目/第一视角手部重建模型（如 [WiLoR](../methods/wilor.md)、HaMeR、[ViDiHand](../entities/paper-vidihand.md)、[4D-HOF](../entities/paper-4d-hof.md)），普遍输出统一的 MANO 形状 $\vec{\beta}$、姿态 $\vec{\theta}$ 与相机系平移，避免各数据集和检测器定义互不兼容的骨骼拓扑。
- **人→灵巧手重定向与跨本体桥接：** 灵巧操作与模仿学习管线常先从人类视频恢复 MANO 序列，再经 IK/优化或统一动作空间映射到五指灵巧手或机器人末端（例如 [OSCAR](../entities/paper-oscar.md) 将 2D 运动学骨架统一扩展到人类 MANO 手，[UHAS](../methods/uhas-unified-hand-action-space.md) 用 MANO 演示人手向真机 LEAP 手的微调热启动）。
- **全身+手联合表示的起点：** MANO 沿用 SMPL 手部网格顶点拓扑，先形成 **SMPL+H**，随后进一步被 [SMPL-X](./smpl-x.md) 并入作为标准手部子模型。

## 核心原理与参数结构

沿用 SMPL 顶点混合蒙皮框架，给定形状系数 $\vec{\beta}$ 与姿态参数 $\vec{\theta}$，手部网格生成定义为：

$$
M(\vec{\beta}, \vec{\theta}) = W\big(T_P(\vec{\beta}, \vec{\theta}),\, J(\vec{\beta}),\, \vec{\theta},\, \mathcal{W}\big), \qquad T_P(\vec{\beta}, \vec{\theta}) = \bar{T} + B_S(\vec{\beta}; \mathcal{S}) + B_P(\vec{\theta}; \mathcal{P})
$$

- **模板与蒙皮 $W(\cdot)$：** 以 SMPL 手部网格拓扑作为基准模板 $\bar{T}$，关节回归矩阵 $J(\vec{\beta})$ 从变形后的静息顶点线性回归出腕部及 15 个手指关节中心，再通过蒙皮权重 $\mathcal{W}$ 做线性混合蒙皮（LBS）。
- **形状基 $B_S(\vec{\beta}; \mathcal{S})$：** 对 31 名受试者平手（flat-hand）配准做 PCA 提取主成分，控制手长、掌宽与指粗等个体身份差异（v1.1 起对 `shapedirs` 做单位方差缩放）。
- **测地局部化姿态混合形状 $B_P(\vec{\theta}; \mathcal{P})$：** 传统 LBS 在手指大角度弯曲时易出现体积塌陷；$B_P$ 将旋转矩阵差 $R_n(\vec{\theta})-R_n(\vec{\theta}^*)$ 映射为顶点矫正位移。由于手部关节密集且 1-DoF 屈伸关节被按 3-DoF 球关节过参数化，论文在训练 $B_P$ 时引入基于模板测地距离 $D_{\mathrm{geo}}(t_i, \bar{T})$ 的加权惩罚 $\Lambda_P(i, j) = \mathcal{J}_j D_{\mathrm{geo}}(t_i, \bar{T})$，强制姿态矫正仅局部作用于邻近关节，抑制远端伪影与指节异常凸起。
- **低维 PCA 姿态协同流形：** 对轴角姿态参数（折叠至 $(-\pi,\pi]$）做 PCA。在训练集上，**6 / 10 / 15 个主成分分别解释 81% / 90% / 95% 的姿态方差**；在抗噪声/遮挡场景（如 SMPL+H 全身 4D 扫描拟合，每手取 6 维使全身由 66 DoF 升至 78 DoF）可用较少主成分正则化，而高信噪比纯手部追踪可放开至全 45 维。
- **左右手镜像统一：** 将左手扫描经矢状面镜像 $M=\mathrm{diag}(-1,1,1)$ 合并训练单一右手模型，再对 $\bar{T}$、$\mathcal{S}$ 与旋转共轭后的 $\mathcal{P}$ 做镜像导出左手模型。

```mermaid
flowchart LR
    Beta["形状参数 beta"] --> BS["形状混合形状 Bs(beta)"]
    Theta["关节姿态 theta (全 45 维或 PCA 协同)"] --> RMat["旋转矩阵偏差 Rn(theta) - Rn(theta*)"]
    RMat --> BP["测地局部化姿态矫正 Bp(theta)"]
    TBar["模板网格 T_bar"] --> Sum["静息变形网格 Tp = T_bar + Bs + Bp"]
    BS --> Sum
    BP --> Sum
    Sum --> JReg["关节回归器 J(beta)"]
    Sum --> LBS["LBS 蒙皮 W(Tp, J, theta, W_skin)"]
    JReg --> LBS
    Theta --> LBS
    LBS --> Mesh["可微手部三维网格 M(beta, theta)"]
```

## 实证与关键数值边界

根据原论文 §5.1 与 Appendix A 在独立未见测试集（6 名受试者、50 次右手扫描）上的消融：

| 对照设定 | 指标（scan-to-mesh 误差） | 解读 |
|---|---|---|
| 左右手镜像增广 vs 仅右手训练 | **0.93 mm** vs **1.05 mm** | 镜像左手扩增训练集既消除惯用手偏置又降低全空间拟合误差 |
| 启用姿态混合形状 $B_P$ vs 纯 LBS | **0.93 mm** vs **1.3 mm** | 显著缓解手指弯曲时的 LBS 体积塌陷与拟合偏差（固定个性化模板） |
| 学习全部模型参数 $(S,P,W,J,\bar{T})$ vs 未训练初值 | **1.01 mm** vs **2.90 mm** | 同时优化姿态与形状时，参数学习将误差降低超 60% |

## 工程实践与许可边界

- **不可随开源代码仓直接分发：** 依据 [MANO 许可协议](https://mano.is.tue.mpg.de/license.html)，模型权重与扫描数据归 Max-Planck 所有，**严禁第三方仓库重新打包分发或用于商业/监控/军事等用途**。复现下游项目（如 [HO-3D](../entities/dataset-ho-3d.md)、[WiLoR](../methods/wilor.md)）时，需自行到官网注册签署协议下载 `.pkl` 文件（注意区分 `v1.0` 与 `v1.1` `shapedirs` 缩放差异，以及左右手模型文件名）。
- **坐标系与旋转参数化对齐：** 论文默认姿态角在轴角表示与全空间 45 维 vs 低维 PCA（如 6/10/15 维 + `flat_hand_mean` 开关）间存在接口差异；同时如 `HO-3D` 评测器等下游工具对相机坐标系（OpenGL 右手系 $z<0$ vs OpenCV $z>0$）有强制校验，接入机器人重定向或视觉监督前须逐项核对 `use_pca`、`flat_hand_mean` 与腕部外参约定。
- **物理机器人重定向不能直接复制关节角：** MANO 将全部 15 个手指关节均建模为 3-DoF 球关节且不含碰撞/力矩约束，而多数灵巧手为 1-DoF/2-DoF 欠驱动或肌腱耦合机构；人→机迁移须经关键点/指尖/接触位姿优化（IK/QP 或接触保留重定向）与限位裁剪。

## 局限与常见误区

1. **线性 PCA 对罕见手势覆盖有限：** 低维 PCA 适合常见抓握正则化，但非常规手势会超出低维子空间（论文 §6.1 建议先用低维拟合再放开全空间精调）。
2. **不包含物理接触与软组织压扁形变：** 原论文明确指出模型训练时已按颜色阈值抠除绿色物体、未显式建模手-物接触或自接触，抓取场景可能出现指尖穿模或表面错配，也不建模指腹受压的局部接触形变。
3. **过参数化球关节 ≠ 解剖学真实自由度：** 不应对 MANO 的 45 维姿态参数做无约束采样当作生理可达手姿或物理抓握真值。

## 关联页面

- [SMPL-X（参数化全身人体模型）](./smpl-x.md) — 在 SMPL+H 基础上进一步统一 FLAME 面部，将 MANO 作为全身模型的双手自由度
- [Motion Retargeting（运动重定向）](./motion-retargeting.md) — 从 MANO/SMPL-X 人体运动向机器人关节轨迹转换的跨骨架方法
- [Motion Retargeting Pipeline](./motion-retargeting-pipeline.md) — 「视频重建 → MANO/SMPL-X → 运动学/物理重定向 → 跟踪控制」管线定位
- [UHAS（统一手部动作空间）](../methods/uhas-unified-hand-action-space.md) — 将 MANO 与 Allegro/LEAP/Shadow 纳入球面统一动作空间并做 MANO→真机手微调
- [WiLoR（实时双手检测与 MANO 重建）](../methods/wilor.md) — 单目 RGB 实时回归双手 MANO 参数与相机位姿的前端估计器
- [HO-3D（手-物三维交互数据集）](../entities/dataset-ho-3d.md) — 基于 MANO 参数标注三维手-物姿态的标准数据集（需自行从 MPI 下载资产）
- [OSCAR（世界模型动作条件化）](../entities/paper-oscar.md) — 以 MANO 栅格化骨架统一人类第一视角视频与多机器人具身的训练接口
- [ViDiHand（第一视角双手 4D 重建）](../entities/paper-vidihand.md) — 面向 egocentric 视频直接回归双手 MANO 轨迹的上游数据源
- [4D-HOF（流匹配 4D 手-物重建）](../entities/paper-4d-hof.md) — 以 WiLoR 的 MANO 初值结合深度与流匹配细化手-物接触
- [接触力旋量闭环选型指南](../queries/contact-wrench-closed-loop.md) — 区分 MANO 几何/运动学网格与物理接触力、阻抗及触觉闭环的边界
- [动作重定向纵深路线](../../roadmap/depth-motion-retargeting.md) — 对应 Stage 2 数据源与 Stage 6 灵巧手重定向进阶方向

## 参考来源

- [Embodied Hands 原论文全文精读（arXiv:2201.02610 / ACM TOG 2017）](../../sources/papers/mano_embodied_hands_arxiv_2201_02610.md)
- [MANO 官方主页、版本日志与非商业科研许可归档（mano.is.tue.mpg.de）](../../sources/sites/mano-is-tue.md)

## 推荐继续阅读

- [MANO 官方项目页与下载/许可入口](https://mano.is.tue.mpg.de/) — 获取 v1.1/v1.2 模型文件、3D viewer 与 SMPL+H 版本更新记录
- [SMPL-X 官方模型转换工具（smplx / transfer_model）](https://github.com/vchoutas/smplx/tree/master/transfer_model) — 在 SMPL / SMPL+H / SMPL-X 拓扑之间迁移参数
