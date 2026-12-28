---
type: entity
project_id: dgsfm
arxiv: "2607.09507"
venue: ACCV 2026
project: https://dgsfm.github.io/
code: https://github.com/sithu31296/DGSfM
tags: [paper, 3d-vision, structure-from-motion, monocular-depth, reconstruction, pose-estimation]
status: complete
updated: 2026-12-28
summary: "把单目深度作为全局 SfM 的尺度、图过滤与初值先验，最终仍以显式多视图几何优化恢复相机和三维点。"
original: ../../sources/papers/dgsfm-arxiv-2607-09507.md
sources:
  - ../../sources/papers/dgsfm-arxiv-2607-09507.md
  - ../../sources/sites/dgsfm.md
  - ../../sources/repos/dgsfm.md
related:
  - ../methods/visual-3d-reconstruction.md
  - ../methods/robot-visual-perception.md
  - ./colmap.md
  - ./paper-initfree-sfm.md
---

# DGSfM：深度引导、尺度感知的全局 SfM

[arXiv:2607.09507v3](https://arxiv.org/abs/2607.09507v3) · [PDF](https://arxiv.org/pdf/2607.09507v3) · [项目页](https://dgsfm.github.io/) · [源码](https://github.com/sithu31296/DGSfM) · [ACCV 2026 Best Paper Award](https://accv2026.org/awards/)

## 一句话定义

把单目深度作为全局 SfM 的尺度、图过滤与初值先验，最终仍以显式多视图几何优化恢复相机和三维点。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| SfM | Structure-from-Motion | 从多视图联合恢复相机与结构 |
| MDE | Monocular Depth Estimation | 单目深度估计 |
| RA | Rotation Averaging | 全局旋转平均 |
| MST | Maximum Spanning Tree | 最大生成树 |
| BA | Bundle Adjustment | 束调整，细化相机和三维点 |
| AUC | Area Under the Curve | 位姿误差阈值曲线下面积 |

## 核心信息

- 作者：Sithu Aung、Viktor Kocur、Yaqing Ding、Torsten Sattler、Zuzana Kukelova。
- 机构：捷克布拉格理工大学 VRG/FEE 与 CIIRC、布拉迪斯拉发考门斯基大学 FMPH、东南大学。
- arXiv 首版 2026-07-10；本页通读 2026-11-27 v3（28 页，正文与附录 A1–A3），ACCV 2026 Oral，会议官方授予 Best Paper Award。
- 输入：无序 RGB 图像（主要实验不提供真实内参）；匹配、单目深度与可信度；输出：全局一致相机位姿、焦距和稀疏/半稠密点云（COLMAP 格式）。公开代码，不等同于无需依赖或权重的即插即用模型。

## 为什么重要

传统全局 SfM 的对极几何只给相对平移方向，基线长短未知；重复纹理和错误闭环边即使通过局部几何验证，也可能使整张视图图变形。单目深度提供额外的尺度与三维一致性信息，但深度可能有跨图尺度漂移、域外错误，故只将其作为强先验而非直接当成最终真值。机器人 Real2Sim 场景资产重建可借鉴此流程，但需要额外校验机器人坐标系、绝对尺度、碰撞表面、动态物体与物理参数。

## 核心原理

1. 对各图像计算深度 $D_i$、置信度和稀疏/稠密特征匹配；RePoseD 估计边的相对旋转 $R_{ij}$、相对于首图深度的平移 $t_{ij}$、深度尺度比 $s_{ij}=s_j/s_i$ 与焦距（假设方形像素、主点居中）。
2. Doppelgangers++ 过滤外观相似而非同一物理表面的边；三元组内点支持分数为边内点数除以三元组内最大内点数，结合邻域去掉弱边。论文还用双向重投影和相对深度误差，剔除对极几何未发现的错误匹配：

$$
e_{ij}^{d} = \frac{|[R_{ij}X_i+t_{ij}]_z-s_{ij}D_j(x_j)|}{s_{ij}D_j(x_j)}
$$

其中 $X_i$ 是用图像 $i$ 的内参和深度反投影得到的相机坐标点，$x_j$ 为配对的像素，$z$ 为相机光轴方向。论文条件是该误差与像素重投影误差都低于阈值，两个方向均检查。

3. 对相邻边焦距取中位数，旋转平均得到全局 $R_i$；在对数尺度域联合优化每张图的尺度：

$$
\min_{\ell}\sum_{(i,j)} \rho_s(\ell_j-\ell_i-\log s_{ij}),\quad \ell_i=\log s_i,\quad \ell_1=0.
$$

$\rho_s$ 是鲁棒损失；固定一个尺度消除规范自由度，$\widetilde D_i=s_iD_i$ 只是共同重建尺度，并非证明物理绝对尺度正确。

4. 最大生成树上以相机根节点为原点，把缩放平移依次传递，$c_j^0=c_i^0-R_j^\top s_i t_{ij}$；用缩放后的深度反投影各轨迹观测，论文以聚合中位数初始化点坐标。
5. GLOMAP 式全局定位共同优化点和相机中心，使归一化的点-相机连线与世界系观测射线一致；最后重复 BA，最小化视觉重投影误差，而不是保留学习深度作为最终几何真值。

## 流程总览

```mermaid
flowchart TD
  A["无序 RGB 图像"] --> B["单目深度和置信度"]
  A --> C["局部或稠密特征匹配"]
  B --> D["RePoseD 相对位姿与尺度"]
  C --> D
  D --> E["视图图和深度一致性过滤"]
  E --> F["焦距及旋转平均"]
  E --> G["全局尺度平均"]
  F --> H["最大生成树相机初值"]
  G --> H
  G --> I["深度反投影轨迹点初值"]
  H --> I
  H --> J["全局定位"]
  I --> J
  J --> K["BA 联合细化"]
  K --> L["相机位姿、内参与 COLMAP 点云"]
```

## 源码运行时序图

以下是 2026-12-18 固定提交 72bafccc 的真实调用路径。命令逐阶段执行，所有阶段保持同一配置；稀疏 LoMa 输入无需单独稠密匹配阶段。

```mermaid
sequenceDiagram
    autonumber
    participant U as CLI 配置与场景
    participant P as priors 脚本
    participant D as HDF5 与 COLMAP DB
    participant R as DGSfM.run_mapping
    participant V as ViewGraph 和 RePoseD
    participant G as GlobalMapper
    U->>P: monodepth 和 disambiguation
    P->>D: 深度内参及场景配对分数
    U->>P: feats_corrs 和 colmapdb
    P->>D: 特征和匹配
    U->>R: run_sfm_colmapdb.py
    R->>D: read_colmap_database
    D-->>R: 相机、图像和边
    R->>V: 筛选边、估计相对位姿和深度过滤
    R->>V: triplet pruning 和最大连通分量
    R->>G: 焦距平均后旋转、尺度平均及轨迹生成
    G->>G: 最大生成树初始化与全局定位
    G->>G: 三轮 BA 和观测过滤
    G-->>R: 全局相机和三维点
    R->>D: save_colmap_model
    R->>R: 已知基准条件下计算位姿 AUC
```

## 实验与评测

论文表 1，均是作者报告，ETH3D 22 场景，IMC2021 为 9 场景抽 5/10/25 图像 bag 的评测，不能等同完整场景的实时性能。指标是相对位姿误差 AUC，而非物理尺寸误差。

| 前端及方法 | ETH3D AUC@1°/3°/5° | IMC2021 AUC@3°/5°/10° |
|---|---|---|
| GLOMAP + LoMa-B | 43.74 / 60.19 / 64.84 | 45.91 / 58.29 / 71.81 |
| DGSfM† + LoMa-B（无 Doppelgangers++） | 46.87 / 71.92 / 78.78 | 46.62 / 60.84 / 73.80 |
| DGSfM + LoMa-B | 51.60 / 78.25 / 85.43 | 46.59 / 59.91 / 75.59 |
| DGSfM + RoMa v1 | 61.00 / 82.63 / 88.33 | 50.66 / 63.03 / 76.30 |
| Dense-SfM + RoMa v1 | 60.92 / 78.41 / 82.63 | 48.48 / 60.79 / 73.90 |
| Pi3 + BA | 32.84 / 58.51 / 68.19 | 55.30 / 66.43 / 78.67 |

- 消融（ETH3D LoMa-B，AUC@5°）：完整 85.43，移除全局定位 70.64，移除尺度平均 80.16，随机初始化 81.18 ±0.97。MoGe1/MoGe2 为 85.53/85.43，UniDepthV2 81.29；更好的深度帮助，但不等于唯一瓶颈。
- 附录 LaMAR 的 NavVis 子集 LIN 993 图与 HGE 1,072 图：LoMa-B + DGSfM AUC@30° 为 63.74 / 23.49，GLOMAP 为 43.65 / 3.49。图像对使用 MegaLoc top-50 检索，不是所有全量图像穷举。
- ETH3D 13 场景点云评测：LoMa-B 的 5 cm 精度从 GLOMAP 65.07% 提升到 79.76%，但完整度从 9.14% 降到 7.49%；RoMa 前端达到 90.17% 精度、74.58% 完整度，而 MV-RoMa 精度 98.05%、完整度 23.81%。不要只看一个指标。
- 表 2 映射时间 DGSfM 13.99 s + 单目深度 3.35 s，GLOMAP 16.40 s；附录 A6 完整前端与映射平均 61.67 s vs 58.90 s（LoMa-B，共用边过滤），不能把映射时间当成端到端或宣称加速。实验硬件 V100 32GB 和 Xeon Gold 6150。

## 与其他工作对比

- [COLMAP](colmap.md)：增量式 SfM 依赖逐步注册、三角化和局部/全局 BA。本工作改进全局视图图与初始化，最终输出兼容 COLMAP。
- [InitFree-SfM](paper-initfree-sfm.md)：用深度增强物空间误差减少对全局位姿初值的依赖；DGSfM 则明确构建深度缩放的确定性初值，并保留 GLOMAP 式全局定位。
- 与前馈 Pi3、VGGT 等不同，方法没有把网络输出直接当成三维重建真值；在 IMC2021 小图像 bag 中，Pi3+BA 的 AUC 仍有优势。

## 工程实践

- 代码固定提交 [72bafccc](https://github.com/sithu31296/DGSfM/tree/72bafccc21874af7997481e11fdf317a9c587252)；Python 3.12、CUDA 12.8、PyTorch 2.8、cuDSS/BAE 是 README 推荐环境；PoseLib 使用 mdrpbench 分支。Doppelgangers++ checkpoint 需另行下载，其他模型首用自动下载，不包含整套复现依赖。
- 先运行单目深度 → 边歧义评分 →（稠密模式才需 dense_match）→ 特征/匹配 → COLMAP DB → 全局映射，产生 `cameras.txt`、`images.txt`、`points3D.txt`。有 GT 的 ETH3D/IMC2021 才运行当前源码的自动位姿评测。
- 论文与公开快照**并不完全一致**：论文式 8 双向同时检查重投影与深度；当前 `filter_inliers_by_depth_consistency` 取平均双向深度误差阈值，重投影约束在 RePoseD 求解器，不另在此处检查；论文轨迹点聚合是中位数、源码是均值；论文尺度迭代 30 次、重投影阈值 16、triplet 支持 0.6，而 ETH3D 配置和默认值当前组合为 10、12、0.3。三元组源码用中位支持分数且为连通性可放松阈值。不要声称默认配置严格复现论文。
- 独立核对：对固定源码提取原始 `focal2intrinsic`、`lift_and_transform` 和双向深度误差函数（AST 提取以避开未装 GPU 依赖），4/4 合成 CPU 数值断言通过，40 个核心源码文件 AST 解析通过。不是完整包导入或 GPU 重建、也未独立复现基准。

## 局限与风险

附录 A4 选出 263/1,559 个 IMC2021 场景，其中 DGSfM（MoGe2）AUC 比 GLOMAP 低至少 20%；GLOMAP AUC@10° 70.7，同组 MoGe2 全流程 60.8。远景错误深度导致相对位姿和内参出错；关闭深度过滤/初始化通常无法挽救现代深度模型在这些场景的错误。退回纯图像几何机制是未来方向，不是现有已实现能力。图连通性太弱或深度系统性错也可能失败；穷举图像配对随图片数平方增长。仓库 `pyproject.toml` 声明 MIT，但快照根目录未见 LICENSE 正文，第三方代码、模型和示例资产另有条款，商用前核实。无机器人闭环控制、真机导航精度和仿真物性验证。

## 结论

可利用单目深度为经典全局重建提供尺度先验与鲁棒筛选，而不是把深度网络和 SfM 对立起来。工程上应分别验收相机位姿、绝对尺度、点云精度、完整度、未注册图片比例、端到端成本，并对远景/重复纹理/弱重叠单列失败场景。对于机器人数据采集与 Real2Sim，几何恢复只是第一步。

## 关联页面

- [视觉三维重建](../methods/visual-3d-reconstruction.md)
- [机器人视觉感知流程](../methods/robot-visual-perception.md)
- [COLMAP](colmap.md)
- [InitFree-SfM](paper-initfree-sfm.md)
- [Real2Sim 纵深路线](../../roadmap/depth-real2sim.md)

## 参考来源

- [论文全文归档](../../sources/papers/dgsfm-arxiv-2607-09507.md)
- [官方项目页归档](../../sources/sites/dgsfm.md)
- [官方代码归档](../../sources/repos/dgsfm.md)

## 推荐继续阅读

- [原文 v3](https://arxiv.org/pdf/2607.09507v3)
- [官方源码](https://github.com/sithu31296/DGSfM)
