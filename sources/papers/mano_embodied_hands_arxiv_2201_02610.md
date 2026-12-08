# Embodied Hands: Modeling and Capturing Hands and Bodies Together（MANO / SMPL+H）

> 来源归档（ingest · 全文通读）

- **标题：** Embodied Hands: Modeling and Capturing Hands and Bodies Together
- **缩写：** **MANO**（hand Model with Articulated and Non-rigid defOrmations）/ **SMPL+H**
- **类型：** paper / parametric hand model / human-body-hand capture
- **期刊与会议：** *ACM Transactions on Graphics* (Proc. SIGGRAPH Asia 2017), Vol. 36, No. 6, Article 245（2017-11）
- **DOI：** <https://doi.org/10.1145/3130800.3130883>
- **arXiv：** <https://arxiv.org/abs/2201.02610>（v1，2022-01-07；PDF：<https://arxiv.org/pdf/2201.02610>；HTML：<https://arxiv.org/html/2201.02610v1>）
- **项目页：** <https://mano.is.tue.mpg.de/>
- **作者：** Javier Romero\*（Body Labs Inc.，研究工作完成于 MPI-IS）、Dimitrios Tzionas\*（Max Planck Institute for Intelligent Systems）、Michael J. Black（Max Planck Institute for Intelligent Systems）
- **机构：** 马克斯·普朗克智能系统研究所（Max Planck Institute for Intelligent Systems, MPI-IS）
- **入库日期：** 2026-12-08
- **核对范围：** 通读 `arXiv:2201.02610v1`（19 页 PDF 抽取文本全部 1784 行）：Abstract、§1 Introduction、§2 Related Work、§3 Model（3.1 Hand data、3.2 Registration、3.3 Hand Model、3.4 SMPL+H）、§4 Capturing Body and Hand Motion（4.1–4.3）、§5 Experiments（5.1 MANO Evaluation、5.2 SMPL+H Evaluation）、§6 Conclusions / Discussion / Limitations and Future Work 及 Appendix A（Model/Scan Mirroring 与补充评测）。
- **通读：** 已完成
- **一句话说明：** 从 31 名受试者共 2,018 次高分辨率 3D 手部扫描（经人工筛查保留 1,554 次成功配准）学习基于 SMPL 拓扑与线性混合蒙皮（LBS）的统计参数化手部模型 **MANO**，通过局部化姿态矫正混合形状与低维 PCA 姿态协同流形解决纯 LBS 关节塌陷与全身扫描中的遮挡噪声，并与 SMPL 身体拼接为 78-DoF 全身含手模型 **SMPL+H**。

---

## 核心数据与建模要点（§3）

1. **手部 3D 扫描数据集（§3.1）：**
   - 采集系统：3dMDhand 主动立体视觉扫描系统（5 个扫描单元，各含 1 台 $2448\times 2048$ 彩色相机、2 台 $1624\times 1236$ 灰度相机与 2 个散斑投影仪），单次扫描约 **50,000 顶点**，厂商标称 RMS 精度 **0.2 mm**。
   - 样本规模：31 名受试者（男女兼有，左/右手），共 **2,018 次扫描**，包含关节探索姿态、Feix et al. (2016) 抓取分类的 **31 种抓取姿态** 及若干混合姿态（协议共 51 种手姿）。对含绿漆物体的抓握扫描按 RGB 绿色通道阈值 $G > \max(R, 20)$ 自动剔除物体顶点，因此抓握扫描手掌侧存在空洞。
   - 镜像增广（§3.1, §3.3, Appendix A）：将左手扫描经矢状面镜像 $M=\mathrm{diag}(-1,1,1)$ 转为右手，与右手数据合并训练单一右手模型（几乎倍增数据并消除左右手惯用偏置），再通过镜像模板 $\bar{T}' = \bar{T}M$、形状基 $S'_n = MS_n$ 与旋转共轭 $R' = MRM$ 导出左手模型。
2. **模板配准与筛选（§3.2）：**
   - 手部模板取自 SMPL 手部网格拓扑；两轮迭代配准 + 人工目检，最终 **1,554 / 2,018** 次扫描通过筛选进入训练集。优化目标包含点到面数据项 $E_g$（Geman-McClure 鲁棒损失）、边长耦合项 $E_c$、各姿态高斯先验 $E_\theta$ 与基于 CAESAR 的形状先验 $E_\beta$（使用 OpenDR 自动微分与 dogleg 拟牛顿法）。
3. **MANO 参数化公式（§3, 式 1–4, 10–11）：**
   - 总体映射：$M(\vec{\beta}, \vec{\theta}) = W(T_P(\vec{\beta}, \vec{\theta}), J(\vec{\beta}), \vec{\theta}, \mathcal{W})$，其中 $T_P(\vec{\beta}, \vec{\theta}) = \bar{T} + B_S(\vec{\beta}) + B_P(\vec{\theta})$。
   - 骨架拓扑：手腕（全局朝向）+ **15 个手指关节**（共 16 个关节，每手指 3 节，按球关节参数化；未将关节硬限制为 1-DoF）。
   - 形状空间 $B_S(\vec{\beta}; \mathcal{S})$：基于 31 名受试者平手（flat-hand）配准做 PCA（弃用 CAESAR 初始形状空间以避免全身扫描手部遮挡偏置）。
   - 姿态矫正混合形状 $B_P(\vec{\theta}; \mathcal{P}) = \sum_{n=1}^{9K} (R_n(\vec{\theta}) - R_n(\vec{\theta}^*))\mathbf{P}_n$：克服传统 LBS 弯指时的“关节塌陷（collapse）”伪影。针对手部关节多且自由度过参数化问题，提出**基于测地距离的局部正则项** $\Lambda_P(i,j) = \mathcal{J}_j D_{\mathrm{geo}}(t_i, \bar{T})$（式 10），抑制远端关节对局部顶点位移的伪相关；并在首轮模板估计时按距静息姿偏差的 $-2$ 次方加权 $w_i$（式 11），避免指节异常凸起（Fig. 8）。
4. **低维姿态协同流形（§3.3, Fig. 10, §5.1）：**
   - 对轴角姿态参数（映射至 $(-\pi, \pi]$）做 PCA 得到线性子空间：训练集方差由 **6 / 10 / 15 个主成分分别解释 81% / 90% / 95%**。高分辨率纯手部拟合可用较多主成分，噪声大/遮挡重的全身拟合常用 **6 维/手** 正则化姿态。
5. **SMPL+H 全身拼接（§3.4, §4.3）：**
   - 网格沿用 SMPL 水密三角网格（**6,890 顶点、13,776 三角面**），手部形状空间继续由 SMPL 全身形状 $\beta$ 驱动以保留身高体型与手长的相关性，手指骨骼、蒙皮权重 $\mathcal{W}$、关节回归器 $J$ 与 $B_P$ 替换为 MANO。每手采用 6 维 PCA 后，自由度从 SMPL 的 **66 DoF** 增至 SMPL+H 的 **78 DoF**；4D 时序配准（4Cap + 10 组分 GMM 手部姿态先验 + 零速平滑项）测试于 41 段共 **27,156 帧** 60 fps 3dMDbody.u 序列。

---

## 定量实验与局限（§5–§6, Appendix A）

- **独立测试集（§5.1, Fig. 11–14）：** 另采 6 名未见受试者的 **50 次右手扫描**（含单指/双指及协同运动）。
  - 随低维 PCA 成分数增加，scan-to-mesh（s2m）误差单调下降并渐近逼近全空间误差 **0.93 mm**。
  - **左右手镜像增广消融：** 仅用右手训练全空间误差 **1.05 mm** vs 加入镜像左手增广后 **0.93 mm**。
  - **姿态混合形状消融（固定个性化模板）：** 启用 $B_P$ 全空间误差 **0.93 mm** vs 关闭（纯 LBS）**1.3 mm**。
  - **联合学习 $(S, P, W, J, \bar{T})$（同时优化姿态与形状）：** 未学习初始模板 s2m 误差 **2.90 mm** vs 学习后 **1.01 mm**（改善超 60%）。
- **原文局限（§6.1–6.2）：**
  1. 低维线性 PCA 空间无法覆盖罕见或非自然手势（需用低维解初始化后再放开全空间优化，或以更大数据集训练非线性潜空间）。
  2. 显式排除绿漆物体后未对**手-物接触**与**自接触**建模（抓取重球等 4D 序列会出现手表面与物体错误对应，Fig. 16）。
  3. 仅基于静态 3D 扫描构建，未建模抓取接触导致的软组织非刚性皮肤形变（作者展望交互专用 blend shapes 与 4D 动态手部扫描）。

---

## 对 wiki 的映射

- 概念主节点：[`wiki/concepts/mano.md`](../../wiki/concepts/mano.md)
- 上游关联：[`wiki/concepts/smpl-x.md`](../../wiki/concepts/smpl-x.md)（SMPL-X 在 SMPL+H 基础上再并入 FLAME 面部）、[`wiki/concepts/motion-retargeting.md`](../../wiki/concepts/motion-retargeting.md)
- 官方站点归档：[`sources/sites/mano-is-tue.md`](../sites/mano-is-tue.md)
