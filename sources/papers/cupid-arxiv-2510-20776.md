# CUPID: Generative 3D Reconstruction via Joint Object and Pose Modeling

- **原文：** [arXiv:2510.20776v2](https://arxiv.org/abs/2510.20776v2) · [PDF](https://arxiv.org/pdf/2510.20776v2) · [作者同题全文](https://cupid3d.github.io/cupid_paper.pdf)
- **类型：** 论文（arXiv v2: 2025-11-24；CVPR 2026 Highlight）
- **作者：** Binbin Huang、Haobin Duan（共同一作）、Yiqun Zhao、Zibo Zhao、Yi Ma、Shenghua Gao（通讯）
- **机构：** 香港大学（HKU）、Transcengram、腾讯（Tencent）
- **核对日期：** 2026-12-24
- **核对范围：** 完整 16 页 arXiv v2，正文 §1–6、图 1–10、表 1–5、式 1–3、算法 1、参考文献与附录 A.1–A.4；项目同题 PDF 16 页另核对版式与主要表格。CVPR 最终版全文及独立 supplement 直链 403（网页搜索 open 同样失败、浏览器启动失败）；仅从 CVF 官方索引页可核对若干 supplement 页面与新增实验，未宣称正式版完整通读，数据分版记录。
- **通读：** 已完成
- **项目：** [项目归档](../sites/cupid3d.md)；[固定源码与模型归档](../repos/cupid3d.md)
- **会议身份：** [CVPR 2026 Main Conference Program](https://media.eventhosts.cc/Conferences/CVPR2026/CVPR_main_conf_2026_15.pdf#page=46) 第 46 页（海报条目 517，带 Highlight 符号），官方作者项目同时标注 CVPR 2026 Highlight；[CVF 正式条目](https://openaccess.thecvf.com/content/CVPR2026/html/Huang_CUPID_Generative_3D_Reconstruction_via_Joint_Object_and_Pose_Modeling_CVPR_2026_paper.html) 本次直链不可读。

## 原文核对

- §1–3：联合后验 p(O,θ|Icond)，O 为规范坐标物体、θ 为 object-to-camera 投影参数。Rectified Flow 在 z0 与 Gaussian noise 间插值，学习条件速度场；G_S 联合生成 occupancy volume 与 UV volume，其中每活跃 3D voxel 的归一化 (u,v) 与相机投影对应，不直接回归 12-D pose token。64³ UV 经 3D VAE 压至 16³ latent，和 occupancy latent 拼接；像素相同的 voxel 可处于一条视线，不等于可观察完整形状。DLT 构造 2N×12 齐次矩阵，经 SVD / RQ 恢复 K、R、t。G_L 用该 pose 重投影活跃 voxel，双线性采 DINOv2 1024-D 特征、经冻结 SLatEncoder 压成 8-D，并与卷积低层视觉特征、噪声 latent 拼接；生成细节后解码 Mesh 或 Gaussian splat。
- §4：分割各实例；遮挡条件训练随机遮挡 mask，区分可见物体、确定非物体、可能属于物体的遮挡区域，并改 cross-attention 权重与低层卷积输入。多物体规范尺度任意，不能直接由 2D 求绝对深度；MoGe 全局 pointmap 提供同像素 3D 对应，经 Umeyama similarity transform 对齐到相机空间；多视图示例以 VGGT/共享 object latent 融合扩展，非固定公开单视角 API 的量化实验。
- §5.1 表 1：Toys4k (~3k 合成) 和 GSO (~1k 实物) 的可见几何，预测点图先按 MoGe protocol scale–shift 与 GT 对齐；VGGT 使用 GT object mask，不能把 CD 直接解释成真实世界米制位姿误差。CUPID Toys4k CD mean 2.534 / med 0.236、F-score(0.01) 69.82、(0.05) 97.76；GSO CD mean 1.823 / med 0.434、F-score 61.01/95.59。OpenLRM 对应 CD mean 2.726/3.741，故 GSO 数据降幅约 51%，但 VGGT 可见几何均值 1.144/1.396 比 CUPID 更低；CUPID 不是各项指标超过局部几何回归。
- 表 2：Toys4k / GSO 输入视角重渲染 PSNR 30.05/28.68 dB，SSIM 96.81/95.49，LPIPS .0251/.0354；OpenLRM 26.41/25.79 dB。不同数据集 gain 分别 3.64/2.89 dB；LRM/LaRa 用 GT intrinsic render（不建模内参）。表 3 Toys4k 完整 3D novel views 的 CLIP ViT-B/16 .9501、ViT-L/14 .9291；TRELLIS .9465/.9210；语义相似与外观定性证据不代表不可见面真实测量。
- §5.2 表4：GT coarse geometry+pose 时无 PAC 31.84 dB、完整（含低级视觉）34.86 dB；使用 stage 1 采样时 27.47→30.05 dB，DINO 位置 embedding 27.56、latent w/o occ 27.85、latent occ 27.74；不同条件分组不可混合比较。
- §6：掩码边界误差、光照烘焙、中心化合成训练与 off-center 图像差异、不同视角规范方向不一致均是局限。多视图可共享 latent，仍需更先进融合；生成的遮挡面不是真实观测。
- A.1：训练约 26 万 artist-curated assets（ABO/HSSD/3D-FUTURE/Objaverse-XL 子集），每个 24 随机视角、焦距 24–200 mm；TRELLIS 初始化，CFG drop .1，AdamW lr1e-4，G_S/G_L 500k/100k steps、32 GPU 约一周；推理各 25 步、CFG 7.5/3.0。表5 是从已编码再解码 UV volume 的 pose reconstruction fidelity：均值归一重投影 .0009、RRE .46°、RTE .45°、RFov .15°；P95 .0011/1.14°/1.14°/.31°，不是任意 RGB 输入 pose error，也不是距离米。
- A.2–A.4：随机遮挡 mask 生成与 patch 比例加 log 到 cross-attn logits；多 seed 示例说明不可见区域多解但保持可见区域一致；无公平 pose 对齐时对 TRELLIS 用定性前后视角比较，未声称全面量化真值。

## CVPR 独立补充材料版本差异（可核对索引片段）

[CVF supplemental](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Huang_CUPID_Generative_3D_CVPR_2026_supplemental.pdf) 本次 PDF 无法下载，索引页 1–5 可核对文字/表格部分但不是完整读本。表 5 更新为 mean .0004 / .36° / .35° / .10°（P95 .0006/.94°/.95°/.19°）。页2 Table 6 在 Toys4k 子集使用 GT mesh ICP 对齐（4k points）后新视角 PSNR 21.84 vs TRELLIS 20.94、HY3D 18.81；Table7 输入视角 full 29.91 dB、Ours ICP 25.95 dB。Table8 ABO 固定 FoV 实验：fixed camera CD mean 6.050 vs decoupled .864；Table9 随机扰动 PAC pose 或改全局特征均导致性能下降。这些是正式 supplement 索引的独立设置，不覆盖、替代 arXiv v2 表 1–5；未取得完整 PDF 与未曝光表格行，不推测其他数字。

## 对 wiki 的映射

- [CUPID](../../wiki/entities/paper-cupid-3d.md)
