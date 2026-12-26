# WorldVerse: Any Views To Compose, One World To Traverse

- **类型：** paper
- **作者：** Yuxue Yang、Chenjie Cao、Yisu Zhang、Xuhui Zuo、Yuyang Yin、Junta Wu、Lue Fan、Chunchao Guo、Tengfei Wang、Zhaoxiang Zhang；中科院自动化所/国科大、腾讯混元。
- **原文：** <https://arxiv.org/abs/2612.39578>
- **版本：** [v1 HTML](https://arxiv.org/html/2612.39578v1)（2026-12-23 UTC 提交）
- **项目页：** <https://world-verse.github.io/>
- **代码：** <https://github.com/YuxueYang1204/WorldVerse>
- **核验日期：** 2026-12-26
- **通读：** 已完成
- **核对范围：** v1 HTML 全部 I–V 节、10 张主表、8 图题、公式1–9、补充 S1–S4 及 S1 公式、3 张补图题、103项引用目录；项目网页文本、公开推理核心代码与两个模型权重文件清单。未逐图视觉复查 PDF/视频、未运行 GPU 模型，不代表独立复现。
- **对应详情：** [WorldVerse](../../wiki/entities/paper-worldverse.md)

## 主要结论及口径

- 单帧独立 VAE latent、干净参考与待去噪目标双向联合注意力；RankRoPE 以第一目标相机为锚，位置 / 全局尺度与朝向组成6D，按分量联合rank，22个 temporal rotary pairs 配额4/2/4/4/4/4；保留原频率和空间轴，0新增参数。控制分支12 pairs均分。连续位姿小差异引起相位过近，离散rank并非精确距离或整个SE(3)姿态表示。
- 参考图的外部重建（COLMAP/VGGT-Ω/SplatAnything/优化3DGS）投影RGB、深度、覆盖率及可选保留掩码；点云用各点颜色、固定opacity0.95、尺度深度除以焦距几何均值的等方Gaussian代替；所有token Q/K注入按anchor归一化的Plücker射线。40%仅相机、30%点云、30%3DGS；不可信渲染可以改写，生成内容不等同实测。
- 训练64 H20、SP4，预训练Wan2.1-I2V-14B的DiT实际16.40B，40块5120维；控制20块1024维，残差进前20块。17.24B双向、17.28B AR。两个10k迭代阶段，第二阶段前1000余弦切rank，5k AR、2k PDD、200 PDMD更新（4fake:1student）；训练最多60总视图，默认832×480、35步CFG5双向；AR块8帧4步CFG1。训练蒸馏教师CFG3，勿与评测teacher CFG5混淆。
- 补S1 UE5多轨迹全景及公共合成/实景/物体数据，局部稀疏3DGS与稠密破坏模拟裂缝、色异常、局部混叠和孔洞；S2历史20%保留GT、80%噪声0.5–0.9再单步重建，PDD由冻结teacher处理；PDMD随机exit期望2.5 NFE/块是训练rollout，不是部署的4步。双向评分、只回放exit层反传。
- Orbia v1.1 720例，77.41总体第二（Atlas81.19）、开放模型第一（WorldCrafter75.24）；control91.71、input78.13、generated persistence87.88、temporal68.28。WorldExam仅Scene Revisit任务返回率1.0、PSNR26.69 / SSIM.819 / LPIPS.086 / score94.88，并非机器人导航成功率。
- DL3DV 15场景和Mip-NeRF360 9场景、6参考的同视场480×480：双向18.52/.558/.344及17.04/.346/.472；AR17.55/.530/.356及16.53/.331/.445（PSNR/SSIM/LPIPS）。后者LPIPS最佳是AR。稠密目标原顺序和打乱18.77/18.82 PSNR、warp均.019，顺序恢复再评测。3DGS修复非方形裁剪832×480，3/6/9参考，DL3DV PSNR16.35/18.18/19.59；Mip 16.93/19.11/20.68。已知目标GT相机、估计参考位姿对齐GT，不是无标定全自主导航。
- 六视图DL3DV不同先验：camera-only17.14/.527/.418、COLMAP18.32/.580/.375、VGGT-Ω18.34/.565/.364、SplatAnything18.49/.570/.360、优化3DGS18.18/.589/.369。Oracle keep mask使用GT生成（20.94dB vs 默认18.34），不能当实际部署收益；掩码不硬拷贝。
- RankRoPE消融2000迭代PSNR sparse16.96/dense17.50，低于native的flow误差并非全指标最佳（native .021/.596 vs .023/.653）。35步AR teacher17.17/.528/.376，4步PDD17.61/.543/.382，4步PDMD17.38/.536/.371（保持4步、感知细节改善）。
- 80帧10块832×480、6参考，H20单卡231.4秒、多8卡35.3秒，约0.35/2.27fps，非实时。720P三圈Classroom1203帧、Penang720帧为定性演示。S3全景位置rank三轴8/6/8，8步采样不同于AR4步，单图+12目标演示；S4 150目标一趟及冻结时刻bullet time，并非动态物理。
