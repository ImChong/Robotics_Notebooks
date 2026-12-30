# R2V-LiDARGen: Cross-Embodiment LiDAR Generation from Roadside Infrastructure to Vehicles

- **原文：** <https://arxiv.org/pdf/2612.14275v2>（2026-12-10，v1 12-09）
- **作者：** Runyi Huang、Yuheng Shi、Yichen Zhang、Miao Liu、Lei He、Keqiang Li
- **机构：** 清华大学
- **项目页：** <https://runyih.github.io/r2v_lidargen/>
- **通读：** 已完成
- **核对范围：** v2 全9页，正文、公式、表I–III、图及图注、参考文献；未逐个打开引用文献，未见独立补充文件。提交IEEE预印本，未核实接收。无训练/推理源码或权重可运行。
- **入库日期：** 2026-12-30

## 方法

89同步片段、4路侧 LiDAR 和4针孔相机、车载 Pandar64和7相机。60/15/14 clip分组，筛选20帧重叠段82/14/20共1640/280/400帧。不同于 AnyR2V 视频任务切分。前景在规范坐标融合、投影FW/RL/RR三车载条件，按深度遮挡顺序渲染。P2C采用按视点FiLM GroupNorm残差、零初始化，MSE+cos+统计矩+L1残差监督；真实车载图像只在训练时作为 latent 监督。采用 Cosmos-Drive-Dreams ImageToLiDAR，先微调 range map tokenizer 的 LPIPS/Gram 重建，适配车载数据，再冻结P2C微调DiT，一个LiDAR latent 及三固定条件，解码再反投影。4×A100 80GB，适配器1e-4，最终1e-5。

## 结果

6.5–90m，表I CD1.7035 vs RS2AD-LiDAR1.7482 / adapted RangeLDM2.4456，减2.56%/30.34%；JSD0.0546 vs0.1430/0.0627，MMD2.4034e-5 vs3.14e-4/3.0947e-5。表II 7视点5个最优；FL2.0671对2.0004、FR2.3795对1.9591反较几何基线差。表III 去密集重建1.7935（CD+5.28%），去适配器2.5489（+49.63%，JSD0.0543略好），去目标先验2.4398（+43.22%）；完整PSNR11.4176 SSIM0.4004为range map。PointPillars真实数据训练直接推理生成其他车辆点云的可视化，未给出AP/生成增广训练提升。未验证真实道路闭环或独立复现。

- [项目页归档](../sites/r2v-lidargen-project.md)
