# LLScenes: A Dataset of High-Fidelity 3D Scenes Modeled Agentically from Real-World Scans

- **原文：** [arXiv:2612.34577v1](https://arxiv.org/html/2612.34577v1)
- **日期：** 2026-12-21（投稿），2026-12-23（核对）
- **作者：** Yuheng Liu、Yuelin Xin、Baihan Yang、Chen Wang、Xin Lin、Tiexin Li、Xinke Li
- **机构：** UC Irvine、UC San Diego、University of Pennsylvania、LLLab
- **核对范围：** HTML 全文 §1–5，图 1–6 图注、评测、结论、局限、参考文献；无附录。结合官方 README、许可与数据卡核对。
- **通读：** 已完成
- **对应节点：** [LLScenes](../../wiki/entities/paper-llscenes.md)

## 摘录与映射

- §3：相机已知、agent 构建显式网格、至少两轮预览，原视角和邻近视角分别核外观和几何；人工全视频复核、相机姿态与帧序检测。映射：核心机制与流程。
- §4：2,000 场景，扫描图像 1,055,371 帧用于室内外观评价，室内 PSNR 17.96 dB；951 Scene 公共扫描平均最近表面距离 2.02 cm，5 cm 内深度一致率 77.8%。映射：评测指标。图 5 比较的 SimNet++ 采用不同机位与样本。
- §4.4–5：场景可逐对象编辑，部分具有旋转轴，但动力学性质和关节属性缺少系统标注。映射：仿真验收边界。 
