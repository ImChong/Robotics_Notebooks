# HuMiT（arXiv:2610.29903）

> 来源归档（paper）

- **标题：** HuMiT: Low-Latency Whole-Body Humanoid Teleoperation via Compact Reference Tracking
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.29903>
- **PDF：** <https://arxiv.org/pdf/2610.29903>
- **作者：** Liu Cao, Botian Xu, Ruoqu Chen, Jiajun Liu, Mingzhi Pei, Zihao Wang, Zhongyu Li, Mengdi Xu
- **arXiv 评论栏：** 7 pages, 3 figures, 4 tables. Project page: this https URL
- **外链：** <https://xiaohu-art.github.io/Track/>
- **入库日期：** 2026-10-26
- **一句话说明：** HuMiT：基于紧凑参考跟踪的低延迟人形全身遥操作。

- **通读：** 已完成
- **核对范围：** [arXiv v1 固定全文](https://arxiv.org/pdf/2610.29903v1)；7 页，第 I–VI 节、图 1–3、表 I–IV 与参考文献。
- **PDF SHA-256：** `6ab2f30aab8f81d4cb55e375d5ce70a42086790e59f959274c0953bee799c23b`
- **官方训练扩展：** [xiaohu-art/Track 固定提交](https://github.com/xiaohu-art/Track/tree/ec9890bbcef3511229f0c2a0bb9ffc54c4ccc7fd)；README 指向 active-adaptation v0.4.2 的入口，`pyproject.toml` 声明 MIT，固定树未见单独 LICENSE。仅静态核查，不含真实设备运行验证。
## 原文复核与适用边界

- 第 IV 节：离线完整重定向用于训练，部署 CRT 仅用当前根信息和四个端部位姿，训练所需运动数据并不因此消失。
- 第 V-A 节：外部 200 fps 视频光流匹配 16 对峰值，中位 65 ms、均值 83 ms；约 20 ms 只是内部通信到推理口径。表 IV 单操作者接球 2/10，对照 SONIC-LL、TWIST2 均 0/10，不代表部署成功率。
- 固定官方源码的示例 YAML 仍把 `ref_qpos`、`ref_qvel` 放进 policy observations；不能将其图示为论文宣称的紧凑真机配置。

## 开源状态

- arXiv 摘要页/评论给出项目页或外链（https://xiaohu-art.github.io/Track/）；入库时未发现代码仓库链接；本轮找到作者官方 Track 训练扩展（2026-10-26，仅核对 arXiv 摘要页）

## 核心摘录

1. **策展来源：** [【10.19-10.23前沿论文动态】人形／四足39篇](../blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md)
2. **周报所述问题：** 密集全身参考、未来帧条件和在线动作重定向会显著增加遥操作延迟。
3. **周报所述创新点：** 控制器只接收根节点高度与速度，以及双腕、双踝四个关键点的当前 SE(3) 位姿；无需在线优化和未来参考，通信到策略输出延迟约 20 毫秒。
4. **arXiv 摘要（英文节选）：** Real-time whole-body humanoid teleoperation remains challenging due to the computational latency introduced by optimization-based retargeting pipelines and future-frame conditioning. Existing motion tracking policies typically require dense reference targets including full joint positions, body-part transformations, and even future frames, which tightly couples the controller to expensive upstream modules. In this work, we present HuMiT, a whole-body teleoperation system built on a unified tracking policy that requires only a compact reference target, consisting of root height, root velocity, and the SE(3) poses of four sparse keypoints at the current frame, yet achieves competitive tracking fidelity compared to methods relying on more diverse reference states including complete joint positions, dense body-part transformations, and even future frames.

**对 wiki 的映射**

- [paper-humit-low-latency-whole-body-teleop](../../wiki/entities/paper-humit-low-latency-whole-body-teleop.md)
