# HUMANO: A Large-Scale Benchmark for Generalist Humanoid Loco-Manipulation

- **来源：** [arXiv v1](https://arxiv.org/abs/2611.41337v1) · [PDF](https://arxiv.org/pdf/2611.41337v1) · [项目主页](https://symbiosis-robotics.github.io/HUMANO/)
- **机构：** 共生知行（Symbiosis Robotics）
- **版本：** 2026-11-30 提交；PDF 34 页，SHA-256 `2a327799b4ca5c6d1defcb92cdddb66e8673389561d88d06fac13f8628dbcd70`。
- **核对范围：** §1–5、附录 A–F（任务全集、OOD 实现、六基线配置、消融、逐任务结果与局限），以及正文表 2–7、图 3–6。
- **通读：** 已完成

- §3：8 组 100 项任务、90 个室内场景、2,000+ 物体资产；5,000 条 ID 演示约 20.36 小时。30,000 条 OOD 扩展来自对已有轨迹重新渲染或改写指令，不是新增 30,000 次遥操作。§3.3 列出语言在扩展中、机器人初始态不在扩展中；摘要对六类的描述不同。应按 §3.3 与公开数据清单区分演示扩展与七类 OOD 评估，不能把 30K 当默认训练包。
- §3.4 与附录 C：MuJoCo 物理、Isaac Sim 视觉，统一使用 SONIC latent 64 维和两只手各 7 维目标。默认对每个套件分别训练，再固定其检查点评估 ID 与各 OOD；附录 C 与现行文档使用不同单位描述 rollout 上限，复跑时以相应快照配置为准。
- §4 表 2–3：GR00T N1.7 套件等权 ID 28.5%、OOD 条件等权 20.0%，π0.5 相应是 23.9% 和 17.8%；相机视角扰动单列 π0.5 14.3%、GR00T 11.0%。
- §4 表 4–5：Basic 上每任务同等演示预算时，GR00T 单任务与套件联合训练为 40.4% 与 21.6%。用全 HUMANO 演示继续预训练后在 Basic 达 54.4% ID；与 SIMPLE 预训练的示范量及优化步数不对等，也不是从未见过 Basic。
- §4.5 表 7：四项真机实验各任务单独训练，G1 + BrainCo Revo2，每模型每任务 20 次仿真和 10 次真机；GR00T 平均 72.5% 仿真、45.0% 真机。报告不证明联合检查点、跨机器人或工业现场可靠性。
- [源码、数据和评测指南版本](../repos/humano-benchmark.md)。
