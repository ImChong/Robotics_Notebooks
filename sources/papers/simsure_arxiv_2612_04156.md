# SimSure: Towards Behavior Guarantees for Interactive 3D Assets

- **来源：** arXiv:2612.04156v1，2026-12-02。
- **作者：** Snehal Jauhri、Katharina Schmid、Matthias Nießner、Angela Dai（慕尼黑工业大学）。
- **原文：** [arXiv](https://arxiv.org/abs/2612.04156v1) · [PDF](https://arxiv.org/pdf/2612.04156v1) · [HTML](https://arxiv.org/html/2612.04156v1) · [项目主页](https://sjauhri.github.io/simsure/)。
- **核对范围：** 23 页 PDF，正文 §§1–5、补充 S1–S8。交叉核对图 2、表 1–3，及测试门槛、碰撞体修复、关节补写、单图生成和策略任务设计。
- **通读：** 已完成

论文对 145,316 个来源资产执行行为规范；36% 是已补基础碰撞体和质量的对照，不是原样发布比例。修复后的 80% 为去重前通过率；去重得到 104,904 件（26,076 件可动，45,020 个可动关节）。作者以 MuJoCo 判定为发布口径；在 MuJoCo 过关的修复资产中，作者报告 97% 在 Newton 也过关，非所有文件两引擎结果相同。

表 2 的 850 个测试对象中，从单图生成并同时满足有效碰撞体、正确关节和行为测试的为 117 件，PhysX-Omni 为 50 件；给定真实部件是另外一组实验。表 3 的策略成绩为仿真，不是实机：在相同专家尝试预算下，以交互描述筛资产，三项任务成功率为 45%、18%、11%；相同数据仅按类别选取为 23%、9%、4%。

- **映射：** [SimSure](../../wiki/entities/paper-simsure.md)。
