# DexHOI: A Dataset of High-Speed Hand-Object Interactions for Understanding and Learning Dexterous Manipulation

- **原文：** [arXiv](https://arxiv.org/abs/2611.39826v1) · [HTML](https://arxiv.org/html/2611.39826v1) · [PDF](https://arxiv.org/pdf/2611.39826v1)
- **版本：** 2026-11-29 v1，论文 CC BY 4.0。
- **作者与机构：** Leiyao Cui、Lifang Liang、Lecheng Ruan、Zihang Zhao（HEC Future Lab）。
- **项目主页：** https://dexhoi27.github.io/
- **数据集：** https://huggingface.co/datasets/Leiyao-Cui/DexHOI
- **核对日期：** 2026-12-22。
- **核对范围：** 下载 arXiv HTML，通读摘要、正文 §§1–6、补充材料 §§7–10、公式 (1)–(7)、表 1–3、图 1–12 的标题和说明、参考文献与 LLM 使用声明。未运行采集、训练或真机。
- **通读：** 已完成
- **对应节点：** [DexHOI](../../wiki/entities/paper-dexhoi.md)

## 原文核对笔记

- §3–4：272 序列、17 任务、16 人、30 物体，7 外部加 1 头戴相机，400 Hz。MHR/MANO 与物体位姿是经校准、重建及时序优化的估计标签。
- §5.1：跨人分割 14/2，30 Hz 输入，HaWoR 微调后 MPJPE 为 9.89 mm。手重建参考是数据集标注，非独立动捕。
- §5.2、表 3：动力学模型从初始物体位姿和已知 MANO 手轨迹预测未来物体状态。34 步固定，采样率不同则物理预测时长不同。
- §5.3：400 Hz 示范的 92.36%（Wuji Hand 2）和 90.52%（Sharpa Wave W01）是 MuJoCo Warp 仿真追踪不掉笔时间占比，不是独立真机回合成功率。
- §§7–10：参与者伦理批准，细节待披露；时序优化分别维护重建先验、投影一致性、运动平滑与物体旋转对称性。图 8–9 是精炼前后连续性示例，不能证明绝对精度。
