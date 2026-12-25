# RoboJEPA（多本体动作条件潜世界模型的规模律）

- **类型：** 论文
- **论文：** [arXiv:2610.10515](https://arxiv.org/abs/2610.10515)
- **版本：** v1 · 2026-10-07
- **机构：** 元宇宙人工智能（Meta AI）FAIR、Chandar Research Lab、蒙特利尔学习算法研究所（Mila）、蒙特利尔理工学院
- **作者：** Artem Zholus、Nicolas Beltran-Velez、Jianhao Yuan、Sarath Chandar、Tushar Nagarajan、Daniel Severo、Koustuv Sinha、Michal Drozdzal、Adriana Romero Soriano、Jeannette Bohg、Nicolas Ballas、Mahmoud Assran
- **项目页：** <https://robojepa.github.io/>
- **代码：** <https://github.com/facebookresearch/robo_jepa>
- **核对日期：** 2026-12-25
- **核对范围：** arXiv v1 PDF 73 页，正文 §1–5，关键实验表2/3、架构附录 A、数据 B、训练 C、解码 D、规划 F、真机与模拟 G、缓存/推理 H/I、规模律 J、编码器 K；图像定性附录 E 的图题与正文引用核对。官方网页、README、world_model.py、mpc_utils.py、policy_client.py。
- **通读：** 已完成

## 核心摘录（释义）

1. 固定 V-JEPA 2.1 ViT-G/384（1664D）；预测器接收历史视觉 patch、动作、本体状态、视角及 embodiment id，帧因果 attention 输出下一时刻 latent。4D RoPE 加入 view，RMSNorm/QK normalization 与 GQA。训练混合 teacher-forcing L1 与 K-step AR L1，预训练 K=2、cooldown K=10；23 个公开数据集、12 本体、26 动作空间、2,871,300 片段，15,022 video hours 与 6,692 action hours，不能相加或都当真人遥操。规划输入 goal image 编码出的 latent；CEM 对候选控制滚动预测后最小化终点每 token L1，闭环返回一部分动作并再观察，视觉解码器仅用于展示。
2. 实验与具体条件：见独立实体的实验表。
3. 规模律在特定数据、固定编码器、任务和训练区间拟合，不是任意世界模型性能保证。图像目标和文本目标的 π0.5/π0-FAST 对照不是完全相同输入；8B 拾放 27% 仍不可靠。权重公开但实际部署用集群、多 GPU 候选搜索；8B 不可直接类比为单卡机器人实时策略。完整统一数据转换中仓库 README 目前只列 DROID 和 AgiBot converter，其他需自行获取/适配。

## 对 wiki 的映射

- [独立知识实体](../../wiki/entities/paper-robojepa.md)
- [官方仓核查](../repos/robojepa.md)
- [项目页核查](../sites/robojepa.md)
