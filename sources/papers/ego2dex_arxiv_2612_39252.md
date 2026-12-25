# Ego2Dex 论文档案

- **类型：** paper
- **论文：** [arXiv:2612.39252v1](https://arxiv.org/abs/2612.39252v1) · [PDF](https://arxiv.org/pdf/2612.39252v1) · [HTML](https://arxiv.org/html/2612.39252v1)
- **项目页：** https://robbyant-research.github.io/Ego2Dex/
- **代码：** https://github.com/robbyant-research/Ego2Dex
- **发布日期：** 2026-12-23
- **机构：** 复旦大学可信具身智能研究院、蚂蚁灵波科技（Robbyant）、上海创智学院（Shanghai Innovation Institute）
- **作者：** Qingyu Fan、Yong Wang、Lei Zhou、Jinkun Hao、Tianyu Wang、Yanhong Zeng、Kecheng Zheng（项目负责人、通讯）、Xing Zhu、Yujun Shen、Zuxuan Wu（通讯）。
- **核对范围：** arXiv v1 原始 PDF 20 页，正文 §1–5、Fig.1–5、Table 1–6、参考文献 54 项、附录 A–E（含 Fig.S1、Table S1–S7），项目页及公开代码见独立档案。
- **通读：** 已完成

## 核心摘录（归纳）

1. **§3.2 / Appendix A：** 21 个 MANO 腕部局部关键点（左手镜像为右手，固定 0.1 m 归一化）及 Sharpa/Allegro/Shadow/Wuji 22/16/22/20 个原生关节坐标。百万配对（60万原始、20万姿态扰动、20万相关采样）由额外非公开人数据重定向而来，另有人及机器人独立样本。五条自重建、16 条有向跨手解码（4 人→机器人、12 机器人→机器人），不是直接拉近 latent 的对比损失；对跨手目标应用 FK 后拇指到其余手指向量距离和方向约束。每手独立 2 层 Transformer 编解码，总 0.899M 参数（Table 5）；60k 更新，配对批4096、每手独立批16384，四 GPU，训练种子92546。人源预训练语料无需再全量重定向，但 VAE 配对仍依赖重定向。
2. **§3.3–3.4 / Appendix B：** 每时刻左右腕相对位移3+旋转6 和每手32D latent，合计82D、预测32步；每步相对同一查询腕位姿，而非累积相对前一步。观测当前 RGB、文字、后训练再加双手82D FAAS 状态（腕9+关节槽32×双侧）。9帧 t,t+4,…,t+32，256×320，Wan VAE 压成3 latent 帧（1 clean prefix+2未来）；视频/动作 DiT 联合注意力并分别做 flow matching，冻结两个 VAE、UMT5。EgoDex 800h+非公开1200h、15k 更新×全局4096；后训练分基准。10 Euler 更新，若两支近两次速度 cosine≥0.99 则最多重用3步，视频仍参与推理、只解码动作。
3. **§4 / Appendix C–E：** DexJoCo 11任务×3条件×3 seed×50=4950 回合，57.8±1.0%（无 ego 51.5±1.4%）；Bench2Dex 8设置×4×3×50=4800，32.7±0.7%（无 ego 28.1±1.0%）；BiDex-100 106任务×ID/OOD×50=10600，strict SR 31.31%（无 ego 27.16%），ID55.64%、OOD6.98%。前两项仅评测种子变化，固定训练种子42。真实双 UR7e+Sharpa W01，5任务各150示范、20次评测，SR18→45%；GR00T N1.7 41%、π0.5 34%，拧盖 π0.5 50% 高于 Ego2Dex 35%。浇水空壶、视觉判定；近似匹配布局，至多一次自主恢复，不允许执行期间人工干预。与通用零样本不同。
4. **§4.5 / Appendix A：** 机器人自重建数据曾用于训练及选模。跨手数据是留出的20k人动作重新重定向的标签（非真实接触）；同尺寸 Larger DexLatent 1.741/4.332 mm（人→机/机→机），本文1.246/2.863 mm。去人分支机→机 5.139mm→2.863mm（保留配对与几何权重）；同一 hand latent 不等价同物理抓取动作。

- **对 wiki 的映射：** [Ego2Dex](../../wiki/entities/paper-ego2dex.md)。
- **开放核对：** [项目页](../sites/ego2dex.md)、[官方仓库](../repos/ego2dex.md)，代码已部分开放；权重未公开，非公开人数据及原始完整 VAE 训练配方未释放。
