# MIND-EEG: Scaling EEG Foundation Models with 800k Hours of Heterogeneous Data

- **原文：** [arXiv:2612.24072v1](https://arxiv.org/abs/2612.24072v1) · [PDF](https://arxiv.org/pdf/2612.24072v1)
- **作者：** Zhige Chen、Zehao Liu、Chengxuan Qin、Rui Yang、Kay Chen Tan、Jibin Wu
- **机构：** 香港理工大学（PolyU）、利物浦大学（University of Liverpool）、西交利物浦大学（Xi'an Jiaotong-Liverpool University）
- **日期：** 2026-12-15
- **项目：** https://mind.eeg.fm/
- **代码：** https://github.com/OrangeP0P/mind-eeg
- **权重：** https://huggingface.co/OrangeJuicy/mind-eeg
- **核对范围：** 48 页 v1，正文 §1–5、公式、图1–3、表1–9、逐页数据目录与参考文献（无独立附录）；重点核对规模/计算量、控制实验与评测任务标记。官网、代码和权重见独立归档。
- **通读：** 已完成
- **核验日期：** 2026-12-29

预训练 353 数据集 798,943.36h、4,939预训练文件、表9共70,961受试者计数与218,828 sessions（不证明跨库身份去重），其中受控临床集743,602.60h（93.07%），其余55,340.76h 不等于完全公开许可。200Hz；球拟合投影到0.095m参考球，保留单端/有序双端A−B，中心、span、b及8+8区域权重共23D；波形投影加共享时空拓扑嵌入，物理秒数 RoPE，块 mask 后 encoder 只读可见 token、decoder 填0恢复网格后加拓扑 embedding，masked MAE。18/39/69/108M 为表1模型参数，H20 96GB、batch850，表8预训练 tiny 4,023、large 8,143 GPU-hours。

20 下游数据集、26任务（星号6额外配置，仅规模/消融）；主表3/4分别18与19个任务。跨人主榜 base FFT 71.9%、large LP 61.4%；同人 large 81.2%/64.7%（作者统计口径）。预训练同架构对随机63/64改善，表5的16任务FFT 66.49→71.63%、LP53.40→60.43%（图3），与18任务主表均值不是同口径；56,524.6→798,943.36h tiny 在16任务的表6 BA60.91→64.41%、42/48指标提高。消融8任务去拓扑均降8.27百分点、去物理时间降2.38。原文许诺发布，现已公开4个检查点但非全量语料或预训练执行。覆盖范围、数据来源组成、算力同规模共变，不能把观察式跨家族排名当因果。未执行训练或诊断/机器人闭环。

- [知识页](../../wiki/entities/paper-mind-eeg.md)
