# URA: Universal Real-World Adaptation for Humanoid Motion Tracking in Minutes

- **类型：** paper / arXiv preprint
- **作者：** Haozhe Jia、Yufan Zhou、Chunlin Peng、Youcheng Fan、Yuan Zhang、Boyu Yue、Haofei Lu、Chenghuai Lin、Yuxuan Ma、Xudong Xu、Jilong Wang、Li Yi、He Wang。前四位共同一作，Li Yi 和 He Wang 为通讯作者。
- **机构：** 银河通用（Galbot）、山东大学、香港大学、北京中关村学院、上海交通大学、北京大学、清华大学、具身智能基础模型北京市重点实验室。
- **原文：** [arXiv:2612.29055v2](https://arxiv.org/abs/2612.29055v2) · [PDF](https://arxiv.org/pdf/2612.29055v2) · [DOI](https://doi.org/10.48550/arXiv.2612.29055) · [前版 v1](https://arxiv.org/pdf/2612.29055v1)
- **配套入口：** [官方项目页归档](../sites/ura-humanoid.md) · [静态展示仓库归档](../repos/ura-humanoid-project-site.md)
- **核对范围：** 2026-12-23 通读 30 页正文 §1–5 及附录 A–K，逐项比对 v1 与 v2 提取文本，核对项目主页与实验页的实验口径。v2 的图 4(c) 图注将曲线说明改为五试次移动平均，表 1 的真机数据未变。
- **通读：** 已完成

## 原文要点

- **§3，图 2：** WAV 使用标称物理描述符、本体历史和动作参考。仿真预训练对隐藏动力学量用辅助监督。目标机校准使用日志中的状态转移做多步预测拟合，随后在固定的动力学模型中做 32 步展开并更新跟踪器。
- **§4.1–4.2，表 1，附录 B：** 两台 29 自由度 G1 的通用跟踪器各条件采集约 5–10 分钟动作。表 1 最后一行是另设的同舞蹈专项前后对照，约 4 分钟真机轨迹，G-MPJPE 从 149 降至 46.9 cm。附录定义误差协议并记录老化机器的腕部反馈劣化。ScaleBFM 单轮 GPU 更新另耗 2–13 分钟。
- **§4.3–4.5，附录 D–K：** 仿真检验额外阻尼、负载及未见机体，含单机预训练与冻结模型对照。图 3、图 5、图 S1 与图 S8 的指定真机案例提供补充展示，实机后空翻未报告成功率。

## 对 wiki 的映射

- [URA 论文实体](../../wiki/entities/paper-ura-humanoid.md)
- [系统辨识](../../wiki/concepts/system-identification.md)
