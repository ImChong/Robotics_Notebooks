# WE-Dream：潜动作预训练与路由注意力的人形世界–动作模型 | WE-Dream: Generalizable Humanoid World-Action Models with Latent-Action Pretraining and Routed Attention

- **原文：** [arXiv:2612.10741v1](https://arxiv.org/abs/2612.10741v1) · [HTML](https://arxiv.org/html/2612.10741v1) · [PDF](https://arxiv.org/pdf/2612.10741v1)。2026-12-07 提交，作者仓标记 12-08 公告。
- **作者：** Liang Heng、Boqian Li、Weiduo Yuan、Hongyi Jing、Songlin Wei、Jionghao Wang、Xiawei Liu、Muchen Xu、Haoyi Lin、Henghui Bao、Haonan Chang、Di Huang、Yue Wang。
- **机构：** WorldEngine AI、University of Southern California。
- **项目：** [作者项目页](https://yuewangwe.github.io/WE-Dream/) · [官方实现归档](../repos/we-dream.md)。
- **核对范围：** 论文正文 §§I–V 及三组附录：预训练数据和目标、模型/训练/部署、真机示范和完整评测；核对表 I–XIV 中相关数据与图 1–8，以及作者项目页和发布代码。
- **通读：** 已完成

| 原文位置 | 核对要点 |
|---|---|
| III-B–III-D、图 3、附录预训练部分 | 共享流匹配骨干；门控对象是动作查询对同块含噪视频的访问。潜动作 32 维；手部方案 48 维；约 2k/5k/10k 小时实际是 1,988/5,037/10,037 小时，后两组增加 EgoWE。 |
| III-E–III-F、附录部署部分 | 45 维输入、80 维动作；缓存换窗时保留旧动作块；相同硬件配置计时含编码与 KV 构建，不是从传感器到电机。 |
| IV、表 I/II/XIII/XIV | 对照、评测次数与分母；路由消融与主模型结果分开。作者对新本体及其他手型未给验证。 |

- **对 wiki 的映射：** [WE-Dream](../../wiki/entities/paper-we-dream.md)
