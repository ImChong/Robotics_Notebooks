# RoboLive: Real-Time Robot Manipulation with Vision Language Models through Latent Grounding

- **类型：** paper
- **作者或维护者：** Bingxuan Li、Yizhuo Wu、Siqi Song、Rui Yang、Tong Zhang、Huan Zhang
- **机构：** 伊利诺伊大学厄巴纳－香槟分校
- **核对范围：** arXiv v1；论文 §§3–5 的三循环、定位评测与真机验证。重点核对已完成，完整正文与所需补充材料尚未全部逐节审阅。
- **通读：** 未完成
- **原文：** [摘要](https://arxiv.org/abs/2612.15093v1) · [PDF](https://arxiv.org/pdf/2612.15093v1) · [HTML](https://arxiv.org/html/2612.15093v1)
- **项目页：** https://robolive-latent2target.github.io/
- **附属资源：** [站点与演示制作源码（不含运行控制器）](https://github.com/robolive-latent2target/robolive-latent2target.github.io)

## 核心摘录

1. 事件触发 VLM 编排动作块；Latent2Target 在 prefill 后从注意力读目标，再用深度将二维坐标抬升到三维；控制器消费最新已确认目标。论文报告定位约 4–5 Hz，控制 20 Hz。 真机 xArm6 五项任务各五次，共成功 24/25，基线 25/25；成功回合耗时更短不等于成功率更高。 对 wiki 的映射：[核心原理](../../wiki/entities/paper-robolive-latent2target.md#核心原理)。
2. 17 倍是对比解码边界框的目标定位速度，非机器人整机提速。LIBERO-PRO 实时协议不暂停仿真；动态抓取与零样本真机演示是另设实验。 公开项目站源码仅有网页与演示制作材料，不是控制器或探针实现。 对 wiki 的映射：[评测与证据](../../wiki/entities/paper-robolive-latent2target.md#评测与证据)。
3. 深度质量和目标稳定性直接影响控制；固定 20 Hz 的命令频率并不保证 20 Hz 的新感知或推理。 对 wiki 的映射：[局限与风险](../../wiki/entities/paper-robolive-latent2target.md#局限与风险)。
