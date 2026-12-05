# ABot-World-0.5: Reliable Physical Intelligence via Scaling

- 作者与机构：ABot-World Team（阿里巴巴高德 AMAP CV Lab）
- 提交日期：2026-12-03
- 原文：[摘要](https://arxiv.org/abs/2612.05986v1) · [全文 HTML](https://arxiv.org/html/2612.05986v1) · [PDF](https://arxiv.org/pdf/2612.05986v1)
- 一手入口：[项目主页](https://amap-cvlab.github.io/ABot-World/) · [代码 ad97aac0b](https://github.com/amap-cvlab/ABot-World/tree/ad97aac0bf68ad3751e8927da2699f42fc5637b7)
- 入库核对：2026-12-05
- **通读：** 已完成
- 归档为摘要，全文请读上方原文。

## 全文证据导航

正文 §3 数据与事件对齐、§4 物理反馈闭环和提示规则、§5–6 评测与局限；公开 Iris 分支与 Halo 服务分开核查。

不同于旧 [ABot-World-0](./paper-abot-world-0.md) 和输出机器人动作的 ABot-M0.5。样本 15 万→120 万时作者报告 Physical Score：Iris 32.43→68.07、Halo 41.50→84.32。WBench Navigation 的 Qwen 评审中 Halo 总体 84.8、物理 74.2（158 个案例）。Iris 单张 RTX 5090 报告 21 FPS；Halo 24 FPS 为 480p 单 B200 或 720p 四张 B200。

视频物理一致性不保证显式几何、接触力或控制稳定；FPS 不等于按键到首帧延迟，跨评审的 WBench 分数不可直接排名。未下载权重或重跑 GPU。

## 对应知识节点

- [ABot-World-0.5：通过扩展交互数据改善物理一致性](../../wiki/entities/paper-abot-world-05.md)
