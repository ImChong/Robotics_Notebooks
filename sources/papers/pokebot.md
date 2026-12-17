# PokeBot: Physics-Ready Digital Twins from a Phone and a Poke

- **作者／维护者：** Yuze Cai、Zehao Wen 等
- **原文：** https://arxiv.org/html/2612.25144v1
- **核对范围：** arXiv v1 HTML 正文 §§1–7 与附录 A–H（采集同步、跟踪、仿真模型、留出协议、基线、真机、消融及成本）；官方 run_example.sh
- **通读：** 已完成

## 阅读记录

- 附录 A–B：用屏幕闪光对齐视频与探针时钟，自由滑动物体和关节部件使用不同追踪路径。评估按同一物体留出推碰，不等于跨物体零样本；真机安全限力消融有独立腕部传感器。

- 方法：重建几何并提取物体运动；在仿真拟合交互参数。
- 结果：35 个物体及关节部件的 404 次留出推碰中，相对 VLM 猜物性基线，运动预测误差下降 58%–72%；三种本体另有 129 次真机回合。
- 适用边界：降低推碰预测误差不等价于抓取成功率同比提高；识别能力取决于激励方向、传感器标定和可辨识性。

[独立详情](../../wiki/entities/paper-pokebot.md) · [项目页](https://poke-it-bot.github.io/) · [作者仓库](https://github.com/curryabalone/PokeBot-Code)
