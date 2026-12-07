# Matrix-Game 3.0: Real-Time and Streaming Interactive World Model with Long-Horizon Memory

> 来源归档（sun254667 Awesome 策展索引级）

- **通读：** 已完成
- **核对版本：** [作者原文 PDF](https://arxiv.org/pdf/2604.08995v3)（含本版本补充材料与附录，如有）。

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 52 Game & Open-World Exploration Application
- **编号：** 178/571
- **入库日期：** 2026-08-10
- **arXiv：** 2604.08995
- **出处：** arXiv 2026
- **论文：** <https://arxiv.org/abs/2604.08995>
- **代码：** <https://github.com/SkyworkAI/Matrix-Game/tree/main/Matrix-Game-3>
- **项目页：** <https://matrix-game-v3.github.io/>
- **Highlights（清单）：** Real-time and streaming interactive world model with long-horizon memory.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2604-08995-matrix-game-3-0-real-time-and-streaming-interact.md`](../../wiki/entities/paper-sa-2604-08995-matrix-game-3-0-real-time-and-streaming-interact.md)

---

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2604-08995-matrix-game-3-0-real-time-and-streaming-interact.md`](../../wiki/entities/paper-sa-2604-08995-matrix-game-3-0-real-time-and-streaming-interact.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 原文通读补记（2026-12-07）

- §2–4：视频、位姿、动作和提示组成训练数据；训练时重注入预测残差模拟推理误差，以相机位姿线索检索旧帧，然后用多段自回归 DMD 蒸馏及异步解码完成流式部署。
- §5.2.3 表 1：作者报告 5B、720p 的完整推理在异步 8+1 GPU 设置可达约 40 FPS；移除 INT8、轻量 VAE、GPU 检索分别为 27.38、25.79、6.60 FPS。该数值是特定并行设置的吞吐，不是单卡或键鼠到画面的端到端延迟。
- 图 9–11 的回访和 28B 样例主要为定性展示，不能推出现实几何或长期状态零漂移；表 2 补充 720×1280、17 帧的 VAE 重建延迟和质量，75% 裁剪有额外画质损失。
