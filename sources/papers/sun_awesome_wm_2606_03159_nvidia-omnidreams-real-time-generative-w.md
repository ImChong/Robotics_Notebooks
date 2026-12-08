# NVIDIA OmniDreams: Real-Time Generative World Model for Closed-Loop Autonomous Vehicle Simulation

> 来源归档（sun254667 Awesome 策展索引级）

- **列表：** [Awesome World Models](https://github.com/sun254667/awesome-world-models)
- **分组：** 111 General Simulation Platforms
- **编号：** 021/571
- **入库日期：** 2026-08-10
- **arXiv：** 2606.03159
- **出处：** arXiv 2026
- **论文：** <https://arxiv.org/abs/2606.03159>
- **代码：** 未在清单中标注

- **Highlights（清单）：** NVIDIA's real‑time generative world model for closed‑loop autonomous driving simulation, with an action‑conditioned generative world model at its core, fine‑tuned on Cosmos for mid‑ and post‑training.
- **沉淀到 wiki：** [`wiki/entities/paper-sa-2606-03159-nvidia-omnidreams-real-time-generative-world-mod.md`](../../wiki/entities/paper-sa-2606-03159-nvidia-omnidreams-real-time-generative-world-mod.md)

---

- **核对范围：** 2026-12-08，通读 arXiv:2606.03159v4 正文 §1–11、附录 A–B，含 Tables 1–6 的蒸馏、时延、渲染与策略评测。
- **通读：** 已完成

## 开源边界（步骤 2.5）

| 已发布 | 备注 |
|--------|------|
| 清单条目元数据 | 本 source 为策展摘录，非全文转存 |
| 代码/权重 | 以项目页 / GitHub 实际链接为准；清单标注见上 |

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-sa-2606-03159-nvidia-omnidreams-real-time-generative-world-mod.md`](../../wiki/entities/paper-sa-2606-03159-nvidia-omnidreams-real-time-generative-world-mod.md)
- 列表实体：[`wiki/entities/awesome-world-models.md`](../../wiki/entities/awesome-world-models.md)

## 本批核对

- **机制**　以 Cosmos-Predict 2.5 训练世界场景条件，经 Diffusion Forcing 和长上下文教师做少步 Self Forcing。AlpaSim 按会话保留静态形状 KV 缓存，在块边界先取策略与交通轨迹，再请求视频。后训练 WAM 只以轻量动作头做流匹配。
- **评测**　单 GB300 的单视角 8 帧为 118 ms；16 张 GB300 的四视角 16 帧为 151 ms（每相机 105 FPS）。长教师把 15–20 秒窗口 FVD 从 409.2 降至 268.4。574 场景下策略碰撞率为 4.2% 对 Alpamayo 的 6.9%。
- **适用范围**　时延表不含异步 KV 更新。501 场景更换渲染器的比较以 533 ms 重规划，且事故仅计入距真值轨迹 4 m 内，与 574 场景、10 Hz 的策略比较属于不同协议。

- [论文页面](https://arxiv.org/abs/2606.03159v4)
- [论文 PDF](https://arxiv.org/pdf/2606.03159v4)
