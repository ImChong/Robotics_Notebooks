# ShadowMimic · 原文核对

- **类型：** 论文预印本
- **机构：** 中国科学院自动化研究所；中国科学院大学人工智能学院；北京中科慧灵机器人技术有限公司（Beijing Zhongke Huiling Robot Technology Co., Ltd.）；北京理工大学
- **版本：** arXiv:2612.29589v1，2026-12-17 提交
- **原文：** [摘要和版本](https://arxiv.org/abs/2612.29589v1) · [全文 HTML](https://arxiv.org/html/2612.29589v1) · [PDF，8 页](https://arxiv.org/pdf/2612.29589v1)
- **代码：** [PoirotJin/ShadowMimic](https://github.com/PoirotJin/ShadowMimic)（[官方源码归档](../repos/shadowmimic.md)，MIT，核查提交 `c64ceb3`，2026-12-23）
- **核对范围：** 2026-12-22 初次通读、2026-12-23 独立复读 v1 公开全文 §I–IV、式（1）–（10）、图 1–4、表 I–VI 与局限，并用 PDF 核对首页作者与机构署名及真机图表停止条件；同时核对官方代码仓 `PoirotJin/ShadowMimic`（43 个文件，含 Stage I/II/III 源码、配置、评测、ONNX/Sim2Sim 与单元测试）。v1 没有单列书面附录；仓库附 Unitree G1 演示视频 `g1_demo.mp4`，未见预训练权重、外部动作集/G1 MJCF、实机 CycloneDDS 驱动或第二本体的公开入口；无独立实测。
- **通读：** 已完成

| 原文章节 | 核对后的摘要 | 对 wiki 的映射 |
|---|---|---|
| §II-A–C / 式（1）–（8）、表 I | 仿真专用四模态 $\mathrm{SE}(3)$ 世界模型 $F_\xi$ 与独立拟合并冻结的 44 维本体预测器 $F_0$ 分离；$y_t$ 含 3+3+21+17 维，策略另读 104 维步特征、8 帧历史与 10 个未来参考词元；Stage II 用冻结 $F_0$ 配合 256 维 GRU 做 50 Hz 有界延迟补偿。 | 输入索引、21-DoF 关节顺序、训练与执行边界 |
| §II-D / §III-B–D、式（9）–（10）、表 III–V | 冻结 $F_0$ 通过 220 步 Adam 无 rollout 拟合 147 参数结构化等效执行器映射与整数滞后 $\ell$，辨识后回仿真混合 30% 名义域并向训练期 $F_\xi$ 与 critic 注入 1-bit 组别位重训。一步拟合误差与闭环完成率排序不一致；六植物 OOF 中执行器与惯量负载恢复高，低摩擦无可测改善。 | 离线辨识流程、代理选型、1-bit 组别消融与恢复边界 |
| §III-E、表 VI | Unitree G1 机载 Jetson Orin 50 Hz 推理（5.0–5.3 ms / Stage I+II 7.6–7.8 ms）+ 200 Hz CycloneDDS 软安全监控。4.5 kg 胸载使用与踢腿不重合的 36.7 s 舞蹈与站立日志盲辨识，混合重训权重负载 4/4、卸载 5/5（此前负重行走触发保护停止）；0.60 $K_p$ 右腿降增益四组交替 AB 试验由 2/4 升至 4/4。 | 真机评测口径、源码运行时序与复现局限 |

- **沉淀到 wiki：** [ShadowMimic](../../wiki/entities/paper-shadowmimic.md)
