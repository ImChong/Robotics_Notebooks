# DriveStreamBench: Evaluating User-Conditioned Watch-and-Notify in Streaming Driving Video

- **类型：** paper
- **作者：** Yi Wang、Xin Zhao、Tian Meng、Rui Dai、Chi Zhang、Cui Tang、Bingzheng Liu、Fucheng Wang、Haopeng Zhang、Ruidong Ding、Yang Li、Kaikui Liu、Xiangxiang Chu
- **机构：** 高德地图（AMAP, Alibaba Group）
- **版本与日期：** arXiv:2611.40972v1，2026-11-30
- **原文：** [摘要与版本](https://arxiv.org/abs/2611.40972v1) · [PDF](https://arxiv.org/pdf/2611.40972v1) · [HTML](https://arxiv.org/html/2611.40972v1)
- **代码与数据工具：** [作者仓库](https://github.com/AMAP-ML/DriveStreamBench) · [固定发布](https://github.com/AMAP-ML/DriveStreamBench/releases/tag/v1.0.0) · [本地归档说明](../repos/amap_drivestreambench_v1.md)
- **检索入口：** [Hugging Face Papers](https://huggingface.co/papers/2611.40972) 是论文条目，不是数据或模型下载页。
- **核对范围：** v1 共 71 页，核对正文 §1–6 与公开附录，结合表 1–4、数据来源及抽检（附录 B–C）、提示和示例（D–F）、训练设置和扩展实验（G–H）、许可及适用范围（I）、任务分类和人工校准（J–K）。
- **通读：** 已完成

## 核心证据

1. **任务和数据（§3、附录 B–C）：** 从同一事件池组织 L1 识别、L2 自车关系、L3 时序问答和 L4 主动告警。L4 Core 与 OOD 分开；Core 不是日志、路线或地域互斥的泛化测试。**对 wiki 的映射：** [DriveStreamBench](../../wiki/entities/paper-drivestreambench.md#核心原理)。
2. **告警协议（§4、附录 D、H.16）：** 只向模型显示已到达的画面，2 FPS 输入配 1 Hz 决策。正例记首次非静默动作是否有效且准时，负例要求全程静默。不同事件的容许窗口可单侧或对称；L3 门控只调整正例命中。**对 wiki 的映射：** [基准评测](../../wiki/methods/ai-benchmark-evaluation.md)。
3. **学习效果和校准（§5、表 3–4、附录 H、K）：** 完整 Core 上，8B 零样本 30.3%、L4-only SFT 62.1%、多任务 SFT 72.3%；2 FPS 人工参考 91.2%，不是同一采样和决策协议。短版专用于上下文受限的对照；时间指标与墙钟延迟区分。**对 wiki 的映射：** [实验与评测](../../wiki/entities/paper-drivestreambench.md#实验与评测)。
4. **开放与伦理（附录 B.5、I）：** 开放标注和重建说明，视频取得和使用仍受原始许可限制；外部视频需按发布说明应用隐私遮挡，不把可评测等同为可上路。**对 wiki 的映射：** [局限与风险](../../wiki/entities/paper-drivestreambench.md#局限与风险)。
