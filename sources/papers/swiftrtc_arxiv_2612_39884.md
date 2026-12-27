# SwiftRTC: Accelerating Real-Time Chunking in World Action Models Without Retraining

- **类型：** paper
- **作者：** Jiaming Tan、Guodong Lv、Yixing Zhang、Xiangrui Wang、Daquan Zhou、Yuchao Yang、Yuqi Su
- **机构：** 北京大学（Peking University）
- **原文：** [arXiv:2612.39884v1](https://arxiv.org/abs/2612.39884v1) · [HTML](https://arxiv.org/html/2612.39884v1) · [PDF](https://arxiv.org/pdf/2612.39884v1)
- **版本：** v1，2026-12-23 19:36 UTC，7页，7图，3表
- **核对范围：** 2026-12-27 通读 arXiv v1 HTML 全文（摘要、§I–VI、式1–21、图1–7及图注、表I–III、参考文献；正文后无附录）。原图未逐一视觉检查。表III 为条件勾选表，文字正文给出详细时延和缓冲结果。检查论文和标题/作者的公开代码检索，未发现 SwiftRTC 独立项目页、代码、权重或真机数据发布链接。参考文献所列 Phoenix-MWA RTC 训练配置属于上游策略而非 SwiftRTC 实现。
- **通读：** 已完成

## 核读提炼

- §II 推理型 RTC：上一动作块按时间戳移去已执行步（offset s），把剩余 H-s 步与新块前缀对齐，延迟 d 内的权重最高，重叠末端衰减，其他零权重；流模型洁净估计 x0=x−σv，误差 e=W·(y−x0)，反传向量-雅可比积 g=Jᵀe，修正速度 v'=v−w(σ)g 后 Euler 更新。保留完整 VJP 不等同只取 e 的 Jacobian-free 修正。
- §III-A/B 核心：在请求固定 c、参数、视觉噪声和去噪调度时，必须满足视觉初态不依赖动作；每个上下文 query 对 action key 禁止可见且其他 conditioning/采样不受动作影响。视频 sampler 确定性逐步更新，故跨当前及历史步骤的 context 对 action 梯度为零。AutoAct 根据每层可见 mask 传播 active rows，跨步只传递保留行并重新播种动作。OpenWAM1.3B 单向 mask 的1440个 video rows inactive，mutual mask 第一层即960行 active，不能全冻结。
- §III-C/D FC-VJP：每步仍重新计算视频 K/V；把 context query 放在 no-grad，action query 保持真实 mask 和原 softmax 读到的完整 K/V（context detached）。XSO 双流、双缓冲、CUDA Graph，用 CUDA 事件保证同一步 K/V 可用及上一读完成才复写；下一视频步和当前动作 VJP/Euler 并行，而非少生成视频、重用上一块或跳去噪。
- §III-E CAP 根据独立运行耗时与竞争并发时效率估计关键路径，不能把共享 GPU 两流简单视作独立算力。校准两步 × 六请求，RTX PRO6000 本地预测误差≤0.9%；MPS50/30% SM cap 重新校准≤0.7%（模拟资源限制不是低显存平台实测）。
- §IV 表II：两轮每100 requests BF16 CUDA Graph，中位数五配置 RTX PRO6000 加速1.91–2.40倍、H800 PCIe 1.71–2.10倍，对照同 GPU 同权重、同 schedule 的 RTC；确定性 FP32 eager FC-VJP 对 joint RTC 400请求 bitwise 一致，XSO 对 serial FC-VJP 500请求 bitwise 一致；PRO6000 BF16 中位相对动作 L2 差0.15–0.25%，不是所有模式逐 bit 一致。
- §IV-D 双臂 PiPER 30 Hz、三图及14D关节/夹爪动作、32步块、8步BF16去噪、估计网络往返47 ms，按观测 tick 索引并跳过收到时已过期动作；首次 s≥8 且无在途请求时重规划。相同普通任务 checkpoint 下，inference-time RTC→SwiftRTC 中位服务端801.1→386.2ms，E2E855.0→440.4ms，空缓冲tick比例76.0→0.4%。SwiftRTC 中位请求偏移s=14，18tick预算约599ms；缓冲余量中位数+4tick vs −20tick RTC。单独15回合/方法，低速传送带、无动作融合：8/15 naive async（53.3%）、2/15 RTC（13.3%）、13/15 SwiftRTC（86.7%）。不同有无引导的中位延迟不能简单相减作因果。
- RoboTwin 三任务60回合，60 ms动作周期（16步预算960 ms）下 SwiftRTC 690/690准时；56 ms周期（896 ms预算）629/629准时。仿真早停和逆解失败存在，这些是请求完成计数非全部回合任务通过率。
- 训练-free仅指把 RTC 加速应用既有 checkpoint；PiPER 两种 Phoenix-MWA 策略从共同初始化各微调30k BF16步，50个演示，59,631/2,446训练/验证窗口，B200；不是从零样本学习机器人。XSO 资源竞争下可能不加速，如 Phoenix-MWA 无引导时相对步内流水2.4%慢于基线。

## 对 wiki 的映射

- [SwiftRTC 详情](../../wiki/entities/paper-swiftrtc.md)：RTC 数学、适用 mask、时序并行与截止时间对照。报告数字均为作者实验；未独立运行其 kernel 或真机。
