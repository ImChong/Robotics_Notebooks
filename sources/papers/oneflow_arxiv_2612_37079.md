# OneFlow 论文原文核读
- 原文：[arXiv v1 PDF](https://arxiv.org/pdf/2612.37079v1) · [HTML](https://arxiv.org/html/2612.37079) · [作者项目页](https://ky-ji.github.io/oneflow/)
- 版本：2026-12-22 / arXiv:2612.37079v1；作者 Kangye Ji、Yanze Zou、Hanyun Cui、Zhijian Fang、Yuzhi Huang、Jingyan Jiang、Chenglei Wu、Yuan Meng、Zhi Wang；清华大学、Velabot AI。
- **通读：** 已完成
- 核对范围：21 页、正文 §1–5、附录 A–D、算法 1、表 1–14 和图 1–8（含图注）、参考文献。
- 代码：[固定提交](https://github.com/ky-ji/OneFlow/tree/60bf01ef23a2eb31f87c13cea498736f3b3d7ecf)，PolyForm Noncommercial 1.0.0，依赖的上游模型/算子另有许可。包名 oneflow-policy，非 OneFlow 深度学习框架。
- 源码核对：README、docs/models.md、docs/execution-engine.md、src/oneflow_policy/samplers/oneflow.py（step/_sequential）、core/alignment.py（align_trajectory）、core/scan.py（AffineScan），非运行复现。
## 核读结论
复用 N+1 个不同噪声层的动作块；按执行 E 步移窗，保留 H-E 步及其配对噪声，尾部复制各层末动作残差并加入共享新噪声。每次 warm 重规划以 N 个候选为 batch，用新观测预测速度并通过下三角系数重建全部中间态。首轮仍有 N 次串行 Euler；混合 cold/warm batch 可有 N+1 次。最终输出等于末层端点估计；跨重规划持续修正中间态才是机制。固定观测 E=0 时最多 N 次并行更新恢复串行轨迹，不代表实际动态闭环等价；内存 O(NHd)，重建 O(N²Hd)。
RoboMimic State/RGB 由 Native 10-step 的 53.2/61.2% 到 61.3/64.7%；Native 每个场景零噪声一次，OneFlow 每场景三种 Gaussian tail seed，置信区间分组 bootstrap。SimplerEnv XR0/GR00T 平均 74.0/59.9→81.3/62.5%；RoboTwin 50任务×2条件×100 试次，Fast-WAM/OpenWAM 89.4/82.1→91.0/88.3%。WAM 按官方当前帧部署模式，未加速在线未来视频去噪。
A100 80GB 独占、batch 1、48 warmup +120 timed，从 CPU 观测到 CPU 动作且同步；不包含环境和一次性设置。五模型 OneFlow+ 0.99/12.68/9.77/19.40/16.62ms，相对未优化 Native 10.3–30.3×，同引擎 Native 多步仅 1.4–3.5×。固定形状 CUDA Graph、共享条件、融合和 autotune；融合会增加驻留显存。
Franka 7DoF，RTX4090，四动态任务各 100 演示微调、每方法50回合；60fps 相机，H16 E1 N4、目标60Hz低层180Hz。Native/OneFlow/OneFlow+ 中位模型时延46.99/27.98/11.97ms；冰球返还率6/34/66%，滚瓶18/44/72%，传送带堆六碗0/22/30%，小车可见时长比12/24/54%。冰球每回合10球；跟车10fps自动标注后人工复核，不同任务的百分比含义不同。附录 C.4 同引擎 Native 对照不等于完整控制链路时延。局限：需重叠时域、固定 H/E/N、冷启动；GPU 资源/功耗和 kernel plan 限制；并非训练新控制器。论文作者报告，未独立复现。

项目页 2026-12-25 实际可打开，头部 Code 指向官方仓库；页面还演示第五项 Block following，但论文量化仅四项。其 RoboMimic 表值与 v1 PDF 不同（如 Native10 state 54.40 vs 53.2），本文统一使用 PDF 数字。页面视频显示 clip unavailable，本次未独立播放。公开源码含核心 sampler 和五类适配器 / engine，模型检查点需从各上游获取；项目页未见独立真机数据下载入口。
