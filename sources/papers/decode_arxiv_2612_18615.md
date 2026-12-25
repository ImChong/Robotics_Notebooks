# DECODE：长自回归视频生成的去漂移自蒸馏

- **论文：** [arXiv:2612.18615v1](https://arxiv.org/abs/2612.18615v1) · [HTML全文](https://arxiv.org/html/2612.18615v1)
- **作者：** Xiaoxi Liang、Yishan Huang、Jiasheng Zhang、Renlong Chen
- **机构：** Philo AI、香港大学（HKU）
- **提交：** 2026-12-11
- **核对范围：** 官方 v1 对应28页 HTML，正文 §1–6、式1–11、图1–6、表1–4、附录A–E（含算法S1、表S1–S12、图S1–S7）；核对页上配套对照与演示说明，未逐帧下载对照视频或逐篇通读引用论文。
- **通读：** 已完成
- **入库：** 2026-12-25

## 技术证据

1. Eq.5：给定漂移历史，干净历史对应运动不唯一，MSE 的最优条件均值可能使细节模糊。C.2：100真实片段×4随机种子，采样21–30秒窗口；不同seed内容相似0.72、与真实0.60，漂移方向相似0.64 vs clean-history baseline 0.35；更换最近chunk会把漂移连同内容带给教师（S4）。
2. Eq.6：在线学生从真实开头生成长轨迹；同时间戳的生成与真实 latent 差量乘0.5，叠加早段干净历史。差量仍含自然运动变化，不是精确漂移真值。
3. Eq.8：EMA 教师分别在 clean 和 grafted 历史预测同一 noisy chunk velocity，目标为 grafted 预测加5×5 box low-pass 的两者差；高频来自 grafted-history **EMA 教师**，不是直接复制在线学生。C.4：1000短窗口高频相关中位0.006，作者能量估计84%无关纹理、16%漂移；Gaussian低通过滤验证16%。C.5 的直接高频监督训练后响应仍91%，不能推导通用高频漂移一定不可学习。
4. 首2 chunk在4个采样噪声层级对冻结基础模型施加 anchor，后27 chunk×4投影，8+108=116个query；前6历史chunk暖身。
5. 346真实Pexels视频、495样本（不同 offset），832×480、Wan2.1 VAE、Qwen3-VL-8B整段caption。rank/alpha256，AdamW 1e-5，300步，两H100、每GPU batch1。表S9作者估27 H100 GPU-hours（比较OPSD-V 220），非相同环境独立成本复测。
6. Table 1 240秒 Self Forcing VBench-Long 82.16→83.68，ΔE 9.43→4.96，imaging drift1.44→0.58，但4th-min sharpness0.96→0.89；LongLive 83.79→84.07，ΔE7.29→5.35，drift0.76→0.38、sharpness0.70→0.76。Clean Forcing对照可能由开局已模糊造成低漂移，不能只看差分。60秒结果84.38/84.68。D.2六次10秒prompt段切换时重新计算KV cache；D.3 SGF+基底85.75→85.85且sharpness0.85→0.83。
7. S11选λ=0.5而非总分最高λ=0.75（后者sharpness0.76）；S12 k=5最均衡；模型视频内容一致性不构成机器人动作条件/物理一致性验证。

对应 [DECODE](../../wiki/entities/paper-decode-long-video.md)。
