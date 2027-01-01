# SpecWM: Turning Verification into Refinement for Streaming World Models

- **类型：** paper / arXiv 预印本
- **作者：** Jiaming Li、Lingzhen Li（共同一作）、Xiaze Yang、Chenyu Zhu、Kaiqi Liu、Xiaotong Zhao、Songlian Li、Toyota Li、Alan Zhao、Haobin Zhong、Yue Ma、Zhiyuan Ma（通讯作者）
- **机构：** 华中科技大学、腾讯、北京大学、香港科技大学
- **版本：** arXiv:2611.26211v1，2026-11-19
- **原文：** [arXiv](https://arxiv.org/abs/2611.26211v1) · [11 页 PDF](https://arxiv.org/pdf/2611.26211v1) · [HTML](https://arxiv.org/html/2611.26211v1)
- **项目：** [官方展示站](https://mair-lab-hust.github.io/SpecWM/)；[项目页归档](../sites/specwm-project.md)
- **核对范围：** 2027-01-01 通读公开 v1 PDF 的 11 页（§1–6、式 1–7、表 1–3、图 1–6 的数据与标题、LLM 使用说明、参考文献目录），并核对 HTML、官方项目 README 与展示站正文。正文多处引用另份 supplementary material（插值/随机状态、转向检测、缓存更新、Hy-Nomas 采样及人评计算），但公开 PDF 未附独立补充材料；arXiv 源码压缩包仅 main.tex、main.bib、模板、图像与元数据，未找到独立 supplementary。以下通读状态仅针对实际发布的完整 v1，不声称已读未发布材料或逐帧审查项目演示。
- **通读：** 已完成

## 关键证据

| 原文章节 | 核对后的摘要 | 对 wiki 的映射 |
|---|---|---|
| §3、§4.1 / 式 2–5 | 同一潜空间表示、chunk 长度、控制与已提交历史的 draft / target；先将各步 clean prediction 按目标噪声水平插值、复噪。固定在末级探测目标速度场，并从 noisy latent 减去 `sigma * v` 得到 clean candidate，再以归一化 L1 差异评分。 | 验证值与可复用修正不是外部视觉奖励 |
| §4.2–4.4 / 式 6–7 | 双阈值 A/F/R；1 步 F 直接提交探测所得，2/3 步由较早 aligned latent 重做 target chain（固定 final probe 另计）；R 全程重生成；连续 2 R 则后续 4 chunk 仅 target。控制转向位置及紧接位置为 3→2→1 修正；K=1 异步重叠，只有 A 能保留下块抢跑，F/R 回滚重提，双方 KV 最终只有共同已提交历史。 | 状态版本及计算预算，而非 token 级精确采样 |
| §5.1–5.3 / 表 1–2 | 全 158 WBench Navigation，253 frames、16 fps、16 chunks、4 latent frames/chunk，LingBot-World v2 causal-fast 1.3B/14B、每模型 4 GPU，重叠 8 GPU。20 个 calibration cases，以 70/90 分位定阈值 0.2381/0.2704。SpecWM 1.63×、A/F/R/T=68/13/10/9、NavScore=85.63 与 target 85.49 接近；消融随机分配同份额 0.95× / 75.98，不能只看 A 率。 | 摄像机轨迹、生成速度、GPU 资源与评分口径分别计量 |
| §5.4 / 表 3 | LongSpecBench 100 scenes（30 WBench、30 WorldMark、40 TrajectoryBench），前 20 阈值校准 0.2395/0.2716，后 80 评估；509 frames、约 32 s、10–12 次转向/重访。SpecWM 1.67×、Revisit 76.56 vs target 76.77 / draft 66.40；WMQ 72.41/QES 70.32。 | 长期生成重访一致性，非地图定位指标 |
| §5.5 / 图 6 | Hy-Nomas 共享 distilled 8B 权重，4/8 去噪步配对，280-case benchmark 的四维人评；1.33×，与 target 比每维平局比例最大。官方 README 补充 6→4→2 fine-step 区间、顺序共享 KV、同 8 GPU。 | 共享权重按去噪预算划分角色；不是新训练模型 |

## 独立数值核对

本次纯 Python 用文中展示值重算 LongSpecBench 表 3 全六行 WMQ/QES（SpecWM 72.4108/70.321，保留两位等于 72.41/70.32；其余均在四舍五入精度范围内）。重访缺口回收 `(76.56-66.40)/(76.77-66.40)=97.97%`，WBench NavScore 相对 draft +9.64、相对 target +0.14。按固定 GPU 资源占用假设推算重叠 8 GPU 对比 target 4 GPU 的相对预留 GPU·s 为 `2/1.63=1.227`，约高 22.7%；不是实测 GPU 利用率或功耗，也不是同卡数吞吐结论。

自编最小数值 fixture 验证式 (2) clean estimate、式 (6) 六个阈值边界、两种连续拒绝/四块 fallback 序列、转向 3→2→1 的步长序列；仅对论文规则与计算关系做静态复核，未执行作者模型或推理实现。未取得 SpecWM 专用源码、LongSpecBench 原始样本或完整日志，无法独立复现性能。

- **沉淀到 wiki：** [SpecWM](../../wiki/entities/paper-specwm.md)
