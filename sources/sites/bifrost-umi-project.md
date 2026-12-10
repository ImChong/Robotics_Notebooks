# BifrostUMI 项目页（baai-aether.github.io/BifrostUMI）

- **核对范围：** 已核查并读取官方/一手页面全文（https://baai-aether.github.io/BifrostUMI/，HTTP 200 可读文本 8337 字符）。
- **通读：** 已完成

> 来源归档

- **标题：** BifrostUMI: Bridging Robot-Free Demonstrations and Humanoid Whole-Body Manipulation
- **类型：** site（项目页 + 实验视频）
- **URL：** <https://baai-aether.github.io/BifrostUMI/>
- **论文：** <https://arxiv.org/abs/2605.03452>
- **入库日期：** 2026-05-23
- **一句话说明：** BAAI Aether 官方页：类人三层级叙述、Pico+双夹爪采集硬件图、扩散高层 + SKR + WBC 方法分解、G1 杂乱桌面与桌下全身任务视频、BibTeX；代码标注 Coming Soon。

## 页面结构（维护索引）

| 区块 | 内容要点 |
|------|----------|
| Experiment Results | 杂乱桌面 pick-place；桌下全身处置视频 |
| Human-Like Hierarchy | 高层 visuomotor → SKR → 低层 WBC 三层分解 |
| Abstract | 无机器人采集、关键点轨迹 + 腕部视觉、扩散策略、SKR、G1 验证 |
| Hardware | Pico 4 脚/腰追踪 + 双腕鱼眼夹爪；三路同步流 |
| Method Overview | 三阶段管线总览 |
| High-Level Diffusion Policy | DINOv2、47-D 动作、H=48、局部系监督 |
| SKR | 仅缩放骨盆–脚高度；mink IK 闭环 |
| Experiments | Unitree G1 两任务描述 |
| BibTeX | `@misc{yu2026bifrostumibridgingrobotfreedemonstrations,...}` |

## 对 wiki 的映射

- 主实体：[BifrostUMI（论文实体）](../../wiki/entities/paper-bifrost-umi.md)
- 论文摘录：[bifrost_umi_arxiv_2605_03452.md](../papers/bifrost_umi_arxiv_2605_03452.md)
