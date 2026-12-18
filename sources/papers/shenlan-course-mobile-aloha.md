# Mobile ALOHA: Learning Bimanual Mobile Manipulation with Low-Cost Whole-Body Teleoperation

- **类型：** paper
- **原文：** [论文 PDF](https://arxiv.org/pdf/2401.02117) · [arXiv 摘要](https://arxiv.org/abs/2401.02117)
- **核对范围：** arXiv v1 全文 20 页，正文 §§1–9、表 1–4、附录 A.1–A.4；核对三视角、静态合训、各任务试次数和开环回放。
- **通读：** 已完成
- **版本指纹：** SHA-256 `ad457dae227c27b0c2a15badfea5abbc6b0802877b25feceedeb770f0ebdb604`。
- **作者项目：** https://mobile-aloha.github.io/

## 核心摘录（归纳）

1. 方法：把底盘速度与双臂关节动作放进统一控制，利用静态 ALOHA 数据帮助训练移动示范。
2. 指标与条件：论文比较是否加入静态示范；不同任务的训练样本与评估次数见下段。
3. 使用边界：本体尺寸、双臂可达域、标定及相机布置会改变泛化；与社区复现仓分开记。

对 wiki 的映射：[Mobile ALOHA：全身遥操双臂移动操作](../../wiki/entities/repo-markfzp-mobile-aloha.md)。

## 全文复核

7 项移动任务中 Cook Shrimp、High Five 各 20 条，另 5 项各 50 条；Cook Shrimp 只评 5 次，其余各 20 次。合训 825 条静态示范、底盘维补零并均衡采样两类数据。正文与附录的相机频率写法不同，不能拿其中之一当统一规格。
