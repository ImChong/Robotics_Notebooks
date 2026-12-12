# discorl：论文来源归档

## 一手全文核对

- **固定原文：** <https://www.nature.com/articles/s41586-025-09761-x>
- **补充材料：** [出版社 PDF](https://static-content.springer.com/esm/art:10.1038%2Fs41586-025-09761-x/MediaObjects/41586_2025_9761_MOESM1_ESM.pdf)
- **核对范围：** Nature 版本记录、实证、解释分析、Methods；配套 8 页补充材料 §1–3。
- **通读：** 已完成

补充 Fig.1 以合成数据检验元网络能近似 C51 目标与 PPO-Clip 比例，不是这些手写算法实际被搜索重新发现。Extended Data Fig.4 报告 Atari 57 项、固定训练环境步数下达到 MuZero 最终分数约少用 40% 评估算力，不包括发现一个新更新规则的全部成本。

工程边界：先固定可见的轨迹输出、Q 辅助头与采样机制，再分开元发现与持出任务的学习预算；补充 §1.1 明确元网络不直接接收原始观测，不能误画成世界模型。

[对应节点](../../wiki/entities/paper-discorl.md)。
