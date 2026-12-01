# WISER-RL: A Wake–Sleep Learning Mechanism for Robot Reinforcement Learning from One Demonstration

- **类型：** paper
- **作者：** Kwunhang Wong、Yang Bai、Qingyang Bao、Liudi Yang、Chenzhi Liu、Jiehong Lin、Wei Huang、Lin Li、Ziyuan Liu、Yujie Yang、Gitta Kutyniok、Zhongrui Wang、Xiaojuan Qi
- **机构：** 香港大学、慕尼黑大学、慕尼黑机器学习中心、弗赖堡大学、香港科技大学、华为海森堡研究中心（慕尼黑）、南方科技大学
- **版本：** arXiv:2611.34043v1，2026-11-25
- **链接：** [摘要](https://arxiv.org/abs/2611.34043v1) · [PDF](https://arxiv.org/pdf/2611.34043v1) · [HTML](https://arxiv.org/html/2611.34043v1)
- **核对范围：** v1 公开 PDF 共 10 页，正文 §1–6、算法 1、表 1–2、图 1–7 与参考文献；正文提及额外补充材料，本次未独立取得。未复现实验。
- **通读：** 已完成
- **项目页：** [WISER-RL](https://baaiy0610.github.io/WISER-RL/)（[归档](../sites/wiser-rl.md)）
- **开放状态：** 截至 2026-12-01，项目页提供方法、实机演示及结果，未列可验证的官方代码、权重或训练数据入口。

## 核心摘录与映射

1. §3.2：DiT 候选分歧经 EMA 后超过阈值，由冻结 GPT 接手本回合并记录结果。对 wiki 的映射：[核心原理](../../wiki/entities/paper-wiser-rl.md#核心原理)。
2. §3.3–3.4：CAER 重权成功窗口的模仿信号，离线 RL 保留合法失败的奖赏信号；最终 PPO 用新自主回合。对 wiki 的映射：[核心原理](../../wiki/entities/paper-wiser-rl.md#核心原理)。
3. §4.2–4.4 与 §6：报告六项仿真、两项真机 PPO 后的选定评测结果，同时披露真机复位和故障干预。对 wiki 的映射：[实验与结果](../../wiki/entities/paper-wiser-rl.md#实验与结果)。
