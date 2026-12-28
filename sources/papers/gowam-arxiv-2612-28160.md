# GoWAM: World Action Models with Subgoal Imagination

> 来源归档（paper / arXiv 全文核对）

- **标题：** GoWAM: World Action Models with Subgoal Imagination
- **类型：** paper
- **作者：** Jindi Lv, Junyi Bao, Chenxi Cheng, Peng Li, Guangqiang Wang, Yang Wang, Yun Ye, Xiaofeng Wang, Yuhao Zhou, Hongjie Wu, Chunlin Zhou, Jiancheng Lv, Guan Huang, Zheng Zhu
- **arXiv：** [2612.28160](https://arxiv.org/abs/2612.28160)（v1，2026-12-17）
- **原文链接：** https://arxiv.org/html/2612.28160
- **项目页：** https://go-wam.github.io/
- **代码仓库：** https://github.com/Go-WAM/GoWAM（**已开源**，MIT，含 LIBERO-Plus 与 RoboDojo 训练/评测代码）
- **模型权重：** [Hugging Face: WhitemainJoey/GoWAM](https://huggingface.co/WhitemainJoey/GoWAM)
- **机构：** 四川大学（SCU）、浙江大学（ZJU）、极佳视界（GigaAI）
- **入库日期：** 2026-12-28
- **核对范围：** 已通读 arXiv HTML v1 全文（第 1–5 节：Abstract、Introduction、Related Work、时间排序子目标视觉监督、子任务结构化历史记忆与并行交叉注意力、联合视频–动作自蒸馏、LIBERO-Plus/RoboDojo/PiperX 真机三任务实验、全部消融表 3–6 及 Limitation），并核查项目页、GitHub README 及 `training/scripts/train.py`。
- **通读：** 已完成
- **二手线索：** [具身智能研究室年末 39 项目盘点](../blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 核心摘录

1. **三项核心机制**：① **子目标想象监督**：按时间排序拼接 $K=4$ 帧近期未来与当前子任务完成事件帧 $g_t=x_{\tau_t}$，用混合比例类型嵌入 $e_{\mathrm{short}}/e_{\mathrm{subgoal}}$ 适配 VAE 时间压缩；② **子任务历史记忆**：保留初始帧与最近 $N=4$ 个完成帧，经并行交叉注意力注入视频与动作专家（Wan2.2-TI2V-5B + MoT ActionDiT）；③ **联合视频–动作自蒸馏**：同一权重做有记忆/无记忆双前向，以停梯度有记忆输出蒸馏无记忆分支（$\lambda=0.5$），部署时完全去掉记忆与未来视频生成。
2. **主结果（无机器人数据预训练）**：LIBERO-Plus（10,030 任务）**78.72%**（较 SG-WAM 73.0% +5.7 pp）；RoboDojo 均分 **10.64** / 成功率 **7.25%**（较 X-WAM 7.69 / 3.83% 相对 +38.4% / +89.3%，Long-Horizon 22.36 / 13.75%）。
3. **真机 PiperX**：Microwave（4 子任务）100%、Stack Plates（2 子任务）100%、Pack Handbag（20 子任务，含拉链与可变形物体）**70%**（$\pi_{0.5}$ 20%、Fast-WAM 10%，吞吐 24 次/h 为 $\pi_{0.5}$ 4 倍）。
4. **消融关键结论**：仅加长固定预测帧（Extended-Horizon）反而把 LIBERO-Plus 从 77.50% 拉低至 73.10%；仅视频蒸馏（75.07%）或仅动作蒸馏（75.99%）均逊于无蒸馏（77.02%），联合蒸馏才达 **78.70%**。

## 对 wiki 的映射

- [GoWAM 论文实体页](../../wiki/entities/paper-gowam.md)
- [年末 39 项目技术地图](../../wiki/overview/embodied-ai-year-end-39-projects-technology-map.md)
