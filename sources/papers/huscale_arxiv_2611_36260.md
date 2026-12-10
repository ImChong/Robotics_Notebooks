# HuScale: Scalable Task-Level Data Generation for Humanoid Loco-Manipulation with KeypointVLA

- **作者：** Guanyu Cai、Zheng Cao、Quanbao Lin、Tengjie Zhu、Guanzhu Ren、Yu Zhang、Tianchen Deng、Yao Mu。
- **机构：** 上海交通大学、浙江大学。
- **版本：** arXiv:2611.36260v1，2026-11-26，预印本。
- **原文：** [摘要](https://arxiv.org/abs/2611.36260v1) · [全文](https://arxiv.org/html/2611.36260v1) · [PDF](https://arxiv.org/pdf/2611.36260v1)。
- **项目：** [作者项目页](https://guanyucai-sjtu.github.io/huscale-project-page/) · [源码与发布边界](../repos/guanyucai-sjtu-huscale.md)。
- **核对范围：** 正文 §1–5、图 1–9、表 1–3、式 1–5、评测协议与参考文献；发布范围另对照官方仓库。
- **通读：** 已完成

## 原文要点

- 原子技能用物体系关键点和分阶段接触、手部命令描述。组合后由闭环物理跟踪和结果检查产生完整示教，不是直接把人工标注的关键帧当训练轨迹。
- KeypointVLA 使用六点位姿与腕指关节通道。对模型生成的历史块保留前缀，训练后缀从预测历史逐渐过渡到参考动作。
- 真机表 3 将带物体位姿输入的采集器和仅以仿真示教训练的视觉策略分列；不应将采集成功率计入零样本策略。

## 对 wiki 的映射

- [HuScale 独立详情](../../wiki/entities/paper-huscale.md)。
