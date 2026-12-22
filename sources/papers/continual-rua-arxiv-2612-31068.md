# From Episodic to Continual Robot-Use Agents for Long-Horizon Mobile Manipulation

- **类型：** paper
- **原文：** [arXiv:2612.31068v1 HTML](https://arxiv.org/html/2612.31068v1) · [PDF](https://arxiv.org/pdf/2612.31068v1)
- **作者：** Chenxin Ma、Xin Liu、Hao Jing、Zhihao Zhang、Zeyu Zhang、Ziyuan Jiao
- **机构：** 北京航空航天大学、北京通用人工智能研究院（BIGAI）
- **核对日期：** 2026-12-22
- **核对范围：** arXiv v1 全文 §1–6、图 1–3、表 1–3（包括连续/新会话和导航迁移）；无单列附录。
- **通读：** 已完成

## 摘录与核验

- **接口与方法：** 固定推理模型与机器人执行器，将连续感知、事件推送和操作证据留在共享世界状态中，跨任务乃至会话重启复用。
- **结果口径：** 实验复用同模型与执行器，解耦会话和物理环境；§4.1 明确使用理想化拾放。
- **工程限制：** 仿真用 1.5 m 范围内的理想化拾放动作，不包含真机抓取不确定性；未给端到端延迟。论文只覆盖少量场景，未观测的人或其他代理移动物体仍可能使证据过期。未核实官方代码发布。

## 关联材料

- [独立详情](../../wiki/entities/paper-continual-rua.md)

