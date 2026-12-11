# RynnUnify: Towards Unified Embodied Brain（arXiv:2610.32965）

> 来源归档（paper）；依据 `arXiv:2610.32965` 全文 PDF、`alibaba-damo-academy/RynnUnify @ 5653a9c` 源码与 HF 模型卡核对，2026-12-11。

- **作者：** Minghao Zhu、Bohan Hou、Kun Xiang 等（共 23 位作者，完整名单见 arXiv）
- **机构：** 阿里巴巴达摩院（DAMO Academy, Alibaba Group）、湖畔实验室（Hupan Lab）、香港中文大学（CUHK）、中山大学等，详见论文首页与 Appendix A
- **提交日期：** 2026-10-23
- **通读：** 已完成
- **核对范围：** 已提取并通读 `arXiv:2610.32965` 全文 PDF（§1–§8 与 Appendix A–E），并查验官方仓库 `alibaba-damo-academy/RynnUnify @ 5653a9c`（`BCPO/rynn_rl/train.py`、`BCPO/rynn_rl/selective_rollout.py`、`VisualPlan/run_interleave.sh`）及 HF 模型（`RynnUnify-Base`、`RynnUnify-Agentic-Reasoner`、`RynnUnify-WAM-RoboCasa`）。
- **论文：** <https://arxiv.org/abs/2610.32965>
- **代码：** <https://github.com/alibaba-damo-academy/RynnUnify>
- **项目页：** <https://alibaba-damo-academy.github.io/RynnUnify.github.io>
- **Hugging Face：** <https://huggingface.co/collections/Alibaba-DAMO-Academy/rynnunify>
- **一句话说明：** 基于 Cosmos3（16B MoT，8B 自回归推理器 + 8B 整流视频生成器）的统一具身大脑，提出 BCPO 选择性交错推理、Rynn-VP / Rynn-GEU 基准与 WAM 后训练扩展。

## 全文核心摘录

RynnUnify 结合具身理解与交错视频—语言推理，覆盖空间推理、物理预测和基于视觉未来的长程规划。其 Agentic 扩展使用 **BCPO**（Branch-Conditional Policy Optimization，每个可路由问题并行采样 4 条直接与 4 条生成辅助轨迹、冻结 8B 生成器）通过强化学习决定何时调用视频生成（Rynn-GEU 平均分 44.0→50.0）；VisualPlan 分支加入跨块场景记忆（锚点 + 3 滚动帧）、Self-Forcing 历史扰动与子任务动态时长预测（Rynn-VP 54.80 vs Cosmos 3 Nano 45.05）；World-Action Model（**WAM**）扩展通过 3 阶段后训练输出 48×12 动作块（RoboCasa365 Selected-20 51.5%、Composite-Unseen 50.0%；Astribot S1 实机三任务均值 46.7%）。

## 官方资源与开放状态

- **已开源（Apache-2.0，部分子模块独立许可）：** 代码仓包含 **BCPO** 训练/评测/服务代码（Apache-2.0）与 **VisualPlan** 交错视觉规划推理代码（NVIDIA OpenMDW-1.1）；HF 公开 `RynnUnify-Base`（Apache-2.0）、`RynnUnify-Agentic-Reasoner`（Apache-2.0）与 `RynnUnify-WAM-RoboCasa`（`license:other`）；Reasoner SFT 与理解评测链接至同团队 `RynnScale` 仓库，Generator SFT 链接至 `cosmos-framework`。
- **尚未包含在公开仓内：** Rynn-VP / Rynn-GEU 完整评测集脚本、Astribot S1 真机控制驱动与 WAM 三阶段完整微调脚本需结合外部或专有栈。

## 对 wiki 的映射

- 实体页：[`wiki/entities/paper-rynnunify.md`](../../wiki/entities/paper-rynnunify.md)
- 公司节点：[`wiki/entities/alibaba.md`](../../wiki/entities/alibaba.md)
- 代码归档：[`sources/repos/rynnunify.md`](../repos/rynnunify.md) · 项目页：[`sources/sites/rynnunify.md`](../sites/rynnunify.md)
