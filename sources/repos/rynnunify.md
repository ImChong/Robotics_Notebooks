# RynnUnify 官方仓库

> 来源归档（repo）

- **标题：** RynnUnify: Towards Unified Embodied Brain
- **类型：** repo
- **链接：** https://github.com/alibaba-damo-academy/RynnUnify
- **arXiv：** <https://arxiv.org/abs/2610.32965>
- **入库日期：** 2026-10-29
- **一句话说明：** RynnUnify以推理器和视频生成器交替规划，并扩展到机器人动作；实验覆盖具身理解、长程视觉规划与真机，但各能力的评测范围需分别看待。
- **沉淀到 wiki：** [`wiki/entities/paper-rynnunify.md`](../../wiki/entities/paper-rynnunify.md)

## 开源状态

- **已开源（2026-12-11 复核 `@ 5653a9c`）：**
  - **代码许可证：** `LICENSE` 为 **Apache-2.0**；`BCPO/` 继承 Apache-2.0（含 `rynn_rl/train.py`、`selective_rollout.py`、`selective_objective.py`、`rewards.py`、`serve_generator.py`、`serve_judge.py`）；`VisualPlan/` 源码头标注 **NVIDIA OpenMDW-1.1**（含 `run_interleave.sh`）。
  - **HF 权重：** [`RynnUnify-Base`](https://huggingface.co/Alibaba-DAMO-Academy/RynnUnify-Base)（Apache-2.0）、[`RynnUnify-Agentic-Reasoner`](https://huggingface.co/Alibaba-DAMO-Academy/RynnUnify-Agentic-Reasoner)（Apache-2.0）、[`RynnUnify-WAM-RoboCasa`](https://huggingface.co/Alibaba-DAMO-Academy/RynnUnify-WAM-RoboCasa)（`license:other`）。
  - **外部依赖与未含部分：** Reasoner SFT / 理解评测依赖 `alibaba-damo-academy/RynnScale`，Generator SFT 依赖 `NVIDIA/cosmos-framework`；Astribot S1 真机控制驱动及 WAM 三阶段完整微调脚本未随主仓释放。
