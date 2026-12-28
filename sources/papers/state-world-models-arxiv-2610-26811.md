# State World Models: Execute the Rules, Generate the Pixels

> 来源归档（paper / arXiv 全文核对）

- **标题：** State World Models: Execute the Rules, Generate the Pixels
- **类型：** paper
- **作者：** Chan Yan Ki, Yanran Zhang, Wenzhao Zheng, Xiaofeng Wang, Zheng Zhu, Lei Chen, Jie Zhou, Jiwen Lu
- **arXiv：** [2610.26811](https://arxiv.org/abs/2610.26811)（v1 2026-10-19，本页核对 v2 2026-12-13）
- **原文链接：** https://arxiv.org/html/2610.26811
- **项目页：** https://ivg-yanranzhang.github.io/StateWorldModel/
- **代码仓库：** https://github.com/Zhangyr2022/StateWorldModel（**已开源**，Apache-2.0，含可运行代码）
- **数据集：** [Hugging Face: Louis0411/StateWorldModel](https://huggingface.co/datasets/Louis0411/StateWorldModel) · [ModelScope 镜像](https://modelscope.cn/datasets/Louis0411/StateWorldModel/)
- **机构：** 清华大学（Tsinghua）、极佳视界（GigaAI）
- **入库日期：** 2026-12-28
- **核对范围：** 已通读 arXiv HTML v2 全文（第 1–6 节：Abstract、Introduction、Related Work、Stateful Harness 两阶段机制、WorldState-Bench 50 组反事实双生对与 Change-to-Comply 协议、11 后端对比、WBench 与人工盲评、多轮演示与 Conclusion），并核查项目页与 GitHub README / `agentic_game/evaluation/run_cases.py`。
- **通读：** 已完成
- **二手线索：** [具身智能研究室年末 39 项目盘点](../blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 核心摘录

1. **Stateful Harness**：将世界演化与像素渲染解耦——Stage 0 由编程智能体将世界描述编译为类型化规则程序与初始可编辑 3D 白模场景（clay model）；Stage 1 每轮先执行规则更新语义状态 $z_t$ 与空间状态 $u_t$，经 VisualScript 编译指令及可选空间预览视频送冻结视频模型（MiniMax-H3）渲染，再由 VLM 校验回写合法状态更新。
2. **WorldState-Bench**：50 组反事实双生对（49 隐藏变量、21 场景主题，FLUX.2 首帧 1280×720），共享首帧、动作与规则仅隐藏变量不同；Qwen3.8-27B-VL 判定 `EndFollow`、`CntAbsent`、`Strict`、`PairFollow`、`PairStrict`、`TwinContrast`。
3. **主结果**：Rule-only 探测下 11 个无包装视频后端最高 `PairFollow` 仅 32%（Wan2.2 / MiniMax-H3）；Rule+end 显式给出结局时 MiniMax-H3 `PairFollow` 升至 64%、`PairStrict` 仅 4%；同一冻结 MiniMax-H3 接入 `Stateful Harness` 后达 **92% PairFollow / 90% PairStrict / 96% TwinContrast**。盲评人审胜率 98%（对 MiniMax-H3/Wan2.2 96%，对 AlayaWorld/Echo-WM 100%）。

## 对 wiki 的映射

- [State World Models 论文实体页](../../wiki/entities/paper-state-world-models.md)
- [年末 39 项目技术地图](../../wiki/overview/embodied-ai-year-end-39-projects-technology-map.md)
