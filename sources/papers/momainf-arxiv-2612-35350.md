# Project MoMaInf: Towards Scaling and Standardizing Sandbox Infrastructure for Embodied Agents

- **资料类型：** 技术报告 / arXiv 预印本
- **原文：** https://arxiv.org/abs/2612.35350v1 · https://arxiv.org/html/2612.35350v1
- **项目：** https://acondaway.github.io/momainf-homepage/
- **机构：** MoMaInf Team，核心为 Sharpa Robotics 与上海交通大学，附录致谢列 19 个机构；负责人 Congsheng Xu
- **核对日期：** 2026-12-23（北京时间）
- **核对范围：** 下载 arXiv v1 HTML（670488 bytes），逐节通读正文 §1–6、图表说明、附录 A–D（资产、规范文件例子、跨本体和评测）及致谢机构分工。未运行仿真。
- **通读：** 已完成
- **代码：** 公开项目主页列命令及接口契约，实际开放实现未核实。
- **对应节点：** [MoMaInf](../../wiki/entities/paper-momainf.md)

## 摘录与映射

- §1 统一场景和规范，附录 B 给出九种规范示例，D01 的 74 维含移动底座，Kitchen10 仅 66 维。映射 wiki 核心机制。
- §3 沙箱验证 episode 和 observation 归属，只允许可信评分；固定响应策略单 4090D 64 世界总吞吐 10.16 倍，但不是每世界推理速度。同步仿真可暂停，异步设计则继续。映射 wiki 评测及工程实践。
- §4 规则修订的外循环属于提议；附录 D 给出 11 个微调策略、真实初态分离、物理判据与 Qwen3.8-27B 的固定任务训练实验。配套 DexWLA 报告额外比较，二者不是同一表。映射 wiki 结论和局限。
