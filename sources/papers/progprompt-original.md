# ProgPrompt: Generating Situated Robot Task Plans using Large Language Models

- **对应节点：** [详情页](../../wiki/entities/paper-agentic-2209-11302.md)

## 原文复核（2026-12-07）

- **通读：** 已完成
- **原文版本：** [arXiv:2209.11302v1 PDF](https://arxiv.org/pdf/2209.11302v1)（8 页）
- **方法、实验和局限：** §III–V：提示给出环境对象、可用动作及带注释和断言的例程；执行器用当前状态检查断言并进入预写恢复分支，并不保证计划可行。表 I 在 VirtualHome 中的 Codex 行 SR 为 0.40、Exec 0.90、GCR 0.72；三者分别是完整成功、可执行性和目标条件完成，不能互换。实体机械臂单独评测受限于检测、抓取、运动规划和支持的动作原语。
- **复核边界：** 仅核对论文报告与附录，不代表重跑了实验。
