# Abaqus Agent Skills（1348109517/abaqus-agent-skills）｜固定一手资料核对

- **类型：** repos
- **一手原文：** <https://github.com/1348109517/abaqus-agent-skills/blob/a8295b90acfe71ad0c088898fbc2da878b46303a/README.md>
- **核对范围：** 固定 README 的 quickstart、五个合成场景、证据交接、技能目录及独立性声明。
- **核对日期：** 2026-12-12
- **通读：** 已完成

## 核对要点

示例静态合同审计的故意错误场景仍可能成功产出报告并退出 0；例如 mapped-load-gap 检查映射载荷遗漏，实际判定应读报告里的 findings。

## 工程应用与适用边界

使用静态合同检查后，再由独立求解记录、网格与收敛结果确认真实分析；进程状态和审计结果分开。

项目不包含 Abaqus 求解器或 ODB 验证；合成 demo 不证明仿真已经执行或结果可信。
