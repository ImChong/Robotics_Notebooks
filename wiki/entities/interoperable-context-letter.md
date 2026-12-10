---
type: entity
tags: [agent, agent-infrastructure, context, interoperability, skills]
status: complete
updated: 2026-12-08
summary: "OpenAI、Notion、Microsoft、NVIDIA 列为合作方的联合公开信，倡议用户按需在 AI 智能体之间复用知识库、指令、技能、插件和工作产物，不承诺强制迁移聊天记录或内部记忆。"
sources:
  - ../../sources/sites/interoperable-context-letter.md
original: ../../sources/sites/interoperable-context-letter.md
related:
  - ../methods/agent-skill-packaging.md
  - ../methods/agent-tool-use-interface.md
---

# Interoperable Context · AI 智能体上下文互操作公开信

## 一句话定义

[Interoperable Context](https://interoperable-context.org/letter) 是一封让用户可以**更换智能体而不用重建工作上下文**的行业联合公开信。页面标注 2026 年 12 月 7 日更新，并列出 OpenAI、Notion、Microsoft、NVIDIA 为合作方。

## 英文缩写速查

| 名称 | 英文全称或含义 | 在本文中的角色 |
|---|---|---|
| MCP | Model Context Protocol | 公开信列举的既有互操作基础 |
| AGENTS.md | 面向编码智能体的项目说明文件约定 | 让不同智能体可读取同一份项目指引 |

## 为什么重要

共享上下文把选型与数据分开：更换编码智能体不必重新解释构建和测试流程，企业可让多个工具使用同一套知识库，上一工具留下的报告或日志也可以成为下一工具的输入。对机器人研发，值得先验证跨工具重用的是实验配置说明、评测合同和输出工件，而不是直接移交设备权限。

## 核心原理

- **按用户选择共享。** 通过通用格式和协议向用户选定的智能体提供信息；信中列举共享知识库、插件/技能/指令，以及能被另一工具使用的文档和产物。
- **可移植不等于全部导出。** 私密聊天记录、记忆、个性化与其他内部状态可以留在原平台；专有模型和系统信息也不必公开。
- **沿用已有标准，再补尚缺的部分。** 信中列举 MCP、AGENTS.md、Agent Skills 和 Agent Plugins，表示将采用并扩展已有标准、共同制定尚缺的标准，并邀请其他公司加入工作组。这是方向性承诺，不是已交付的统一协议。

```mermaid
flowchart LR
  A["用户选择要复用的资料"] --> B{"是否可分享且已授权"}
  B -->|是| C["按合适的格式或接口提供资料"]
  B -->|否| D["保留在原智能体或平台"]
  C --> E["由不同智能体读取或生成工作产物"]
  E --> F["核对同一任务下的行为与权限"]
```

上图是根据公开信整理的接入思路，不代表该倡议发布了参考实现。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

从一个无副作用的机器人评测读档任务开始。把仿真器版本、输入输出约定和验收步骤写进项目说明或技能，使用共享目录保存带版本的评测报告。切换智能体后验证它读到同一版本，并检查结果能否被下一工具读取。导出权限、凭据、真机指令与人工确认继续由宿主单独管理；不应随技能或工件自动继承。

## 局限与风险

- 截至核对日，公开信没有给出新协议规范、参考实现、各厂商兼容矩阵或交付时间表；不应解读成已有跨平台一键迁移能力。
- 文件可读不代表不同智能体会一致地触发技能、遵守优先级或处理权限。测试要检查实际行为，而不只检查格式。
- 不将上下文互操作视为聊天记录、隐式记忆或闭源系统状态必须开放的义务。

## 关联页面

- [智能体技能封装](../methods/agent-skill-packaging.md)：把可迁移的任务说明和资源组织为可按需加载的技能。
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)：区别工具互通、参数有效与执行授权。

## 参考来源

- [公开信全文核读记录](../../sources/sites/interoperable-context-letter.md)
- [Interoperable Context 官方公开信](https://interoperable-context.org/letter)

## 推荐继续阅读

- [智能体技能封装](../methods/agent-skill-packaging.md)
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)
