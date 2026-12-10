---
type: entity
project_id: fotor-agent
project: https://www.fotor.com.cn/agent/
status: complete
updated: 2026-12-09
tags: [llm-agents, video, motion-graphics]
sources:
  - ../../sources/sites/fotor-agent.md
original: ../../sources/sites/fotor-agent.md
related:
  - ./hyperframes.md
  - ../methods/video-generation-workflow.md
  - ../methods/agent-tool-use-interface.md
summary: "Fotor Agent 将自然语言和素材转为可编辑的多轨视频工程；其中动态图形通过代码生成与渲染，编排服务与渲染器源码未核实公开。"
---

# Fotor Agent：代码生动态图形与多轨视频工程 / Code-to-Video Motion Graphics and Multi-Track Editing

## 一句话定义

成都恒图科技的 Fotor Agent 是在线创作产品：输入创意和素材，可以生成可继续编辑的视频草稿；其中动态图形可由程序生成和渲染。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MG | Motion Graphics | 文字、图标、图表等图形元素随时间变化 |
| AI | Artificial Intelligence | 用于解释需求、起草脚本和编排创作 |
| SDK | Software Development Kit | Fotor 的公开接口工具包，不是产品渲染器源码 |

## 为什么重要

数据图、字幕和标注除了看起来对，还要能准确修改。保留视频工程里的文字、图层和时间线后，改一个数值或替换一段旁白，不必把整段素材当作一块像素视频重新生成。对工程演示，这比一键直出更实用。

## 核心原理

- **编排：** 厂商说明由 Agent 将创作需求拆成脚本、分镜和素材任务；产品可将片段、配音、音乐、字幕与 MG 放进多轨时间线。
- **渲染：** MG 工具将提示转换成代码，再渲染成动画，主要用于文字、形状、图标和图表等结构化内容。组合叙事视频也可有上传或另行生成的像素素材。
- **编辑：** 官方帮助文档说明保留可编辑草稿，可调整文字、素材、音频以及片段次序。工程能在产品中编辑，不等于可导出可执行源码或迁移至任意第三方编辑器。

## 流程总览

按公开产品文档整理的工作流，不代表内部调用时序。

```mermaid
flowchart LR
    A["创意与已有素材"] --> B["脚本与分镜"]
    B --> C["提示转代码并渲染 MG"]
    B --> D["准备视频、音频与字幕素材"]
    C --> E["组装多轨草稿"]
    D --> E
    E --> F["对话、画布或时间线修改"]
    F --> E
    F --> G["导出视频"]
```

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

用同一张机器人控制数据图做小样：先核对坐标单位、标签、数值和物理意义，再改其中一个数据点及字幕位置，检查变化有没有影响其他镜头。原生 4K 属厂商针对 MG 的规格表述；验收时单独检查导出分辨率和素材原始质量。本页未上传素材或运行生成。

## 局限与风险

未核实自研编排后端和 MG 渲染器的公开源码，因此不绘制源码时序图。公开 SDK、插件只是产品接入资料，不能据此断言产品渲染栈。NUS Show Lab 的同名研究与 Fotor 独立；不将其论文、实验和开源代码归给 Fotor。

## 关联页面

- [HyperFrames](./hyperframes.md)：可自行检查 HTML 视频渲染路径的开源工具，适合对照托管产品的可移植性。

- [视频生成与编辑流程](../methods/video-generation-workflow.md)：区分可编辑 MG 图层与直接合成的视频素材，分别验收。
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)：区分公开 SDK 等对外接口和平台内部编排。

## 参考来源

- [Fotor Agent 一手资料归档](../../sources/sites/fotor-agent.md)

## 推荐继续阅读

- [Show Lab 的 Code2Video 项目](https://showlab.github.io/Code2Video/) · [独立论文](https://arxiv.org/abs/2510.01174) · [代码](https://github.com/showlab/Code2Video)
