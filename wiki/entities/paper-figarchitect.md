---
type: entity
project_id: figarchitect
arxiv: "2612.16979"
project: https://sgysy.github.io/figarchitect/
code: https://github.com/SGYSY/FigArchitect
repository_owner: SGYSY
tags: [paper, repo, scientific-figures, llm-agents, visualization, svg, research-methodology, shanghai-ai-lab, hkust, shanghai-innovation-institute, ustc, hkust-gz, whu]
status: complete
updated: 2026-12-28
summary: "FigArchitect 让固定参数多模态模型在持久原生 SVG 场景内按契约选择绘图、程序图表、局部资产工具，并通过渲染诊断局部修复；两基准作者报告优于直接 SVG，API 成本低于 Codex–Astra。"
original:
  - ../../sources/papers/figarchitect_arxiv_2612_16979.md
sources:
  - ../../sources/papers/figarchitect_arxiv_2612_16979.md
  - ../../sources/sites/figarchitect.md
  - ../../sources/repos/sgysy-figarchitect.md
related:
  - ../concepts/ai-auto-research.md
  - ./paper-rethinking-ai-scientific-figures.md
  - ./drawio-scientific-illustrator.md
  - ../methods/agent-planning-feedback.md
  - ../methods/agent-tool-use-interface.md
---

# FigArchitect：原生可编辑科研图的多模态工具策略

## 一句话定义

把科研文本变成可编辑 SVG 的闭环 Agent，不是先生成整张图片再矢量化，而是规划科学关系、构造持久对象、看渲染结果并针对错误局部更新。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| SVG | Scalable Vector Graphics | 可缩放矢量图 |
| MLLM | Multimodal Large Language Model | 多模态大语言模型 |
| API | Application Programming Interface | 模型调用接口 |
| CLI | Command Line Interface | 命令行入口 |
| CI | Confidence Interval | 任务 bootstrap 区间 |

## 核心信息

| 项 | 内容 |
|---|---|
| 作者 | Siyu Yan、Yifan Chang 等 |
| 机构 | 上海人工智能实验室、香港科技大学、上海创智学院、中国科学技术大学、香港科技大学广州校区、武汉大学 |
| 原文 | arXiv:2612.16979v1，2026-12-10，36页 |
| 开放状态 | 生成源码、示例、测试公开；未见许可声明、完整基准记录或模型权重 |

## 为什么重要

机器人训练框图和部署管线中，一个箭头方向、坐标轴单位或控制周期错误足以误导读者。持久对象与稳定 ID 使修改局部关系不必重新生成整图，也便于人工核对。与一次性 SVG 生成的区别在于可执行工具环境与迭代反馈，而非新训练大模型。与先栅格化后重建不同，科学文字和连接保存原生含义；局部图标仍是可替换的图像层。

## 核心原理

契约记录区域、组件、关系与视觉槽位；场景存储文字、几何、样式和连接端点；资产绑定与候选证据分别管理。固定参数策略看当前阶段、持久状态及工具历史决定下一步。论文 S6 建议2–7区域，每区1–6组件，并按视觉阅读功能分流：
- 原生对象适合标签、公式、矩阵、拓扑、箭头及形状；Python chart 针对明确数据生成可编辑坐标轴与标记。
- 局部图标（最多两种不同资产）保留独立图像层；image2_icon 是历史字段名，实验实际采用 Qwen-Image-2.1。
- 每次有效写入产生新 revision；确定性检查和相同底模独立 critic 评审可见结果，区分场景错误与契约错误，分别变更对象/组件或重建目标区域。最多两次成功模型修复、三轮 critic，第二次须有进展或未解决缺陷。优先恢复分数最高的可导出候选，保持契约、SVG、预览、资产和审阅版本一致。

```mermaid
flowchart TD
    A["科研文本与绘图要求"] --> B["层级契约：区域、组件、关系、槽位"]
    B --> C["多模态策略选择工具"]
    C --> D["原生文字、几何与连线"]
    C --> E["Python 数据图表"]
    C --> F["可选局部图标"]
    D --> G["持久场景与资产绑定"]
    E --> G
    F --> G
    G --> H["SVG 渲染与硬检查"]
    H --> I["独立视觉 critic 与局部证据"]
    I -->|"局部修复"| C
    I -->|"选择最佳可导出版本"| J["原生 SVG 与 PNG"]
```

## 源码运行时序图

依据已核对的固定 commit 9e377f7 中 CLI、worker、v10 源码：

```mermaid
sequenceDiagram
    participant U as figarchitect CLI
    participant G as local_gateway
    participant W as entrypoint run_workflow
    participant P as v10 harness
    participant R as scene renderer
    participant M as Controller API
    U->>G: Validate prompt, configure provider routes
    U->>W: Launch isolated worker
    W->>P: Select workflow and policy
    P->>M: Contract and construction tool decisions
    M-->>P: Tool calls
    P->>P: Validate contract and scene slot bindings
    P->>R: Commit scene and render SVG PNG
    R-->>P: Preview and diagnostics
    P->>M: Source critic with matched candidate evidence
    M-->>P: Score and localized issues
    opt Bounded repair
        P->>M: Request targeted mutation
        P->>R: Commit and review new version
    end
    P->>P: Select best exportable candidate
    P-->>U: Result JSON and final SVG PNG
```

## 工程实践

本地 Python 3.11+、Node.js 22+，在线生成通过兼容 API，不要求本机 GPU。CLI full 要求 controller 与 image endpoint；仅有 controller 可用 native_build_only。输出 final.svg/final.png、figure_contract.json/scene.json、v10_result.json/run_outcome_v10.json、单独的 gateway 用量记录。公开成功与 strict_quality_accepted 必须分开检查。

chart_tool.create_chart 核对原文精确引用、数值 token、组件边界；实际返回原生图元，需后续写入场景。官方 check 与 smoke 通过（0次模型调用，生成640×180 SVG/PNG），原仓 pytest 49/49 通过；4个 CPU 合成断言通过（有效折线19对象、错误引用/数字/边界拒绝）；未进行付费 API 或完整论文复现。详见[源码归档](../../sources/repos/sgysy-figarchitect.md)。

## 评测与结果

| 方法 | CraftBench Overall | FigureBench Overall |
|---|---:|---:|
| Qwen Direct SVG | 6.415 | 7.419 |
| GPT-6 Astra Direct | 6.810 | 8.007 |
| Codex–Astra | 6.758 | 7.960 |
| FigArchitect–Qwen | 7.168 | 8.468 |

## 与其他工作对比

59+300任务，Gemini 3.8 Flash 外部评分，FigArchitect 相比 Qwen Direct 提升11.7%/14.1%，相比 Codex–Astra 提升6.1%/6.4%。共享120项（20+100）中 Qwen full 对 direct 7.314/8.550 vs 6.582/7.526；DeepSeek 7.091/8.466 vs 6.818/8.078。三项消融表明层级契约、异构工具、详细反馈均有作用；同控制器的 AutoFigure-Edit 5.464/7.727，FigTree 仅一轮受限预算比较，不能声称完整配置落后。

共享120项中，出版形式或可读性≥2级的并集由70降至20，分别从67→19和8→2（可能重叠）。三位博士各120项完整匿名排序，平均名次1.875（95% CI 1.767–1.989），Top2 277/360，对Codex多数偏好98/120任务，Kendall W 0.595。不是独立科学事实正确率。

全评测可用交付记录估算 $0.1215/图 vs Codex $1.8522（约93%下降），不含外部评分；直接 Qwen SVG $0.0060 更便宜。共同223任务若计全部记录尝试为 $0.2126 vs $1.9551。平均16.26次调用、573.17k输入含缓存、177.62k输出；低成本不等于低token/低时延。

## 结论

在科研解释图任务上，显式场景状态与受约束修订能弥补便宜模型单次生成的不足。
- 优先为机器人控制、训练与数据流程图建立科学关系和单位清单。
- 量化曲线使用真实数据与原生标记，禁止根据美观补造数值。
- 检查 SVG 与 PNG 同版本，并人工确认每条重要连接和控制方向。
- 将总体模型分数、出版形式、可读性及真实计费分别验收。

## 局限与风险

公开代码没有明确许可证，不能假定 MIT/Apache；项目页未见公开模型权重/API正式服务或完整359项重评归档。原生图元可编辑不意味着所有像素可编辑；局部图标、复杂公式和密集矩阵依然可能有问题。数值存在性校验不是语义或单位验证；外部评审基于有限模型及人工样本，结果为作者报告，未独立复现。

## 关联页面

- [Agent 规划与反馈](../methods/agent-planning-feedback.md)：把渲染结果和局部缺陷变成下一步行动的反馈。
- [Agent 工具接口](../methods/agent-tool-use-interface.md)：稳定 ID、参数约束与执行结果构成可检查的工具契约。

- [AI Auto-Research](../concepts/ai-auto-research.md)：S4 图表生产阶段。
- [科研框架图评价](./paper-rethinking-ai-scientific-figures.md)：人主导的语义保真与审阅。
- [Draw.io Scientific Illustrator](./drawio-scientific-illustrator.md)：可视画布编辑与原生图形接口。

## 参考来源

- [论文与补充材料精读](../../sources/papers/figarchitect_arxiv_2612_16979.md)
- [官方项目页归档](../../sources/sites/figarchitect.md)
- [固定源码及实际接口](../../sources/repos/sgysy-figarchitect.md)

## 推荐继续阅读

- [论文 PDF](https://arxiv.org/pdf/2612.16979v1)
- [官方代码](https://github.com/SGYSY/FigArchitect)
