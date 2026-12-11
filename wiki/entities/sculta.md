---
type: entity
tags: [repo, tooling, cad, mesh, mcp]
status: complete
updated: 2026-12-12
project_id: sculta
code: https://github.com/wrong-nebula/sculta
repository_owner: wrong-nebula
summary: "Sculta 是用 Rust 实现的无界面多面体建模引擎，通过脚本或 MCP 生成、检查和导出机械几何，可用于机器人仿真资产原型。"
sources:
  - ../../sources/repos/sculta.md
original:
  - ../../sources/repos/sculta.md
related:
  - ../concepts/text-to-cad.md
  - ../methods/coding-agent-verification-loops.md
  - ../methods/robot-software-integration.md
---

# Sculta: Headless Procedural 3D Modeling for AI Agents · 面向智能体的无界面程序化三维建模

## 一句话定义

Sculta 把声明式建模脚本变成可检查的零件网格。智能体可以通过命令行或 MCP 修改几何、查询尺寸与间隙，再导出模型；负责写脚本的是智能体，不是几何内核。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| B-rep | Boundary Representation | 用面、边和顶点表示实体边界 |
| CSG | Constructive Solid Geometry | 通过并、差、交组合实体 |
| MCP | Model Context Protocol | 智能体调用建模、检查、事务和导出工具的接口 |
| CLI | Command-Line Interface | 在终端或自动化流水线中调用引擎 |
| WASM | WebAssembly | 可在浏览器或 JavaScript 运行时使用的构建目标 |
| IoU | Intersection over Union | 此处为生成物体与参考物体的体积交并比 |

## 为什么重要

给仿真工位做一个传感器安装板，最初需要的是可复查的孔位、厚度和间隙，不一定需要完整的桌面建模软件。把建模步骤保留为脚本，再对导出结果量尺寸，比只看一张渲染图更容易判断改动是否有效。

## 核心原理

- **声明式建模。** Sculta-Pipe 以管线组合基本体、布尔运算和倒角等操作；语义选择器可按顶面或边缘语义选取几何，而不是把顶点序号写死在脚本中。
- **几何检查与回滚。** 场景对一次脚本求值建立快照；严格模式检查网格是否封闭、是否存在非流形边等。脚本失败时恢复先前几何与单位。MCP 的批量输出发生在求值成功之后；导出失败不能据此推断场景已回滚。
- **建模与交换格式分层。** 核心是多面体网格内核。STEP 可在适用几何上重建解析面；变形或导入的网格可能导出为平面面片。GLB 用于网格交换，PNG 和 SVG 用于预览或尺寸图，不等于带装配、公差与特征历史的完整 CAD 模型。

```mermaid
flowchart LR
  A["输入建模脚本与单位"] --> B["构造与编辑零件"]
  B --> C{"严格几何检查"}
  C -->|通过| D["保留场景并回传几何检查信息"]
  C -->|失败| E["恢复求值前的场景"]
  E --> A
  D --> F["导出模型或生成预览"]
```

## 源码运行时序图

按照固定提交的 [原生 MCP 入口](https://github.com/wrong-nebula/sculta/blob/739a894047181249f900253cc953dec98a517fd4/crates/sculta-mcp/src/main.rs) 与 [语言求值入口](https://github.com/wrong-nebula/sculta/blob/739a894047181249f900253cc953dec98a517fd4/crates/sculta-lang/src/lib.rs) 描述，限定于原生 MCP 的 Sculta-Pipe 求值路径。

```mermaid
sequenceDiagram
  participant A as 智能体 MCP 客户端
  participant M as sculta-mcp
  participant L as sculta-lang
  participant S as Scene 与 PolyMesh
  A->>M: tools/call 请求 eval
  M->>M: handle_tool_call_result 校验输出路径并设置严格模式
  M->>L: eval_script 调用 eval_script_typed
  L->>S: with_transaction 内执行 eval_pipe_typed
  alt 脚本执行失败
    S-->>L: 恢复先前场景并返回错误
    L-->>M: 返回求值错误
    M-->>A: 返回工具错误
  else 脚本执行成功
    S-->>L: 提交场景并返回 Observation
    L-->>M: 返回场景变化
    M->>S: scene.lint 检查，按需 export_single_path
    M-->>A: 返回观察结果与输出状态
  end
```

## 工程实践

1. 先用一个箱体或安装板验证尺寸、坐标轴与网格封闭性，再把复杂零件接入流水线。脚本建议显式声明毫米或米，不依赖下游自动猜测。
2. 内部为 Z-up；GLB 导出转换为 Y-up 并缩放到米；STL、OBJ 不携带单位。导入仿真后，用已知尺寸和姿态复核比例及坐标轴。
3. 将视觉网格、碰撞几何、质量、惯量与关节定义分别验收。封闭网格不是仿真接触稳定性的证明，更不是可制造性的验收结论。

## 局限与风险

- 作者 README 的 67 组配对试验中，Sculta / headless Blender 的 Pass@1 为 67.2% / 55.2%，Pass@3 为 95.5% / 79.1%。比较的是各自接口下的指定零件任务，不是整套 Blender 的性能测试，也不代表任何任务或模型都能获得相同提升。
- GLB 导入再导出并不无损：纹理、原 UV 与骨骼动画等不会原样保留。项目的原生基本建模流程不需要 Blender，但 `.blend` 导出仍依赖本地 Blender，且不支持直接读入已有 `.blend`。
- 固定提交的 Cargo workspace 声明 GPL-3.0-or-later。项目描述中的包体大小随构建目标不同；本次未编译、运行或重做其基准。

## 关联页面

- [文字生成 CAD](../concepts/text-to-cad.md)：对比可执行几何脚本、网格预览与专业 CAD 工作流。
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)：把几何和尺寸检查作为证据，而不是依靠智能体自评。
- [机器人软件系统集成](../methods/robot-software-integration.md)：明确坐标、单位与各个环节的验收责任。

## 参考来源

- [Sculta 官方文档与源码核对记录](../../sources/repos/sculta.md)

## 推荐继续阅读

- [语言、单位与格式](https://github.com/wrong-nebula/sculta/blob/739a894047181249f900253cc953dec98a517fd4/docs/reference/language-and-formats.md)
- [内核与接口架构](https://github.com/wrong-nebula/sculta/blob/739a894047181249f900253cc953dec98a517fd4/docs/explanation/architecture.md)
