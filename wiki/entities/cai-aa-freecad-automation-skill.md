---
type: entity
project_id: cai-aa-freecad-automation-skill
code: "https://github.com/Cai-aa/freecad-automation-skill"
tags:
  - engineering-tools
  - caa-cfd
  - cad
status: complete
updated: 2026-12-22
summary: "Cai-aa 的 FreeCAD 自动化技能用 Python 串联参数化零件建模、重算、几何导出与文档保存，可从原提交核对调用关系。"
original:
  - ../../sources/repos/cai-aa-freecad-automation-skill.md
sources:
  - ../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md
  - ../../sources/repos/cai-aa-freecad-automation-skill.md
---

# FreeCAD Automation Skill（Cai-aa）

## 一句话定义

这套技能指导调用者编写 FreeCAD Python 脚本，从带约束的草图生成零件，分别交付可编辑文档和下游可用的几何文件。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CAD | Computer-Aided Design | 计算机辅助设计 |
| STEP | Standard for the Exchange of Product Model Data | 在设计工具间交换实体几何 |
| STL | Stereolithography | 用三角网格描述表面 |

## 为什么重要

同一块机器人支架可能既要调整孔距，又要交给加工或打印环节。只保存网格会丢失草图与参数关系。把建模、导出和原文档保存分开，才能逐步核对交付物。

## 核心原理

```mermaid
flowchart LR
  D["新建或打开文档"] --> B["Body 中创建草图"]
  B --> P["闭合轮廓与 Pad 拉伸"]
  P --> R["重算文档"]
  R --> F["保存 FCStd 特征树"]
  R --> S["提取 Shape"]
  S --> E["STEP 几何"]
  S --> M["STL 网格"]
```

## 工程实践

1. 记录 FreeCAD 版本和长度单位。该提交按毫米处理输入，`mm()` 只转换数值类型。
2. 检查草图是否仍有自由度。`sk_rectangle` 只添加四角重合约束，后续改尺寸时还需核对边的方向与长度。
3. 重算后检查形状有效性。重新导入 STEP 比较关键尺寸，并检查 `save_document` 的布尔返回值，避免漏存原文档。

## 局限与风险

原仓库已返回 404。[保留的提交](https://github.com/qwer2479/freecad-automation-skill/blob/ca12e96fa07e61082809b5ed3c6565cf2d98e6f3/SKILL.md)能证明该版本包含这些调用，不能证明作者继续维护或授权再分发。文档还列出装配和 TechDraw，本页只分析零件导出，未执行 FreeCAD。

## 源码运行时序图

该仓库是 Agent Skill（`SKILL.md` + `scripts/` 辅助函数库 + `references/` 文档），没有独立的 `main` 或 CLI；运行入口是由智能体按 `SKILL.md` 生成脚本，再用 FreeCAD 执行：`freecadcmd myscript.py`（Windows 为 `FreeCADCmd.exe myscript.py`），或 FreeCAD GUI 宏。下图为 `SKILL.md`「使用流程」对应的脚本内实际调用链（零件建模到 STEP 导出）。

```mermaid
sequenceDiagram
    participant Ag as 智能体 (读 SKILL.md / references)
    participant Sc as 生成的脚本 myscript.py
    participant Cn as scripts/fc_connect.py
    participant Pt as scripts/fc_part.py
    participant Ex as scripts/fc_export.py
    participant FC as FreeCAD (App / PartDesign / Sketcher / Part)

    Ag->>Sc: 按「核心工作流」表选模块，写脚本（sys.path 加入 SKILL_DIR/scripts）
    Sc->>Cn: import fc_connect → _ensure_freecad()（找不到 FreeCAD 则按常见路径注入 sys.path）
    Sc->>Cn: new_document(name)
    Cn->>FC: App.newDocument(name)
    Sc->>Pt: create_body(doc)
    Pt->>FC: doc.addObject("PartDesign::Body") + recompute
    Sc->>Pt: create_sketch(doc, body, plane) + sk_rectangle / sk_circle / 约束
    Pt->>FC: body.newObject("Sketcher::SketchObject")，附着 XY_Plane 等基准面
    Sc->>Pt: pad(doc, body, sketch, length_mm)
    Pt->>FC: body.newObject("PartDesign::Pad")，设 Profile/Length，doc.recompute()
    Sc->>Ex: export_step(obj, path)（或 export_stl / batch_export）
    Ex->>FC: _get_shape(obj) → shape.exportStep(path)
    Sc->>Cn: save_document(doc, path)
    Cn->>FC: doc.saveAs(path) 保存 .FCStd
```

入口和函数均按 [Cai-aa 原提交的源码归档](../../sources/repos/cai-aa-freecad-automation-skill.md)核对。`myscript.py` 是用户编写的调用脚本，仓库内没有同名程序。

## 关联页面

- [CAE / CFD 代理工具项目总览](../overview/cae-cfd-agent-skills-landscape.md)
- [FreeCAD Automation Skill（miaooo0000OOOO）](./miaooo0000oooo-freecad-automation-skill.md)
- [Parametric CAD Workflow · 参数化 CAD 建模流程](../methods/parametric-cad-workflow.md)：对应技能所封装的 FreeCAD 参数化几何建模、装配与 STEP/STL 导出流程。
- [Agent Skill Packaging · 智能体技能封装](../methods/agent-skill-packaging.md)：参考将 CAD 建模步骤指引与工具约束封装为可按需加载智能体技能的组织方式。

## 参考来源

- [公众号文章原始资料归档](../../sources/blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- [GitHub 仓库资料归档](../../sources/repos/cai-aa-freecad-automation-skill.md)
- [原仓库地址（2026-12-22 返回 404）](https://github.com/Cai-aa/freecad-automation-skill)
- [固定版本技能说明](https://github.com/qwer2479/freecad-automation-skill/blob/ca12e96fa07e61082809b5ed3c6565cf2d98e6f3/SKILL.md) · [建模函数](https://github.com/qwer2479/freecad-automation-skill/blob/ca12e96fa07e61082809b5ed3c6565cf2d98e6f3/scripts/fc_part.py) · [导出函数](https://github.com/qwer2479/freecad-automation-skill/blob/ca12e96fa07e61082809b5ed3c6565cf2d98e6f3/scripts/fc_export.py)

## 推荐继续阅读

- [零件建模参考](https://github.com/qwer2479/freecad-automation-skill/blob/ca12e96fa07e61082809b5ed3c6565cf2d98e6f3/references/part-modeling.md) · [文件导出参考](https://github.com/qwer2479/freecad-automation-skill/blob/ca12e96fa07e61082809b5ed3c6565cf2d98e6f3/references/export.md)
