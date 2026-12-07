---
type: entity
tags: [software, gear, cycloidal, planetary, cad, open-source, python, actuator]
status: complete
updated: 2026-12-07
related:
  - ./ironless-qdd-actuator.md
  - ./cycloidal-quasi-direct-drive-actuator.md
  - ./internal-cycloidal-actuator.md
  - ./cadenkraft-ironless-axial-flux-motor.md
  - ../comparisons/open-source-qdd-actuator-projects.md
  - ../queries/actuator-drive-chain-selection-loop.md
  - ../../roadmap/depth-torque-motor-design.md
sources:
  - ../../sources/repos/pygeartrain.md
  - ../../sources/blogs/cadenkraft_ironless_cycloidal_planetary_actuator.md
summary: "CKraft11/pygeartrain：Python 齿轮系库（MIT）；行星/摆线等传动比符号计算、运动学可视化与齿廓 CAD 导出；Ironless QDD 用其生成可打印摆线—行星齿形。"
original:
  - ../../sources/repos/pygeartrain.md
---

# pygeartrain（摆线/行星齿廓与传动比工具）

## 一句话定义

**pygeartrain**（[CKraft11/pygeartrain](https://github.com/CKraft11/pygeartrain)）是面向 **齿轮系运动学与齿廓导出** 的 Python 库：符号算传动比、Matplotlib 动画可视化，并把摆线/行星等轮廓坐标导出到 CAD（如 SolidWorks）；[Ironless QDD](./ironless-qdd-actuator.md) 用其生成 **可 3D 打印的摆线—行星** 齿形。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| CAD | Computer-Aided Design | 计算机辅助设计；本库导出轮廓坐标供导入 |
| QDD | Quasi-Direct Drive | 准直驱；常与低减速比行星/摆线组合 |
| WIP | Work In Progress | 进行中；渐开线等齿廓仍标未完成 |
| API | Application Programming Interface | 库的调用接口（如 `Planetary(...)`） |
| MIT | MIT License | 开源许可类型 |

## 为什么重要

- FDM 打印渐开线齿易出现喷嘴圆角与齿根剪切；**摆线叶瓣轮廓**更贴合挤出工艺，且可做成近零背隙接触叙事——Ironless 博文正是因此改用本库导出的齿形。
- 把「奇奇怪怪的复合行星 / 摆线」从纯数学可视化推进到 **可赋尺寸、可进 SolidWorks** 的工程文件（作者相对上游 pygeartrain 概念的主要贡献叙事）。
- 与 [Jeong 双摆线 QDD](./cycloidal-quasi-direct-drive-actuator.md)、[Internal Cycloidal](./internal-cycloidal-actuator.md) 对照时，可作为「自己生成齿廓」的工具侧入口，而不是只抄现成 STEP。

## 核心信息

| 项 | 内容 |
|----|------|
| 语言 | Python |
| 许可 | **MIT** |
| 环境 | Conda `environment.yml` → `conda activate pygeartrain` |
| 传动类型 | 标准行星、复合行星（Wolfram 等）、摆线、复合摆线、Nabtesco 风格、角接触等 |
| 导出 | 齿廓坐标 → CAD；行星有 `generate_planetary_cad.py` |
| Ironless 用法 | 约 **7:1** 摆线齿形行星；支持螺旋 / 双螺旋摆线齿 |

## 核心原理

```mermaid
flowchart LR
  kin["定义运动学\n输入/输出/固定件"]
  ratio["符号传动比"]
  profile["生成齿廓\n摆线/行星等"]
  viz["Matplotlib\n动画"]
  cad["坐标导出\nSolidWorks"]
  kin --> ratio
  kin --> profile --> viz
  profile --> cad
```

- **输入：** 齿轮系拓扑（如太阳 `s`、行星架 `c`、齿圈 `r`）与几何尺寸。
- **输出：** 传动比公式、可视化、以及可导入 CAD 的轮廓点列。
- **与 Ironless 的衔接：** 导出摆线叶瓣 → 赋壁厚/螺旋 → 打印 → 装入执行器中心减速模块。

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as 设计者
  participant S as generate_planetary_cad.py
  participant G as 行星组与齿形
  participant C as 曲线导出
  U->>S: 设定几何与传动参数
  S->>G: 构造行星级并取得齿廓
  S->>C: 变换到各轴向截面
  C->>U: 写出供 CAD 使用的曲线文件
```

图覆盖行星齿轮 CAD 曲线导出。以选定模数和齿数组合解释输出。

> 核对依据（2026-12-07）：[`CKraft11/pygeartrain@46077ceb`](https://github.com/CKraft11/pygeartrain/tree/46077ceba5885734f30e85e366a5cbd7ef6ce5ef) 的 [`generate_planetary_cad.py`](https://github.com/CKraft11/pygeartrain/blob/46077ceba5885734f30e85e366a5cbd7ef6ce5ef/generate_planetary_cad.py)、[`pygeartrain/planetary.py`](https://github.com/CKraft11/pygeartrain/blob/46077ceba5885734f30e85e366a5cbd7ef6ce5ef/pygeartrain/planetary.py)。

## 工程实践

| 步骤 | 做法 |
|------|------|
| 安装 | `git clone` → `conda env create -f environment.yml` → `conda activate pygeartrain` |
| 算比 | `from pygeartrain.planetary import Planetary`；定义输入/输出/固定件 |
| 出图 | README 示例 GIF/PNG；先确认运动学无干涉再导出 |
| 进 CAD | 跑行星导出脚本，按作者博文指南转 SolidWorks 实体 |
| 关节落地 | 对照 [Ironless QDD](./ironless-qdd-actuator.md) 打印件与锂基脂装配 |

## 局限与风险

- **不是完整执行器仓**：不含电机 FEMM、绕线、驱动配置；那些在 Ironless-QDD。
- 渐开线等能力标 **WIP**；复合/冷门拓扑需自行验强度与可打印性。
- 导出轮廓 ≠ 已做接触疲劳/磨损验证；塑料摆线在高冲击腿足上需额外评估。

## 关联页面

- [Ironless QDD Actuator](./ironless-qdd-actuator.md)
- [Cycloidal Quasi-Direct Drive Actuator](./cycloidal-quasi-direct-drive-actuator.md)
- [Internal Cycloidal Actuator](./internal-cycloidal-actuator.md)
- [开源 QDD 执行器项目对比](../comparisons/open-source-qdd-actuator-projects.md)
- [执行器驱动链选型闭环](../queries/actuator-drive-chain-selection-loop.md)
- [Parametric CAD Workflow · 参数化 CAD 建模流程](../methods/parametric-cad-workflow.md)：pygeartrain 负责计算摆线与行星齿廓坐标并导出至 SolidWorks 等 CAD 工具，属于参数化 CAD 建模流程的上游几何生成环节。
- [Engineering Simulation and Verification Workflow · 工程仿真建模与验证流程](../methods/engineering-simulation-workflow.md)：导出的参数化齿轮轮廓与传动比方案需在后续工程仿真建模与验证流程中校核接触、强度与运动学表现。

## 参考来源

- [sources/repos/pygeartrain.md](../../sources/repos/pygeartrain.md)
- [sources/blogs/cadenkraft_ironless_cycloidal_planetary_actuator.md](../../sources/blogs/cadenkraft_ironless_cycloidal_planetary_actuator.md)

## 推荐继续阅读

- 仓库：<https://github.com/CKraft11/pygeartrain>
- Ironless 项目长文（齿廓动机）：<https://cadenkraft.com/ironless-cycloidal-planetary-actuator/>
