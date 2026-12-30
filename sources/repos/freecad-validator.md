# gNucleus-AI/freecad-validator

- **类型：** repo
- **仓库：** <https://github.com/gNucleus-AI/freecad-validator>
- **项目页：** <https://cadbench.ai/>（[站点归档](../sites/cadbench-ai.md)）
- **论文：** <https://arxiv.org/abs/2611.02659>（[论文归档](../papers/parametric_cad_bench_v3_arxiv_2611_02659.md)）
- **任务集：** <https://hub.harborframework.com/datasets/gnucleus-ai/cad-bench/v3>
- **开源状态：** **已开源**（Apache-2.0；无 LLM、无 GPU 确定性验证器）
- **核验提交：** `e4c4212`（default branch: `main`，最新 tag `v0.11.0`；论文固定版本 `v0.6.0` / `2a5d67f`，核验日期 2026-12-31；GitHub 23 stars）
- **对应 Wiki：** [Parametric CAD Bench v3 论文实体](../../wiki/entities/paper-parametric-cad-bench-v3.md)

## 核心入口与模块

| 路径 | 职责 |
|------|------|
| `src/freecad_validator/cli/main.py` | CLI 入口 `freecad-validator`，提供 `validate`、`batch`、`join`、`render`、`fem-score` 五个子命令 |
| `src/freecad_validator/validator.py` | `HeuristicValidator` 联合调度几何打分器与规范一致性打分器，通过 `harmonic`（默认）或 `min` 聚合 |
| `src/freecad_validator/scorers/geometry_v2.py` | `HeuristicGeometryScorerV2`：执行结构检查、OCCT OBB 硬门控（≥10% 归零）、属性保真度（0.50）× 面心 ICP 因子（0.50–1.00） |
| `src/freecad_validator/scorers/spec_consistency_v2.py` | `HeuristicSpecConsistencyScorerV2`：读取可信目录 `param_check.py` 与声明式 `geometry_bindings`，默认失效预算 10 |
| `src/freecad_validator/comparators/occt_bbox.py` | 调用 `cadquery-ocp` 原生 `BRepBndLib.AddOBB` 计算有向包围盒（README 记录圆环体旋转非不变的已知上游 OCCT 缺陷） |
| `src/freecad_validator/fem/` | FreeCAD 1.1.0 + CalculiX FEM 求解结果重放与验证（**超出** Parametric CAD Bench v3 论文范围的新增模块） |

## 工程注意

- 推荐 **FreeCAD 1.1.0** 并锁定具体构建（official dmg/AppImage 携带 OCCT 7.8.1，conda-forge 携带 OCCT 7.9.3），否则体积/面积测量会漂移。
- `param_check.py` 只从可信 spec 目录加载并执行任意 Python，切勿放在候选提交目录或无隔离宿主进程运行。
