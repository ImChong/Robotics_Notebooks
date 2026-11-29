# Sand3D Nature 官方数据卡归档

- **类型：** dataset / text-to-3d / procedural geometry
- **发布方：** Sandflow
- **链接：** https://huggingface.co/datasets/Sandflow/sand3d-nature
- **核对版本：** [740f8e5971174df9652935adca632b113180302e](https://huggingface.co/datasets/Sandflow/sand3d-nature/tree/740f8e5971174df9652935adca632b113180302e)，2026-11-24
- **核对范围：** 通读该数据卡的规模、字段、读取和重建示例、划分、生成口径、限制及许可；对照公开集合、Hub 元数据与 Dataset Viewer 分片行数。不宣称完整下载或逐行审核全部资产。
- **通读：** 已完成
- **集合：** https://huggingface.co/collections/Sandflow/sand3d
- **源码：** [Sand3D Python 库](../repos/sandflow-sand3d.md)

| 维度 | 核对结果 |
|------|----------|
| 规模 | 10,057 件；train 9,533、validation 524；21 个 domain、200 个 family、5,095 个 subject（数据卡口径）。同 subject 的不同 prompt / style 变体不会跨两个 split。 |
| 模态 | 实体级 Parquet，含 `prompt`、`program`／`entry`、`render`、`usda_path`、三角面数与校验值；USDA 为三角化静态网格。 |
| 指标 | `semantic_score` 是自动视觉审阅的提示词一致性评分，不是几何重建 F-score；`f_score` 为空，`n_joints` 为 0。 |
| 许可证 | Nature 的程序、渲染图和 USD 文件为 CC BY 4.0，署名 Sandflow；从文本提示起步，数据卡说明 `source_license` 与 `attribution` 为空。不应用这个口径覆盖首发五个重建子集。 |
| 适配就绪度 | 公共数据和文件无需账号可浏览；程序须先审阅再于受控环境执行，重建示例用 Sand3D 1.7.0，少数脚本需要 SciPy。不会给出关节、rig、碰撞或完整物性，不是机器人接触仿真验证集。 |

- 对 Wiki 的映射：[Sand3D 主节点](../../wiki/entities/sand3d.md)
