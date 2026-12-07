# HomeWorld（Kairos-HomeWorld 官方仓库）

> 来源归档

- **标题：** HomeWorld — Whole-Home Indoor Scene Generation
- **类型：** repo
- **组织：** Kairos-HomeWorld
- **代码：** <https://github.com/Kairos-HomeWorld/HomeWorld>
- **论文：** <https://arxiv.org/abs/2606.06390>
- **项目页：** <https://kairos-homeworld.github.io/>
- **入库日期：** 2026-06-05（2026-12-07 核对 `@8e5ca62` 开源版本）
- **核对范围：** 通读 `Kairos-HomeWorld/HomeWorld@8e5ca62` 的 `README.md`、`floorplan/inference_qwen3.sh`、`scripts/create_top_view_generation.sh`、`furniture/revise_layout/README.md`、`furniture/room_furnish/README.md`、`object/extract_surface_info.py` 与 `utils/convert_glb_to_usd.py`。
- **通读：** 已完成
- **一句话说明：** HomeWorld（ECCV 2026）官方代码与资产入口：含四阶段场景生成脚本、LLaMA-Factory K-D tree 平面图推理包装、Blender 4.5 渲染/USD 导出工具，以及 Hugging Face 上的 FloorPlan 模型/数据与 184 个 `.glb` 家具资产；5K 全屋 3D 数据集暂未在 README 给出下载链接。
- **沉淀到 wiki：** [HomeWorld（全屋 sim-ready 场景生成）](../../wiki/entities/paper-homeworld-whole-home-scene-generation.md)

---

## 仓库状态（`@8e5ca62`，2026-12-07 核对）

| 项 | 状态 |
|----|------|
| Technical Report | 已发布（arXiv:2606.06390；ECCV 2026, pp. 40–58） |
| 代码 | 已开源（`floorplan/`、`dataset_floorplan_utils/`、`furniture/`、`object/`、`scripts/`、`utils/`） |
| FloorPlan 模型与数据集 | 已开源（`Wenbo-huggingface/HomeWorld-FloorPlan-Gen`、`Wenbo-huggingface/HomeWorld-Floorplan`） |
| 家具 GLB 资产库 | 已开源（`Wenbo-huggingface/HouseHold-Assets`，184 个 `.glb`，CC-BY-NC-SA-4.0） |
| 5K 全屋 furnished 3D 数据集 | README 暂未附下载链接 |
| 具身交互 demo 视频 | 项目页可播放 / 下载 |

## 与本仓库知识的关系

| 主题 | 关系 |
|------|------|
| [Video-as-Simulation](../../wiki/concepts/video-as-simulation.md) | 互补：**静态 sim-ready 3D 家居** vs 像素级视频 WM |
| [Manipulation](../../wiki/tasks/manipulation.md) | **>15 manipulable objects/scene** 的操作仿真数据上游 |
| [VLN](../../wiki/tasks/vision-language-navigation.md) | **中文住宅全屋** 布局对室内导航/任务 benchmark 的数据本地化 |
| [PhysX-Omni](../../wiki/entities/physx-omni.md) | 物体级 sim-ready 生成；HomeWorld 提供 **场景级** 实例化 |

## 对 wiki 的映射

- 主实体页：**`wiki/entities/paper-homeworld-whole-home-scene-generation.md`**
- 论文摘录：**`sources/papers/homeworld_arxiv_2606_06390.md`**
- 项目页：**`sources/sites/kairos-homeworld-github-io.md`**
