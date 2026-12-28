# LabAtlas 官方数据集

- **地址：** https://huggingface.co/datasets/CSU-JPG/LabAtlas
- **论文：** https://arxiv.org/abs/2612.35038
- **代码：** https://github.com/CSU-JPG/LabAtlas
- **核对范围：** 2026-12-28 核查公开数据卡的条目、schema、下载及许可说明；未下载全部GB级数据，未独立复放。
- **许可：** Apache-2.0（LabAtlas 自有资料），第三方机器人模型/资产引用各自许可证。
- **数据结构：** 当前卡片共约5.4GB，`scenes/`（45 frozen scenes、1.5GB）、`solutions/`（45 expert actions、69MB）、`instruments/`（135、224MB）、`labs/`（50、762MB）、`runs/`（405、3GB）。仅场景和专家约1.6GB。当前405=45×9，增加 Opus 5.6；不改变 arXiv v1 8 agent、360试验的结果。日期快照可能随数据更新变化。
- **格式：** 初始场景 USD/JSON、相机配置/引用材质/许可证；专家 `actions.npz` 含 task_id、physics_hz、joint_names、positions_rad[T,J]、is_position[T]；运行记录 result.json、control.jsonl、trajectory.npz（episode、sim time、joint positions/velocities、TCP position/quaternion、gripper openings、logging/physics Hz）。
- **关联：** [论文](../papers/labatlas_arxiv_2612_35038.md) · [站点](../sites/labatlas.md) · [源码](../repos/labatlas.md) · [实体](../../wiki/entities/paper-labatlas.md)
