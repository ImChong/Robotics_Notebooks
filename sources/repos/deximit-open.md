# mujc2021/DexImit-Open（官方仓库）

- **仓库：** <https://github.com/mujc2021/DexImit-Open>
- **类型：** repo
- **关联论文：** <https://arxiv.org/abs/2602.10105>（RSS 2026）
- **项目页：** <https://mujc2021.github.io/deximit/>
- **许可：** README 标注 MIT（GitHub API 显示 `NOASSERTION`，因包含第三方 `third_party/` 子模块各自许可）
- **最近推送：** 2026-05-17（核查日 2026-12-30，42 stars）
- **开放状态：** **部分开源** — 完整发布 15 阶段单目 RGB → 双手灵巧轨迹数据生成管道（`pipeline.sh` + `pipeline/*.py` + `demo/apple`）；未含 DP3 策略训练、点云噪声增广脚本与真机部署代码。

## 核对的入口与 15 阶段脚本

入口：`bash pipeline.sh [--gpu N] <task_dir> [output_dir]`（默认手动标注 `label_hand_centric.json` + `rectify.json`，单卡 24 GB；取消注释 `annotate.py` 可启用 Qwen3-VL-32B 自动标注，需 2×4090 或 1×A100 80 GB）

1. `extract_frames.py` → 2. `estimate_hand_poses_new.py`（WiLoR）→ 3. `gsam2_obj.py` → 4. `gsam2_hand_pipeline.py` → 5. `estimate_depth.py`（SpatialTrackerV2）→ 6. `pointcloud_scale.py` → 7. `hand_pose_translation.py` → 8. `sam3d.py`（需 `LIDRA_SKIP_INIT=1` 与手动放置 `ckpts/sam3d/`）→ 9. `mesh_alignment.py` → 10. `hand_alignment.py` → 11. `estimate_obj_pose.py`（FoundationPose++ + Cutie）→ 12. `compute_world_coordinates.py --obj_x 0.6` → 13. `generate_data_with_physical_correction.py` → 14. `render_video.py` → 15. `gen_traj.py`（BODex + cuRobo + SAPIEN rollout，产出 `data_record.npz`）。

## 关联归档

- 论文摘录：[deximit_arxiv_2602_10105.md](../papers/deximit_arxiv_2602_10105.md)
- 项目页：[deximit.md](../sites/deximit.md)
- wiki 实体页：[paper-deximit.md](../../wiki/entities/paper-deximit.md)
