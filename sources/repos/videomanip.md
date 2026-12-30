# hychen-naza/VideoManip（官方仓库）

- **仓库：** <https://github.com/hychen-naza/VideoManip>
- **类型：** repo
- **关联论文：** <https://arxiv.org/abs/2602.09013>
- **项目页：** <https://videomanip.github.io>
- **许可：** 未见独立 `LICENSE` 文件（GitHub API `license: null`）
- **最近推送：** 2026-08-10（核查日 2026-12-30，18 stars）
- **开放状态：** **部分开源** — README 明示三个模块状态：
  - `reconstruction/`：已完成，含示例视频 `real_14_pourtea` 与分阶段日志，可端到端运行（默认跳过需 Docker 的 `obj_pose` 阶段）
  - `grasping/`：未发布（仅含可选的 ContactOpt 封装 `grasping/contactopt/`）
  - Manipulation pipeline（DemoGen 合成、DP3 训练与真机评测）：未发布

## 核对的入口与阶段

入口：`reconstruction/process_videos.sh [--stages ...]`

- 默认阶段：`frames,clicks,intrinsics,hand_mesh,masks,obj_mesh,retarget`；可选阶段 `obj_pose`（需 Docker + 外部 FoundationPose checkout）。
- 脚本调用：`utils/video_parser.py` → `sam2/sam2/get_click_info.py` → `utils/moge_depth.py` → `hamer/hamer/hand_detection.py` → `sam2/sam2/run_video_function.py` → `utils/img2mesh.py`（需付费 `MESHY_API_KEY` 与 `OPENAI_API_KEY`）→ `foundationpose/scripts/run_object_pos_est_in_docker.sh` → `dex_retargeting/dex-retargeting/example/position_retargeting/retarget_hand_object_common_inspire.py`（需外部 DRO-Grasp 资产）。
- 依赖：单张 NVIDIA GPU（RTX 4090 上 148 帧示例约 4 分钟）、MANO/HaMeR+ViTPose/SAM 2 权重。

## 关联归档

- 论文摘录：[videomanip_arxiv_2602_09013.md](../papers/videomanip_arxiv_2602_09013.md)
- 项目页：[videomanip.md](../sites/videomanip.md)
- wiki 实体页：[paper-videomanip.md](../../wiki/entities/paper-videomanip.md)
