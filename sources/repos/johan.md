# HypnosXC/JoHan 开源推理仓库与预训练权重

- **仓库 URL：** <https://github.com/HypnosXC/JoHan>
- **权重 URL：** <https://huggingface.co/HypnosXC/JoHan_pretrained>（创建于 2026-11-03，`lastModified`: `2026-11-03T03:32:03Z`，存储约 4.19 GB）
- **核对快照：** GitHub commit `25d39da`（2026-12-04，`Add paper teaser, release links and EgoAllo credit`）；HF sha `9cfc67abcae30feba2701e73c8ead16051457a77`
- **对应论文：** <https://arxiv.org/abs/2610.10512>（[`sources/papers/johan_arxiv_2610_10512.md`](../papers/johan_arxiv_2610_10512.md)）
- **项目页：** <https://hypnosxc.github.io/JoHan-project/>（[`sources/sites/johan-project.md`](../sites/johan-project.md)）
- **许可证：**
  - JoHan 源码与 JoHan 网络权重：**MIT License**（`LICENSE` 保留 `Copyright (c) 2024 Brent Yi`，致谢 EgoAllo 可复用张量/变换/Transformer 工具）
  - 微调后的 DINOv3 骨干权重（`checkpoint/dino_finetuned.pt`）：受 **Meta DINOv3 License** 约束（HF 仓库附 `DINOV3_LICENSE.md`）
  - 外部依赖资产：DINOv3 代码、WiLoR 检测器、MANO 模型须分别遵守各自许可条款

## 开源范围与发布版差异

- **已发布：**
  - `src/johan/` 推理包（`cli.py`、`backbone.py`、`checkpoint.py`、`sampling.py`、`geometry.py`、`hand_network_perjoint.py`、`hand2d_perjoint_net.py`、`bbox_utils.py`、`mano_smplx_layer.py`、`transforms/`）
  - `scripts/export_checkpoint.py`（仅推理 checkpoint 导出脚本）
  - `tests/smoke.py`、`tests/backbone_loading.py`、`VALIDATION.md`
  - Hugging Face `JoHan_pretrained`：`checkpoint/model.safetensors`、`checkpoint/dino_finetuned.pt`、`model_config.yaml`、`run_config.yaml`（成对 **ViT-H/512 step 145,000 RAW** 权重，训练源码 `2ff60ef`）
- **未包含 / 不支持：**
  - 训练代码、训练数据、优化器状态、**EMA 权重**
  - **论文中的 bbox refiner 与 Kalman 滤波**（当前公开 `cli.py` 仅做方框化与缩放 `gt_bbox_square=True, gt_bbox_scale=1.0`，未挂载 refiner/Kalman）
  - 相机轨迹估计 / SLAM / 世界系对齐（仅输出相机系 MANO 参数）
  - 多人/多同侧手检测、流式解码（全部 RGB 帧常驻内存）
  - 内置可视化渲染（只输出 `.npz` + `.json`）
  - 外部资产：需自行准备 `assets/dinov3/`、`assets/detector.pt`（WiLoR，`0=left, 1=right`）与 `assets/mano/MANO_{LEFT,RIGHT}.pkl`

## 与论文主表配置对照

| 配置项 | 论文 v1 主实验 | 开源推理版（`JoHan_pretrained`） |
| --- | --- | --- |
| 视觉骨干 | DINOv3 ViT-L/16 | DINOv3 `dinov3_vith16plus` |
| 输入分辨率 | `256×256` | `512×512`（`patch_feat_channels=1280`） |
| 隐藏维度 / 头数 / 层数 | `D=384` / 4 heads / 2D:4 + 3D:6 | `d_latent=640` / 10 heads / `trunk_rounds=6` |
| 权重与步数 | 300k iters, EMA（ρ=0.9999） | step 145,000 **RAW**（无 EMA） |
| 框后处理 | bbox refiner + Kalman | 方框化（`gt_bbox_square=True, scale=1.0`） |

## 入口与关键源码结构

- **环境要求：** Python `>=3.12`，PyTorch `>=2.7,<3`（`pyproject.toml` 列出 `torchvision`, `numpy`, `opencv-python`, `scipy`, `PyYAML`, `safetensors`, `einops`, `jaxtyping`, `rotary-embedding-torch`, `smplx`, `tqdm`, `ultralytics`）。
- **CLI 入口：** `johan = "johan.cli:main"`
  - 参数：`--video`, `--checkpoint`, `--dino-repo`, `--mano-root`, `--detector`, `--intrinsics FX FY CX CY`, `--weights raw|ema`, `--device cuda|cpu`, `--steps 10`, `--confidence 0.3`, `--max-frames 0`, `--output outputs/predictions.npz`。
- **运行时核心模块：**
  - `checkpoint.py:load_model` — 以安全 YAML loader 读取 `model_config.yaml`/`run_config.yaml`，严格校验 ViT-H/512 字段并加载 `model.safetensors`。
  - `backbone.py:DinoFeatureExtractor` — 以 `torch.hub.load(..., source='local', pretrained=False)` 构建 DINOv3 架构，直接严格加载 `dino_finetuned.pt`（CUDA 上使用 `bfloat16`）。
  - `cli.py` — 解码全部帧至内存，按 32 帧批量调用 `ultralytics.YOLO` 检测左右手（每侧取置信度最高框），调用 `windows(valid[:, side], length=128)` 切分连续有效段（末尾重叠滑窗）。
  - `sampling.py:sample_hand` — 在线提取 DINOv3 patch 特征，生成逐帧二值 `bbox_mask`，固定 `manual_seed(0)`，按 10 步正弦调度 `1 - sin(linspace(0, 1, N+1) * pi/2)` 联合欧拉更新 3D 状态 `x` 与 2D 状态 `uv=(p2, confidence)`。
  - `geometry.py:denormalize_2d_keypoints_minmax` / `solve_global_pose_pnp` — 还原像素坐标后用 `cv2.solvePnPRansac`（默认 `HAND_PNP_RANSAC_PX=8.0`，失败回退普通 `solvePnP`，含 `0.02 < z < 10.0` 且 `||t|| < 10.0` 的退化保护与失败帧插值）；另内置默认关闭的环境变量开关：`HAND_PNP_HUBER`、`HAND_PNP_CONF_WEIGHT`、`HAND_PNP_CONF_DROP`、`HAND_PNP_SMOOTH`。
- **输出格式：** `.npz`（`mano_pose (T,2,45)`, `mano_betas (T,2,10)`, `global_orient (T,2,3)`, `translation (T,2,3)`, `joints_2d (T,2,21,2)`, `bboxes (T,2,4)`, `valid (T,2)`, `intrinsics (4,)`, `fps`；手轴顺序 `[left, right]`，缺测填 NaN）与 `.json` 元数据。
- **验证边界（`VALIDATION.md`）：** 官方记录了 CPU 集成检查、与原始采样器 2 帧合成特征 0.0 最大绝对误差对齐，以及 2 帧 / 2 步真视频 CPU smoke run（耗时 4m46s，4 个有效手观测）；**尚未提供长视频精度基准或 GPU 数值/性能对比基准**。

## 映射到 wiki

- [`wiki/entities/paper-johan.md`](../../wiki/entities/paper-johan.md)
