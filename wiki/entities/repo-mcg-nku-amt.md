---
type: entity
status: complete
project_id: repo-mcg-nku-amt
updated: '2026-12-10'
tags:
- repo
- github
summary: MCG-NKU/AMT 的独立仓库级详情；CVPR 2023 视频插帧模型 AMT 的官方 PyTorch 实现，基于全对双向相关性场与多尺度流场合成实现高效帧率提升。
code: https://github.com/MCG-NKU/AMT
repository_owner: MCG-NKU
original:
- ../../sources/repos/repo-mcg-nku-amt.md
sources:
- ../../sources/repos/repo-mcg-nku-amt.md
related:
- ../methods/robot-visual-perception.md
- ../methods/visual-representation-learning.md
---

# AMT 仓库详情 | MCG-NKU/AMT

## 一句话定义

`MCG-NKU/AMT` 是 CVPR 2023 论文《AMT: All-Pairs Multi-Field Transforms for Efficient Frame Interpolation》的官方 PyTorch 代码库，通过双向全对相关性体与多流场解码器从输入图像对合成任意时刻中间帧。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| AMT | All-Pairs Multi-Field Transforms | 仓库提出的高效视频帧插值架构，分 `AMT-S` / `AMT-L` / `AMT-G` 等规格 |
| VFI | Video Frame Interpolation | 视频帧插值任务（`train.py` 参数说明中的核心任务缩写） |
| PSNR | Peak Signal-to-Noise Ratio | `benchmarks/` 评测脚本计算重建帧质量的峰值信噪比指标 |
| SSIM | Structural Similarity Index Measure | `benchmarks/` 评测脚本计算结构相似度的图像质量指标 |

## 为什么重要

高帧率视觉流有助于减缓高速运动下的光流跟踪失效与视频生成卡顿，也可用于低帧率机器人相机采集数据的时序上采样与仿真渲染插帧补帧。`AMT` 结合全对（all-pairs）双向相关性查找与轻量多流场合成，在参数量和显存开销可控的前提下实现 2x/8x/任意倍率平滑插帧，并提供了覆盖 Vimeo90K、SNU-FILM、GoPro、Adobe240 等标准基准的完整评测脚本。

## 核心机制与资料入口

- **网络结构（`networks/AMT-S.py`、`AMT-L.py`、`AMT-G.py`、`cfgs/`）**：
  - 特征与双向相关性构建：`SmallEncoder` 提取双帧 $1/8$ 分辨率特征 `fmap0`、`fmap1`，建立 `BidirCorrBlock` 全对相关性金字塔；同时通过 `Encoder` 提取四层多尺度编码特征。
  - 迭代流场与中间帧解码：`InitDecoder`、`IntermediateDecoder` 与 `MultiFlowDecoder` 配合 `SmallUpdateBlock` 在由粗到细的尺度上通过 `_corr_scale_lookup()` 线性缩放时间坐标 `embt` 查询双向相关性，逐步精修光流并输出 `num_flows` 组候选流场，最终经 `comb_block` 卷积融合得到中间帧 `imgt_pred`。
- **推理与训练入口（`demos/`、`train.py`、`benchmarks/`）**：
  - `demos/demo_2x.py` 支持视频、通配符、多图或文件夹输入，按 `--niters` 迭代生成 $2^n \times (m - 1) + 1$ 帧，并根据可用 GPU 显存自动计算输入缩放因子 `scale`；`demos/demo_8x.py` 在 `embt` 均匀采样 7 个中间时刻直接生成 8x 插帧网格与单帧图像。
  - `scripts/train.sh` 通过 `torch.distributed.launch` 启动 `train.py`，加载 `cfgs/*.yaml` 配置与 `trainers/base_trainer.py`（组合 `CharbonnierLoss`、`TernaryLoss` 与 `MultipleFlowLoss`）。

### 项目流程

```mermaid
flowchart LR
    Input["输入帧对 (img0, img1) + 目标时刻 embt"] -->|"SmallEncoder + BidirCorrBlock"| Corr["双向全对相关性金字塔"]
    Input -->|"U-Net Encoder"| Feat["多尺度编码特征"]
    Corr -->|"Init / Intermediate / MultiFlowDecoder + SmallUpdateBlock"| Flows["多场双向光流精修"]
    Feat --> Flows
    Flows -->|"comb_block"| Out["合成中间帧 imgt_pred"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "demos/demo_8x.py"
    participant Cfg as "OmegaConf (cfgs/AMT-S.yaml)"
    participant Build as "build_from_cfg() (utils/build_utils.py)"
    participant Net as "Model (networks/AMT-S.py)"
    participant Pad as "InputPadder (utils/utils.py)"

    CLI->>Cfg: 加载 YAML 中的 network 配置
    CLI->>Build: build_from_cfg(network_cfg) 构建 AMT-S 模型
    CLI->>Net: torch.load(ckpt_path) 加载 state_dict 并切换 eval()
    CLI->>Pad: 读取 img0, img1 并按 16 倍数填充
    loop 7 个等分时刻 embt (1/8 .. 7/8)
        CLI->>Net: forward(img0_t, img1_t, embt_i, eval=True)
        Net->>Net: feat_encoder 提取特征并构造 BidirCorrBlock
        Net->>Net: 多级解码器结合 _corr_scale_lookup 更新流场并输出 imgt_pred
        Net-->>CLI: 返回包含 imgt_pred 的字典
        CLI->>Pad: unpad(imgt_pred) 并写入结果图像
    end
```

*图依据：`demos/demo_8x.py`、`demos/demo_2x.py`、`cfgs/AMT-S.yaml` 与 `networks/AMT-S.py`。*

## 工程实践

- **配置与权重严格对应**：`README.md` 提示命令行 `-c` 指定的配置文件（`AMT-S.yaml` / `AMT-L.yaml` / `AMT-G.yaml` / `AMT-S_gopro.yaml`）必须与预训练权重 `-p` 匹配；2x 推理在大分辨率视频下会依据 CUDA 显存大小自动缩放分辨率以防 OOM。
- **数据与分布式训练依赖**：`scripts/train.sh` 使用已较旧的 `torch.distributed.launch` 语法（新版 PyTorch 环境中可能需调整为 `torchrun`），`train.py` 强制调用 `torch.cuda.set_device`，不支持纯 CPU 训练。
- **非商业许可限制**：仓库根目录 `LICENSE` 文件内容为 **CC BY-NC 4.0**（署名-非商业性使用，GitHub API 标记为 `NOASSERTION`），不可直接用于商业产品部署。

## 局限

- 本页基于固定提交 `70f988fbfc0d` 的代码与配置静态核对，未安装 `environment.yaml` 环境、下载预训练权重或运行 `demos/`、`benchmarks/` 与 `train.py`。
- 仓库以 CC BY-NC 4.0 许可发布且未附带训练数据本体，基准评测（如 Vimeo90K、SNU-FILM）需用户自行准备测试集目录。

## 关联页面

- [robot-visual-perception](../methods/robot-visual-perception.md)
- [visual-representation-learning](../methods/visual-representation-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/MCG-NKU/AMT)
- [核对的 README](https://github.com/MCG-NKU/AMT/blob/70f988fbfc0d3d458beba1ee49caf876e57968fe/README.md)
- [networks/AMT-S.py](https://github.com/MCG-NKU/AMT/blob/70f988fbfc0d3d458beba1ee49caf876e57968fe/networks/AMT-S.py)
- [demos/demo_2x.py](https://github.com/MCG-NKU/AMT/blob/70f988fbfc0d3d458beba1ee49caf876e57968fe/demos/demo_2x.py)
- [train.py](https://github.com/MCG-NKU/AMT/blob/70f988fbfc0d3d458beba1ee49caf876e57968fe/train.py)
- [档案与版本信息](../../sources/repos/repo-mcg-nku-amt.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
