---
type: entity
status: complete
project_id: repo-jop-lee-read
updated: '2026-12-10'
tags:
- repo
- github
summary: JOP-Lee/READ 的独立仓库级详情；AAAI 2023 基于神经点云描述符与多尺度 U-Net 的大尺度自动驾驶场景神经渲染与编辑系统。
code: https://github.com/JOP-Lee/READ
repository_owner: JOP-Lee
original:
- ../../sources/repos/repo-jop-lee-read.md
sources:
- ../../sources/repos/repo-jop-lee-read.md
related:
- ../methods/trajectory-optimization.md
- ../methods/model-predictive-control.md
---

# READ 仓库详情 | JOP-Lee/READ

## 一句话定义

`JOP-Lee/READ` 是 AAAI 2023 论文 *READ: Large-Scale Neural Scene Rendering for Autonomous Driving* 的官方实现，通过将可学习神经纹理特征绑定到重建点云上并经多尺度 U-Net 渲染，在单卡消费级 GPU 上实现大尺度驾驶街景的新视角合成、场景拼接与车辆编辑。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| PCPR | Point Cloud Projection / Rendering | 仓库 `MyRender/` 中用 CUDA 编写的点云投影光栅化扩展模块 `pcpr` |
| OGL | OpenGL | 实时交互查看器 `viewer.py` 及 `READ/gl/nn.py` 使用的图形渲染后端 |
| PSNR | Peak Signal-to-Noise Ratio | 峰值信噪比，`train.py` 训练与验证阶段记录的图像重建指标 |
| GPL | GNU General Public License | 本仓库 `LICENSE` 采用的传染性开源协议（GPL-2.0），README 另标禁止商用 |

## 为什么重要

在面向自动驾驶仿真与闭环视觉测试的数据合成中，传统隐式神经辐射场（NeRF）在大尺度户外长路段场景下往往面临训练慢、显存占用高以及难以编辑前景车辆的问题。READ 结合点云几何骨架（来自 Metashape 等 SfM/MVS 重建）与神经网络渲染，在保证驾驶场景大范围视角泛化能力的同时支持对车辆进行移动或移除以及多场景拼接，并提供了可实时漫游的 OpenGL 交互查看器。

## 核心机制与资料入口

仓库由点云光栅化 CUDA 扩展、神经渲染管线与桌面/无头两套代码树（根级交互版与 `src/` 无头部署版）组成：

1. **点云光栅化 CUDA 扩展（`MyRender/`、`src/MyRender/`）**：编译 `CloudProjection/pcpr_cuda.cpp` 与 `point_render.cu` 为 PyTorch CUDA 扩展 `pcpr`，将三维点云多尺度投影为二维像素特征缓冲。
2. **神经纹理与多尺度 U-Net 渲染管线（`READ/pipelines/ogl.py`、`READ/models/unet.py`）**：`TexturePipeline` 创建 8 通道点/网格神经纹理（`PointTexture` 或 `MeshTexture`，由 `RMSprop` 优化）与多尺度门控卷积渲染网络 `UNet`（含 `EBlock`、`DBlock`、`SCM` 与 `AFF`/`FAM` 特征融合，由 `Adam` 优化），通过 `NetAndTexture` 组合并用 `VGGLoss` 及可选掩码背景惩罚项训练。
3. **训练与实时交互查看（`train.py`、`viewer.py`）**：
   - `train.py` 解析 YAML 配置（如 `configs/train_example.yaml`）并动态加载 `TexturePipeline`，在 `run_epoch()` 中迭代多数据集分片、记录 PSNR 与损失曲线并调用 `save_pipeline()` 分别保存 `UNet` 与各场景纹理权重。
   - `viewer.py` 中的 `MyApp` 初始化 `glumpy` 窗口与 `Trackball` 相机，结合 `OffscreenRender` 与 `READ.gl.nn.OGL` 执行实时前向渲染并将 PyTorch CUDA 张量拷贝至共享 OpenGL 纹理屏幕显示，支持 WASD/QE 与鼠标交互漫游及视角轨迹回放。

### 渲染与训练流程

```mermaid
flowchart LR
    Input["序列图像 + Metashape camera.xml / pointcloud.ply"] --> Raster["MyRender (pcpr CUDA 点云多尺度投影)"]
    Texture["PointTexture / MeshTexture (8D 神经描述符)"] --> Raster
    Raster --> UNet["READ UNet (门控卷积 + 多尺度融合 -> RGB)"]
    UNet --> Loss["VGGLoss + 背景/掩码损失 (train.py)"]
    UNet --> Viewer["viewer.py (glumpy + OGL 共享纹理实时渲染)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "train.py / viewer.py"
    participant Pipe as "TexturePipeline (READ/pipelines/ogl.py)"
    participant DS as "动态数据集 / OffscreenRender"
    participant Net as "NetAndTexture (PointTexture + UNet)"
    participant Crit as "VGGLoss / glumpy 屏幕显示"
    CLI->>Pipe: 加载 YAML 配置与检查点并 create(args)
    Pipe->>Net: 构建 8 通道神经纹理与 UNet 渲染网络
    alt 训练模式 (train.py)
        loop 每个 epoch 与数据分片 (run_epoch)
            Pipe->>DS: "dataset_load() 加载场景点云与纹理参数"
            DS-->>Net: 送入多尺度投影 uv 输入与目标图像
            Net->>Crit: 计算 VGGLoss 与 PSNR
            Crit-->>Net: 反向传播并步进 Adam (UNet) 与 RMSprop (Texture)
        end
    else 查看器模式 (viewer.py)
        loop 渲染帧循环 (MyApp)
            DS->>Net: 按 Trackball 相机与 proj_matrix 光栅化点云
            Net->>Crit: UNet 输出图像并拷贝至 CUDA-OpenGL 共享纹理绘制
        end
    end
```

> 图依据：本时序图依据 `train.py`、`viewer.py`、`READ/pipelines/ogl.py` 与 `READ/models/unet.py` 的实际模块与函数调用绘制。

## 工程实践

- **编译与无头模式区分**：安装前须进入 `MyRender` 或 `src/MyRender` 执行 `pip install -v -e .` 编译 CUDA 扩展 `pcpr`；根级脚本默认需要 X Server 图形环境，无头服务器训练应使用 `src/` 目录及 `src/scripts/train_data.sh`（传 `--headless` 参数）。
- **自定义数据准备与显存调节**：使用自有图像序列时需先用 Metashape 导出 `camera.xml` 与 `pointcloud.ply`，再同步修改 `configs/paths_example.yaml` 与 `train_example.yaml`；可通过 `--crop_size` 调节裁剪尺寸以适配显存（README 最低建议 GTX 1080 Ti）。仓库同时在各子包中保留了旧版 `__pycache__` `.pyc` 缓存文件。

## 局限

本页基于提交 `77bbfa369124` 的源码与配置静态核对，未编译 `MyRender` CUDA 扩展、下载 Zenodo 上的预训练/拟合场景数据或实际运行训练与 OpenGL 查看器。仓库 `LICENSE` 为 GPL-2.0，且 `README.md` 明确标注禁止商业用途（`Commercial use is forbidden`），商用评估须格外注意协议冲突与限制。

## 关联页面

- [trajectory-optimization](../methods/trajectory-optimization.md)
- [model-predictive-control](../methods/model-predictive-control.md)

## 参考来源

- [上游 GitHub](https://github.com/JOP-Lee/READ)
- [核对的 README](https://github.com/JOP-Lee/READ/blob/77bbfa369124b988e98745ca735cd43b990fb1f9/README.md)
- [训练脚本 train.py](https://github.com/JOP-Lee/READ/blob/77bbfa369124b988e98745ca735cd43b990fb1f9/train.py)
- [交互查看器 viewer.py](https://github.com/JOP-Lee/READ/blob/77bbfa369124b988e98745ca735cd43b990fb1f9/viewer.py)
- [OpenGL 渲染管线 ogl.py](https://github.com/JOP-Lee/READ/blob/77bbfa369124b988e98745ca735cd43b990fb1f9/READ/pipelines/ogl.py)
- [档案与版本信息](../../sources/repos/repo-jop-lee-read.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
