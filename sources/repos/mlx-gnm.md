# mlx-gnm：GNM v4 的 Apple Silicon MLX 社区移植

- **作者：** Vanch Ye（GitHub vanch007）；非 Google 官方维护。
- **代码：** https://github.com/vanch007/mlx-gnm
- **固定版本：** [4eb7f36581af62c88512540a3d0a4b1699ab6f9b](https://github.com/vanch007/mlx-gnm/tree/4eb7f36581af62c88512540a3d0a4b1699ab6f9b)，提交 2026-12-28 UTC；仓库创建 2026-12-21 UTC。
- **权重：** [vanch007/GNM-MLX](https://huggingface.co/vanch007/GNM-MLX)（固定 [c1583389b4dc35ba9175b1fa01fcdd27bf07ce6e](https://huggingface.co/vanch007/GNM-MLX/tree/c1583389b4dc35ba9175b1fa01fcdd27bf07ce6e)）；另需 Google [GNM v4 形状权重](https://huggingface.co/google/gnm-v4)。
- **上游：** [google/GNM](https://github.com/google/GNM)、[GNM Head Prediction 原始项目页](https://google.github.io/GNM/prediction/index.html)、[GNM Head 技术报告](https://arxiv.org/abs/2607.23687)（形状模型论文，不是本移植论文）。
- **核对范围：** 2026-12-30 核读固定仓库完整 README、架构及许可说明、pyproject.toml、.gitignore、文件树、全量 benchmarks/results_m3max.json、musk_demo_stats.json 与 benchmark 脚本；阅读头部推理入口 pipeline.py、三个模型 wrapper、MLXBackend、TFLite 图执行器关键路径、fitter 主调用、转换器和相关测试；读取 HF 社区模型卡及 API、Google GLR/GMR/GNM/Expression Mapper 模型 API、Google Prediction 官方项目页及 GNM v4 模型卡。未逐行审计全身动捕、WebGL Studio、资产制作等附加模块；未下载大权重、未在 Apple Silicon 上运行；Google Prediction 自身技术报告项目页仍标 Coming Soon，上游形状论文已有 [归档](../papers/gnm_head_arxiv_2607_23687.md)。
- **通读：** 已完成

## 发布与许可证边界

README 和 pyproject 声明 Apache-2.0；GitHub API license=null，固定树未见根 LICENSE 文本，不能视为完整许可合规审计。Google GNM 与其模型卡为 Apache-2.0；直接读取 HF API 核对 [GLR](https://huggingface.co/google/glr-v4)、[GMR](https://huggingface.co/google/gmr-v4)、[OpenXR mapper](https://huggingface.co/google/gnm-expression-mapper-v4) 与 GNM v4 均非 gated，cardData license=apache-2.0，原 TFLite 大 GLR 1,587,717,808 bytes、小 GLR 33,359,088 bytes、GMR 1,872,660,656 bytes、mapper 2,707,332 bytes。社区 safetensors 对应分别 1,587,496,504 / 33,289,648 / 1,872,102,988 / 2,688,148 bytes，仅核查清单而未下载校验二进制。社区 HF 模型 API 为 public、gated=false、Apache-2.0，usedStorage=3,496,641,512 bytes；包括四套转换好的 graph.json / metadata.json / weights.safetensors、MHR rest pose 及跨拓扑对应数据。模型卡称约 3.26 GiB、15 个核心文件，实际 API 还列 README 和 .gitattributes。Git 仓不含大权重、golden 测试样本、原始视频或大资产；独立 release 另有 70,741,220 bytes 演示角色 GLB，不是 GNM 权重。拍摄人像、角色肖像及第三方资产授权须另外核对。

社区包 pyproject 版本 0.1.0，README 的 photoreal-avatar 功能标 v0.4.0，不要混同。Python ≥3.12；mlx、numpy、scipy、safetensors、opencv-python、trimesh、pillow 是安装依赖。核心 MLX 推理不要求 LiteRT/JAX/TensorFlow/PyTorch；本地转换与参考基线使用独立参考环境，完整动捕还需上游 MHR/SAM 3D Body 等数据与工具。

## 源码路径与契约

- [转换器](https://github.com/vanch007/mlx-gnm/blob/4eb7f36581af62c88512540a3d0a4b1699ab6f9b/tools/convert_tflite_to_mlx.py)：输入本地 .tflite，FlatBuffer 遍历节点/张量/签名，导出 graph.json 和 weights.safetensors，复制邻近 metadata.json；不支持 CUSTOM 算子，不是任意网络转换器。
- [pipeline.py](https://github.com/vanch007/mlx-gnm/blob/4eb7f36581af62c88512540a3d0a4b1699ab6f9b/mlx_gnm/pipeline.py)：GNMPipeline 初始化时加载本地 artifacts 和 gnm_head.npz，run(image, box_center, box_size, ...) 调 GLR.predict_from_box、GMR.predict_from_box、GNMShapeMLX、MLXFitter.fit、OpenXRMapperMLX.pca_to_openxr。必须给人脸 ROI 框；默认相机内参使用 50° FOV 假设，若 landmark_weights 未给则为全 1，sigmas 返回但未自动用于加权。默认拟合 400 次。
- GLR 的 448×448 人脸 ROI → 729 个二维关键点与标准差；GMR 的 252×252 ROI、可选裁剪相机内参 → identity 253、expression 383、4×3 轴角旋转、3 维平移，再以形状模型产生 17,821×3 顶点。Fitter 优化参数而非训练神经网络；使用 mx.value_and_grad、Adam、编译，目标包括重投影、先验与解剖项。OpenXR 映射 383→68，不是 68 自由度机器人输出。
- [MLXBackend](https://github.com/vanch007/mlx-gnm/blob/4eb7f36581af62c88512540a3d0a4b1699ab6f9b/mlx_gnm/backends/mlx_backend.py) 按 signature 把 NumPy 输入转换为 MLX 张量、运行 TFLiteMLXGraph、mx.eval 后回 NumPy；图执行器支持该批模型的算子、常数缓存、最后使用后释放中间激活、mx.compile 及 batch vmap。当前 GLR ViT-Large / GMR 默认在 GPU 选择 fp16_mixed（大权重选择性低精度，归一化等敏感操作保留 FP32），CPU 回退 FP32；原 README benchmark 标 FP32，当前默认配置不能视为严格同一精度的复现，应显式指定并记录。
- 原始测试包含 golden 对照的 landmarks、shape、OpenXR、GMR 以及完整 800 步单图拟合；依赖本地 golden/权重与 Metal，未在本次执行。tools/dump_golden.py 在参考环境导出对照，真实误差需独立标注验证。

## 性能原始数据与口径

[benchmark JSON](https://github.com/vanch007/mlx-gnm/blob/4eb7f36581af62c88512540a3d0a4b1699ab6f9b/benchmarks/results_m3max.json) 系统 Apple M3 Max / 128 GB / MLX 0.33.0 / GPU；[bench_vs_ref.py](https://github.com/vanch007/mlx-gnm/blob/4eb7f36581af62c88512540a3d0a4b1699ab6f9b/benchmarks/bench_vs_ref.py) 取同一 golden 样本预裁剪 ROI，比较 Metal GPU 与同机 LiteRT CPU；ViT 两项 GPU warmup=2/10次、CPU warmup=1/3次，取各自中位数，不包括模型加载、ROI 剪裁、完整拟合或渲染。Shape 基线指定 JAX_PLATFORMS=cpu，单批/16 批不等于在线单帧延迟。

| 模块 | MLX GPU ms | CPU ms | 加速比 |
|---|---:|---:|---:|
| GLR edge_xxs | 8.198 | 121.167 | 14.780× |
| GLR vit_large | 152.709 | 10813.609 | 70.812× |
| GMR vit_large | 46.556 | 2726.932 | 58.573× |
| OpenXR mapper | 0.749 | 0.0346 | 0.0462× |
| Shape bs=1（编译/JAX CPU JIT） | 0.835 | 1.810 | 2.167× |
| Shape bs=16（编译/JAX CPU JIT） | 1.939 | 4.642 | 2.394× |

GLR 与原参考输出的平均像素差分别 0.002263 / 0.000108；GMR 四组参数余弦相似度均约 1。这里是数值一致性而非对真实三维几何或真实表情的准确度。单人脸 400 步优化耗时 3.620 s，RMSE 10.654→1.697 px，与 2000 步 JAX golden 的 0.907 px 不具备同优化预算；未给出对应 JAX wall time。不能算拟合器加速比。

[视频统计](https://github.com/vanch007/mlx-gnm/blob/4eb7f36581af62c88512540a3d0a4b1699ab6f9b/benchmarks/musk_demo_stats.json)：512×512 输入，源 24fps、240帧（10s），GLR/GMR 都是 ViT-Large，初始化 400 步、跟踪 50 步，整体 176.76 s，实际处理约 1.358fps；峰值 MLX 分配 5079.1 MiB≈4.96 GiB（不是系统 RAM 总峰值），单帧中位数 716.31ms；fit 450.57ms 为最大阶段之一，重投影误差中位 1.903px。原视频未随 Git 发布；此处仅核算作者公开 JSON。复算四个 LiteRT 比值、四个 Shape 比值、每步耗时、视频 fps 及 MiB/GiB 换算，共 11 个算术量；另对 15 个已读取的入口、核心与测试 Python 文件执行 AST 解析，全部通过，并从原源码提取 compute_roi_from_box、_default_pinhole_intrinsics、_crop_intrinsics 在 CPU/NumPy 2.3.5 做六个已知几何输入断言（6/6），只检验 ROI 和内参变换，未独立复现设备测量。

附加全身支路：README 以 SAM 3D Body/MHR 网格和 GMR 表情为观测，跨拓扑重心坐标映射、64 个控制关节加 24 twist helper 的 GNM Body、分阶段拟合和时序平滑产生可编辑运动；报告单段 448 帧舞蹈输入，Stage B 40.62s（11.03fps）、全 skin 顶点相对 MHR 中位误差 9.11mm，0.88MB 参数资产。不是相对独立动捕地面真值，Stage B 不含所有前后处理；本次主核对头部通路，不验证全身动作可用性。
