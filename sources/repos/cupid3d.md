# CUPID 公开源码与权重接口

- **官方仓库：** [cupid3d/Cupid](https://github.com/cupid3d/Cupid)，[固定 commit ed7a102](https://github.com/cupid3d/Cupid/tree/ed7a1022ef8c492e7880afab0a9051fced99b5d5)
- **模型：** [hbb1/Cupid](https://huggingface.co/hbb1/Cupid/tree/1191de37cc33b60273a631d4e07fbbe7cee798c1)，[pipeline.json](https://huggingface.co/hbb1/Cupid/blob/1191de37cc33b60273a631d4e07fbbe7cee798c1/pipeline.json)
- **论文：** [论文归档](../papers/cupid-arxiv-2510-20776.md)；[项目归档](../sites/cupid3d.md)
- **核对日期：** 2026-12-24
- **核对范围：** README、LICENSE、setup.sh、gitmodules、完整文件清单，example.py / example_multi.py / convert_blender.py，pipeline/base/processing/types、pose_utils/align_utils/render_utils/sample_utils、structured_latent_flow、Euler sampler、模型加载与 stage 配置、HF 实际 pipeline/3 份关键 ckpt config 及 artifact API 清单；111 Python 文件 AST 语法检查及 setup.sh shell 语法通过。未获取巨型权重或执行 GPU inference/训练/Blender。
- **通读：** 已完成

## 开放与依赖

Linux，官方至少 16 GB 显存，A100/A6000 验证；setup 默认 PyTorch 2.4.0 + CUDA 12.4、Python3.11，需要 CUDA extension。根 MIT、模型卡 MIT；FlexiCubes 等子模块及 CUDA renderer、第三方 TRELLIS/DINOv2/MoGe/rembg 权重/图片授权需单独核验。HF API 显示非 gated/private，九个 pipeline 配置加载的 safetensors 文件合计 5,964,237,444 bytes (~5.55 GiB)，全仓权重 7.268 GB；另 torch.hub DINOv2、stage2 延迟加载 microsoft/TRELLIS-image-large 的 SLatEncoder。文件尺寸不是运行显存，不能由此宣称 RTX3070 8GB 可以运行默认配置。公开 trainer/dataset 模块及 cfg，不见完整训练 数据制备/CLI 与精确评估入口；论文 26 万资产并非仓库打包数据。

## Runtime

1. `example.py` -> `Cupid3DPipeline.from_pretrained` -> `Pipeline.from_pretrained` 读 HF pipeline.json，加载九个模型的 json + safetensors，初始化 DINOv2。`pipeline.cuda()` 再 `run(image)`；`sample_utils.load_image` 默认补方形。
2. `ImageProcessor.preprocess` 若已有非全不透明 alpha 则直接使用，否则 rembg u2net。`crop_to_content` alpha>0.8 定 bbox，1.2 crop padding；`ImageEncoder.encode` 得 518² DINOv2 patchtokens（37×37，1024 channels，前 5 CLS/register）及 256² RGB视觉输入。输入 mask 设置 alpha，不是论文独立 occlusion mask。
3. `sample_sparse_structure` 采 `(B,16,16,16,16)` latent（8 SS + 8 UV channel）；`SparseStructureDecoder` 分通道解码 64³ occupancy（logit>0）与 UV（sigmoid）；UV 激活少于默认 10 时以 0.05 步进扩张阈值。`CameraPoseDecoder` 把 voxel center `(idx+0.5)/64-0.5` 投入 `calibrate_camera_dlt`（默认，最少 6 点，不是 RANSAC）或备用 `calibrate_camera`（OpenCV calibrateCamera 带初始内参），恢复 3×3 K 与 3×4 [R|t] 后补成 4×4。
4. `sample_slat` 在占据 voxel 采 8-D 噪声，用恢复相机 `_make_sparse_uvs_from_pose` 重新投影坐标并 clamp [0,1]，`ElasticVisualLatentConditioningSLatFlowModel` 双线性取 DINO feature→冻结 SLatEncoder 8-D，并取四层各 4-D 卷积特征，共 16-D，与 8-D 噪声、8-D条件拼接。稀疏 DiT 去噪后反标准化，`decode_slat` 输出 mesh/gaussian/radiance_field；`CameraPose.de_crop` 更新归一内参恢复原输入坐标。HF 实际 Euler GuidanceInterval 25 steps 每级、CFG strength 5/5、interval [.5,1]、rescale_t=3，预印本所报 7.5/3 不同；公开训练 cfg max_steps 都 1M 也不等于论文实际 500k/100k。
5. `render_utils.render_pose` 用 Gaussian 与 pose 生成比较图；`align_utils.save_mesh` 将两种表示经 `to_glb`（simplify=.95, texture_size=1024）输出 GLB 和含内外参的 metadata.json；`convert_blender.py` 用 bpy 导出 scene.blend（仅视觉资产，不含碰撞/物性）。
6. 多物体 `example_multi.py` 逐 mask 调 `run`，`Aligner` 加载 MoGe v1 `Ruicheng/moge-vitl`，以 512² 输入估计公共深度/内参，各 mesh 从预测 pose 渲染深度并腐蚀 mask，取相同像素双路反投影，`pytorch3d.ops.corresponding_points_alignment(...estimate_scale=True)` 拟合尺度旋转平移。`export_meshes`/`compose_mesh_from_metadata` 合成 GLB；以第一个组件为相对参考，有 Y-up/Z-up 转换。README 多物体明确仅支持 non-occluded；不提供自动标注分割或联合多视角 `run`，后者只能输入单张 PIL、多次 sample 是同图随机假设。示例源码 image 用 karolina-grabowska，而 glob 是 anna-nekrashevich，初次运行应按 README 配对同一图片和 mask；不能把源码实际未跑的例子写成成功。论文多视图扩展另见 GenSfM。

## 对 wiki 的映射

- [CUPID](../../wiki/entities/paper-cupid-3d.md)
