# GenieDrive：公开代码、训练与权重核查

- **原文：** <https://github.com/Huster-YZY/GenieDrive/tree/da48a529ffbe14136688e9b7a56f5d1061c366c5>
- **论文：** <https://arxiv.org/abs/2512.12751v1>
- **项目页：** <https://huster-yzy.github.io/geniedrive_project_page/>
- **权重：** <https://huggingface.co/ANIYA673/GenieDrive/tree/17e37acfff5b10517393a669ecf471f75f34d43f>
- **通读：** 已完成
- **核对范围：** 固定 Git SHA 的 README、LICENSE、三个子目录说明、VAE说明、occ_gen 配置和源码核心类、渲染脚本、Wan视频生成/rollout、训练 shell、WanAttentionBlock 跨视角及 checkpoint 加载逻辑、HF API 文件清单。未下载模型、安装 GPU 环境或跑完整推理/训练。

## 公开入口

4/29/2026 README 公告已发布；根 MIT，HF card MIT 非gated，固定版本60个文件；含 genie_occ.pth、vae_d64_210.pth、stage2_init_ckpt.pth、diffusion_pytorch_model.safetensors、六个数据 pkl 与预渲染示例4组各12文件。视频 ckpts/config.json 在 Git 源码而非 HF 权重文件列表，直接只下载独立权重目录会缺配置；源码 from_pretrained 先检查 config.json。根 README 中 temporal_3keyframes pkl 命名与 HF 实际 temporal_v3_scene 不同，配置使用 world-nuscenes_infos_{train,val}.pkl；不能假定每个旧说明文件名仍存在。

| 阶段 | 实际入口及边界 |
|---|---|
| 占用 VAE | occ_gen/vae/train.sh；Python3.8 PyTorch1.13+cu116、MMCV 1.7/mmdet3d v1.0.0rc4 |
| 占用预报 | occ_gen/test.sh→tools/dist_test.sh configs/world_model/vae_e2e.py genie_occ.pth 6；训练 tools/dist_train.sh configs/world_model/vae_e2e.py 8 从 stage2_init_ckpt.pth；README 明言 Stage1 反复测试配置而**未提供一套完整标准可复现的第一阶段训练流程**。配置 e2e_train=True，previous_frame=3（加当前4帧）、future_frame=6，24 epoch |
| 占用实现 | TriplaneVAE encode/forward_decoder 按 XY/XZ/YZ 拆分；EE_World e2e_forward_test→e2e_forward_sample→obtain_scene_from_token→softmax/argmax ；CrossPlanAttention 用 plan query 对场景注意力 |
| 渲染 | occ_rasterizer/render_eval_condition_gen.py / render_eval_condition_gt.py 以占用、相机与外参投影六视角，保存语义与深度 npz；GPU Gaussian rasterizer 需 CUDA toolkit |
| 视频 | occ_render/examples/wan2.1_fun/driving_video_generation.py 加载 WanTransformer3DModel、基座 VAE/T5/CLIP、六路条件与参考首帧，WanFunControlPipeline 默认50 steps、256×512、输出12fps；predict_v2v_control_ref.py / rollout_long.py 为短/长视频入口。rollout_long.py 配置81帧/轮、9轮上限，视频条件实际长度决定提前停止，非所有场景默认241 |
| 视频训练 | occ_render/train.sh 指向 scripts/wan2.1_fun/train_control.sh 与 train_control.py；accelerate/deepspeed BF16，默认 37 帧/512 tokenizer/256×512固定尺寸、2e-5 LR、100 epochs。S/L 不应被说成独立成套权重；HF 列出一个 video safetensors。与占用环境分离，Python3.12、torch2.9.1+cu126，基座另取 Wan2.1-Fun-V1.1-1.3B-Control |

WanAttentionBlock.use_cross_view 固定每组6相机，h=16、w=32，将同一 t/h 下的六相机横坐标合并；cross_norm 按 (1,2) 计算输出与基座均值/std、加1e-5，scale=0.2。与论文 MVA 公式相符。并非任意相机数量/分辨率均已支持。训练和评测依赖 NuScenes/Occ3D 授权；基座、Gaussian rasterizer、VideoX-Fun、MMDetection3D 各自许可与根 MIT 独立。预渲染四组示例可以跳过完整 NuScenes，仍需 GPU 和检查点。未独立执行任何 GPU pipeline。

- [论文归档](../papers/geniedrive-arxiv-2512-12751.md)
- [项目页](../sites/geniedrive-project.md)
