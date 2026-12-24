# StructParts 推理源码与模型

- **代码：** [structparts-code](https://github.com/zhao-yiqun/structparts-code/tree/401c40a1d8a435ad24a071b85c14673c2d5f2203)
- **权重：** [Goatzyq/structparts](https://huggingface.co/Goatzyq/structparts/tree/faa802978c5e61fdd137db660e5cfdbb17af0c38)
- **原文：** [论文](../papers/structparts-arxiv-2610-21850.md)
- **核对日期：** 2026-12-24
- **核对范围：** README、LICENSE/Notice、manifest、完整文件清单、infer.py、inference.yaml、pipeline、preprocess、conditioner、PackedPartDIT varlen attention 及实际求样/导出入口；19 个 Python AST 通过、infer.py --help 成功。未安装 torch/cv2/trimesh 或 GPU 环境，未下载权重、未运行 prepare-only、check-weights 或推理闭环。
- **通读：** 已完成

## 开放边界

HF API 显示 private=false/gated=false，旧 README 私有准备字样不能代表当前访问状态。仅 DiT 6,101,800,904 byte（753 tensors）和 VAE decoder 428,456,010 byte（266 tensors），BF16 合计6.530 GB，manifest 有 SHA256；未实际下载验证 payload。DINOv2-large（无 register）另从 facebook/dinov2-large 固定 47b73eefe95e8d44ec3623f8890bd894b6ea2d6c 下载，inference 不联网拉权重，按 FP32→FP16→BF16 转换。8GB RTX3070 不可仅凭文件字节数判为默认可运行。代码根 Tencent Hunyuan3D2.1 community license，带地域、MAU及用途限制，非 MIT 通用授权；DINOv2 Apache-2.0，第三方通知另看 Notice。公开版本无训练/评估数据制备 pipeline、Hunyuan/P3-SAM 自动 scaffold、编辑保留未修改 latent 的 CLI。

## Runtime

- infer.py 读取 image RGB/RGBA、foreground mask、p3sam_mesh.glb、p3sam_labels.npy（每三角面一个整数标签，force=mesh process=False 原面顺序）；拒绝空 mask、错误标签、超过50 parts，输出目录冲突也拒绝。
- prepare_geometry：原始 mesh 全局变换到最大边1.96，逐 part 表面采20480点、bbox normalize到局部0.95、128³ voxelize、FPS裁到1024/pad+mask；保存局部 voxel / bbox、全局 bbox、原始 center/scale。prepare_image 按 mask>76.5裁切、白边补方、resize1022平方，DINOv2 conditioner 输出图像 token。
- load_models strict load_state_dict，CUDA BF16；sample 初始化 P×N×64 latent。配置21层/2048 dim/16 heads/8 experts top2/最后6 MoE，局部128³、全局512³，θ40000。PackedPartDIT 按 valid token 打包；0-based奇数层 global，偶数层 local；局部 voxel center 经 bbox 反归一计算 global continuous coordinates，global 按物体组序列不混 CFG 两组，cross-attention保持每 part 对图像；发布配置另启 use_part_embed=true，与“只有 positional injection 改变”的简化文字不完全等价。
- pipeline.sample 同图条件与零条件两批拼接，50 Euler iterations、CFG5、linspace 0→1 含最后零步长，逐步累加速度；公开默认1024 token vs 训练512。VAE decoder 按部件单独解码，默认512³提取，cubvh可用则GPU，否则 scikit-image marching cubes，拓扑可能异；逆 bbox/全局 normalization 回到输入 scaffold 坐标，输出 part_id.glb、scene.glb 分开几何及 result.json。并非从一张图单命令完整分割生成，不提供真实物体材质/碰撞保证。
- PyTorch SDPA可不用FlashAttention；FA3 Hopper否则FA2可用时选；--prepare-only 与 --check-weights 可分开验收，README 建议低负载 resolution256 但未实测8GB。

## 对 wiki 的映射
- [StructParts](../../wiki/entities/paper-structparts.md)
