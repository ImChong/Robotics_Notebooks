# DriveMM（RoboTron-Drive）官方代码与权重

- **原文：** <https://github.com/zhijian11/RoboTron-Drive/tree/d384f4363f1a882c8e92e96eb60268c84f879eac>
- **论文：** <https://arxiv.org/abs/2412.07689v1>
- **权重：** <https://huggingface.co/DriveMM/DriveMM/tree/9a1dee6854e5bf4384f37cd77a8806d340bb0940>
- **通读：** 已完成
- **核对范围：** 固定 SHA 的 README、LICENSE、pyproject.toml、两个完整 demo、模型 builder/llava_arch/llava_llama、视觉和投影器构建入口及图像预处理/训练提示函数相关部分；HF 模型卡、API 文件清单、配置。未逐行审计 vendored LLaVA/TRl 全部源码，未下载4个权重或运行GPU。
- **入库日期：** 2026-12-30

论文和 README 老链接 `zhijian11/DriveMM`，当前可核验的官方仓库路径为 `zhijian11/RoboTron-Drive`，根 Apache-2.0。README 勾选模型和推理，DriveMM 专用训练、数据、评估均未勾选；源码含上游 LLaVA/TRL 通用模块，勿误称作者全部训练配方已发布。Python3.10推荐，torch2.1.2/torchvision0.16.2/transformers4.43.1/flash-attn2.6.3 等固定依赖，pyproject中训练 extra 引用 llava[standalone]，安装未实际验证。

- `scripts/inference_demo/demo_image.py` 示例单图及多图，`demo_video.py` 用多帧列表；最后一例前覆盖变量是当前实际使用的输入，不会自动循环运行全部 demo。两者用 `cuda:0`、FP16视觉 tensor、`load_pretrained_model`、`preprocess_llama3`，`model.generate(do_sample=False, temperature=0, max_new_tokens=4096)` 文本解码。
- `LlavaLlamaForCausalLM.generate` 调用 `prepare_inputs_labels_for_multimodal`；视觉 tower 编码→MLP、按 modality 对视频做默认 stride2 的 `get_2dPool`、展开/拼接文本 embedding，交父类自回归生成。
- HF 模型 API revision 9a1dee6854e5bf4384f37cd77a8806d340bb0940，公开非 gated；模型卡 Apache-2.0。8449517088 BF16参数；四分片 4,976,706,952+4,999,802,720+4,915,916,176+2,006,708,864=16,899,134,712 文件字节（约15.74GiB）。API 的 totalFileSize 16,899,211,742 含索引。实际 GPU 还需缓存/激活等额外开销。
- 配置 `mm_vision_tower=google/siglip-so400m-patch14-384`、hidden_size4096、32层、32 attention heads/8 KV heads、mm_hidden_size1152、mlp2x_gelu、bilinear pool、spatial_unpad，BF16；模型 max_position_embeddings131072 但论文训练序列8192，不意味着同长度效果验证。Llama3.1 的上游权重和原始数据另有各自许可。

未执行 GPU 推理、道路控制、独立 benchmark；原文报告的13任务/六数据集整体表现见[论文](../papers/drivemm-arxiv-2412-07689.md)。
