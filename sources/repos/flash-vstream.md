# IVGSZ/Flash-VStream

> 来源归档（repo）

- **代码：** <https://github.com/IVGSZ/Flash-VStream>
- **核对快照：** [`8f6bde2`](https://github.com/IVGSZ/Flash-VStream/tree/8f6bde2ee0bd32c1e6e07cb9e0cdff38f861cb1b)
- **开放状态：** 已开源 `Flash-VStream-Qwen/`（与 `Flash-VStream-LLaVA/`）异步双进程实时视频服务、`FlashMemory` 聚类压缩与 LoRA 微调/评测脚本。
- **核对范围：** `Flash-VStream-Qwen/cli_server_2gpu.py`、`Flash-VStream-Qwen/models/{vstream_qwen2vl_realtime.py,compress_functions.py}`、`Flash-VStream-Qwen/finetune_flash.py`。
- **通读：** 已完成

## 核心入口与模块

- 双进程流式服务：`Flash-VStream-Qwen/cli_server_2gpu.py:main()` 通过多进程共享 `manager.list()` 记忆缓存并并行启动 `video_stream_similator()`（1 FPS 抽帧）与 `frame_memory_manager()`（持续更新 `FlashMemory` 的 CSM 在线 K-means 聚类与 Feature-Centric DAM 检索）；主服务线程直接读取 `get_video_embedding_memory_cuda_list()` 送入 `FlashVStreamQwen2VLModel`（含 AM-RoPE 编码）完成 <1s 问答解码。

## 对 wiki 的映射

- [`wiki/entities/paper-sa-ego-147-flash-vstream-efficient-real-time-understanding.md`](../../wiki/entities/paper-sa-ego-147-flash-vstream-efficient-real-time-understanding.md)
