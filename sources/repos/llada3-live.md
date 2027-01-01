# LLaDA3.0-Live 官方实现与权重

- **代码：** https://github.com/inclusionAI/LLaDA3.0-Live
- **固定版本：** 4b77a081c4961773ef9ccb68ee59fcdae41bf46e
- **原版权重：** https://huggingface.co/inclusionAI/LLaDA3.0-Live （revision b084919936022d849b9405ed1f2bdbe54efb313f，非 gated）
- **ModelScope：** https://modelscope.cn/models/inclusionAI/LLaDA3.0-Live （公共 API IsAccessible=1，Apache 2.0，元数据已核对）
- **量化权重：** https://huggingface.co/inclusionAI/LLaDA3.0-Live-GUFF （官方仓实际拼写 GUFF）
- **核对范围：** README、HF/GGUF cookbook、协议 parser、会话 step、SGLang dispatch/cancel、浏览器 playback window 和对应 CPU/JS 测试；未逐行读完整模型、CUDA kernel 或编译运行模型。
- **通读：** 未完成

## 可核对实现和资产

- [HF 指南](https://github.com/inclusionAI/LLaDA3.0-Live/blob/4b77a081c4961773ef9ccb68ee59fcdae41bf46e/hf/docs/cookbook/llada_live_hf.md)、[SGLang cookbook](https://github.com/inclusionAI/LLaDA3.0-Live/blob/4b77a081c4961773ef9ccb68ee59fcdae41bf46e/sglang/docs/cookbook/llada_live.md)、[GGUF](https://github.com/inclusionAI/LLaDA3.0-Live/blob/4b77a081c4961773ef9ccb68ee59fcdae41bf46e/docs/cookbook/llada_live_gguf.md)。HF 单 GPU 和 GGUF 本地网页仅预览委派，不执行第三方任务；SGLang/Omni分 GPU Thinker/Talker，可经配置接 Agent-Venus。默认 AR greedy，HF/SGLang 才支持可选 self_spec；GGUF/MLX 为 AR，MLX 实验性离线。
- [DuplexSession](https://github.com/inclusionAI/LLaDA3.0-Live/blob/4b77a081c4961773ef9ccb68ee59fcdae41bf46e/hf/llada_live_thinker/duplex_llada_live.py) step 校验 6400 有限采样点，编码并生成，检查缓存边界及结束 marker；错误关会话避免两个 cache 不一致。 [DelegationStream](https://github.com/inclusionAI/LLaDA3.0-Live/blob/4b77a081c4961773ef9ccb68ee59fcdae41bf46e/hf/llada_live_thinker/duplex_protocol.py) 隔离跨 chunk 的任务文本、错误标签不播报；[PlaybackWindow](https://github.com/inclusionAI/LLaDA3.0-Live/blob/4b77a081c4961773ef9ccb68ee59fcdae41bf46e/web/playback.py) 实际播放 ACK 驱动限流，取消 epoch 唤醒等待并拒旧音频。不是物理机器人动作取消保证。
- HF LFS OID 与 ModelScope API 的 SHA256 元数据两文件逐一相符：Thinker 17,084,573,056 B，Talker 4,974,588,948 B，合计 22,059,162,004 B（20.54 GiB）；未下载内容核验，元数据非独立 SHA256 文件计算。HF 模型卡及 ModelScope 均 Apache 2.0；本地含两个模型的作者 H20-3e 短中文回复 peak allocated 26.8 GiB。
- GGUF API Q4_K_M 5,220,995,296 + audio Q8 704,808,928 + talker Q4_0_MTP 2,140,313,792 = 8,066,118,016 B（7.51 GiB，仅文件）；官方较稳推荐 Q4_K_M + original audio + Q5_0 约9.4 GB，较小8.1GB组合为实验版。两者均需上下文和工作显存/主存。
- 本次运行 web/tests/test_playback.py、test_silence_settings.py 两个 CPU 脚本通过；Node 5/5 通过。HF test_duplex_protocol 原始入口因无 transformers 失败，单独隔离加载纯协议模块执行官方断言通过（不代表模型运行）。未调用模型、未启动外部 agent、未生成音乐或真人语音，未独立复现延迟。

## Wiki

- [LLaDA3.0-Live](../../wiki/entities/paper-llada3-live.md)
