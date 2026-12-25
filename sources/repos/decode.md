# DECODE 官方推理实现、模型权重与许可

- **代码：** [shawksliang/DECODE](https://github.com/shawksliang/DECODE) · [固定 commit b578594e](https://github.com/shawksliang/DECODE/tree/b578594e27950d220fc80bc90863dfdf8c96cc64)
- **主页：** [DECODE 项目](https://shawksliang.github.io/DECODE/)
- **权重：** [shawks19/DECODE](https://huggingface.co/shawks19/DECODE)（revision 633e599c9a003775248fbe3cf1b19b04b91e2fb0）
- **核对范围：** 官方 README、NOTICE、许可证、两YAML、inference.py、两 pipeline、LoRA/Scheduler/Wan wrapper 相关调用。获取完整公开代码树，实测33个blob SHA1匹配，23 Python 文件 AST 解析；提取原版纯函数5断言（60/240秒latent长度、seed、文件名）。HF card 与 tree API核验两个独立文件、LFS元数据，未下载权重或执行 CUDA 生成。
- **通读：** 已完成
- **入库：** 2026-12-25

## 公开资产

| 组件 | 核实结果 |
|---|---|
| inference.py | T2V 文件式运行入口，PyTorch≥2.5、Python3.10、CUDA；默认240秒 |
| configs | Self Forcing 与 LongLive 两套；4步 [1000,750,500,250]，warp=true，shift5；3 latent帧/block、local window12帧、sink3帧、r256/alpha256 |
| 权重 | 两个 LoRA .pt 分别700125835字节（约0.70GB/668MiB），非独立完整模型；另需Wan2.1 T2V1.3B与对应基础checkpoint |
| 训练 | README release 的 data processing / training code 未勾选；未发现训练入口或训练集资产；SGF+实验权重未在HF仓列出 |
| 许可 | DECODE新增代码 Apache-2.0，HF LoRA CC BY-NC-SA4.0；NOTICE 特别指出继承的 wan/modules/causal_model.py 与 causal_model_infinity.py 仍是CC BY-NC-SA4.0。基础模型许可单独核对。 |

两个 HF LFS SHA256：LongLive db572c91c217ad1cb62bcc9c3dc7b61d2588331e6ceba24c642f3e63d3d82965；Self Forcing 0223f3a216aaa77e6b9896535d057bda1e2d87bf65eba08f32351660a7b1202c。仅API元数据，未重新hash文件内容。

## 运行路径与真实I/O

官方 README 以 `inference.py --config_path configs/inference_self_forcing.yaml --data_path example/MovieGenVideoBench_extended.txt --output_folder ... --seconds 240 --use_lmdb_pipeline --lmdb_cache_update_source generated --lmdb_use_relative_sink` 运行。

- 文本数据每行提示词；示例文件实际120行。代码识别 text、可选LMDB prompt embeddings/GT；普通T2V分支 gt_latents=None，不能把GT诊断模式混入正常历史生成。GPU上随机噪声 shape [1,T,16,60,104] BF16；T先按时间压缩4再对3向上补齐，实测60s=243（81 chunk）、240s=963（321 chunk）。输出16FPS、832×480，截断为960或3840像素帧；输出帧率不代表实时生成吞吐。
- 加载 generator 与 PEFT LoRA，LongLive adapter替换其原LoRA；`--use_ema`、`--use_lora_ema` 分别控制基座/adapter分支，默认CLI均false；不从README的EMA字样直接推断实载键。
- `CausalInferencePipelineLmdb.inference`：text encoder→初始化self/cross-attention cache→逐chunk 4步 causal generator + scheduler add_noise→完成chunk以context_noise=0再次前向写cache；relative sink持久首块并保留近期窗口；整段latent再交 VAE decode_to_pixel(use_cache=False)，导出归一化uint8 MP4。LoRA改权重，不增加额外去漂移teacher推理步骤。
- 小于40GB free VRAM切换low_memory分支，将部分缓存/文本模型移转；但整段noise及最终VAE解码仍需要资源。不能推定RTX3070 8GB可跑；本次没有GPU生成。

对应 [DECODE](../../wiki/entities/paper-decode-long-video.md)。
