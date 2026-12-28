# DM1-Flash 模型及公开调用客户端

- **模型：** https://huggingface.co/Dexmal/DM1-Flash
- **G1 SFT：** https://huggingface.co/Dexmal/DM1-Flash-LocoManiLab
- **核对范围：** Hugging Face API 实际返回文件元数据、revision、gating、许可；固定版基础模型 README、config、infer.py、示例 state 文件。未下载大权重或执行 GPU。
- **通读：** 已完成发布模型卡与客户端。
- **映射：** [DM1-Flash](../../wiki/entities/dexmal-dm1-flash.md)。

基础版 2a7f293546d01119acc4af112e8034aa9ce34a82 非 gated，Apache-2.0，base Qwen3.5-4B；model.safetensors 21,598,151,696 bytes。G1 SFT 8ec66a9267cfd4f915f0f7e3f94e9b8dd2d03642 非 gated、Apache-2.0；atomic/compositional 两个分别 21,615,879,656 bytes 的权重。模型文件列表不代表本机已加载或可部署。

实际从固定 revision 下载 infer.py（8073 bytes），导入其标准库 Python 函数，用无真实相机、无机器人连接的合成 PNG 签名数据检验 JSON 序列化、multipart 包装、有效校准 SHA256 大写转小写、无效摘要拒绝四个断言，通过。不是实际动作推理；完整服务端未核实。九种 API profile 与论文八评测构型不同，PiperX 3 图像 14 关节状态、50×14 TCP 绝对目标；动作时间步30Hz，不是网络推理频率。
