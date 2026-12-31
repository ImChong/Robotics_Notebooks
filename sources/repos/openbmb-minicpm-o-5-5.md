# OpenBMB/MiniCPM-o：5.5 版本源码归档

- **类型：** repo
- **原文：** <https://github.com/OpenBMB/MiniCPM-o>
- **机构：** 清华大学 THUNLP、面壁智能（OpenBMB / ModelBest）
- **固定版本：** [GitHub d2fd600330ccad3a72356a5506fd7ee11b8035d8](https://github.com/OpenBMB/MiniCPM-o/tree/d2fd600330ccad3a72356a5506fd7ee11b8035d8)；[HF 360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be](https://huggingface.co/openbmb/MiniCPM-o-5_5/tree/360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be)
- **许可：** Apache-2.0（GitHub LICENSE 与模型卡）
- **核对范围：** GitHub README、版本模型指南、DuFlex、Transformers 与 vLLM 部署指南、OmniLiveAct 文档及文件树；HF 当前 README、config、model safetensors index，`modeling_minicpmo.py`、`cap_fc_duplex.py`、`fc_protocol.py` 的核心运行入口与协议、`assets/example_case/example_usage.py` 的 oracle 沙盒。其他 HF Python 实现进行了 AST 解析，不把静态解析视为 GPU 运行或所有分支通读。
- **通读：** 已完成

## 核读关键路径

- [modeling_minicpmo.py](https://huggingface.co/openbmb/MiniCPM-o-5_5/blob/360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be/modeling_minicpmo.py)：`MiniCPMO.as_fc_duplex` 转为 `FcDuplex.from_existing_model`。
- [cap_fc_duplex.py](https://huggingface.co/openbmb/MiniCPM-o-5_5/blob/360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be/cap_fc_duplex.py)：`prepare` 初始化系统语境、工具与音频；`streaming_prefill` 要求16kHz，omni 模式恰1帧；预填单位标记/媒体/事件，打开 spoken slot；`streaming_spoken_generate` 生成 listen/speak、文本与可选语音；`streaming_non_spoken_generate` 保留未完成的思考/工具缓冲，结束标记后反序列化；`finalize_unit` 补闭槽并累计单元信息。
- [fc_protocol.py](https://huggingface.co/openbmb/MiniCPM-o-5_5/blob/360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be/fc_protocol.py)：特殊标记、工具 XML/JSON 序列化、校验、协议 FSM 与系统输入材料化；结构合法不保证物理执行正确。
- [示例代码](https://huggingface.co/openbmb/MiniCPM-o-5_5/blob/360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be/assets/example_case/example_usage.py)：以标注触发时刻和参数驱动默认 oracle，不运行真实模型；`LocalToolWorld.execute` 校验 schema 和事件匹配，返回下一单元反馈。模型替换 oracle 块后才是真实推理测试。
- [vLLM-Omni 部署](https://github.com/OpenBMB/MiniCPM-o/blob/d2fd600330ccad3a72356a5506fd7ee11b8035d8/docs/minicpm_o5dot5/vllm.md)：分离HTTP单轮 chat 与 WebSocket duplex；例程使用两张H100，维护 call ID 和播放/打断，异步处理需由应用实现。

## 开放边界

- 5.5 模型源码位于 HF checkpoint 配套 Python；GitHub 顶层文档与旧版模型/评测/演示代码不必然是 5.5 实现。
- 权重、model card、config、tokenizer、processor、语音组件均可在官方 HF 查到。未下载大权重、未运行 CUDA、未测试真实语音或真机。
- 当前 [OmniLiveAct 文档](https://github.com/OpenBMB/MiniCPM-o/blob/d2fd600330ccad3a72356a5506fd7ee11b8035d8/docs/OmniLiveAct.md) 所称 `eval_mm/OmniLiveAct` 在固定完整文件树不存在，Contents API 404；可下载数据/单例 oracle 不能代替整个评测 harness。训练代码与完整训练数据未确认。
- AST 静态检查：HF 当前下载的 11 个 Python 文件解析通过。官方 example_usage.py 两种 profile（native_fc_v1、slot_protocol_v1）各运行36单元、2次标注驱动调用与2次口语确认，均退出0；仅为 oracle 沙盒回放，不是模型评测。

## 对 wiki 的映射

- [MiniCPM-o 5.5](../../wiki/entities/minicpm-o-5-5.md)
- [官方发布资料](../sites/minicpm-o-5-5.md)
- [模型元数据](../models/minicpm-o-5-5.md)
