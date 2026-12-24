# Z.ai GLM-5.4 官方开放权重与配置

- **模型：** <https://huggingface.co/zai-org/GLM-5.4>
- **官方研究博客：** <https://z.ai/blog/glm-5.4>
- **官方 API 文档：** <https://docs.z.ai/guides/llm/glm-5.4>
- **官方系列仓库：** <https://github.com/zai-org/GLM-5>
- **固定版本：** [e123c583d8cea643b7fec941d9b4b925a4ca4c2b](https://huggingface.co/zai-org/GLM-5.4/tree/e123c583d8cea643b7fec941d9b4b925a4ca4c2b)；Hugging Face API 初次公开提交 cd20088dd857fdd2f08cf7a040e7d82a1133e32c，2026-12-23 11:21 UTC；现版 15:32 UTC 更新许可。
- **开发方：** 智谱（Z.ai）
- **权重：** API 列出 282 个 safetensors 分片，gated=false；发布版本 quant_method=mxfp8、fmt=e4m3、scale_fmt=ue8m0、weight_block_size=[1,32]。
- **许可：** 非 MIT；模型卡元数据 other。见 [固定 LICENSE](https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/LICENSE)，SHA256 12802fe4b47b1bf247a923efa228ae1ccff067430685800e29c5690aa0eb8c04；[初始版](https://huggingface.co/zai-org/GLM-5.4/raw/cd20088dd857fdd2f08cf7a040e7d82a1133e32c/LICENSE) SHA256 7895b3c3c40ec69d86154c5731af41bd8307d94f04f5c5414c68868c7ee9bf91。
- **核对范围：** 2026-12-24，通读固定版 README、完整 LICENSE（中英文）、config.json、generation_config.json、processor_config.json、chat_template.jinja，核对 API 文件名单与提交历史、初始版本以上元数据的哈希。另读官方系列 README、官方 API 说明及服务后端官方文档，博客直接页面无可读正文，沿用此前已通读的原始归档并与官方 API 文档同主题章节对照。未下载数百 GB 权重、未执行模型推理、没有复现训练。
- **通读：** 已完成

## 主要可核查事实

- 家族 GitHub 表用 744B-A40B；HF 模型页面计 754B。SGLang 文档分开约 744B 目标与 MTP 后约 754B 总量、42B 物理 active、56B 循环计算等效 active；vLLM 用约 32B active/token 且总量包括视觉和 MTP。不同来源并无统一统计范围，不把数字互换。
- 配置为 78 个物理解码层（26+28+24），中段执行两遍，主干每 token 106 次层应用；第 78 索引的 1 层 MTP 草稿头另计。hidden_size 6144，64 注意力头，256 routed experts 取 8 + 1 shared expert，首三层 dense；MLA kv_lora_rank 512、q_lora_rank 2048；DSA topk=2048；loop_swa_window=128；max_position_embeddings=1048576。
- 视觉塔 depth=24，hidden_size=1024，输出宽 6144，patch_size=14，spatial/temporal merge/patch=2；processor_config 标示图片 token 16–8000 和视频 2fps、最多 240000 token，为处理器配置，不是端到端速度。在线 API 输入视频/图像/文本/文件，输出文本，1M 上下文及最大 128K 输出。
- 原始 [config](https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/config.json) SHA256 373d86231c3e19337c4bb57c3482efc528404b27e43b3335ef8f583d6718fd1f；[chat_template](https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/chat_template.jinja) SHA256 2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4，两者在初始公开版与现版相同。模板强制生成提示含 think 开始标记，reasoning_effort 仅 low/high/max（默认 max）；clear_thinking 默认 false，图文标记、工具参数及工具回执序列化是独立于模型本体的接口。
- 许可允许多种处理方式但附条件；第 2 条针对运营模型即服务业务且关联方连续 12 个月累计总收入超过 10 亿美元的被许可方，要求在商业用途前通过 Z.AI 安全审查，覆盖衍生作品。初始公开版阈值为 100 亿美元，不是 MIT。该条对“模型即服务”有定义并排除仅嵌入功能的终端产品及简单转发服务；要按实际许可和业务判定，而不是本页给法律结论。
- CPU-only 核对：Jinja2 3.1.6 SandboxedEnvironment 加 loopcontrols、以一条合成文字+图像占位输入渲染固定模板，官方及 RadixArk 均产生 Low effort 标记、图像边界标记和 assistant think 开始标记。图像 URL 未访问，未加载 tokenizer、模型、权重或调用工具。两份模板不同并不意味着这一用例的输出不同，也不证明复杂多轮工具排序完全等价。
- GLM-5 旧论文 arXiv:2602.15763 是家族引用文献，不是 GLM-5.4 专属技术论文，不作为本实体的 arXiv 身份。

## 对 wiki 的映射

- [GLM-5.4 独立实体](../../wiki/entities/glm-5-4.md)
- [原研究博客归档](../sites/zai-glm-5-4-loop-transformer.md)
- [RadixArk 量化变体](glm-5-4-radixark-mxfp4-fp8.md)
