# Brainμ-MCP 官方源码与使用指南（v0.5.0）

- **仓库：** <https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp>
- **固定提交：** [c5e7aa55358312177dd7d24572225270331d9a7e](https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp/tree/c5e7aa55358312177dd7d24572225270331d9a7e)
- **机构：** 北京智源人工智能研究院（BAAI）
- **许可证：** Apache-2.0（仓库 LICENSE 与 NOTICE；权重单独下载，数据许可另计）
- **使用手册：** [中文](https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp/blob/c5e7aa55358312177dd7d24572225270331d9a7e/docs/guide_CN.md)
- **配套项目：** <https://brainrosetta.baai.ac.cn/home> · <https://github.com/BAAI-Brain-Inspired-Group/braintoken>
- **通读：** 已完成
- **核对范围：** 固定提交 139 个文件树、README_CN/README、中文 guide 全文（安装、权重、输入单位/条目、24 工具、编码包、对齐、fMRI、目录及归档、读出与评估协议）、examples/README 与 verify_mcp.py、LICENSE/NOTICE、pyproject、默认配置，并核查 server.py、brainrosetta/catalog.py、download.py、archive.py、representations/alignment.py、导出和依赖边界。内置 inference 源自 BrainToken ce921926b29b4ed9c0e8b9a1eea81ef7d5979fbc，官方 BUILD.json 明确为适配的推理子集；未通读全部分析实现和推理模型层，不宣称复现 4 路模型。
- **核验日期：** 2026-12-25

## 实测与关键边界

- 软件 v0.5.0，Python >=3.12，入口 brainmu_mcp.server:main，MCP SDK 2.3.0；注册 24 个工具（17 默认本地 stdio、7 可选）。HTTP 删除本地账户下载工具，默认 127.0.0.1:8765 且没有内置认证。--tools/--all-tools 与 --read-only 仅控制工具暴露，进程仍按当前系统用户权限访问文件；并非目录沙箱，部分读工具可读本机数据及主动查询公网。
- default_assets.toml auto 设备选择要求至少 12 GiB 空闲显存，低于则回 CPU。权重四路各约 2.6–3.2 GB，下载后 SHA-256 校验。已存 v1 词元读取无需权重，ID 只是各码本类别，不能当连续数值使用。
- 新信号路径需要明确时间、物理单位、通道/空间、条目、采样率；NeuralBundle 保存 ID、位置、时间、窗口及可选表征。码本是 [8,4096,8]（float32，归一化），每词元 8 个 ID，查码本得到 64 维连续向量。档案工具不产生未保存的编码器/解码器特征。
- 本地 CPU 执行官方 test_catalog.py 8 测试、test_rosetta.py 20 测试成功；包含测试 fixture 的 v1 元数据、事件窗、分段统计、跨被试划分和选择。将官方合成按键示例直接调用 underlying align_to_neural_windows，得到试次数 [1,2,0]、1 个未匹配事件及预期范围。82 个 src/vendor Python 文件 AST 通过。未下载权重、真实神经数据，未配置真实客户端。当前环境默认 MCP 1.29.0 不兼容 SDK 2.3.0；在独立目录安装所锁定 SDK 及所需缺失依赖后，官方 examples/verify_mcp.py 通过本地 stdio 完成同一合成示例，实际 tools/list 分别返回默认17、--all-tools 24、--read-only 7。未运行 HTTP 服务或真实模型。
- 公开目录匿名查询实测 253 条，详见 [BrainRosetta 归档](../sites/brainrosetta.md)；未登录或执行真实下载。

## 对应节点

- [Brainμ-MCP](../../wiki/entities/brainmu-mcp.md)
