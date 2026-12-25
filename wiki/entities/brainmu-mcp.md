---
type: entity
project_id: brainmu-mcp
repository_owner: BAAI-Brain-Inspired-Group
code: https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp
tags: [repo, mcp, neuroscience, multimodal, agents, baai]
status: complete
updated: 2026-12-25
summary: "Brainμ-MCP v0.5.0 为编码神经记录、检索 BrainRosetta、导入既有词元、对齐事件及比较表征提供本地工具服务；17 个默认 stdio 工具与 7 个可选工具。"
original:
  - ../../sources/repos/brainmu-mcp.md
sources:
  - ../../sources/repos/brainmu-mcp.md
  - ../../sources/sites/brainrosetta.md
related:
  - ./brainrosetta.md
  - ../methods/agent-tool-use-interface.md
  - ../methods/coding-agent-verification-loops.md
---

# Brainμ-MCP：神经词元与科研分析的智能体工具服务

## 一句话定义

通过 MCP 将 BrainToken 编码、BrainRosetta 归档读取、试次/时钟对齐、表征筛选与科学分析封装为可核验的本地工具接口。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MCP | Model Context Protocol | 主机与工具服务间的协议 |
| NPZ | NumPy Compressed Archive | 保存词元、事件、物理时间等数组的格式 |
| CKA | Centered Kernel Alignment | 比较表征结构的相似度 |
| RSA | Representational Similarity Analysis | 观察间距离结构的相似度比较 |
| QC | Quality Control | 输入、编码和重建质量的核查 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 北京智源人工智能研究院（BAAI） |
| 版本与许可 | v0.5.0；Apache-2.0；固定提交 [c5e7aa55](https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp/tree/c5e7aa55358312177dd7d24572225270331d9a7e) |
| 环境 | Python >=3.12，MCP SDK 2.3.0；Linux/macOS，CPU/GPU |
| 入口 | brainmu_mcp.server:main；stdio / streamable-http |
| 依赖 | 四条 BrainToken 1221 权重按需独立下载；已存 BrainRosetta IDs 和码本向量的分析无需下载权重 |

## 为什么重要

给科研 Agent 明确的数据输入契约、物理单位、时间轴、缺失值、数据来源、输出工件和评测规则，便于复核分析。机器人开发者可类比控制器遥测日志和动作片段的结构化分析工具，不过这里处理的是神经科学数据，并不接管电机、运动规划或闭环控制。

## 核心机制与流程

```mermaid
flowchart TD
  A["Agent 查询或指定本地数据"] --> B["工具契约与能力选择"]
  B --> C["新记录：验证输入、编码"]
  B --> D["已有归档：目录检查和导入"]
  C --> E["NeuralBundle：IDs、特征与元数据"]
  D --> E
  E --> F["按时钟、试次、传感器或 ROI 选择"]
  F --> G["对齐行为或刺激，分组留出"]
  G --> H["表征比较、重建质检及预测评价"]
```

| 工具组 | 实际职责 |
|---|---|
| 状态、输入契约 | server_status、download_braintoken_weights、get_model_contracts、validate_prepared_input |
| 新记录编码 | encode_neural，FP32 按窗编码生成 NeuralBundle |
| BrainRosetta | search_brainrosetta_datasets、download_brainrosetta_dataset（仅 stdio）、inspect_brainrosetta_dataset、import_brainrosetta_session |
| 选择与对齐 | inspect_neural_bundle、align_to_neural_windows、select_neural_tokens |
| 重建 | decode_and_qc、reconstruct_fmri |
| 分析 | relate_neural_representations、compare_neural_representations、run_multivariable_decoding |
| 可选 7 工具 | 预处理、传统频带分析、异常/变化摘要、时延探针、SigLIP2 视觉、潜在轨迹、任务解释 |

- 以上默认共 **17** 工具；HTTP 移除数据下载工具为 16。全部 stdio 共 24。工具消息/结构化输出均可供客户端验证，拒绝未知参数。
- 16 个数据 entry 与 178 个行为变量的字段契约，物理单位、采样率、通道次序和时钟必须先确认。自动 GPU 选择要求至少 12 GiB 空闲显存；低于时回 CPU，并不证明 8 GB GPU 显存够用。
- 单个词元有 ID 8 维、编码末层 1024 维、量化前 64 维、查码本 64 维、解码末层 1024 维。编码时可选连续阶段，已有 v1 归档通常只含 IDs/codevec 和可用统计量，不应宣称保存了全部五种特征。
- 对齐用秒、左闭右开区间；一对锚点校正 offset，多对可拟合线性漂移，三对以上才可检查拟合残差。按受试者、会话、原始试次分组，避免共享编码上下文的泄漏；代码输出排除行和实际训练/测试索引。

## 源码运行时序图

以源码已核查的已有词元路径为例：

```mermaid
sequenceDiagram
  autonumber
  participant U as MCP 客户端
  participant S as server.py
  participant A as brainrosetta archive
  participant W as BundleWriter
  participant Q as selection
  U->>S: import_brainrosetta_session
  S->>A: import_session 并检查归档元数据
  A->>A: 校验码本身份、分片样本及事件窗
  A->>W: 写 IDs、时窗、统计量与 manifest
  W-->>S: 返回新 NeuralBundle
  S-->>U: 返回结构化目录及表征清单
  U->>S: select_neural_tokens
  S->>Q: 按试次、时间及通道筛选
  Q-->>U: 返回输出路径与行索引
```

固定源码见 [server.py](https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp/blob/c5e7aa55358312177dd7d24572225270331d9a7e/src/brainmu_mcp/server.py) 与 [archive.py](https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp/blob/c5e7aa55358312177dd7d24572225270331d9a7e/src/brainmu_mcp/brainrosetta/archive.py)。运行路径并不要求访问实际用户数据或直接调用模型。

## 工程实践

- 官方建议首次在隔离环境使用 setup_env.sh --no-register 和 examples/verify_mcp.py；正式接入时再按指南注册客户端。工具过滤 --read-only 或 --tools 只是服务端范围限制，进程仍使用账户文件权限；HTTP 无内置认证，应留在回环地址且谨慎配置代理。
- 固定提交本地 CPU 实测通过 test_catalog.py 8 个与 test_rosetta.py 20 个离线测试，合成按键示例调用底层对齐函数得到预期 [1,2,0] 和 1 个窗外事件。82 个 Python 源码 AST 静态检查通过；在隔离目录安装 SDK 2.3.0 后，官方 stdio 合成按键示例也通过，实际 tools/list 返回默认17、all-tools 24、read-only 7 个。未下载模型权重、未下载真实神经记录或注册用户客户端。
- 编码新记录前核对 unit、entry 和采样频率，权重下载约 2.6–3.2 GB/路（项目报告），验证 SHA-256；尽量用本地已有词元与无权重测试先证明数据契约。
- 选择相同留出试次和预测目标再比较不同表征；对输出查看样本质量、时间范围、受试者分组、异常次数、模型输入是否包含未来编码段数据，不能仅看 CKA 或训练相关系数。

## 局限与风险

代码、模型权重与神经数据的许可彼此独立。尚未复现实盘模型指标、真实科研分析或机器人应用。默认 MCP SDK 1.29.0 与项目锁定 2.3.0 不兼容；已隔离安装对应 SDK 验证本地 stdio，但未启动 HTTP 服务。协议测试和真实神经模型验证是不同层次。涉及实际数据时，应以用户授权、数据许可、独立样本评估及合规为准；MCP 工具注解不是授权边界。

## 关联页面

- [BrainRosetta](brainrosetta.md)：目录、访问约束和本地归档。
- [智能体工具调用接口](../methods/agent-tool-use-interface.md)：参数、权限、错误与结构化结果。
- [Coding Agent 验证闭环](../methods/coding-agent-verification-loops.md)：测试证据与外部状态验收。
- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)：Stage 1 工具接口的跨领域实例。

## 参考来源

- [官方仓库与中文手册核查](../../sources/repos/brainmu-mcp.md)
- [BrainRosetta 平台核查](../../sources/sites/brainrosetta.md)

## 推荐继续阅读

- [官方中文使用手册](https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp/blob/c5e7aa55358312177dd7d24572225270331d9a7e/docs/guide_CN.md)
- [本地验证示例](https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp/blob/c5e7aa55358312177dd7d24572225270331d9a7e/examples/README.md)
