---
type: entity
project_id: meta-infer
code: https://github.com/Meta-Stone-AI/Meta-Infer
tags: [llm, inference, serving, gpu, quantization, open-source]
status: complete
updated: 2027-01-01
summary: "Meta-Infer 面向 PCIe 互联的 SM120 多卡长上下文语言模型服务，联合低比特计算、量化通信、KV 压缩和分离式调度，在固定并发下改善吞吐及尾延迟。"
original:
  - ../../sources/repos/meta-infer.md
sources:
  - ../../sources/repos/meta-infer.md
related:
  - ../methods/ai-model-serving-inference.md
  - ../methods/ai-model-compression.md
  - ./sglang.md
  - ./autokernel-deepseek-v41-flash-4p4d.md
---

# Meta-Infer｜PCIe 多卡长上下文推理引擎

[官方代码](https://github.com/Meta-Stone-AI/Meta-Infer) · [固定版本技术文档](https://github.com/Meta-Stone-AI/Meta-Infer/blob/22c49927ccaa8f9a0e59da2b5421b778173a9490/README.md) · [一手资料核验](../../sources/repos/meta-infer.md)

## 一句话定义

MetaStone 的 Meta-Infer 是建立在 SGLang 和 FlashInfer 基础上的专用长上下文 LLM 服务引擎，利用硬件适配和模型特定优化，减少 PCIe 通信、显存和推理时延开销。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PCIe | Peripheral Component Interconnect Express | GPU 与主机/其他卡的互联 |
| KV | Key-Value | 历史注意力缓存 |
| P/D | Prefill / Decode | 输入预填充 / 增量生成 |
| CP | Context Parallelism | 沿上下文并行 |
| DCP | Decode Context Parallelism | 解码上下文并行 |
| MoE | Mixture of Experts | 混合专家 |
| TTFT | Time To First Token | 首 token 延迟 |
| TPOT | Time Per Output Token | 每输出 token 时间 |
| SLO | Service Level Objective | 服务目标 |
| QAD | Quantization-Aware Distillation | 量化感知蒸馏 |

## 为什么重要

Agent 的长历史、多次工具调用与并发请求增加预填充、专家通信和 KV 占用。单纯减少权重 bit 数不必然降低卡间传输，也不保证尾延迟。Meta-Infer 将模型适配、显存布局、通信和服务目标放到同一验证链路；可为机器人上层 RUA / VLM 服务的工程选型提供参照，但不是运动控制策略。

## 核心原理

- **模型专用 profile：** 统一镜像以 SGLang v1.0.0 为共享基础，GLM-5.4 有独立运行时。识别本地 `config.json` 的架构、层数、维度与权重量化，匹配唯一 profile；未知 metadata 在 auto 模式回落 native，矛盾的已匹配配置或不兼容硬件报错。
- **压缩通信：** 某些张量在本地转 FP8、NVFP4 或 INT8，与 scale 及专家路由元数据一起进行集合通信；部分 reduction 使用 FP32 累积。小 batch、形状不满足、图捕获限制时保留原计算路径；额外量化本身有成本。
- **紧凑且不对称的 KV：** GLM-5.3 一行主缓存由 656 B 变为 464 B（512 个低比特 latent 维度占 256 B、scale 80 B、RoPE 的 BF16 128 B）；HY4 432 B、GLM Flash NVFP4 320 B 各有独立格式。主 KV 缓存可按 token 分片，但 GLM-5.3/HY4 的 index K 在 decode 每卡复制，不能将主缓存节省直接当完整显存节省。
- **按形状与阶段选择算子：** 融合 attention/indexing、MoE 小批量 b12x 与大批量 CUTLASS 回退、融合激活与投影；推测解码将多个草稿 token 放入目标模型一次验证，价值依赖接受长度；CUDA Graph 与调度降低重复开销。
- **P/D 分离：** 预填充产生的 KV 与元数据交给解码 worker，跨主机 profile 需校验 RDMA、页表及缓存格式。不同角色用独立容器和编译缓存，避免错误复用 kernel。

### 流程总览

```mermaid
flowchart TD
  Req["长上下文请求"] --> Route{"已选运行时"}
  Route -->|"Native"| N["原生 SGLang"]
  N --> Out
  Route -->|"优化 profile / router"| P["Prefill：上下文并行、低比特 MoE"]
  P --> KV["模型专用 KV 打包与页表"]
  KV --> D["Decode：缓存读取、推测验证与增量生成"]
  P --> Comm["按形状低比特集合通信"]
  Comm --> P
  D --> CommD["低比特通信 / graph 与原生回退"]
  CommD --> D
  D --> Out["输出流 / TTFT、TPOT、吞吐"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  actor U as Launcher
  participant Main as metainfer main
  participant Plan as plan.resolve
  participant Detect as models.detection
  participant Serve as serving.serve_plan
  participant Adapter as engine.sglang
  participant Overlay as overlay.activate_files
  participant HW as hardware.validate_hardware
  participant Worker as SGLang worker or router
  U->>Main: python -m metainfer
  Main->>Plan: parse and resolve
  Plan->>Detect: read checkpoint metadata when auto
  alt optimized profile
    Plan->>Serve: model and role options
    Serve->>Adapter: render argv and env
    Adapter-->>Main: launch plan
  else unknown checkpoint
    Plan-->>Main: native plan
  end
  alt dry-run
    Main-->>U: JSON only
  else serving
    Main->>Overlay: activate selected files and verify hashes
    opt optimized worker, not parser check
      Main->>HW: validate SM120 and topology
    end
    Main->>Worker: exec entrypoint
  end
```

实际执行入口为 `metainfer/__main__.py`；上图聚焦启动契约，native 由 `native.execute` 执行。优化 worker 最终 `os.execve`，不是把 GPU kernel 编译或模型推理放进 dry-run。

## 工程实践

### 八种部署 profile

| profile | GPU 拓扑 | 设计重点 |
|---|---|---|
| glm53 | 3 台 × 8 卡，2P1D | 不均匀 PP 18/21/21/18、464 B KV |
| glm54-nvfp4 | 3 台 × 8 卡，2P1D | 1M 上下文、4/8/4 GPU prefill 分段、host cache |
| step5 | 2 台 × 8 卡，1P1D | TP4×PP2 到 TP8，suffix speculation |
| hy4 | 3 台 × 8 卡，2P1D | 432 B KV、DFLY 与图执行 |
| hy41-flash | 1 台 × 8 卡，1P1D | prefill/解码各四卡、DFly 2.1 |
| glm53-flash-fp8 | 1 台 × 8 卡 | CP8、16K chunk 与分层前缀缓存 |
| glm53-flash-nvfp4 | 1 台 × 8 卡，两组 TP4 replica | 320 B KV；每个请求只在其 replica 内执行 |
| dsv41-flash | 1 台 × 8 卡 | TP8/EP4、分组 FP8 reduction |

官方 quickstart 使用每 GPU 84 GB GDDR7 的 SM120 硬件；具体优化需要匹配权重、驱动和拓扑。RTX 3070（SM86）不满足优化 worker 的 SM120 检查，native 路径也要核对模型大小和上游支持。

### 作者评测：严格区分同并发与最大达标

同配置 PCIe SM120 集群、真实长上下文编码 Agent 回放，六个统一 SLO：TTFT 的 P50/P75/P90/P99 < 4/8/12/30 秒；TPOT 的 P50/P99 < 18.18/40 ms。基线 SGLang v1.0.1 经对齐最小补丁，不是镜像自身 v1.0.0 的无修改运行。

| 模型 | 同根会话并发，输出 tok/s 基线→本项目 | TPOT P99 基线→本项目 | 最大满足全部 SLO 的吞吐（tok/s） |
|---|---:|---:|---|
| GLM-5.3 | 145.3→404.7（2.79×） | 35.38→27.16 ms | 73.2→530.6（7.25×） |
| Step-5 | 44.7→92.5（2.07×） | 78.6→8.2 ms | 基线无达标运行；本项目 430.5 |
| GLM-5.3-Flash | 188.1→327.2（1.74×） | 83.8→12.5 ms | 基线 188.1 未达标；本项目 952.0 |
| DeepSeek-V4.1-Flash | 560.9→932.8（1.66×） | 100.5→38.8 ms | 389.6→990.3（2.54×） |

DeepSeek 同并发 TTFT P99 5.28→6.01 s，说明吞吐增加并非所有延迟皆降低。额外通信消融的输出增益约 19.9–42.0%，其中 Flash 比较还改变并发（+33%）；不可把各组加速比直接叠加。GLM-5.3 的通信感知 QAD 12 基准宏平均 66.81→67.86（作者按未经四舍五入差值报告 +1.04），10/12 更高，但 GPQA-Diamond 与 AdvancedIF 下降。

### 可复现实验入口

本次检出固定提交并实际运行：

```bash
make test
python3 -m metainfer --model hy4 --role decode --host 192.0.2.12 --interface eth0 --ib mlx5_0 --dry-run
python3 -m metainfer --model step5 --role router --prefill-host 192.0.2.10 --decode-host 192.0.2.12 --dry-run
```

CPU 229 项测试中 223 通过、6 跳过；两条启动预览及未知模型 native fallback 均通过。之后应依次核对 pinned upstream 的完整 patch replay、统一镜像、容器导入、GPU 数值对拍、跨节点 KV 传输与真实请求长期压测。不能将 CPU 合同测试当作 CUDA kernel 性能复现。

**可验证的 KV 例子：** DCP4 的每卡物理页 64 行，逻辑页 256 token。对 decode 页表 `[8,2]`，token 255 位于 rank 3、主 KV 行 575；token 256 转 rank 0、主 KV 行 128。index K 仍每卡复制。该例可由 `mi_runtime/layout.py` 在 CPU 上重算，真实设备传输必须另外测。

## 局限与风险

- README 数值均为作者报告，未进行本次 SM120 GPU 或真实集群复现，也未见完整 Agent 回放原始逐请求记录。官方公开的诊断工具顺序发送合成请求，单独测 TTFT、耗时和缓存复用；它不是集群 SLO benchmark 的完整 trace 复现。
- 559 个 patch 和 45 个 CUDA/C++ 文件随固定版本公开，软件 Apache-2.0；模型权重不在包内，运行需自行取得与 profile 匹配的权重、基础镜像及依赖。并非所有 checkpoint 或多模态功能都经该优化路径验证。
- 对机器人上层规划服务可测真实输入长度、工具调用、请求排队、尾延迟和超时回退；服务器 tokens/s 不是每个用户的输出速度，更不等于 50 Hz 低层控制周期。

## 关联页面

- [AI 模型推理与服务部署](../methods/ai-model-serving-inference.md)：按延迟、吞吐和 SLO 验收服务。
- [AI 模型压缩](../methods/ai-model-compression.md)：将模型计算、通信量化与缓存压缩分别对拍。
- [SGLang](./sglang.md)：底层服务框架与模型专用 overlay。
- [AutoKernel DeepSeek-V4.1-Flash 4P4D](./autokernel-deepseek-v41-flash-4p4d.md)：另一种专用 P/D 分离实践，硬件、基线和 SLO 不同，不直接比较倍数。
- [模型架构纵深路线 Stage 5](../../roadmap/depth-model-architecture.md#d12-budget)

## 参考来源

- [Meta-Infer 官方技术资料与代码核验归档](../../sources/repos/meta-infer.md)
- [官方仓库](https://github.com/Meta-Stone-AI/Meta-Infer)

## 推荐继续阅读

- [官方 KV cache 布局说明](https://github.com/Meta-Stone-AI/Meta-Infer/blob/22c49927ccaa8f9a0e59da2b5421b778173a9490/docs/reference/kv-cache-layout.md)：从页表手算到真实跨节点传输验证。
- [官方验证指南](https://github.com/Meta-Stone-AI/Meta-Infer/blob/22c49927ccaa8f9a0e59da2b5421b778173a9490/docs/developer-guide/validation.md)：按 CPU、镜像、GPU 数值和服务逐级验收。
