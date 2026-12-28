# OpenETA：η₀ minimal harness 及模型应用

- **地址：** https://github.com/OpenMOSS/OpenETA
- **论文：** https://arxiv.org/abs/2612.40976
- **项目：** https://openmoss.ai/OpenETA/
- **核对范围：** 2026-12-28 固定 main 提交 81144b4704a2f8690ab87c0aaefed616e8874063，读取 README（含 branch/ecosystem）、docs/base-harness.md、docs/serving.md、pyproject、deploy/run_libero.py、eta0/run.py、eta0/harness.py、examples/request_demo.py 的入口和实际调用、harness 测试；运行 offline request demo，未运行大模型、实际 simulator 或机械臂。
- **开放范围：** 根 LICENSE Apache-2.0；η₀ 开放 BF16 JSON 模型，1204 XML preview、NVFP4与DFlash2为分开资产，不能把量化结果直接当论文 JSON step2279。当前 main 为 ETA0 workbench；上一篇 ETA 范式论文 arXiv2608.03924 对应旧多工具 MCP harness（release/2026-09-06-stage2-mcp-harness 等），同仓库的不同论文，不重复建项目节点。OpenETA-RL是另一个仓库，不是本论文离线 SFT 算法。
- **运行入口：** deploy/serve_vllm.py 根据显存选 TP/context、512×512 canary，生成私有 client.json；deploy/first_run.py 预配环境后 deploy/run_libero.py 转发到 scripts/eta0_run.py，eta0/run.py 调 eta0.harness.run / request_harness.run_request；Benchmark.observe→write_observation / TCP overlay→policy chat completion→parse/validate observation_id、调用 query 或 benchmark.validate_action→execute exactly once→新观测→原生 benchmark.success→RESULT.json。查询零物理 tick，输错指令不执行，物理异常不自动重试。
- **实际检查：** `python examples/request_demo.py --output /tmp/eta0-offline-verify` 退出0，scripted robot 两个attempt，首次 budget exhausted、第二次继续并达到 native_success，共2 actions、2 calls、3 upper calls。仅 fixture 证明请求边界接线；pytest 本环境未安装，未称通过测试套件。
- **HF 模型核验：** 固定 revision `00420b36a47d131968c417be0df5f04728a23fd5`，non-gated，Apache-2.0；18个 numbered safetensors + 单独 model-mtp.safetensors（约55.58GB 权重），全仓文件元数据55,593,216,824 bytes。架构 Qwen3_5ForConditionalGeneration，Transformers5.12.1，config最大262144 tokens，实际部署视显存。未拉取巨量权重，未推理。
- **HF 数据核验：** revision `a785530317ffe23dceb8542e2a909241446f4ca2` non-gated，169文件，55,481,629,880 bytes。卡片与 manifest 描述7训练配置共27011 fragments、399441 unique image byte sequences（含历史/JSON/XML重用，不是独立轨迹）；stage2_kimi_json 为2279 fragments；Stage1仅sim子集、真实及通用部分不含；配置之间 validation 不独立，来源许可逐项核对；卡片没有 blanket license。未下载Parquet或抽验哈希。
- **模型卡与论文表差异：** HF card 359/400、823/999、125/239 (1307/1638)，排除2次context compression failure；paper 354/400、820/1000、128/240 (1302/1640)，论文主表中180个Pro失败含6次context compression。不可用模型卡补写论文本次成绩。

## 映射

- [η₀](../../wiki/entities/paper-eta0.md)
- [ETA 旧范式](../../wiki/entities/paper-agentic-2608-03924.md)
