# AutoKernel DeepSeek-V4.1-Flash-4P4D 官方仓库核验

- **类型：** repo（官方代码、部署文档、基准原始归档）
- **项目：** https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d
- **入库日期：** 2026-12-23
- **版本：** commit `4aaa869f6602bab0a4d872414565f67b68a03255`；官方仓库 Apache-2.0，底座 DeepSeek DeepInfer，第三方依赖和权重许可分别核验。
- **核对范围：** 完整阅读中英文 README、B200/950DT 平台 README 和 HARDWARE、镜像 README、两个平台的 examples、YoCo、eval 与 CONTRIBUTING 文档；核对实际 benchmark 入口、worker 控制路径、调度器、bridge、模型的 YoCo 边界/consumer tail 入口与 CPU 检查，读在线/离线结果说明、汇总、审计条件。未逐文件审计继承的 DeepInfer 与外部依赖源码，未取得完整模型权重和逐请求实测日志；没有独立论文或项目站点链接获证。
- **通读：** 已完成
- **验证：** Python 3.12.16 环境真实执行 `python3 images/check_cpu.py` 成功：B200 arrival/capacity assertions，950DT adaptive scheduler 6 个单元测试，两平台 CLI `--dry-run --dummy` 通过；仅 CPU 规划/调度与入场账本，无 GPU/NPU 性能测试。

## 一手资料

- [b200/docs/HARDWARE.md](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/b200/docs/HARDWARE.md)
- [dt950/docs/HARDWARE.md](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/dt950/docs/HARDWARE.md)
- [README.md](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/README.md)
- [README.zh-CN.md](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/README.zh-CN.md)
- [LICENSE](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/LICENSE)
- [NOTICE](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/NOTICE)
- [b200/README.md](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/b200/README.md)
- [dt950/README.md](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/dt950/README.md)
- [images/b200/README.md](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/images/b200/README.md)
- [images/check_cpu.py](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/images/check_cpu.py)
- [b200/benchmarks/run_b200_bench.py](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/b200/benchmarks/run_b200_bench.py)
- [b200/benchmarks/_b200_worker.py](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/b200/benchmarks/_b200_worker.py)
- [b200/deepinfer/disagg/adaptive_scheduler.py](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/b200/deepinfer/disagg/adaptive_scheduler.py)
- [b200/deepinfer/disagg/nvlink_ipc_bridge.py](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/b200/deepinfer/disagg/nvlink_ipc_bridge.py)
- [b200/deepinfer/model_executor/models/deepseek.py](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/b200/deepinfer/model_executor/models/deepseek.py)
- [b200/results/audit/audit_4p4d_all.json](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/b200/results/audit/audit_4p4d_all.json)
- [dt950/benchmarks/run_dt950_bench.py](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/dt950/benchmarks/run_dt950_bench.py)
- [dt950/benchmarks/_dt950_worker.py](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/dt950/benchmarks/_dt950_worker.py)
- [dt950/deepinfer/disagg/adaptive_scheduler.py](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/dt950/deepinfer/disagg/adaptive_scheduler.py)
- [dt950/deepinfer/disagg/hccl_bridge.py](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/dt950/deepinfer/disagg/hccl_bridge.py)
- [dt950/results/offline/summary.json](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/dt950/results/offline/summary.json)
- [dt950/results/online/summary.json](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/dt950/results/online/summary.json)
- [b200/examples/README.md](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/b200/examples/README.md)
- [b200/examples/yoco/README.md](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/b200/examples/yoco/README.md)
- [b200/eval/README.md](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/b200/eval/README.md)
- [b200/CONTRIBUTING.md](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/b200/CONTRIBUTING.md)
- [dt950/examples/README.md](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/dt950/examples/README.md)
- [dt950/examples/yoco/README.md](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/dt950/examples/yoco/README.md)
- [dt950/eval/README.md](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/dt950/eval/README.md)
- [dt950/CONTRIBUTING.md](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/blob/4aaa869f6602bab0a4d872414565f67b68a03255/dt950/CONTRIBUTING.md)

## 原始指标及可复现边界

- B200 512 输出的在线最高达标负载 62→86 QPS；各配置峰值 goodput 54.13→68.28 req/s。不同负载点不可混同；86 QPS 达标率 91.36%，goodput 62.56 req/s，作者峰值出现在 78 QPS。离线 dual-SLA100 每 GPU 聚合 3161.05→4438.02 tokens/s，并发 320→448。128 输出另外测试 68.82→83.95 req/s，条件不同。
- 950DT 128 输出每点 1000 个请求，750/250 ShareGPT/LongBench，平均输入 4241 tokens。最高满足 90% SLO 的负载 3.8→13 QPS 时 goodput 3.64→12.22 req/s；若比较不设达标率门槛的峰值，则 5.88→12.22 req/s（2.08×），不是 3.36×。同 10 QPS 达标 609→995/1000，TTFT 违规 391→0；单请求 decode 中位数 122.45→62.49 tok/s。离线 dual-SLA55 并发 23→39，单卡聚合 149.21→188.30 tokens/s。
- 950DT 微测：4K input 直接设备 handoff 0.75 ms 相对 host SHM 22.43 ms，仅 3 个 rank0 token 比对；内存共享后四 NPU KV 容量 9414→49426 blocks（非服务 throughput），4P 权重占 38.34 GiB / 4D 78.66 GiB（非峰值运行内存）。
- B200 token parity greedy：3000 请求、128 输出、192 并发，首 token 97.70%，前 4 token prefix 92.47%。eval 文档的 AIME/HLE/GPQA Pass@1 不等于 4P4D 的准确率等价证明。examples throughput 的假设性接受率也不等同于真实 speculative 接受率。
- B200 镜像 digest `sha256:aabbbc3ef2da62fe995c6e2e1cafbecc0fe96774a7496a5ba7ebfe5e18324b32`；950DT 镜像 digest `sha256:5a09b35dba887c194645afe19493319e29824336568d16f07161cc465bf49e35`。文档区分镜像验证与历史八卡 benchmark，未复现新镜像八卡；B200 NCCL 2.32.3 依赖覆盖需核对驱动与通信。
- 代码依据：P 的 `forward_producer_prefill` 会执行前层和 YoCo boundary KV，B200 `push_round` 专用流同步以后再发送 metadata；D `materialize_and_gather` → `forward_consumer_tail` → `execute_sample` → `execute_main_model`（随后增量 decode）→ `post_process`，完成才将 slot 放回队列；950DT 采用 `HcclBatchSendRecv`，不是 CUDA IPC。
- 软件目标是单节点八张 B200 或八张 950DT，专用 benchmark CLI 与实际请求记录，不是已验证的通用 OpenAI API 服务，也不支持据此声称跨平台质量等价或机器人实时性能。

## 对 Wiki 的映射

- [AutoKernel DeepSeek-V4.1-Flash 4P4D](../../wiki/entities/autokernel-deepseek-v41-flash-4p4d.md)
