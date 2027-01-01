# Meta-Infer v1.0.0：官方技术文档与代码核验

- **类型：** repo
- **项目：** https://github.com/Meta-Stone-AI/Meta-Infer
- **版本：** v1.0.0，固定提交 `22c49927ccaa8f9a0e59da2b5421b778173a9490`（2026-12-31）
- **入库日期：** 2027-01-01
- **代码：** 公开，Apache-2.0；第三方组件另见 NOTICE，源码包不附模型检查点。
- **核对范围：** 固定版本 README 全文（包括三组评测及八种 profile）、CHANGELOG、官方 docs 索引、Quickstart、依赖、Routing、Optimizations、KV Cache Layout、DeepSeek/GLM Flash 参考、Validation 和 benchmark 诊断说明全文；源码入口 `metainfer/__main__.py`、`plan.py`、`serving.py`、`overlay.py`、`worker.py`、`hardware.py`、`engine/sglang/{command,plan}.py` 和 `mi_runtime/layout.py` 的核心路径、模型识别规则与 CPU 测试入口。未逐行审核全部 559 个 patch 或 45 个 CUDA/C++ 文件，不等于完整 GPU 集群复现。
- **通读：** 已完成

## 一手资料

- [官方 README（固定版本）](https://github.com/Meta-Stone-AI/Meta-Infer/blob/22c49927ccaa8f9a0e59da2b5421b778173a9490/README.md)
- [发布版本说明](https://github.com/Meta-Stone-AI/Meta-Infer/blob/22c49927ccaa8f9a0e59da2b5421b778173a9490/CHANGELOG.md)
- [部署与路由](https://github.com/Meta-Stone-AI/Meta-Infer/blob/22c49927ccaa8f9a0e59da2b5421b778173a9490/docs/deployment/routing.md)
- [各模型的优化实现索引](https://github.com/Meta-Stone-AI/Meta-Infer/blob/22c49927ccaa8f9a0e59da2b5421b778173a9490/docs/reference/optimizations.md)
- [KV 布局](https://github.com/Meta-Stone-AI/Meta-Infer/blob/22c49927ccaa8f9a0e59da2b5421b778173a9490/docs/reference/kv-cache-layout.md)
- [部署依赖](https://github.com/Meta-Stone-AI/Meta-Infer/blob/22c49927ccaa8f9a0e59da2b5421b778173a9490/docs/getting-started/dependencies.md)
- [验证阶梯](https://github.com/Meta-Stone-AI/Meta-Infer/blob/22c49927ccaa8f9a0e59da2b5421b778173a9490/docs/developer-guide/validation.md)
- [benchmark 诊断工具的计量边界](https://github.com/Meta-Stone-AI/Meta-Infer/blob/22c49927ccaa8f9a0e59da2b5421b778173a9490/benchmarks/README.md)
- [CLI 启动入口](https://github.com/Meta-Stone-AI/Meta-Infer/blob/22c49927ccaa8f9a0e59da2b5421b778173a9490/metainfer/__main__.py) · [计划解析](https://github.com/Meta-Stone-AI/Meta-Infer/blob/22c49927ccaa8f9a0e59da2b5421b778173a9490/metainfer/plan.py) · [容器 overlay](https://github.com/Meta-Stone-AI/Meta-Infer/blob/22c49927ccaa8f9a0e59da2b5421b778173a9490/metainfer/overlay.py) · [CPU KV 布局参考](https://github.com/Meta-Stone-AI/Meta-Infer/blob/22c49927ccaa8f9a0e59da2b5421b778173a9490/mi_runtime/layout.py)
- [许可证](https://github.com/Meta-Stone-AI/Meta-Infer/blob/22c49927ccaa8f9a0e59da2b5421b778173a9490/LICENSE)

## 事实摘录与验证

- MetaStone 的初版引擎针对 PCIe 连接的 NVIDIA SM120，多模型统一镜像，基础 SGLang v1.0.0（168f85b3）而性能对照为经最小补丁对齐的 v1.0.1；GLM-5.4 单独运行时。
- 优化相互配合：低比特矩阵运算/通信、按形状分派专家与 attention kernel、压缩 KV、上下文并行、推测解码以及图执行。收益随模型、角色、并发及缓存状态改变，不可相乘。
- 官方真实编码 Agent 请求回放使用六个延迟 SLO：TTFT P50/P75/P90/P99 分别低于 4/8/12/30 秒，TPOT P50/P99 低于 18.18/40 ms。等根会话并发吞吐 1.66–2.79 倍；GLM-5.3 最大达标 73.2→530.6 tok/s；DeepSeek-V4.1-Flash 389.6→990.3 tok/s。Step-5 和 GLM-5.3-Flash 的对照未全部达标，不是严格 goodput 比值。
- GLM-5.3 通信感知 QAD 的作者 12 基准宏平均 66.81→67.86，24,298 题，10/12 提升；GPQA-Diamond 和 AdvancedIF 下降。QAD 不是任意 checkpoint 使用 INT8 通信即可得到的质量增益。
- 实际源检出后运行 `make test`：229 项测试，223 通过、6 跳过（缺上游重放依赖）；HY4 decode、Step5 router 和未知 checkpoint 的 native fallback 三个 `--dry-run` 通过；未加载权重、编译 GPU kernel、构建镜像或进行八卡/24 卡与 RDMA 服务评测。
- 公开诊断只顺序发合成请求、保留缓存，记录可见内容 TTFT 和总耗时；SSE chunk 可含多个 token，不能据此重现整套线上 TPOT 或聚合吞吐数据。原 README 的集群表为作者报告，未发现完整真实编码 Agent trace 与逐请求原始日志随仓库提供。

## 对 Wiki 的映射

- [Meta-Infer](../../wiki/entities/meta-infer.md)
