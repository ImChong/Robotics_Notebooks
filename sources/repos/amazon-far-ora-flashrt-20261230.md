# Amazon FAR Ora + FlashRT：官方后端接入与社区 Thor 运行核查

- **原文：** [Ora 官方 README](https://github.com/amazon-far/Ora/tree/edfbb63d40c59485881d1b31450fa4d9b0e82d81)（提交 2026-12-29 20:04 UTC），[FlashRT 后端指南](https://github.com/amazon-far/Ora/blob/edfbb63d40c59485881d1b31450fa4d9b0e82d81/serving/flashrt/README.md)；[FlashRT Thor 文档](https://github.com/flashrt-project/FlashRT/blob/49eb12c8d75edc12bad659555a7efb5fce501c29/docs/ora_thor_sm110.md)。
- **通读：** 已完成
- **核查范围：** 逐节读 Ora 官方 README、`serving/flashrt/README.md`、`run.sh`、`serve.py`、`envs/flashrt/sources.env`；读 FlashRT Thor 指南全文、`OraTorchFrontendThor`、`OraThor`、`ThorAttnBackendOra`、CPU 注册测试、Nexus 固定 `targets.py`。FlashRT 2026-12-30 主分支 `41846094` 的 Thor 指南文本与 Ora pin 完全一致；实现片段核对该主分支，未通读与部署无关的全部 FlashRT 内核/测试。未下载大模型，未运行 GPU、仿真或真机。此前官网原始正文和官方模型入口已在[既有归档](amazon-far-ora-roma.md)记录；本次官网机器抽取为空，不宣称重新通读网页渲染内容。
- **对应节点：** [Amazon FAR Ora](../../wiki/entities/amazon-far-ora-roma.md)。

## 固定版本与开放性

- Ora 官方仓库 `edfbb63d40c59485881d1b31450fa4d9b0e82d81` 的 [sources.env](https://github.com/amazon-far/Ora/blob/edfbb63d40c59485881d1b31450fa4d9b0e82d81/envs/flashrt/sources.env) 固定 FlashRT `49eb12c8d75edc12bad659555a7efb5fce501c29`，FlashRT-Nexus `e3a79cf93d13254560b4f42cbacf8ed9d1d95c01`，Thor CUTLASS headers `da5e086dab31d63815acafdac9a9c5893b1c69e2`。官方源码和六组 policy/drafter 发布的权重 Apache-2.0；FlashRT 代码同为 Apache-2.0。CUDA、CUTLASS、FA4 等依赖按上游许可。在 2026-12-30 该固定 README 的训练、RL 和技术报告入口均仍待发布；2027-01-02 已补充 [Ora 正式论文 v1](../papers/ora_arxiv_2612_49210.md)，无需把旧 README 当作论文未发布的当前证据。
- 官方接口 `scripts/playground_setup.sh --flashrt` 下载固定量化权重与锁定代码，在本机编译对应 hybrid library；`scripts/playground.sh --engine flashrt` 或 `serving/flashrt/run.sh` 启动。指南要求 CUDA 13 toolkit 与兼容驱动。
- `run.sh`→`serve.py` 校验 GPU compute capability、checkpoint 格式/完整性、上下文和锁定的组件，调 `runpy.run_path` 执行 Nexus 的 server 入口。后端的会话调度、模型选择在 Nexus，算子在 FlashRT；协议仍由 Ora 自己的 streaming server 提供。相同观测有提前计算复用；不相同则恢复 episode state 后重新执行。
- [Nexus 固定 targets.py](https://github.com/LiangSu8899/FlashRT-Nexus/blob/e3a79cf93d13254560b4f42cbacf8ed9d1d95c01/examples/ora_robot/targets.py) 以 GPU 架构查表：SM120 mixed（RTX 5090/RTX PRO 6000 Blackwell 官方已测）、SM110 mixed（Thor）、SM90 FP8/mixed（H100,H200）、SM80 mixed（A100,A800）；mixed 为 NVFP4 policy+drafter 对，BF16 不服务。其他 SM 明确拒绝，不把相近型号或仅同代的 GPU 视作已支持。抽取该无第三方依赖的文件内存执行，7 个 CPU 断言通过（4 个支持架构查表及 3 个不支持架构 SM86、89、100 的拒绝）。未执行 GPU 模型。
- FlashRT Thor 前端 `flash_rt/frontends/torch/ora_thor.py` 输入 top/left/right 三相机及 20 维状态；`infer`→`observe`→`think_spec` 或 `think`→`act` 后 FSQ 解码 5×20 连续动作，task done 返回 None；主模型 `pipeline_thor.py` 基于 `OraRtx`，加载 Thor 算子、FA4（无静默回退）、固定缓存和 CUDA graphs。默认 NVFP4 副本仅用于 action 范围，预填充和推理文本继续 FP8，切换算术并非全路径逐位精确。

## Thor 测量与边界（作者/社区报告）

同 Jetson AGX Thor MAXN、1575 MHz，官方 NVFP4 混合 checkpoint + DFlash2-NVFP4，三路 450×600 相机，60 块单任务实时钟 `count_one_into_opaque_box` 种子0。官方 TensorRT-LLM 有 SM110 补丁。官方→FlashRT p50/p95/p99 420/423/978→164/174/429 ms；exact FP8（动作部分不改成 NVFP4）217/220/540 ms。首个推理请求 1497→827 ms，300 个 30 Hz 动作的理想 10 s 播放实际 28→13 s；迟到 60/60→59/60。五步动作块名义 166.7 ms，提前一帧请求后 133.3 ms，文档明确两者均不能队列持续填满。164 ms 是客户端动作请求，不是电机延迟。复算 p50 420/164=2.56 倍，迟到比 59/60=98.3%。

同种子同 context 16384，另有六任务 lockstep 仿真 10/16→11/16；无真机结果，不与实时钟测试混作一组。仿真同板持续运行约两分钟触发 72°C 热保护，较长推理可能 context full。分阶段服务器端（~2K context）视觉 24.9 ms、prefill 58.8 ms、动作 71.5 ms（~155 ms 总步）；exact FP8 动作 84.1 ms，步 ~168 ms。24 个 teacher-forced probe 比较官方/FlashRT，action-slot KL 0.062、reasoning top-1 94.7%、KL 0.025；官方自身视觉微扰对照分别 0.066、94.3%、0.022，非逐位相等证明，不能外推任务可靠性。

官方 FlashRT 文档也列 RTX 5090 等单卡对照（同 checkpoint / 任务条件）：5090 实时钟仿真 p50 95.1→51.2 ms，11/15 对 9/15；H200 的 lockstep p50 92.4→47.2 ms、同为12/15，时钟不可混读；虚拟多机器人另用每 166.7 ms 发一块、101.3 ms 到时窗口的协议，不等于物理机器人。Thor 官方仍明确只能以更慢工位节拍服务一个机器人。RTX 5090 默认 131072 context 一机器人 19.5 GiB、两机器人 27.6 GiB；不能以 8GB GPU 推断可用性。测试结果为项目自报，此次只做源码与算术核查。

- **后续阅读：** [官方 FlashRT 用法](https://github.com/amazon-far/Ora/blob/edfbb63d40c59485881d1b31450fa4d9b0e82d81/serving/flashrt/README.md) · [社区原始 Thor 报告](https://github.com/flashrt-project/FlashRT/blob/49eb12c8d75edc12bad659555a7efb5fce501c29/docs/ora_thor_sm110.md) · [FlashRT 源码](https://github.com/flashrt-project/FlashRT/tree/49eb12c8d75edc12bad659555a7efb5fce501c29)。
