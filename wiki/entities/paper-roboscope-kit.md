---
type: entity
project_id: roboscope-kit
tags:
  - paper
  - benchmark
  - evaluation
  - sjtu
status: complete
updated: 2027-01-02
arxiv: "2611.03850"
project: https://mint-sjtu.github.io/RoboScope-Kit/
code: https://github.com/MINT-SJTU/RoboScope-Kit
original:
  - ../../sources/papers/roboscope_kit_arxiv_2611_03850.md
related:
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../overview/embodied-station-2026-11-04-57-papers-technology-map.md
  - ../overview/hub-embodied-eval-benchmark.md
  - ../overview/embodied-station-2026-11-05-43-papers-technology-map.md
sources:
  - ../../sources/papers/roboscope_kit_arxiv_2611_03850.md
  - ../../sources/sites/roboscope-kit.md
  - ../../sources/repos/roboscope-kit.md
  - ../../sources/blogs/wechat_embodied_station_57_papers_da_reward_model_failure_2026-11-04.md
  - ../../sources/blogs/wechat_embodied_station_43_papers_grasp_mesa_airoa_2026-11-05.md
summary: "RoboScope Kit（arXiv:2611.03850）：把仿真工作进程与策略副本分池调度，并减少动作块之间无用的渲染；重点是保持原基准评分规则，比较加速时需同时注明硬件与并发配置。"
authors:
  - "Deng-Ke Wu"
  - "Yifan Jin"
  - "Yida Yang"
  - "Lei Qian"
  - "Zhaoye Zhou"
  - "Hongru Zhang"
  - "Kai Ye"
  - "Shuyuan Hu"
  - "Yiran Mao"
  - "Zewei Ye"
  - "Bo Zhao"
---

# RoboScope Kit: Unified Interfaces for Fast and Scalable Embodied-AI Evaluation / 快速可扩展具身评测的统一接口

> 署名核对（2027-01-02）：[arXiv:2611.03850v2 作者元数据](https://arxiv.org/abs/2611.03850v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

RoboScope Kit 在保留原生基准评测协议的前提下，用统一 Policy 接口、独立的仿真与模型进程池以及按需渲染，缩短固定检查点的仿真评测时间。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLA | Vision-Language-Action | 视觉语言动作模型 |
| MPS | Multi-Process Service | NVIDIA CUDA 多进程并发服务 |
| RPC | Remote Procedure Call | 进程之间的观测与动作请求 |
| OOM | Out of Memory | 资源不足导致的内存或显存错误 |

## 核心信息

| 项 | 内容 |
|---|---|
| 主论文 | arXiv:2611.03850v1，2026-11-02；核对正文 1–8 与附录 A–E |
| 机构 | 上海交通大学人工智能学院；作者另有中南大学、同济大学、上海科技大学、中国农业科学院、南京大学联合署名 |
| 官方代码 | MINT-SJTU/RoboScope-Kit，Apache-2.0，已开源 |
| 研究团队 | [MINT 实验室（Machine Intelligence and Interaction Lab @ SJTU）](https://mint-sjtu.github.io/) |
| 安装与导入 | `python -m pip install roboscope-kit`；Python ≥3.11；模块名 `roboscope_kit` |
| 源码核对版本 | `44fa1adb934456c40df809a7baad27152182488d`；与论文历史实验构建分开记录 |
| 评测模型 | LIBERO：StarVLA/Qwen2.5-VL-OFT-LIBERO-4in1；RoboTwin：StarVLA/Qwen3-VL-OFT-Robotwin2 |

## 为什么重要

同一模型接入多个基准时，重复编写预处理、动作接口与评测循环很容易改变协议。统一模型边界减少接入重复；独立设置仿真进程数 K 和模型副本数 g，可以用多个仿真器填补推理 GPU 的空闲时间，同时避免每个仿真器复制模型。

## 核心机制

- **接口契约**：Policy 保留模型自己的预处理、反归一化及动作语义；声明特征、动作块长度、观测步幅和支持的 suite。运行前检查契约，运行中检查形状、类型。统一命名不意味着所有模型自动适配所有基准。
- **分池调度**：K 个 simulator workers 与 g 个 Policy replicas 在独立环境和进程运行，通过本机 Unix socket 交换观测和动作。状态策略必须用 episode_id 隔离历史。
- **实测并发搜索**：先增 workers，触及吞吐拐点后再加模型副本；短回合测吞吐、CPU、显存及节流，受资源和时间预算约束，失败则保留上一配置。
- **运行时优化**：RoboTwin 重用 SAPIEN Engine/Renderer，移除重复被动力计算；验证过的 seed cache 可跳过专家种子校验。关节位置动作可跳过 cuRobo 初始化；末端动作仍需要规划器。
- **动作块边界观测**：StarVLA RoboTwin 一次输出 16 步动作，仅在需要新观测时渲染；物理推进、执行动作、成功检查仍按原控制频率进行。随机灯光、viewer、视频、点云等会保留逐步观测。
- **结果完整性**：工作项原子领取、完成后幂等发布，汇总前验证 episode keys、seed、覆盖与重复；跨实例采用确定性分片后合并。

## 流程总览

```mermaid
flowchart TD
    A["模型 Policy 与原生基准 adapter"] --> B["契约校验与固定回合清单"]
    B --> C["探测并选择 K 个 workers 与 g 个 replicas"]
    C --> D["工作项队列"]
    D --> E["仿真 workers：按需渲染与物理推进"]
    E -->|"观测与 episode_id"| F["Policy replicas：模型推理"]
    F -->|"动作块"| E
    E --> G["终止记录与完成工作项"]
    G --> H["覆盖和 seed 校验、原生指标汇总"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant C as benchmark.cli
    participant R as ParallelBenchmarkRuntime
    participant W as robotwin.worker
    participant L as RoboTwin launcher
    participant P as Policy replica
    C->>C: main / _run_evaluation：固定配置或 run_autotune
    C->>R: _run_with_pool / run_workers
    R->>P: 启动模型副本、加载与校验契约
    R->>W: 启动 WorkerLoop 与 WorkQueue
    W->>W: claim 工作项、run_task
    W->>L: 运行原生评测 session 或子进程
    L->>P: reset：episode_id
    loop 动作块边界
        L->>P: ModelClient.step：act 请求、当前观测
        P-->>L: action_chunk
        L->>L: 缓存并逐步执行动作、按需更新观测
    end
    L->>P: end_episode
    L-->>W: 原生回合结果
    W->>W: queue.complete
    R->>R: 检查完整性、benchmark.aggregate
    R-->>C: official_result 与运行记录
```

已核对 `runtime/benchmark/__main__.py`、`cli.py`、`orchestrator.py`、`worker.py`，`runtime/benchmarks/robotwin/worker.py` 以及 `benchmarks/robotwin/roboscope_robotwin_launcher.py`。具体入口、版本链接见[源码归档](../../sources/repos/roboscope-kit.md)。这是源码阅读结果，未在本环境运行 GPU 评测。

## 实验与评测

均为作者报告；不是本次独立复现。所有 GPU 为 **48 GiB RTX 4090**，不可默认套用于普通 24 GB 4090。

| 工作负载与配置 | 正式评测耗时 | 读法 |
|---|---:|---|
| RoboTwin Easy，500 回合，单卡 K1/g1、stride 1 | 21,582 s，359.7 min | 三次运行均值；这是 RoboScope 单 worker 基线，已含部分运行时优化 |
| 同任务，四卡、80 核，K4/g4、stride 1 | 5,934 s，98.9 min | 三次运行；单纯多卡约 3.64 倍 |
| 同硬件，K16/g4、stride 1 | 3,951 s | 一次运行 |
| 同硬件，K16/g4、stride 16、每项 2 回合及 clutter cache | 862 s，约 14.4 min | 一次运行；相对单卡 **25.04 倍**，相对同四卡 K4/g4 **6.88 倍** |
| LIBERO-Long，500 回合，单卡 K12/g3，MPS 关 | 中位数 671 s | 相对官方 StarVLA 4.45 倍、RLinf 2.78 倍、vla-eval 1.52 倍 |
| LIBERO-Long，单卡 K16/g4，MPS 开 | 中位数 485 s | 分别 6.16、3.85、2.10 倍；含搜索端到端约 997 s，对官方约 3.02 倍 |

出处：论文 §5 与表 8–10、16–17。25.04 倍来自未舍入秒数，不能直接用两项已舍入分钟数推导所有有效位。

**一致性边界**：最快 RoboTwin 运行成功 231/500、动作总步数 211,220；与三次单卡基线的所有 500 回合键、成败和终止步一致，OOM/worker failure 为 0/0。不能推广为所有并发配置都完全一致：LIBERO Search 和 Search+MPS 的逐回合成功一致率分别是 97.9% 与 96.5%，作者以 ±2 个百分点的成功率等效区间判定等效。

**计时边界**：正式评测排除初始化、搜索/离线调参与清理；862 s 优化运行端到端 928 s。LIBERO 的约 504–506 s 搜索开销不可遗漏，短任务可能不划算。跨系统对比使用不同主机/同型号 GPU 配置；RLinf 的 LIBERO 路径存在动作采样差异（附录 B.3），不能将其结果解释成严格相同的确定性推理。

## 与其他工作对比

依据论文 §6 Related Work 的定位；加速倍数取自上文「实验与评测」表，均为作者报告。

| 对象 | 它解决什么 | RoboScope Kit 的差异 |
|---|---|---|
| 原生评测脚本（OpenVLA、StarVLA 官方评测） | 任务选择、reset 与模型推理、终止、计分耦合在同一评测循环 | 模型边界统一为 Policy，基准专属 rollout 逻辑留在 adapter；LIBERO-Long 相对官方 StarVLA 4.45 倍（MPS 关）/ 6.16 倍（MPS 开） |
| vla-eval | 跨基准批量并行评测 VLA | 同为「一次接入」目标；RoboScope 另加分开定规模的 worker / replica 池、实测并发搜索和观测步幅声明；LIBERO-Long 1.52 / 2.10 倍 |
| [RLinf](paper-rlinf-vla.md) | 具身模型强化学习基础设施，含并行环境评测 | LIBERO 路径存在动作采样差异（附录 B.3），对比不是严格相同的确定性推理 |
| [XPolicyLab](xpolicylab.md) | 公共观测 / 动作 / 轨迹 schema + client/server，N 个策略与 M 个环境只需 O(N+M) 次集成 | 共享 integrate-once 目标；RoboScope 侧重评测速度所需的进程池与运行时优化 |
| [RoboDojo](robodojo.md) | 在 Isaac Sim 中做异构并行仿真评测 | RoboScope 不替换仿真引擎，而是围绕现有基准运行时调度 |
| Isaac Gym / ManiSkill3 / EnvPool | GPU 并行仿真与渲染，或并行执行引擎 | 与这些引擎互补：协调独立的仿真进程与模型副本 |
| SEED RL / Sample Factory | 把推理移入批量加速器 worker，服务训练采样吞吐 | 同样分离环境与推理，但目标是固定检查点下完整、可复现的回合记录 |
| Gymnasium | 标准化环境边界 | RoboScope 标准化互补的模型边界 |

## 结论

该项目主要改善评测基础设施的效率；25.04 倍是特定任务、硬件扩容与运行时优化共同产生的结果。

1. 预算有限时先对比同硬件收益，四卡 RoboTwin 的 6.88 倍比标题数字更适合做软件选型依据。
2. 同时报正式评测、搜索与端到端耗时；重复 checkpoint 评测可考虑固定已验证配置。
3. 固定 manifest、seed、检查点及预处理版本，再检查逐回合成败和终止步。
4. 动作块之间少渲染仅适用于策略明确不读取的观测，不能降低物理或成功判定频率。
5. 最快 RoboTwin 配置仅报告一次运行，跨策略、基准、硬件的性能须重新测量。

## 开源能力扩展与最小运行链（2026-11-21 核对；非论文 v1 的实验范围）

**版本分离**：论文 v1（2026-11-02）报告六类 benchmark family 及固定硬件上的 StarVLA 结果。上游仓库 [README](https://github.com/MINT-SJTU/RoboScope-Kit/blob/1b17df6fa3ad96149d4c6e16781df570a22bdcd8/README.md) 在本次核对时已列出 **12 个独立基准条目**：LIBERO、LIBERO-Plus、LIBERO-Pro、RoboTwin、RoboDojo、RoboCasa GR-1 Tabletop、RoboCasa365、CALVIN、MetaWorld、RLBench、robomimic、SimplerEnv。这里统计的是 README 的条目而非论文所称的 family，**不能把后续适配宣称为论文中已实测的加速结果**。

| 当前官方公开入口 | 可执行范围与限定 |
|---|---|
| [PyPI 包与使用指南](https://github.com/MINT-SJTU/RoboScope-Kit/blob/1b17df6fa3ad96149d4c6e16781df570a22bdcd8/packages/roboscope-kit/README.md) | Python ≥3.11；安装包为 `roboscope-kit`，导入 `roboscope_kit`。旧 `roboscope-inference-sdk`（≤0.7.0b77）在 0.8.0b1 起改名，**无兼容导入别名** |
| 扩展的 benchmark adapter | LIBERO-Pro：16 个单扰动 suite；RLBench：`peract_18`（**不是** RLBench 全量）；robomimic：`ph_low_dim`；RoboCasa365：`target50` / `atomic_seen` / `composite_seen` / `composite_unseen`；SimplerEnv：三种官方列明 profile |
| 现成 Policy 示例 | `examples/starvla/`、`openvla/`、`xvla/`、`xpolicylab/`、`peract/`、`robocasa365_diffusion/`、`robomimic/`、`rt1/`；各自只对 README 列出的 checkpoint、任务与接口范围负责 |
| 评测完整性 | 需分别提供 Policy 程序与 `roboscope-policy.json`（`schema_version: 2`）、所选基准的 `benchmark-manifest.json`、本地 checkpoint；`--quick-test` 以单 worker / 单 server 做短的**真实评测**；`--self-test` 检查基准运行时，不加载用户 Policy |
| 调参和结果目录 | 自动探索 K/g 会消耗真实试跑时间；相同版本、manifest、checkpoint 与硬件条件下可复用 run cache；固定参数须成对设置 `--concurrency K --replicas G`。每次正常评测使用新的或空的 `--output-dir`，已有结果文件**不会自动断点续跑** |

按官方 README 的最小 LIBERO 路径（把示意路径替换为真实文件，且先自行编写 Policy）：

```bash
python -m pip install roboscope-kit
# 在上游仓库检出目录内，另行安装基准环境与资产
benchmarks/libero/build-runtime.sh /sim/libero
python -m roboscope_kit.runtime.benchmark \
  --benchmark libero --suite libero_10 \
  --checkpoint-source /models/my-checkpoint \
  --benchmark-manifest /sim/libero/benchmark-manifest.json \
  --policy-config /path/to/roboscope-policy.json \
  --output-dir /runs/libero_10 --quick-test
```

`pip install` **只安装 Kit 的 Python 包**，不包含仿真器、数据、模型权重或完整 GPU 环境；官方说明真实评测需要 Linux x86_64、GPU 与联网。上述是经 README 核验的使用步骤，**本次未安装依赖，也未运行 GPU 仿真与测速**。新增基准与模型示例的确切覆盖请以固定版本上游 README 为准。

## 工程实践

官方 quick start：Python ≥3.11，`pip install roboscope-kit`；先用各基准 `build-runtime.sh` 构建固定依赖，再用 `python -m roboscope_kit.runtime.benchmark` 指定 benchmark、suite、checkpoint、manifest、policy config 和输出目录。先 `--quick-test` 验证真实短评测，再选择自动或固定 `--concurrency`、`--replicas`；MPS 另加 `--cuda-mps`。

开源状态已更新为 **代码已开源，Apache-2.0**。PyPI 包不内置全部基准仿真器、数据、检查点与资产，需按上游协议另行获取；本工具没有独立发布新训练数据集。当前源码支持范围已多于论文的六类适配器，版本变化不能混写成论文实验范围。

## 局限与风险

- 性能测量主要集中于 StarVLA 的 LIBERO-Long 和 RoboTwin Easy，跨实例展示是 MetaWorld MT50；不证明其他模型同样加速。
- 48 GiB 显存、CPU 配额、任务划分和模型副本数都会影响可行配置；本机不能直接照抄最优 K/g。
- 论文的故障恢复按工作项重放；论文与当前源码可能有行为差异，实际恢复范围以固定版本实现为准。

## 关联页面

- [机器人操作](../tasks/manipulation.md) — 对照操作基准中的任务和评分口径，区分仿真吞吐提升与策略能力变化。
- [仿真评测基础设施](../concepts/simulation-evaluation-infrastructure.md)
- [VLA 方法](../methods/vla.md)
- [具身评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)
- [具身模型测评纵深路线 · Stage 6](../../roadmap/depth-embodied-eval.md)：统一模型接口与评测工程化
- [XPolicyLab](xpolicylab.md)：同为「一次接入、多基准评测」的策略–环境接口
- [RoboDojo](robodojo.md)：Isaac Sim 异构并行仿真评测

## 参考来源

- [论文全文与核对记录](../../sources/papers/roboscope_kit_arxiv_2611_03850.md)
- [官方项目页核查](../../sources/sites/roboscope-kit.md)
- [官方源码与入口](../../sources/repos/roboscope-kit.md)

## 推荐继续阅读

- [论文 v1 全文](https://arxiv.org/html/2611.03850v1)
- [官方使用指南](https://github.com/MINT-SJTU/RoboScope-Kit/blob/main/packages/roboscope-kit/README.md)
