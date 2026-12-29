---
type: entity
project_id: lingbot-robotwin-posttrain
code: https://github.com/liuforge/lingbot-robotwin-posttrain
tags: [vla, post-training, robotwin, open-source, mixed-precision, profiling]
status: complete
updated: 2026-12-29
original:
  - ../../sources/repos/lingbot-robotwin-posttrain.md
sources:
  - ../../sources/repos/lingbot-robotwin-posttrain.md
related:
  - ./lingbot-vla-v2.md
  - ./robotwin.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
summary: "独立工程记录：单 A800 后训练 LingBot-VLA 2.0，消除未来动作查询中的无关图像解码，诊断 BF16 主权重更新被舍入，并以 FP32 主权重、BF16 计算及 CPU 优化器状态分组卸载完成短续训验收。"
---

# 单卡 A800 LingBot-VLA 2.0 × RoboTwin 后训练与有效更新诊断

## 一句话定义

不是新的 VLA 或官方高分 checkpoint，而是独立实践者在有限资源下把训练速度、数值更新、输入输出接口、检查点与真实闭环验收分开诊断的工程代码及配置。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| BF16 | Brain Floating Point 16 | 权重精度与计算精度应分开 |
| FP32 | Floating Point 32 | 以高精度保留小幅连续更新 |
| DCP | Distributed Checkpoint | 分布式参数/优化器等断点 |
| FSDP2 | Fully Sharded Data Parallel 2 | 单 rank 场景只使用模块级混合精度 |
| IPC | Inter-Process Communication | 多 worker 张量共享可能受 /dev/shm 限制 |

## 为什么重要

loss/梯度正常不代表参数有效更新；每步时间下降也不一定吞吐提升。此项目在 6B 模型、80GB 单 GPU 的约束下，把性能和模型效果拆成可查指标。公开实践没有实现高成功率，反而适合逐环节复盘失败。

## 核心信息

| 项 | 内容 |
|---|---|
| 作者 / 许可 | Junyan Liu；独立工程仓 MIT（模型与数据另计） |
| 基础模型 | [LingBot-VLA 2.0](lingbot-vla-v2.md)，约6B，L1 flow matching + visual alignment 教师冻结 |
| 训练/仿真 | [RoboTwin 2.0](robotwin.md) Aloha-AgileX，50任务×50 clean示范，经 LeRobot |
| 硬件 | 作者单卡 A800 80GB；64MiB shm，workers0 |
| 开放形式 | 工程脚本、回归测试、配置与计划；无训练日志、完整上游 trainer、模型权重/该微调 checkpoint 或训练数据。固定 commit 5ee71cc0。 |

## 核心原理与诊断

1. **先列再行。** 未来 50 步仅需动作时，旧路径先索引 Arrow 行再取动作字段，误触无用图像解码；列投影后再按原索引（可包含重复/倒序）取数据。作者固定采样索引逐字段对照，公平输入计时23.80→1.55 s；整步24.04→约7.04 s，即3.4×加速，GPU原先仅计算5.67s。输入段15.35×不同于整步3.4×。
2. **接口一致与 padding mask。** 配置指定 clean50 的统计未真正传入变换器，旧 checkpoint 应用实际训练的 robotwin.json。动作块末尾时间 mask 与关节 mask 一起作用，补齐帧不应算监督；全补齐损失保持有限零。归一化文件/权重/评测环境固定并存 hash。
3. **有效更新检查。** BF16 在约1的量级，相邻可表示数值之间隔远大于1e-5；算出梯度和更新仍可能在写回时消失。对实际20更新日志抓样本并配对CPU replay首步实梯度+Muon momentum，后者仅代表矩阵，不是全模型更新率。
4. **FP32 master + BF16 compute + CPU optimizer states。** world-one FSDP2，模块级 BF16 param compute、FP32 reduce、持久 FP32 主权重和梯度。momentum/Adam moments 在 CPU FP32，按原 Muon 同形状矩阵批次（最多32）和预算轮流 staging GPU 后仍调用原优化器，保持 Newton–Schulz 等数值布局。无单卡参数分片收益，状态传输也占 wall time。
5. **严格提交与验收。** DCP CPU 模板校验完整 optimizer state、组顺序、形状/有限值；完成更新才提交 full-pass 数据覆盖；同目录 staging 再原子改名、校验 HF inventory，恢复自有 checkpoint 时继续匹配 scheduler/data/RNG。

```mermaid
flowchart LR
   A["Clean 示范 / 真实训练归一化"] --> B["Arrow 列投影 + 固定 sampler"]
   B --> C["上游 LingBot trainer<br/>BF16 前后向"]
   C --> D["FP32 主权重及累积梯度"]
   D --> O["原 Muon / AdamW 更新"]
   S["CPU FP32 优化器状态"] <-->|"有界 staging / 写回"| O
   O --> G["真实 update 完成后 commit coverage"]
   G --> K["DCP staged 保存、严格验证、HF 导出"]
   K --> E["固定条件 RoboTwin 闭环<br/>不能用 loss 代替"]
```

## 评测与条件

代表参数首步更新 CPU replay（作者报告，FP32 同时改变主权重和 momentum 精度，非隔离因果）：

| 参数 | BF16 非零更新 | FP32 非零更新 |
|---|---:|---:|
| VLM | 0.519% | 99.932% |
| 动作专家 | 0.203% | 99.848% |
| state proj | 0.045% | 25.384% |
| action proj | 0.033% | 99.775% |
| alignment | 0.0024% | 99.957% |

state 投影含无梯度的填充列；不可推断其余元素均为有效更新或外推全模型。短续训 FP32 runtime 作者报告20步、80个微批有限值，DCP 恢复20→40步及1708张量 HF 导出；修复后整轮闭环没测。

| 评测 | 第一阶段 | 定向第二阶段 |
|---|---:|---:|
| 全50 clean | 572/5000 (11.44%) | 601/5000 (12.02%) |
| 全50 randomized | — | 556/5000 (11.12%) |
| clean 9强任务 | 60.56% | 61.00% |
| clean 41弱任务 | 0.66% | 1.27% |

第一阶段固定配置实际 batch8/峰值lr5e-5，第二阶段 batch16/1e-5，不应把 README 概括参数用于全部阶段。最后一轮 clean/randomized 各5000次。两轮推理 FP32/BF16 及归一化接口不同，+0.58pp 非受控训练改善。配对接口诊断196对、p≈0.26亦不能证明提升。

## 源码运行时序图

依据固定源码 [fp32_training_runtime.py](https://github.com/liuforge/lingbot-robotwin-posttrain/blob/5ee71cc09ad92f7d19f71ac6eaf517043e35f4a1/scripts/project/fp32_training_runtime.py) 与 [optimizer_state_offload.py](https://github.com/liuforge/lingbot-robotwin-posttrain/blob/5ee71cc09ad92f7d19f71ac6eaf517043e35f4a1/scripts/project/optimizer_state_offload.py)，区分实际公开适配层和外部上游 trainer。

```mermaid
sequenceDiagram
    participant C as fp32_training_runtime.py run
    participant T as 上游 trainer.main
    participant D as StrictCPUCheckpointer
    participant L as FullPassLoader
    participant O as OptimizerStateOffload
    participant R as CoverageTracker
    C->>T: 安装 process-local wrappers / FSDP2
    T->>D: load 源 DCP 或完整 own-run DCP
    D->>O: 严格恢复命名 CPU FP32 states
    loop 完整预定 batch
        T->>L: 依据 cursor 读取 strict getdata
        L->>R: 暂存成功 retrieval receipts
        T->>T: BF16 forward/backward，FP32 accumulated grads
        T->>O: 调用 optimizer.step
        O->>O: 按原批次 staging states / 原 optimizer.step / 写回
        O-->>T: 完成优化器更新
        T->>R: commit_update
        opt checkpoint milestone
            T->>D: 按已提交 cursor 写全 DCP
            D->>D: 同目录 rename，核查 HF tensor inventory
        end
    end
```

## 工程实践

- 正式全量计划549787帧、batch16、5个显式尾重复、34362步，**计划不等于实测完成**。断点必须一并保存数据游标、优化器、调度器与随机状态。
- cgroup 内存保护区分可回收的 clean-file 估计和 shmem/dirty/writeback/unevictable；作者一次110GiB 原始门槛误停，回放估计41.5GiB 工作内存。
- 看 samples/s、数据读取耗时、计算/状态传输/optimizer/save 分解、有效参数更新和闭环成功率。作者 batch16→8 时单步16.3→13.5s看似变快，吞吐0.98→0.59样本/s反而下降。
- 本次独立验证：固定归档58/58 Python AST、20/20 YAML 解析；原 helper 合成 full-pass coverage/rollback/恢复、cgroup、McNemar 断言通过；独立 BF16 标量100次小更新仍1.0而 FP32为0.99899864。未运行 GPU/真实 checkpoint/Muon，数值例证不是作者结果复现。

## 局限与风险

脚本依赖外部 LingBot-VLA/RoboTwin 工程、模型、归一化与真实 DCP；固定公开仓缺少这些资产和原始测量、实验日志，部分测试也需要修改后的上游实现。不是完整一键复现。一次单卡短验收不证明所有服务器可运行，更不能外推普通8GB显卡。低成功率不能归因某个单因素；修复后的完整仿真和真机结果未验证。

## 结论

先诊断数据与有效更新、保真恢复，再判断值不值得增加训练轮数；一致的动作接口与闭环对照比孤立 loss 或秒/步更重要。

- 按真实 dtype 观察主权重单次/累积变化；
- 比较配对条件、保存率和 data/compute/optimizer wait；
- 将工具层测试与 GPU 实验、闭环结果分开。

## 关联页面

- [LingBot-VLA 2.0](lingbot-vla-v2.md)：同一基础模型，非此独立实践的官方性能。
- [RoboTwin 2.0](robotwin.md)：官方环境/协议，独立实践训练条件与结果不可混用。
- [VLA](../methods/vla.md)：视觉语言动作接口与执行。
- [模仿学习](../methods/imitation-learning.md)：离线示范学习及目标监督。
- [VLA 纵深路线](../../roadmap/depth-vla.md)：后训练工程归因。

## 参考来源

- [固定工程仓原文与实现核查](../../sources/repos/lingbot-robotwin-posttrain.md)
- [上游 LingBot 2.0](https://github.com/Robbyant/lingbot-vla-v2) · [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)

## 推荐继续阅读

从 [原仓 README](https://github.com/liuforge/lingbot-robotwin-posttrain/blob/5ee71cc09ad92f7d19f71ac6eaf517043e35f4a1/README.md) 的诊断链开始，结合 CPU replay 的范围和真正训练/评测条件。
