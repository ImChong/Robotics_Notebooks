---
type: entity
project_id: nablapo
tags: [paper, humanoid, reinforcement-learning, differentiable-simulation]
status: complete
updated: 2026-12-23
arxiv: "2611.39503"
project: https://sailab.ai/nablapo/
code: https://github.com/sailab-ai/NablaPO
dataset: https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/07ff8845a94d59d4195a8ac04fe918d4e6338239/g1
summary: "NablaPO 通过可微环境计算动作梯度，逐样本裁剪后生成固定目标做多步策略回归，并在 G1 动作跟踪和 DMC/Brax 上评测。"
related:
  - paper-nablamimic.md
  - ../methods/beyondmimic.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/nablapo-2611-39503.md
sources:
  - ../../sources/papers/nablapo-2611-39503.md
  - ../../sources/sites/nablapo.md
  - ../../sources/repos/nablapo.md
  - ../../sources/repos/nablaengine.md
  - ../../sources/datasets/lafan1-g1.md
---

# NablaPO（∇PO）｜通过环境梯度优化策略

## 一句话定义

NablaPO 将短窗回报经可微环境反传为动作梯度，再把逐样本裁剪后的梯度变成固定动作目标，供策略进行多步监督回归。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PPO | Proximal Policy Optimization | 使用标量回报估计策略梯度的对比方法 |
| BPTT | Backpropagation Through Time | 沿闭环仿真时间窗反向传播 |
| VJP | Vector–Jacobian Product | 用输出侧梯度计算状态和动作的输入侧梯度 |
| RMS | Root Mean Square | 将动作目标的位移定标到指定尺度 |
| EMA | Exponential Moving Average | 用策略参数的指数移动平均做评测 |
| DMC | DeepMind Control Suite | 标准连续控制任务套件 |

## 为什么重要

PPO 可以使用仅提供前向仿真的环境。若环境还提供状态转移的导数，NablaPO 能直接利用动作对后续状态与回报的影响。工程难点同时在于压制接触处的梯度离群值、复用昂贵的可微展开，以及提高求解器的前向和反向吞吐。

| 项 | 内容 |
|---|---|
| 机构 | 加州大学戴维斯分校（UC Davis） |
| 论文 | [arXiv:2611.39503v1，2026-11-29](https://arxiv.org/abs/2611.39503v1) |
| 项目关系 | [∇Mimic](paper-nablamimic.md) 有独立早期论文，此处也是 NablaPO 应用于全身跟踪的名称 |

## 核心原理

1. **短窗闭环求导。** 前向采集器建立状态回放，训练从采样起点展开 (H) 步。目标为折扣奖励加窗末 critic 估值。反传经动力学、奖励和状态依赖的策略反馈得到每个样本的动作梯度。跌倒导致的重置切断跨回合梯度，平滑终止惩罚提供跌倒前信号。
2. **逐样本动作梯度裁剪。** 对每个有效梯度向量，按 `min(1, κ × 批次范数中位数 / 样本范数)` 缩放（论文公式另含数值下限，默认 κ=3）。反传可按每个时间步裁剪，窗输出再对全部有效动作行裁剪。附录 B 中仅做窗输出裁剪也可训练，完全取消则末版配方各种子约 100 次更新内崩溃。
3. **固定动作目标与多步回归。** 按批次与关节的梯度 RMS 归一化后，沿上升方向给采样动作加一个位移，批量目标位移 RMS 约为 δ（G1 初值 0.03 rad）。固定目标后做多次小批量平方误差回归，G1 每窗 8 次。残差随拟合减小，有效限制动作空间的更新幅度；论文推导的上界约束的是目标位移。critic 则单独拟合 TD(λ) 目标。
4. **可替换的梯度来源。** NablaEngine 在固定活动约束集上用隐函数定理计算接触求解的伴随，复用前向 Cholesky 因子；训练模式对退化接触几何与饱和执行器阻尼保留特殊规则。解析替代梯度可保持前向不变并加入接触前信号；论文也比较了学习世界模型替代正反向，以及保留仿真正向、只换反向的方式。

## 项目流程图

依据论文 v1 §3、算法 1（G1 跟踪的主路径）。

```mermaid
flowchart LR
    actor["当前策略"] --> collect["只做前向的采集器"]
    collect --> replay["状态回放与起点采样"]
    replay --> rollout["闭环短窗仿真与奖励"]
    actor --> rollout
    critic["价值网络"] --> loss["折扣窗回报与尾部估值"]
    rollout --> loss
    loss --> grad["沿时间反传得到动作梯度"]
    grad --> targets["中位数裁剪与 RMS 归一化"]
    rollout --> targets
    targets --> regress["固定动作目标，多步策略回归"]
    regress --> actor
    regress --> ema["EMA 策略用于评测"]
    rollout --> td["TD(λ) 价值目标"]
    td --> critic
```

## 源码运行时序图

对应 [官方训练库入口](../../sources/repos/nablapo.md) 的 `nablapo-train configs/demos/tracking_lafan1.toml`。跟踪任务的 `batch_step` 调用引擎的 `EnginePhysics.step`，JAX 求导回到动作扰动输入。评测和部署导出有各自的 CLI。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as cli/train.py
    participant Trainer as core/trainer.py
    participant Task as tasks/tracking/task.py
    participant Collector as core/collector.py
    participant Window as core/windows.py
    participant Engine as nablaengine.jax_ffi.EnginePhysics
    participant Targets as core/targets.py
    CLI->>Trainer: 解析 TOML，构造 TrackingTask 后调用 Trainer.run
    Trainer->>Task: build，读取 LAFAN1 CSV 并建立环境
    Task->>Engine: 经 physics/engine.py 创建批量物理接口
    loop 每次训练更新
        Trainer->>Collector: 采集状态并从回放抽取短窗起点
        Trainer->>Window: jax.value_and_grad(window)
        Window->>Engine: TrackingEnv.batch_step 调用 step
        Engine-->>Window: 下一状态及反传用的仿真梯度
        Window-->>Trainer: 动作梯度、观测与奖励
        Trainer->>Targets: 裁剪、定标并回归固定目标
        Targets-->>Trainer: 更新 actor
        Trainer->>Trainer: 拟合 critic，更新 EMA 并按周期保存
    end
```

## 工程实践

| 资源 | 可得性与条件 |
|---|---|
| 训练库 | NablaPO v0.1.1 公开，Apache-2.0。提供 JAX 训练、评测、导出和 NumPy 推理接口。 |
| 模拟器 | NablaEngine 是独立 Apache-2.0 依赖，安装脚本固定 1.0.5。可选带作者补丁的 MuJoCo Warp；G1 模型资产另从 Menagerie 获取。 |
| 权重 | 模型清单的 joystick 与 16 个基准策略均标记 `unpublished`，受限数据训练的策略不列入该清单。可用训练入口训练并自行导出。 |
| 训练数据 | [LAFAN1 G1](../../sources/datasets/lafan1-g1.md) 的 40 个 CSV 可从上游公开下载并用哈希核验。原始动作适用 CC BY-NC-ND 4.0；重定向仓库的 BSD 文件与数据卡对代码/动作的说明须分别阅读。OmniRetarget robot-object 数据卡标注 MIT，BONES-SEED 需授权访问、限学术非商用。 |
| 运行环境 | 官方训练安装使用 Linux x86_64、Python 3.12、CUDA 12 驱动、CUDA 12.x 工具链（Blackwell 至少 12.8）与 C++ 编译器。G1 demo 峰值约 50 GB 显存；可调低并行窗口数和回放容量。仅加载已导出的策略时可用 NumPy。 |

## 实验与评测

### LAFAN1 全身跟踪

v1 §5、表 2、19–24：同一个 29 自由度 G1 策略覆盖 40 段重定向动作（2.45 小时，训练和评测覆盖同一动作库）。确定性评测从每段第 0 帧在 MuJoCo Warp 无噪声回放，跌倒后剩余帧记零；回报是跟踪奖励减动作变化率、关节限位惩罚后归一化并跨片段平均。平台回报用最后 30 分钟均值；达标时间从首个训练 update 起算，取跨种子均值曲线首越，排除启动编译和评测。

| 对照条件 | v1 观测 |
|---|---|
| BeyondMimic 配置 PPO | NablaEngine 前向，6 小时单种子平台 0.721，约 298 分钟首次达到；NablaPO 5 种子 1.5 分钟，约 200 倍。6 小时最后检查点 0.697，最佳 0.744。另有 48 小时、3 种子平台 0.782 ± 0.005，按每次更新换算为 RTX PRO 6000 的 13.6–16.8 小时。 |
| PPO（SuperMimic actor 与重置配置） | 同样用 NablaEngine 前向，单种子、6 小时，最后回报 0.662。两组 PPO 都使用标量回报。 |
| SuperMimic | 论文原报 3 小时 0.866，训练关闭自碰撞；NablaPO 5.3 分钟跨该门槛。NablaPO 作者复跑官方代码（3 种子、开启自碰撞、MuJoCo Warp，部分 H100 时间换算）平台 0.838，约 3.2 小时内未达 0.866。 |
| InstantTrack v1.4 | 3 种子，与 NablaPO 共用 NablaEngine、G1 模型和自碰撞条件。两者都约 1.5 分钟达到 0.721；到 InstantTrack 平台 0.890 为 155 对 17.2 分钟。 |
| SHAC | 3 种子，原梯度保护在约 5 分钟内停止；放宽保护、保留全局范数裁剪时，约 3 小时平台 0.817。 |

表 13 的主要配方每次更新包含 2,048 × 64 = 131,072 个可微控制步及 10,240 个仅前向采集步；BeyondMimic 配置 PPO 每次迭代 98,304 个前向步。NablaEngine 上前者约 0.240 秒/更新，后者约 0.126 秒/迭代。

NablaPO 达 0.929 ± 0.002 平台，5 种子最终均完成 40 段。去掉根位置观测后，30 段超过 200 秒的仿真测试中，平均根漂移 0.154 m，InstantTrack 0.316 m、SuperMimic 官方代码 1.167 m。论文图 1 的 MuJoCo Warp PPO 时间由仿真步耗时比例估算；引擎单步前向/反向吞吐与整条训练链路的门槛用时分别度量。

### G1 真机

附录 D.4 记录两份较早配方的 EMA 检查点（单卡 9.8 分钟、3.0 小时）各跑同样的 5 段、7 次试验，均无跌倒。29 自由度 G1 以 50 Hz 板载运行，仿真训练使用域随机化，迁移未做真机微调。试验从站立切入参考动作，使用松弛的防坠吊带。表 25 的 135.3 秒遥测来自 3 小时检查点，关节位置 RMS 误差 3.88°。这组遥测对应选定动作试验。

## DMC 与 Brax 基线对比

### 通用控制与扩展任务

- v1 表 3、26–28 共 12 个 DMC 和 4 个 Brax 任务，最终回报在原版 dm_control 1.0.51/Brax MJX 中取 10 次确定性回合，再跨种子汇总。逐任务配置从梯度估计器与探索噪声网格中选择，长接触或稀疏奖励任务还调窗口及并行量。NablaPO 预算为 1 亿环境步。
- 时标为 V100 到最佳单配置方法平均最终回报的 80%，汇总取种子中位数。逐任务 NablaPO 在 14/16 项快于 PPO，13/16 项最终回报最高，胜过 SHAC 的 16/16 项与 AHAC 实际参评的 15/15 项。PPO/SAC 有 NablaEngine 与原栈对照，SHAC/AHAC 用已发表设置，FastTD3 走作者的 MuJoCo Playground fork、约 1500–4100 万步且未覆盖 Brax 四项。
- 固定配置的 NablaPO 在 10/16 项最终回报超过同引擎 PPO。独占单 V100 的含 JIT 计时另测 12 个 DMC 与 Brax HalfCheetah，对同引擎 PPO 快于 12/13 项。Brax Hopper 和 Walker2d 是表 3 中 PPO 达门槛更快的两项。
- v1 仿真扩展以各自判据计时：速度跟踪约 3 分钟，摇杆与动作切换约 11 分钟，10 类地形约 19–22 分钟达 99% 穿越，2 kg 箱子约 9–10 分钟达 90% 严格成功。地形和抬箱分别使用模拟高度扫描和物体状态。
- [当前项目页与代码归档](../../sources/sites/nablapo.md)使用更新配方。README 的 3 种子 LAFAN1 表给出 1.2/4.4/8.3 分钟达到 0.721/0.866/0.890，平台 0.938。v1 §5 也单列了从实时状态而非回放起步的后续变体，报告相同越线时间（按每次更新 0.238 秒换算），两条在 RTX PRO 6000 跑满 24,000 更新的种子达到 0.938 ± 0.004。网页基准汇总为 16/16 更快、14/16 最终回报最高。引用数字时应同时标明版本。

## 结论

在论文 v1 的 G1 跟踪设置下，快速环境伴随与能复用短窗的稳定策略更新一起降低了达到指定回报的训练时间。

- 用逐样本梯度范数分位数和裁剪比例监控接触离群值，同时记录 actor 目标位移 RMS。
- 将环境步数、每次更新的耗时、达标阈值、启动/评测耗时分别报告，比较时对齐物理与碰撞设置。
- 对新任务先跑固定配置，再报告逐任务调参收益；稀疏奖励应检查采样覆盖、critic 与窗口长度。
- 真机读数使用附录所列检查点与试验条件，复现时分别核对数据许可、显存预算和策略权重状态。

## 局限与风险

适用范围取决于引擎对模型和接触的支持。稀疏回报下有限窗的路径梯度可能缺少学习信号；短窗尾部依赖 critic。LAFAN1 全库回放衡量已训练动作上的完成质量。论文的地形和物体交互结果止于仿真，G1 遥测范围为选定动作和试验时长。核查基于论文、项目页和源码，未重跑 CUDA 训练或真机试验。

## 关联页面

- [∇Mimic](paper-nablamimic.md) · 早期独立跟踪论文与配方
- [BeyondMimic](../methods/beyondmimic.md) · LAFAN1 对照中 PPO 配置的来源
- [Locomotion](../tasks/locomotion.md) · 命令式速度跟踪与地形任务
- [人形强化学习运动控制纵深路线](../../roadmap/depth-rl-locomotion.md#stage-5-进阶方向)
- [模仿学习纵深路线](../../roadmap/depth-imitation-learning.md) · 人形全身动作跟踪

## 参考来源

- [NablaPO v1 全文归档](../../sources/papers/nablapo-2611-39503.md)
- [官方项目页](../../sources/sites/nablapo.md) · [训练库与入口](../../sources/repos/nablapo.md) · [模拟器依赖](../../sources/repos/nablaengine.md)
- [LAFAN1 G1 重定向数据及许可](../../sources/datasets/lafan1-g1.md)

## 推荐继续阅读

- [论文附录 A–C、E](https://arxiv.org/pdf/2611.39503v1) · 算法、消融、引擎伴随及基准配置
- [NablaPO 官方配置与评测文档](https://github.com/sailab-ai/NablaPO/tree/e5ff5c1f5f74b8cc39b2a02d2f85afdd47fa3d6f/docs)
