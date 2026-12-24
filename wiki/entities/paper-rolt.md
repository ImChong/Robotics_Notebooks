---
type: entity
project_id: paper-rolt
arxiv: "2612.30082"
code: https://github.com/facebookresearch/RoLT
tags: [paper, vla, manipulation, action-chunk, meta]
status: complete
updated: 2026-12-24
summary: "Meta 的 RoLT 把操作轨迹压成少量文本关键点，用标准视觉语言模型训练，边执行边规划以减少仿真控制的块间等待。"
original:
  - ../../sources/papers/rolt-arxiv-2612-30082.md
sources:
  - ../../sources/papers/rolt-arxiv-2612-30082.md
  - ../../sources/repos/facebookresearch-rolt.md
  - ../../sources/sites/rolt.md
related:
  - ../tasks/manipulation.md
  - ../methods/vla.md
  - ./paper-starvla-framework.md
---

# RoLT：用稀疏动作文本学习机器人操作 | Robot Learning with Text

[论文](https://arxiv.org/abs/2612.30082v1) · [PDF](https://arxiv.org/pdf/2612.30082v1) · [官方代码](https://github.com/facebookresearch/RoLT)

## 一句话定义

RoLT 用标准视觉语言模型生成结构化文本动作关键点，再插值为逐步可执行的机器人动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| RoLT | Robot Learning with Text | 使用普通文本作为机器人动作的训练与输出接口 |
| RDP | Ramer–Douglas–Peucker | 按误差容限简化轨迹并保留关键点 |
| VLM | Vision-Language Model | 用普通语言词表输出动作文本 |
| PWE | Plan While Execute | 执行旧动作时提前规划下一段 |
| SFT | Supervised Fine-Tuning | 用动作文本和交叉熵微调模型 |
| OFT | Optimized Fine-Tuning | 此处指作者按 StarVLA 配方搭建的并行连续动作头对照 |
| VLA | Vision-Language-Action Model | 从视觉与语言条件产生动作的策略 |

## 核心信息

| 字段 | 内容 |
| --- | --- |
| 机构 | Meta（Meta） |
| 论文 | arXiv:2612.30082v1；Zhipeng Cai、Shugao Ma、Xitong Yang 等 |
| 骨干与证据 | 主模型为 Qwen3.5-4B，LIBERO 另测 Qwen3.5-0.8B（98.1%）。三项仿真分别训练和评测。 |

## 为什么重要

把动作输出做短和把监督变简单并非一回事。专用 token 也能缩短输出，但本文同一消融里反而损失成功率；RDP 还能丢掉示范中不影响任务的中间细节。它给有动作头的 [VLA](../methods/vla.md) 增加了一个受控对照。

## 核心机制

- **训练输入：** 两个时刻的图像和任务文字，LIBERO、RoboTwin 2.0、RoboCasa-GR1 的历史间隔分别是 0.2、2.0、0.2 秒；不是统一帧距或视频生成。
- **训练目标：** 每套基准独立以预训练 Qwen3.5 初始化，对动作文本做标准 SFT 和交叉熵训练，沿用语言输出层及普通词表，无新增动作头、动作专家或专用动作 token。论文实验无额外机器人预训练或跨数据集联合训练。论文主 PWE 配方先训练执行完再规划的版本，再用带动作前缀的样本微调。公开脚本默认从第一阶段即混入此类样本，步数也不同，详见[源码归档](../../sources/repos/facebookresearch-rolt.md)。
- **动作关键点：** 每条记录含距上一关键点的控制步数、整数位移或角度及按需写出的夹爪事件。RDP 用误差阈值简化示范，并保留开合等离散切换。发布实现中，LIBERO 用末端相对位姿（毫米、度），RoboTwin 用双臂相对关节角（度）。论文 §4 将 RoboCasa-GR1 概括为关节角变化，仓库默认 GR-1 配置实际使用双臂和腰的绝对关节目标（度），双手输出开、合或空闲三个等级。
- **执行与在线衔接：** 仿真侧解析文本并展开逐步指令。LIBERO 对平移作线性插值、旋转作球面线性插值，再以控制器目标位姿为锚点换算成增量命令。PWE 在旧块尾段发起新规划，把这段已承诺动作写进输出前缀，接续时跳过已经执行的步。发布脚本分别提前 3、3、7 步，论文图 3 用两步示意。

```mermaid
flowchart LR
    A["密集示范与夹爪事件"] --> B["RDP 保留关键点"]
    B --> C["数字动作文本与交叉熵监督"]
    D["两个时刻图像与任务提示"] --> V["标准 VLM"]
    C --> V
    V --> E["生成下一段稀疏关键点"]
    E --> F["解析插值并逐步执行"]
    F -->|"执行尾段与已承诺动作前缀"| V
```

## 本体输入输出及名义控制频率

以下来自 2026-12-24 核对的官方固定提交，不能将默认代码配置混作论文全部实验设置。

| 接口 | LIBERO | RoboTwin 2.0 | RoboCasa GR-1 |
| --- | --- | --- | --- |
| 图像输入 | 2 时刻 × 主相机/腕相机，共 4 图 | 2 时刻 × 头部/双腕相机，共 6 图 | 2 时刻 × 头部相机，共 2 图 |
| 历史帧间隔 | 0.2 s（4 步） | 2.0 s（30 步） | 0.2 s（4 步） |
| 计划覆盖控制步数 | 8 | 50 | 16 |
| 动作格式 | 末端平移毫米、旋转向量角度、夹爪；解码为 7D OSC 增量 | 双臂各 6 个相对关节角 + 两个夹爪，共 14D | 双臂各 7 个、腰 3 个绝对目标，左右手各三态开/闭/空闲；映射为 29D 仿真动作 |
| 仿真控制名义频率 | 20 Hz | 15 Hz | 20 Hz |
| 脚本已承诺前缀 | 3 步 | 3 步 | 7 步 |

LIBERO 的相对位姿以已下发控制器目标为锚点，平移线性插值、旋转 Slerp。GR-1 的 17 个角度是绝对期望目标，不是 17 个关节增量；三态手部命令独立展开。控制步频率不等于完整计划推理频率。

## 仿真评测与对比

| 仿真基准 | RoLT 执行完再规划 | RoLT 边执行边规划 | 同设置 OFT |
| --- | --- | --- | --- |
| LIBERO 四套件平均 | 99.1% | 99.1% | 98.3% |
| RoboTwin 2.0 clean / random | 88.2% / 88.0% | 89.3% / 88.4% | 88.3% / 88.1% |
| RoboCasa-GR1 | 58.5% | 61.0% | 51.2% |

### 对比条件

表 3–4 的同设置 OFT 由作者按 StarVLA 配方训练，匹配骨干、基准训练数据和双时刻输入。执行完再规划的 RoLT 在 RoboTwin 两项均低于该对照，换成 PWE 后分别高 1.0 和 0.3 个百分点。摘要的 88.9% 汇总 clean 与 random 两个条件。外部结果的机器人预训练与训练预算各异，RoboTwin 的 VLAct-OFT 表列 92.5%／90.8%，RoboCasa-GR1 的 UCAG-P 表列 62.0%。

LIBERO 消融从单时刻稠密文本 94.0% 经双时刻到 95.6%，再加 RDP 到 99.1%，输出约缩短五倍。双时刻改用专用动作 token 的对照为 92.8%。图 4 在单张 H100 上比较速度，OFT 侧也用 vLLM。PWE 将规划等待覆盖在已有动作的执行窗口内，达到三项基准的 15–20 Hz 动作执行频率。图 9 的 LIBERO 细分是 vLLM 加流式解码 14.5 Hz、每块等待 151 ms，加 DFlash 后 16.1 Hz／98 ms，再加 PWE 达 20 Hz。这组数字衡量仿真动作步：官方源码用名义频率 × motion/(motion+hold) 统计，首块启动等待单列；hold 推进仿真但不占用任务步数上限。代码客户端同步等待推理返回文本与生成时间戳，再依据时间戳插入保持步模拟流式重叠，并非真机实际并行调度的实测。

论文表 6 的 GR-1 对照：原策略 58.5%，仅增加相同预算的训练 57.0%，PWE 微调 61.0%，从基础骨干起训的 PWE 60.5%。说明额外训练步数不是该组精度提升的充分解释。公开 YAML 的 forced-start 单阶段配置并不逐一等同于论文的两阶段配方。

## 结论

**稀疏动作文本是可行的对照路线，但不能拿仿真领先替代真机验收。**

- 比较动作表示时对齐骨干、数据、历史视野和执行协议。
- 长时程操作先检查关键接触事件是否在简化中保留，再看文本压缩率。
- 分开记录首动作时延、块间等待与仿真执行频率。

## 源码运行时序图

以下对应固定发布提交的 LIBERO 评测路径，非真机。

```mermaid
sequenceDiagram
    participant Entry as scripts/eval.sh 与 eval_libero.py
    participant Ep as evaluator.Episode
    participant Env as LIBERO 仿真
    participant Srv as serve_libero.py
    participant Codec as plan_codec
    Entry->>Srv: eval_libero.py 启动本地 vLLM 服务
    Entry->>Ep: 初始化并运行仿真回合
    loop 闭环分块执行
        Env-->>Ep: 返回仿真观测
        Ep->>Srv: 经 ipc.PlanClient 发送图像、指令和已承诺动作前缀
        Srv-->>Ep: 返回受语法约束的文本续写及生成时间戳
        Ep->>Codec: 合并前缀，按控制器目标锚点解码
        Codec-->>Ep: 返回插值后的逐步目标
        Ep->>Env: 调用 env.step 推进，接续时跳过已执行的前缀
    end
```

LIBERO 客户端同步接收文本和时间戳，`Episode` 据此在仿真中计入需要等待的保持步，并统计动作执行频率。

## 工程实践

官方提供三个基准的 `scripts/train.sh` 和 `scripts/eval.sh`；评测可指定本地检查点与草稿模型。先锁定训练集和仿真器版本，分别对照有无重叠与草稿加速，并检查前缀、夹爪事件、坐标系和单位是否一致。

## 局限与风险

- **开放状态（2026-12-24）：** 官方公开训练、数据预处理和仿真评测，代码许可为 CC BY-NC 4.0。三套基准数据由上游公开发布，脚本从其仓库下载后本地处理。README 将 RoLT 权重标为待发布，已公开的 Qwen3.5 和 DFlash 初始权重可用于自行训练。各入口见[源码归档](../../sources/repos/facebookresearch-rolt.md)。
- **适用范围：** 论文证据限于三个逐基准训练的仿真操作策略。RDP 约束的是示范关键点插值的近似误差，实际预测精度、接触保持和真机控制性能仍需独立验证。本次核查未运行 GPU 训练、模型推理或仿真评测。2026-12-24 在当前固定提交上，以 NumPy/SciPy 合成轨迹验证 LIBERO、RoboTwin codec 编解码及夹爪切换、hold 计算；28 个 Python 文件 AST 及 shell 语法检查通过。这只是 CPU 软件单元级测试。

## 关联页面

- [机器人操作任务](../tasks/manipulation.md)
- [VLA 方法](../methods/vla.md)
- [StarVLA 框架](./paper-starvla-framework.md)
- [VLA 纵深路线](../../roadmap/depth-vla.md)
- [具身模型测评路线](../../roadmap/depth-embodied-eval.md)

## 参考来源

- [论文通读归档](../../sources/papers/rolt-arxiv-2612-30082.md)
- [公开源码归档](../../sources/repos/facebookresearch-rolt.md)
- [官方项目发布入口归档](../../sources/sites/rolt.md)

## 推荐继续阅读

- [官方 PDF](https://arxiv.org/pdf/2612.30082v1) §3.2、表 3–6 和图 9：区分动作表示、精度消融和时延测试。
