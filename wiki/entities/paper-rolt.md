---
type: entity
project_id: paper-rolt
arxiv: "2612.30082"
code: https://github.com/facebookresearch/RoLT
tags: [paper, vla, manipulation, action-chunk, meta]
status: complete
updated: 2026-12-21
summary: "Meta 的 RoLT 把操作轨迹压成少量文本关键点，用标准视觉语言模型训练，边执行边规划以减少仿真控制的块间等待。"
original:
  - ../../sources/papers/rolt-arxiv-2612-30082.md
sources:
  - ../../sources/papers/rolt-arxiv-2612-30082.md
  - ../../sources/repos/facebookresearch-rolt.md
related:
  - ../tasks/manipulation.md
  - ../methods/vla.md
  - ./paper-starvla-framework.md
---

# RoLT：用稀疏动作文本学习机器人操作 | Robot Learning with Text

## 一句话定义

把一段密集轨迹改写成几条带时距、位移或角度、夹爪事件的数字文本，由标准视觉语言模型生成，再解码为逐步动作；不是让机器人实时执行自由文本。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| RDP | Ramer–Douglas–Peucker | 按误差容限简化轨迹并保留关键点 |
| VLM | Vision-Language Model | 用普通语言词表输出动作文本 |
| PWE | Plan While Execute | 执行旧动作时提前规划下一段 |
| SFT | Supervised Fine-Tuning | 用动作文本和交叉熵微调模型 |

## 核心信息

| 字段 | 内容 |
| --- | --- |
| 机构 | Meta（Meta） |
| 论文 | arXiv:2612.30082v1；Zhipeng Cai、Shugao Ma、Xitong Yang 等 |
| 骨干与证据 | 主要用 Qwen3.5-4B；三项独立仿真评测，无真机定量结果 |

## 为什么重要

把动作输出做短和把监督变简单并非一回事。专用 token 也能缩短输出，但本文同一消融里反而损失成功率；RDP 还能丢掉示范中不影响任务的中间细节。它给有动作头的 [VLA](../methods/vla.md) 增加了一个受控对照。

## 核心机制

- **训练输入：** 两个时刻的图像和任务文字，LIBERO、RoboTwin 2.0、RoboCasa-GR1 的历史间隔分别是 0.2、2.0、0.2 秒；不是统一帧距或视频生成。
- **输出：** 关键点时间差、整数字段和夹爪事件。LIBERO 的字段表示末端相对位姿变化，平移用毫米、旋转用度；另两套基准用关节角变化。简化误差限约束的是训练轨迹近似，不是模型预测误差，更不是碰撞或控制安全保证。
- **在线衔接：** 旧块未执行完就请求新块，给模型已承诺的动作作前缀，再接续未执行部分；论文图 3 的两步只是示意，发布脚本的提前步数为 LIBERO/RoboTwin 3 步、GR1 7 步。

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

## 仿真评测与对比

| 仿真基准 | RoLT 边执行边规划 | 同骨干双时刻的 OFT 对照 |
| --- | --- | --- |
| LIBERO | 99.1% | 98.3% |
| RoboTwin 2.0 clean / random | 89.3% / 88.4% | 88.3% / 88.1% |
| RoboCasa-GR1 | 61.0% | 51.2% |

表 3–4 是作者结果；不是所有外部对照都被超过：例如 RoboTwin 的 VLAct-OFT 分别是 92.5%/90.8%，RoboCasa-GR1 的 UCAG-P 为 62.0%。LIBERO 消融从 94.0% 经双时刻到 95.6%，再加 RDP 到 99.1%；约五倍文本压缩不等于全链路五倍加速。图 4 和图 9 的 15–20 Hz 是 H100 对比条件下的基准动作执行频率，不是新动作块生成频率或电机控制频率。

## 结论

**稀疏动作文本是可行的对照路线，但不能拿仿真领先替代真机验收。**

- 比较动作表示时对齐骨干、数据、历史视野和执行协议。
- 长时程操作先检查关键接触事件是否在简化中保留，再看文本压缩率。
- 分开记录首动作时延、块间等待与仿真执行频率。

## 源码运行时序图

以下对应固定发布提交的 LIBERO 评测路径，非真机。

```mermaid
sequenceDiagram
    participant Entry as eval.sh 与 eval_libero.py
    participant Env as LIBERO 仿真
    participant Srv as serve_libero.py
    participant Codec as plan_codec
    Entry->>Srv: 启动本地 vLLM 服务
    loop 闭环分块执行
        Env-->>Entry: 返回图像与当前控制锚点
        Entry->>Srv: 发送图像、指令和已承诺的动作前缀
        Srv-->>Entry: 返回动作文本
        Entry->>Codec: 解析关键帧并插值
        Codec-->>Entry: 返回逐步目标
        Entry->>Env: 执行动作并预发下一规划请求
    end
```

## 工程实践

官方提供三个基准的 `scripts/train.sh` 和 `scripts/eval.sh`；评测可指定本地检查点与草稿模型。先锁定训练集和仿真器版本，分别对照有无重叠与草稿加速，并检查前缀、夹爪事件、坐标系和单位是否一致。

## 局限与风险

未核实公开 RoLT 权重下载入口，未执行 GPU 训练或评测。公开仓库采用 CC BY-NC 4.0；不要按 Apache/MIT 许可理解。仿真控制频率及成功率不能推到真实机械臂，也不证明无需动作专用模型就能完成任意任务。

## 关联页面
- [机器人操作任务](../tasks/manipulation.md)

- [VLA 方法](../methods/vla.md)
- [StarVLA 框架](./paper-starvla-framework.md)
- [VLA 纵深路线](../../roadmap/depth-vla.md)

## 参考来源

- [论文通读归档](../../sources/papers/rolt-arxiv-2612-30082.md)
- [公开源码归档](../../sources/repos/facebookresearch-rolt.md)

## 推荐继续阅读

- [官方 PDF](https://arxiv.org/pdf/2612.30082v1) §3.2、表 3–6 和图 9：区分动作表示、精度消融和时延测试。
