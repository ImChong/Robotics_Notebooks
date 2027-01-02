---
type: entity
project_id: movens-live
project: https://movens-live.github.io/
arxiv: "2612.33213"
code: https://github.com/yediong/Movens-Live
weights: https://huggingface.co/Tinghong-Ye66/Movens-Live
dataset: https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex
summary: "持续监听音视频，分开决定说话和全身运动，并通过滚动动作参考跨越中断。"
status: complete
tags: [humanoid, full-duplex, motion-generation, zju, unitree, ant-group, pku, ucas]
topic: [motion-imitation, systems]
updated: 2027-01-02
sources:
  - ../../sources/papers/movens-live-arxiv-2612-33213.md
  - ../../sources/sites/movens-live.md
  - ../../sources/repos/movens-live.md
  - ../../sources/datasets/movens-duplex.md
original:
  - ../../sources/papers/movens-live-arxiv-2612-33213.md
authors:
  - "Tinghong Ye"
  - "Wendong Bu"
  - "Xinglei Pang"
  - "Zekai Li"
  - "Yujin Long"
  - "Zhiyuan Liu"
  - "Tao Ma"
  - "Juncheng Li"
  - "Jun Xiao"
  - "Yueting Zhuang"
  - "Siliang Tang"
---

# Movens-Live：人形机器人的全双工语音与全身运动

> 署名核对（2027-01-02）：[arXiv:2612.33213v1 作者元数据](https://arxiv.org/abs/2612.33213v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

Movens-Live 持续读取音视频，分开决定是否发声、是否切换全身动作，并让两种输出与下一包输入同时进行。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| KV | Key–Value | 两支各自维护的因果注意力缓存 |
| LoRA | Low-Rank Adaptation | 语音分支的低秩参数适配 |
| TOR | Takeover Rate | 在事件窗口内启动实质性新响应的比例 |
| TD | Temporal Difference | 对动作窗接缝施加的一阶、二阶时间差分监督 |
| MPJPE | Mean Per Joint Position Error | 平均关节位置误差，文中跟踪评测比较执行与生成参考 |

## 为什么重要

边走边回答只覆盖一种并发情形。机器人还要判断「嗯」是不是一条新命令、停顿后是否还有下文，以及真正的改令到来时如何接续已经在执行的步态。Movens-Duplex 将交互时机、回答或动作质量、跨事件稳定性分开量度。

| 项目 | 信息 |
|---|---|
| 论文 | arXiv v1（2026-12-20），作者署名及版本见[论文归档](../../sources/papers/movens-live-arxiv-2612-33213.md) |
| 机构 | 浙江大学、宇树科技、蚂蚁集团、北京大学、中国科学院大学 |
| 输入和输出 | 16 kHz 麦克风音频与 5 Hz 相机画面 → 行为状态、24 kHz 回复语音、50 Hz 全身参考动作（G1 的 29 个关节与根位姿） |

## 核心原理

1. **共享表征，各自记忆。** 每 0.4 秒更新一次，编码最近 0.6 秒音频及新视频帧。Qwen2.5-Omni-3B 的冻结前 28 层由两支共用，后八层复制为 LoRA 语音支和全量微调的运动支，各有独立因果 KV 缓存。第 35 层双向门控交叉注意力只读取对方当前包的隐藏表示，并对对方表示停止梯度。视觉问答因而可以只触发语音，动作继续推进。
2. **把正在做的事带进下一包。** 动作分支用词表嵌入读出 `listen`、`motion` 或 `idle`，将预测状态 token 加到下一包开头，让两支都看见它。具体指令由运动隐藏表示携带。按论文 §3.2，回复门控读取停止梯度后的动作分支末位隐藏表示，连续两包概率 ≥0.5 时触发。独立 worker 复制语音缓存生成答复，冻结的 Talker 和 Token2Wav 合成流式语音。回复内容不写回该缓存，下一包理解与动作生成继续进行。真机端做声学回声消除，基准实现的新回复可取消旧生成及未播队列。
3. **从正在跑的轨迹接上新动作。** 流匹配结合动作上下文、状态和进度预测 30 帧，每窗执行前 20 帧，末 10 帧转回世界坐标再编码为下一窗的固定前缀。训练使用跨状态切换的窗口，并约束接缝处的位置差分与二阶差分。改令可先从行进过渡到倾听，再执行完整的新指令。外置 SONIC 跟踪器负责执行生成的参考。

## 流程总览

按论文图 2、§3 与附录 B.3，语音生成任务与持续处理音视频的路径并行，运动窗保留帧跟随参考轨迹滚动。

```mermaid
flowchart LR
    AV["连续音视频包"] --> Enc["冻结编码器与共享骨干"]
    Enc --> S["语音分支及其因果缓存"]
    Enc --> M["动作分支及其因果缓存"]
    S <-->|"当前包门控交叉注意力"| M
    M --> Mode["行为状态词表读出"]
    Mode -->|"回写到下一包"| Enc
    M -->|"停止梯度的隐藏表示"| Gate["回复门控"]
    Gate -->|"触发解码"| Voice["异步解码与语音合成"]
    S -->|"被触发时复制缓存"| Voice
    Mode --> Gen["全身参考流匹配"]
    M --> Gen
    Gen -->|"后 10 帧对齐为下一窗前缀"| Gen
    Gen -->|"前 20 帧参考"| Track["SONIC 全身跟踪"]
```

## 源码运行时序图

据[公开仓库归档](../../sources/repos/movens-live.md)所钉提交。离线推理从文件读取音视频，Sim2Sim 另取模拟本体反馈。论文真机部署的状态输入用生成参考，公开仿真入口增加的测量姿态分支属于另一运行条件。

```mermaid
sequenceDiagram
    autonumber
    participant App as scripts/infer.py 或 scripts/sim2sim.py
    participant Policy as runtime/policy.py StreamingPolicy
    participant Model as models/movens.py MovensLive
    participant Voice as runtime/speech_worker.py SpeechWorker
    participant Flow as runtime/motion_rollout.py
    participant Sim as sim2sim/client.py 与 worker.py
    loop runtime/media.py 每次推进 0.4 s
        App->>Policy: step(audio, video)
        Policy->>Model: _encode_qwen_stream_input 更新缓存及决策
        Model-->>Policy: 条件、状态 logits 与回复 logits
        opt 启用语音且门控触发
            Policy-)Voice: submit 当前语音缓存
            Note over Voice: 在独立 worker 解码并写语音片段
        end
        opt Sim2Sim
            Policy->>Sim: observe 取模拟姿态
            Sim-->>Policy: 关节与根位姿
        end
        Policy->>Flow: _flow_action 使用当前姿态及已保留前缀
        Flow-->>Policy: 30 帧轨迹，保留末 10 帧供下窗
        Policy-->>App: 返回前 20 帧参考与事件
        opt Sim2Sim
            App->>Sim: track 送完整 planned_motion 给跟踪进程
        end
    end
    App->>Policy: finish 汇总语音，再由媒体模块写输出
```

## 工程实践

先区分文件回放、仿真闭环和真机部署。离线 `scripts/infer.py` 输出 `motion.npy`、`speech.wav`、`events.json`，时间基于媒体时钟，动作文件还带 0.6 秒初始姿态。正式打分须改用基准时间轴和帧数。公开 `scripts/sim2sim.py` 依赖外部 SONIC 与 MuJoCo，复用文件输入及模拟姿态反馈。数据和权重边界见[仓库归档](../../sources/repos/movens-live.md)及[数据归档](../../sources/datasets/movens-duplex.md)。

## 评测与真机

Movens-Duplex 的 1,024 条测试会话分别标注语音与动作事件，覆盖话轮交接、中断、附和、停顿、犹豫和第三方说话。动作专向基线读因果前景转写，语音专向基线不产出动作，联合比较另用 MiniCPM-o 4.5 + TextOp，正文表 2、5、8 的协议需分开读取。

| 证据 | 结果与条件 |
|---|---|
| 表 2，附和时动作误接管 | TextOp 31.98%，Movens-Live 4.57%，相对下降 85.7%。低 TOR 表示更少误启动或重启动作。 |
| 表 2，犹豫时答早 | Venus 73.68%，Movens-Live 47.37%，相对下降 35.7%。停顿完成后的语音 TOR 另外达到 91.77%。 |
| 表 5，联合输入 | 语音问题准确率 67.82%，动作指令 TOR 95.67%，但仍有 30.78% 的问题引起动作接管。三种级联使用相同 TextOp，识别与翻译带来的差异见附录 D.4。 |
| 表 8，替换请求的转场消融 | 144 条会话、231 次替换，不含紧急停止。移除整套转场训练时 jerk 为 291.58 m/s³，完整方案为 106.40 m/s³，相对下降 63.5%，同表 R@3 为 32.88% → 34.79%。为同数据划分、较短训练的十个种子均值。 |
| 附录 B.3、F.5，真机 | Unitree G1、内置麦克风、RealSense D435i、SONIC 与两张 RTX 4090。连续 114.6 秒串联六类事件，另有每类四段演示。每 0.4 秒包的 GPU 完成口径均值 237.97 ms、P95 376.28 ms，计入排队与 CPU 预处理的均值 269.89 ms，两种口径均排除异步答复解码及合成。 |

## 结论

同一音视频流可以支持独立的语音与动作决策，而跨事件运动质量还取决于参考轨迹如何接续。

- 用附和误接管率与停顿后的响应率成对检查，避免把沉默或不动当成正确时序。
- 测动作替换时，同时看 jerk、跟踪失败和最终指令命中，语义检索指标对接缝失稳不敏感。
- 按音视频到达、运动参考送达、首段语音可听分别计时，尊重真实播放与控制队列。
- 复验时分别固定数据拆分、推理 checkpoint 和跟踪控制器，并注明使用公开发布版还是论文实验版本。

## 与其他工作对比

论文 §2 和附录 H 将 Movens-Zero、OMG、TextOp 用作流式动作生成的对照。Movens-Zero 已在持续更新指令和状态时使用重叠动作窗，OMG、TextOp 也能在上游改变命令后接续动作。Movens-Live 把「此刻是否该切换」纳入同一个实时音视频模型，并用覆盖状态切换的训练窗口监督接续。纯全双工语音基线覆盖听说抢占，联合任务还要另测动作是否误响应，以及新语音输出与旧动作能否共存。

## 局限与风险

- 基准用八个合成用户声线与受控混音，视觉题来自静态参考帧，答案简短。语音正确性借助模型判分，自然度用自动估计。话轮、内容和真机安全仍需分别验证。
- 真机材料为单机型、单跟踪器的录像示例，现场配有硬件急停、速度限制、安全区域和人员监督。论文未给跨平台真机成功率。开场蒙太奇使用预录语音和动作，连续演示从 00:10 起。
- **部分发布。** Apache-2.0 覆盖仓库代码。公开推理权重另受 Qwen Research License 约束，论文 checkpoint 后追加了 3,925 步动作微调。公开训练和测试按会话 ID 隔离，数据卡仍报告 611 个重叠视频路径与 60.8% 的需答评测问题在公开训练索引有相同视频路径、问答文本匹配。论文附录 A.3 的素材隔离声明对应原训练划分，原实验清单尚无法由公开索引确认。训练源动作和指令录音需审批，第三方素材沿用原条款，G1 真机部署代码待发布。

## 关联页面

- [人形机器人语音交互](../methods/humanoid-voice-interaction.md) — 对读语音打断与物理动作接续所需的反馈。
- [扩散式动作生成](../methods/diffusion-motion-generation.md) — 对读流匹配动作窗、参考轨迹与控制器的分工。
- [动作生成纵深路线 Stage 4](../../roadmap/depth-motion-generation.md#stage-4-控制环内的生成器从数据引擎到在线规划) — 按在线参考生成与跟踪接口继续学习。
- [具身测评纵深路线 Stage 4](../../roadmap/depth-embodied-eval.md#stage-4-运控模型测评跟踪精度步态质量与真机验收) — 对照跟踪精度、跌倒与实机证据。

## 参考来源

- [论文 v1 与作者署名归档](../../sources/papers/movens-live-arxiv-2612-33213.md)
- [项目页与真机片段归档](../../sources/sites/movens-live.md)
- [官方源码及发布说明](../../sources/repos/movens-live.md)
- [公开数据、输入协议和许可归档](../../sources/datasets/movens-duplex.md)

## 推荐继续阅读

- [论文 v1 附录 B、C、F](https://arxiv.org/pdf/2612.33213v1) — 对读实机计时、动态语音事件与转场消融。
- [Movens-Duplex Bench 评测说明](https://huggingface.co/datasets/Tinghong-Ye66/Movens-Duplex-Bench/blob/main/EVALUATION.md) — 对齐自适应打断、动作格式和判分环境。
