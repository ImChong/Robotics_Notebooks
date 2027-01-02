---
type: entity
tags: [paper, robotics]
status: complete
project_id: abot-world-05
arxiv: "2612.05986"
project: "https://amap-cvlab.github.io/ABot-World/"
code: "https://github.com/amap-cvlab/ABot-World"
updated: 2027-01-02
original:
  - ../../sources/papers/abot-world-05_arxiv_2612_05986.md
sources:
  - ../../sources/papers/abot-world-05_arxiv_2612_05986.md
  - ../../sources/sites/abot-world-05-project.md
  - ../../sources/repos/abot-world-05.md
related:
  - ./paper-abot-sim-0.md
  - ../methods/generative-world-models.md
  - ../methods/robot-simulation-scene-generation.md
summary: "从带动作与后果时序的片段学习交互视频世界模型，公开 5B Iris 视频分支，并展示 30B Halo 音视频分支。"
authors:
  - "Fan Jiang"
  - "Zhaoxu Sun"
  - "Mengchao Wang"
  - "Ziyu Zhu"
  - "Chiyu Wang"
  - "Yunpeng Zhang"
  - "Xue Zheng"
  - "Wenlin Liu"
  - "Yuhong Zhang"
  - "Yun Wang"
  - "Junfeng Ni"
  - "Mingju Gao"
  - "Hongyu Pan"
  - "Yilun Chen"
  - "Zhongxu Sun"
  - "Yandan Yang"
  - "Mingchao Sun"
  - "Yu Liu"
  - "Yongchang Zhang"
  - "Zhicheng Liu"
  - "Tingbing Xu"
  - "Jiacheng Sui"
  - "Junnan Lai"
  - "Nianfei Fan"
  - "Shufeng Liu"
  - "Yuan Liu"
  - "Fei Lu"
  - "Mu Xu"
  - "Ning Guo"
---

# ABot-World-0.5：通过扩展交互数据改善物理一致性（ABot-World-0.5: Reliable Physical Intelligence via Scaling）

ABot-World Team（阿里巴巴高德 AMAP CV Lab），[arXiv:2612.05986v1](https://arxiv.org/abs/2612.05986v1)，2026-12-03 提交。

> 署名核对（2027-01-02）：[arXiv:2612.05986v2 作者元数据](https://arxiv.org/abs/2612.05986v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

从带动作与后果时序的片段学习交互视频世界模型，公开 5B Iris 视频分支，并展示 30B Halo 音视频分支。

## 英文缩写速查

| 缩写 | 英文全称 | 文中含义 |
|---|---|---|
| CoC | Chain of Causation | 本次动作的结果成为下一次动作的初始条件 |

## 为什么重要

看着逼真的视频不一定保持可预测的后果。报告把数据覆盖、容量和流式预算分开检验。

## 核心机制

PhysTracer 标注事件起止、对象和后果，EventAlign 把局部事件提示映射到音视频潜变量共享的时间轴。物理反馈闭环先诊断缺场景、错误时标或上下文不足，再补数据、调配采样和训练；FantasyEvo 在模型训练后离线修改提示规则，不在交互时改权重。因果少步生成按块输出，FantasyDecoder 复用邻块特征。

```mermaid
flowchart LR
  N0["时间标注片段"]
  N1["事件潜变量对齐"]
  N2["诊断失败和复训"]
  N3["冻结模型和提示规则"]
  N4["分块流式输出"]
  N0 --> N1 --> N2 --> N3 --> N4
```

## 工程实践

[Iris 权重](https://huggingface.co/acvlab/ABot-World-0-5-5B-Iris) 和 [Iris-BiT 双向教师](https://huggingface.co/acvlab/ABot-World-0-5-5B-Iris-BiT) 有公开链接。CLI 接收初始图、参考图、文本和键盘条件，输出 origin.mp4 与 result.json，可选逐块张量哈希和计时。Halo 是官方线上演示，未见可下载 Halo 权重；500h/4D 数据入口并非报告的全部训练语料。

## 源码运行时序图

[公开源码](https://github.com/amap-cvlab/ABot-World/tree/ad97aac0bf68ad3751e8927da2699f42fc5637b7)的运行主链：

```mermaid
sequenceDiagram
  participant U as 使用者
  participant C as Iris stream_cli
  participant P as CausalInferencePipeline
  participant W as 视频写入器
  U->>C: 提供首帧 参考图 文本 动作
  C->>P: 加载配置与模型并设置条件
  loop 逐块生成
    C->>P: set_act 设置动作
    C->>P: generate_next_block
    P-->>C: 返还下一块潜变量
    C->>P: decode_block_and_write
    P->>W: 写入当前帧
  end
  C->>P: 刷新解码尾块
  C-->>U: 视频与帧统计
```

## 对比与评测

不同于旧 [ABot-World-0](./paper-abot-world-0.md) 和输出机器人动作的 ABot-M0.5。样本 15 万→120 万时作者报告 Physical Score：Iris 32.43→68.07、Halo 41.50→84.32。WBench Navigation 的 Qwen 评审中 Halo 总体 84.8、物理 74.2（158 个案例）。Iris 单张 RTX 5090 报告 21 FPS；Halo 24 FPS 为 480p 单 B200 或 720p 四张 B200。

## 局限

视频物理一致性不保证显式几何、接触力或控制稳定；FPS 不等于按键到首帧延迟，跨评审的 WBench 分数不可直接排名。未下载权重或重跑 GPU。

## 结论

看着逼真的视频不一定保持可预测的后果。报告把数据覆盖、容量和流式预算分开检验。

## 关联

- [generative-world-models](../methods/generative-world-models.md)
- [robot-simulation-scene-generation](../methods/robot-simulation-scene-generation.md)

## 参考来源

- [原文归档](../../sources/papers/abot-world-05_arxiv_2612_05986.md) · [HTML](https://arxiv.org/html/2612.05986v1) · [PDF](https://arxiv.org/pdf/2612.05986v1)
- [项目归档](../../sources/sites/abot-world-05-project.md) · [源码归档](../../sources/repos/abot-world-05.md)

## 推荐继续阅读

- 使用 [相关方法](../methods/generative-world-models.md) 区分论文假设与实际部署条件。

- [ABot-Sim 0 仿真资产与任务微调](./paper-abot-sim-0.md)：同一团队不同论文，非视频生成模型。
