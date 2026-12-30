---
type: entity
tags: [infrastructure, gpu-cloud, training, international, marketplace]
status: complete
updated: 2026-12-30
related:
  - ./runpod.md
  - ./lambda-cloud.md
  - ../comparisons/international-gpu-cloud-platforms.md
  - ./ppf-contact-solver.md
original:
  - ../../sources/sites/vast-ai.md
sources:
  - ../../sources/sites/vast-ai.md
summary: "Vast.ai 是按主机报价的 GPU 市场，可选按需、预订和竞价可中断实例。计算、存储与带宽分项计费，价格和恢复条件因主机而异。"
---

# Vast.ai

**Vast.ai**（[vast.ai](https://vast.ai/)）是 GPU 租赁市场。按显存、主机可靠性、算力费和数据费筛选实例，可分别选按需、预订或竞价可中断资源。

## 一句话定义

像「算力淘宝」一样竞价租 GPU——便宜，但要自己筛主机、做好 checkpoint，并接受偶发中断。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| GPU | Graphics Processing Unit | 市场挂牌资源 |
| P2P | Peer-to-Peer | 主机方分散出租 |
| RL | Reinforcement Learning | 可恢复训练场景 |
| SLA | Service Level Agreement | 市场模式通常无统一 SLA |
| Docker | Docker Container | 常见隔离方式 |
| API | Application Programming Interface | CLI/REST 租卡 |

## 为什么重要

- **按可恢复性选报价**：可以定期保存状态的超参搜索可考虑竞价可中断实例。将算力、停机重试和数据搬运一并列入试验成本。
- **本库已有挂接**：[PPF Contact Solver](./ppf-contact-solver.md) 文档提及 vast.ai 远程求解模板。
- **同配置比较**：跨市场比较时使用同卡型、同显存、同地区和预期运行时长。

## 核心原理与机制：核心结构 / 机制

- **筛选维度**：$/hr、VRAM、DLPerf、reliability、上传带宽
- **计费**：计算按运行秒数计。实例保留时持续计存储，进出带宽按主机报价。
- **模板**：使用市场 Docker 模板或自带镜像。选择报价时核对驱动、带宽和可用显存。
- **最佳实践**：定期 `torch.save` / `rsl_rl` checkpoint；避开无 reliability 过滤的极低价主机

```mermaid
flowchart LR
    Filter["筛选主机 ($/hr / VRAM / DLPerf / reliability / 上传带宽)"] --> Market["Vast.ai P2P 竞价市场租卡 (按秒/小时计费)"]
    Market --> Docker["Docker 模板运行 (RL 训练 / 渲染 / 超参 sweep / PPF 求解)"]
    Docker --> Ckpt["定期保存 Checkpoint (torch.save / rsl_rl)"]
    Ckpt -->|"应对无 SLA 中断"| Docker
```

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：Vast.ai 为商业闭源 GPU 算力租赁平台，核心调度与计费系统不开源。

## 常见误区或局限

- **停止与销毁**：停止计算后仍有存储账单，且重启受原主机空闲 GPU 约束。销毁前先确认 checkpoint 和日志已有副本。
- **多卡规格**：主机硬件与网络各自报价，多卡训练前核对 NVLink 或其他互连。
- **传数带宽**：上传大数据集前看主机网络评分。

## 关联页面

- [国外 GPU 云平台选型](../comparisons/international-gpu-cloud-platforms.md)
- [RunPod](./runpod.md)、[Lambda Cloud](./lambda-cloud.md)
- [Reinforcement Learning (RL, 强化学习)](../methods/reinforcement-learning.md)：常用于大规模仿真强化学习（如 rsl_rl）的低成本弹性算力训练与超参数搜索，需配合定期 checkpoint 机制。
- [机器人策略学习流程 · Robot Policy Learning](../methods/robot-policy-learning.md)：为机器人策略训练与离线数据处理提供按秒计费的 GPU 算力底座，支持可中断恢复的实验迭代流程。

## 推荐继续阅读

- [Vast.ai 实例计费与类型](https://docs.vast.ai/guides/instances/pricing)

## 参考来源

2026-12-30 复核。实例计价、账单和管理文档核对了租用类型、停机存储和恢复约束。

- [Vast.ai 官方资料](../../sources/sites/vast-ai.md)
