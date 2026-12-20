---
type: entity
project_id: paper-sigma0-hitsz-loco-manipulation
arxiv: "2612.23701"
status: complete
updated: 2026-12-20
tags: [robotics, hitsz, vla, loco-manipulation]
summary: "分别学习人手交互和全身协调先验，再用机器人遥操数据训练单一动作专家，联合生成 SONIC 身体潜变量与手关节目标。"
original: ../../sources/papers/sigma0-hitsz-arxiv-2612-23701.md
sources:
  - ../../sources/papers/sigma0-hitsz-arxiv-2612-23701.md
related:
  - ../methods/vla.md
  - ../methods/action-chunking.md
  - ../tasks/loco-manipulation.md
  - nvidia-sonic.md
  - dataset-unifolm-wbt.md
  - paper-sigma-0.md
---

# Σ₀（哈工大深圳）：从人类交互与运动到人形移动操作 / Σ₀: From Human Interaction and Motion to Humanoid Loco-Manipulation

## 一句话定义

分别用人类第一视角视频学习手如何与物体交互和身体如何配合，再以机器人示范教会同一个策略把两种线索结合成可执行动作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| VLA | Vision–Language–Action | 将视觉与语言等条件映射到动作 |
| DiT | Diffusion Transformer | 处理连续运动序列的扩散变换器 |
| FSQ | Finite Scalar Quantization | 给预测的身体潜变量做有限标量量化 |
| DoF | Degrees of Freedom | 自由度；论文平台为 29 DoF 身体与双 7 DoF 手 |

## 为什么重要

同样是拉抽屉，站在正面可能直接伸手，从侧面却要先转身、迈步、调整支撑。手部和全身人类数据不必在同一段录像里共同标注；如何在目标机器人上耦合这两者则仍需要实机接口和机器人监督。

| 字段 | 内容 |
| --- | --- |
| 机构 | 哈尔滨工业大学深圳（Harbin Institute of Technology, Shenzhen） |
| 状态 | arXiv v1 预印本 |
| 作者 | Zerong Guan、Xuhua Song、Duo Liu、Erxin Guo、Jiaxu Kang、Feifan Wen、Shuo Yang、Weili Guan |

## 方法与核心原理

- **交互支路：** EgoDex 双手腕与指尖的 48 维人类动作序列用 FAST 转成离散监督；Qwen3-VL-2B 预训练后交付的是末层多模态隐藏序列，不是直接下发 48 维手轨迹。
- **协调支路：** EgoSuite 与 Ego-Exo4D-HM 监督观测六个、未来五个骨架状态。每个状态 119 维，含 12 个身体关节位姿、参考增量与足接触；条件为 6 帧 RGB（采样相隔 0.2 秒，覆盖 1 秒）及任务文本。推理时走一个 Euler 更新后，在更新后的噪声点读取 11×768 隐特征，不解出完整人类骨架来驱动机器人。
- **动作支路：** 六层 Action Expert 把当前本体状态作为状态 token，先自注意力，再依次交叉注意交互和运动序列。UnifoLM-WBT 后训练联合适配三位专家、冻结 DINOv2，另用任务示范微调；两套先验在每个动作块内复用。

```mermaid
flowchart TD
  V["6 帧第一视角 RGB 与任务文字"] --> I["交互专家 人手序列监督"]
  V --> M["运动专家 骨架重建加预测"]
  I --> A["动作专家 依次读取交互与运动特征"]
  M --> A
  Q["机器人当前本体状态"] --> A
  A --> B["64 维身体潜变量"]
  A --> F["14 维双手关节目标"]
  B --> S["FSQ 加 SONIC v1.1 全身控制"]
  F --> H["Dex3-1 手部控制接口"]
```

## 评测与对比

| 协议 | 结果 | 边界 |
| --- | --- | --- |
| SIMPLE，6 任务 × 3 随机化级 × 20 次 | 92.8%，OpenWAM-α 84.7% | 表 1；每任务 100 条适配示范；强随机化 L2 平均 87.5%，该档最强对照 Cosmos 3 为 78.3% |
| G1 真机，4 任务 × 25 次 | 86/100，对照 Ψ₀ 73/100 | 每任务 100 条遥操示范；下跪拾取、开抽屉取物、换篮和踏板垃圾桶；论文未声称跨本体 |
| SIMPLE 少样本消融 | 10 条/任务 83.3%，无两种人类先验的版本用 100 条/任务 75.0% | 两者有同口径 UnifoLM-WBT 机器人后训练；不是机器人示范总量缩至十分之一，也不是真机少样本结论 |
| SIMPLE 消融 | 串行 92.8%，联合注意力 89.4%，Body-Token VLA 86.1% | 动作预算与数据按论文匹配；Body-Token 对照与完整模型不只差一个注意力开关 |

## 结论

论文支持把两种人类先验分开学、在目标机器人动作空间中结合。

- 迁移检查要分别改变初始相对位姿和操作高度；两任务四个仿真条件的平均成功率是 75.6%，移除两种先验为 48.1%。
- 复现时先比较同一个下游任务上的特征采样层和步数：运动分支一 Euler 步 92.8%，十步 86.1%；不是动作专家也只需要一步。
- 记录任务专用数据、通用机器人后训练及底层控制器各自的成本，不能只按 10 条/任务计算总预算。

## 工程实践

模型每步实际输出 78 维：64 维身体潜变量经 FSQ 交给 SONIC，14 维手目标走独立关节接口。训练张量补到 80 维，填充维不纳入损失。底层身体控制以 50 Hz 执行，不能据此推断上层动作块的重规划频率。机器人遥操示范采集使用 XRoboToolkit 与 G1 的 SONIC 重定向；「无需重定向」限于人类先验预训练轨迹。

**源码运行时序图：不适用。** 未核实到论文专属运行代码，流程图按论文所述接口绘制。

## 局限

目前证据来自指定 G1、SONIC v1.1 与选定任务。测试未验证跨本体直接部署或仅凭人类原始数据控制机器人。此节点与 [Sheng Yin 等的 Σ-0](paper-sigma-0.md)（arXiv:2612.18396）是不同论文。

## 关联页面

- [VLA](../methods/vla.md) · [动作分块](../methods/action-chunking.md) · [人形移动操作](../tasks/loco-manipulation.md)
- [SONIC](nvidia-sonic.md) · [UnifoLM-WBT](dataset-unifolm-wbt.md) · [人形移动操作纵深](../../roadmap/depth-loco-manipulation.md)

## 参考来源

- [原文与核对范围](../../sources/papers/sigma0-hitsz-arxiv-2612-23701.md)

## 推荐继续阅读

- [arXiv v1 全文](https://arxiv.org/html/2612.23701v1) · [上游 UnifoLM-WBT 数据集](https://huggingface.co/collections/unitreerobotics/unifolm-wbt-dataset)
