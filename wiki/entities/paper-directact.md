---
type: entity
project_id: paper-directact
arxiv: "2612.29037"
code: https://github.com/iPPLab/DirectAct
status: complete
updated: 2026-12-21
tags: [robotics, action-chunking, imitation-learning]
summary: "保留高层模型提供的条件，让动作专家直接回归整块动作而不滚动去噪。"
original: ../../sources/papers/paper-directact.md
sources:
  - ../../sources/papers/paper-directact.md
related:
  - ../methods/action-chunking.md
  - ../methods/imitation-learning.md
---

# DirectAct：动作专家单次直接预测动作块 / DirectAct: Action Experts Can Just Predict the Action Chunk without Denoising

## 一句话定义

保留高层模型提供的条件，让动作专家直接回归整块动作而不滚动去噪。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| VLA | Vision–Language–Action | 以图像和语言为条件产生动作 |
| WAM | World Action Model | 为动作预测提供视觉和未来状态条件的模型 |
| FM | Flow Matching | 本文用来对照多步去噪动作专家的训练方法 |

## 为什么重要

闭环控制不必把动作专家的每一步都视为不可删减；是否需要多步生成，应当与条件是否足以区分多种正确解一起判断。

## 方法与核心原理

把动作专家的输入与目标改为单次输出，和多步及一步基线比较。论文另外构造双路线示范，测试两条路径对同一观测不可辨时，确定性输出会在哪些位置取平均。

```mermaid
flowchart TD
  N0["观测经世界模型或视觉语言模型"] --> N1
  N1["动作专家一次前向"] --> N2
  N2["生成动作块"] --> N3
  N3["执行短窗口并更新观测"]
```

## 评测与对比

Fast-WAM/RoboTwin 的整体分数差距小于 0.25 个百分点；作者报告动作专家 7.74–9.47 倍加速，但整套策略只有 1.19–1.98 倍。

### 原文补充核对

直接预测器沿用动作专家，把投影后的动作内容置零、时间条件固定为 0（保留位置编码），用归一化示范动作块训练。RoboTwin 上把原来训练好的流匹配策略直接改成一步只有 79.06%，重新训练的 DirectAct 为 91.03%，十步流匹配为 91.26%。Franka 真机为 88.5% 对 89.5%，其中插圆柱为 41/50 对 50/50；30 Hz 是动作指令刷新。表 7 实测真机计算链路的专家/整策略约 5.06/44.90 ms，不含感知到电机全链路。

## 结论

**按直接预测目标重训动作专家，可在论文多项基准上接近十步流匹配的整体表现。**

1. 消融时将已有流匹配模型改成一步的结果与直接预测重训的结果分列。RoboTwin 的 79.06% 和 91.03% 分属这两个设置。
2. 在同一观测对应多条可行路线的任务上，检查直接回归是否输出了夹在路线中间的动作。对插入等精度敏感任务，逐项汇报成功率。
3. 部署计时分开记录动作专家、整套策略计算和感知到执行的闭环周期。表 7 的 5.06 ms 与 44.90 ms 对应前两项。

## 工程实践

FastWAM 和 OpenPI 路径接收不同的预处理观测。使用对应的模型身份、检查点和归一化数据，并检查动作块的形状。

**LIBERO Huber 导出。** 作者公布的 `pi_vla_libero_directact_huber` 是 4.89 GiB 的 BF16 Orbax 推理导出，不含恢复训练所需的优化器等状态。动作 7 维、状态 8 维；每次预测 10 步，执行前 5 步后重新观测。需匹配 tokenizer、[检查点配置](https://huggingface.co/ipplab/DirectAct/blob/main/libero/directact/huber/config.json) 和 [LIBERO 归一化统计](https://huggingface.co/ipplab/DirectAct/blob/main/normalization/libero.json)，用 FP32 做动作反归一化。体积是发布文件的数字，不是峰值显存，未验证 RTX 3070 8 GB 能否跑完策略和仿真。

## 源码运行时序图

下图静态核对了 `docs/INFERENCE.md` 所列的 `scripts/infer.py` 命令。输出是归一化的动作数组，可供下一步接入策略或仿真接口。[推理文档](https://github.com/iPPLab/DirectAct/blob/f3400b1df565317c80d5a2f8969bb083652d1e9c/docs/INFERENCE.md) · [命令入口](https://github.com/iPPLab/DirectAct/blob/f3400b1df565317c80d5a2f8969bb083652d1e9c/scripts/infer.py)

```mermaid
sequenceDiagram
  participant CLI as scripts/infer.py
  participant Registry as directact_common.registry
  participant Fast as FastWAM
  participant Pi as OpenPI 策略
  CLI->>Registry: 解析模型身份和检查点
  Registry-->>CLI: 返回配置与权重路径
  CLI->>CLI: 读取预处理观测 NPZ
  alt FastWAM
    CLI->>Fast: 加载原生配置，调用 infer_action
    Fast-->>CLI: 返回动作块
  else OpenPI
    CLI->>Pi: 封装 Observation，调用 sample_actions
    Pi-->>CLI: 返回动作块
  end
  CLI->>CLI: 检查形状与有限值，写动作 NPZ
```

## 局限

演示中同一状态兼容互冲路线时，直接回归可能落到两条路线中间；需分清多样性来自场景可见差别还是同一观测的多种正确动作。

## 关联页面

- [Action Chunking](../methods/action-chunking.md)
- [Imitation Learning](../methods/imitation-learning.md)

## 参考来源

- [作者代码与评测口径](https://github.com/iPPLab/DirectAct/blob/main/docs/RESULTS.md)
- [作者模型卡和检查点](https://huggingface.co/ipplab/DirectAct) · [权重单独条款](https://huggingface.co/ipplab/DirectAct/blob/main/LICENSE.md)（Wan 与 PaliGemma 衍生权重分别适用其条款）· [多路线数据](https://huggingface.co/datasets/ipplab/DirectAct-MultiRoute)（可在清单中检查种子和 A/B 路线，不等于下载了演示轨迹）。
- 仓库的 [许可正文](https://github.com/iPPLab/DirectAct/blob/main/LICENSE) 与 README 说明：项目贡献为 MIT，第三方代码与模型素材保留原条款，不能只靠 GitHub 许可证字段判断。

- [原文与源码核对记录](../../sources/papers/paper-directact.md)

## 推荐继续阅读

- 查看一步流匹配消融、多路线示范对照和真机分项结果。[作者原文 v1](https://arxiv.org/abs/2612.29037v1)
