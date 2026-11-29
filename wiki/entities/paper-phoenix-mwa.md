---
type: entity
tags: [paper, world-action-models, robot-manipulation, flow-matching, scene-representation, casia, tsinghua, nus, fudan, anyverse-dynamics]
status: complete
updated: 2026-11-29
project_id: anyverse-phoenix-mwa
arxiv: "2611.24938"
project: https://openphoenix-team.github.io/Phoenix-pages/
code: https://github.com/Anyverse-Dynamics/Phoenix-MWA
original:
  - ../../sources/papers/phoenix_arxiv_2611_24938.md
sources:
  - ../../sources/papers/phoenix_arxiv_2611_24938.md
  - ../../sources/sites/phoenix-mwa.md
  - ../../sources/repos/anyverse-dynamics-phoenix-mwa.md
related:
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../methods/action-chunking.md
  - ../tasks/manipulation.md
  - ./paper-internw0-delta.md
  - ./paper-ila-interaction-latents-as-actions.md
  - ./paper-physical-canvas-vision-tactile-world-model.md
summary: "Phoenix 用几何与时空双教师蒸馏场景编码器，再用 CS-VAE 将结构与外观分别编码；联合预测未来潜变量和 32 步动作。约 3.93 万小时用于学习表征，只有约 1.22 万小时机器人示范用于 WAM 预训练；六个基准均经专门后训练。"
---

# Phoenix：学习场景结构表征以提升世界–动作模型的泛化｜Learning Scene Structure Representations for Generalizable World-Action Models

| 核心信息 | 内容 |
|----------|------|
| 作者 | Yupeng Zheng、Chaoyue Li、Linbo Wang、Xiang Li 等 |
| 机构 | 中国科学院自动化研究所、无界动力（Anyverse Dynamics）、清华大学、新加坡国立大学、复旦大学 |
| 版本 | arXiv:2611.24938v2，2026-11-20 修订 |

## 一句话定义

把机器人需要理解的几何与物体变化压成一组可生成的潜变量，与视频外观和下一段机器人动作一起去噪，而不是让普通视频潜变量独自承载全部视觉信息。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World-Action Model | 联合预测未来场景与控制动作 |
| CS-VAE | Causal-Semantic Variational Autoencoder | 保留空间网格并因果压缩场景特征 |
| MoT | Mixture of Transformers | 两个专家共享定向注意力，各自处理模态内计算 |
| EMA | Exponential Moving Average | 从蒸馏训练保留平滑后的编码器骨干 |
| UMI | Universal Manipulation Interface | 数据池中的便携式操作示范来源 |
| C2R | Clean2Random | 干净环境示范后训练，在随机化环境评估 |

## 为什么重要

画面还原得像，不代表模型记住了物体相对位置、视角变化与状态转换。[生成式世界模型](../methods/generative-world-models.md)既要学会预测未来，也要选对预测对象。Phoenix 把「外观像不像」和「场景结构对不对」各自建模，再检验这些结构特征能否在扰动下改善[机器人操作](../tasks/manipulation.md)。

## 核心原理

1. **双教师先教表征。** DINOv3 初始化逐帧学生；冻结 VGGT-Ω 和 V-JEPA 2.1-L 分别提供几何（多视图特征、深度）与时空语义（遮挡特征预测）监督，交替更新。训练后只保留 EMA 骨干，教师和适配器不在策略推理环路里。
2. **因果压缩后再建模。** 固定编码器后训练 CS-VAE，九帧先压成五帧再到三帧，对应采样端点 0、4、8，首潜帧只依赖首图；保留 16×16 网格。48 通道场景潜变量与 48 通道 Wan VAE 外观潜变量拼成 96 通道。
3. **定向注意力与流匹配。** 当前视觉 token 只看当前视觉，未来视觉只看视觉，动作 token 可看全部视觉和动作。当前潜帧保持干净，给未来及动作加噪；损失权重是外观 0.5、场景 0.5、动作 1，动作损失屏蔽机器人没有的控制槽位。注意力的方向并不表示未来视频分支显式读取已生成动作。
4. **跨本体预训练与适配。** 表征两阶段使用过滤后的约 39,306 小时（机器人 31.09%、第一视角 63.58%、UMI 5.33%）；WAM 联合预训练只用约 12,221 小时带状态和动作的机器人示范。统一到 80 维状态/动作接口，按机械臂 ID 取八个提示 token，另接语言和状态条件。目标基准仍需示范后训练。按[动作分块](../methods/action-chunking.md)闭环执行：每次预测 32 步，执行数量由基准设定，再用新观测重规划。

## 流程总览

```mermaid
flowchart LR
    pool["过滤后的机器人、第一视角与 UMI 数据"] --> enc["双教师蒸馏 Phoenix Encoder"]
    geo["VGGT-Ω 几何监督"] --> enc
    jepa["V-JEPA 2.1 时空监督"] --> enc
    enc --> cs["CS-VAE 因果聚合与压缩"]
    pool --> rob["仅机器人示范用于 WAM 预训练"]
    rob --> rgb["同步图像、指令、状态与动作"]
    rgb --> wan["Wan VAE 外观潜变量"]
    rgb --> enc
    cs --> vis["拼接 96 通道视觉潜变量"]
    wan --> vis
    vis --> mot["视频与动作专家：定向注意力、联合流匹配"]
    rgb --> mot
    mot --> adap["以目标基准示范后训练"]
    adap --> pred["从当前观测联合去噪未来潜变量和动作块"]
    pred --> exe["按基准执行相应步数，再观测与重规划"]
```

## 实验与评测

| 基准 | Phoenix | 读数边界 |
|------|-------:|----------|
| LIBERO-Plus | 94.8% | 七类扰动共 10,030 评测实例；对照 InternW0-Δ 为 92.8% |
| LIBERO-Pro | 66.5% | 四种设置取平均；任务扰动子项 33.6%，不是最强一项 |
| RoboCasa-GR1 | 82.7% | 24 项仿真任务等权；对照 CF-WAM 为 82.5% |
| RoboTwin 2.0 C2R | 72.4% | 50 个干净示范/任务，随机化评测共 5,000 回合；InternW0-Δ 为 71.9% |
| Bench2Dex | 45.6% | 12 种臂–手组合、26 个任务本体设定；GR00T N1.5 为 28.3% |
| RoboDojo-RealWorld | 30.0% | 三本体、18 项真机任务、180 次试验；OpenWAM-α 为 24.4%，其 Piper 单项更高 |

表 5 固定为**不做 WAM 预训练、直接目标后训练**：LIBERO-Plus 仅外观 76.9%；外观加 Phoenix Encoder（PCA48）84.4%，固定编码器换 CS-VAE 后 88.2%。完整 WAM 预训练及适配为 94.8%，不要把 76.9→94.8 全归给一个模块。图 4 的 RoboTwin 控制实验用 25%→100% WAM 预训练数据时，Phoenix 45.4→72.4%，同口径 Fast-WAM 36.3→47.7%；这不是表 1 中无此预训练口径的 Fast-WAM 1.9%。图 5 则改的是**下游示范**比例：25% 数据下 LIBERO-Plus 91.1%、RoboTwin C2R 58.6%。表 6 在每个基准各 200 个匹配窗口上看八帧未来，RoboTwin 的 Fast-WAM/Phoenix 完整版 PSNR 为 16.51/26.30 dB，其评价对象是各自 rollout 中的未来帧，不是任务成功率。

## 与其他工作对比

- [Fast-WAM](./paper-fast-wam.md) 是外观 VAE 对照；Phoenix 在图 4 的受控数据伸缩实验中显式增加场景潜变量，且论文推理仍联合去噪。不能用本论文的成功率推出它与 Fast-WAM 的端到端延迟关系。
- [InternW0-Δ](./paper-internw0-delta.md) 也用未来结构信息训练策略，但推理走 action-only 路径；Phoenix 将独立压缩的场景和外观同放进视觉联合去噪。只在同一基准的同一设置下使用表 1 的结果对照。
- 项目主页另列 [ILA](./paper-ila-interaction-latents-as-actions.md)（接触示范的运动–触觉潜变量）和 [PhysCanvas](./paper-physical-canvas-vision-tactile-world-model.md)（在视觉–触觉世界模型中交互优化）。它们有独立原文，保留专页；削皮、擦拭、试管与积木演示不计入本论文六个 WAM 基准。

## 结论

Phoenix 的主要证据是场景表征对闭环泛化和训练数据利用的帮助，不是零样本跨本体部署。

- 复现消融时，先固定下游示范与预训练状态，再分别改变编码器和压缩方法。
- 台架验证前先对齐 80 维接口里的坐标、单位和有效维度掩码；共享接口不代表任意新机器人可以直接运行。
- 读取数字时分开看仿真鲁棒性和真机可靠性；RoboDojo 真机平均 30.0%，离可靠部署还有距离。
- 将预测长度与实执行长度分开记录：同样预测 32 步，LIBERO 执行 10 步、Bench2Dex 执行 8 步，RoboTwin C2R 执行 32 步（表 S11）。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Sh as scripts/pretrain.sh
    participant P as scripts/pretrain.py
    participant R as wam.runtime.run_training
    participant D as PhoenixPretrainDataset
    participant T as WAMTrainer
    participant L as WAMTrainingModule / joint96 loss
    participant M as VideoDiT + ActionDiT MoT
    Sh->>P: 用 Accelerate 启动各训练进程
    P->>P: 读取配置并检查资源
    P->>R: run_training(cfg)
    R->>D: build_datasets 创建数据集
    R->>T: 初始化训练模型与 Trainer
    loop 优化步骤
        T->>D: 取观察、状态、动作及有效位
        T->>L: forward(sample, global_step)
        L->>L: 编码视觉并准备未来与动作噪声，保持首潜帧干净
        L->>M: 使用定向注意力及有效 token 掩码
        M-->>L: 视频与动作输出
        L-->>T: 0.5 外观 + 0.5 场景 + 动作损失
        T->>T: 反传、更新及检查点保存
    end
```

按 [main@b624f34](https://github.com/Anyverse-Dynamics/Phoenix-MWA/tree/b624f34d12431e7786c6f86a7259d08f5ba06d38) 的启动器、`runtime.py`、`trainer.py`、`training/module.py` 与 `training/losses.py` 静态核对。图是公开 WAM 预训练路径，不是 Prometheus 的 RTC 执行链路。

## 工程实践

| 入口 | 已核对的范围 |
|------|-------------|
| `main` | WAM 配方和离线启动入口；正式配方 28×8 GPU，全局 batch 4,480，需另备 manifest、文本缓存和原始媒体 |
| `encoder-pretrain` | 已有双教师编码器训练入口和预检；未核实独立 CS-VAE 训练入口，已公开 CS-VAE 权重及模型实现 |
| `post-train` | LIBERO、RoboCasa 和 RoboTwin 有脚本与权重；Bench2Dex 和 RoboDojo 的公开评测仍列待发布 |
| `prometheus` | 已公开采集、策略客户端、动作调度和 RTC 集成例；该示例不是论文 RoboDojo 结果的复现包 |
| 权重和数据 | 官方 Hugging Face 有预训练、编码器及三组下游权重；未核实完整训练语料下载，论文图 S7 明示部分来源非公开 |

落地时先用公开的基准权重及相应模拟器验证归一化、视角顺序和动作前缀，再考虑复训；不同权重和第三方资源的许可分开核对。本次做源码静态与发布文件核验，未运行 GPU 训练、仿真回合或真机测试。

## 局限与风险

结构潜变量不是显式可验证的 3D 接触模型；好看的预测不能替代真机闭环评价。所有基准用了目标后训练；缺失非公开数据和部分基准入口，不能仅凭公开权重完整复跑论文。论文的 10 次去噪不是整机往返时延，也不能用分支里的 RTC 演示延迟替代论文实测。

## 关联页面

- [世界–动作模型](../concepts/world-action-models.md)
- [机器人操作](../tasks/manipulation.md)
- [WAM 纵深路线](../../roadmap/depth-wam.md)
- [Bench2Dex](./paper-bench2dex.md)

## 参考来源

- [Phoenix 论文 v2 归档](../../sources/papers/phoenix_arxiv_2611_24938.md)
- [官方项目页归档](../../sources/sites/phoenix-mwa.md)
- [官方代码与权重归档](../../sources/repos/anyverse-dynamics-phoenix-mwa.md)

## 推荐继续阅读

- [论文 PDF v2](https://arxiv.org/pdf/2611.24938v2)
- [官方项目主页](https://openphoenix-team.github.io/Phoenix-pages/)
- [官方模型文件](https://huggingface.co/AnyverseDynamics)
