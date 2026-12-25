---
type: entity
project_id: decode-long-video
arxiv: "2612.18615"
project: https://shawksliang.github.io/DECODE/
code: https://github.com/shawksliang/DECODE
tags: [paper, video-generation, world-models, autoregressive, self-distillation, diffusion, lora, hku]
status: complete
updated: 2026-12-25
related:
  - ../methods/generative-world-models.md
  - ../methods/video-generation-workflow.md
  - ./paper-sa-2506-08009-self-forcing-bridging-the-train-test-gap-in-auto.md
  - ./paper-longlive-2-nvfp4-long-video-generation.md
  - ./paper-driftworld.md
original:
  - ../../sources/papers/decode_arxiv_2612_18615.md
sources:
  - ../../sources/papers/decode_arxiv_2612_18615.md
  - ../../sources/repos/decode.md
summary: "DECODE通过在线漂移嫁接、频率投影监督与首块锚点，将长视频自然运动变化与累积误差部分解耦；在Self Forcing、LongLive的Wan2.1基座上做LoRA后训练，240秒VBench-Long分别82.16→83.68、83.79→84.07。公开推理代码与两LoRA，训练和数据处理未开放。"
---

# DECODE：把不可预测内容与长视频漂移分开

[论文](https://arxiv.org/abs/2612.18615) · [项目主页](https://shawksliang.github.io/DECODE/) · [官方代码](https://github.com/shawksliang/DECODE) · [LoRA权重](https://huggingface.co/shawks19/DECODE)

| 机构 | Philo AI、香港大学 |
|---|---|
| 作者 | Xiaoxi Liang、Yishan Huang、Jiasheng Zhang、Renlong Chen |
| 提交 | 2026-12-11，arXiv v1 |
| 开源 | 推理代码和两LoRA可访问；部分继承实现与权重非商用；训练代码及数据处理暂未公开 |

## 一句话定义

DECODE 不把所有偏离真实视频的内容当作预测错误，而让自蒸馏学生练习修正低频累积漂移，同时保留对合理自然运动的生成自由。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| AR | Autoregressive | 按历史块持续生成 |
| OPSD | On-Policy Self-Distillation | 用同模型的更干净条件监督在线历史 |
| EMA | Exponential Moving Average | 平滑更新的教师参数 |
| LoRA | Low-Rank Adaptation | 冻结基座、训练低秩调整 |
| KV | Key/Value | 注意力历史缓存 |
| VAE | Variational Autoencoder | 像素与视频latent的编解码 |

## 为什么重要

直接把有漂移的生成历史对应到真实未来，通常也会强迫模型拟合无法从当前历史推出的另一种合理运动；MSE取条件均值，可能把纹理抹平。DECODE 的主要启发是明确哪些差异值得修正、哪些是不可预测的细节。适用于长视频世界模型的视觉稳定性研究，并未证明动作条件化或物理预测正确。

## 核心原理

1. **Drift Grafting（漂移嫁接）**：实时学生与干净真实视频共享起点，学生滚动到 offset 后取同时间的差量，将其乘λ并叠加早段干净历史。式：
   $h^D=h^C+\lambda(h^S(T)-h^R(T))$。λ=0.5；它保留了较多可预测内容和模型固有漂移，但仍夹带不相关纹理，不是严格识别物理误差。
2. **Target Projection Supervision（目标投影监督）**：相同噪声块、时间步和文本分别送 EMA 教师，以干净历史预测 $v^T$、嫁接历史预测 $v^B$，$v^*=v^B+P(v^T-v^B)$；P 是每帧每通道5×5 box low-pass。高频目标来自**嫁接历史的EMA教师**，而非当前在线学生自己的输出。干净历史概率1/3，不鼓励对无漂移数据过度修正。
3. **Content-root Anchor（开头锚点）**：冻结基座监督开头2chunk，避免后训练损害起点并传入后续历史；它是训练loss，不是推理时额外教师分支。

```mermaid
flowchart LR
  real["真实视频干净历史"] --> graft["嫁接在线漂移"]
  roll["学生长程自行生成"] --> graft
  real --> teacher["EMA教师干净历史预测"]
  graft --> base["EMA教师嫁接历史预测"]
  graft --> student["在线学生预测"]
  teacher --> project["低频差量修正目标"]
  base --> project
  project --> loss["投影MSE"]
  student --> loss
  frozen["冻结基座开头预测"] --> anchor["首块锚点MSE"]
  student --> anchor
  loss --> update["更新LoRA"]
  anchor --> update
```

训练：346真实视频，495偏移样本，3 latent帧/chunk，历史33块，前6暖身、27块×4投影查询、首2×4锚点查询，共116监督查询/样本。作者使用Wan2.1-T2V-1.3B基座，rank256 LoRA，300步，两张H100、每GPU batch1；表S9估计27 H100 GPU-hours，不能当作普通显卡实测或总预训练成本。

## 评测与对比

第一批120个MovieGen prompt、240秒、4步推理，作者 Table 1：

| 模型 | VBench-Long | 图像质量漂移 ↓ | 色漂 ΔE ↓ | 第4分钟锐度 ↑ |
|---|---:|---:|---:|---:|
| Self Forcing | 82.16 | 1.44 | 9.43 | 0.96 |
| + OPSD-V | 82.62 | 0.77 | 8.96 | 0.75 |
| + DECODE | 83.68 | 0.58 | 4.96 | 0.89 |
| LongLive | 83.79 | 0.76 | 7.29 | 0.70 |
| + OPSD-V | 83.54 | 0.99 | 6.95 | 0.67 |
| + DECODE | 84.07 | 0.38 | 5.35 | 0.76 |

- Sharpness是细纹理能量相对同提示Self Forcing开头10秒归一化，不是绝对锐度。低漂移也可能因为视频已经模糊；Clean Forcing†在LongLive上色漂1.64但锐度仅0.23。
- 60秒总分 Self Forcing 83.48→84.38，LongLive 84.46→84.68。SGF+ 240秒85.75→85.85，但锐度0.85→0.83。不是全部单项指标皆改善。
- C.4 估计高频差量能量中84%是无关纹理，16%为漂移；仅在该模型、滤波器与样本设定有效。D.2六段10秒prompt切换验证需重新计算KV，非闭环机器人控制。
- 与 [Self Forcing](./paper-sa-2506-08009-self-forcing-bridging-the-train-test-gap-in-auto.md) 区别在于其在线历史上的补充LoRA自蒸馏；和 [LongLive 2.0](./paper-longlive-2-nvfp4-long-video-generation.md) 的NVFP4基础设施不是同方法；本论文主要用LongLive 1.3B。与 [DriftWorld](./paper-driftworld.md) 的动作条件机器人rollout有视觉漂移问题上的关联，评测口径不同。

## 结论

DECODE 证明少量后训练可以在两种4步视频生成器上增加视觉长程稳定性，但需要联合看质量、锐度与漂移。

- 不用真实未来中不可预测的纹理全频监督学生；高频保留EMA、自身历史。
- 漂移不是简单高斯噪声，应该来自实际在线生成。
- 保住开头质量；低色漂并不必然说明长视频高质量。
- 推理不增加4步去噪器之外的训练期teacher，不代表实时性已验证。
- 机器人视频仿真还需动作条件和几何、接触、物理一致性的独立验收。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant I as inference.py
  participant P as CausalInferencePipelineLmdb
  participant E as WanTextEncoder
  participant D as WanDiffusionWrapper
  participant S as Scheduler
  participant V as WanVAEWrapper
  I->>P: load config, base and LoRA
  I->>P: text prompt and noise tensor
  P->>E: encode prompt
  E-->>P: conditioning
  P->>P: initialise KV cache
  loop latent chunk
    loop four denoise steps
      P->>D: conditioned noisy chunk
      D-->>P: denoised prediction
      P->>S: add noise for next step if needed
    end
    P->>D: context zero pass to update cache
  end
  P->>V: decode full latent sequence
  V-->>I: normalized video and latents
  I->>I: convert uint8 and write MP4
```

普通官方文本推理使用 generated history、relative sink，不提供 GT latent。输入噪声 [1,T,16,60,104]，60秒T=243、240秒T=963（原函数实际断言通过），输出16FPS、832×480像素帧；不是推理FPS。LMDB还支持诊断性真值替换，需要与纯生成区分。

## 工程实践与局限

- 官方代码固定 b578594e；实查完整33 blob、23 Python AST、5纯函数断言，公开推理进入 `inference.py` 和两套 YAML；本次未下载大权重、未跑GPU。
- 两LoRA均约700 MB，权重不是完整生成器，还要基础generator和Wan2.1。低显存路径存在，但全视频解码仍有显存开销，未验证RTX3070 8GB。
- DECODE新增代码Apache-2.0；NOTICE 说明两件继承的 causal model 文件采用CC BY-NC-SA 4.0，权重也同非商业许可，不能仅看仓库标签便宣称整体商用。
- 配套数据处理和训练代码尚未开放，未核实训练过程或复现作者数值。没有机器人实机、动作预测、动力学或控制周期验证。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)
- [视频生成工作流](../methods/video-generation-workflow.md)
- [Self Forcing](./paper-sa-2506-08009-self-forcing-bridging-the-train-test-gap-in-auto.md)
- [LongLive 2.0](./paper-longlive-2-nvfp4-long-video-generation.md)
- [DriftWorld](./paper-driftworld.md)
- [WAM纵深路线](../../roadmap/depth-wam.md)

## 推荐继续阅读

- [OPSD-V](https://arxiv.org/abs/2607.08766)
- [DECODE 4分钟对照](https://shawksliang.github.io/DECODE/)

## 参考来源

- [论文核读](../../sources/papers/decode_arxiv_2612_18615.md)
- [官方实现与权重核验](../../sources/repos/decode.md)
