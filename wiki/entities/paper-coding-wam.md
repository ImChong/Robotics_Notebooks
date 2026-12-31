---
type: entity
project_id: coding-wam
arxiv: "2612.42338"
project: https://bwr-hhh.github.io/Coding-WAM/
code: https://github.com/BWR-hhh/Coding-WAM
tags: [paper, wam, coding-agent, digital-twin, in-context-imitation, robotwin, manipulation]
status: complete
updated: 2026-12-31
summary: "Coding-WAM 用编码智能体在当前场景的粗粒度 MuJoCo 数字孪生中验证程序，再将机器人自身的孪生视频作为 WAM 闭环控制条件。七项未见 RoboTwin 任务 54.57%→61.64%。"
original: ../../sources/papers/coding_wam_arxiv_2612_42338.md
sources:
  - ../../sources/papers/coding_wam_arxiv_2612_42338.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/robot-simulation-integration.md
  - ../concepts/digital-twin.md
  - ./paper-zero-wam.md
---

# Coding-WAM：代码验证到孪生视频再到动作

[论文](https://arxiv.org/abs/2612.42338) · [项目页](https://bwr-hhh.github.io/Coding-WAM/) · [代码](https://github.com/BWR-hhh/Coding-WAM) · [模型](https://huggingface.co/ruirui4/Coding-WAM) · [孪生视频](https://huggingface.co/datasets/ruirui4/Coding-WAM)

## 一句话定义

先在当前机器人和场景的物理孪生中用编码智能体求解、验证任务，再把验证通过的模拟视频给世界动作模型执行，而不直接重放仿真关节轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World Action Model | 从未来画面生成控制动作 |
| RGB-D | RGB and Depth | 彩色和深度图像 |
| IK | Inverse Kinematics | 逆运动学 |
| VAE | Variational Autoencoder | 视频潜表示编码 |
| CFG | Classifier-Free Guidance | 引导参考条件 |
| SE | Standard Error | 标准误 |

## 为什么重要

人类参考视频往往与当前机器人本体、相机、目标位置不一致。代码程序可执行、可检查，粗粒度物理孪生把当前场景的目标和动作顺序传给 WAM；后者闭环使用真机观测，缓解直接执行不准确仿真轨迹产生的偏差。

## 核心机制

1. 输入 head RGB-D、相机内外参、腕相机RGB、初始关节状态与机器人模型。利用深度反投影、RANSAC 台面、机器人渲染掩码、深度连通分割及颜色拟合盒、柱、碗、盘；不是完整材质或功能重建。
2. ImagineKit 暴露 edit、plan、check：修复几何并绑定指令对象，组合 pick/place/press/arc 等技能，IK 和碰撞筛选，刚体接触而非粘接物体；核验终态与未计划接触。每条程序最多10轮，名义通过并在6次扰动复演（平移标准差5mm、转角3°）多数通过。任务判据不能为了通过而放松；预算用尽不等于成功。
3. 从标定头相机20Hz渲染、均匀重采样61帧，不强制执行时长。用同一个 VAE 编码成 clean prefix。参考只被视频流读取，动作流根据机器人历史及预测未来图像产生动作。语言关闭，视频 CFG w=5；每次推进预测块并附加真实观测。原始图像纹理来自真实观测。
4. 训练参考来自真实示范动作在其孪生的回放，而非智能体生成的任意不同解法。Zero-WAM/Wan2.2-TI2V-5B 两流模型分别微调；RoboTwin 42任务4109段（2009有效现成+2100新专家演示），前8040步先用2009、后8040步用全量。比较的两个模型数据、步数和初始权重一致。真机另用216示范6480步微调。

```mermaid
flowchart LR
  P["当前 RGB-D / 标定 / 本体"] --> T["简单几何物理孪生"]
  I["任务指令"] --> A["编码智能体"]
  T --> A --> R["edit / plan / check"]
  R --> V["名义运行与六次扰动核验"]
  V -->|未通过| A
  V -->|通过| H["标定视点渲染 / 61帧"]
  H --> W["Zero-WAM 视频流"]
  O["真实观测历史"] --> W
  W --> X["动作流"]
  X --> E["执行动作块"]
  E --> O
```

## 源码运行时序图

公开仓库仅提供下游评测，非完整 ImagineKit。

```mermaid
sequenceDiagram
  participant R as run_eval.sh
  participant M as make_ref_map.py
  participant C as Zero-WAM client
  participant S as Zero-WAM server
  R->>M: released videos / latents / seeds
  M-->>R: task@seed reference map
  R->>S: MODEL_PATH, empty text
  R->>C: fixed seeds, reference map
  C->>S: scene reference and observations
  S-->>C: action chunk
  C->>C: policy rollout and outcome video
  R->>R: summarize.py per-seed statistics
```

## 评测与对比

论文表1，7个从训练剔除的任务，每任务20个专家可解场景种子 × 10回合，1400回合/条件，标准误按场景种子而非把重复试次都视为独立。

| 任务 | 人类参考 | 孪生参考 |
|---|---:|---:|
| 放到秤上 | 39.0 | 59.0 |
| 盖印章 | 70.5 | 82.5 |
| 开微波炉 | 37.5 | 50.5 |
| 移订书机 | 85.5 | 91.5 |
| 面包入篮 | 47.5 | 54.0 |
| 放空杯 | 92.5 | 84.5 |
| 堆三块 | 9.5 | 9.5 |
| 平均 | 54.57±1.78 | 61.64±1.44 |

五项胜、一项降、一项平；与原 Zero-WAM 论文不同训练种子的46.95%非受控对照。70个未见任务演示换错参考，孪生训练动作损失 4.64→5.47e-3（+18%，53/70偏好正确参考），人类训练5.40→5.48e-3（+1.5%，40/70）。训练种类参考替换检验：智能体参考41/70，专家回放40/70，删掉回 home 尾段37/70。

35个独立仿真场景生成成本中位1.7min、最长6.2min、2800输出token；23/35一次成功，34/35首次生成符合任务，一次面包任务漏物体后重生成。该批次不是执行成功率样本。

真机 AgileX Piper 6关节+夹爪绝对目标，30Hz轨迹。训练216段红/银罐，未见蓝罐及新布局：碗9/10、盘8/10、篮7/10，共24/30；操作员停止并判定最终状态。深度从单目 RGB 估计、以已知台面标定对齐，罐采用已知类别名义尺寸（直径6.6cm，高12.2或15.7cm），非无先验几何。每次生成孪生参考中位75s，成功运动中位11.6s。

## 工程实践

- 附录C 真实执行10步视频去噪、20步动作去噪，首块12步(0.4s)，以后24步(0.8s)，30Hz执行完整一块，再等推理，RTX PRO 6000 中位2.2s。稳态执行+推理约3s/块，理论动作播放占比约26.7%，不是连续30Hz闭环决策；低层9步二次拟合平滑，推理时保持位置。
- 仓库提供 Zero-WAM 固定08e2c4a补丁：场景种子不可被替换、task@seed 参考映射、关文本及 SDPA fallback；RoboTwin 固定2eeec322，两个100回合 chunk，按结果MP4文件名汇总；评测端检查缺失/混合运行，不能以视频存在代替独立真机安全判据。重跑采样噪声未固定，作者预计单模型约100 GPU小时。
- HF 两模型合计74.129 GB，数据仓库134.439 MB，有140个视频/140潜变量和7种子表，参考视频320×240/61帧/12fps，VAE latent 为 bf16 [1,48,16,20,30]。7种子表和280文件名逐项核对，2 AST、bash -n、3项原始脚本合成断言通过；未下载权重或运行GPU。

## 局限与风险

仅粗粒度刚体与铰链，柔性物和液体、摩擦差异、遮挡需要进一步处理；开始时孪生参考只生成一次，执行中场景变化不重新想象；每本体需微调。公开代码只有评测、补丁、种子、预生成参考与两个仿真检查点，不包括完整 ImagineKit、训练脚本、真机部署/权重或216个真机演示。开放评测不等于完整系统可复现；物理仿真通过也不是实际安全证明。Apache-2.0 标注，仍需核对上游数据模型条款。

## 论文结论

将已在物理孪生中测试的任务过程编码成视觉参考，能够改善 WAM 的任务条件依赖和部分未见任务成功率；代价是测试时分钟级规划，跟踪控制仍受原模型能力与场景变化限制。

## 关联页面

- [Coding2Anything](paper-coding2anything.md)：跨领域综述将代码作为可执行接口，Coding-WAM 是其机器人场景中的代码验证与下游动作策略组合实例。
- [PodeRUA](paper-poderua.md)：小 VLM 在线生成代码并解析几何和执行，与先通过数字孪生验证再交给 WAM 的路径不同。

- [机器人智能体 Harness](../methods/robot-agent-harness.md)
- [机器人仿真集成](../methods/robot-simulation-integration.md)：物理孪生中的技能和判据与真实机器人执行分开验证。
- [数字孪生](../concepts/digital-twin.md)
- [Zero-WAM](./paper-zero-wam.md)
- [Agentic Robotics 路线](../../roadmap/depth-agentic-robotics.md)

## 参考来源

- [论文及官方版本核对](../../sources/papers/coding_wam_arxiv_2612_42338.md)

## 推荐继续阅读

- [论文附录 A–C](https://arxiv.org/pdf/2612.42338v1#page=15) 对照感知、扰动复演、评测与输出动作协议。
