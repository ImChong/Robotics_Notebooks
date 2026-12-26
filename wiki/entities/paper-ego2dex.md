---
type: entity
project_id: ego2dex
arxiv: "2612.39252"
project: https://robbyant-research.github.io/Ego2Dex/
code: https://github.com/robbyant-research/Ego2Dex
tags: [paper, dexterous-manipulation, egocentric, wam, vla, fudan, robbyant, shanghai-innovation-institute]
status: complete
updated: 2026-12-25
summary: "Ego2Dex 用人手关键点与四类原生机器人手关节建立共享32D潜空间，冻结编码器预训练未来视频与32×82D双手动作的WAM，再用目标机器人示范后训练；真机双臂五任务18→45%，公开后训练及评测代码，权重待发布。"
original:
  - ../../sources/papers/ego2dex_arxiv_2612_39252.md
sources:
  - ../../sources/papers/ego2dex_arxiv_2612_39252.md
  - ../../sources/sites/ego2dex.md
  - ../../sources/repos/ego2dex.md
related:
  - ../methods/vla.md
  - ../methods/generative-world-models.md
  - ../methods/macrodata-egocentric-hand-action.md
  - ../tasks/bimanual-manipulation.md
  - paper-bench2dex.md
  - paper-bidex-100.md
---

# Ego2Dex：用共享人机手部潜空间学习灵巧操作

## 一句话定义

先学会把人手和不同机器人手的关节姿态翻译成同一种32维潜变量，再用第一人称人类操作示范预训练世界动作模型，最终译回目标机器人的原生关节指令。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VAE | Variational Autoencoder | 学习跨手姿态潜空间 |
| WAM | World–Action Model | 联合预测未来视觉与动作 |
| FAAS | Function–Actuator–Aligned Space | 对齐不同执行器的槽位 |
| FK | Forward Kinematics | 由关节角得到指尖几何 |
| DiT | Diffusion Transformer | 视频/动作两路去噪网络 |
| SR | Success Rate | 按任务标准计算成功率 |
| ID/OOD | In-Distribution / Out-of-Distribution | 域内／域外测试 |

## 为什么重要

人类视频有手指关节形态与丰富物体交互，但通常不能直接转成不同机器人的控制指令。Ego2Dex 将手部姿态表达与机器人控制接口拆开：不是把全部2000小时人类视频重新标为某种机器人关节，也不是无需重定向；百万 VAE 配对仍用几何重定向构造。新具身仍需要对应的编解码器以及机器人示范。

| 核心信息 | 内容 |
|---|---|
| 机构 | 复旦大学可信具身智能研究院、蚂蚁灵波科技（Robbyant）、上海创智学院（Shanghai Innovation Institute） |
| 作者 | Qingyu Fan、Yong Wang、Lei Zhou、Jinkun Hao、Tianyu Wang、Yanhong Zeng、Kecheng Zheng、Xing Zhu、Yujun Shen、Zuxuan Wu |
| 原文 | arXiv:2612.39252v1，2026-12-23，20页正文和附录 A–E |
| 工程范围 | 四种灵巧手、仿真三基准及真实 UR7e 双臂；公开后训练和评测代码，不含权重 |

## 核心原理

### 1. Articulation VAE：统一的是手指姿态，不是整个动作

- 人侧 21 个 MANO 关键点×3（腕局部米制、左镜像右、除以固定0.1m）；机器人侧 Sharpa 22、Allegro 16、Shadow 22、Wuji 20 维原生关节，按各自限位归一化。每手独立 Transformer 编/解码（2层、64宽、4头、FFN192），后验32D。
- 100万配对由非公开人数据60万观测、20万扰动、20万分布采样，通过初始 IK 和约束优化得到四手姿态；独立样本延展自重建覆盖。训练五条自重建、四条人→机器人、十二条机器人→机器人，人体 decoder 不接机器人输入。联合归一化坐标重建、关节监督、FK 拇指间距/方向与几何自重建、KL；不是显式 latent 相等损失。
- 60k 更新训练，配对批4096、每手独立批16384、四GPU。训练阶段结束冻结 VAE；后续使用后验均值，保持统一动作坐标。

### 2. 人类 ego 预训练与机器人后训练

Wan2.2-TI2V-5B 视频 DiT 初始化、随机动作 DiT、冻结 Wan VAE/UMT5/Articulation VAE；视频与动作专家联合注意，当前视觉前缀不读带噪未来。RGB 256×320、9帧按4步采样，压为当前+2未来视觉 latent；流匹配同时监督32步动作。800h EgoDex 与1200h非公开资料共15k optimizer 更新、全局batch4096；后训练加入本体测量的投影 token，并更新双方 DiT，不重新初始化动作模型。DexJoCo/Bench2Dex/BiDex/真机分别30k/20k/30k/30k更新。

```mermaid
flowchart TD
    H["人手腕局部21关键点"] --> A["配对几何重定向及独立样本"]
    R["四种原生机器人手关节角"] --> A
    A --> V["五套编解码器：自重建与跨手几何监督"]
    V --> Z["冻结共享32D手姿 latent"]
    E["第一视角RGB、语言、人手腕与手姿"] --> P["视频与动作双专家 ego 预训练"]
    Z --> P
    P --> T["机器人示范后训练"]
    Z --> T
    S["当前RGB、语言及本体状态"] --> T
    T --> D["联合去噪：未来视觉和32步双手动作"]
    D --> C["手型专用解码器及腕部坐标恢复"]
    C --> U["原生手指角和绝对腕位姿"]
```

### 3. 真实部署接口与时间含义

| 字段 | 维度/语义 |
|---|---|
| 策略输入 | 当前单张 RGB、语言、双手状态（各9D绝对腕位姿 + 32 FAAS 槽）和有效掩码；合计82D本体投影为单个4096D token |
| 生成动作 | 32×82；每行0–8左腕相对位姿（3平移+6旋转），9–17右腕，18–49左手32D、50–81右手32D |
| 基准服务输入输出 | D68 绝对姿态/原生关节 padded wire：0–6左腕 xyz+xyzw、7–13右腕、14–40左手27槽、41–67右手27槽；返回32×68，未使用槽由 mask 处理 |
| 真实执行 | 末端腕绝对目标 + 各手原生角；整块相对同一查询时刻腕坐标，不是逐步增量积分；双路10 Euler 更新，条件满足时最多复用3步速度，视频仍计算但不解码 |

DexJoCo控制30Hz，每5步请求（名义6Hz查询），固定3步延迟并混合重叠；迟到时暂停模拟时钟，不能认作真机无限时延裕量。Bench2Dex 20Hz/物理60Hz，执行前16步；BiDex 25Hz/物理500Hz，执行32步。真机同步30Hz执行目标，论文未提供真机查询延迟；L20服务器仿真 amortized 每块197.5/191.5/126.5ms，后者至多四条批处理，非单次端到端真机时延。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant SIM as evaluation simulator
    participant CL as PolicyClient
    participant API as evaluation.serve Policy
    participant TX as PolicyTransform
    participant WM as Ego2DexPolicy.sample_joint
    participant VAE as PolicyCodec
    SIM->>CL: RGB + D68 state + valid + instruction
    CL->>API: POST /predict
    API->>TX: prepare_state
    TX-->>API: D82 state and masks
    API->>WM: RGB text state and noise
    WM->>WM: joint video action Euler integration
    WM->>VAE: decode denormalized hand latent
    VAE-->>WM: native finger joints
    WM-->>API: relative wrist target and native angles
    API->>TX: decode_actions anchored to query pose
    TX-->>API: 32 by 68 absolute targets
    API-->>CL: actions and rng state
    CL-->>SIM: validated action chunk
    SIM->>SIM: benchmark controller executes and scores
```

依据官方 `src/ego2dex/evaluation/serve.py`、`client.py`、`data/transforms.py`、`model/policy.py` 与 `model/codec.py`。这是仿真客户端与服务端的实际公开路径，不是真机 SDK 入口。

## 工程实践

- 后训练：`torchrun ... -m ego2dex.training.train` 支持 scratch/ego，输入对应基准数据及 checkpoints，FSDP2 + AdamW，保存 `step-NNNNNN/hf_ckpt`（恢复还需训练状态）。
- 用 `python -m ego2dex.retargeting` 从 [N,21,3] 米制腕局部关键点生成候选各手关节、FK 指尖和 valid。仓库提供自有姿态 VAE 训练示例，但其目标为自重建、KL、可选后验均值对齐，缺少论文完整16跨手解码几何监督，不可混同。
- 公开后训练/推理/三基准评测与重定向代码；官方权重明确尚未公开，包括 standalone VAE、ego-pretrain、三基准策略。额外1200h非公开数据及真机控制接口未发布。代码需原生BF16 CUDA；当前环境未跑GPU策略。详细版本与许可见[仓库档案](../../sources/repos/ego2dex.md)。

## 操作评测与预训练对比

| 条件 | 无 ego 预训练 | 有 ego 预训练 | 评测 |
|---|---:|---:|---|
| DexJoCo | 51.5±1.4% | 57.8±1.0% | 11任务×3条件×3评测种子×50，4950次 |
| Bench2Dex | 28.1±1.0% | 32.7±0.7% | 8手型任务设置×4条件×3评测种子×50，4800次 |
| BiDex-100 | 27.16% | 31.31% | 106任务各50 ID/50 OOD，10600次 |
| 真实双UR7e + Sharpa Wave W01 | 18% | 45% | 5任务各150示范后训练，20次评测，100次/策略 |

论文 DexJoCo OpenWAM 55.9%、Bench2Dex LingBot-VLA v2 18.9%（作者复现）。前两项固定训练种子42，±是评测种子SD，不是多个训练种子。Bench2Dex 每手任务不同，不能用手型均值比较手本身性能；BiDex OOD 仅6.98%，ID55.64%。真机 GR00T N1.7 41%、π0.5 34%；拧盖本文35%低于π0.5 50%。5项真机采用近似复位同布局、允许最多一次自主恢复；浇水空壶，视觉判定倾斜/放回。

同尺寸 Larger DexLatent 的人→机/机→机指尖误差1.741/4.332mm，本方法1.246/2.863mm；去掉人分支机→机5.139mm。对比基准使用重定向姿态标签，不代表实际接触准确性。官方仓库另报重训 DexJoCo 58.9%、Bench2Dex32.5%、BiDex31.33%，部分基准版本及GPU分布不同，不是独立验证。

## 结论

这一研究的关键价值是把人类示范的手指运动保留在共同潜空间中，再用目标机器人示范对齐执行，而不是构造一个无需适配的万能控制器。

- 换手型先检查32D手姿编码解码及关节限位/坐标。
- 区分政策生成动作82D、服务 wire 68D 和实际关节数量。
- 对齐同一查询腕姿态做位置和旋转恢复，避免逐步误积累。
- 评估同时报告域外、精细接触和真实控制时延，不能只看平均成功率。
- 复现前先查权重、非公开数据和完整训练目标的开放状态。

## 局限与风险

作者报告尚未独立复现，真实验证只有一种双臂手型、任务专用示范，不能推为四种手的零样本真机能力。机器人自重建含训练/选模样本，跨手误差以重定向标签为参照。动态遮挡、接触力与触觉未在该策略输入中显式监督，成功率仍不高。公开权重未发布，原始 VAE 训练与 ego 预训练不可完整复现。

## 关联页面

- [视觉语言动作模型](../methods/vla.md)、[生成式世界模型](../methods/generative-world-models.md)
- [第一人称手部动作数据](../methods/macrodata-egocentric-hand-action.md)、[双臂操作](../tasks/bimanual-manipulation.md)
- [Bench2Dex](paper-bench2dex.md)、[BiDex-100](paper-bidex-100.md)

## 推荐继续阅读

- [论文全文](https://arxiv.org/html/2612.39252v1)、[项目页](https://robbyant-research.github.io/Ego2Dex/)、[官方代码](https://github.com/robbyant-research/Ego2Dex)。

## 参考来源

- [原文归档](../../sources/papers/ego2dex_arxiv_2612_39252.md)
- [项目页归档](../../sources/sites/ego2dex.md)
- [代码归档](../../sources/repos/ego2dex.md)
