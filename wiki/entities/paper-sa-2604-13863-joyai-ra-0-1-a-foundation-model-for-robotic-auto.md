---
type: entity
tags: [paper, vla, imitation-learning, egocentric-vision, cross-embodiment, manipulation, jd]
status: complete
updated: 2027-01-02
project_id: joyai-ra-0-1
arxiv: "2604.20100"
venue: "arXiv 2026"
summary: "京东 Joy Future Academy 的 VLA；四类数据经过动作对齐，分三阶段训练，AgiBot G1 六项真机任务平均 0.74 对 0.62；未核实公开模型实现或权重。"
original:
  - ../../sources/papers/joyai-ra-01-arxiv-2604-20100.md
related:
  - ./paper-joyai-ra-05.md
  - ./paper-ego-02-egolive.md
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
sources:
  - ../../sources/papers/joyai-ra-01-arxiv-2604-20100.md
  - ../../sources/papers/sun_awesome_ego_2604_13863_joyai-ra-0-1-a-foundation-model-for-robo.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
authors:
  - "Tianle Zhang"
  - "Zhihao Yuan"
  - "Dafeng Chi"
  - "Peidong Liu"
  - "Dongwei Li"
  - "Kejun Hu"
  - "Likui Zhang"
  - "Junnan Nie"
  - "Ziming Wei"
  - "Zengjue Chen"
  - "Yili Tang"
  - "Jiayi Li"
  - "Zhiyuan Xiang"
  - "Mingyang Li"
  - "Tianci Luo"
  - "Hanwen Wan"
  - "Ao Li"
  - "Linbo Zhai"
  - "Zhihao Zhan"
  - "Xiaodong Bai"
  - "Jiakun Cai"
  - "Peng Cao"
  - "Kangliang Chen"
  - "Siang Chen"
  - "Yixiang Dai"
  - "Shuai Di"
  - "Yicheng Gong"
  - "Chenguang Gui"
  - "Yucheng Guo"
  - "Peng Hao"
  - "Qingrong He"
  - "Haoyang Huang"
  - "Kunrui Huang"
  - "Zhixuan Huang"
  - "Shibo Jin"
  - "Yixiang Jin"
  - "Anson Li"
  - "Dongjiang Li"
  - "Jiawei Li"
  - "Ruodai Li"
  - "Yihang Li"
  - "Yuzhen Li"
  - "Jiaming Liang"
  - "Fangsheng Liu"
  - "Jing Long"
  - "Mingxi Luo"
  - "Xing Pan"
  - "Hui Shen"
  - "Xiaomeng Tian"
  - "Daming Wang"
  - "Song Wang"
  - "Junwu Xiong"
  - "Hang Xu"
  - "Wanting Xu"
  - "Zhengcheng Yu"
  - "He Zhang"
  - "Jiyao Zhang"
  - "Lin Zhao"
  - "Chen Zhou"
  - "Nan Duan"
  - "Yuzheng Zhuang"
  - "Liang Lin"
---

# JoyAI-RA 0.1｜面向机器人自主操作的基础模型

**JoyAI-RA 0.1: A Foundation Model for Robotic Autonomy** 是京东 Joy Future Academy 的视觉语言动作模型。以 [arXiv:2604.20100v2](https://arxiv.org/abs/2604.20100v2) 为准；旧页面路径里的 `2604.13863` 为策展索引误填，保留路径以兼容入链，不代表论文编号。

> 署名核对（2027-01-02）：[arXiv:2604.20100v2 作者元数据](https://arxiv.org/abs/2604.20100v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

把网页图文、第一人称人类操作视频、仿真轨迹和真机示教分阶段训练到同一策略上，再用目标本体的数据后训练，让动作符合目标机械结构和控制格式。

## 英文缩写速查

| 缩写 | 英文全称 | 本文含义 |
|---|---|---|
| VLM | Vision-Language Model | 编码观测与语言，产生语义与空间条件 |
| VLA | Vision-Language-Action | 在视觉、语言和机器人状态条件下生成动作 |
| VQA | Visual Question Answering | 通用视觉与具身问答，含点、框和轨迹等输出 |
| FAST | Frequency-space Action Sequence Tokenizer | 第一阶段的离散动作标记 |
| AdaLN | Adaptive Layer Normalization | 用去噪时间调节视觉语言特征 |

## 为什么重要

它把能规模化收集的人类视频和必须符合硬件约束的机器人动作分开处理，让不同数据可以联合训练，又保留目标本体的适配环节。

## 核心机制

1. **不同数据负责不同监督。** 网页 VQA 提供语义和空间理解，不冒充可执行轨迹；EgoLive 用 60 FPS RGB 录制第一人称操作，包含逐帧子任务标注，先估计人手轨迹再重定向至 ALOHA、Fourier 或 AgiBot G1；仿真与真机轨迹提供不同的动作覆盖。
2. **统一动作表示。** 在可靠外参与末端姿态可用时，用相机系 3 维平移与 3 维轴角表示 6 自由度末端位姿；统一向量允许左右臂、灵巧手和夹爪共存。某本体没有的自由度不计损失或梯度，不是把缺失关节当零目标。
3. **阶段化训练。** VLM 协同预训练以自回归目标学习回答和 FAST 动作标记；VLA 协同预训练加流匹配目标，保留视觉语言自回归损失；目标本体后训练仅用流匹配损失，端到端更新参数。动作专家把本体状态、可学习的未来查询与加噪动作拼接，用 AdaLN 和 Perceiver 注意力融合 VLM 条件，预测动作块的速度场。

## 流程总览

```mermaid
flowchart TD
    subgraph SRC["多源数据"]
        WEB["网页多模态数据"]
        EGO["第一人称人类操作视频"]
        SIM["仿真轨迹"]
        REAL["真实机器人数据"]
    end
    UAS["统一动作空间：外参可靠时用相机系末端位姿+ 固定维度动作向量，缺失自由度做 mask"]
    EGO -->|"估计人手轨迹并重定向"| UAS
    SIM --> UAS
    REAL --> UAS
    subgraph TRAIN["三阶段训练"]
        T1["阶段 1：VLM Co-Pretraining（自回归损失，含 VQA、FAST 离散动作 token）"]
        T2["阶段 2：VLA Co-Pretraining（自回归损失 + flow matching 损失）"]
        T3["阶段 3：目标机器人 Post-Training（仅 flow matching）"]
        T1 --> T2 --> T3
    end
    WEB --> T1
    UAS --> T1
    UAS --> T2
    subgraph MODEL["模型"]
        IN["多视角观测 + 语言指令 + 本体状态"]
        VLM["VLM：生成带空间信息的视觉语言表征"]
        EXP["感知-动作专家：Perceiver 注意力块，flow matching 预测速度场"]
        IN --> VLM --> EXP
    end
    T3 -.->|"训练得到"| MODEL
    EXP --> OUT["连续动作块 a_t:t+H"]
```

图依据：论文 §3.1–3.5、图 1 与图 3。它描述论文机制，并非已公开代码的调用时序。

## 评测与指标

| 设置 | JoyAI-RA 0.1 | 对照或范围 |
|---|---|---|
| RoboTwin 2.0 仿真，50 项任务 | Easy **90.48%**，Hard **89.28%** | 论文表 1；Motus **88.66% / 87.02%**，同表训练含 2,500 条干净场景和 25,000 条随机场景示范 |
| RoboCasa GR1 Tabletop 仿真 | **63.2%** | 表 2；ABot-M0 **58.3%**；一个模型覆盖 24 项，每项 50 次 |
| AgiBot G1 真机 | 六项任务跨任务均值 **0.74** | π₀.₅ **0.62**；五种场景、每任务 20 次，评分细则见附录 B；不是 Unitree G1 或通用厨房任务通关率 |
| EgoLive 仿真消融 | 只用 JDAgibot **77.62%**，加入 10% / 全量 EgoLive 后 **81.40% / 87.42%** | 表 3；无预训练 **81.64%**；该实验不含独立 VLM 预训练，不等于完整模型 |

单项结果并非都提升：论文中 π₀.₅ 在 Cup、Croissant 高于本模型。表 5 分别报告两阶段使用人类视频的结果 **90.48%**，以及阶段 2 加仿真的对照 **89.10%→90.24%**；不要把两个数当成同一组实验。

## 与其他工作对比

- [JoyAI-RA 0.5](./paper-joyai-ra-05.md) 是后续不同论文，不以其配置或结果回填 0.1。
- [Ego-02 / EgoLive](./paper-ego-02-egolive.md) 是独立的数据相关工作；它的发布或实验不能证明本论文的模型权重、训练配方或评测代码可下载。

## 源码运行时序图

**待核对（官方模型、权重与代码均未发布）**：已核对 [arXiv:2604.20100v2](https://arxiv.org/abs/2604.20100v2) 及作者项目页仓库 [`JoyAI-RA/JoyAI-RA.github.io`](https://github.com/JoyAI-RA/JoyAI-RA.github.io/blob/f73f87c7d3227d7801b9eebaa2f2f69bc30981d0/site.config.js)：站点 `site.config.js` 的 Code/Hugging Face/ModelScope 字段均为空占位，目前尚无可运行的源码入口，暂无法绘制源码运行时序图。

## 工程实践

若借鉴其动作接口，先验证相机外参与姿态约定，再按本体映射动作槽、遮蔽不具备的自由度；把目标本体的后训练数据单独做版本记录。

## 局限与开放边界

论文给出[项目页](https://joyai-ra.github.io/)。当前可查到的 [同名站点快照](https://github.com/JoyAI-RA/JoyAI-RA.github.io/blob/f73f87c7d3227d7801b9eebaa2f2f69bc30981d0/site.config.js) 自标为展示模板，Code、Hugging Face、ModelScope 字段均无链接。截至本次核对，未见 JoyAI-RA 0.1 的官方模型权重、训练/部署/评测实现，故不绘制机器人源码时序，不声称运行仿真或真机。论文引用的公开数据也不等于团队自采数据或完整训练混合物已公开。

## 结论

**跨本体复用的是视觉语义和对齐后的动作监督，不代表目标机器可零样本部署。** 最值得复核的是任务匹配程度：同域视频的增益并不覆盖每项任务，比较时应分别看完整模型、目标本体后训练和各数据消融。

## 关联页面

- [VLA](../methods/vla.md) · [模仿学习](../methods/imitation-learning.md) · [机器人操作](../tasks/manipulation.md) · [遥操作](../tasks/teleoperation.md)
- [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)：原收录编号 092/249。

## 参考来源

- [论文原文归档](../../sources/papers/joyai-ra-01-arxiv-2604-20100.md)
- [arXiv v2 HTML](https://arxiv.org/html/2604.20100v2) · [PDF](https://arxiv.org/pdf/2604.20100v2) · [作者指定的项目页](https://joyai-ra.github.io/)

## 推荐继续阅读

- [原文 §3–4 与附录](https://arxiv.org/html/2604.20100v2)：对照动作对齐、数据消融和按任务评分。
