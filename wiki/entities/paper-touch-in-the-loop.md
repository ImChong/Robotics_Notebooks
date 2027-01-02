---
type: entity
project_id: touch-in-the-loop
tags: [paper, robot-learning, buaa, nus, fudan]
status: complete
updated: 2027-01-02
arxiv: "2612.13532"
project: https://bl9cksheep.github.io/touch-in-the-loop/
code: https://github.com/bl9cksheep/touch-in-the-loop-code
original:
  - ../../sources/papers/touch-in-the-loop.md
sources:
  - ../../sources/papers/touch-in-the-loop.md
  - ../../sources/repos/touch-in-the-loop.md
  - ../../sources/sites/touch-in-the-loop.md
related:
  - ../methods/generative-world-models.md
  - ../methods/tactile-impedance-control.md
  - ../methods/robot-sensor-integration.md
summary: "TouchCompass 用实时触觉分别修正正在执行的动作和下一动作块的去噪；TouchAtlas 提供含恢复与失败的视触觉示范。"
authors:
  - "Moyang Liu"
  - "Chen Gao"
  - "Yuhang Zheng"
  - "Yujie Zang"
  - "Qingda Hu"
  - "Yupeng Zheng"
  - "Yizhou Hong"
  - "Zhiwei Yang"
  - "Shuicheng Yan"
  - "Si Liu"
  - "Wenchao Ding"
---

# 面向富接触操作的分层视触觉世界动作模型 / Touch in the Loop: Hierarchical Visuo-Tactile World Action Models for Contact-Rich Manipulation

> 署名核对（2027-01-02）：[arXiv:2612.13532v1 作者元数据](https://arxiv.org/abs/2612.13532v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

TouchCompass 把触觉反馈同时用于当前动作修正与下一动作块预测；TouchAtlas 覆盖 32,081 条轨迹、105 项任务与 26 种接触行为，其中包含恢复、部分成功和失败。2026-12-30 复查：官方已公开模型结构与采集工具，尚未发布完整训练、推理链路和检查点。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WAM | World Action Model | 联合建模未来观察与动作 |
| CRAC | Contact-Reactive Action Correction | 实时触觉门控动作残差 |
| SIM | Streaming Interaction Modulation | 用实时触觉更新下一段计划 |
| VLA | Vision-Language-Action | 视觉语言动作策略或实验对照 |
| SR | Success Rate | 任务达成比例，区别于过程或归一化分数 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 北京航空航天大学、新加坡国立大学、它石智航、复旦大学、中国科学院自动化研究所 |
| 论文 | arXiv:2612.13532v1 |

## 核心原理

§3–4 与附录 A–B：TouchAtlas 有 32,081 条轨迹、105 项任务、26 种接触行为。TouchCompass 区分活触觉对当前动作的修正、交互状态对下一块预测的修正。验证时同步记录触觉采样、下发动作和下块预测的更新时刻。三条路径不是同一个控制频率：

- 慢通路联合预测未来视觉、触觉和动作。每块 18 条指令，机器人按 15 Hz 执行约 1.2 秒；论文用 A100 做五步去噪，生成下一块约需 1.0 秒，与当前块部分重叠。
- 快通路 CRAC 每 33 ms 更新一次动作残差；机械臂在自己的 15 Hz 控制步应用最新残差，并非以 30 Hz 下发动作。
- 中频通路 SIM 每四张触觉帧（约 133 ms）聚合触觉及修正，形成交互状态，影响正在去噪的下一块。

```mermaid
flowchart LR
  OBS["同步 RGB 触觉和状态"] --> WAM["慢通路：联合预测下一动作块与未来观察"]
  WAM --> NOM["当前名义动作与预测触觉"]
  OBS --> LIVE["实时触觉与状态"]
  LIVE --> CRAC["快通路 CRAC：动作残差"]
  NOM --> CRAC
  CRAC --> ACT["15 Hz 执行"]
  LIVE --> SIM["中频 SIM：聚合交互状态"]
  CRAC --> SIM
  SIM --> WAM
  ACT --> OBS
```

## 源码运行时序图

固定公开提交 [a1711e46](https://github.com/bl9cksheep/touch-in-the-loop-code/tree/a1711e46d30e01c9d6d1a3e0dc89883950979ad0)。下图是已发布的 Hephaestus 采集、审核和导出入口，不是尚未发布的模型在线闭环调度器。

```mermaid
sequenceDiagram
  participant Op as 操作员
  participant CLI as hephaestus.cli
  participant Rec as record.acquire
  participant IO as devices.station
  participant W as episode.StreamWriter
  participant QC as quality.assess
  participant E as export.targets
  Op->>CLI: preflight 和 record
  CLI->>IO: 按设备序列号绑定七路流
  CLI->>Rec: 启动各路采集和写入线程
  loop 各自采样周期
    Rec->>IO: 读取观测
    IO-->>Rec: 数据
    Rec->>W: 写采集与可用时间和样本
  end
  Rec-->>CLI: 写完后发布 episode
  Op->>CLI: check 和 review
  CLI->>QC: 评估间隔、年龄、冻结及可用延迟
  QC-->>Op: 标记需复审的轨迹
  Op->>CLI: export 审核记录
  CLI->>E: 30 Hz 对齐状态和目标
  E-->>Op: NPZ 与 index.json
```

模型端 `TouchCompass.forward` 仅调用 `wam`；`crac` 和 `sim` 是独立可调用模块，未见把三者接成论文异步在线推理的调度入口。WAM 接受已编码的 Wan2.2 TI2V latent、umT5-XXL 文本向量和各路历史/未来时间戳，输出未来三模态速度场，不直接把原始图像变成真机指令。

## 工程实践

### 模型张量与频率合同

| 模块 | 输入 / 输出 | 工程口径 |
|---|---|---|
| WAM | 视觉、触觉各 B×2×48×F×16×16；动作 B×A×10；文本 B×L×4096；三模态噪声时间 B×3 | 30 层，视觉宽 3072、触觉/动作各 1024；共享 24×128 注意力；历史帧与未来帧默认每传感器 8/3，历史动作 48、未来动作 18 |
| CRAC | 双指 RGB、预测触觉 latent、10D 本体状态、10D nominal action | 三组 256D 特征经 MLP 产生 10D 残差及 sigmoid 门控，修正值为 nominal + gate × residual；30 Hz 设计频率与 15 Hz 执行频率分开 |
| SIM | B×4×778 的反馈窗口与 B×512 隐状态 | 两层因果 Transformer + GRU，输出 B×4×512 interaction tokens；只接入未来触觉/动作分支，约每 133 ms 更新一次是论文调度设计，并非当前模块自己启动的定时线程 |

README 的 meta-device 示例报告默认架构 6,766,762,014 参数，约 6.77B；仅参数按 BF16 两字节计约 13.53 GB，不含编码器、缓存和激活，不能据此推断真机能实时运行。当前公开模块无预训练检查点。

### Hephaestus：采集和数据验收

- 双 RGB 相机、双 Xense 触觉各 30 Hz；机械臂、夹爪与腕部力矩各 120 Hz（均为配置频率），七路分别限长队列、独立写线程。每条样本保存两个时钟字段，未完成文件保留为 partial。官方文档估算原始流约 160 MB/s。
- `quality.assess` 检查频率偏差、丢帧估计、最大间隔、100 ms 观测年龄、p95 可用延迟、冻结画面与覆盖区间；标注保留预期条件与实际观测、四种 outcome、1–5 质量分及失败原因。独立的物理身份标签和设备曝光时间仍需要外部核验；采集实现对 RGB 以读取返回的主机时间充当记录时间，其他流以读取开始时间为近似，不能将差值直接当作传感器真实曝光到可用的完整时延。
- 导出按 30 Hz 网格选取截至该时刻的 arm/gripper 样本。状态是实际末端位姿和实测夹爪位置；动作使用下一网格的末端位姿和请求夹爪位置，N 个 state 对应 N−1 个 action。10D 各列：0–2 位置（m），3–8 旋转矩阵前两列（各三维），9 Robotiq ticks（0 开到 255 闭）。这不是论文 15 Hz 在线控制器的直接执行日志；此外，`Stream.at` 以记录时间选样，非依据 available_at 筛选，在线回放仍须查可用时间避免提前使用数据。
- 本次复查在 CPU 上解析 24 个 Python 文件，跑通 7 个原仓无磁盘或模拟设备的单元测试，并用合成七路数据验证 30 Hz 对齐、下一时刻动作标签与当前状态对齐、可用时间与 QC。未运行依赖 PyTorch/OpenCV 的模型及视频测试，也没有真机采集或训练。

### 开放状态（2026-12-30）

| 资源 | 当前证据 |
|---|---|
| [官方代码](https://github.com/bl9cksheep/touch-in-the-loop-code) | Apache-2.0；已有 TouchCompass 网络结构、Hephaestus CLI、采集/审核/导出源码和测试。训练、完整推理及预训练检查点仍待发布 |
| [TouchAtlas 数据](https://huggingface.co/datasets/bl9cksheep/TouchAtlas) | HF API 显示自动 gated，CC BY-NC 4.0；快照列出 1,803 个 tar.zst 文件及 download_link.txt。归档数量不等同于论文 32,081 条全部轨迹；未下载、清点内部 episode，匿名读取 README 返回 401 |
| [TouchCompass 模型](https://huggingface.co/bl9cksheep/TouchCompass) | HF API 显示人工 gated；快照仅 README 和 .gitattributes，未见权重文件；匿名读取 README 返回 401 |

## 评测

表 2 八项真机任务等权平均归一化任务分 73.75，经 TouchAtlas 预训练为 79.75，不是两种成功率。官方项目页复核各任务分数：预训练后齿轮装配从 85 降至 80，其余七项提高。数据完整性和可复现条件见开放状态。

## 对比与消融

表 4 在齿轮装配与擦拭花瓶两项真机任务保持 CRAC 开启，比对 SIM 开关：下发的末端目标在相邻动作块的跳变量由 5.391 mm 降至 1.079 mm。这不是实测末端轨迹误差；结论限于两个任务。

## 局限与风险

结果来自 xArm7、Robotiq 2F-85 与双指 Xense G1-WS 配置。表 2 是八项真机任务的归一化分数，不是每回合成功比例；预训练均分提升不意味着八项都提升。未进行独立真机复验。公开源代码的门控残差并非形式化安全证书，单元测试也不等同于任务性能复现。

## 结论

复现时先对齐 **同步 RGB 触觉和状态** 的输入条件，再对照原文结果。

- 单独记录 **中频聚合交互状态** 的效果，不以模块指标替代端到端结果。
- 保留论文基线、样本数与试验设置，分开报告成功率和其他分数。
- 公开内容以本页所列版本为准，不用演示或发布承诺替代实现。

## 关联页面

- [生成式世界模型](../methods/generative-world-models.md)：将实时触觉反馈用于修正下一块预测。
- [WAM 纵深路线](../../roadmap/depth-wam.md) 和 [接触操作纵深路线](../../roadmap/depth-contact-manipulation.md)：已挂载的阅读入口。

- [Tactile Impedance Control（基于触觉反馈的阻抗控制）](../methods/tactile-impedance-control.md)
- [Robot Sensor Interface and Integration · 机器人传感器接口与集成](../methods/robot-sensor-integration.md)

## 参考来源

- [touch-in-the-loop · papers](../../sources/papers/touch-in-the-loop.md)
- [touch-in-the-loop · repos](../../sources/repos/touch-in-the-loop.md)
- [touch-in-the-loop · sites](../../sources/sites/touch-in-the-loop.md)

## 推荐继续阅读

- [Touch in the Loop: Hierarchical Visuo-Tactile World Action Models for Contact-Rich Manipulation](https://arxiv.org/abs/2612.13532v1)
