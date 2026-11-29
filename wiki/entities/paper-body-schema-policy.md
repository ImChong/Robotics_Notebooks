---
type: entity
project_id: body-schema-policy
tags: [paper, mbzuai, humanoid, loco-manipulation, imitation-learning, diffusion-policy]
status: complete
updated: 2026-11-29
arxiv: "2611.22713"
project: https://www.lechen-zhang.com/BSP/
summary: "BSP 用机器人运动学树组织视觉查询与动作去噪，用较小的模仿学习策略生成全身移动操作动作，再由独立低层执行。"
original:
  - ../../sources/papers/body_schema_policy_arxiv_2611_22713.md
sources:
  - ../../sources/papers/body_schema_policy_arxiv_2611_22713.md
  - ../../sources/sites/body-schema-policy.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/action-chunking.md
  - ./paper-diffusion-policy.md
  - ./paper-loco-manip-161-075-simple.md
  - ./paper-loco-manip-161-156-psi0.md
  - ./holomotion.md
---

# BSP：以身体图式连接视觉与高效移动操作 / Body Schema Policy: Body as the Vision–Action Interface for Efficient Robot Loco-Manipulation

## 一句话定义

BSP 是一种视觉模仿学习策略：用运动学树上的关节和连杆组织各身体部位的视觉证据及动作去噪，生成动作块交给独立低层执行。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| BSP | Body Schema Policy | 以身体图式组织感知与动作的策略 |
| FK | Forward Kinematics | 按运动学链将关节运动组合成连杆位姿 |
| IL | Imitation Learning | 用示范学习观察到动作的映射 |
| DDPM | Denoising Diffusion Probabilistic Model | 从带噪示范学习条件去噪，推理生成动作块 |
| FiLM | Feature-wise Linear Modulation | 用身体条件对共享时序解码器的特征逐通道调制 |
| WBC | Whole-Body Control | 让高层动作在低层由机器人全身协调执行 |

## 为什么重要

同一张头部相机图像对手和底盘的意义不同：抓取需要局部物体信息，转身行走要看更广的场景。BSP 让动作坐标分别读取身体相关视觉线索，考察在专用技能中加入人的身体结构式归纳偏置，能否在不扩到数十亿参数的情况下改善全身协调。

| 项目 | 内容 |
|---|---|
| 机构 | 穆罕默德·本·扎耶德人工智能大学（MBZUAI） |
| 版本 | arXiv:2611.22713v1，2026-11-17 UTC |
| 实验 | SIMPLE 仿真 G1、ManiSkill-HAB 仿真 Fetch、G1 真机 |

## 核心原理与方法

1. **身体图式：** 每个去噪步将带噪动作块、步号和本体状态映射成关节、连杆和全局 token。树内关节目标读取对应关节和父连杆，基座速度等树外指令读取全局 token 并叠加坐标嵌入。
2. **神经螺旋算子：** 从关节 token 预测潜坐标，在每条父子边把可学习的旋转/平移螺旋变换作用于父连杆特征（左右两乘并混合通道），再用子连杆特征回写该关节。拓扑来自机器人形态；潜特征、螺旋轴和混合参数并非直接测得的物理量。
3. **按身体查询视觉：** 图像经预训练 DINOv2 编码为 patch。周期块用关节与父连杆组成的查询，以及全局查询，分别从全部 patch 中取证；注意力查询随动作假设变化。多相机输入时可按相机所在连杆标识视图。
4. **逐坐标条件、共享解码：** 各动作坐标用不同身体条件，但共享 FiLM 条件的时序 Conv1D 去噪器。训练用示范动作块的 DDPM 噪声预测，部署复用视觉 K/V 并重放 CUDA Graph，执行预测动作块后再观测。

```mermaid
flowchart LR
    I["第一人称 RGB"] --> V["DINOv2 patch 与视觉 K/V"]
    S["本体状态 + 去噪步号"] --> T["初始化关节 / 连杆 / 全局 token"]
    X["当前带噪动作块"] --> T
    T --> N["运动学树上的螺旋特征传播"]
    N --> Q["身体自注意力与逐部位视觉查询"]
    V --> Q
    Q --> C["树内关节条件与树外全局条件"]
    C --> F["共享时序解码器预测噪声"]
    F --> D{"去噪完成？"}
    D -->|"否，更新动作假设"| X
    D -->|"是"| A["动作块：关节目标 + 控制器命令"]
    A --> W["独立低层执行"]
```

## 评测与局限

| 条件 | BSP | Ψ₀ | Diffusion Policy |
|---|---:|---:|---:|
| SIMPLE 仿真总成功数（9 任务 × 3 难度 × 10 条固定 episode） | **221/270** | 220/270 | 111/270 |
| SIMPLE L2（物体与机器人位姿变化） | **71/90** | 63/90 | 26/90 |
| SIMPLE 参数量；动作块延迟（RTX 6000 Ada） | 35.0M；13.9 ms | 2.63B；148.2 ms | 84.3M；394.0 ms |
| G1 真机：推车 / 脚踏开桶投放 | **8/10 / 8/10** | 7/10 / 6/10 | 3/10 / 0/10 |
| G1 真机动作块延迟（RTX 5090） | **17.4 ms** | 137 ms | 284 ms |

- **SIMPLE：** 每任务约 100 条示范，使用 GR00T N1.6 的解耦全身控制器。作者按固定测试回合统计成功数，未报告主表跨训练种子的方差。221 对 220 不足以断言显著优于 Ψ₀；约 75 倍是该处部署模型的参数量比值，不适用于真机配置。
- **真机：** 三种方法用同样的每任务 15 条示范和 10 种初始布置；G1 具备 29 个身体关节和两只各 7 DoF 的 Dex3-1，策略经 HoloMotion v1.4 指挥 43 个关节。16/20 是小样本任务成绩，不是通用成功率。
- **Fetch：** 在 ManiSkill-HAB 仿真中，用头部与手部 RGB、本体及语言分别训练开冰箱、关冰箱和放置。BSP 依次为 34.4%、20.6%、16.5%；按三种子均值，每种子 1,008 回合，不能当作同一策略跨本体零样本迁移。
- **消融与分析：** 三项 SIMPLE 单种子模块对照中，完整模型为 75/90，将按身体读 patch 换成共享汇聚视觉后为 60/90。第 5 次去噪的低于 2° 为示范训练帧上的下一步关节命令统计，不是测试或真机跟踪误差。螺旋算子的 FK 外推改善也不等于任务外推；论文称身体语义缺失的低层潜命令会削弱结构收益。

## 与其他工作对比

- [Diffusion Policy](paper-diffusion-policy.md) 同样使用动作扩散，但这里的对照使用共享图像条件；BSP 加入运动学传播和身体部位独立查询。与尺寸近似、同用 DINOv2 的 Patch Policy（177/270）对照，更能减弱仅由参数量或视觉编码器造成差异的解释。
- [Ψ₀](paper-loco-manip-161-156-psi0.md) 有大规模人类视频和人形数据预训练并做任务适配；BSP 复用预训练视觉编码器、使用任务示范训练策略。在 [SIMPLE](paper-loco-manip-161-075-simple.md) 对比的是专用任务结果，不是整个基础模型的语言或迁移能力。

## 结论

在作者所测的闭环任务中，身体结构先验让小型视觉模仿策略在保留独立低层控制的前提下取得接近大型模型的结果。

- 将相机输入、动作坐标与低层执行器定义清楚，再判断是否适合按关节组织去噪。
- 复核效果时把身体结构、视觉查询方式和预训练编码器分别消融，并增加训练种子。
- 测时使用同一硬件，分别报告动作块生成时延、重规划频率与低层控制频率。
- 对位置变化、任务变化、跨本体迁移分别测试，不用 L2 固定位姿集或单次演示替代其他两类证据。

## 工程实践与开放状态

- 先确认低层动作定义：仿真 G1 执行器接解耦运动命令，真机上由 HoloMotion 承接全关节目标；不要把两套配置的参数或时延混用。
- 论文描述 16 步动作块、部署 10 步 DDPM 去噪。13.9 ms 与 17.4 ms 是作者测得的单动作块推理时间，不能反推真机闭环频率。若迁移到不同算力，应分别量测图像编码、去噪、通信和控制。
- 截至 2026-11-29，作者项目页开放架构图、预录视频及可视化，代码仍标记「Code coming soon」；未核验到可下载 BSP 权重、真机示范或论文所指独立补充材料。

## 源码运行时序图

不适用：截至核验日没有作者公开的可运行 BSP 实现。上面的流程图依据论文方法绘制，不是源码调用轨迹。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md) — 高层学习视觉任务，低层协调行走和操作执行。
- [动作块](../methods/action-chunking.md) — 区分一次前向生成的时间与新观察刷新周期。
- [HoloMotion](holomotion.md) — BSP G1 真机设置借用的关节目标执行控制器。

## 参考来源

- [公开原文阅读归档](../../sources/papers/body_schema_policy_arxiv_2611_22713.md) · [PDF](https://arxiv.org/pdf/2611.22713v1) · [HTML](https://arxiv.org/html/2611.22713v1)
- [作者项目页与资源归档](../../sources/sites/body-schema-policy.md) · [作者项目页](https://www.lechen-zhang.com/BSP/)

## 推荐继续阅读

- [读原文 §3.2–3.5](https://arxiv.org/html/2611.22713v1#S3) 对照运动学树、按身体读图与共享去噪解码器。
- [核对 SIMPLE 协议](paper-loco-manip-161-075-simple.md) 后再用三难度对比位置变化与视觉扰动。
