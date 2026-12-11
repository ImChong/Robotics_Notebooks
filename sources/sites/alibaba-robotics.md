# 阿里巴巴（Alibaba）具身智能与世界模型官方入口与组织核查

> 来源归档（site / org audit）

- **标题：** 阿里巴巴集团（Alibaba Group）具身智能、世界模型与边缘推理体系总览
- **类型：** site / company-research-index
- **机构：** 阿里巴巴（Alibaba Group：达摩院 DAMO Academy / 高德地图 AMAP CV Lab & AMAP-ML / 通义实验室 Tongyi & Qwen / Alibaba Token Hub）
- **成立年份：** 1999 年（1999-06-28 正式成立于杭州，官方关于页面：<https://www.alibabagroup.com/en-US/about-alibaba>）
- **官方入口：** <https://damo.alibaba.com/> · <https://damo.alibaba.com/labs/robotics>
- **入库日期：** 2026-12-11
- **通读：** 已完成
- **核对范围：** 2026-12-11 核对阿里巴巴集团官方介绍（成立年份）、达摩院官方站 `https://damo.alibaba.com/labs/robotics`（HTTP 200）、GitHub 组织 `alibaba-damo-academy` / `amap-cvlab` / `AMAP-ML` / `QwenLM` / `Wan-Video` / `alibaba/MNN` 与 Hugging Face 组织 `Alibaba-DAMO-Academy` / `acvlab` / `GD-ML` / `Wan-AI` 公开仓库与权重清单，以及本库已有 30 项阿里具身与世界模型论文/项目实体节点。

## 组织架构与边界核查（区分蚂蚁集团 Robbyant）

1. **阿里巴巴内部具身智能与世界模型四大研发主力团队：**
   - **达摩院（DAMO Academy，含 RynnBot 团队，常与湖畔实验室 Hupan Lab / 浙江大学 / CUHK 联合署名）：** 主攻自回归动作世界模型与统一具身大脑，GitHub 主阵地为 [`alibaba-damo-academy`](https://github.com/alibaba-damo-academy)，代表作涵盖 `WorldVLA`、`RynnVLA-002`、`RynnBrain 1.0/1.1`、`RynnWorld-Teleop`、`RynnWorld-4D`、`RynnUnify`、`RynnVLA-Latent`、`RynnWorld-Latent`、`Plan4D` 与真机数据引擎 `RoboFlywheel`。
   - **高德地图（AMAP CV Lab & AMAP-ML / GD-ML）：** 分两翼——① **`amap-cvlab`** 专注具身导航、移动操作 WAM、物理世界模型与具身操作系统（`ABot-PhysWorld`、`ABot-M0/M0.5`、`ABot-AgentOS`、`ABot-N0/N1`、`ABot-World-0/0.5`、`ABot-Recon`、`WorldOlympiad`）；② **`AMAP-ML / GD-ML`** 主攻交互式长程可玩世界模型与 3D/空间生成（`DreamX-World 1.0`、`DreamX-Phi 1.0`、`WorldRoamBench`）。
   - **通义 / Qwen 与万相 Wan 团队（Tongyi Lab / QwenLM / Wan-Video）：** 提供底层开源视频扩散基座（`Wan2.1 / Wan2.2`）以及通才操作与导航模型系列（`Qwen-VLA`、`Qwen-RobotSuite`、`Qwen-RobotWorld`、`Qwen-RobotManip`、`Qwen-RobotNav`）。
   - **阿里巴巴集团 Alibaba Token Hub（ATH）及人机跨本体预训练团队：** 与高校联合探索可穿戴第一人称人类数据与人形全身接口对齐（`EgoAlign`、`λ0 / HumanVerse-500`）。
   - **端侧推理底座（`alibaba/MNN`）：** 2019 年 4 月建仓、2019 年 5 月发布 `v0.1.1.2` 的轻量端侧推理引擎（Apache-2.0，16.7k+ Stars），支撑端侧感知与 MNN-LLM 部署验证。
2. **与蚂蚁集团 Robbyant 的独立边界：** 本档案归类阿里巴巴集团及其下属达摩院、高德与通义系列工作；**蚂蚁灵波（Robbyant / 蚂蚁集团旗下）** 在公司路线中已有独立实体与公司路线（`company.html?id=robbyant`），两者在模型谱系、开源组织与评测实体上严格分离、互不混淆。

## 一级研究条目索引与开源概览

| 所属系别 | 核心模型 / 项目 | arXiv / 仓库 | 开源状态核查（2026-12-11） |
|---|---|---|---|
| **边端推理基座** | **MNN** | `alibaba/MNN` | **已开源**（Apache-2.0，16.7k+ Stars，2019-05 首发 `0.1.1.2`） |
| **通义视频与通用策略** | **Wan2.1 / Wan2.2**、`Qwen-VLA`、`Qwen-RobotSuite` 家族 | `2503.20314` / `2605.30280` / `2606.17030` 等 | Wan 完整 Apache-2.0 开源；Qwen-Robot 家族当前多为技术报告或部分权重 |
| **达摩院 Rynn 系列** | `WorldVLA`、`RynnVLA-002`、`RynnBrain 1.1`、`RynnWorld-Teleop`、`RynnWorld-4D`、`RynnUnify`、`RynnVLA-Latent`、`RynnWorld-Latent`、`Plan4D`、`RoboFlywheel` | `2506.21539` 至 `2611.26516` | 开源覆盖率高（`RynnBrain`、`RynnWorld-Teleop`、`RynnUnify`、`RynnWorld-Latent` 为 Apache-2.0；`RynnVLA-002` 代码+HF 权重已放但根缺 `LICENSE`） |
| **高德 ABot 系列** | `ABot-PhysWorld`、`ABot-M0.5`、`ABot-AgentOS`、`ABot-N1`、`ABot-World-0/0.5`、`ABot-Recon` | `2603.23376` 至 `2612.05986` | 分级开放：`ABot-PhysWorld` 公开 I2V/DPO/A2V 代码与部分权重（根缺 LICENSE）；`ABot-AgentOS` 项目页/仓库均 404（未开源）；`ABot-M0/N0/ER` 等部分权重在 HF `acvlab` |
| **高德 DreamX 系列** | `WorldOlympiad`、`DreamX-World 1.0`、`WorldRoamBench`、`DreamX-Phi 1.0` | `2606.11129` 至 `2608.13489` | `AMAP-ML/DreamX-World`（Apache-2.0 推理代码 + HF `GD-ML/DreamX-World-5B` 等 MIT 权重）；训练/RL 脚本未随仓开放 |
| **ATH 人机迁移** | `EgoAlign`、`λ0 / HumanVerse-500` | `2609.38046` / `2610.00438` | `LambdaHumanoid/EgoAlign` 开放 Apache-2.0 数据对齐与仿真回放代码（VLA 训练配方暂参考 OpenPI） |

## 对 wiki 的映射

- 公司主节点：[`wiki/entities/alibaba.md`](../../wiki/entities/alibaba.md)
- 公司横向对照：[`wiki/comparisons/robot-foundation-model-company-paths-2026.md`](../../wiki/comparisons/robot-foundation-model-company-paths-2026.md)
- 前置参考：[`sources/sites/robot-foundation-model-company-research-2026.md`](./robot-foundation-model-company-research-2026.md)
