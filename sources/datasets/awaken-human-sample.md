# Awaken-Human：公开数据样例与完整语料的区分

> 一手 Hugging Face 数据卡归档；仅描述当前实际分发内容，不镜像数据。

- **类型：** dataset
- **入口：** <https://huggingface.co/datasets/EngineAI-Embodied/Awaken-Human>
- **论文：** <https://arxiv.org/abs/2611.26420>
- **项目：** <https://engineai-robotics.github.io/Awaken-HI/>
- **入库日期：** 2026-11-21
- **对应实体：** [Awaken-HI](../../wiki/entities/paper-awaken-hi.md)
- **对应论文：** [精读归档](../papers/awaken_hi_arxiv_2611_26420.md)

## 当前可下载资源

- 官方卡明确：“This repository currently distributes one complete sample recording”。sample 配置 / sample split 对应同一条录制。
- 录制 33.8 秒、1,014 帧、30 fps、512×384 H264，包含 8 段时序动作标注；原始文件包括去畸变左眼视频、时间戳全身/手部追踪、相机内外参与动作标签 JSON，并有 Parquet 索引。
- 许可 **engineai-academic-noncommercial-no-redistribution-1.0**：仅限非商业学术研究，不可商业使用、转售或再分发（含重传、镜像、修改后分发）；英语 LICENSE 为准。
- 论文中的 50,000 h / 17.02M episodes / 5.41B 姿态帧为**作者构建语料的报告规模**，**不是当前 HF 公共仓库的实际下载体量**。研究复现需等待全量语料后续放出并检查许可。


## 2026-12-26 更新

[官方 HF 固定 revision 3f445efb817307e62de16872d1c61d1eb93c997f](https://huggingface.co/datasets/EngineAI-Embodied/Awaken-Human/tree/3f445efb817307e62de16872d1c61d1eb93c997f)，非 gated，API 1042 文件；已通读新版数据卡，200h cohort 12,380/12,698 录制，排除318（285缺原生手缓存，33标定/几何异常），20,866,741帧，193.211h，153独立 TAR.ZST共179.61GB。另同 cohort LeRobot v3.0 96,683个动作段、20,851,049帧/193.065h、196.97GB。原1条33.8秒样例仍为 viewer 独立记录，不计入200h。另[800h](https://huggingface.co/datasets/EngineAI-Embodied/Awaken-Human-800h) 需申请，不能直接宣称全量已公开。人体 retarget 29身体关节与双14手关节/根、57D结构，切片虽与仿真数据相似但身体关节语义不同，人体 `action[t]` 为下一帧，不能把两种数据盲目混合。新版许可仍只限非商用学术、禁止再分发；只核对卡片和文件列表，未下载样本或数据全集。
