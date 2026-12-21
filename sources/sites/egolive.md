# EgoLive 项目页与数据获取渠道

- **项目页：** [京东探索研究院 · EgoLive](https://research.joyai.com/egolive)（[具身智能团队](https://research.joyai.com/team/embodied-ai)）
- **论文：** [arXiv:2604.23570v1](https://arxiv.org/abs/2604.23570v1) · [原文归档](../papers/ego_survey_02_egolive.md)
- **数据集：** [京东云具身数据商城](https://robotdata-market.jdcloud.com/console/market) · [JD.com Open Source 的 Hugging Face 目录](https://huggingface.co/datasets/jdopensource/egolive/tree/8beabc58aaa45a7b054b3504688b46a2235d8c61)
- **代码：** 官网未列采集、自动标注或评测实现。
- **核对范围：** 2026-12-21 浏览器通读项目页介绍、技术亮点、精度评测、示例入口与页脚，核查报告和下载按钮的去向。另核对京东公开数据卡、README 与文件列表（提交 `8beabc58`）。未登录京东云。
- **通读：** 已完成

## 规模与开放边界

- 官网和论文 v1 均列 1,680 小时、65,866 段、346 个任务。官网的近场约 3 mm 对应论文表 2 的标定板深度实验，手部关键点给出定性比较。
- 官网称数据开源，标为「模型下载」的按钮指向论文的 Dataset 链接，访客实际跳转京东云登录页。未核实登录后的数据范围、下载权限与许可条件。
- [京东官方组织](https://huggingface.co/jdopensource)另有同名数据卡，核查时仅含 `.gitattributes` 和只写了元数据的 `README.md`，无视频、标注或权重文件。不能据数据卡的许可标签推断商城文件的使用条件。

## 对 wiki 的映射

- [EgoLive 数据集](../../wiki/entities/paper-ego-02-egolive.md)
