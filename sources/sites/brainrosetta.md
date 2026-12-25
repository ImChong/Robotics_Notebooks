# BrainRosetta 官方 AI-Ready 神经科学数据平台

- **项目页：** <https://brainrosetta.baai.ac.cn/home>
- **目录：** <https://brainrosetta.baai.ac.cn/dataset>
- **机构：** 北京智源人工智能研究院（BAAI）
- **官方介绍：** <https://brainmu.com/braintoken>（BrainRosetta、Release Plan）
- **服务条款 / 隐私政策：** [Terms](https://brainrosetta.baai.ac.cn/terms-service.html) · [Privacy](https://brainrosetta.baai.ac.cn/privacy-policy.html)（2026-06-05 版服务条款）
- **官方工具：** [Brainμ-MCP 使用手册](https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp/blob/c5e7aa55358312177dd7d24572225270331d9a7e/docs/guide_CN.md#rosetta) · [官方下载器](https://pypi.org/project/brainrosetta-downloader/)
- **通读：** 已完成
- **核对范围：** 2026-12-25 官方平台公开首页、目录/详情页面的公开访问说明、BrainToken 发布页中 BrainRosetta 与 Release Plan、平台服务条款与隐私政策、MCP 中文使用手册全文及固定版本目录、下载、归档导入关键源码。匿名目录查询通过官方客户端，读取两页全部 253 条目录元数据及前三条详情；未注册、申请访问、下载数据、运行网站内 AI agent 或取得平台后端源码。
- **核验日期：** 2026-12-25

## 一手核验

官方介绍将已有神经记录经标准化预处理、刺激时间对齐和 BrainToken tokenization，提供可搜索数据目录、按物种/模态筛选，并明确数据包持续发布；目录上线不是同步释放所有底层数据。网站主页存在神经数据合成和 Agent 搜索入口，尚未实际运行这些服务。2026-12-25 通过官方工具的公开 catalog 接口读取 offset 0/200、limit 200 两页，返回总量 253（无重复条目）：Human 167、Monkey 56、Mouse 30；165 标注 Open Access、88 Request Access；235 条标注 Open-Source Data。字段均是平台目录标签，不推断全部数据包就绪或已完成许可审计。

| 实测匿名详情中的条目 | data_ready | access | license | 平台报告字节 |
|---|---|---|---|---:|
| [Dynamic Natural Vision Tests](https://brainrosetta.baai.ac.cn/dataset/Data_for_Neural_Encoding_and_Decoding_with_Deep_Learning_for_Dynamic_Natural_Vision_Tests) | true | Open Access | CC0 | 1740539201 |
| [Human Action Recognition](https://brainrosetta.baai.ac.cn/dataset/A_large_scale_fMRI_dataset_for_human_action_recognition) | true | Open Access | CC0 | 1462247685 |
| [Naturalistic Neuroimaging Database](https://brainrosetta.baai.ac.cn/dataset/Naturalistic_Neuroimaging_Database) | true | Open Access | CC0 | 30447738564 |

这里的大小与许可是服务端自报，下载仍需账号。Request Access 条目还须申请并获批准。无登录授权，不下载数据，不声称逐份检查源记录或 data_ready。公开工具支持本地 v1 归档读取：manifest、session metadata、token TAR、codebook 与来源模型指纹；检查可用 session 和事件覆盖再导入 NeuralBundle。无需加载模型即能读取已有 IDs 和码本向量；解码、重建等需要权重。平台的目录/浏览服务、数据原许可、软件许可互不等价；网站服务条款另有隐私、安全、使用范围及知识产权约束。若作科研或再分发，逐个查源数据条款，个人神经数据不要提供给未授权外部服务。

## 对应节点

- [BrainRosetta](../../wiki/entities/brainrosetta.md)
- [Brainμ-MCP 固定版本源码归档](../repos/brainmu-mcp.md)
