# AGenCode 官方项目页面与真实评估证据口径

- **来源：** <https://agencodeweb.github.io/>
- **论文：** <https://arxiv.org/abs/2612.20951v1> · [论文归档](../papers/agencode-arxiv-2612-20951.md)
- **代码：** <https://github.com/Panda-Shawn/AGenCode> · [源码归档](../repos/agencode.md)
- **核对日期：** 2026-12-24
- **核对范围：** 项目 HTML 全部栏目、实际链接与 [content.js](https://agencodeweb.github.io/content.js?v=20261217a)、[realworld.js](https://agencodeweb.github.io/realworld.js?v=20261212b) 的结构化任务/开发/视频标注及所有 50 个真实物体记录、5 个 Python 下载文件和 SHA256 核验；app、teaser、fancy 脚本用于页面显示。未逐帧复核视频。JS 引用的 5 个 evidence JSON 与 real-world-hold7s.json 直链均返回 404，原始审核日志/全长视频未获得。
- **通读：** 已完成

## 官网区分开发观察、重建流程和运行时

- grasp、bimanual 标成 Observed development；grasp 训练内 6、留出 9 个展示片，双臂训练内 4、留出 6。inhand（7/7）、locomotion（6/3）、carry（2/3）标成 Artifact-supported reconstruction，原始完整开发对话没有公开；网页代码高亮是解释性章节，不是实际 Python 调用跟踪。G1 视频 1× 仿真时间播放，计算比实时慢。
- 实际下载 [grasp.py](https://agencodeweb.github.io/assets/code/grasp.py)、[bimanual.py](https://agencodeweb.github.io/assets/code/bimanual.py)、[inhand.py](https://agencodeweb.github.io/assets/code/inhand.py)、[locomotion.py](https://agencodeweb.github.io/assets/code/locomotion.py)、[carry.py](https://agencodeweb.github.io/assets/code/carry.py)，全部 SHA256 与 JS 中 sourceHash 一致。grasp 与 GitHub 冻结代码字节一致；bimanual 单文件 SHA bbe6b1ee83a7878cb2de950be87041a333964feb157408ff6bab6e4047b74b53，无匹配仿真包；G1 两文件 SHA d71f84839ba8731a4a5e7d1cc858e920e98330c30f0ac41cc5b5755a4af1ac42，GitHub 版仅 docstring 去掉 Line A 前缀。inhand 站点文件 SHA 506af5fba669af9b47433a834e5cc36b4b8e05785f8dd305303b260df7fca39d，是不同于当前 GitHub ZPrimGr 的 ZPrimAx 系列轴向控制模块，非完整可单独运行任务包。
- 双臂开发示例是作者所述 200 DEV 场景 48.5%→71%、最终 194/200；不混同论文留出 9,855/10,140。

## 真实抓取与短录像口径

`realworld.js` 标记 2026-12-10 上午/下午新安装架合并 cohort，据作者选择规则每个物体展示最后一个原始返回 episode，不能替换成更早成功的 episode。元数据的累计有效尝试对象覆盖率为第 1/2/3 次 45/47/48 个（50 个物体），有效尝试 64、排除 episode 19；最新片段标成功 48/50，失败是 Blue flat box 和 Clear-lidded tub。

**论文要求持物 7 s，但官网协议字段为 hold_7s_or_successful_shorter_recording，允许更短的成功录像。** 对 JS 的 50 个记录逐项计数，48 个成功记录均标注 shorter_successful_recording=true 且 final_hold_seconds<7，最短 final_hold_seconds 为约 0.963 s。该字段是展示/审计记录时长，不能据此推断物体实际一定未保持 7 s，也不能从这些短片段证明严格 7 秒协议已全部满足。原始长录像、审核 JSON 链接及补充 evidence JSON 未可独立复查。论文成功率是作者报告，网站的累计覆盖/排除/短记录协议另列，不能写成 48/64 单次成功率或独立复现实验。
