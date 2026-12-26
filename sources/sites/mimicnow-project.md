# MimicNow 官方项目页与浏览器交互演示

- **类型：** site
- **链接：** <https://mimicnow.github.io/>
- **论文：** <https://mimicnow.github.io/mimicnow-paper.pdf>
- **代码：** <https://github.com/wangyenjen/MimicNow>
- **演示：** <https://mimicnow.github.io/#demo> · <https://mimicnow.github.io/demo/>
- **数据集：** <https://huggingface.co/datasets/bones-studio/seed>（需申请访问，不随仓库分发）
- **机构：** 加州大学伯克利分校、芝加哥大学
- **核对日期：** 2026-12-24
- **核对范围：** 项目主页 HTML 全文、实际链接与入口 site.js、demo 独立 HTML，含作者与单位、方法、实验、真机/仿真视频的标签、现场演示入口与 BibTeX；独立论文与代码分别核对。
- **通读：** 已完成

官网区分 MuJoCo 仿真、真实 Unitree G1（原速视频、另有多动作连续执行片段）与浏览器 MuJoCo 交互演示。演示可选择动作、施加扰动、改变摩擦，页面称约下载 23 MB、在本地设备上运行。页面媒体标注不是复现实验，本次未逐帧复验全部视频，也未运行浏览器策略闭环。

官网称一个消费级 RTX 5090 的 15 分钟训练与 129,514 片段全覆盖，具体失败阈值、数据过滤、单独预热缓存、全库物理评测耗时等限定以[论文归档](../papers/mimicnow-2026.md)和[公开代码归档](../repos/mimicnow.md)为准。后者含真实训练/评测实现及已发布 checkpoint，且2026-12-26复查已发布129,514片段数字索引与10种子权重；真机演示不能外推全库真机零失败率。

- 2026-12-26 核对官网当前HTML含 arXiv:2612.39768 入口；官方仓库为精确索引、权重及复现命令的来源。
