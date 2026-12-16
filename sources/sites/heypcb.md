# HeyPCB AI PCB Designer

> 项目入口归档

- **标题：** HeyPCB — AI PCB Designer
- **类型：** AI 辅助 PCB 设计工具 / 项目页
- **项目页：** https://heypcb.ai/
- **代码：** 截至 2026-10-23，官方首页未列出产品代码仓库。
- **入库日期：** 2026-10-23
- **一句话说明：** 通过自然语言描述硬件需求，生成可编辑 KiCad 设计与 PCB 制造文件的 AI 辅助 EDA 服务。
- **开源状态：** 产品代码未在官方首页提供链接；Circuit World 是开放硬件板目录，目录中各板卡的源码与许可证需逐项确认。
- **沉淀到 wiki：** 是 → [HeyPCB](../../wiki/entities/heypcb.md)

---

## 项目页观察

HeyPCB 将自身定位为 AI PCB 设计工具：用户描述要构建的设备，服务生成原理图、PCB 布局和制造文件，并以用户可保留的 KiCad 文件交付。首页还提供检查 KiCad 设计的入口，以及 Circuit World 开放硬件目录。

截至本次核查，首页称 Circuit World 收录 11,000 多块开放硬件板，并可按板卡所使用的部件、平台或标签浏览。这个数量是站点当时的自述值；目录中样例板卡标注了各自许可证，因此复用前应检查具体项目的许可证与源文件。

首页还称其设计会针对真实器件和制造规则进行检查，并可导出 Gerber、STEP 与可编辑 CAD。此处记录的是产品页面的能力说明，不构成独立性能评测或制造验证。

## 相关资料

- [官方项目页](https://heypcb.ai/)
- [Circuit World 开放硬件目录](https://heypcb.ai/world)
- [KiCad 官方文档](https://docs.kicad.org/)

## 官方页面复核（2026-11-16）

- **核对范围：** 官方首页可见正文、2026-12-17 Explore 实时界面、官方地图图解与分叉说明；不含登录后的编辑器、实际分叉与下载试验、单板制造验证。
- **通读：** 已完成

首页仍以可编辑 KiCad 和制造文件交付为核心；产品服务未见代码开放链接。目录板卡各有许可证，不能由目录开放推断平台开源。


## Explore / Circuit World 来源补充（2026-12-17）

| 来源 | 核对内容 |
|---|---|
| [Explore 实时地图](https://heypcb.ai/explore) | 页面显示按主题浏览、42,221 块板以及通往 Circuit World 的链接。数字是访问时的界面快照。 |
| [地图发布图解](https://heypcb.ai/blog/we-built-a-map-of-open-source-hardware) | 展示从主题缩放到板卡侧栏，再进详情查看设计文件、网络、作者与许可；其中 11,000+ 为 2026-10-05 历史自报值。 |
| [浏览与分叉说明](https://heypcb.ai/blog/explore-and-fork-open-source-pcbs-in-heypcb-circuit-world) | 可在浏览器看原板并分叉到编辑器；本次没有实际创建分叉。 |
| [KiCad 插件](https://heypcb.ai/kicad) | 官方把该插件标为 MIT。插件许可、平台实现与各板卡许可要分开。 |
