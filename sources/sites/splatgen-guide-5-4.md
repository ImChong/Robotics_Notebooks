---
type: source
title: "SplatGen 5.4.0 Guide Book and official product"
url: https://splatgen-landing.shehabmekkyb010.workers.dev/guide/
accessed: 2027-01-02
---
# SplatGen 5.4.0 官方手册与产品页

- **作者/发行方：** Shehab Mekky / JELLY FISH STUDIO。
- **原文：** [Guide Book 5.4.0](https://splatgen-landing.shehabmekkyb010.workers.dev/guide/)；[作者主页与 FAQ、对照实验](https://splatgen-landing.shehabmekkyb010.workers.dev/)；[Superhive 产品页](https://superhivemarket.com/products/splatgen)。
- **历史版本：** [5.3 Alpha / 5.2 手册](https://superhivemarket.com/products/splatgen/docs)；[版本记录](https://superhivemarket.com/products/splatgen/versions)。不能将旧版仅 Windows、旧训练器或旧安装限制套用到 5.4。
- **核对范围：** 当前产品页、作者主页正文和 FAQ（含训练器对照条件）、5.4.0 手册各章节及八组可折叠设置：项目、相机和覆盖检查、渲染、点云、外部数据、训练和材质烘焙、查看编辑、导出、安装、许可及帮助；旧版公开文档用于版本区分。检索公开 GitHub 仓库并核对名称，未找到确认归属于该作者的当前源码入口；未购买、安装或取得 5.4 程序包/Strata 源码。
- **通读：** 已完成

## 技术记录（依据手册归纳）

- 将已有 Blender 场景在当前时间轴帧固定为静态采集对象。Indoor、Outdoor、Object、Camera Box 与手动布置可混用；覆盖检查依据可见表面，冗余判断比较相机独有覆盖。默认统一 35 mm、1600×900；原始渲染线性通道含深度、法线、颜色、粗糙度、金属度与 ID，避免景深、运动模糊、镜头偏移等采集不一致。
- Standard 构建数据集并交给外部训练器；可导入外部 COLMAP 数据和训练好的 splat。Pro 的 Strata 本地训练及 Bake Materials 附加可重光照/材质编辑信息。原始训练资产保留，编辑版本存在 .blend 中。
- 使用 Blender 原生高斯对象及 EEVEE/Cycles、材质节点进行选择、变换、颜色/材质修改和光照混合。5.4 手册的独立 Editor 面板仍标为计划中。
- Keep Everything 保存可回读的完整 PLY 属性而非烘焙最终灯光；Bake for Viewers 将选定颜色/光照写入跨应用格式，七种输出 PLY、Compressed PLY、SOG、SPZ、SPLAT、KSPLAT、GLB。可附加用于浏览漫游的体素碰撞墙地和天空；不等于物理仿真资产。
- 作者 FAQ 明确不能直接从照片/视频重建场景；外部 splat 允许导入、编辑，但因材质属性缺失而保留原光照。输出是静态快照，不是 4D 动态模型。
- 作者对照：2026-12-30/31 单场景 barbershop，RTX 5070 Ti，124 张图、约 4 分钟训练、显存低于 3 GB（训练时间不含 Blender 前置渲染）；Strata 4.2.0、LichtFeld Studio 0.5.4、Spirula Studio 2026.10.16 各自默认配置，Brush 30,000 步，留出图像测 SSIM/PSNR。各程序预算不同，作者声明其他场景的颜色差异有所缩小，不能视为统一预算或独立 benchmark。
- 5.4 产品资料要求 Blender 5.3，64 位 Windows/Linux；NVIDIA 已测试，AMD/Intel 未验证，Mac 不支持。插件 GPL-3.0-or-later；独立 Strata 训练程序采用专有条款，不得随意转售/再分发。产品付费分发不等于全部开源。旧文档提及 source companion，但无可核实的当前公开仓库/源码下载；不等于从未向购买者提供源码。
- 无公开论文、可下载的当前源代码或独立训练日志，因此不宣称源码复现、真机迁移或 RTX 3070 8GB 运行验证。
