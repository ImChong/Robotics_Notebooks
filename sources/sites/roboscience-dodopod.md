# RoboScience Dodopod（咚咚包）

- **类型：** 机器人技能创作与云端具身智能服务平台。
- **机构：** 北京机科未来科技有限公司（RoboScience，机器科学）。
- **项目页：** <https://agent.models.robosci.com/>
- **官方主站：** <https://www.robosci.com/en/>；[中文站](https://www.robosci.com/)。
- **核查日期：** 2026-12-29。
- **核对范围：** 读完公开英文首页（53 行）及英文新闻索引；首页导航与 EaaS 产品区均直接链接 Dodopod 控制台。控制台通过网页读取、HTTP 与浏览器直接打开均无法获取正文（浏览器返回 HTTP 403，显示 Site Unavailable）；EaaS 与 Visics 子页也未成功读取。技能开发、HAL、接口规格及运行实现未能从原厂文档核验。另阅读 [21 世纪经济报道 12 月 28 日报道](https://m.21jingji.com/article/20261228/herald/8ade3aa89bc92dd29df6bf6a979fe9fb.html) 和 [量子位获授权转载的 12 月 29 日报道](https://finance.sina.com.cn/stock/t/2026-12-29/doc-inkfumfq1281056.shtml) 全文作为线索，不视作原厂技术资料。
- **通读：** 未完成

## 一手资料已核验

原厂首页将 Dodopod 定位为 EaaS（Embodied-AI-as-a-Service）云控制台，并将 Visics 基础模型、实时世界建模与低时延操作接口列入统一服务。该定位说明云端智能与异构机器人硬件的连接方向；首页未说明 Dodopod 内部网络、运行周期、任务调度协议或硬件抽象 API 细节，不能据此认定每个示例都使用同一模型、完全云端闭环或具备确定时延。

## 发布线索（媒体来源，尚未实测）

21 世纪经济报道将发布日记为 2026-12-28，量子位次日报道提及自然语言示教、交互纠正、保存及共享技能、开发者自定义技能封装与 HAL 适配。SO ARM 是报道中的入门本体，另有 xArm 与 xHand 组合演示。没有公开的系统性成功率、延迟分布、技能迁移评测或机器人兼容矩阵，不把这些演示当作独立复现。

## 项目页核查与开放程度

| 项目 | 状态 |
|---|---|
| 控制台 | 官方主页链接已确认；当前访问受限，未使用账户或连接设备 |
| 代码 | 未核验到官方 Dodopod 仓库、客户端 SDK 或授权条款；不推断源代码已开放 |
| 文档 | HAL / Skill 开发规范、安装配置、取消与状态反馈接口均未获得 |
| 模型与数据 | 未核验 Dodopod 专属权重或训练数据 |
| 可复现性 | 仅有公开产品定位与媒体功能描述；未执行任何真实机器人任务 |

媒体所称免费开放指平台使用，不代表取得开源许可或模型权重。

## Wiki 映射

- [Dodopod 项目实体](../../wiki/entities/roboscience-dodopod.md)
- [RoboScience VLOA 技术栈](../../wiki/entities/roboscience-vloa.md)
