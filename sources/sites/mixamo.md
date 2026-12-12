# Mixamo（Adobe 在线角色与动画库）

- **核对范围：** Adobe 官方[常见问题](https://helpx.adobe.com/creative-cloud/faq/mixamo-faq.html)与[上传和绑定指南](https://helpx.adobe.com/creative-cloud/help/mixamo-rigging-animation.html)公开全文，覆盖可用性、资产许可、模型前提、上传、标记及导出；未登录使用服务、未访问受限库。
- **通读：** 已完成

**复核要点：** Adobe 官方材料说明自动绑定和动画库面向双足人形，不提供原始接触力或关节载荷。FAQ 当时明确中国区国家码和企业/联合账号有可用性限制；个人、商业项目里可用资产不等于可分发原始动画库。把 FBX 骨骼当作视觉参考，机器人落脚、限位与动力学另验。



- **标题**: Mixamo
- **类型**: commercial-web-service / character-animation
- **官网**: https://www.mixamo.com
- **主体**: Adobe 旗下在线服务（页面文案与「Do more with 3D&AR tools from Adobe」交叉推广 Aero / Dimension / Substance）
- **收录日期**: 2026-05-15

## 一句话摘要

面向影视、游戏与交互内容的 **绑定角色** 与 **大量全身动画** 浏览与下载平台，支持上传自定义网格做 **自动骨骼绑定**，并导出多种常见 3D 格式；**商业服务**，使用条款与导出许可以 Adobe 官方为准。

## 为何值得保留

- **快速原型**：在尚无自采 MoCap 时，可用标准化骨骼动画为游戏引擎或仿真里的人类参考轨迹做 **视觉与节奏** 占位。
- **与机器人研究的张力**：动画来自专业演员动捕，但经角色绑定与美术管线，**不等同于**可直接用于严肃动力学辨识的「原始 MoCap」；与 [ZEST](../../wiki/methods/zest.md) 等讨论「异构人类运动源」时形成对照。
- **合规独立评估**：企业或开源项目分发衍生资产前，应核对 Adobe 许可与项目授权是否允许再分发。

## 站点公开产品叙事（编译自首页）

- **即用角色**：多种风格预设角色，带贴图与骨骼。
- **自动绑定（Auto-Rigging）**：上传自定义人形网格生成骨架（页面宣称可针对移动平台做 rig 选项）。
- **动捕动画库**：大量全身动作，可预览并迁移到所选角色。
- **多格式导出**：面向 motion graphics、游戏、影视等管线（具体格式以站点导出 UI 为准）。

## 对 Wiki 的映射

- **wiki/entities/mixamo.md**：商业动画数据源实体页。
- **wiki/concepts/motion-retargeting.md**：在「工具与数据集」中标注为「商业动画库 / 非原始 MoCap 档案」类来源，与 AMASS、LAFAN1 区分。
