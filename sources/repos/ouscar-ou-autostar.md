# AutoStar（Ouscar-ou/AutoStar）

- **类型：** GitHub 仓库
- **仓库：** <https://github.com/Ouscar-ou/AutoStar>
- **默认分支：** `main`
- **源码状态：** 仅公开文档、有限包装代码与预览二进制
- **许可证：** 自定义 AutoStar Public Preview License（非开源许可证）
- **核验日期：** 2026-12-09
- **文章来源：** [《我把全网 CAE、CFD相关的 Skill 扒了一遍，这份清单建议先收藏！》](../blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- **知识节点：** [AutoStar](../../wiki/entities/ouscar-ou-autostar.md)
- **固定版本：** [源码树](https://github.com/Ouscar-ou/AutoStar/tree/3744aca876a9cc7127d259ee2237b4bb0c24d9e7)
- **核对范围：** 通读主 README、工作流、快速开始、算例 schema、公开 Python wrapper 和归档中的二进制发布说明；未取得求解工作流引擎实现。
- **通读：** 未完成

## 仓库说明

AutoStar: A STAR-CCM+ propeller open-water CFD workflow skill for STEP/STP checks, case setup, direction/rotation validation, quick/coarse mesh pilots, 400-step stability screening, y+ diagnostics, report interpretation, and basic postprocessing visualization.

## 文章中的定位

针对 STAR-CCM+ 螺旋桨敞水 CFD。重点约束 STEP/STP 单位、几何包围盒、桨轴/来流/进出口与旋转方向；先 quick/coarse 验流程，再用 400 步 pilot 检查残差、推力、扭矩和 y+。

文章的选择、成熟度判断与演示描述属于作者的策展意见；本归档只将其作为来源线索，不视作独立性能评测。

## 访问与复现边界

GitHub 可读取公开预览包，但引擎仅提供二进制。使用者需自行安装并获授权使用 STAR-CCM+。

## 关联资料

- [AutoStar 项目详情](../../wiki/entities/ouscar-ou-autostar.md)
- [原始公众号文章](../blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- [GitHub README](<https://github.com/Ouscar-ou/AutoStar/blob/main/README.md>)

## 2026-12-09 复核

该仓是公开预览包，不是开源引擎；仓库文件附自定义 Public Preview License。Python 入口仅将命令与返回码转交 Windows 二进制；不根据工作流文档猜测封装内部。未执行二进制或商用求解器。
