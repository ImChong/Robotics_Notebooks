# sim-cli（svd-ai-lab/sim-cli）

- **类型：** GitHub 仓库
- **仓库：** <https://github.com/svd-ai-lab/sim-cli>
- **默认分支：** `main`
- **源码状态：** 已公开；GitHub 仓库 API 可访问
- **许可证：** Apache-2.0
- **核验日期：** 2026-12-09
- **文章来源：** [《我把全网 CAE、CFD相关的 Skill 扒了一遍，这份清单建议先收藏！》](../blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- **知识节点：** [sim-cli](../../wiki/entities/svd-ai-lab-sim-cli.md)
- **固定版本：** [源码树](https://github.com/svd-ai-lab/sim-cli/tree/7f43742a6f59bece1dee046700c4b040db3e024b)
- **核对范围：** 通读主 README 和 scan 的格式、JSON 契约、可选求解插件文档；核对 pyproject.toml、CLI scan 以及 assets.py 的目录遍历、解析调用、截断与返回值，并查阅外部依赖公开 API。
- **通读：** 已完成

## 仓库说明

Turn existing CAE files into structured text an agent can use — COMSOL, Abaqus, Fluent, HFSS, Icepak, FloTHERM — plus solver detection, script linting, and live solver sessions. Strong coverage for electronics thermal and advanced packaging.

## 文章中的定位

不直接启动求解器，而是将既有 `.mph`、`.inp`、`.cas.h5`、`.aedt`、`.mechdb`、`.tzr` 文件解析为结构化文本，提取材料、边界、网格和求解设置，并支持 lint、版本检测及会话功能。

文章的选择、成熟度判断与演示描述属于作者的策展意见；本归档只将其作为来源线索，不视作独立性能评测。

## 访问与复现边界

仓库源码公开，GitHub 未标记为 archived。仓库 API 显示许可证为 Apache-2.0。 README 和运行入口以仓库当前默认分支为准；涉及商用求解器的项目还需用户本地安装软件并具备有效授权。

## 关联资料

- [sim-cli 项目详情](../../wiki/entities/svd-ai-lab-sim-cli.md)
- [原始公众号文章](../blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- [GitHub README](<https://github.com/svd-ai-lab/sim-cli/blob/main/README.md>)

## 2026-12-09 复核

主线项目版本为 0.5.0；依赖声明 simparse>=0.5.0,<0.6，与缺依赖诊断字符串仍显示 >=0.4,<0.5 不一致。目录扫描默认有界并隐藏绝对路径，局部失败要看 status/diagnostics，不只看退出码。外部解析器的许可单独随 wheel 发布，不继承 CLI 的 Apache-2.0。未执行解析器、驱动或求解器。
