# Ansys AEDT MCP（LaplaceYoung/ansys-aedt-mcp）

- **核对范围：** 固定提交 65e70647fd98b60089e6ea452b37f7f3f2d9db27：[README.md](https://github.com/LaplaceYoung/ansys-aedt-mcp/blob/65e70647fd98b60089e6ea452b37f7f3f2d9db27/README.md), [LICENSE.md](https://github.com/LaplaceYoung/ansys-aedt-mcp/blob/65e70647fd98b60089e6ea452b37f7f3f2d9db27/LICENSE.md), [docs/capability-map.md](https://github.com/LaplaceYoung/ansys-aedt-mcp/blob/65e70647fd98b60089e6ea452b37f7f3f2d9db27/docs/capability-map.md), [docs/verification.md](https://github.com/LaplaceYoung/ansys-aedt-mcp/blob/65e70647fd98b60089e6ea452b37f7f3f2d9db27/docs/verification.md), [src/ansysmcp/server.py](https://github.com/LaplaceYoung/ansys-aedt-mcp/blob/65e70647fd98b60089e6ea452b37f7f3f2d9db27/src/ansysmcp/server.py), [src/ansysmcp/operations.py](https://github.com/LaplaceYoung/ansys-aedt-mcp/blob/65e70647fd98b60089e6ea452b37f7f3f2d9db27/src/ansysmcp/operations.py), [src/ansysmcp/session.py](https://github.com/LaplaceYoung/ansys-aedt-mcp/blob/65e70647fd98b60089e6ea452b37f7f3f2d9db27/src/ansysmcp/session.py)；静态核对，可运行环境未测试。
- **通读：** 已完成

**复核要点：** 环境探针与会话启动不同：aedt_environment 不启动 AEDT，aedt_start_session 才通过 PyAEDT 管理会话。应先核查能力表和实际许可，有环境报告不代表求解器完成作业。源码许可为 PolyForm Noncommercial 1.0.0，不是商用求解器授权。


- **类型：** GitHub 仓库
- **仓库：** <https://github.com/LaplaceYoung/ansys-aedt-mcp>
- **默认分支：** `main`
- **源码状态：** 已公开；GitHub 仓库 API 可访问
- **许可证：** PolyForm Noncommercial 1.0.0（以固定提交 LICENSE.md 为准）
- **核验日期：** 2026-10-07
- **文章来源：** [《我把全网 CAE、CFD相关的 Skill 扒了一遍，这份清单建议先收藏！》](../blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- **知识节点：** [Ansys AEDT MCP](../../wiki/entities/laplaceyoung-ansys-aedt-mcp.md)

## 仓库说明

MCP server for Ansys Electronics Desktop automation with PyAEDT, HFSS, Maxwell, Q3D, Icepak, native AEDT APIs, reports, sweeps, and simulation workflows.


**仓库映射说明：** 文章未给出该项目完整的 owner/repository URL；此处按文章中的项目名/描述与公开 GitHub 仓库匹配。引用时请以本页链接的仓库 README 为准。

## 文章中的定位

通过 PyAEDT/MCP 自动化 Ansys Electronics Desktop，范围包括 HFSS、Maxwell、Q3D、Icepak 和报告/扫描流程。

文章的选择、成熟度判断与演示描述属于作者的策展意见；本归档只将其作为来源线索，不视作独立性能评测。

## 访问与复现边界

仓库源码公开，GitHub 未标记为 archived。仓库 API 可能提示 NOASSERTION，但项目文件明确为非商业许可。 README 和运行入口以仓库当前默认分支为准；涉及商用求解器的项目还需用户本地安装软件并具备有效授权。

## 关联资料

- [Ansys AEDT MCP 项目详情](../../wiki/entities/laplaceyoung-ansys-aedt-mcp.md)
- [原始公众号文章](../blogs/wechat_cae_cfd_agent_skills_2026-10-07.md)
- [GitHub README](<https://github.com/LaplaceYoung/ansys-aedt-mcp/blob/main/README.md>)