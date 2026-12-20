---
type: entity
status: complete
project_id: tasks-md
updated: 2026-12-20
code: https://github.com/BaldissaraMatheus/Tasks.md
repository_owner: BaldissaraMatheus
tags: [repo, markdown, kanban, self-hosted, task-management]
summary: "Tasks.md 用目录承载看板列，用 Markdown 文件承载任务卡片；排序、标签颜色和图片另存配置目录。"
original:
  - ../../sources/repos/tasks-md.md
sources:
  - ../../sources/repos/tasks-md.md
related:
  - ../methods/robot-software-integration.md
  - ../methods/engineering-simulation-workflow.md
---

# Tasks.md：用 Markdown 文件存任务的自托管看板 / Self-hosted Markdown Task Board

## 一句话定义

Tasks.md 给普通文件加一层网页看板：一个目录是一列，一份 Markdown 是一张卡，从 Todo 拖到 Done 对应把文件移到另一个目录。

## 英文缩写速查

| 缩写 | 英文全称 | 在这里指什么 |
|---|---|---|
| API | Application Programming Interface | 前端读取看板、保存卡片和更新排序的 HTTP 接口 |
| PWA | Progressive Web App | 可安装的网页应用；README 明确非根路径部署不支持 PWA |
| UID / GID | User Identifier / Group Identifier | 容器挂载文件所用的宿主用户与组标识，不是看板成员权限 |

## 为什么重要

任务正文不绑数据库，可以用文本编辑器查看、备份或自行纳入 Git。适合记录机器人联调、仿真复现和验收的短任务；不需要把原始传感器数据或完整日志塞进任务文件。

## 核心原理

- **任务内容：** 例如 `/tasks/Todo/G1关节映射.md`；3.x 正文识别 `[tag:联调]` 和 `[due:2026-12-24]`。子目录也可作为另一个看板，不代表它构成权限隔离。
- **看板配置：** `/config/sort.json` 存手工排序，`/config/tags.json` 存标签颜色，`/config/images/` 存本地上传图片。迁移整个看板应备份两个挂载目录，并检查旧卡片图片链接与标签语法。
- **技术栈：** SolidJS 前端、Koa 后端、Stacks-Editor 编辑器；官方提供源码和容器镜像入口。没有自动 Git 提交或协同合并的保证。

```mermaid
flowchart LR
    A["网页看板"] --> B["Koa 读写服务"]
    B --> C["任务目录：列 / 卡片.md"]
    B --> D["配置目录：排序、颜色、附件"]
    C --> E["独立备份与按需版本管理"]
    D --> E
```

## 运行时序：拖卡片换列

下图根据 3.3.0 前后端实现整理，文件移动与排序写入分开，不是同一个事务。

```mermaid
sequenceDiagram
    actor U as 使用者
    participant W as SolidJS 看板
    participant K as Koa 服务
    participant F as 文件系统
    U->>W: 将卡片从 Todo 拖到 Done
    W->>K: PATCH 卡片资源，指定新目录
    K->>F: 重命名 Markdown 文件路径
    W->>W: 更新当前看板的列与顺序
    W->>K: PUT 手工排序
    K->>F: 写入 sort.json
    Note over W,F: 两条写入独立；重要任务移动后可刷新核对
```

## 工程实践

[机器人软件集成](../methods/robot-software-integration.md)可以用四列管理：待测、测试中、待复核、已验收。卡片只放复现步骤、版本、验收条件及对应日志或 Issue 链接。[工程仿真流程](../methods/engineering-simulation-workflow.md)则可用独立子目录区分不同实验项目。先拿样例卡试恢复：正文能读、图片能打开、排序一致，再导入正式任务。

## 局限与风险

同一服务供多台浏览器访问不等于有成员权限、实时合并或审计。所查版本的应用入口未提供内建登录；需要共享时放在受控内网或带认证的反向代理后，不直接对公网发布。README 的图片清理默认每 1,440 分钟执行一次；备份应包含附件，不仅是 Markdown。

## 关联页面

- [机器人软件系统集成](../methods/robot-software-integration.md)：以证据验收，而不是只把任务拖进 Done。
- [工程仿真工作流](../methods/engineering-simulation-workflow.md)：组织试验入口、配置与结果链接。

## 参考来源

- [上游文档与源码核查记录](../../sources/repos/tasks-md.md)

## 推荐继续阅读

- [官方 2.x→3.x 迁移指南](https://github.com/BaldissaraMatheus/Tasks.md/blob/3.3.0/migration-guide.md)
