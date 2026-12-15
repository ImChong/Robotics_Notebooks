---
type: entity
project_id: logto-io-logto
project: https://logto.io/
code: https://github.com/logto-io/logto
repository_owner: logto-io
tags: [repo, identity, authorization, oauth]
status: complete
updated: 2026-12-15
original:
  - ../../sources/repos/logto.md
sources:
  - ../../sources/repos/logto.md
related:
  - ../methods/agent-tool-use-interface.md
  - ../methods/robot-software-integration.md
summary: "Logto 是基于 OIDC 与 OAuth 的身份和授权平台，可为上层机器人任务服务管理登录、API 权限和组织上下文。"
---

# Logto：开源身份认证与 API 授权 | Open-source Authentication and Authorization

## 一句话定义

Logto 负责用户登录、单点登录和访问令牌签发，并可按角色和组织划分 API 权限。业务服务仍要自己决定某个用户或应用能操作哪一台设备。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| OIDC | OpenID Connect | 应用识别已登录用户的协议 |
| RBAC | Role-Based Access Control | 由角色分配一组权限 |
| SSO | Single Sign-On | 在已配置的多个应用之间复用登录 |
| JWT | JSON Web Token | 可由 API 验证签名和声明的令牌格式 |
| M2M | Machine-to-Machine | 服务以自身应用身份获取权限 |

## 为什么重要

机器人管理后台常同时面向现场操作员、客户组织和自动调度服务。「能登录」不等于「能发任务」；拥有任务权限也不等于能操作另一个组织的设备。把登录、API 权限和具体设备归属分开，更容易核对权限边界。

## 核心机制

登录身份用 OIDC，调用业务 API 用面向该资源的访问令牌，不用 ID token 代替。对按组织隔离的 API，令牌同时关联目标 API 与组织上下文。接口收到令牌后校验签名、签发者、有效期与受众，再检查权限和组织是否符合目标资源。角色只是分配权限的方式，不替代业务服务校验设备归属。

```mermaid
flowchart LR
    A["操作者或服务客户端"] --> B["Logto 登录或应用身份"]
    B --> C["面向目标 API 的访问令牌"]
    C --> D["业务服务校验令牌、权限与组织"]
    D --> E["检查任务或设备归属"]
    E --> F["允许业务操作或拒绝"]
```

## 工程实践

例如把查看设备、提交任务和取消任务设成不同权限。服务端先核对目标组织，再按设备的归属与状态做业务判断。服务账户单独分配权限，不沿用操作员账户。以下源码只追到签发侧的资源信息解析，不是业务 API 的令牌校验实现，也不涵盖第三方客户端的独立同意分支。

```mermaid
sequenceDiagram
    participant P as OIDC Provider
    participant H as getResourceServerInfo
    participant R as findResource
    participant S as findResourceScopes
    P->>H: 资源标识及用户或应用上下文
    H->>R: 按标识取 API 资源
    alt 已登记的资源
        H->>S: 为普通客户端解析主体和组织权限
        S-->>H: 可用 scopes
        H-->>P: JWT 格式、有效期与 scopes
    else 未登记
        H-->>P: InvalidTarget
    end
```

## 局限

开源仓库 MPL-2.0，自托管与托管服务的运维和功能范围不能混为一谈。身份与权限层不替代控制器安全联锁、急停、实时通讯或跨组织的数据隔离测试。本次是官方文档与固定源码静态核查，未部署服务。

## 关联页面

- [智能体工具接口](../methods/agent-tool-use-interface.md)：接口能被发现，不代表调用者拥有执行授权。
- [机器人软件集成](../methods/robot-software-integration.md)：身份和权限属于上层服务，不进实时控制环。

## 参考来源

- [官方仓库](https://github.com/logto-io/logto) · [官网](https://logto.io/) · [验证访问令牌](https://docs.logto.io/authorization/validate-access-tokens) · [组织级 API](https://docs.logto.io/authorization/organization-level-api-resources) · [源码归档](../../sources/repos/logto.md)

## 推荐继续阅读

先把全局角色与组织角色区分，再阅读访问令牌校验指南，用测试账户验证服务只能操作所属组织的设备。
