---
type: concept
tags: [systems-engineering, security, authn, authz, secrets, supply-chain]
status: complete
updated: 2026-12-24
related:
  - ../entities/article-katelyn-lesse-agent-engineering-challenges.md
  - ./model-versioning-ota.md
  - ./container-orchestration-cicd.md
  - ./edge-cloud-robotics.md
  - ../overview/hub-systems-engineering.md
  - ../entities/codex-security.md
  - ../entities/cloudflare-security-audit-skill.md
  - ../entities/owasp-mas.md
  - ../entities/pentagi.md
original:
  - ../../sources/sites/systems_engineering_deploy_obs_security_primary_refs.md
  - ../../sources/sites/owasp-mas.md
sources:
  - ../../sources/blogs/katelyn-lesse-new-problems-for-engineers-to-solve.md
  - ../../sources/sites/systems_engineering_deploy_obs_security_primary_refs.md
  - ../../sources/repos/codex-security.md
  - ../../sources/sites/openai-codex-security-docs.md
  - ../../sources/sites/owasp-mas.md
  - ../../sources/repos/pentagi.md
summary: "软件安全基础（身份认证、授权、密钥管理、供应链安全）：机器人云边通道与制品发布的最小安全基线。"
---

# 软件安全基础（认证 / 授权 / 密钥 / 供应链）

## 一句话定义

**软件安全基础** 区分「你是谁 / 你能做什么 / 密钥如何保管 / 构建链是否可信」——覆盖遥操作、OTA、模型仓库与 CI 制品。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AuthN | Authentication | 身份认证 |
| AuthZ | Authorization | 授权 |
| KMS | Key Management Service | 密钥管理服务 |
| OIDC | OpenID Connect | 基于 OAuth2 的身份层 |
| SBOM | Software Bill of Materials | 软件物料清单 |
| SLSA | Supply-chain Levels for Software Artifacts | 供应链安全框架 |

## 为什么重要

- 未签名模型 OTA = 任意人可改机器人行为。
- CI 密钥泄漏会污染整个训练与发布链。
- 遥操作通道缺 TLS/鉴权等于把控制权暴露在网上。

## 核心原理

1. **AuthN**：密码、密钥、OIDC/mTLS 证明身份。
2. **AuthZ**：RBAC/ABAC 限制动作（谁能对哪台机器人下发部署）。
3. **密钥管理**：密钥进 KMS/HSM 或密封；短期凭证；轮换。
4. **供应链**：锁定依赖、生成 SBOM、镜像/模型签名（Sigstore 等）、最小权限 CI。

```mermaid
flowchart LR
    KMS["密钥管理 (KMS / HSM / 短期凭证轮换)"] -->|"私钥留在签名服务"| Supply["供应链安全 (锁定依赖 / SBOM / SLSA / 制品与模型签名)"]
    Supply -->|"CI 扫描与策略门禁"| Cloud["云边服务与 OTA 仓库"]
    Cloud -->|"AuthN 身份认证 (OIDC / mTLS)"| AuthZ["AuthZ 授权控制 (RBAC / ABAC)"]
    AuthZ -->|"TLS/鉴权通道下发"| Robot["机载端 (仅存验证公钥)"]
    Robot -->|"验签通过才允许更新与遥操作"| Exec["执行部署或控制"]
    Robot -->|"验签失败"| Reject["拒绝更新并告警"]
```

## 工程实践

- 机载只存验证公钥；私钥留在签名服务。
- 分环境凭证（dev/stage/prod）；禁止把 cloud key 打进机器人镜像。
- PR 流水线跑漏洞扫描与许可证检查；发布需人工或策略门禁。
- 与 [OTA](./model-versioning-ota.md) 联动：验签失败 → 拒绝更新并告警。
- **移动 companion App：** 云边 AuthN/TLS 在本页；**iOS/Android 客户端**（本地凭证、证书钉扎、逆向韧性）对照 [OWASP MAS](../entities/owasp-mas.md)（MASVS / MASTG），与 OWASP ASVS 分工互补。
- **Agent 驱动 AppSec（可选增强）：** 对遥操作网关 / OTA 服务 / 训练 farm API 等代码面，可用 [Codex Security](../entities/codex-security.md) 做 PR `--diff` 扫描与 SARIF 导出；深度审计可叠加 [Cloudflare Security Audit Skill](../entities/cloudflare-security-audit-skill.md)（覆盖率 ledger + 对抗验证 + `findings.json`）；与依赖锁定、SBOM、镜像签名叠用，勿替代 AuthN/AuthZ/KMS 基线。
- **授权范围渗透测试：** 对机器人外围 Web/API 服务，可将 [PentAGI](../entities/pentagi.md) 作为自托管多 agent 测试工具选项；必须由资产所有者明确授权、先在隔离靶场验证，并审查 Docker、网络与第三方模型边界。

## 局限与风险

- 「内网」不是安全边界——机器人常漫游到陌生 Wi-Fi。
- 过度复杂的 PKI 无人维护 = 过期证书导致全队停机。

## 关联页面

- [Katelyn Lesse 多 Agent 系统工程挑战](../entities/article-katelyn-lesse-agent-engineering-challenges.md) — 关注长期授权、跨 Agent 信任、隔离及独立停止。

- [模型版本管理与 OTA](./model-versioning-ota.md)
- [容器编排与 CI/CD](./container-orchestration-cicd.md)
- [边缘–云端协同](./edge-cloud-robotics.md)
- [Codex Security](../entities/codex-security.md)
- [Cloudflare Security Audit Skill](../entities/cloudflare-security-audit-skill.md)
- [OWASP MAS（移动 App 安全标准）](../entities/owasp-mas.md)
- [PentAGI（自托管多智能体渗透测试）](../entities/pentagi.md)

## 参考来源

- [作者两篇原文核对](../../sources/blogs/katelyn-lesse-new-problems-for-engineers-to-solve.md)

- [部署可观测安全一手资料](../../sources/sites/systems_engineering_deploy_obs_security_primary_refs.md)
- [Codex Security 仓库归档](../../sources/repos/codex-security.md)
- [Codex Security 官方文档归档](../../sources/sites/openai-codex-security-docs.md)
- [OWASP MAS 门户归档](../../sources/sites/owasp-mas.md)
- [PentAGI 官方仓库归档](../../sources/repos/pentagi.md)

## 推荐继续阅读

- OWASP MAS（移动 App）：<https://mas.owasp.org/>；实体页 [OWASP MAS](../entities/owasp-mas.md)
- OWASP ASVS；SLSA：<https://slsa.dev/>
- Codex Security 文档：<https://developers.openai.com/codex/security>
