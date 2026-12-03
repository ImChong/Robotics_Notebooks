---
type: concept
tags: [systems-engineering, security, cryptography, firmware, ota]
status: complete
updated: 2026-12-03
summary: "区分部署风险与理论密码分析，面向机器人设备身份、云边通信及签名更新，按用途分批迁移到标准化后量子密码。"
original:
  - ../../sources/sites/anthropic-joint-statement-pqc-2026.md
  - ../../sources/sites/us-government-encryption-statement-2026.md
  - ../../sources/sites/cirg-assessment-lattice-cryptography-2026.md
sources:
  - ../../sources/sites/anthropic-joint-statement-pqc-2026.md
  - ../../sources/sites/us-government-encryption-statement-2026.md
  - ../../sources/sites/cirg-assessment-lattice-cryptography-2026.md
  - ../../sources/repos/anthropic-formal-math-lattices.md
related:
  - ./software-security-basics.md
  - ./model-versioning-ota.md
  - ./edge-cloud-robotics.md
---

# 后量子密码迁移：从联合声明到设备更新 | Post-Quantum Cryptography Migration

## 一句话定义

后量子密码迁移是按用途和风险更换易受量子计算影响的公钥密码方案；对机器人，应分别盘点会话密钥建立、设备身份认证和固件／模型签名，而不是统一替换一个「加密开关」。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PQC | Post-Quantum Cryptography | 旨在抵御包括量子计算在内的密码分析的方案集合 |
| ML-KEM | Module-Lattice-Based Key-Encapsulation Mechanism | FIPS 203：用于建立共享秘密的模块格密钥封装机制 |
| ML-DSA | Module-Lattice-Based Digital Signature Algorithm | FIPS 204：基于模块格的数字签名 |
| SLH-DSA | Stateless Hash-Based Digital Signature Algorithm | FIPS 205：另一种数学基础的无状态哈希签名 |
| OTA | Over-the-Air | 设备远程更新；通道安全与制品验签不可互相替代 |

## 为什么重要

机器人可能服役多年，云边通信栈可以更新，固件验证器和硬件信任根却不一定能同步更换。迁移首先要知道每把密钥、每条证书链和每个验签器依赖什么；只在网关启用新握手机制，不会自动更新设备的制品验签能力。

## 核心原理

- **企业声明**（12 月 2 日）：Amazon、Anthropic、Apple、Cloudflare、Google、Microsoft、OpenAI、Oracle 支持加速向 NIST 标准迁移；没有逐产品部署承诺。
- **政府声明**（12 月 2 日）：ONCD、NSA、CISA 的公开判断是，近期 AI 进展未构成即时且广泛的现实密码威胁；仍应加速基础设施更新。
- **CIRG 初评**（11 月 30 日）：区分结构化格问题的渐近理论进展和现行标准参数的实际安全性。初评未发现足以实用破坏现行 ML-KEM／ML-DSA 的证据，建议继续迁移并保留换算法能力。
- **Anthropic 研究材料**：提供研究论文及 Lean 4 证明材料供核对。形式化陈述不能单独决定现实资源成本、现有库是否安全或某设备何时升级。本次核对发布范围，未逐篇核验定理。

```mermaid
flowchart LR
    A["盘点密码用法和依赖方"] --> B["按保密时长与更新难度排序"]
    B --> C["分开选型：密钥建立、身份、制品签名"]
    C --> D["隔离环境验证互操作与资源预算"]
    D --> E["小批设备启用并观测实际协商结果"]
    E --> F["扩大迁移并审计旧方案退出"]
    E -->|"异常时恢复到已认证且受策略允许的版本"| D
```

## 工程实践

| 边界 | 迁移前检查 | 验收证据 |
|---|---|---|
| 云边 TLS 与设备身份 | 列出客户端、网关、证书颁发链、服务依赖及厂商对标准方案的支持 | 正常连接和失败路径均通过；真实协商、握手时延、包长、CPU 和内存可观测 |
| 固件、模型和制品签名 | 区分构建签名服务与设备验证器，确认 bootloader／安全元件的更换路径 | 签名通过才能安装；错签、旧证书及未授权降级均被拒绝；恢复路径仍验证签名 |
| 长寿命设备 | 为不能升级的硬件列出替换、隔离和处置时点 | 舰队分批记录兼容性、异常率、实际覆盖与退出条件 |

不要自制混合协议。只有在适用的协议规范和双方实现均支持时才选混合方案；继续测试协商、版本控制和回滚，避免回滚变成静默降级。

## 局限与风险

这四份资料的作用分别是行业行动、政府风险判断、独立初评和研究出处。它们不是实施验收标准，也不证明「现行 PQC 已失效」或「以后都不用换」。指向标准的外链用于选型，具体合规要求、受支持算法和过渡安排需结合组织与设备约束核对。

## 结论

继续迁移，而不是因理论进展推迟迁移。对设备项目，优先交付可审计的资产清单、独立的通道与制品验收结果，以及可替换的密码接口。

## 关联页面

- [软件安全基础](software-security-basics.md)
- [模型版本管理与 OTA](model-versioning-ota.md)
- [边缘–云端协同](edge-cloud-robotics.md)

## 参考来源

- [八家公司联合声明](../../sources/sites/anthropic-joint-statement-pqc-2026.md)
- [美国政府联合声明](../../sources/sites/us-government-encryption-statement-2026.md)
- [CIRG 初步评估](../../sources/sites/cirg-assessment-lattice-cryptography-2026.md)
- [Anthropic 格密码研究材料及核对范围](../../sources/repos/anthropic-formal-math-lattices.md)

## 推荐继续阅读

- [NIST 后量子迁移最终报告 IR 8547](https://csrc.nist.gov/pubs/ir/8547/final)
- [NIST NCCoE 迁移项目](https://pages.nist.gov/nccoe-migration-post-quantum-cryptography/)
