#!/usr/bin/env python3
"""
lint_wiki.py — 自动化 wiki 健康检查脚本
基于 Karpathy LLM Wiki 模式，检测以下问题：
  1. 孤儿页（无其他已收录页面链接到它）
  2. 缺少"关联页面"或"关联"区块的页面
  3. 缺少"参考来源"区块的页面
  4. 缺少"英文缩写速查"区块的页面（信息型 backlog；新建/大幅改写页须补齐）
  4b. 英文缩写速查区块位置错误（须在「一句话定义」之后、「为什么重要」之前）
  5. 内链断链（链接目标文件不存在）
  6. 空壳页面（内容过少，< 200 字）
  7. Sources 孤儿（sources/papers 中链接到不存在 wiki 页）
  8. 陈旧页面（sources 文件比对应 wiki 页新，需 review）
  9. 矛盾检测（同一概念在不同页面有相反描述）
 10. Frontmatter 缺少 type 字段（V8 新增）；status 取值不在 stub / draft / complete；
     original 须指向带唯一合法「通读」字段的 sources/ 归档
 11. 知识库活跃度检查（V8/V32：优先 wiki/roadmap 近 30 天 git 提交；git 不可用时回退 log.md）
 12. concepts/methods/tasks 缺少 summary/description 字段（V10 新增）
 13. formalizations/ 公式变量在正文是否有物理含义解释（V21 新增）
 14. 高频引用的 methods/ 缺少 queries/ 操作指南或 comparisons/ 对比页（V22 新增，信息型）
 15. wiki/entities/paper-* 元数据基线（V23/V31 新增，信息型）：
     - frontmatter 至少含 arxiv/venue/code 三类来源键之一；
     - 正文至少含「方法栈 / 评测 / 与其他工作对比」三段式；
     - 正文须含 ``## 结论``（后续 ingest 必做；历史 backlog 信息型）。
 16. 陈旧声明巡检（V24 新增，信息型）：正文含「SOTA / state-of-the-art /
     当前最强 / 最新」等绝对化措辞，但 frontmatter updated 早于库内共享 tag
     的更晚页面时，提示复核断言时效性。
 17. 缺页概念巡检（V24 新增，信息型）：正文以 **加粗** 或 `反引号` 形式被多页
     高频引用、但库内无独立 concepts/methods/formalizations 页的术语，输出
     "建议新建页"候选清单，作为后续 ingest/query 选题入口。

用法：
  python3 scripts/lint_wiki.py
  python3 scripts/lint_wiki.py --write-log   # 同时将报告写入 log.d/ 碎片
  python3 scripts/lint_wiki.py --report      # 保存 markdown 报告到 exports/lint-report.md
"""

import argparse
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

from check_project_nodes import check as check_project_nodes
from markdown_it import MarkdownIt
from original_reading import original_entries, reading_status
from utils.markdown import (
    extract_internal_links as _extract_md_links,
)
from utils.markdown import (
    parse_frontmatter as parse_raw_frontmatter,
)
from utils.markdown import (
    strip_code_blocks,
)

REPO_ROOT = Path(__file__).parent.parent
WIKI_DIR = REPO_ROOT / "wiki"
CANONICAL_FACTS_FILE = REPO_ROOT / "schema" / "canonical-facts.json"
LEGACY_BASELINE_REL = Path("schema") / "lint-legacy-baseline.json"
WIKI_FILENAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*\.md$")

# methods/ 页面入链数超过该阈值即视为"高频引用"，需有对应 queries/comparisons 操作落地
METHOD_PRACTITIONER_INBOUND_THRESHOLD = 3

# 绝对化/时效性措辞（stale claim 巡检 V1）：正文出现这些词，但该页 frontmatter
# updated 早于库内共享 tag 的更晚页面时，给出 INFO 级提示，提示复核断言时效性。
STALE_CLAIM_PATTERNS = [
    r"\bSOTA\b",
    r"state[- ]of[- ]the[- ]art",
    r"当前最强",
    r"目前最强",
    r"当前最佳",
    r"目前最佳",
    r"业界最强",
    r"迄今最强",
    r"最新",
]

# 陈旧声明巡检的误报豁免：命中绝对化措辞不等于本页在下时效性断言。以下六类是
# 结构性误报，按命中处的上下文豁免，避免为迁就正则去改写本就正确的正文：
#   1) 否定语境：「这是部署证据，不是策略 SoTA」「不要把它读成又一个 SoTA」
#      「这一行不可直接当 SOTA 通才」等辟谣式写法，本身就在否认该断言；否认也
#      可落在动词上（「0.1–0.2 pp 不足以支撑『全面 SOTA』叙事」「WM 不负责单独
#      变成 SOTA VLA」「诚实的 technical report：不包装成 SOTA」），与
#      「不是 / 不可」同为「不 + 谓词」的辟谣；中文里
#      辟谣也可后置（「0.066 vs 0.067，读『SOTA 碾压』会过读」），落笔顺序相反、
#      语义同为否认，故前置线索回看、后置线索前看，都限制在命中词同句内；
#   2) 库内页面名：「VLA SOTA Leaderboard」是 entities/vla-sota-leaderboard.md 的
#      页面标题，正文引用它属导航，不是本页断言；
#   3) 运行时对象：「服务端只保留最新 pending 帧」「取最新状态」「只在最新候选
#      过门后刷新」描述系统行为，不会随领域进展过时；写成行内公式的运行时量
#      （「内层根据最新 \(\mathbf{q}\) 生成指令」）同属此类，只是用符号而非名词落笔；
#   4) 英文缩写速查区块：`| SOTA | State of the Art | 排行榜对照参考 |` 是词条
#      释义表（写作规范要求的固定区块），在给缩写下定义而非给结论下断言，
#      与「常见误区」区块同属结构性区块，扫描前整段剥离；
#   5) 对照基线的类别名：「相对经典/SOTA 基线，证书平均收窄 51.6%」里的 SOTA 指
#      被比较的那批既有方法，是对照组标签而非本页对自身的断言；与 2) 的页面名
#      引用同属指称，故按命中词后紧跟的「基线 / baseline」豁免；
#   6) 历史限定的旧最优：「FROSS (prior SoTA)」「定性对比 prior SoTA FROSS」里的
#      SoTA 已被 prior / 先前 显式钉在过去，指的是被比较的那个旧最优方法，断言
#      自带时间限定、不会随领域进展过时；与 5) 同属对照组指称，只是限定词落在
#      命中词**前**，故按紧邻前缀的「prior / previous / 先前 / 此前」豁免。
STALE_CLAIM_NEGATION_CUES: tuple[str, ...] = (
    "不是",
    "并非",
    "不算",
    "称不上",
    "不要",
    "而非",
    "不应",
    "不可",
    "不足以",  # 「0.1–0.2 pp 不足以支撑『全面 SOTA』叙事」：否认落在谓词上
    "不负责",  # 「WM 不负责单独变成 SOTA VLA」：同为「不 + 谓词」的辟谣
    "不包装",  # 「诚实的 technical report：不包装成 SOTA」：同为「不 + 谓词」的辟谣
    "不提出",  # 「不提出单一 SOTA 系统，而是做结构性对照实验」：同为「不 + 谓词」的辟谣
    "未给出",  # 「未给出单一 SOTA 训练配方」：同为「未 + 谓词」的辟谣
    "不能称",  # 「Pull Out Key 等任务未全面领先，不能称每个任务都 SOTA」：否认落在谓词上
    "不支持",  # 「论文自称不支持 SOTA 结论」：同为「不 + 谓词」的辟谣
    "未必",
    "勿",
)
# 命中词前回看的字符数（并限制在同一句内：遇句末标点/换行即截断）
STALE_CLAIM_NEGATION_WINDOW = 30
STALE_CLAIM_SENTENCE_BREAKS = "。！？；\n"
# 后置否定线索：把「读成 X」的读法判为过度解读，与前置的「不是 X」同为辟谣
STALE_CLAIM_OVERREAD_CUES: tuple[str, ...] = (
    "过读",
    "过度解读",
    "读过头",
)
# 命中词后前看的字符数（同样限制在同一句内）
STALE_CLAIM_OVERREAD_WINDOW = 30
# 「最新」后紧跟的运行时对象名词；中间允许夹一段英文/数字标识（如「最新 pending 帧」）。
# 「画面 / 图像」指策略每步拿到的当前相机输入（「小模型结合最新画面高频出动作」），同属运行时量；
# 「深度图」同理（「RL 策略依据最新深度图与运动状态追踪 carrot」）。
# 「环境状态 / 几何状态 / KV Cache」同为推理或规划时刻读取的运行时状态与缓存对象。
STALE_CLAIM_RUNTIME_OBJECT_RE = re.compile(
    r"[\sA-Za-z0-9_./-]{0,16}(?:帧|(?:环境|几何)?状态(?!算法|模型|方法)|观测|位姿|数据|快照|消息|指令|读数|候选|画面|图像|深度图|"
    r"(?:相机画面|相机图像|语义记忆|(?:可用\s*)?[Kk][Vv]\s*[Cc]ache|缓存|完成版本)(?!算法|模型|方法))"
)
# 「SOTA / state-of-the-art + 基线」是对照组的类别名（「相对经典/SOTA 基线，证书
# 平均收窄 51.6%」），指的是被比较的那批既有方法，不是本页对自身的时效性断言；
# 与「库内页面名引用」同属导航/指称而非结论，故按命中词后**紧跟**的
# 「基线 / baseline」豁免；只允许夹一两个空白，避免把跨短语的命中一并放行。
STALE_CLAIM_BASELINE_LABEL_RE = re.compile(r"\s{0,2}(?:基线|baselines?)", re.I)
# 「prior / previous / 先前 / 此前 + SOTA」把命中词显式钉在历史上（「FROSS (prior
# SoTA)」指被比较的那个旧最优方法），与「SOTA 基线」同属对照组指称，只是限定词
# 落在命中词前，故按**紧邻前缀**豁免；只允许夹一两个空白，避免跨短语放行。
STALE_CLAIM_PRIOR_QUALIFIER_RE = re.compile(r"(?:prior|previous|先前|此前)\s{0,2}$", re.I)
# 前缀回看的字符数（够容纳「previous 」这类最长限定词 + 空白）
STALE_CLAIM_PRIOR_QUALIFIER_WINDOW = 12
# 「最新」后紧跟的行内公式运行时量（如「最新 \((\mathbf{q},\mathbf{e})\)」）：与
# 「最新状态/读数」同为运行时对象，只是把量写成符号而非名词，同样不随领域进展过时。
STALE_CLAIM_RUNTIME_MATH_RE = re.compile(r"\s{0,2}\\\([^\n]{0,80}?\\\)")
# 「以原文为准」式核对提示：「清单可能滞后于论文最新版本」「引用前自行核对最新
# LICENSE」是叮嘱读者回查一手源，不是本页对领域进展的断言，不会随时间过时（上千个
# 策展页共用前一句模板）；只认紧邻「最新」的「滞后于论文 / 核对」前缀，避免把
# 「X 的最新版本」这类真断言一并放行。
STALE_CLAIM_DEFER_TO_SOURCE_RE = re.compile(r"(?:滞后于论文|核对)$")
# 命中词所在的「英文/数字/空格/连字符」连续片段，用于还原被引用的页面标题
STALE_CLAIM_SPAN_CHAR_RE = re.compile(r"[A-Za-z0-9 -]")

# 缺页概念巡检 V1：正文以 **加粗** 或 `反引号` 形式被多页引用、但库内无独立
# concepts/methods/formalizations 页的术语，给出"建议新建页"候选（INFO 级）。
# 单 token 词形（可含连字符 / 加号），用于排除路径、文件名、整句等噪声。
MISSING_CONCEPT_TERM_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+\-]{1,30}$")
# 被至少这么多不同页面引用才视为"高频"，避免低频术语刷屏。
MISSING_CONCEPT_PAGE_MIN_PAGES = 6
# 策展索引页（painode-* / paper-sa-* / paper-as-* / paper-pai-* 等）模板里的
# **分类学标签**，两种写法：
#   「该条目在 Physical AI 清单中的角色是 **resource**，分组 **Newsletters & Blogs**。」
#   「…收录于 awesome-physical-ai（natnew）**第 009/384** 条，分组 **Benchmarks**。」
# 「角色是」后面是清单的 type 枚举（resource / community / hardware / course /
# standard / person / list / dataset / lab / method / conference / company / book /
# benchmark…），「分组」后面是分组名（Benchmarks / Datasets / Companies / Books /
# Courses / Manipulation…）。上千个策展页共用这两句模板，会把 20 个元数据标签一起
# 顶成「高频缺页候选」，把真正的缺页信号挤出候选榜。
# RCL Awesome-WAM 策展页（paper-rcl-*）的分组标签写在第三种位置——「技术地图 的
# **WAMs** 分组逐条展开」，标签在提示词「分组」之前，前两式匹配不到，会把
# WAMs / Datasets 两个分组名顶进候选榜（180 / 35 页），一并剔除。
# 这里只剔除**标签本身连同它的提示词**，不动周围正文；也不逐个加停用词——那会让
# 同一批词在别处作为真概念出现时也被静音（与 venue/type 那类「无论出现在哪都是
# 字段名」的停用词不同，benchmark / manipulation / dataset 在别处是真概念）。
CURATED_TAXONOMY_LABEL_RE = re.compile(
    r"清单中的角色是 \*\*[^*\n]+\*\*|分组 \*\*[^*\n]+\*\*|\*\*[^*\n]+\*\* 分组逐条展开"
)
# 候选输出上限，避免淹没健康报告。
MISSING_CONCEPT_PAGE_MAX_CANDIDATES = 15
# 明显非概念的高频 token（frontmatter 键 / 布尔值等），不计入候选。
MISSING_CONCEPT_STOPWORDS: set[str] = {
    # 配置字段、命令和数据档位，不是独立机制：Config/config 是配置对象/JSON 键，
    # target 是任务目标/硬件目标字段，full/real/other 是安装、数据或许可证枚举，
    # serve/torchrun 是服务与分布式启动入口，v2 是资料/软件版本号。
    "config",
    "target",
    "full",
    "real",
    "other",
    "serve",
    "torchrun",
    "v2",
    # NumPy 和 flash-attn 在复现页中是 Python 依赖包名；不是数组计算或注意力
    # 机制的缺页信号，后者已有 concepts/transformer.md。
    "numpy",
    "flash-attn",
    # Ground 混合数据子集名、grounding 动词与地面模式；Motion 混合数据结构、
    # 源码目录和系统层标签。相关机制分别归接地/重定向/轨迹优化，不合建同名概念页。
    "ground",
    "motion",
    # simulation 是仿真后端/目录/系统层标签；仿真机制与层次已有
    # concepts/robot-simulation-three-layers.md，和 sim 枚举同类。
    "simulation",
    "type",
    "tags",
    "related",
    "sources",
    "updated",
    "summary",
    "description",
    "true",
    "false",
    "null",
    # complete：节点 status / 完成档位 / demo 场景名；不是独立技术概念。
    # 例如「本节点 `complete` 表示文献解读完成」不构成缺页信号。
    "complete",
    # none：命中处均为 Python 空值 `None` 或配置枚举默认值 `none`（WeVisOne-VL /
    # GroundingPI 的拒答输出、Gymnasium 的 `render_mode=None`、AW-0 服务响应字段、
    # diagram-design 动效默认值），与 null/true/false 同类字面量，非可成页概念。
    "none",
    # exec：Python 内建执行函数、Shell 命令或 skill 的执行字段；不是单一机器人概念。
    "exec",
    "id",
    "title",
    # code：各页正文里的 `code` 均为 frontmatter 来源键引用（「官方入口见
    # frontmatter `code` / 项目页」「配套 SDK 入口见 frontmatter `code` 字段」），
    # 少数指项目页上的 **Code** 按钮，同为仓库入口指针，非机器人概念/方法/
    # 形式化，不应建独立页；与 type/tags/sources 同类 frontmatter 键停用词。
    "code",
    "wiki",
    "md",
    "http",
    "https",
    "main",
    # start：命中处均为源码路径后括号里的函数 / 方法名（`robot_interface.hpp`（`Start`、
    # `SetJointCommand`）、`daemon.py`（`start`、`_setup_backend`））或 CLI 子命令名
    # （`start` 启动、`status` 查询），是代码 token 而非机器人概念，与 main 同类。
    "start",
    # venue：各页正文里的 `Venue` / **Venue** 均为 paper-* 实体页「核心信息」表的
    # 发表信息行标签（`| **Venue** | ECCV 2026 |`），与 frontmatter 的 venue 来源键
    # 同义（见 _check_paper_entity_metadata 的 source_keys），是出版元数据字段名，
    # 非机器人概念/方法/形式化，不应建独立页；与 arxiv/code/type/tags 同类停用词。
    "venue",
    # clip：正文里既指 CLIP 视觉-语言模型，又指力矩「限幅」动词（torque clip），
    # 两义被小写 slug 合并，非单一可成页概念，作停用词不再误报为「缺独立页」。
    "clip",
    # meta：命中处分属四种不相干的含义——公司名（paper-sam3 的 **Meta**、Meta Quest
    # 组织标签 `meta`）、技能清单的分组名（superpowers / agent-skills 的 **Meta** 技能域）、
    # 元数据字段（paper-lt-mem 的 **Meta** 动态性元数据、LeRobot 数据集的 `meta` 目录），
    # 被小写 slug 合并，非单一可成页概念；与 clip 同类多义停用词。
    "meta",
    # scan / Scan 分别用作 CLI 子命令、ROS 话题、技能名和流式处理原语。
    # 小写归并把不同含义计成同一概念。
    "scan",
    # verify / Verify 用于不同工具的子命令、感知技能和验收步骤，具体含义由各页定义。
    "verify",
    # v1：命中处均为 arXiv 版本号（「截至某日仍为 **v1**」「本页依据 **v1**」），是论文
    # 元数据的版本标记，非机器人概念/方法/形式化；与 arxiv / venue 同类出版元数据停用词。
    "v1",
    # arxiv：预印本托管/出版平台（基础设施），非机器人概念/方法/形式化，
    # 不应建独立 concepts/methods 页；与 http/https/main 同类基础设施停用词。
    "arxiv",
    # github：代码托管平台（基础设施），各页命中处均为「**GitHub** 仓库/开源入口」
    # 的指称（entities/openloong.md、entities/tnkr.md、paper-* 的核心信息表等），
    # 非机器人概念/方法/形式化，不应建独立页；与 arxiv 同类基础设施停用词。
    "github",
    # agent：命中处全是软件框架的表格行标签或类名族——MimicKit / ProtoMotions 的
    # 训练 **Agent** 模块（`PPOAgent` / `AMPAgent`）、Jetson AI Lab / Open Code
    # Review / 编码 agent 课程的「**Agent**」栏目名、COMPASS 的「Agent-driven」
    # 工程化。编码 agent 的概念本体已由 concepts/agentic-coding-software-fundamentals.md
    # 承接，强化学习的 agent 由 methods/reinforcement-learning.md 定义；裸 token
    # 与 model / state 同类，不单建概念页。
    "agent",
    # skills：命中处是 `skills` CLI（从 GitHub 安装 agent skill 包，entities/birdview.md）、
    # 配置字段名（entities/rsi-harness.md）与「loco+manip **skills**」的泛指复数
    # （paper-kino.md），三义被小写 slug 合并，非单一可成页概念；与 clip / train
    # 同类语义噪声停用词。
    "skills",
    # license：各页正文里的 `LICENSE` 均为仓库许可证文件名 / SPDX 口径引用
    # （如「仓库 `LICENSE` 文件」「以 LICENSE 为准」），是法务/文件名 token，
    # 非机器人概念/方法/形式化，不应建独立页；与 md/arxiv 同类基础设施停用词。
    "license",
    # train：正文里的 `train` / **train** 均为动词「训练」或 `train/eval` 数据
    # 划分口径（如「先 train 再 eval」「train split」），非可成页的机器人概念，
    # 与 clip（限幅动词）同类语义噪声，作停用词不再误报为「缺独立页」。
    "train",
    # validate：各页正文里的 `validate` / **Validate** 均为工具页的 CLI 子命令名或
    # 流水线阶段标签（如 `validate <type> <file> --quality showcase --json`、
    # 「Plan → Generate → **Validate**」），是命令/阶段 token，非机器人概念/方法/
    # 形式化，不应建独立页；与 train / eval / play / stop 同类命令名停用词。
    "validate",
    # generate：各页正文里的 **Generate** / `generate` 均为流水线阶段标签（SoftMimicGen /
    # SimReady 的 Measure → Solve → **Generate**、ArXiVisual / Archify 的阶段表行）或
    # HF `generate` 推理 API 方法名（llada2-2-flash），是阶段/命令 token，非机器人
    # 概念/方法/形式化，不应建独立页；与 validate / export 同类阶段名停用词。
    "generate",
    # analyze：各页正文里的 **Analyze** / `analyze` 均为流水线阶段标签或 CLI 子命令名
    # （如论文/工具流程中的 Analyze 阶段），是通用阶段/命令 token，非独立机器人概念。
    "analyze",
    # default：各页正文里的 `default` / **Default** 均为配置/档位名——roboparty 策略配置名、
    # MJCF `default` 类、WH0 多卡 `default` profile、SONIC 发布权重的 **Default** 档、
    # Exploy 的 **Default** 子图，是配置 token，非机器人概念/方法/形式化，不应建独立页。
    "default",
    # inference：各页正文里的 `inference` / **Inference** 均为仓库入口脚本名、包目录名或
    # 阶段表行标签（cosmos-framework `scripts.train` / `inference`、valen、roboparty-ufo
    # 的 `ufo/inference`、HumanEgo 的 `inference` 抽象），与已作停用词的 train / eval
    # 成对出现，是命令/阶段 token，不应建独立页。
    "inference",
    # export：各页正文里的 `export` 均为工具页的 CLI 子命令名（Ultralytics
    # `train` → `val` → `export` 导出 TensorRT/ONNX、Codex Security 的 `export`
    # SARIF、MARGoS 的 `export` / `import`、draw.io 插件的导出步骤），是命令 token，
    # 非机器人概念/方法/形式化，不应建独立页；与 train / validate / eval 同类命令名停用词。
    "export",
    # uv：各页正文里的 `uv` 均为 Astral 的 Python 包管理器命令（`uv run` /
    # `uv sync` / `uv pip install`，复现路径工具链引用），是打包/环境基础设施，
    # 非机器人概念/方法/形式化，不应建独立页；与 arxiv/license/md 同类基础设施停用词。
    "uv",
    # conda：各页正文里的 `conda` 均为复现路径里的 Python 环境管理器引用
    # （「`conda` 环境 → `pip install -e .`」「`conda` 环境名 `letools`」），
    # 是打包/环境基础设施，非机器人概念/方法/形式化，不应建独立页；
    # 与 uv/arxiv/license/md 同类基础设施停用词。
    "conda",
    # sequencediagram：各页正文里的 `sequenceDiagram` 均为 Mermaid 图类型关键字
    # （论文实体页「源码运行时序图」章节的写作约定，如「代码发布后应补
    # `sequenceDiagram`」），是文档语法 token，非机器人概念/方法/形式化，
    # 不应建独立页；与 md/http 同类文档基础设施停用词。
    "sequencediagram",
    # printf：各页正文里的 `printf` / `fprintf` 均为 C 标准库打印调用，作为
    # 「实时控制环里禁做阻塞 I/O」的反例出现（UART bring-up 调试、EtherCAT
    # 循环延迟累计等），是语言/工具链 token，非机器人概念/方法/形式化，
    # 不应建独立页；与 uv/md 同类基础设施停用词。
    "printf",
    # stop：各页正文里的 `STOP` / `stop` 是运行时命令名或枚举值，三义被小写
    # slug 合并——BehaviorTree/Groot 控制命令（`STOP`→复位→`RESUME`，其语义已在
    # concepts/behavior-tree-vla-orchestration.md 的命令表逐条释义）、agent 自
    # 校正循环的动作枚举（img2threejs 的 `continue`/`refine-code`/`stop`）、
    # 导航评测的片段类别（Green for Go 的 stop 片段）。非单一可成页概念，
    # 与 clip（模型名 vs 限幅动词）同类语义噪声。
    "stop",
    # eval：各页正文里的 `eval` / **Eval** 均为仓库入口脚本名或任务名后缀
    # （「无可对齐的 `train` / `eval` 入口」「`lego run` / `eval` / `viewer`」、
    # Isaac Lab 任务用途标签 `Eval`），与已作停用词的 `train` 成对出现，是
    # 工具链/命令 token；评测作为机制已由 concepts/sim-vs-real-eval-gap.md、
    # concepts/motion-control-policy-evaluation-metrics.md 等页覆盖，不应建独立页。
    "eval",
    # play：各页正文里的 `play` / **Play** 是运行时命令或脚本名——mjlab/Isaac Lab
    # 的回放脚本与配置（`scripts/play.py`、`play_env_cfg`、「课内第一次 `play`」）、
    # Omniverse timeline 的 **Play** 按钮（OmniGraph 的 On Playback Tick 触发条件）。
    # 与 stop（BehaviorTree 命令名 / 动作枚举）同类运行时命令 token，非机器人
    # 概念/方法/形式化，不应建独立页。
    "play",
    # alpha：三义被小写 slug 合并——SAC 的熵温度系数 `alpha`（自动 entropy tuning，
    # 其语义已在 comparisons/ppo-vs-sac.md 与 queries/rl-hyperparameter-guide.md 的
    # 超参表逐条释义）、互补滤波/估计器的融合系数（concepts/state-estimation.md）、
    # 以及成熟度或产品标签 **Alpha**（Isaac Lab-Arena 的发布档、KinetIQ 的双臂机型）。
    # 与 clip（模型名 vs 限幅动词）同类语义噪声，非单一可成页概念。
    "alpha",
    # task：各页正文里的 `Task` / **Task** 均为评测框架的类抽象与字段名——Inspect
    # Robots / Isaac Lab-Arena / Robocurve / DeepInsight 的 `Task`（episode driver，
    # 与 `Scene`/`Scorer` 并列，语义已在各页 API 表逐条释义）、ScienceDiscovery 的
    # 子代理调用名 `task`、PRM-as-a-Judge 的 JSONL 字段 `task`；同时是 frontmatter
    # `type: task` 的类型值。任务域本体归 `wiki/tasks/*`（locomotion /
    # loco-manipulation / manipulation 等），与 type/tags 同类类型 token，不建概念页。
    "task",
    # robot：各页正文里的 `Robot` / **Robot** 全是代码/工具 token，无一在指本体
    # 概念——LeRobot 的硬件接口类 `Robot`、dynibo 自 URDF 校验缓存的 `Robot` 树、
    # OpenVINO Physical AI 部署链 `InferenceModel`→`PolicyRuntime`→`Robot`、
    # FreeCAD 的 **Robot** 工作台、open-duck-mini-viewer 的脚本对象 `Robot`，
    # 以及 cyclo-intelligence 的 `inference_mode` 枚举值 `robot`（对 `simulation`）。
    # 与 state / reset / qpos 同类「类名 + 字段值」token；机器人本体的形态学讨论
    # 已由 concepts/humanoid-vs-other-robots.md 等页承载，不建 concepts/robot.md。
    "robot",
    # ours：论文实验表里的 **Ours** 行标签（「本文方法」），命中处全是与 baseline
    # 并列的对照行或消融列（4DAnyone 的生成一致性表、RaGA 的对比可视化、DPL /
    # T-GMP / iCrowdNav 的成功率与代价表、AME 的 ablation）。它是行文指称而非
    # 任何机器人概念，与 type/tags/venue 同类「表格/元数据标签」停用词。
    "ours",
    # fast：三义被小写 slug 合并——π0-FAST 系的频域动作序列 **tokenizer**
    # （已由 methods/star-vla.md 的离散 token 分支与 concepts/foundation-policy.md
    # 的双动作头记述）、智在无界的开源项目 **FAST**（已由 entities/cn-os-fast.md
    # 覆盖）、以及推理档位/后端名 **Fast**（LocateAnything 的 Fast/Hybrid/Slow 三档、
    # DM0.5 的 TRT `fast` backend）。非单一可成页概念，与 clip（模型名 vs 限幅动词）、
    # alpha（熵温度 vs 滤波系数 vs 版本标签）同类语义噪声。
    "fast",
    # auto：各页正文里的 `auto` / `AUTO` 均为配置项的「自动档」枚举值——core-retarget
    # 的后端选择（`auto` 优先 C++ 核）、HandUMI 的 `--retarget-mode` 默认值、
    # FreeToken 的 MoE 执行策略（`auto` 对 MoE 默认 offload）、Kimodo 的
    # `KIMODO_DEVICE_..._AUTO`、WorldScape-Policy-2 的语言模式（`fine` vs `auto`）。
    # 它是「让工具自己挑」的默认档位标签，各页已在配置表逐条释义，非机器人
    # 概念/方法/形式化；与 stop / play（运行时命令名）同类工具链 token，不建独立页。
    "auto",
    # gpu：各页正文里的 `GPU` / **GPU** 全是算力硬件与后端档位标签——实体页
    # 「硬件要求」表行（DexMal DM05「训练建议 8 卡 / 推理 1 卡」、HKTex 的
    # `--gpu 0`、depth-anything-cpp 的 `DA_GGML_CUDA` / `METAL` / `VULKAN`）、
    # 推理设备枚举（OpenVINO 的 `CPU` / `GPU` / `NPU`）、仿真后端名
    # （wheel-legged-genesis 的 `gpu` / `cuda` backend），以及 cuRobo「把运动生成
    # 搬到 GPU 上批量并行」的算力叙述。它是计算硬件/后端基础设施，非机器人
    # 概念/方法/形式化；与 uv / conda / arxiv 同类基础设施停用词，不建独立页。
    "gpu",
    # l1：两类语义被同一 slug 合并——(a) 回归损失/距离（EffVLA 的「单 pass L1」、
    # 小米 Choice Policies 的「L1 选优 winner-take-all」），该机制已由
    # formalizations/behavior-cloning-loss.md 的连续动作回归损失一节覆盖；
    # (b) 三套互不相干的分级阶梯里的「第 1 级」标签——人形测试的 L0–L5 部件台架级
    # （concepts/humanoid-testing-workflow.md）、GWM 能力路线图 L1–L5
    # （entities/paper-gwm-first-principles.md）、LIBERO-Recover 的 L1–L4 恢复难度
    # （entities/paper-libero-recover.md），各页已在自己的分级表逐条释义。
    # 非单一可成页概念，与 clip（模型名 vs 限幅动词）、alpha（熵温度 vs 滤波系数
    # vs 版本标签）同类语义噪声。
    "l1",
    # python：各页正文里的 `Python` / **Python** 全是语言/环境版本约束与脚本入口
    # 标签——实体页「依赖」表行（cyclo-control 的 `numpy<2`、EmbodiChain 的
    # 3.10–3.12、TypeSafe JEV 的 `uv add typesafe-sdk`）、多语言 SDK/插件并列
    # （PlotJuggler 的 Lua 与 Python 自定义函数编辑器）、以及「用 Python 而非 ad hoc
    # 脚本」的接口叙述（ScheduleStream）。它是编程语言/打包环境基础设施，非机器人
    # 概念/方法/形式化；与 uv / conda / printf 同类工具链停用词，不建独立页。
    "python",
    # api：各页正文里的 **API** / `api` 全是服务或 SDK 入口指称——paper-* / 工具实体
    # 「资源」表的 **API** 文档行（Vidu S2 的 platform 文档）、「个人走 **API** 而非
    # 自托管」的部署口径（Kimi K3）、仿真器接口清单（Flightmare 的重置/控制/状态
    # 获取）、硬件路线图里的「统一 **API**」与 RPent 的 `api` 规划器后端名。它是
    # 软件接口基础设施，非机器人概念/方法/形式化；与 github / uv / python 同类
    # 工具链停用词，不建独立页。
    "api",
    # infer：各页正文里的 `infer` / **infer** 均为仓库推理入口脚本名或 RPC 方法名
    # （「无可辨识 `train` / `infer` 入口」、RoboColiseum 的 JSON-RPC `infer`、
    # VGG-TTT 的「先 `infer` 全场景」），以及 RTC 对照表的推理时变体行标签；与已作
    # 停用词的 `train` / `eval` 成对出现，是命令 token。推理期机制已由
    # concepts/control-inference-frequency-decoupling.md 等页覆盖，不建独立页。
    "infer",
    # direct：命中处是 Isaac Lab 环境名的 `Direct` 后缀 / **Direct** 工作流（单类实现，
    # 对照 Manager-Based，entities/isaac-lab-default-environments.md）、HumanNet
    # Embodied Use 的 Limited / Indirect / **Direct** 分档标签（comparisons/
    # humannet-table1-human-video-corpora.md、paper-egoverse.md）与 INTACT 的 `Direct`
    # 评测模式，多义被小写 slug 合并，非单一可成页概念；与 clip / skills 同类停用词。
    "direct",
    # beta：命中处分属三种不相干的含义——软件发布阶段（PlotJuggler PJ4 3D Scene、Newton
    # Kamino、DimOS G1 支持的 **beta**、LejuBFM 仓库 `beta` 分支）、超参名（SDPG 的
    # `BETA` 系数）与 Beta 分布（Xiaomi-Robotics-0 的 flow 时间步采样），被小写 slug
    # 合并，非单一可成页概念；与 clip / meta 同类多义停用词。
    "beta",
    # choice：命中处均为 typed-decision 模型的 API 原语 / 输出类型名（Laya / Laya-MLX /
    # Valen / Jev 的 `choice` / **Choice**，Intern-Decision、NavJev 沿用同一接口），
    # 本体已由 entities/laya.md、entities/typesafe-jev.md 的接口表承载；与 infer /
    # validate 同为代码 token，不建独立页。
    "choice",
    # pip：Python 包安装器，命中处均为「`pip` 安装后…」的复现入口指称（robot_descriptions.py、
    # Isaac Teleop、Cepheid、SmolWAM、ADAMS 等），是工具链基础设施，非机器人概念/
    # 方法/形式化；与 github / uv / python 同类工具链停用词。
    "pip",
    # pi：同形异义缩写，无单一概念可建页——Modelica 的圆周率常量 `pi`、Pi 编码 agent
    # CLI（`pi install ...`）、StarVLA 的 **PI** flow-matching 动作头、ENPIRE 的
    # **PI**（Policy Improvement）模块、仿生多模态评测的 **PI**（Performance
    # Improvement）指标等；π0 / π0.5 策略已由 methods/pi0-policy.md
    # 承载（正文写作 π 而非 pi），不建 concepts/pi.md。
    "pi",
    # run / evaluate / make：命令行与 API 动词 token——`ros2 run`、`docker run`、
    # Gymnasium `gym.make`、robosuite `suite.make`、`make` 构建目标、rsl_rl /
    # TensorFlow / Pelican-VL 的 `evaluate` 函数或子命令、GR00T 流程的 **Evaluate**
    # 步骤标题；与 infer / validate / choice 同为代码 token，非机器人概念，不建独立页。
    "run",
    "evaluate",
    "make",
    # execute：MCP server / agent 工具的方法名与 CLI 子命令 token——openfoam-mcp-server、
    # viznoir、solidcraft、ABot-Claw、AnsysAgent 源码阅读记录里的 `execute` 函数/路由，
    # 与 run / evaluate / make 同为代码 token，非机器人概念，不建独立页。
    "execute",
    # sim：仿真/真机切换开关的参数值（AUBO MoveIt `sim:=false`、Crazyswarm2
    # `backend:=sim`、LeTools deploy.yaml 的 `sim`/`real`）与 RoboSimStudio 的 `Sim`
    # 类名、AnyTouch2 数据集的 **Sim** 子集标签；仿真概念本体已由
    # concepts/robot-simulation-three-layers.md / sim2real.md 承载，不建 concepts/sim.md。
    "sim",
    # scene：仿真/评测框架的类名与配置键——Inspect Robots 与 Isaac Lab Arena 的 **Scene**
    # 抽象（与 Task / Scorer、Embodiment 并列的组件名）、RoboSimStudio / Particles4All 的
    # `Scene` 类、FLUX.3 Action SO-101 检查点的 `scene` 相机键；各页指代各自框架的场景容器，
    # 非独立机器人概念，场景描述本体已由 concepts/robot-simulation-three-layers.md 承载。
    "scene",
    # update / forward / init / load / deploy / loop：源码阅读记录里的函数名与生命周期
    # 方法 token——控制器的 `init` / `update`（ros2_control、OCS2 LeggedController、
    # EMGFilters）、PyTorch 模块的 `forward`、PPO 的 `update`、Arduino 的 `setup` /
    # `loop`、`load` / `deploy` 入口函数与 `deploy` 分支名，以及行为树编排的
    # **LOAD** / `Loop` 命令名（命令语义已由 concepts/behavior-tree-vla-orchestration.md
    # 承载）、GR00T 流程的 **Deploy** 步骤标题；与 run / evaluate / make 同为代码 token，
    # 非机器人概念，不建独立页。
    "update",
    "forward",
    "init",
    "load",
    "deploy",
    "loop",
    # original：各页正文里的 `original` 均指 frontmatter 的 ``original:`` 字段（「原文通读
    # （见 `original`）」「本页 `original` 通读的教程」），是页面元数据字段名，
    # 与 sources / updated 同类，不建独立页。
    "original",
    # cli：各页正文里的 **CLI** / `cli` 均为工具实体「接口形态」表的行标签或仓库子命令
    # 目录名（zstandard / lz4 / arnis / embodichain 的命令行入口、SoccerDiffusion 的
    # `cli` 模块），是软件交付形态 token，非机器人概念/方法/形式化；与 conda / printf
    # 同类基础设施停用词。
    "cli",
    # image / render / inspect：各页正文里的 `image` / `render` / `inspect` 均为代码或工具
    # token——`image` 是观测字典 / 数据集 / Pipeline 的字段与参数名（Open X-Embodiment、
    # Evo-1、Qwen-Image 2.1、exercises 数据集）；`render` 是 Gymnasium 的环境 API 方法、
    # 数据集卡字段与 ArXiVisual 的 **Render** 阶段名；`inspect` 是 CAD skill / AIRoA 的
    # CLI 子命令、Python 标准库 `inspect` 与 INSPECT 论文名。与 export / validate /
    # reset 同类命令 / 字段名，非机器人概念/方法/形式化，不建独立页。
    "image",
    "render",
    "inspect",
    # data：各页正文里的 `data` / **Data** / `DATA` 均为文件格式或代码里的键/目录名——
    # RoboSet HDF5 的 `Trial0/data` 组、MCAP 的 **Data** record 类型、embodichain /
    # valen 的 `data` 目录、X-Tokenizer 官网图表 `DATA` 标签；与 qpos / actions 同类代码
    # token，数据本体已由各数据集实体页与 overview/hub-data-pipeline.md 承载。
    "data",
    # draft：命中处均为页面成熟度 ``status`` 的取值（「本页暂为 `draft`」「本页为
    # **draft**」），或 CAD 代码里的拔模参数名 `draft`（multi-agent-cad）；与 type /
    # updated 同类页面元数据 token，非机器人概念/方法/形式化，不建独立页。
    "draft",
    # connect：协议报文名与 API/系统调用方法名（MQTT `CONNECT`、Unix socket `connect`/
    # `accept`、LeRobot `Robot.connect`、xArm SDK `connect`、OmniGraph `connect`、
    # Isaac Teleop `CONNECT`）；与 init / load / deploy 同类代码 token，不单建概念页。
    "connect",
    # doctor：CLI 环境诊断子命令（agent-reach / ffmpeg-skill / omnisim / so-arena /
    # softvtbench / rlebench 的 `doctor`）；与 validate / eval / export 同类命令 token，
    # 非可成页机器人概念。
    "doctor",
    # metadata：数据集与消息格式字段名（LeRobot v3 **Metadata**、HandUMI / Holoscan /
    # RekaDaily / SPL / robot-in-context-learning 的 `metadata`）；与 data / tags 同类
    # 结构化字段 token，不单建概念页。
    "metadata",
    # pose：多义的代码/奖励/缩写 token——fairmotion 的 `Pose` 类、asimov-v1 的奖励项
    # **Pose**、Forge 的任务空间位姿目标 **Pose**、carm-lerobot/vgg-ttt 的 `pose` 字段、
    # POSE 论文缩写；位姿几何本体已由 formalizations/3d-coordinate-transforms-vision-robotics.md
    # 与 so3-rotation-representations 承载，不按裸 token 单建概念页。
    "pose",
    # review：学术期刊论文类型标签（Science Robotics **Review**、Nature **Review**）；
    # 与 ours / venue / draft 同类出版元数据标签，非机器人概念。
    "review",
    # sync：推理/时钟同步模式枚举与包名（`async` / `sync` 执行模式、Isaac Teleop `SYNC`、
    # PTP `Sync` 报文）；与 auto / default / direct 同类模式枚举 token，不单建概念页。
    "sync",
    # async：与上面 sync 成对的异步执行/推理模式枚举与 Python `asyncio` 生态 token
    # （SLAM Toolbox **Async**、cn-os-efmnode / OMG 的 `async` 闭环、wam-realtime-async
    # 的 **async** 行标签），与 sync / real / full 同类模式标签，不单建概念页。
    "async",
    # done：RL 环境终止标志与浏览器/Agent 停止动作枚举（Gymnasium 旧版 `step()` 返回
    # `done`、karpo-browser / karpo-browserbench / karpo-decision-27b-act 的 `DONE`）；
    # 与 stop / reset 同类代码与动作枚举 token，不单建概念页。
    "done",
    # live：多义的运行时模式与状态标签（HandUMI 的 **live** 运动消费、Impeccable
    # **Live** 模式、LT-Mem **Live** 当前对象状态、RoboICL **LIVE** 历史策略）；互不
    # 相干的模式标签，非独立机器人概念。
    "live",
    # master：Git 仓库分支名（robosuite **master**、real2sim-eval / ros2_control /
    # trackerLab `master` 分支）；与 v2 / main 同类版本控制分支 token，非机器人概念。
    "master",
    # tanh：通用双曲正切激活函数 token（MLP 激活选择已在 concepts/mlp.md 覆盖，SAC 动作
    # 边界挤压与 Jacobian 修正已在 methods/sac.md 覆盖），与基础数学算子同类，不单建概念页。
    "tanh",
    # todo：仓库 README 与开源状态表的待办/待发布占位标记（gen2humanoid / paper-glob3r /
    # paper-me-vlm / paper-partialbigrasp / paper-seen2scene 的 **TODO**）；与 draft /
    # complete 同类成熟度标记 token，非机器人概念。
    "todo",
    # hand：多义代码/表格 token，互不相干——相机键名（carm-lerobot 的 `hand`）、ROS 启动参数
    # （cn-os-wuji-description 的 `hand:=left`）、SDK 类名（cn-os-wujihandpy 的 `Hand`）、
    # 数据集文件名或子表行标签（dataset-hiphi-hand / paper-coordex / paper-hand-erc）。
    # 灵巧手指标与统一动作空间已由 concepts/dexterous-hand-payload-core-metrics.md 与
    # methods/uhas-unified-hand-action-space.md 承载，不按裸 token 单建概念页。
    "hand",
    # 原子操作原语/技能动词与行为树/affordance 动作标签：仅作任务原语、动作词表或工具名出现，
    # 不单独建概念页（操作/规划机制已由 tasks/manipulation.md、methods/agentic-manipulation-policies.md 等承载）。
    "place",
    "open",
    "pick",
    "close",
    "push",
    "observe",
    "rotate",
    "move",
    "pour",
    "press",
    "pull",
    "cut",
    "walk",
    "explore",
    "clean",
    "release",
    "wait",
    # 评测表行/状态/划分/基线/方位/数值精度等通用标签与代码关键字：与 ours / default / done 同类。
    "random",
    "average",
    "success",
    "human",
    "bfloat16",
    "import",
    "left",
    "right",
    "both",
    "environment",
    "inside",
    "object",
    "baseline",
    "compile",
    "engine",
    "graph",
    "instruction",
    "predict",
    "reasoning",
    "search",
    "status",
    "subtask",
    "text",
    "wrist",
    # gpt-5：闭源商业 LLM API / 评测表对照条目（无实体页，与早期 gpt-4 同类外部基准标识）。
    "gpt-5",
    # 小写合并造成的多义碰撞 token（非单一概念）：
    #   map   → 混合 mAP 指标、ROS `map` 坐标系、MAP 池化与 Map 算子
    #   s1    → 混合 Skild/Archon S1 模型、状态 s1 与场景编号 S1
    #   a1    → 混合 Unitree A1 四足平台、论文先验假设 A1 与 rollout 候选 a1
    #   l2    → 混合 L2 范数/硬件 L2 缓存、L2 级测试与手柄 L2 键
    #   core  → 混合 `core` 目录模块与 CORE/CoRE 论文缩写
    #   scope → 混合 Scope 表格/字段与 SCOPE 论文实体
    # read：POSIX `read`/`write` 系统调用或脚本/CLI 只读子命令（与 exec/start 同类代码 token）
    "map",
    "s1",
    "a1",
    "l2",
    "core",
    "scope",
    "read",
    # bsd-3-clause：SPDX 开源软件许可证标识符（与已豁免的 license 同类法务/元数据 token，
    # 非机器人概念/方法/形式化）。
    "bsd-3-clause",
    # mixed：多义枚举/数据集划分/架构模式标签（`VelocityRepresentation` 的 `mixed` 模式、
    # `clean` vs `mixed` 数据集、音频路由 **mixed**、attention **mixed** 模式），非单一概念。
    "mixed",
    # simple：多义英文形容词/地形难度档位/基准子集名（E-SDS 3–5 cm 起伏地形 **Simple**、
    # 任务难度 `Simple` 等），与 full/real/base 同类描述性/档位 token。
    "simple",
    # viewer：通用 UI/CLI 查看器或子命令 token（`.ua/` dashboard **viewer**、dm_control
    # 交互式 `viewer`、LEGO `viewer`、MJWarp `viewer` extra）；各自独立硬件/工具查看器
    # 已由 entities/robot-viewer.md、aholo-viewer.md、cn-os-xense-mcap-viewer.md 等承载，
    # 裸 viewer 非单一机器人概念/机制。
    "viewer",
    # build / catkin / makefile：通用构建目录、构建系统与脚本文件名 token（`docker build`、
    # `catkin_make`、`Makefile`）；与 uv / conda / make 同类工程基础设施停用词，非机器人概念。
    "build",
    "catkin",
    "makefile",
    # controller：多义代码类名与表格角色标签（如 ODrive/固件模块角色表、ROS `quadruped_controller_node`）；
    # 控制架构与算法本体已由 methods/robot-control-architecture.md、concepts/whole-body-control.md
    # 与 concepts/neural-feedback-controller.md 等承载，与 agent / planner 同类不单建概念页。
    "controller",
    # gplv3 / noassertion：SPDX 开源许可证标识与 GitHub API 许可证字段占位值（与 license /
    # bsd-3-clause 同类法务元数据 token，非机器人概念/方法/形式化）。
    "gplv3",
    "noassertion",
    # opencv-python / roscpp：Python PyPI 依赖包名与 ROS 1 C++ 客户端库依赖名（与 numpy /
    # flash-attn 同类复现环境依赖包 token，非独立可成页机制）。
    "opencv-python",
    "roscpp",
    # 通用 Python/C++ 生态库、环境工具与算力硬件标签（与 numpy / gpu / uv / conda 同类）：
    "scipy",
    "matplotlib",
    "pandas",
    "pygame",
    "pybind11",
    "pytest",
    "roslaunch",
    "dockerfile",
    "cpu",
    # 许可证与文档/代码结构元数据 token（与 license / bsd-3-clause / md 同类）：
    "bsd",
    "readme",
    "source",
    # 通用测试/命令/表格/数学字段 token（与 eval / train / data / qpos / alpha 同类）：
    "test",
    "finish",
    "sample",
    "query",
    "launch",
    "tools",
    "service",
    "xyzw",
    "dt",
    "floor",
    "fps",
    "delta",
}

# 高频术语但「已在 entities/ 或非同名 stem 的 methods 页有恰当归属」，
# 不应再按裸 token 误报为「缺独立 concepts/methods 页」。映射到既有页：
#   amp        → methods/amp-reward.md + overview/humanoid-amp-motion-prior-survey.md
#   armature   → concepts/armature-modeling.md（电枢惯量建模，概念页）
#   damping    → concepts/impedance-control.md（质量-弹簧-阻尼里阻尼矩阵 B_d 的物理
#                含义与临界阻尼取法）+ queries/legged-humanoid-rl-pd-gain-setting.md
#                （legged_gym / Isaac Lab 的 `stiffness`/`damping` 怎么设）+
#                methods/joint-actuator-parameter-identification.md（辨识值写回
#                MuJoCo `armature`/`damping`/`frictionloss` 三件套）：与 armature 同为
#                MuJoCo/Isaac Lab 关节属性 token，本库一律在阻抗/PD 增益/辨识页按
#                参数维度记述，不单建概念页
#   g1         → entities/unitree-g1.md（硬件，归 entities）
#   gmr        → methods/motion-retargeting-gmr.md（General Motion Retargeting，方法页）
#   heracles   → entities/paper-heracles-humanoid-diffusion.md（具体系统）
#   joint      → 三义各有归属，均非同名 stem：URDF/MuJoCo 的关节元素归
#                concepts/urdf-robot-description.md + concepts/armature-modeling.md
#                （`joint` 上的 armature/反射惯量）；WAM 分类学的 **Joint** 族
#                （联合预测未来与动作，对 **Cascaded**）归
#                concepts/world-action-models.md；论文消融条件名「joint」
#                （Green for Go）属单页实验设定。与 damping 同为 MuJoCo 关节属性
#                token，本库按参数/分类维度记述，不单建概念页
#   lcm        → concepts/lcm-basics.md（Lightweight Communications and Marshalling
#                的 canonical 概念页：UDP 组播 pub/sub、类型描述语言与多语言强类型
#                序列化，slug 与页面 stem 不同名）+ concepts/ipc-inter-process-communication.md
#                （IPC 谱系里的一档）+ comparisons/ros2-vs-lcm.md（与 ROS 2 的选型
#                对照）：与 ethercat / ros2 / urdf 同属「缩写 slug ≠ 页面 stem」，
#                不应按裸缩写误报为缺页
#   lerobot    → entities/lerobot.md（Hugging Face 具身智能全栈框架，库/工具）
#   lerobot-eval → entities/lerobot.md（该框架的评测 CLI 入口，与 `lerobot-train` /
#                `lerobot-isaac-import` 同属命令表）+ concepts/lerobot-envhub.md
#                （`lerobot-eval --env.hub_path=...` 是 EnvHub 闭环的调用形态，
#                该页 CLI 缩写速查与最小复现块逐条释义）：与 onpolicyrunner（类名）、
#                已作停用词的 `eval`（裸命令名）同类工具链 token，本体是已建页的
#                框架与环境分发机制，不单建概念页
#   mjlab      → entities/mjlab.md（库/工具）
#   mujoco     → entities/mujoco.md（仿真器/工具）
#   sonic      → entities/nvidia-sonic.md（SONIC 项目与论文实体）
#   locomotion → tasks/locomotion.md（+ humanoid-/hybrid-locomotion，任务域，归 tasks）
#   loco-manipulation → tasks/loco-manipulation.md（移动操作，任务域，归 tasks）
#   step       → entities/step2urdf.md（CAD 交换格式，已在 concepts/text-to-cad.md 引介）
#   twist2     → entities/paper-twist2.md（具体系统/论文，归 entities）
#   ethercat   → concepts/ethercat-protocol.md（实时总线概念，slug 与页面 stem 不同名）
#   urdf       → concepts/urdf-robot-description.md（统一机器人描述格式，slug 与
#                页面 stem 不同名；该页已含定义/缩写速查/n_q vs n_v 等完整内容）
#   mit        → schema/institutions.json 机构（麻省理工），归属机构注册表，不建概念页
#   vlm        → comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md（VLM/VLN/VLA/
#                VLX/WM 五类的 canonical 定义与 I/O 边界，唯一 VLM 家族来源
#                sources/blogs/wechat_shenlan_five_embodied_model_taxonomy.md 即
#                入库于此）+ concepts/vision-language-feature-fusion.md（跨模态
#                融合机制）+ methods/vla.md（按「底座」维度记述）+
#                overview/hub-embodied-foundation-model.md（选型闭环枢纽）：
#                模型家族标签而非独立可成页机制，另建 concepts/vlm.md 只会与
#                分类学对比页重复同一来源
#   qwen3-vl   → methods/vla.md（VLA 底座列表）+ methods/star-vla.md +
#                concepts/foundation-policy.md：外部通用 VLM 产品型号，与
#                DINOv2 / SigLIP / Wan2.2 / Qwen2.5-VL 同类，本库一律在
#                方法/概念页按「底座」维度记述，不单建概念页
#   qpos       → formalizations/articulated-body-algorithms.md（$q \in R^{n_q}$
#                广义坐标定义）+ formalizations/motion-retargeting-objective.md
#                （重定向目标里的机器人广义坐标 $\mathbf{q}^r_t$）+
#                concepts/urdf-robot-description.md（$n_q$ vs $n_v$ 维数差）+
#                concepts/floating-base-dynamics.md（浮动基广义位置/速度）：
#                MuJoCo 状态数组的字段名，本体是已建页的广义坐标 $q$，与
#                armature/damping 同为 MuJoCo 属性 token，本库按参数/形式化维度
#                记述，不单建概念页
#   rl         → methods/reinforcement-learning.md（canonical 定义页，缩写 slug
#                与页面 stem 不同名）+ methods/safe-rl.md / model-based-rl.md /
#                value-based-reinforcement-learning.md /
#                hierarchical-reinforcement-learning.md（子族）+
#                comparisons/rl-vs-il.md / mpc-vs-rl.md / wbc-vs-rl.md（选型对照）：
#                与 wbc / wam / urdf 同属「缩写 slug ≠ 页面 stem」，不应按裸缩写
#                误报为缺页
#   reset      → entities/gymnasium.md（`reset` / `step` 标准方法集合、四入口节点图、
#                「先 step 再 reset 会被 OrderEnforcing 拦下」误区条）+
#                entities/xpolicylab.md（策略侧 `reset` 清 episode 状态）：
#                环境/策略 API 的方法名（episode 复位），与 stop（运行时命令名）
#                同类 token，语义已在 API 表逐条释义，不单建概念页
#   rgb-d      → concepts/embodied-perception-six-spatial-representations.md
#                （缩写速查 + 「深度」层的 RGB-D SLAM / 尺度对齐口径）+
#                formalizations/3d-coordinate-transforms-vision-robotics.md
#                （深度获取路径表：结构光 / ToF 直接测距，及反投影链路）+
#                concepts/2d-to-3d-semantic-lifting-gap.md（RGB-D 补尺度路线）：
#                传感模态标签而非独立可成页机制，与 vlm 同类，另建概念页只会与
#                上述表征/几何页重复同一来源
#   ros2       → concepts/ros2-basics.md（canonical 定义页：节点/话题/服务/DDS 分层，
#                slug 与页面 stem 不同名）+ concepts/rmw-interface.md（中间件抽象层）
#                + concepts/dds-communication.md + comparisons/ros2-vs-lcm.md
#                （选型对照）+ entities/navigation2.md / unitree-ros2.md（发行版与
#                厂商包）：与 wbc / urdf / rl 同属「slug ≠ 页面 stem」，不应按裸名
#                误报为缺页
#   ros        → concepts/ros2-basics.md（同一 canonical 定义页；命中处均为泛指
#                「ROS 生态 / ROS 臂 / ROS 桥 / ROS 话题」的裸名写法，如 AirSim 的
#                ROS 封装、XTDrone 的 ROS 接口、Inspect Robots 的 `agent` 换 ROS 臂）
#                + comparisons/ros2-vs-lcm.md（选型对照）+ concepts/rmw-interface.md：
#                与 ros2 同属「缩写 slug ≠ 页面 stem」的同一概念，另建 concepts/ros.md
#                只会与 ros2-basics 重复同一来源
#   action     → formalizations/mdp.md（动作空间 $A$ 的 canonical 定义）+
#                methods/action-chunking.md（多步动作序列输出）+
#                concepts/world-action-models.md（动作后果预测）+
#                methods/uhas-unified-hand-action-space.md（统一手部动作空间）：
#                命中处全是数据字段名 / API 键名（RobotWin JSONL 的 `action` 帧类型、
#                UMI 导出的 20 维 `action`、ROS pick/place **action** 接口、演示数据
#                格式清单里的 `action` 列），与 qpos / reset / step 同为 token 而非
#                机制，本库按形式化/方法维度记述，不单建概念页
#   sim-to-real → concepts/sim2real.md（canonical 定义页，全称写法与页面 stem
#                `sim2real` 不同名）+ concepts/physics-fidelity-sim2real-gap.md
#                （保真度缺口）+ concepts/processor-in-the-loop-sim2real.md
#                （PIL 环）+ overview/paper-notebook-category-10-sim-to-real.md
#                （论文笔记分类）：与 ethercat / urdf / wbc 同属「slug ≠ 页面
#                stem」，同一概念的连字符全称写法，不应按裸名误报为缺页
#   zero-shot  → concepts/sim2real.md（zero-shot transfer 是该页主线口径，
#                全页 27 处）+ overview/hub-cross-embodiment.md（跨具身零样本
#                迁移枢纽）+ concepts/embodied-fm-latency-generalization-tradeoff.md
#                （泛化侧取舍）：迁移/评测的 **条件状语**（zero-shot 迁移、
#                zero-shot 泛化、0% 任务数据），与 rgb-d / vlm 同为描述性标签
#                而非独立可成页机制，另建概念页只会与 sim2real 重复同一来源
#   base       → 三义各有归属：URDF/MuJoCo 的基座连杆（TITA `base` 接触即
#                terminate、相机到 `base`/`head` 的 TF）归
#                concepts/urdf-robot-description.md + concepts/floating-base-dynamics.md
#                （固定基座 vs 浮动基座、\(q_b\) 位姿）；权重档名（EgoSteer
#                「自有数据微调用 **Base**」）属外部模型型号；消融/基线条件名
#                （HumanoidArena 的 **Base** 任务档、AMP survey 的 **Base** = 仅
#                Stage 1）属单页实验设定。与 joint 同为多义 token，本库按本体/
#                实验维度记述，不单建概念页
#   cartpole-v1 → concepts/cartpole.md（canonical 概念页，注册名写法与页面 stem
#                不同名）+ entities/gymnasium.md（注册表入口）：Gymnasium 的环境
#                注册 id，与 sim-to-real / urdf 同属「id 写法 ≠ 页面 stem」，
#                不应按裸 id 误报为缺页
#   isaac-cartpole-v0 → concepts/cartpole.md（同一 cart-pole 概念的 GPU 并行版，
#                该页「从 CPU 玩具跨到 GPU 训练栈」一节逐条记述）+
#                entities/isaac-lab-default-environments.md（默认环境清单）：
#                与 cartpole-v1 同为环境注册 id，不单建概念页
#   libero     → entities/libero-benchmark.md（130 个机械臂任务的终身学习/迁移
#                基准，slug 与页面 stem 不同名）：基准数据集归 entities，
#                与 lerobot / mjlab 同类，不应按裸名误报为缺 concepts 页
#   libero-plus → entities/libero-benchmark.md「扰动增强变体：LIBERO-Plus」专节
#                （相机/布局/语言/噪声/纹理扰动条件、分项读法与跨页数字不可横比
#                的口径，并交叉链接 LAWA / StellaVLA / GaussianDream++ / Kairos /
#                Rift / Flex-π / SLIM-0.5B 各自报告值）：它是同一批 LIBERO 任务的
#                扰动条件而非新机制，与 libero 同归该基准实体页，不单建概念页
#   onpolicyrunner → concepts/rl-runner.md（Runner 层的 canonical 概念页，
#                「rsl_rl 叫 `OnPolicyRunner`」即该页对号入座的锚点）+
#                entities/rsl-rl.md（该类的实现库）：具体实现的类名，本体是已建
#                页的 on-policy Runner 抽象，与 qpos / reset 同为代码 token 而非
#                机制，不单建概念页
MISSING_CONCEPT_COVERED_ELSEWHERE: set[str] = {
    # 已建实体/已定义缩写，避免为相同资料再造 concepts 页：
    # AMASS → entities/amass.md；OSQP → entities/osqp.md；
    # ZeroMQ → concepts/zeromq-messaging.md + entities/zeromq.md；
    # DYNAMIXEL → entities/dynamixel-sdk.md + painode-149-dynamixel.md；
    # IsaacGym → entities/isaac-gym.md；LSTM → concepts/recurrent-neural-network.md；
    # qpOASES → formalizations/quadratic-programming.md 的 active-set 求解器；
    # RoboCasa365 → entities/paper-notebook-robocasa365-a-large-scale-simulation-framework-f.md。
    "amass",
    "osqp",
    "zeromq",
    "dynamixel",
    "isaacgym",
    "lstm",
    "qpoases",
    "robocasa365",
    # SMPL-H 是人体模型族的命名变体，AMASS / HumanML3D 数据管线已解释其使用，
    # 共同参数化表征归 concepts/smpl-x.md；不是新的通用机制。
    "smpl-h",
    # FoundationPose 是 6-DoF 位姿系统名，在 entities/paper-egoxperience.md 等
    # 实现链中作为跟踪器出现；与 VGG-T / SmolVLA 同类具体模型，不建同名概念页。
    "foundationpose",
    # DROID 的真实操作数据、标准化硬件和采集协议由 arXiv:2403.12945 实体页覆盖，
    # 策略训练入口见 entities/droid-policy-learning.md。
    "droid",
    # Fast-WAM 是具体的世界动作模型，详见 entities/paper-fast-wam.md。
    "fast-wam",
    # RTC：Real-Time Chunking，已由 methods/action-chunking.md 的 RTC 谱系专段
    # 和 entities/paper-real-time-chunking.md / paper-training-time-real-time-chunking.md 覆盖。
    "rtc",
    "act",  # 已由 methods/action-chunking.md（机制）+ entities/paper-act.md（论文）覆盖，
    # 缩写 slug 与页面 stem 不同名；与 wbc / rl / wam 同类
    "action",
    # actions：三义各有归属——ROS 2 的长时 **Actions** 通信原语已由 concepts/ros2-basics.md
    # 释义，Isaac Lab 的 `Actions` manager 由 entities/nvidia-getting-started-isaac-lab.md
    # 承载；余下的 `actions` 是代码 token（HDF5 数组键、ONNX 输出名、数据集标注字段），
    # 与单数 action / qpos 同类，不单建概念页。
    "actions",
    # dit：Diffusion Transformer 的缩写，机制已由 concepts/diffusion-transformer.md
    # 定义（扩散骨干把 U-Net 换成 Transformer），各页正文里的 **DiT** 均为「某动作头/
    # 视频骨干用 DiT」的指称。缩写 slug 与页面 stem 不同名，与 act / wbc / urdf 同类。
    "dit",
    # ood：Out-of-Distribution 的缩写，机制与「OOD 相对谁」的三义辨析已由
    # concepts/out-of-distribution-generalization.md 定义（评测档位 / 部署监控 /
    # 数据配方目标）。缩写 slug 与页面 stem 不同名，与 act / dit / urdf 同类。
    "ood",
    # training-free：形容词性的**方法属性标签**而非单一机制——站内命中横跨扩散采样
    # 重表述（infinite-diffusion terrain）、CLIP 先验零样本导航（RPV-SemNav）、
    # prompt 式运动生成（motion-as-prompt）等互不相干的路线，唯一共同点是「不更新
    # 权重」。各自机制已在对应实体/方法页释义，合成一页只会得到一个定义式条目。
    # 与 base（基座/权重档名/消融条件三义）同类「属性标签而非可成页机制」。
    "training-free",
    "base",  # 基座连杆 / 权重档名 / 消融条件名三义，已由 URDF + 浮动基座等页覆盖
    # benchmark：命中处均为 paper-* 实体「核心信息」表的 **Benchmark** 行标签（评测
    # 套件名 + 任务数）、Isaac Lab 任务用途标签 `Benchmark` 与 tags 值 `benchmark`；
    # 评测基准作为知识实体已由 overview/hub-embodied-eval-benchmark.md（选型闭环枢纽）
    # + queries/embodied-eval-benchmark-selection-loop.md + concepts/sim-vs-real-eval-gap.md
    # 承载，各具体基准归 entities。与 libero / eval 同类，不单建概念页。
    "benchmark",
    "amp",
    "armature",
    "cartpole-v1",  # Gymnasium 环境注册 id，已由 concepts/cartpole.md 覆盖
    # cfg：Classifier-Free Guidance 的缩写，机制（有/无条件双预测的线性外推公式、
    # 「系数不是画质单调旋钮」误区条）已由 concepts/diffusion-model.md 定义，条件流匹配
    # 侧对照在 concepts/flow-matching-embodied-policy.md。各页命中处均为「采样用 **CFG**」
    # 式的指称。缩写 slug 与页面 stem 不同名，与 dit / ood 同类。
    "cfg",
    # computeGeneralizedGravity：Pinocchio 的重力项专用 API 名，本体是已建页的
    # 重力项 $g(q)$——机制与「不要展开拉格朗日、用 $\mathrm{RNEA}(q,0,0)$」的算法
    # 口径已由 concepts/gravity-compensation.md 定义，库入口与 `computeStaticTorque`
    # 的取舍由 entities/pinocchio.md + queries/pinocchio-quick-start.md 逐条释义，
    # 辨识回写语境见 methods/joint-actuator-parameter-identification.md。与
    # onpolicyrunner（rsl_rl 的 Runner 类名）同类「具体实现的函数/类名」token，
    # 不单建概念页。
    "computegeneralizedgravity",
    # actor：Actor–Critic 的策略网络半边，与 critic 同理不单独成页——机制已由
    # methods/reinforcement-learning.md 的「Actor-Critic」专节定义，非对称 Actor
    # 归 concepts/privileged-training.md、想象轨迹里的 Actor 归
    # concepts/latent-imagination.md；paper-stay-seated / paper-damp-* 命中处是
    # Actor 观测/网络结构表行标签，methods/aspire.md 的 **Actor** 则是 coding agent
    # 角色名，属另一义。与 critic 同类「已有归属、slug 与页面 stem 不同名」。
    "actor",
    # critic：Actor–Critic 的价值网络半边，不单独成页——机制已由
    # methods/reinforcement-learning.md 的「Actor-Critic」专节（策略网络 + 价值网络
    # 信息流）定义，非对称变体归 concepts/privileged-training.md 的「Asymmetric
    # Actor-Critic」节，价值/优势估计的形式化归 formalizations/bellman-equation.md
    # 与 gae.md；entities/litereality-agent.md 的 `critic` 则是 agent 自查循环里的
    # 工具名，属另一义。与 rl / wbc 同类「已有归属、slug 与页面 stem 不同名」。
    "critic",
    # cross-attention：机制已由 formalizations/cross-modal-attention.md 的「互注意力
    # (Cross-Attention)」专节（Q 与 K/V 来自不同模态的公式）+ concepts/multi-head-attention.md
    # （自/交叉注意力的多头形式）定义；各页命中处均为「动作 token 经 **cross-attention**
    # 读视觉/语言特征」式的结构指称。与 dit / flow-matching 同类「slug 与页面 stem 不同名」。
    "cross-attention",
    # cuda：canonical 节点已是 entities/nvidia-cuda.md（NVIDIA 并行计算平台），各页命中处
    # 均为「**CUDA** 加速 / CUDA 版本依赖」式的运行环境指称（cuVSLAM、cuRobo、TensorRT、
    # Genesis）。与 onnx / mcap 同类「已由实体页覆盖、但检查只认 concepts/methods/formalizations」。
    "cuda",
    # curobo：canonical 节点已是 entities/curobo.md（NVIDIA GPU 并行运动生成库）与
    # entities/paper-curobov2-fast.md，各页命中处均为「**cuRobo** 做碰撞距离 / IK / 轨迹
    # 优化」式的工具指称；与 mujoco / lerobot 同类「工具库归 entities」。
    "curobo",
    "damping",  # MuJoCo/Isaac Lab 关节属性，已由阻抗控制 + PD 增益 / 参数辨识页覆盖
    # depth：命中处是观测/输出字段名（Isaac Lab `presets=depth`、VGG-T³ / LingBot-Depth
    # 的 `depth` 输出键、Cosmos-Transfer 的 **Depth** 控制条件行、VisualMimic 学生策略的
    # 观测模态）与 autoresearch 的 `DEPTH` 网络层数超参，互不相干。深度作为感知层级已由
    # concepts/embodied-perception-six-spatial-representations.md（第 2 层「深度」专节：
    # 相对 vs 度量、传感形态）承载，单目估计路线归 entities/paper-monocular-depth-estimation-survey.md。
    # 与 rgb-d 同类「传感模态标签」，不单建概念页。
    "depth",
    # dinov2：具体的自监督视觉骨干模型，canonical 节点是 entities/paper-dinov2.md
    # （arXiv:2304.07193 / Meta），选型语境已由 concepts/visual-representation-for-policy.md
    # 的「冻结通用骨干」一支（R3M / VC-1 / DINOv2 并列）承载；各页正文里的 **DINOv2**
    # 均为「某方法用它当骨干」的指称（NBS 用 ViT-L 初始化、OpenVLA 几何塔等），
    # 不是另一个待建的机制页。与 lerobot / mujoco / libero 同类「已由实体页覆盖、
    # slug 与页面 stem 不同名」。
    "dinov2",
    # dinov3：外部视觉自监督骨干型号（命中处均为「冻结 **DINOv3** 特征空间」式的
    # 骨干指称），已由 entities/paper-rcl-2508-10104-dinov3.md 覆盖，与 dinov2 同类
    "dinov3",
    # demo：命中处是 paper-*/工具实体「资源」表的 **Demo** 入口行（脚本名 / 在线演示
    # 链接）与消融条件名；与 code 同为仓库/项目入口指针。示教数据这一概念义已由
    # queries/demo-data-collection-guide.md 覆盖，不建 concepts/demo.md
    "demo",
    # onnx：canonical 节点已是 entities/onnx.md（LF AI & Data 的开放模型交换标准，
    # 逐条释义计算图 IR / operators / `.onnx` 格式），执行引擎侧由 entities/onnxruntime.md
    # 承载，选型取舍由 comparisons/onnxruntime-vs-mnn-vs-tensorrt.md 定调（该页开篇即
    # 点明「ONNX 是格式规范，其余是执行引擎」）。各页正文里的 **ONNX** 均为部署路径
    # 指称（「checkpoint → ONNX → TensorRT」「50 Hz ONNX C++ 推理」「export_onnx=True」），
    # 即 Sim2Real 部署层的格式契约，不是另一个待建的机制页。与 dinov2 / lerobot /
    # mujoco / libero 同类「已由实体页覆盖、但检查只认 concepts/methods/formalizations」。
    "onnx",
    # tensorrt：canonical 节点已是 entities/tensorrt.md（NVIDIA 推理优化 SDK），选型取舍由
    # comparisons/onnxruntime-vs-mnn-vs-tensorrt.md 定调；各页正文里的 **TensorRT** 均为
    # 部署路径指称（「checkpoint → ONNX → TensorRT」「Jetson 上 TensorRT 加速」），与 onnx
    # 同类「已由实体页覆盖、但检查只认 concepts/methods/formalizations」。
    "tensorrt",
    "ethercat",  # 已由 concepts/ethercat-protocol.md 覆盖（slug 与页面 stem 不同名）
    # flow-matching：命中处均为「**flow-matching** 动作头 / 快规划器 / 监督」式的动作
    # 生成头指称，机制已由 concepts/flow-matching-embodied-policy.md（速度场 + ODE
    # 采样、与扩散策略的取舍）定义；页面 stem 带 -embodied-policy 后缀，与 dit / moe 同类
    # 「已有归属、slug 与页面 stem 不同名」。
    "flow-matching",
    "g1",
    "gmr",
    "heracles",
    # hil：同名异义缩写，两义均已有 canonical 页——Hardware-in-the-Loop 由
    # concepts/hardware-in-the-loop.md 定义（与 concepts/software-in-the-loop.md 成对），
    # Hybrid Imitation Learning 由 methods/hil-hybrid-imitation-learning.md 承载；
    # 两页已互链消歧。与 pace 同类「同名异义、各有归属」，不再单建 hil 页。
    "hil",
    # idm：Inverse Dynamics Model 的缩写，已由 concepts/inverse-dynamics-model.md 定义
    # （「当前 + 未来观测 → 动作」的级联 WAM 动作解码接口）。缩写 slug 与页面 stem
    # 不同名，与 dit / ood / wam 同类。
    "idm",
    "isaac-cartpole-v0",  # Isaac Lab 环境注册 id，已由 concepts/cartpole.md 覆盖
    "joint",  # 关节属性 / WAM Joint 族 / 消融条件名三义，已由 URDF + WAM 等页覆盖
    "lcm",  # 已由 concepts/lcm-basics.md 覆盖（缩写 slug 与页面 stem 不同名）
    "lerobot",  # 已由 entities/lerobot.md 覆盖（框架/工具，与 mjlab / mujoco 同类）
    # LeRobot 的评测 CLI 入口，已由 entities/lerobot.md + concepts/lerobot-envhub.md 覆盖
    "lerobot-eval",
    # lerobot-train：与 `lerobot-eval` 成对的同一 CLI 命令表条目（SFT / 后训练入口），
    # 已由 entities/lerobot.md 的命令表覆盖；各页命中处均为「数据导出后可进
    # `lerobot-train`」式的入口指称（HandUMI 的 LeRobot 兼容导出、ROS2SmolVLA 的
    # Docker 录制-训练链、DM05-Lerobot 基座、Perceptron Isaac 的复现路径）。与
    # lerobot-eval 同类工具链 token，本体是已建页的框架，不单建概念页。
    "lerobot-train",
    # lerobot-record：与 lerobot-train / lerobot-eval 成对的同一 CLI 命令表条目（录示范 +
    # 加载策略真机回放），已由 entities/lerobot.md 的命令表与流程图覆盖，数据落盘格式归
    # concepts/lerobot-dataset-v3.md。工具链 token，不单建概念页。
    "lerobot-record",
    # lerobot-rollout：LeRobot 0.7.0 起的真机策略部署 CLI（取代 `lerobot-record --policy.path`，
    # 支持 base / sentry / dagger 等策略与 sync / rtc / remote 推理后端），已由 entities/lerobot.md
    # 的命令表与流程图覆盖；与 lerobot-record / lerobot-train 同类工具链 token，不单建概念页。
    "lerobot-rollout",
    "libero",  # 已由 entities/libero-benchmark.md 覆盖（基准，slug 与页面 stem 不同名）
    "libero-plus",  # LIBERO 的扰动增强套件，已由 entities/libero-benchmark.md 专节覆盖
    # mcap：canonical 节点已是 entities/mcap-log-format.md（日志容器格式），与 HDF5 /
    # LeRobot 的取舍由 comparisons/hdf5-mcap-lerobot-data-formats.md 定调；与 onnx /
    # lerobot 同类「已由实体页覆盖、但检查只认 concepts/methods/formalizations」。
    "mcap",
    # manipulation：任务大类，canonical 节点是 tasks/manipulation.md（检查只认
    # concepts/methods/formalizations）；命中处多为论文分类目录（paper-notebook-category-06-
    # manipulation、painode-* 的「**Manipulation**」分组标签）与基准任务类别名，
    # 子主题另有 concepts/contact-rich-manipulation.md 等页，不另建同名概念页。
    "manipulation",
    "mit",  # 机构（schema/institutions.json），非概念，不应建 concepts/methods 页
    "mjlab",
    # model：库内 6 处引用全是代码 token，不是待建的机制页——Newton 的
    # `Model` / `State` / `Solver` 抽象（entities/newton-physics.md、
    # entities/paper-kamino.md）、后端选择端口名 `model`
    # （concepts/behavior-tree-vla-orchestration.md）、配置字段名
    # （entities/rsi-harness.md）、`Model` = `Policy` + `Embodiment` 的组合式
    # （entities/inspect-robots.md）。作为知识实体的「模型」已按语境分归
    # methods/model-based-rl.md、methods/generative-world-models.md、
    # concepts/world-action-models.md、concepts/foundation-policy.md；裸 token
    # 与 state / qpos / reset 同类，不单建概念页
    "model",
    # mpc：模型预测控制的缩写写法，canonical 定义页是 methods/model-predictive-control.md
    # （滚动时域求解 OCP 的机制），子族与集成口径分归
    # methods/nonlinear-model-predictive-control.md、methods/centroidal-nmpc-wbc-stack.md、
    # concepts/mpc-wbc-integration.md、concepts/srbd-convex-mpc-wbc.md，选型对照归
    # comparisons/mpc-vs-rl.md；各页命中处均为「**MPC** 在简化模型上求反力剖面」
    # 「**MPC** 生成到 reset posture 的轨迹」式的指称。与 rl / wbc / urdf 同属
    # 「缩写 slug ≠ 页面 stem」，不应按裸缩写误报为缺页。
    "moe",  # 已由 concepts/mixture-of-experts.md 覆盖（缩写 slug 与页面 stem 不同名）
    "mpc",
    "mujoco",
    # isaaclab / genesis：仿真器名（`isaaclab` 包名 / 环境变量取值 / extra 依赖名、
    # **Genesis** 仿真平台），canonical 节点已是 entities/isaac-lab.md 与
    # entities/genesis-sim.md；与 mujoco / mjlab / newton 同类「仿真器归 entities」。
    "isaaclab",
    "genesis",
    # newton：canonical 节点已是 entities/newton-physics.md（Linux Foundation 托管、基于
    # NVIDIA Warp 的 GPU 物理引擎），各页命中处均为「**Newton** 物理后端」式的仿真器指称；与 mujoco /
    # mjlab 同类「仿真器归 entities」。牛顿法一义已由 methods 下的
    # newtons-method.md / gauss-newton.md 覆盖。
    "newton",
    # openpi：Physical Intelligence 的官方源码仓名，π₀ / π₀.₅ 的代码入口；已由
    # entities/paper-pi0.md（frontmatter code 指向 Physical-Intelligence/openpi）承载，
    # 各页命中处均为「官方开源入口是 **openpi**」「`openpi` README / 示例」式的仓库指称，
    # 与 lerobot 同类「工具库归 entities」。
    "openpi",
    "onpolicyrunner",  # rsl_rl 的 Runner 类名，已由 concepts/rl-runner.md 覆盖
    # pace：同名异义——四足 pace 步态（concepts/gait-generation.md 步态表行）与多篇
    # 互不相干的 PACE 论文缩写（ETH 足式 sim2real 系统辨识、精细插入、示范条件长程
    # 操作的进度对齐上下文、Extreme-RGMT 的 acquisition/consolidation 训练环），
    # 各有 entities/paper-pace-*.md 承载；不是单一可成页概念，不建 concepts/pace.md。
    "pace",
    # atlas：大小写归并后混合了 Boston Dynamics 人形机器人、World Labs 世界模型、
    # ATLAS Agentic Harness 和 Human-Level Actuation 的 DoF Atlas（人体自由度图谱）。
    # 各义分别由 entities/boston-dynamics.md、atlas-world-model.md、
    # atlas-agentic-harness.md、paper-notebook-human-level-actuation-for-humanoids.md
    # 承载；不是单一缺页概念，与 pace 同类同名异义，不再建议 concepts/atlas.md。
    "atlas",
    # policy：命中处全是代码 token 与网络分支标签，不是待建的机制页——Inspect
    # Robots 的 `Model` = `Policy` + `Embodiment` 概念映射表、Isaac Lab 的观测组键
    # `observations.policy`（LW-BenchHub 改组成 `policy` + `camera_obs`）、ORCS 保持
    # SONIC 契约的 `policy` / `tokenizer` 通道、RIO 的异步推理 **Policy** 包装节点、
    # Cosmos-3 的闭环 WM 模式名 `policy`、AMP 架构表里与 **Discriminator** 并列的
    # **Policy** 网络行。策略作为知识实体已按语境分归 formalizations/mdp.md（策略
    # $\pi$ 的 canonical 定义）、methods/policy-optimization.md、
    # concepts/foundation-policy.md 与 concepts/humanoid-policy-network-architecture.md；
    # 裸 token 与 model / state / reset 同类，不单建概念页。
    "policy",
    "qpos",  # MuJoCo 状态数组字段名，已由广义坐标 $q$ 的形式化/概念页覆盖
    "qwen3-vl",  # 外部 VLM 底座型号，已在 methods/vla.md 等按「底座」维度记述
    # env：命中处均为代码中的环境对象变量 `env`（Gymnasium 接口封装、YAML 配置键、
    # 下游包传入的具体环境），与 reset 同属环境 API token，已由 entities/gymnasium.md 释义。
    "env",
    "reset",  # 环境/策略 API 方法名（episode 复位），已由 entities/gymnasium.md 释义
    "rgb-d",  # 传感模态标签，已由六种空间表征 / 三维坐标变换等页覆盖
    "rl",  # 已由 methods/reinforcement-learning.md 覆盖（缩写 slug 与页面 stem 不同名）
    "sft",  # 已由 concepts/supervised-fine-tuning.md 覆盖（缩写 slug 与页面 stem 不同名）
    # runtime：命中处全是架构分层表的**行标签**（「**Runtime** | FlexComm + 监控」、
    # lerobot-humanoid 的 Runtime 仓库行、Unreal MCP 的 Runtime 模块类型、LIFT 的推理期
    # 行），各自指代该系统的运行时层，互不相干；推理运行时本体已由 entities/onnxruntime.md
    # 等实体页覆盖。与 demo / score 同类「表格字段标签而非可成页机制」。
    "runtime",
    "sim-to-real",  # 已由 concepts/sim2real.md 覆盖（全称写法与页面 stem 不同名）
    "sim2sim",  # 迁移前的跨仿真器验证环节，已由 concepts/sim2real.md 缩写速查与 SOP 覆盖
    "ros",  # 裸名写法，已由 concepts/ros2-basics.md 覆盖（与 ros2 同一 canonical 页）
    "ros2",  # 已由 concepts/ros2-basics.md 覆盖（slug 与页面 stem 不同名）
    # smolvla：轻量 flow-matching VLA 的模型名，命中处均为模型/策略名引用（LeRobot
    # 策略类型、ROS2SmolVLA、ONNX 导出等）；本体已由 entities/paper-smolvla.md 承载，
    # 所属方法族归 methods/vla.md，与 vggt 同类模型名，不建 concepts/smolvla.md。
    "smolvla",
    # nvidia：机构名（论文作者单位 **NVIDIA**、`nvidia` 驱动/容器 runtime 名），
    # 由 entities/nvidia-*.md（Isaac Lab、Jetson、CUDA、GEAR Lab 等）分项承载，
    # 机构不是概念/方法，不建 concepts/nvidia.md。
    "nvidia",
    # google：机构与 GitHub 组织名（`google` 仓库所有者，由 entities/google-*.md 等
    # 工具实体页分项承载），机构不是概念/方法，不建 concepts/google.md。
    "google",
    # sharpa：公司名（灵巧手厂商 Sharpa，论文作者单位与 **Sharpa** 手 / hot3d `sharpa` 本体键），
    # canonical 节点已是 entities/sharpa-robotics.md 与 sharpa-w02-hand.md；与 nvidia 同类
    # 「机构/产品归 entities」，不建 concepts/sharpa.md。
    "sharpa",
    "sonic",
    # transformers：Hugging Face Transformers 库名（`transformers` 包依赖、Jetson / Cosmos
    # 部署表格的 **Transformers** 推理路径），是 Python 依赖而非概念；Transformer 架构本体
    # 已由 concepts/transformer.md 覆盖（复数库名 slug 与页面 stem 不同名）。
    "transformers",
    # state：三义各有归属——决策过程里的状态量已由 formalizations/mdp.md /
    # pomdp.md 定义（「**State** 是物理/机器人意义上的完整瞬时描述」即该形式化的
    # 复述），可观状态的估计归 concepts/state-estimation.md，仿真真值与观测之分归
    # concepts/humanoid-policy-observation-inputs.md；余下的 `State` 是代码 token
    # （Newton 的 `Model` / `State` / `Control` 抽象、观测字典键 `state`），与 qpos /
    # reset 同类，不单建概念页
    "state",
    # score：多义的评分字段名——LLM 判别器输出头（Laya / Valen 的 `choice` / `score` /
    # `noul` 决策模式）、视频推理评测里与 `judge` 并列的续写分、竞技平台榜单聚合分、
    # 自博弈足球的稀疏比分奖励。各义在对应实体页已释义，互不相干；与 state / step
    # 同类「代码/字段 token 而非可成页机制」，不建 concepts/score.md。
    "score",
    # student：Teacher–Student 蒸馏里「部署侧半边」的角色名，命中处清一色是
    # **Teacher** / **Student** 成对的两行训练表（DPL / SOLO 的特权重建蒸馏、
    # ArtManip 的潜表示蒸馏、HALOMI 的 DAgger、AME-2 的 action distill、
    # GentleHumanoid 的特权观测裁剪、HAML 的「真机走 Student」）。该机制已由
    # concepts/privileged-training.md（特权信息与非对称 Actor-Critic）+
    # methods/teacher-student-dagger-training.md（DAgger 蒸馏流程）+
    # methods/teacher-student-multi-skill-bfm.md（多技能蒸馏）覆盖；与配对出现的
    # **Teacher** 同为该机制的半边角色标签，非独立可成页概念，不建 concepts/student.md。
    "student",
    # teacher：与上面 student 成对的「特权训练侧半边」角色名，命中处同为
    # **Teacher** / **Student** 两行训练表；机制已由 concepts/privileged-training.md +
    # methods/teacher-student-dagger-training.md 覆盖，不建 concepts/teacher.md。
    "teacher",
    # vllm：LLM 推理服务引擎（PagedAttention / 连续批处理），命中处均为 VLM/VLA
    # 部署栈的 serving 后端引用；工具本体已由 entities/painode-103-vllm.md 承载，
    # 是部署基础设施而非机器人概念/方法，不建 concepts/vllm.md。
    "vllm",
    "wbc",  # 已由 concepts/whole-body-control.md 覆盖（slug 与页面 stem 不同名）
    "wam",  # 已由 concepts/world-action-models.md 覆盖（缩写 slug 与页面 stem 不同名）
    "zero-shot",  # 迁移/评测的条件状语，已由 concepts/sim2real.md 等页覆盖
    "locomotion",
    "loco-manipulation",
    "step",
    "twist2",
    "urdf",  # 已由 concepts/urdf-robot-description.md 覆盖（slug 与页面 stem 不同名）
    # vggt：Visual Geometry Grounded Transformer，命中处均为前馈 3D 重建骨干的模型名
    # 引用；本体已由 entities/paper-vggt-visual-geometry-grounded-transformer.md 承载，
    # 后续工作谱系由 overview/vggt-geometric-state-survey.md 汇总，不建 concepts/vggt.md。
    "vggt",
    "vlm",  # 模型家族标签，已由 comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md 定义
    # implicitfast：MuJoCo 的积分器枚举值（`<option integrator="implicitfast">`），
    # 积分器选型（Euler / implicit / implicitfast / RK4）与提速顺序已由 entities/mujoco.md
    # 「积分器」条目释义，与执行器 PD 的配合由 concepts/implicit-explicit-actuator-modeling.md
    # 承载；是仿真器配置值而非独立机制，不建 concepts/implicitfast.md。
    "implicitfast",
    # planner：主要命中是 Fei-Fei / World Labs 世界模型功能分类里的 **Planner** 类别
    # （输出动作的一类，与 Simulator 等并列），已由 concepts/functional-taxonomy-world-models.md
    # 定义；其余为各系统流水线的模块名（UniAD 的 Planner 头、FADA 的 Planner、Nav2 的
    # planner server），机制各归对应实体页，与 base / training-free 同类多义标签。
    "planner",
    # imu：Inertial Measurement Unit 的缩写，原理（加速度计 / 陀螺仪误差模型、预积分）与
    # 相机协同已由 concepts/imu-principles-algorithms-camera-sync.md 定义；各页正文里的
    # **IMU** / `imu` 均为「某本体带 IMU / MJCF 的 `imu` site」的传感配置指称。缩写 slug
    # 与页面 stem 不同名，与 urdf / wbc 同类。
    "imu",
    # solver：命中处多为 Newton 的 `Model` / `State` / `Solver` 引擎抽象（MuJoCo Warp /
    # Kamino 作为可插拔 `Solver`），已由 entities/newton-physics.md 释义；其余是 HydroGym
    # / Gödel Agent 的配置键 `solver`。与 implicitfast 同类「仿真器 / 框架配置名」，
    # 接触求解机制本体归 concepts/contact-dynamics.md，不建 concepts/solver.md。
    "solver",
    # navigation：ROS1 包名 `navigation` 与实体/总览表中的 **Navigation** 任务栏；
    # 导航任务与规划方法已由 tasks/vision-language-navigation.md、entities/navigation2.md
    # 与 methods/motion-planning.md 覆盖，与 locomotion / loco-manipulation 同类任务域标签。
    "navigation",
    # noul：与上面已豁免的 choice / score 并列的 typed-decision 二值输出模式
    # （entities/laya.md、laya-coreml.md、laya-mlx.md、karpo-decision.md、valen.md、
    # paper-intern-decision.md），语义已在各决策模型实体页逐条释义，不单建概念页。
    "noul",
    # pi05：π0.5 策略的配置与 CLI 标识符（`--policy=pi05` / LeRobot / kuavo_model / openpi），
    # 本体已由 entities/paper-pi05-open-world-vla.md 与 methods/pi0-policy.md 覆盖。
    "pi05",
    # qwen3-vl-4b / qwen3-vl-4b-instruct：已豁免骨干 qwen3-vl 的具体参数规模与指令微调
    # checkpoint 型号；外部通用 VLM 底座一律在 methods/vla.md / star-vla.md /
    # concepts/foundation-policy.md 按底座维度记述，不单建概念页。
    "qwen3-vl-4b",
    "qwen3-vl-4b-instruct",
    # bc：Behavior Cloning 缩写，canonical 方法页已是 methods/behavior-cloning.md
    # （与 rl / sft / wbc 同属「缩写 slug ≠ 页面 stem」）。
    "bc",
    # digit：同名异义且均已有归属——Agility Robotics 人形机器人 Digit 由
    # entities/painode-293-agilityroboticsdigit.md、entities/humanoid-robot.md 与
    # paper-digit-humanoid-locomotion-rl.md 承载；高分辨率视觉触觉传感器 DIGIT 由
    # concepts/tactile-sensing.md、concepts/visuo-tactile-fusion.md 与
    # entities/dataset-rct-robotic-contact-tactile.md 等页覆盖。与 atlas / pace 同类。
    "digit",
    # fastwam：Fast-WAM 模型及 LeRobot `policy.type=fastwam` 配置名，本体已由
    # entities/paper-fast-wam.md 承载，与 smolvla / pi05 同类模型名。
    "fastwam",
    # mcp：Model Context Protocol 的缩写，canonical 概念页已是
    # concepts/model-context-protocol.md（缩写 slug ≠ 页面 stem）；PHC 中的组合器
    # Multiplicative Compositional Policies（MCP）已在 entities/phc.md 释义。
    "mcp",
    # navila：Legged Robot VLA for Navigation 模型名，本体已由
    # entities/paper-notebook-navila-legged-robot-vision-language-action-model.md
    # 承载，与 smolvla / vggt 同类论文模型名。
    "navila",
    # pd：比例–微分（Proportional–Derivative）控制，原理与无积分抗饱和选型已由
    # methods/pid-control.md、concepts/impedance-control.md 与
    # queries/legged-humanoid-rl-pd-gain-setting.md 覆盖（另有少量课程分期缩写 PD
    # 在具体实体页内释义），不另建同名缩略页。
    "pd",
    # pytorch：深度学习框架与工具链实体，canonical 节点已是 entities/pytorch.md，
    # 与 lerobot / mujoco / transformers 同类「工具库归 entities」。
    "pytorch",
    # reward：强化学习奖励函数设计与塑形已由 concepts/reward-design.md、
    # concepts/humanoid-policy-reward-functions.md、concepts/progress-reward-modeling.md
    # 与 formalizations/mdp.md 覆盖，其余命中处多为代码键或 MDP 表行标签。
    "reward",
    # stiffness：与已豁免的 damping 对称的 MuJoCo/Isaac Lab 关节执行器刚度属性 token，
    # 物理含义、增益整定与辨识已由 concepts/impedance-control.md、
    # queries/legged-humanoid-rl-pd-gain-setting.md 与
    # methods/joint-actuator-parameter-identification.md 覆盖。
    "stiffness",
    # behavior-1k：家务长程仿真评测基准实体，canonical 节点已是 entities/behavior-1k.md
    # （另见 entities/paper-pi05-inference-settings-behavior-1k.md）。
    "behavior-1k",
    # starvla：StarVLA 统一具身 VLA 代码框架与方法系列，已由
    # methods/star-vla.md、entities/paper-starvla-framework.md 与
    # entities/paper-starvla-alpha.md 覆盖。
    "starvla",
    # h1：Unitree H1 全尺寸人形机器人型号与多形态仿真配置名（humanoid-bench 的 `h1` /
    # `h1hand`、paper-core / paper-immersive-social-vr-llm-humanoids / unitree-unistore），
    # 与已豁免的 g1 对称；硬件白皮书索引见 entities/paper-notebook-unitree-h1-whitepaper.md。
    "h1",
    # sr：Success Rate（任务成功率）评测指标缩写，语义与和轨迹/对齐指标的联报口径已由
    # concepts/motion-control-policy-evaluation-metrics.md、concepts/ai-agent-evaluation.md
    # 与 queries/embodied-eval-benchmark-selection-loop.md 覆盖，与 eval / benchmark 同类。
    "sr",
    # 外部闭源或版本化 VLM/LLM/编码器模型名：已有实体/方法页或按底座维度记述，不单建概念页。
    "gpt-4o",
    "qwen3-vl-8b-instruct",
    "qwen3-vl-8b",
    "qwen3-vl-2b",
    "codex",
    "gr00t",
    "pi0",
    "openvla",
    "openvla-oft",
    "gpt-6-astra",
    "sam",
    "sam3",
    # 已有实体/方法/对比页承载的具体系统、仿真器、工具与基准：
    "anygrasp",
    "contact-graspnet",
    "pyroki",
    "rlinf",
    "nuscenes",
    "libero-pro",
    "robosuite",
    "robolab",
    "robotwin",
    "sglang",
    "lift",
    # 已由非同名 stem 的 concepts/methods/formalizations/overview 承载的领域概念与缩写：
    #   grasp         → methods/grasp-pose-estimation.md + overview/hub-grasp.md + tasks/manipulation.md
    #   adaln         → concepts/diffusion-transformer.md
    #   ik            → formalizations/inverse-kinematics.md + comparisons/rl-inverse-kinematics-five-approaches.md
    #   miou          → concepts/image-segmentation-taxonomy.md
    #   replan        → concepts/receding-horizon-policy-execution.md + methods/agent-planning-feedback.md
    #   post-training → concepts/universal-post-training-robotics.md + concepts/supervised-fine-tuning.md
    #   model-based   → methods/model-based-rl.md + comparisons/model-based-vs-model-free.md
    #   control       → methods/robot-control-architecture.md + concepts/embodied-three-layer-control-architecture.md
    #   harness       → methods/robot-agent-harness.md + concepts/agentic-software-factory-harness.md
    #   agentic       → methods/agentic-manipulation-policies.md + concepts/agentic-coding-software-fundamentals.md
    #   mimic         → overview/mimic-control-evolution-lineage.md + methods/whole-body-motion-tracking.md
    #   solimp        → concepts/solref.md（与 solref 成对控制 MuJoCo 软约束阻抗 d 与可微性）
    "grasp",
    "adaln",
    "ik",
    "miou",
    "replan",
    "post-training",
    "model-based",
    "control",
    "harness",
    "agentic",
    "mimic",
    "solimp",
    # anymal：四足机器人平台家族（ETH RSL / ANYbotics），canonical 节点已是
    # entities/anymal.md（与 g1 / h1 / mujoco 同类平台/实体归 entities）。
    "anymal",
    # bpy：Blender 内置 Python API 模块名，已由 entities/blender.md 覆盖（与
    # computegeneralizedgravity / onpolicyrunner / transformers 同类软件 API token）。
    "bpy",
    # mjmodel：MuJoCo MJCF 编译产物结构体 `mjModel`，已由 entities/mujoco.md、
    # concepts/mjcf.md 与 entities/mujoco-mjx.md / mujoco-warp.md 覆盖（与 qpos /
    # onpolicyrunner 同类代码数据结构 token，不单建概念页）。
    "mjmodel",
    # awesome-physical-ai / awesome-affordance-learning：外部策展文献清单索引名，
    # 已由 overview/awesome-physical-ai-technology-map.md、comparisons/awesome-physical-ai-curated-lists.md、
    # entities/awesome-physical-ai-natnew.md / aichr.md 与 overview/affordance-awesome-technology-map.md 覆盖。
    "awesome-physical-ai",
    "awesome-affordance-learning",
    # twist：多义且各有归属——刚体运动旋量（se(3) 6D twist）已由 formalizations/spatial-twist-wrench-poe.md
    # 定义；ROS `geometry_msgs/Twist` 速度指令接口由导航/底盘实体页覆盖；TWIST 遥操作论文由
    # entities/paper-twist.md 与 paper-twist2.md 承载。
    "twist",
    # managerbasedrlenv / applauncher：Isaac Lab / Isaac Sim 具体环境基类与 CLI 启动器类名
    # （`ManagerBasedRLEnv`、`AppLauncher`），已由 entities/isaac-lab.md、entities/isaac-sim.md
    # 与 entities/nvidia-getting-started-isaac-lab.md 覆盖（与 onpolicyrunner / bpy 同类代码类名 token）。
    "managerbasedrlenv",
    "applauncher",
    # mink：基于 MuJoCo 模型的微分逆运动学 QP 求解库，canonical 节点已是 entities/mink-ik.md，
    # 逆运动学形式化归 formalizations/inverse-kinematics.md（与 curobo / osqp 同类工具库归 entities）。
    "mink",
    # odom：ROS 里程计坐标系/话题名（REP-105 `map`→`odom`→`base_link` 与 `nav_msgs/Odometry`），
    # 状态估计与里程计融合本体已由 queries/robot-state-estimation-workflow.md、
    # methods/lidar-odometry-fusion.md 与 comparisons/lidar-slam-lio-vio-selection.md 覆盖。
    "odom",
    # 已有概念/方法/实体页承载的工具、库、平台、传感标签与数据集总称：
    "runner",  # concepts/rl-runner.md
    "amponpolicyrunner",  # concepts/rl-runner.md + entities/amp-rsl-rl.md
    "torch",  # entities/pytorch.md
    "onnxruntime",  # entities/onnxruntime.md + comparisons/onnxruntime-vs-mnn-vs-tensorrt.md
    "gymnasium",  # entities/gymnasium.md
    "robocasa",  # entities/robocasa.md
    "datasets",  # comparisons/humanoid-reference-motion-datasets.md + entities/*-datasets.md
    "encoder",  # concepts/joint-encoder-selection.md + concepts/autoencoder.md
    "localization",  # concepts/state-estimation.md + overview/hub-state-estimation.md
    "go1",  # entities/unitree.md + unitree-legged-sdk.md（Unitree Go1 四足平台）
    "go2",  # entities/ocs2-perceptive-mpc-go2.md + go2-motion-imitation.md（Unitree Go2 平台）
    "tf",  # concepts/ros2-basics.md + formalizations/3d-coordinate-transforms-vision-robotics.md
    "rgbd",  # concepts/embodied-perception-six-spatial-representations.md（与 rgb-d 同义）
    "simulator",  # concepts/robot-simulation-three-layers.md + queries/simulator-selection-guide.md
}

# 仅用于信息提示、不计入 lint 失败总数的检查 key
INFO_ONLY_KEYS: set[str] = {
    "missing_pages",
    "missing_concept_pages",
    "missing_abbrev_glossary",
    "entity_missing_outgoing_legacy",
    "methods_without_practitioner_query",
    "paper_missing_source_meta",
    "paper_missing_three_sections",
    "paper_missing_conclusions",
    "dataset_missing_metadata",
    # GitHub Actions 跳过 git mtime 陈旧比较；本地仍完整输出供 review，不阻塞无关 PR / preflight。
    "stale_pages",
    # updated 日期超过 180 天只提示复核；历史 backlog 不应阻塞无关 PR。
    "outdated_pages",
    "stale_claims",
    "physics_concept_crosslink",
    "contact_control_crosslink",
    "embodied_fm_crosslink",
    "eval_benchmark_crosslink",
    "actuator_drive_chain_crosslink",
    "perception_stack_crosslink",
}


def load_canonical_facts() -> dict:
    """加载 schema/canonical-facts.json 矛盾检测规则数据。

    历史上规则与 ~150 条事实数据写在 lint() 内联字典里，文件膨胀到 ~700 行
    数据 + ~300 行代码。外移到 JSON 后，新增/修改事实属于纯数据变更，
    不再需要改代码、过 ruff、动 imports。
    """
    if not CANONICAL_FACTS_FILE.exists():
        return {}
    return json.loads(CANONICAL_FACTS_FILE.read_text(encoding="utf-8"))


# 只扫描 wiki/ 下的 markdown 文件
def get_wiki_pages() -> list[Path]:
    return sorted(WIKI_DIR.rglob("*.md"))


_PAGE_READ_CACHE: dict[Path, tuple[int, int, str]] | None = None


@contextmanager
def _page_read_cache() -> Iterator[None]:
    """在单次 lint / 增量 lint 期间按 (mtime_ns, size) 缓存页面文本，避免重复读盘。"""
    global _PAGE_READ_CACHE
    prev = _PAGE_READ_CACHE
    _PAGE_READ_CACHE = {} if prev is None else prev
    try:
        yield
    finally:
        _PAGE_READ_CACHE = prev


def _read_page_text(page: Path) -> str:
    if _PAGE_READ_CACHE is None:
        return page.read_text(encoding="utf-8")
    stat = page.stat()
    key = page.resolve()
    cached = _PAGE_READ_CACHE.get(key)
    if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
        return cached[2]
    text = page.read_text(encoding="utf-8")
    _PAGE_READ_CACHE[key] = (stat.st_mtime_ns, stat.st_size, text)
    return text


# frontmatter status 只允许这三个取值（schema/page-types.md）；缺省允许
WIKI_STATUS_VALUES = frozenset({"stub", "draft", "complete"})


def invalid_status(fm_block: str) -> str | None:
    """返回不合法的 status 取值；缺省或合法时返回 None。"""
    match = re.search(r"^status\s*:\s*(\S+)", fm_block, re.MULTILINE)
    if match and match.group(1).strip("'\"") not in WIKI_STATUS_VALUES:
        return match.group(1)
    return None


def find_mermaid_placeholder_lines(content: str) -> list[int]:
    """找出未转换的 Mermaid 围栏占位符，忽略真正代码块中的示例。"""
    candidates = [
        i
        for i, line in enumerate(content.splitlines())
        if re.fullmatch(r"\s*§{3,}mermaid\s*", line, re.IGNORECASE)
    ]
    if not candidates:
        return []
    code_lines: set[int] = set()
    for token in MarkdownIt("commonmark").parse(content):
        if token.type in {"fence", "code_block"} and token.map:
            code_lines.update(range(*token.map))
    return [i + 1 for i in candidates if i not in code_lines]


# 从文件中提取所有内部链接目标（相对路径 .md 文件）
def extract_internal_links(content: str, source_path: Path) -> list[Path]:
    return [
        (source_path.parent / href).resolve()
        for href in _extract_md_links(content)
        if href.endswith(".md")
    ]


def has_section(content: str, patterns: list[str]) -> bool:
    """检查是否存在某个 ## 级别的区块（匹配关键词）"""
    for pat in patterns:
        if re.search(rf"^##\s+.*{pat}", content, re.MULTILINE | re.IGNORECASE):
            return True
    return False


def word_count(content: str) -> int:
    """简单估算字数（中英文混合）"""
    # 中文字符 + 英文单词
    chinese = len(re.findall(r"[\u4e00-\u9fff]", content))
    english = len(re.findall(r"\b[a-zA-Z]+\b", content))
    return chinese + english


def has_source_reference(content: str) -> bool:
    """检查页面是否引用了 sources/ 下的原始资料。

    覆盖率统计关心的是 wiki 页是否能追溯到原始资料，而不是资料是否一定来自
    sources/papers/。repo、blog、note 等来源同样是有效 ingest 来源。
    """
    return bool(re.search(r"(?:\.\./)*sources/[^)\s]+\.md\b", content))


def strip_misconception_sections(content: str) -> str:
    """移除"常见误区/误区"区块，避免把辟谣内容误判为事实矛盾。"""
    lines = content.splitlines()
    kept = []
    skip_level = None
    heading_re = re.compile(r"^(#{2,6})\s+(.*)$")
    for line in lines:
        m = heading_re.match(line)
        if m:
            level = len(m.group(1))
            title = m.group(2).strip().lower()
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if any(key in title for key in ["常见误区", "误区", "misconception", "pitfall"]):
                skip_level = level
                continue
        if skip_level is None:
            kept.append(line)
    return "\n".join(kept)


# ---------------------------------------------------------------------------
# lint() 子检查函数
# ---------------------------------------------------------------------------


def _build_link_index(
    pages: list[Path], page_set: set[Path]
) -> tuple[dict[Path, list[Path]], dict[Path, list[str]]]:
    """建立每个页面被哪些其他页面链接的索引，并收集断链。"""
    inbound: dict[Path, list[Path]] = {p.resolve(): [] for p in pages}
    broken_links: dict[Path, list[str]] = {}

    from export_minimal import collect_paths

    # Active export pages (e.g. repository and paper reference indexes)
    # are genuine navigation sources, just like wiki pages.
    sources = dict.fromkeys([*pages, *collect_paths(REPO_ROOT)])
    for page in sources:
        content = _read_page_text(page)
        links = extract_internal_links(content, page)
        for target in links:
            if target in page_set:
                inbound[target].append(page.resolve())
            elif page.resolve() in page_set and not target.exists():
                broken_links.setdefault(page.resolve(), []).append(
                    str(target.relative_to(REPO_ROOT))
                    if target.is_relative_to(REPO_ROOT)
                    else str(target)
                )
    return inbound, broken_links


def _empty_results() -> dict[str, Any]:
    """初始化空的检查结果字典。"""
    return {
        "orphan_pages": [],
        "missing_related": [],
        "missing_sources": [],
        "missing_abbrev_glossary": [],
        "missing_abbrev_glossary_new": [],
        "abbrev_glossary_wrong_order": [],
        "broken_links": [],
        "invalid_filenames": [],
        "stub_pages": [],
        "missing_pages": [],
        "missing_concept_pages": [],
        "broken_source_refs": [],
        "sources_orphans": [],
        "stale_pages": [],
        "outdated_pages": [],
        "contradictions": [],
        "missing_type": [],
        "invalid_status": [],
        "invalid_original": [],
        "log_inactive": [],
        "missing_summary": [],
        "query_format": [],
        "formalization_no_formula": [],
        "formalization_unexplained_vars": [],
        "readme_badge": [],
        "orphan_count": [],
        "method_missing_link": [],
        "method_missing_sections": [],
        "entity_missing_outgoing": [],
        "entity_missing_outgoing_legacy": [],
        "tool_missing_institution": [],
        "invalid_topic": [],
        "wikilink_syntax": [],
        "unclosed_autolinks": [],
        "mermaid_placeholder_fences": [],
        "methods_without_practitioner_query": [],
        "paper_missing_source_meta": [],
        "duplicate_arxiv": [],
        "duplicate_project_nodes": [],
        "paper_missing_three_sections": [],
        "paper_missing_conclusions": [],
        "dataset_missing_metadata": [],
        "stale_claims": [],
        "physics_concept_crosslink": [],
        "contact_control_crosslink": [],
        "embodied_fm_crosslink": [],
        "eval_benchmark_crosslink": [],
        "actuator_drive_chain_crosslink": [],
        "perception_stack_crosslink": [],
        "_ingest_covered": 0,
        "_ingest_total": 0,
    }


def _legacy_baseline_path() -> Path:
    return REPO_ROOT / LEGACY_BASELINE_REL


def _load_legacy_baseline() -> dict[str, set[str]] | None:
    path = _legacy_baseline_path()
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "missing_abbrev_glossary": set(data.get("missing_abbrev_glossary", [])),
        "entity_missing_outgoing": set(data.get("entity_missing_outgoing", [])),
    }


def _check_per_page(
    pages: list[Path],
    inbound: dict[Path, list[Path]],
    broken: dict[Path, list[str]],
    results: dict[str, Any],
    baseline: dict[str, set[str]] | None = None,
) -> None:
    """逐页检查：孤儿、关联区块、参考来源、断链、空壳、wikilink 语法、source 引用。"""
    from wiki_abbrev_section import is_abbrev_glossary_well_placed

    if baseline is None:
        baseline = _load_legacy_baseline()

    for page in pages:
        resolved = page.resolve()
        content = _read_page_text(page)
        rel = page.relative_to(REPO_ROOT)

        for line_no in find_mermaid_placeholder_lines(content):
            results["mermaid_placeholder_fences"].append(
                f"{rel}:{line_no}: Mermaid 占位围栏须替换为 ```mermaid"
            )

        if page.name != "README.md" and not WIKI_FILENAME_RE.match(page.name):
            results["invalid_filenames"].append(
                f"{rel}（须使用小写 ASCII kebab-case 文件名：^[a-z0-9]+(?:-[a-z0-9]+)*\\.md$）"
            )

        if page.name.lower() not in ("readme.md", "index.md"):
            if not inbound.get(resolved):
                results["orphan_pages"].append(str(rel))

        is_meta_page = page.name.lower() in ("readme.md", "index.md")
        if not is_meta_page and not has_section(content, ["关联", "related", "已有页面", "关系"]):
            results["missing_related"].append(str(rel))

        if not is_meta_page and not has_section(content, ["参考来源", "sources", "参考"]):
            results["missing_sources"].append(str(rel))

        if not is_meta_page:
            has_abbrev = has_section(
                content, ["英文缩写速查", "abbreviation glossary", "abbreviations"]
            )
            if not has_abbrev:
                rel_norm = str(rel).replace("\\", "/")
                results["missing_abbrev_glossary"].append(rel_norm)
                if baseline is not None and rel_norm not in baseline["missing_abbrev_glossary"]:
                    results["missing_abbrev_glossary_new"].append(rel_norm)
            elif not is_abbrev_glossary_well_placed(content):
                results["abbrev_glossary_wrong_order"].append(str(rel))

        if resolved in broken:
            for b in broken[resolved]:
                results["broken_links"].append(f"{rel} → {b}")

        wc = word_count(content)
        if wc < 200:
            results["stub_pages"].append(f"{rel} ({wc} 字)")

        if not is_meta_page:
            results["_ingest_total"] += 1
            if has_source_reference(content):
                results["_ingest_covered"] += 1

        stripped = strip_code_blocks(content)
        for m in re.finditer(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]", stripped):
            token = m.group(1).strip()
            if re.match(r"^[\d\.\-\s,]+$", token):
                continue
            results["wikilink_syntax"].append(f"{rel}: {m.group(0)}")

        for line_no, line in enumerate(stripped.splitlines(), start=1):
            if re.search(r"<https?://[^\s>]+(?=\s*\||\s*$)", line):
                results["unclosed_autolinks"].append(f"{rel}:{line_no}: {line.strip()}")

        for m in re.finditer(r"\[([^\]]*)\]\(([^)]+sources/[^)]+\.md)[^)]*\)", stripped):
            href = m.group(2).split("#")[0]
            resolved_src = (page.parent / href).resolve()
            if not resolved_src.exists():
                results["broken_source_refs"].append(f"{rel} → {href}")


def _check_missing_concepts(pages: list[Path], results: dict[str, Any]) -> None:
    """全局扫描提及但缺少对应 wiki 页面的技术概念。"""
    existing_stems = {p.stem.lower() for p in pages}
    watch_terms = {
        "MPPI": "model-based-rl",
        "DMP": "dmp",
        "GAE": "gae",
        "HER": "her",
        "POMDP": "pomdp",
        "Pontryagin": "optimal-control",
        "DDPG": "policy-optimization",
        "MARL": "marl",
        "ContactNet": "contact-net",
    }
    all_content = "".join(_read_page_text(page) for page in pages)
    term_counts: dict[str, int] = {}
    for term, slug in watch_terms.items():
        count = len(re.findall(rf"\b{re.escape(term)}\b", all_content))
        if count >= 2 and slug not in existing_stems:
            term_counts[term] = count
    for term, count in sorted(term_counts.items(), key=lambda x: -x[1]):
        results["missing_pages"].append(
            f"{term} （出现 {count} 次，建议新建 wiki/{watch_terms[term]}.md）"
        )


def _check_missing_concept_pages(pages: list[Path], results: dict[str, Any]) -> None:
    """缺页概念巡检 V1（信息型，不阻塞 CI）。

    统计正文中以 ``**加粗**`` 或 `` `反引号` `` 形式高频出现（被
    ``MISSING_CONCEPT_PAGE_MIN_PAGES`` 个以上不同页面引用），但库内没有独立
    concepts/methods/formalizations 页的术语，输出"建议新建页"候选清单，
    作为后续 ingest/query 选题入口。与 ``_check_missing_concepts``（人工 watch
    列表、负责把已知术语映射到既有 slug）互补：本检查是全库自动统计。
    """
    # 已有独立页 stem（仅 concepts/methods/formalizations 视为"已建页"）
    covered_stems: set[str] = set()
    for page in pages:
        rel = page.relative_to(REPO_ROOT) if page.is_relative_to(REPO_ROOT) else page
        parts = rel.parts
        if "wiki" in parts:
            idx = parts.index("wiki")
            if len(parts) > idx + 1 and parts[idx + 1] in {
                "concepts",
                "methods",
                "formalizations",
            }:
                covered_stems.add(page.stem.lower())

    # 术语 slug → 引用它的页面集合；slug → 首见展示形（保留原大小写）
    term_pages: dict[str, set[str]] = {}
    term_display: dict[str, str] = {}
    for page in pages:
        content = _read_page_text(page)
        body = re.sub(r"^---\n.*?\n---", "", content, flags=re.DOTALL)
        body = re.sub(r"```.*?```", "", body, flags=re.DOTALL)  # 仅去围栏块，保留行内反引号
        # 策展索引页模板里的分类学标签：粗体是清单 type 枚举与分组名，非概念
        body = CURATED_TAXONOMY_LABEL_RE.sub("", body)
        rel_str = str(page.relative_to(REPO_ROOT)) if page.is_relative_to(REPO_ROOT) else str(page)
        terms_in_page: set[str] = set()
        for m in re.finditer(r"\*\*([^*\n]+)\*\*", body):
            terms_in_page.add(m.group(1).strip())
        for m in re.finditer(r"`([^`\n]+)`", body):
            terms_in_page.add(m.group(1).strip())
        for term in terms_in_page:
            if not MISSING_CONCEPT_TERM_RE.match(term):
                continue
            slug = term.lower()
            if (
                slug in MISSING_CONCEPT_STOPWORDS
                or slug in MISSING_CONCEPT_COVERED_ELSEWHERE
                or slug in covered_stems
            ):
                continue
            term_display.setdefault(slug, term)
            term_pages.setdefault(slug, set()).add(rel_str)

    candidates = [
        (slug, len(refs))
        for slug, refs in term_pages.items()
        if len(refs) >= MISSING_CONCEPT_PAGE_MIN_PAGES
    ]
    candidates.sort(key=lambda x: (-x[1], x[0]))
    for slug, count in candidates[:MISSING_CONCEPT_PAGE_MAX_CANDIDATES]:
        results["missing_concept_pages"].append(
            f"{term_display[slug]}（被 {count} 个页面以加粗/反引号引用，"
            f"但无独立 concepts/methods/formalizations 页，建议评估新建）"
        )


def _build_git_mtime_map() -> dict[Path, float]:
    """Return Git timestamps for the stale-source comparison.

    Use the most recent ordinary commit for each path. Combined merge diffs
    also cover paths that only appear in a merge, such as a source added
    while resolving it. A fresh checkout can give such files a recent
    filesystem `mtime` even when their Git history is old.
    Returns an empty map if the repo isn't a git checkout or git fails.
    """
    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(REPO_ROOT),
                "log",
                "--diff-merges=combined",
                "--format=__COMMIT__:%ct:%p",
                "--name-only",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if result.returncode != 0:
            return {}
    except (subprocess.SubprocessError, OSError):
        return {}

    mtime_map: dict[Path, float] = {}
    merge_mtime_map: dict[Path, float] = {}
    commit_paths = mtime_map
    current_ts: float | None = None
    for line in result.stdout.splitlines():
        if line.startswith("__COMMIT__:"):
            try:
                timestamp, parents = line.removeprefix("__COMMIT__:").split(":", 1)
                current_ts = float(timestamp)
                commit_paths = merge_mtime_map if len(parents.split()) > 1 else mtime_map
            except ValueError:
                current_ts = None
        elif line and current_ts is not None:
            p = (REPO_ROOT / line).resolve()
            # git log is reverse-chronological → first occurrence wins
            commit_paths.setdefault(p, current_ts)
    return merge_mtime_map | mtime_map


def _git_dirty_paths() -> set[Path] | None:
    """单次 ``git status --porcelain -z -uall`` 收集工作区全部未提交/未跟踪路径。"""
    try:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "-z", "-uall"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if result.returncode != 0:
            return None
    except (subprocess.SubprocessError, OSError):
        return None
    dirty: set[Path] = set()
    tokens = result.stdout.split("\0")
    i = 0
    while i < len(tokens):
        entry = tokens[i]
        i += 1
        if len(entry) < 4:
            continue
        status = entry[:2]
        rel_path = entry[3:]
        if rel_path:
            dirty.add((REPO_ROOT / rel_path).resolve())
        if "R" in status or "C" in status:
            if i < len(tokens) and tokens[i]:
                dirty.add((REPO_ROOT / tokens[i]).resolve())
            i += 1
    return dirty


def _path_has_local_changes(path: Path) -> bool:
    """工作区相对 HEAD 是否有未提交改动（含 staged）。"""
    try:
        rel = path.relative_to(REPO_ROOT).as_posix()
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", rel],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        return bool(result.stdout.strip())
    except (subprocess.SubprocessError, OSError, ValueError):
        return False


def _effective_mtime(
    path: Path,
    git_mtime_map: dict[Path, float],
    dirty_paths: set[Path] | None = None,
) -> float:
    """Git commit time；未跟踪文件或本地有未提交改动时用 max(git, fs)。"""
    fs_mtime = path.stat().st_mtime
    git_mtime = git_mtime_map.get(path)
    if git_mtime is None:
        return fs_mtime
    has_changes = (
        path.resolve() in dirty_paths if dirty_paths is not None else _path_has_local_changes(path)
    )
    if has_changes:
        return max(git_mtime, fs_mtime)
    return git_mtime


def _parse_updated_date(fm_block: str) -> date | None:
    """从已提取的 frontmatter YAML 文本解析 updated: YYYY-MM-DD。"""
    if not fm_block:
        return None
    upd_m = re.search(r'^updated:\s*["\']?(\d{4}-\d{2}-\d{2})["\']?', fm_block, re.MULTILINE)
    if not upd_m:
        return None
    try:
        return date.fromisoformat(upd_m.group(1))
    except ValueError:
        return None


def _frontmatter_updated_date(path: Path) -> date | None:
    """解析 wiki frontmatter 的 updated: YYYY-MM-DD（维护者显式复核日期）。"""
    try:
        content = _read_page_text(path)
    except OSError:
        return None
    return _parse_updated_date(_frontmatter_block(content))


def _frontmatter_block(content: str) -> str:
    """提取 frontmatter（--- 与 --- 之间的 YAML 文本），无则返回空串。"""
    return parse_raw_frontmatter(content)[0]


def _frontmatter_tags(fm_block: str) -> set[str]:
    """解析 frontmatter 列表式 tags 为小写标签集合（无则空集）。"""
    m = re.search(r"^tags:\s*\n((?:\s*-\s*.+\n?)+)", fm_block, re.MULTILINE)
    if not m:
        return set()
    tags: set[str] = set()
    for line in m.group(1).splitlines():
        tm = re.match(r"\s*-\s*(.+?)\s*$", line)
        if tm:
            tags.add(tm.group(1).strip().lower())
    return tags


def _stale_claim_negated(body: str, start: int, end: int) -> bool:
    """命中词同句内出现否定线索 → 辟谣式写法，不是本页在下断言。

    前置线索回看（「不是策略 SoTA」），后置线索前看（「读『SOTA 碾压』会过读」）。
    """
    before = body[max(0, start - STALE_CLAIM_NEGATION_WINDOW) : start]
    for brk in STALE_CLAIM_SENTENCE_BREAKS:
        before = before.rsplit(brk, 1)[-1]
    if any(cue in before for cue in STALE_CLAIM_NEGATION_CUES):
        return True
    # 「避免把局部收益夸大成全面 SOTA」在提醒读者限制结论，不是在宣称最优。
    # 只认紧邻命中词的完整句式，不把一般的「避免碰撞，达到 SOTA」一并豁免。
    if re.search(r"避免把[^，。！？；\n]{1,20}夸大成(?:全面)?\s*$", before):
        return True
    after = body[end : end + STALE_CLAIM_OVERREAD_WINDOW]
    for brk in STALE_CLAIM_SENTENCE_BREAKS:
        after = after.split(brk, 1)[0]
    # 「全文不含 \"state-of-the-art\" 表述」在核对原文用词，不是在断言性能；
    # 要求前后同时匹配，避免放过「不含额外数据的 SOTA 方法」这类真实断言。
    if re.search(r"(?:正文|全文|论文)不含\s*[\"“「『]?\s*$", before) and re.match(
        r"[\"”」』]?\s*(?:表述|措辞|字样)", after
    ):
        return True
    return any(cue in after for cue in STALE_CLAIM_OVERREAD_CUES)


def _stale_claim_span_slug(body: str, start: int, end: int) -> str:
    """把命中词所在的英文片段还原成页面 slug（``VLA SOTA Leaderboard`` → ``vla-sota-leaderboard``）。"""
    while start > 0 and STALE_CLAIM_SPAN_CHAR_RE.fullmatch(body[start - 1]):
        start -= 1
    while end < len(body) and STALE_CLAIM_SPAN_CHAR_RE.fullmatch(body[end]):
        end += 1
    return re.sub(r"[ -]+", "-", body[start:end].strip(" -").lower())


def _stale_claim_hit(body: str, page_stems: set[str]) -> str | None:
    """返回正文里第一个「真·绝对化断言」，命中全属结构性误报时返回 ``None``。"""
    # 书名号内是被引用的资料标题，如《激光雷达 SLAM 算法最新综述》，
    # 不代表本页把该资料或算法判定为当前最新。标题外的断言仍逐个检查。
    title_spans = [m.span() for m in re.finditer(r"《[^》\n]{1,160}》", body)]
    for pat in STALE_CLAIM_PATTERNS:
        for m in re.finditer(pat, body, re.IGNORECASE):
            if any(start <= m.start() and m.end() <= end for start, end in title_spans):
                continue
            if _stale_claim_negated(body, m.start(), m.end()):
                continue
            if _stale_claim_span_slug(body, m.start(), m.end()) in page_stems:
                continue
            if m.group(0) == "最新" and (
                STALE_CLAIM_RUNTIME_OBJECT_RE.match(body, m.end())
                or STALE_CLAIM_RUNTIME_MATH_RE.match(body, m.end())
            ):
                continue
            if m.group(0) == "最新" and STALE_CLAIM_DEFER_TO_SOURCE_RE.search(
                body[max(0, m.start() - 8) : m.start()]
            ):
                continue
            if STALE_CLAIM_BASELINE_LABEL_RE.match(body, m.end()):
                continue
            if STALE_CLAIM_PRIOR_QUALIFIER_RE.search(
                body[max(0, m.start() - STALE_CLAIM_PRIOR_QUALIFIER_WINDOW) : m.start()]
            ):
                continue
            return m.group(0)
    return None


def _check_stale_claims(pages: list[Path], results: dict[str, Any]) -> None:
    """陈旧声明（stale claim）巡检 V1（信息型，不阻塞 CI）。

    正文（去除 frontmatter / 代码块 / 误区区块后）出现绝对化或时效性措辞
    （SOTA / state-of-the-art / 当前最强 / 最新 等），且该页 frontmatter
    ``updated`` 早于库内共享至少一个 tag 的更晚页面时，提示该断言可能已过时、
    建议复核。属信息型预警，不计入 lint 失败总数。

    命中判定见 :func:`_stale_claim_hit`：否定语境 / 库内页面名引用 / 运行时对象 /
    对照基线类别名 / 历史限定的旧最优（``prior SoTA``）五类结构性误报不算断言；
    「英文缩写速查」区块是词条释义表，扫描前整段剥离。
    """
    from wiki_abbrev_section import extract_abbrev_section

    page_stems = {p.stem.lower() for p in pages}
    meta: list[tuple[Path, date | None, set[str], str]] = []
    latest_by_tag: dict[str, tuple[date, Path]] = {}
    for page in pages:
        content = _read_page_text(page)
        fm_block = _frontmatter_block(content)
        upd = _parse_updated_date(fm_block)
        tags = _frontmatter_tags(fm_block)
        body = re.sub(r"^---\n.*?\n---", "", content, flags=re.DOTALL)
        body = extract_abbrev_section(body)[1]
        body = strip_misconception_sections(strip_code_blocks(body))
        meta.append((page, upd, tags, body))
        if upd is not None:
            for tag in tags:
                prev = latest_by_tag.get(tag)
                if prev is None or upd > prev[0]:
                    latest_by_tag[tag] = (upd, page)

    for page, upd, tags, body in meta:
        if upd is None or not tags:
            continue
        hit = _stale_claim_hit(body, page_stems)
        if hit is None:
            continue
        best_newer: tuple[date, Path] | None = None
        for tag in tags:
            cand = latest_by_tag.get(tag)
            if cand is not None and cand[0] > upd:
                if best_newer is None or cand[0] > best_newer[0]:
                    best_newer = cand
        if best_newer is not None:
            o_upd, other = best_newer
            results["stale_claims"].append(
                f"{page.relative_to(REPO_ROOT)}（含绝对化措辞「{hit}」，updated={upd.isoformat()}；"
                f"同主题更新页 {other.relative_to(REPO_ROOT)} updated={o_upd.isoformat()}）"
            )


def _wiki_reviewed_on_or_after_source(wiki_target: Path, src_mtime: float) -> bool:
    """frontmatter updated 日历日 ≥ source 提交日 → 视为已 review，不报 stale。"""
    reviewed = _frontmatter_updated_date(wiki_target)
    if reviewed is None:
        return False
    return reviewed >= date.fromtimestamp(src_mtime)


def _check_sources_health(results: dict[str, Any]) -> None:
    """Sources 孤儿检测 + 陈旧页面检测。"""
    sources_papers_dir = REPO_ROOT / "sources" / "papers"
    if not sources_papers_dir.exists():
        return

    src_contents: dict[Path, str] = {}
    for src_file in sorted(sources_papers_dir.glob("*.md")):
        src_content = src_file.read_text(encoding="utf-8")
        src_contents[src_file] = src_content
        for m in re.finditer(r"\]\(([^)]*wiki/[^)]+\.md)\)", src_content):
            href = m.group(1).split("#")[0]
            target = (src_file.parent / href).resolve()
            if not target.exists():
                results["sources_orphans"].append(f"sources/papers/{src_file.name} → {href}")

    if os.environ.get("GITHUB_ACTIONS") == "true":
        return
    git_mtime_map = _build_git_mtime_map()
    dirty_paths = _git_dirty_paths()
    seen_stale: set[Path] = set()
    for src_file, src_content in src_contents.items():
        # 策展清单总表（*_catalog.md）是索引：一次链接改写会把它链到的数百页一起标陈旧，
        # 而这些页各自另有逐篇 source 承载真实的陈旧信号；死链仍由上方孤儿检查覆盖。
        if src_file.stem.endswith("_catalog"):
            continue
        src_mtime = _effective_mtime(src_file, git_mtime_map, dirty_paths=dirty_paths)
        for m in re.finditer(r"\]\(([^)]*wiki/[^)]+\.md)\)", src_content):
            href = m.group(1).split("#")[0]
            wiki_target = (src_file.parent / href).resolve()
            if wiki_target.exists() and wiki_target not in seen_stale:
                if _wiki_reviewed_on_or_after_source(wiki_target, src_mtime):
                    continue
                wiki_mtime = _effective_mtime(wiki_target, git_mtime_map, dirty_paths=dirty_paths)
                if src_mtime > wiki_mtime + 86400:
                    seen_stale.add(wiki_target)
                    rel_wiki = wiki_target.relative_to(REPO_ROOT)
                    src_date = date.fromtimestamp(src_mtime).isoformat()
                    wiki_date = date.fromtimestamp(wiki_mtime).isoformat()
                    results["stale_pages"].append(
                        f"{rel_wiki} (wiki:{wiki_date} < sources/{src_file.name}:{src_date})"
                    )


def _check_contradictions(
    pages: list[Path], results: dict[str, Any], fact_ids: set[str] | None = None
) -> None:
    """矛盾检测 — 检查同一概念在不同页面是否有相反的定性描述。

    ``fact_ids`` 给定时只检查这些事实（增量 lint：仅改动页命中的事实需要全库比对）。
    """
    canonical_facts = load_canonical_facts()
    if fact_ids is not None:
        canonical_facts = {k: v for k, v in canonical_facts.items() if k in fact_ids}
        if not canonical_facts:
            return
    all_pages_content = {p: strip_misconception_sections(_read_page_text(p)) for p in pages}
    for fact_id, fact in canonical_facts.items():
        pos_pages, neg_pages = [], []
        for page, content in all_pages_content.items():
            if not all(re.search(t, content, re.IGNORECASE) for t in fact["terms"]):
                continue
            has_pos = any(re.search(p, content, re.IGNORECASE) for p in fact["pos_claims"])
            has_neg = any(re.search(p, content, re.IGNORECASE) for p in fact["neg_claims"])
            if has_pos and has_neg:
                continue
            if has_pos:
                pos_pages.append(page.stem)
            if has_neg:
                neg_pages.append(page.stem)
        if pos_pages and neg_pages:
            results["contradictions"].append(
                f"「{fact_id}」正面描述({', '.join(pos_pages)}) vs 负面描述({', '.join(neg_pages)})"
            )


def _check_original_reading(pages: list[Path], results: dict[str, Any]) -> None:
    """frontmatter original 每条须指向 sources/ 下现有归档，且归档有唯一合法的通读字段。"""
    sources_dir = (REPO_ROOT / "sources").resolve()
    for page in pages:
        content = _read_page_text(page)
        for entry in original_entries(content):
            path = (page.parent / entry).resolve()
            if not path.is_relative_to(sources_dir) or not path.is_file():
                problem = "不是 sources/ 下的现有文件"
            elif reading_status(path) is None:
                problem = "缺少唯一一行 `- **通读：** 已完成` 或 `- **通读：** 未完成`"
            else:
                continue
            rel = page.relative_to(REPO_ROOT)
            results["invalid_original"].append(f"{rel}：original {entry} {problem}")


def _check_frontmatter(
    pages: list[Path],
    results: dict[str, Any],
    *,
    require_status: bool | None = None,
) -> None:
    """Frontmatter 检查：type 字段、status 取值、updated 过期、summary 字段。"""
    fm_exempt_dirs = {"tech-map", "overview", "schema", "queries"}
    today_for_stale = date.today()
    enforce_status = _legacy_baseline_path().is_file() if require_status is None else require_status

    for page in pages:
        rel = page.relative_to(REPO_ROOT)
        parts = rel.parts
        content = _read_page_text(page)
        fm_match = re.match(r"^---\n(.*?)\n---", content, re.DOTALL)
        is_exempt = page.name.lower() in ("readme.md", "index.md") or any(
            d in parts for d in fm_exempt_dirs
        )

        if not is_exempt:
            if fm_match:
                if not re.search(r"^type\s*:", fm_match.group(1), re.MULTILINE):
                    results["missing_type"].append(str(rel))
            else:
                results["missing_type"].append(str(rel))

        if fm_match:
            bad_status = invalid_status(fm_match.group(1))
            if bad_status:
                results["invalid_status"].append(f"{rel}（status: {bad_status}）")
            elif (
                enforce_status
                and not is_exempt
                and not re.search(r"^status\s*:", fm_match.group(1), re.MULTILINE)
            ):
                results["invalid_status"].append(f"{rel}（缺少 status 字段）")
            upd_m = re.search(r"^updated:\s*(\d{4}-\d{2}-\d{2})", fm_match.group(1), re.MULTILINE)
            if upd_m:
                try:
                    days_old = (today_for_stale - date.fromisoformat(upd_m.group(1))).days
                    if days_old > 180:
                        results["outdated_pages"].append(
                            f"{rel} （updated: {upd_m.group(1)}，已 {days_old} 天）"
                        )
                except ValueError:
                    pass

        if len(parts) >= 2 and parts[0] == "wiki" and parts[1] in ("concepts", "methods", "tasks"):
            if not fm_match:
                results["missing_summary"].append(str(rel))
            elif not re.search(r"^(summary|description)\s*:", fm_match.group(1), re.MULTILINE):
                results["missing_summary"].append(str(rel))


def _check_log_activity(results: dict[str, Any]) -> None:
    """知识库活跃度：优先 wiki/roadmap 近 30 天 git 提交，否则回退 log.md。"""
    try:
        git_result = subprocess.run(
            [
                "git",
                "-C",
                str(REPO_ROOT),
                "log",
                "-1",
                "--since=30 days ago",
                "--format=%cs",
                "--",
                "wiki",
                "roadmap",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if git_result.returncode == 0:
            latest_git = git_result.stdout.strip()
            if latest_git:
                return
            results["log_inactive"].append(
                "wiki/ 与 roadmap/ 最近 30 天无提交（知识库可能停止维护）"
            )
            return
    except (subprocess.SubprocessError, OSError, ValueError):
        pass

    log_path = REPO_ROOT / "log.md"
    if not log_path.exists():
        results["log_inactive"].append("log.md 文件不存在，且无法用 git 检查知识库活跃度")
        return

    log_content = log_path.read_text(encoding="utf-8")
    date_matches = re.findall(r"^## \[(\d{4}-\d{2}-\d{2})\]", log_content, re.MULTILINE)
    if not date_matches:
        results["log_inactive"].append(
            "log.md 中未找到符合格式的操作记录（格式：## [YYYY-MM-DD] ...）"
        )
        return

    latest = max(date_matches)
    try:
        days_since = (date.today() - date.fromisoformat(latest)).days
        if days_since > 30:
            results["log_inactive"].append(
                f"log.md 最后操作于 {latest}（已 {days_since} 天未更新，知识库可能停止维护）"
            )
    except ValueError:
        pass


def _check_query_format(pages: list[Path], results: dict[str, Any]) -> None:
    """queries/ 页面必须包含 Query 产物说明 + 参考来源 + 关联页面。"""
    for page in pages:
        rel = page.relative_to(REPO_ROOT)
        parts = rel.parts
        if (
            len(parts) < 2
            or parts[0] != "wiki"
            or parts[1] != "queries"
            or page.name == "README.md"
        ):
            continue
        content = _read_page_text(page)
        missing_parts = []
        if "**Query 产物**" not in content:
            missing_parts.append("缺 'Query 产物' 说明")
        if "## 参考来源" not in content:
            missing_parts.append("缺 '## 参考来源' 区块")
        if "## 关联页面" not in content:
            missing_parts.append("缺 '## 关联页面' 区块")
        if missing_parts:
            results["query_format"].append(f"{rel}（{', '.join(missing_parts)}）")


def _check_formalizations(pages: list[Path], results: dict[str, Any]) -> None:
    """formalizations/ 公式块和变量解释检查。"""
    for page in pages:
        rel = page.relative_to(REPO_ROOT)
        parts = rel.parts
        if len(parts) < 2 or parts[0] != "wiki" or parts[1] != "formalizations":
            continue
        content = _read_page_text(page)

        if "$$" not in content and "$`" not in content and "`$" not in content:
            results["formalization_no_formula"].append(str(rel))
            continue

        _check_formalization_vars(rel, content, results)


def _var_is_explained(var: str, content: str) -> bool:
    """检查单个大写变量是否在正文中有物理含义解释。"""
    esc = re.escape(var)
    patterns = [
        rf"-\s*\$\\?{esc}[^$]*\$[^|\n]*?[:：]",
        rf"\$\\?{esc}[^$]*\$\s*[:：]\s*\S",
        rf"\|\s*\$\\?{esc}[^$]*\$\s*\|",
        rf"\$\\?{esc}[^$]*\$[^.\n]{{0,80}}(?:是|为|表示|代表|指|denote|denotes|含义|定义)",
        rf"(?:其中|where).{{0,100}}\$\\?{esc}[^$]*\$",
        rf"\$\\?{esc}\s*(?:=|\\in|\\succeq|\\succ|\\equiv|\\triangleq)",
        rf"\*\*[^*]*\$\\?{esc}[^$]*\$[^*]*\*\*",
    ]
    return any(re.search(p, content, re.MULTILINE | re.IGNORECASE) for p in patterns)


def _check_formalization_vars(rel: Path, content: str, results: dict[str, Any]) -> None:
    """检查 formalization 页面中 $$...$$ 公式变量是否有正文解释。"""
    display_blocks = re.findall(r"\$\$(.*?)\$\$", content, re.DOTALL)
    if not display_blocks:
        return
    candidate_vars: set[str] = set()
    for block in display_blocks:
        for v in re.findall(r"(?<![A-Za-z\\_^{])([A-Z])(?![A-Za-z_(])", block):
            candidate_vars.add(v)
    if not candidate_vars:
        return
    unexplained: list[str] = []
    for v in sorted(candidate_vars):
        if not _var_is_explained(v, content):
            unexplained.append(v)
    if unexplained:
        results["formalization_unexplained_vars"].append(
            f"{rel}（变量缺解释：{', '.join(unexplained)}）"
        )


def _checklist_version_num(path: Path) -> int:
    m = re.search(r"v(\d+)", path.stem)
    return int(m.group(1)) if m else -1


def _check_checklist_badge(readme_content: str, results: dict[str, Any]) -> None:
    """检查 README 中 checklist 链接版本是否与最新文件一致。"""
    checklist_files = sorted(
        (REPO_ROOT / "docs" / "checklists").glob("tech-stack-next-phase-checklist-v*.md")
    )
    if not checklist_files:
        return
    latest_checklist = max(checklist_files, key=_checklist_version_num)
    latest_ver = _checklist_version_num(latest_checklist)

    main_link_versions = re.findall(r"\[技术栈项目执行清单 v(\d+)\]", readme_content)
    if main_link_versions and int(main_link_versions[0]) < latest_ver:
        results["readme_badge"].append(
            f"README 主执行清单标题仍是 v{main_link_versions[0]}，但最新为 v{latest_ver}，请更新"
        )

    source_badge_match = re.search(
        r"\[!\[Sources Coverage\]\([^)]+\)\]\(([^)]+tech-stack-next-phase-checklist-v(\d+)\.md)\)",
        readme_content,
    )
    if not source_badge_match:
        results["readme_badge"].append("README 缺少 Sources Coverage badge 或链接格式异常")
    else:
        badge_link = source_badge_match.group(1)
        badge_ver = int(source_badge_match.group(2))
        expected_link = str(latest_checklist.relative_to(REPO_ROOT))
        if badge_ver < latest_ver or badge_link != expected_link:
            results["readme_badge"].append(
                f"README Sources badge 指向 {badge_link}，但最新应为 {expected_link}"
            )


def _check_graph_badge(readme_content: str, results: dict[str, Any]) -> None:
    """README 的 Knowledge Graph 徽章须为读取部署产物 graph-badge.json 的 endpoint 徽章。

    数字不写进 README（否则每个 PR 都改同一行、互相冲突），由 pages.yml 部署时生成
    docs/exports/graph-badge.json，shields.io 实时读取。URL 末尾可带 ``&cacheSeconds=...``
    限制 shields 缓存时长（否则部署前缓存的 404 会长期显示为 resource not found）。
    """
    if not re.search(
        r"\[!\[Knowledge Graph\]\(https://img\.shields\.io/endpoint\?url=[^)]*graph-badge\.json(?:&[^)]*)?\)\]\([^)]+\)",
        readme_content,
    ):
        results["readme_badge"].append(
            "README 缺少 Knowledge Graph endpoint 徽章（img.shields.io/endpoint?url=...graph-badge.json）"
        )


def _check_readme_badges(results: dict[str, Any]) -> None:
    """README.md 中 badges / checklist 链接应与当前仓库状态一致。"""
    readme_path = REPO_ROOT / "README.md"
    if not readme_path.exists():
        return
    readme_content = readme_path.read_text(encoding="utf-8")
    _check_checklist_badge(readme_content, results)
    _check_graph_badge(readme_content, results)


def _check_graph_orphans(results: dict[str, Any]) -> None:
    """graph-stats.json 中孤儿节点预警。"""
    graph_stats_path = REPO_ROOT / "exports" / "graph-stats.json"
    if not graph_stats_path.exists():
        return
    graph_stats = json.loads(graph_stats_path.read_text(encoding="utf-8"))
    orphan_nodes = graph_stats.get("orphan_nodes", [])
    if orphan_nodes:
        results["orphan_count"].append(
            f"发现 {len(orphan_nodes)} 个孤儿节点（无入链）：{orphan_nodes}"
        )


def _check_method_page(page: Path, rel: Path, content: str, results: dict[str, Any]) -> None:
    """单个 methods/ 页面检查：必须链接到 formalizations/concepts，必须含主要路线区块。"""
    links = extract_internal_links(content, page)
    has_required_link = False
    for target in links:
        if not target.is_relative_to(REPO_ROOT):
            continue
        target_parts = target.relative_to(REPO_ROOT).parts
        if (
            len(target_parts) >= 2
            and target_parts[0] == "wiki"
            and target_parts[1] in ("formalizations", "concepts")
        ):
            has_required_link = True
            break
    if not has_required_link:
        results["method_missing_link"].append(str(rel))

    if not re.search(r"##\s+(主要方法路线|核心技术路线|主要分类|主要技术路线)", content):
        results["method_missing_sections"].append(str(rel))


def _check_entity_page(page: Path, rel: Path, content: str, results: dict[str, Any]) -> None:
    """单个 entities/ 页面检查：必须含至少 2 个指向 methods/tasks 的出边。"""
    links = extract_internal_links(content, page)
    out_count = 0
    for target in links:
        if not target.is_relative_to(REPO_ROOT):
            continue
        t_parts = target.relative_to(REPO_ROOT).parts
        if len(t_parts) >= 2 and t_parts[0] == "wiki" and t_parts[1] in ("methods", "tasks"):
            out_count += 1
    if out_count < 2:
        results["entity_missing_outgoing"].append(f"{rel} (当前出边: {out_count})")


def _check_methods_without_practitioner_query(
    pages: list[Path],
    inbound: dict[Path, list[Path]],
    results: dict[str, Any],
) -> None:
    """高频引用的 methods/ 页面应有对应 queries/ 操作指南或 comparisons/ 对比页落地。

    判定：被超过 ``METHOD_PRACTITIONER_INBOUND_THRESHOLD`` 个其他 wiki 页面链接
    （排除自链）的 methods/ 页，若其入链来源中没有任何一个属于 queries/ 或
    comparisons/ 目录，则视为"待落地"——理论介绍已扩散，但缺少可操作的选型/
    对比/Query 指南。属信息型预警，不计入 lint 失败总数。
    """
    for page in pages:
        rel = page.relative_to(REPO_ROOT)
        parts = rel.parts
        if len(parts) < 2 or parts[0] != "wiki" or parts[1] != "methods":
            continue
        if page.name.lower() == "readme.md":
            continue

        resolved = page.resolve()
        sources = [src for src in inbound.get(resolved, []) if src != resolved]
        if len(sources) <= METHOD_PRACTITIONER_INBOUND_THRESHOLD:
            continue

        has_practitioner = False
        for src in sources:
            if not src.is_relative_to(REPO_ROOT):
                continue
            src_parts = src.relative_to(REPO_ROOT).parts
            if (
                len(src_parts) >= 2
                and src_parts[0] == "wiki"
                and src_parts[1] in ("queries", "comparisons")
            ):
                has_practitioner = True
                break

        if not has_practitioner:
            results["methods_without_practitioner_query"].append(
                f"{rel}（被 {len(sources)} 个页面引用，无 queries/comparisons 落地）"
            )


def _check_duplicate_arxiv(pages: list[Path], results: dict[str, Any]) -> None:
    """V30: 同一 frontmatter arxiv ID 只允许出现在一个 wiki 页面（阻塞 CI）。

    一篇论文（一个 arXiv ID）在站点/图谱中只应有一个 canonical 节点。
    历史上按策展来源批量建节点导致同一论文出现多个同名页面（如 SONIC
    双节点），读者困惑且互链分裂。此检查以 frontmatter ``arxiv:`` 为唯一键
    （正文引用不计），发现重复即报错；合并方法见 log.md 中 structural 合并
    记录与 schema/page-aliases.json。
    """
    arxiv_pages: dict[str, list[str]] = {}
    for page in pages:
        content = _read_page_text(page)
        fm_match = re.match(r"^---\n(.*?)\n---", content, re.DOTALL)
        if not fm_match:
            continue
        m = re.search(r'^arxiv:\s*"?(\d{4}\.\d{4,5})"?\s*$', fm_match.group(1), re.MULTILINE)
        if not m:
            continue
        arxiv_pages.setdefault(m.group(1), []).append(str(page.relative_to(REPO_ROOT)))
    for arxiv_id, page_list in sorted(arxiv_pages.items()):
        if len(page_list) > 1:
            results["duplicate_arxiv"].append(
                f"arXiv:{arxiv_id} → {' 与 '.join(sorted(page_list))}"
            )


def _check_paper_entity_metadata(pages: list[Path], results: dict[str, Any]) -> None:
    """V23/V31: paper-* 实体页元数据基线检查（信息型，不阻塞 CI）。

    针对 ``wiki/entities/paper-*.md``：
      - frontmatter 至少包含 ``arxiv`` / ``venue`` / ``code`` 三类来源键之一；
      - 正文至少存在「方法栈 / 评测 / 与其他工作对比」三段式；
      - 正文须存在 ``## 结论``（政策：后续 ingest / 大幅改写必做）。

    用于 ingest 工作流自检入口，缺失项作为基线快照写入 lint 报告。
    """
    # 「核心原理」是 scaffold_wiki_page.py 论文骨架的方法区块（方法栈 / 流程总览为其 ### 子节）
    method_patterns = [
        "方法栈",
        "流程总览",
        "流程",
        "核心原理",
        "核心机制",
        "核心信息",
        "pipeline",
        "方法",
    ]
    eval_patterns = ["评测", "实验", "量化", "结果", "benchmark"]
    compare_patterns = ["与其他工作", "与其他页面", "对比", "比较"]
    conclusion_patterns = ["结论"]
    source_keys = ("arxiv", "venue", "code")

    for page in pages:
        rel = page.relative_to(REPO_ROOT)
        parts = rel.parts
        if len(parts) < 3 or parts[0] != "wiki" or parts[1] != "entities":
            continue
        if not page.name.startswith("paper-"):
            continue

        content = _read_page_text(page)
        fm_match = re.match(r"^---\n(.*?)\n---", content, re.DOTALL)
        fm_block = fm_match.group(1) if fm_match else ""
        has_source = any(re.search(rf"^{key}\s*:", fm_block, re.MULTILINE) for key in source_keys)
        if not has_source:
            results["paper_missing_source_meta"].append(str(rel))

        missing_sections = []
        if not has_section(content, method_patterns):
            missing_sections.append("方法")
        if not has_section(content, eval_patterns):
            missing_sections.append("评测")
        if not has_section(content, compare_patterns):
            missing_sections.append("对比")
        if missing_sections:
            results["paper_missing_three_sections"].append(
                f"{rel}（缺 {' / '.join(missing_sections)}）"
            )

        if not has_section(content, conclusion_patterns):
            results["paper_missing_conclusions"].append(str(rel))


def _check_dataset_entity_metadata(pages: list[Path], results: dict[str, Any]) -> None:
    """V25: 数据集实体页元数据巡检 V1（信息型，不阻塞 CI）。

    针对 frontmatter ``tags`` 含 ``dataset`` 的 ``wiki/entities/*.md``：检查正文是否
    覆盖「规模 / 模态 / 许可证 / 重定向就绪度」四类标准化速查维度（以关键词命中近似）。
    缺失维度作为 INFO 级提示写入 lint 报告，沉淀数据层 ingest 的元数据基线，
    不计入 lint 失败总数。
    """
    dimension_patterns: list[tuple[str, list[str]]] = [
        # 规模：时长 / 条目 / 序列 / 被试 / 帧 等量级描述
        (
            "规模",
            [
                "规模",
                "小时",
                "hours?",
                "条",
                "序列",
                "帧",
                "frames?",
                "samples?",
                "被试",
                "subjects?",
                "轨迹",
                "episodes?",
                "数量级",
            ],
        ),
        # 模态：动捕 / 视频 / 深度 / 点云 / SMPL / 文本 等数据形态
        (
            "模态",
            [
                "模态",
                "modality",
                "mocap",
                "动捕",
                "视频",
                "video",
                "rgb",
                "深度",
                "depth",
                "点云",
                "point cloud",
                "smpl",
                "文本",
                "imu",
            ],
        ),
        # 许可证：开源协议 / 注册 / 商用约束
        (
            "许可证",
            [
                "许可证",
                "license",
                "协议",
                "授权",
                "注册",
                "cc[- ]?by",
                "\\bmit\\b",
                "apache",
                "开源",
                "non-commercial",
                "商用",
            ],
        ),
        # 重定向就绪度：能否直接喂给目标形态 / 是否需重定向 / 训练输入
        (
            "重定向就绪度",
            [
                "重定向",
                "retarget",
                "形态",
                "骨架",
                "适配",
                "morphology",
                "训练输入",
                "策略输入",
                "物理可行",
                "可部署",
            ],
        ),
    ]

    for page in pages:
        rel = page.relative_to(REPO_ROOT)
        parts = rel.parts
        if len(parts) < 3 or parts[0] != "wiki" or parts[1] != "entities":
            continue

        content = _read_page_text(page)
        fm_match = re.match(r"^---\n(.*?)\n---", content, re.DOTALL)
        fm_block = fm_match.group(1) if fm_match else ""
        tags = _frontmatter_tags(fm_block)
        # tags 既支持列表式（- dataset），也支持内联式 [dataset, ...]；内联式按整标签
        # 匹配，与列表式精确匹配口径一致，避免 dataset-collection 等派生标签误判
        if "dataset" not in tags and not re.search(
            r"^tags:\s*\[[^\]]*?(?<=[\[,])\s*[\"']?dataset[\"']?\s*[,\]]",
            fm_block,
            re.MULTILINE,
        ):
            continue

        body = re.sub(r"^---\n.*?\n---", "", content, flags=re.DOTALL).lower()
        missing = [
            name for name, pats in dimension_patterns if not any(re.search(p, body) for p in pats)
        ]
        if missing:
            results["dataset_missing_metadata"].append(f"{rel}（缺 {' / '.join(missing)}）")


# 前缀匹配的已知假阳 token：``focal``（focal-loss，检测损失函数）会被 ``foc``
# （Field-Oriented Control，磁场定向控制）前缀命中，但二者毫无关系。
TAG_KEYWORD_FALSE_POSITIVE_TOKENS: frozenset[str] = frozenset({"focal"})

# 整标签级已知假阳：``detection`` 这个 token 本身是感知栈关键词（object-detection /
# promptable-detection 靠它命中），无法按 token 豁免，否则真阳一起漏。但
# ``ood-detection`` 的 "detection" 判的是**策略执行流形的预测偏差**（部署期
# OOD 监控与 sim2real 失配诊断，观测量是本体感知/动力学残差），与视觉感知栈的
# 「2D 检测/分割选什么头」毫无关系；这类页回链感知栈枢纽只会污染知识链。
# 故按**整标签**豁免，与 focal/foc 同为「前缀匹配分不开的两个领域」补丁。
# ``semantic-memory`` 同理：认知神经科学的「语义记忆」（词义/概念知识在皮层的组织），
# 被 ``semantic``(-mapping) 前缀命中，但与机器人语义建图无关。
TAG_KEYWORD_FALSE_POSITIVE_TAGS: frozenset[str] = frozenset({"ood-detection", "semantic-memory"})


def _tag_keyword_match(tags: set[str], keywords: tuple[str, ...]) -> bool:
    """按连字符 token 前缀匹配 tag 与关键词，覆盖 ``eda-tool`` / ``foc-driver`` /
    ``actuator-network`` / ``actuators`` 等派生标签，同时避免裸子串匹配把
    ``impedance`` / ``bipedal`` / ``pedagogy`` / ``bytedance`` 误判为含 ``eda``。
    """
    for tag in tags:
        if tag in TAG_KEYWORD_FALSE_POSITIVE_TAGS:
            continue
        for token in tag.split("-"):
            if token in TAG_KEYWORD_FALSE_POSITIVE_TOKENS:
                continue
            if any(token.startswith(kw) for kw in keywords):
                return True
    return False


# 物理保真度知识链枢纽页：动力学/仿真/物理概念页应回链至少一个，形成保真度链路闭环
PHYSICS_FIDELITY_HUBS: tuple[str, ...] = (
    "simulation-physics-fidelity",
    "physics-fidelity-sim2real-gap",
    "hub-physics-fidelity",
)


def _check_physics_concept_crosslink(pages: list[Path], results: dict[str, Any]) -> None:
    """V26: 动力学/仿真概念页交叉链路巡检 V1（信息型，不阻塞 CI）。

    对 frontmatter ``tags`` 含 ``dynamics`` / ``simulation`` / ``physics`` 的
    ``wiki/concepts/*`` 与 ``wiki/formalizations/*`` 概念页，检查正文是否回链到
    「仿真物理保真度」知识链枢纽页（``simulation-physics-fidelity`` /
    ``physics-fidelity-sim2real-gap``）。缺失回链作为 INFO 级提示写入 lint 报告，
    沉淀物理保真度知识链的交叉链路基线，不计入 lint 失败总数。枢纽页自身豁免。
    """
    target_tags = {"dynamics", "simulation", "physics"}
    for page in pages:
        rel = page.relative_to(REPO_ROOT)
        parts = rel.parts
        if len(parts) < 3 or parts[0] != "wiki" or parts[1] not in ("concepts", "formalizations"):
            continue
        if page.stem in PHYSICS_FIDELITY_HUBS:
            continue

        content = _read_page_text(page)
        fm_match = re.match(r"^---\n(.*?)\n---", content, re.DOTALL)
        fm_block = fm_match.group(1) if fm_match else ""
        # tags 既支持列表式（- dynamics），也支持内联式 [dynamics, ...]
        tags = _frontmatter_tags(fm_block)
        inline = re.search(r"^tags:\s*\[([^\]]*)\]", fm_block, re.MULTILINE)
        if inline:
            tags |= {t.strip().lower() for t in inline.group(1).split(",")}
        if not (tags & target_tags):
            continue

        if not any(hub in content for hub in PHYSICS_FIDELITY_HUBS):
            results["physics_concept_crosslink"].append(str(rel))


# 接触、力控、阻抗和触觉概念页应回链至少一个接触力控知识链枢纽
CONTACT_FORCE_CONTROL_HUBS: tuple[str, ...] = (
    "contact-wrench-closed-loop",
    "hub-contact-force-control",
)

CONTACT_CONTROL_TAG_KEYWORDS: tuple[str, ...] = (
    "contact",
    "impedance",
    "tactile",
)


def _check_contact_control_crosslink(pages: list[Path], results: dict[str, Any]) -> None:
    """V27: 接触、力控、阻抗和触觉概念页的回链巡检（信息型，不阻塞 CI）。

    对 ``wiki/concepts/*`` 的 frontmatter 标签完整匹配 ``force-control``，
    并按连字符分词匹配 ``contact``、``impedance``、``tactile`` 前缀。
    命中的概念页应回链到接触力旋量闭环知识链的任一枢纽。枢纽页自身豁免。
    """
    for page in pages:
        rel = page.relative_to(REPO_ROOT)
        parts = rel.parts
        if len(parts) < 3 or parts[0] != "wiki" or parts[1] != "concepts":
            continue
        if page.stem in CONTACT_FORCE_CONTROL_HUBS:
            continue

        content = _read_page_text(page)
        fm_match = re.match(r"^---\n(.*?)\n---", content, re.DOTALL)
        fm_block = fm_match.group(1) if fm_match else ""
        # tags 既支持列表式（- contact），也支持内联式 [contact, ...]
        tags = _frontmatter_tags(fm_block)
        inline = re.search(r"^tags:\s*\[([^\]]*)\]", fm_block, re.MULTILINE)
        if inline:
            tags |= {t.strip().lower() for t in inline.group(1).split(",")}
        if "force-control" not in tags and not _tag_keyword_match(
            tags, CONTACT_CONTROL_TAG_KEYWORDS
        ):
            continue

        if not any(hub in content for hub in CONTACT_FORCE_CONTROL_HUBS):
            results["contact_control_crosslink"].append(str(rel))


# 具身大模型分类学选型闭环知识链枢纽页：VLM/VLN/VLA/VLX/World-Model 家族概念/对比页
# 应回链至少一个，形成「感知 → 导航 → 执行 → 扩展 → 推演」五层选型闭环链路
EMBODIED_FM_HUBS: tuple[str, ...] = (
    "embodied-fm-taxonomy-loop",
    "hub-embodied-foundation-model",
)

# 关键词以子串方式匹配 tag，覆盖 vla-model / vision-language-navigation /
# world-model-* 等派生标签，避免精确匹配漏掉常见变体
EMBODIED_FM_TAG_KEYWORDS: tuple[str, ...] = (
    "vlm",
    "vln",
    "vla",
    "vlx",
    "world-model",
)


def _check_embodied_fm_crosslink(pages: list[Path], results: dict[str, Any]) -> None:
    """V28: 具身大模型家族概念页交叉链路巡检 V1（信息型，不阻塞 CI）。

    对 frontmatter ``tags`` 含 ``vlm`` / ``vln`` / ``vla`` / ``vlx`` /
    ``world-model``（以子串方式匹配派生标签）的 ``wiki/concepts/*`` 与
    ``wiki/comparisons/*`` 页，检查正文是否回链到「具身大模型分类学选型闭环」
    知识链枢纽页（``embodied-fm-taxonomy-loop`` / ``hub-embodied-foundation-model``）。
    缺失回链作为 INFO 级提示写入 lint 报告，沉淀具身大模型选型闭环知识链的交叉
    链路基线，不计入 lint 失败总数。枢纽页自身豁免。
    """
    for page in pages:
        rel = page.relative_to(REPO_ROOT)
        parts = rel.parts
        if len(parts) < 3 or parts[0] != "wiki" or parts[1] not in ("concepts", "comparisons"):
            continue
        if page.stem in EMBODIED_FM_HUBS:
            continue

        content = _read_page_text(page)
        fm_match = re.match(r"^---\n(.*?)\n---", content, re.DOTALL)
        fm_block = fm_match.group(1) if fm_match else ""
        # tags 既支持列表式（- vla），也支持内联式 [vla, ...]
        tags = _frontmatter_tags(fm_block)
        inline = re.search(r"^tags:\s*\[([^\]]*)\]", fm_block, re.MULTILINE)
        if inline:
            tags |= {t.strip().lower() for t in inline.group(1).split(",")}
        if not _tag_keyword_match(tags, EMBODIED_FM_TAG_KEYWORDS):
            continue

        if not any(hub in content for hub in EMBODIED_FM_HUBS):
            results["embodied_fm_crosslink"].append(str(rel))


EVAL_BENCHMARK_HUBS: tuple[str, ...] = (
    "embodied-eval-benchmark-selection-loop",
    "hub-embodied-eval-benchmark",
)

# 关键词以子串方式匹配 tag，覆盖 benchmark-suite / policy-evaluation /
# eval-* 等派生标签，避免精确匹配漏掉常见变体
EVAL_BENCHMARK_TAG_KEYWORDS: tuple[str, ...] = (
    "benchmark",
    "evaluation",
)


def _check_eval_benchmark_crosslink(pages: list[Path], results: dict[str, Any]) -> None:
    """V29: 具身大模型评测基准页交叉链路巡检 V1（信息型，不阻塞 CI）。

    对 frontmatter ``tags`` 含 ``benchmark`` / ``evaluation``（以子串方式匹配
    派生标签）的 ``wiki/entities/*`` / ``wiki/comparisons/*`` / ``wiki/concepts/*``
    页，检查正文是否回链到「具身大模型评测基准选型闭环」知识链枢纽页
    （``embodied-eval-benchmark-selection-loop`` / ``hub-embodied-eval-benchmark``）。
    缺失回链作为 INFO 级提示写入 lint 报告，沉淀评测基准选型闭环知识链的交叉
    链路基线，不计入 lint 失败总数。枢纽页自身豁免。
    """
    for page in pages:
        rel = page.relative_to(REPO_ROOT)
        parts = rel.parts
        if (
            len(parts) < 3
            or parts[0] != "wiki"
            or parts[1] not in ("entities", "comparisons", "concepts")
        ):
            continue
        if page.stem in EVAL_BENCHMARK_HUBS:
            continue

        content = _read_page_text(page)
        fm_match = re.match(r"^---\n(.*?)\n---", content, re.DOTALL)
        fm_block = fm_match.group(1) if fm_match else ""
        # tags 既支持列表式（- benchmark），也支持内联式 [benchmark, ...]
        tags = _frontmatter_tags(fm_block)
        inline = re.search(r"^tags:\s*\[([^\]]*)\]", fm_block, re.MULTILINE)
        if inline:
            tags |= {t.strip().lower() for t in inline.group(1).split(",")}
        if not _tag_keyword_match(tags, EVAL_BENCHMARK_TAG_KEYWORDS):
            continue

        # SPU 等 ai-for-science 基准评估湿实验结果预测，通用语言模型/自动科研/CAD
        # 评测基准（language-model / ai-auto-research / autoresearch / cad）也非具身闭环任务。
        # EEG 信号解码基准也沿用独立评测协议。
        # 已归各自评测链的非具身基准无需强连具身枢纽；同时带机器人/具身领域标签
        # 的跨域基准仍检查，避免漏掉实验室机器人或脑机接口控制任务。
        non_embodied_markers = (
            "ai-for-science",
            "language-model",
            "ai-auto-research",
            "autoresearch",
            "cad",
            "eeg",
        )
        embodied_domain_keywords = (
            "robot",
            "embodied",
            "vla",
            "vln",
            "navigation",
            "manipulation",
            "locomotion",
            "humanoid",
            "sim2real",
            "dexterous",
        )
        if any(m in tags for m in non_embodied_markers) and not _tag_keyword_match(
            tags, embodied_domain_keywords
        ):
            continue

        if not any(hub in content for hub in EVAL_BENCHMARK_HUBS):
            results["eval_benchmark_crosslink"].append(str(rel))


ACTUATOR_DRIVE_CHAIN_HUBS: tuple[str, ...] = (
    "actuator-drive-chain-selection-loop",
    "hub-actuator-drive-chain",
)

# 关键词以子串方式匹配 tag，覆盖 actuator-modeling / eda-tool / foc-driver
# 等派生标签，避免精确匹配漏掉常见变体
ACTUATOR_DRIVE_CHAIN_TAG_KEYWORDS: tuple[str, ...] = (
    "actuator",
    "eda",
    "foc",
)


def _check_actuator_drive_chain_crosslink(pages: list[Path], results: dict[str, Any]) -> None:
    """V30: 执行器驱动链页交叉链路巡检 V1（信息型，不阻塞 CI）。

    对 frontmatter ``tags`` 含 ``actuator`` / ``eda`` / ``foc``（以子串方式匹配
    派生标签）的 ``wiki/entities/*`` / ``wiki/comparisons/*`` / ``wiki/concepts/*``
    页，检查正文是否回链到「执行器驱动链选型闭环」知识链枢纽页
    （``actuator-drive-chain-selection-loop`` / ``hub-actuator-drive-chain``）。
    缺失回链作为 INFO 级提示写入 lint 报告，沉淀执行器驱动链选型闭环知识链的
    交叉链路基线，不计入 lint 失败总数。枢纽页自身豁免。
    """
    for page in pages:
        rel = page.relative_to(REPO_ROOT)
        parts = rel.parts
        if (
            len(parts) < 3
            or parts[0] != "wiki"
            or parts[1] not in ("entities", "comparisons", "concepts")
        ):
            continue
        if page.stem in ACTUATOR_DRIVE_CHAIN_HUBS:
            continue

        content = _read_page_text(page)
        fm_match = re.match(r"^---\n(.*?)\n---", content, re.DOTALL)
        fm_block = fm_match.group(1) if fm_match else ""
        # tags 既支持列表式（- actuator），也支持内联式 [actuator, ...]
        tags = _frontmatter_tags(fm_block)
        inline = re.search(r"^tags:\s*\[([^\]]*)\]", fm_block, re.MULTILINE)
        if inline:
            tags |= {t.strip().lower() for t in inline.group(1).split(",")}
        if not _tag_keyword_match(tags, ACTUATOR_DRIVE_CHAIN_TAG_KEYWORDS):
            continue

        if not any(hub in content for hub in ACTUATOR_DRIVE_CHAIN_HUBS):
            results["actuator_drive_chain_crosslink"].append(str(rel))


PERCEPTION_STACK_HUBS: tuple[str, ...] = (
    "robot-perception-stack-selection-loop",
    "hub-perception-stack",
)

# 关键词以连字符 token 前缀方式匹配 tag，覆盖 object-detection / instance-segmentation
# / semantic-mapping / promptable-segmentation 等派生标签，避免裸子串误判
PERCEPTION_STACK_TAG_KEYWORDS: tuple[str, ...] = (
    "detection",
    "segmentation",
    "perception",
    "semantic",
)


def _check_perception_stack_crosslink(pages: list[Path], results: dict[str, Any]) -> None:
    """V31: 感知栈页交叉链路巡检 V1（信息型，不阻塞 CI）。

    对 frontmatter ``tags`` 含 ``detection`` / ``segmentation`` / ``perception`` /
    ``semantic``(-mapping)（以连字符 token 前缀方式匹配派生标签）的
    ``wiki/entities/*`` / ``wiki/comparisons/*`` / ``wiki/concepts/*`` /
    ``wiki/methods/*`` 页，检查正文是否回链到「机器人视觉感知栈选型闭环」知识链枢纽页
    （``robot-perception-stack-selection-loop`` / ``hub-perception-stack``）。
    缺失回链作为 INFO 级提示写入 lint 报告，沉淀机器人视觉感知栈选型闭环知识链的
    交叉链路基线，不计入 lint 失败总数。枢纽页自身豁免。
    """
    for page in pages:
        rel = page.relative_to(REPO_ROOT)
        parts = rel.parts
        if (
            len(parts) < 3
            or parts[0] != "wiki"
            or parts[1] not in ("entities", "comparisons", "concepts", "methods")
        ):
            continue
        if page.stem in PERCEPTION_STACK_HUBS:
            continue

        content = _read_page_text(page)
        fm_match = re.match(r"^---\n(.*?)\n---", content, re.DOTALL)
        fm_block = fm_match.group(1) if fm_match else ""
        # tags 既支持列表式（- object-detection），也支持内联式 [object-detection, ...]
        tags = _frontmatter_tags(fm_block)
        inline = re.search(r"^tags:\s*\[([^\]]*)\]", fm_block, re.MULTILINE)
        if inline:
            tags |= {t.strip().lower() for t in inline.group(1).split(",")}
        if not _tag_keyword_match(tags, PERCEPTION_STACK_TAG_KEYWORDS):
            continue

        if not any(hub in content for hub in PERCEPTION_STACK_HUBS):
            results["perception_stack_crosslink"].append(str(rel))


def _has_repository_owner(content: str) -> bool:
    """A repo detail may cite its actual upstream owner, not invent an institution."""
    fm, _ = parse_raw_frontmatter(content)
    owner = re.search(r"^repository_owner: ([A-Za-z0-9][A-Za-z0-9-]{0,38})$", fm, re.M)
    code = re.search(r"^code: https://github\.com/([A-Za-z0-9-]+)/[A-Za-z0-9_.-]+$", fm, re.M)
    return bool(owner and code and owner[1].casefold() == code[1].casefold())


def _check_tool_institutions(pages: list[Path], results: dict[str, Any]) -> None:
    """entities/ 软件工具页须能派生至少一个所属机构（见 schema/institutions.json）。"""
    from bump_institution_tags import (
        INSTITUTIONS_PATH,
        _build_alias_map,
        _derive_institutions,
        _load_registry,
        _parse_frontmatter_list,
        is_tool_entity,
    )

    alias_map = _build_alias_map(_load_registry(INSTITUTIONS_PATH))
    for page in pages:
        rel = page.relative_to(REPO_ROOT)
        parts = rel.parts
        if len(parts) < 2 or parts[0] != "wiki" or parts[1] != "entities":
            continue
        content = _read_page_text(page)
        tags = _parse_frontmatter_list(content, "tags")
        if not is_tool_entity(rel.as_posix(), tags):
            continue
        if not _derive_institutions(content, alias_map) and not (
            "repo" in tags and _has_repository_owner(content)
        ):
            results["tool_missing_institution"].append(str(rel))


def _check_frontmatter_topic(pages: list[Path], results: dict[str, Any]) -> None:
    """frontmatter `topic:` 须为 schema/topics.json 已登记的 id，且最多 2 个（主 + 次）。"""
    from generate_link_graph import MAX_NODE_TOPICS, TOPIC_BY_ID, parse_frontmatter_topics

    for page in pages:
        topics = parse_frontmatter_topics(_read_page_text(page))
        unknown = [tid for tid in topics if tid not in TOPIC_BY_ID]
        if unknown or len(topics) > MAX_NODE_TOPICS:
            results["invalid_topic"].append(f"{page.relative_to(REPO_ROOT)} （topic: {topics}）")


def _check_entities_outgoing(
    pages: list[Path],
    results: dict[str, Any],
    grandfathered: set[str] | None = None,
) -> None:
    """校验 entities/ 出边（methods/tasks ≥ 2）；基线内历史页记信息型，新增页阻塞 CI。"""
    if grandfathered is None:
        baseline = _load_legacy_baseline()
        if baseline is None:
            return
        grandfathered = baseline["entity_missing_outgoing"]
    for page in pages:
        if page.name.lower() in ("readme.md", "index.md"):
            continue
        rel = page.relative_to(REPO_ROOT)
        parts = rel.parts
        if len(parts) < 2 or parts[0] != "wiki" or parts[1] != "entities":
            continue
        content = _read_page_text(page)
        tmp: dict[str, Any] = {"entity_missing_outgoing": []}
        _check_entity_page(page, rel, content, tmp)
        if not tmp["entity_missing_outgoing"]:
            continue
        rel_norm = str(rel).replace("\\", "/")
        if rel_norm in grandfathered:
            results["entity_missing_outgoing_legacy"].extend(tmp["entity_missing_outgoing"])
        else:
            results["entity_missing_outgoing"].extend(tmp["entity_missing_outgoing"])


def _check_methods_entities(pages: list[Path], results: dict[str, Any]) -> None:
    """methods/ 页面结构检查。"""
    for page in pages:
        rel = page.relative_to(REPO_ROOT)
        parts = rel.parts
        if len(parts) < 2 or parts[0] != "wiki" or parts[1] != "methods":
            continue
        content = _read_page_text(page)
        _check_method_page(page, rel, content, results)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def coverage_stats(results: dict[str, Any]) -> dict[str, int]:
    """从 lint 结果提取 Sources 覆盖率，供 home-stats / preflight 复用。"""
    covered = int(results.get("_ingest_covered", 0))
    total = int(results.get("_ingest_total", 0))
    percent = round(covered / total * 100) if total else 0
    return {"covered": covered, "total": total, "percent": percent}


def compute_ingest_coverage() -> dict[str, int]:
    """轻量级计算 wiki 页面的 Sources 覆盖率（与 coverage_stats(lint()) 同口径）。"""
    covered = 0
    total = 0
    for page in get_wiki_pages():
        is_meta_page = page.name.lower() in ("readme.md", "index.md")
        if not is_meta_page:
            total += 1
            if has_source_reference(_read_page_text(page)):
                covered += 1
    percent = round(covered / total * 100) if total else 0
    return {"covered": covered, "total": total, "percent": percent}


def save_lint_report(results: dict[str, Any], report_path: Path | None = None) -> Path:
    """将 format_report 写入 exports/lint-report.md。"""
    target = report_path or (REPO_ROOT / "exports" / "lint-report.md")
    target.parent.mkdir(exist_ok=True)
    report = format_report(results)
    target.write_text("# Wiki 健康报告\n\n" + report, encoding="utf-8")
    return target


def lint() -> dict[str, Any]:
    pages = get_wiki_pages()
    page_set = {p.resolve() for p in pages}
    results = _empty_results()

    with _page_read_cache():
        baseline = _load_legacy_baseline()
        inbound, broken_links = _build_link_index(pages, page_set)
        _check_per_page(pages, inbound, broken_links, results, baseline=baseline)
        _check_missing_concepts(pages, results)
        _check_missing_concept_pages(pages, results)
        _check_sources_health(results)
        _check_contradictions(pages, results)
        _check_frontmatter(pages, results, require_status=baseline is not None)
        _check_original_reading(pages, results)
        _check_log_activity(results)
        _check_query_format(pages, results)
        _check_formalizations(pages, results)
        _check_readme_badges(results)
        _check_graph_orphans(results)
        _check_methods_entities(pages, results)
        if baseline is not None:
            _check_entities_outgoing(pages, results, baseline["entity_missing_outgoing"])
        _check_methods_without_practitioner_query(pages, inbound, results)
        _check_paper_entity_metadata(pages, results)
        _check_duplicate_arxiv(pages, results)
        results["duplicate_project_nodes"] = check_project_nodes(REPO_ROOT)
        _check_dataset_entity_metadata(pages, results)
        _check_stale_claims(pages, results)
        _check_physics_concept_crosslink(pages, results)
        _check_contact_control_crosslink(pages, results)
        _check_embodied_fm_crosslink(pages, results)
        _check_eval_benchmark_crosslink(pages, results)
        _check_actuator_drive_chain_crosslink(pages, results)
        _check_perception_stack_crosslink(pages, results)
        _check_tool_institutions(pages, results)
        _check_frontmatter_topic(pages, results)

    return results


def _failing_total(results: dict[str, Any]) -> int:
    """计入 lint 失败的问题总数：排除内部统计键与信息型预警键。"""
    return sum(
        len(v) for k, v in results.items() if not k.startswith("_") and k not in INFO_ONLY_KEYS
    )


def _info_total(results: dict[str, Any]) -> int:
    """信息型预警总数（不阻塞 CI）。

    ``paper_missing_conclusions`` 历史 backlog 可能数百条，按 **1 个桶** 计入总数，
    避免每次 lint 摘要被刷成「另含 800+ 条」；明细仍在报告中截断列出。
    """
    total = 0
    for k in INFO_ONLY_KEYS:
        items = results.get(k, [])
        if k in ("paper_missing_conclusions", "entity_missing_outgoing_legacy"):
            total += 1 if items else 0
        else:
            total += len(items)
    return total


def format_report(results: dict[str, Any]) -> str:
    today = date.today().isoformat()
    lines = [f"## [{today}] lint | health-check | 自动化 wiki 健康检查", ""]

    failing = _failing_total(results)
    info = _info_total(results)
    lines.append(f"共发现 **{failing}** 个问题（另含 **{info}** 条信息型预警）：")
    lines.append("")

    sections = [
        ("orphan_pages", "孤儿页（无入链）", "⚠️"),
        ("missing_related", "缺少关联页面区块", "⚠️"),
        ("missing_sources", "缺少参考来源区块", "⚠️"),
        (
            "missing_abbrev_glossary_new",
            "新增页面缺少「英文缩写速查」区块（非历史基线页面阻塞 CI）",
            "❌",
        ),
        (
            "missing_abbrev_glossary",
            "缺少「英文缩写速查」区块（历史信息型 backlog；非基线新增页见上）",
            "💡",
        ),
        (
            "abbrev_glossary_wrong_order",
            "英文缩写速查位置错误（应在「一句话定义」之后、「为什么重要」之前）",
            "❌",
        ),
        ("broken_links", "断链（内链目标不存在）", "❌"),
        ("invalid_filenames", "Wiki 文件名不符合小写 ASCII kebab-case 规范", "❌"),
        ("wikilink_syntax", "禁止的 [[...]] wikilink 写法（请用标准 Markdown）", "❌"),
        ("mermaid_placeholder_fences", "Mermaid 围栏仍为占位符（图表不会渲染）", "❌"),
        (
            "unclosed_autolinks",
            "未闭合的 <https://...> 自动链接（表格/列表行缺少结尾 >）",
            "❌",
        ),
        ("broken_source_refs", "引用了不存在的 sources/ 文件", "❌"),
        (
            "duplicate_arxiv",
            "同一 frontmatter arxiv ID 出现在多个页面（一篇论文只允许一个 canonical 节点）",
            "❌",
        ),
        ("sources_orphans", "Sources 孤儿（sources/papers 死链）", "❌"),
        (
            "duplicate_project_nodes",
            "项目身份重复或元数据无效（论文 / 项目页 / 官方源码须统一节点）",
            "❌",
        ),
        ("stale_pages", "陈旧页面（sources 比 wiki 新，建议 review）", "⚠️"),
        ("outdated_pages", "可能过期（updated: 距今 > 180 天）", "⚠️"),
        ("contradictions", "潜在矛盾（跨页面相反定性描述）", "⚠️"),
        ("stub_pages", "空壳页面（< 200 字）", "⚠️"),
        ("missing_pages", "频繁提及但缺少 wiki 页面的概念", "💡"),
        (
            "missing_concept_pages",
            "多页以加粗/反引号高频引用但缺独立 concepts/methods/formalizations 页（信息型，不阻塞 CI）",
            "💡",
        ),
        ("missing_type", "Frontmatter 缺少 type 字段", "⚠️"),
        ("invalid_status", "Frontmatter status 不在 stub / draft / complete", "⚠️"),
        ("invalid_original", "Frontmatter original 无效（须指向带通读字段的 sources/ 归档）", "⚠️"),
        ("log_inactive", "知识库活跃度警告（git / log.md）", "⚠️"),
        ("missing_summary", "缺少摘要字段（summary/description）", "⚠️"),
        ("query_format", "Query 页面格式不完整（缺 Query 产物/参考来源/关联页面）", "⚠️"),
        ("formalization_no_formula", "Formalization 页面缺少公式块", "⚠️"),
        ("formalization_unexplained_vars", "Formalization 公式变量缺少正文物理含义解释", "⚠️"),
        ("readme_badge", "README checklist 链接版本不一致", "⚠️"),
        ("orphan_count", "图谱孤儿节点预警（graph-stats.json）", "⚠️"),
        ("method_missing_link", "Methods 页面缺少 Formalization/Concept 链接", "⚠️"),
        ("method_missing_sections", "Methods 页面缺少主要路线区块", "⚠️"),
        (
            "entity_missing_outgoing",
            "新增 Entities 页面缺少 Methods/Tasks 关联出边（≥2，阻塞 CI）",
            "❌",
        ),
        (
            "entity_missing_outgoing_legacy",
            "Entities 历史页面缺少 Methods/Tasks 关联出边（信息型基线）",
            "💡",
        ),
        ("tool_missing_institution", "工具实体缺少所属机构或可核对的仓库所有者", "❌"),
        ("invalid_topic", "frontmatter topic 非法（不在 schema/topics.json 或超过 2 个）", "❌"),
        (
            "methods_without_practitioner_query",
            "高频引用 methods/ 缺 queries/ 或 comparisons/ 落地（信息型，不阻塞 CI）",
            "💡",
        ),
        (
            "paper_missing_source_meta",
            "paper-* 实体 frontmatter 缺 arxiv/venue/code 来源键（信息型，不阻塞 CI）",
            "💡",
        ),
        (
            "paper_missing_three_sections",
            "paper-* 实体正文缺「方法/评测/对比」三段式（信息型，不阻塞 CI）",
            "💡",
        ),
        (
            "paper_missing_conclusions",
            "paper-* 实体缺「结论」章节（信息型；后续 ingest 必做）",
            "💡",
        ),
        (
            "dataset_missing_metadata",
            "dataset 实体正文缺「规模/模态/许可证/重定向就绪度」速查维度（信息型，不阻塞 CI）",
            "💡",
        ),
        (
            "stale_claims",
            "陈旧声明（含绝对化措辞但同主题有更晚更新页，建议复核；信息型，不阻塞 CI）",
            "💡",
        ),
        (
            "physics_concept_crosslink",
            "动力学/仿真/物理概念页缺回链「仿真物理保真度」知识链枢纽（信息型，不阻塞 CI）",
            "💡",
        ),
        (
            "contact_control_crosslink",
            "接触/力控/阻抗/触觉概念页缺回链「接触力旋量闭环」知识链枢纽（信息型，不阻塞 CI）",
            "💡",
        ),
        (
            "embodied_fm_crosslink",
            "VLM/VLN/VLA/VLX/World-Model 家族概念/对比页缺回链「具身大模型分类学选型闭环」知识链枢纽（信息型，不阻塞 CI）",
            "💡",
        ),
        (
            "eval_benchmark_crosslink",
            "benchmark/evaluation 实体/对比/概念页缺回链「具身大模型评测基准选型闭环」知识链枢纽（信息型，不阻塞 CI）",
            "💡",
        ),
        (
            "actuator_drive_chain_crosslink",
            "actuator/eda/foc 实体/对比/概念页缺回链「执行器驱动链选型闭环」知识链枢纽（信息型，不阻塞 CI）",
            "💡",
        ),
        (
            "perception_stack_crosslink",
            "detection/segmentation/perception/semantic-mapping 实体/对比/概念/方法页缺回链「机器人视觉感知栈选型闭环」知识链枢纽（信息型，不阻塞 CI）",
            "💡",
        ),
    ]

    for key, label, icon in sections:
        items = results[key]
        lines.append(f"### {icon} {label}（{len(items)} 个）")
        if items:
            # 历史 paper-* 缺「结论」可能数百条：报告只展示前 15 条，避免刷屏
            display = items
            extra = 0
            if (
                key in ("paper_missing_conclusions", "entity_missing_outgoing_legacy")
                and len(items) > 15
            ):
                display = items[:15]
                extra = len(items) - 15
            for item in display:
                lines.append(f"- {item}")
            if extra:
                msg = (
                    "历史 backlog；新建 / 大幅改写的 paper-* 必须含 `## 结论`"
                    if key == "paper_missing_conclusions"
                    else "历史基线；新增 entities/* 须至少含 2 个指向 methods/tasks 的出边"
                )
                lines.append(f"- … 另有 {extra} 个（{msg}）")
        else:
            lines.append("- 无")
        lines.append("")

    covered = results.get("_ingest_covered", 0)
    total = results.get("_ingest_total", 0)
    pct = round(covered / total * 100) if total else 0
    lines.append(f"📊 Sources 覆盖率：{covered}/{total} ({pct}%) wiki/entity 页有 ingest 来源")
    lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Robotics_Notebooks wiki lint 检查")
    parser.add_argument(
        "--write-log",
        action="store_true",
        help="将结果写入 log.d/ 碎片（叙事层；与 append_log 一致，main 上自动并入 log.md）",
    )
    parser.add_argument(
        "--report", action="store_true", help="将 markdown 健康报告保存到 exports/lint-report.md"
    )
    args = parser.parse_args()

    print("正在扫描 wiki/ 目录...")
    results = lint()
    report = format_report(results)

    print(report)

    total = _failing_total(results)
    info = _info_total(results)
    if total == 0:
        if info:
            print(f"✅ 所有检查通过！（另含 {info} 条信息型预警，不阻塞 CI）")
        else:
            print("✅ 所有检查通过！")
    else:
        print(f"⚠️  共发现 {total} 个问题，请参考上方报告处理。")

    if args.write_log:
        from log_md import write_log_fragment

        path = write_log_fragment(report + "\n", "lint")
        print(f"\n已将报告写入日志碎片 {path}（合入 main 后自动并入 log.md）")

    if args.report:
        exports_dir = REPO_ROOT / "exports"
        exports_dir.mkdir(exist_ok=True)
        report_path = exports_dir / "lint-report.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("# Wiki 健康报告\n\n")
            f.write(report)
        print(f"\n已将健康报告保存到 {report_path}")

    if total > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
