"""作者本人自荐视角（视角 B）宣传短视频 v3（按 README GIF 使用流程重构）脚本与试听文案定义。

严格保证「语音口播」与「屏幕字幕」同源逐字对齐：
每幕通过 `clauses` 定义单一事实源，每个分句同时给出 TTS 朗读串（speak）与屏幕显示串（display），
并由 `build_audio.py` 结合 edge-tts 的 WordBoundary 词级时间戳将每条分句精准锁定到真实语音起止时间。

所有动态数量均以仓库真实统计（2026-12-03：8,738 节点 / 79,178 互链 / 34 纵深路线 / 39 公司 / 7 实验室 / 928+ Stars）为下界，
统一采用「大概数字 +」表达，适配网站持续日更演进。
"""

# 试听片段统一使用的开场钩子（约 11–13 秒），便于公平对比不同音色与配音引擎。
AUDITION_TEXT = (
    "想学机器人，却不知道该先学运动控制、强化学习，"
    "还是直接冲 V L A 和世界模型？"
    "我开源了一个机器人全栈知识库——Robotics Notebooks，"
    "把八千七百多个知识点、七万九千多条技术关联，做成了一张可交互的 3D 知识图谱。"
)

# Kokoro（espeak cmn）对英文词组略敏感；给 Kokoro 传音素更自然的拼写，显示字幕仍保持原样。
AUDITION_TEXT_KOKORO = (
    "想学机器人，却不知道该先学运动控制、强化学习，"
    "还是直接冲 V L A 和世界模型？"
    "我开源了一个机器人全栈知识库——Robotics Notebooks，"
    "把八千七百多个知识点、七万九千多条技术关联，做成了一张可交互的 3 D 知识图谱。"
)

AUDITION_SUBTITLE = (
    "想学机器人，却不知道该先学运动控制、强化学习，还是直接冲 VLA 和世界模型？\n"
    "我开源了一个机器人全栈知识库——Robotics_Notebooks，把 8,700+ 知识点、79,000+ 技术关联，做成了一张可交互的 3D 知识图谱。"
)

REPO_FACTS = {
    "nodes": 8700,
    "nodes_label": "8,700+",
    "edges": 79000,
    "edges_label": "79,000+",
    "coverage_percent": 100,
    "main_routes": 1,
    "depth_routes": 30,
    "depth_routes_label": "30+",
    "communities": 20,
    "companies": 35,
    "companies_label": "35+",
    "labs": 7,
    "labs_label": "7+",
    "stars": 900,
    "stars_label": "900+",
    "license": "MIT",
    "repo": "ImChong/Robotics_Notebooks",
    "site_url": "https://imchong.github.io/Robotics_Notebooks/",
}

# 6 幕完整竖屏短视频脚本（v3：单一事实源 clauses -> 语音/字幕严格逐字对应）
RAW_SCENES = [
    {
        "id": "s1_hook_home",
        "title": "01 · 痛点开场与首页入口",
        "target_window": "0s - 17s",
        "clauses": [
            {"speak": "想学机器人，", "display": "想学机器人"},
            {"speak": "却不知道该先学运动控制、强化学习，", "display": "却不知道该先学运动控制、强化学习"},
            {"speak": "还是直接冲 V L A 和世界模型？", "display": "还是直接冲 VLA 和世界模型？"},
            {"speak": "我开源了机器人全栈知识库 ", "display": "我开源了机器人全栈知识库"},
            {"speak": "Robotics Notebooks——", "display": "Robotics_Notebooks"},
            {"speak": "八千七百多个知识节点、", "display": "8,700 多个知识节点"},
            {"speak": "七万九千多条互链，", "display": "79,000 多条互链"},
            {"speak": "百分之百带一手文献溯源，", "display": "100% 带一手文献溯源"},
            {"speak": "带你看一遍怎么直接上手用。", "display": "带你看一遍怎么直接上手用"},
        ],
        "visual": "前 2.5s colorize 3D 地形黑白旋焦扫色开场 → 切入实时首页 Hero（紧凑 KPI 条 + TOP-50 枢纽预览）→ 光标移向顶部『知识检索』。",
        "on_screen_badges": ["8,700+ 知识节点", "79,000+ 技术互链", "100% 一手文献溯源"],
    },
    {
        "id": "s2_step1_search",
        "title": "02 · 第一步：首页站内秒搜",
        "target_window": "17s - 29s",
        "clauses": [
            {"speak": "第一步，进首页直接点『知识检索』，", "display": "第一步，进首页直接点「知识检索」"},
            {"speak": "输入关键词——比如搜 V L A，", "display": "输入关键词——比如搜 VLA"},
            {"speak": "站内离线索引毫秒级匹配出", "display": "站内离线索引毫秒级匹配出"},
            {"speak": "综述、方法页和论文卡片，", "display": "综述、方法页和论文卡片"},
            {"speak": "还能按技术社区筛选。", "display": "还能按技术社区筛选"},
        ],
        "visual": "实录点击首页『知识检索』→ 平滑滚到搜索区 → 逐字键入 VLA → 实时弹出精确匹配卡片与社区标签。",
        "on_screen_badges": ["STEP 1/4 · 首页秒搜", "输入 VLA 实时匹配", "20 个社区精准筛选"],
    },
    {
        "id": "s3_step2_qa",
        "title": "03 · 第二步：AI 问答与原文摘录",
        "target_window": "29s - 43s",
        "clauses": [
            {"speak": "第二步，点右下角打开『知识问答』，", "display": "第二步，点右下角打开「知识问答」"},
            {"speak": "直接提问或者点一个示例问题，", "display": "直接提问或者点一个示例问题"},
            {"speak": "比如『V L A 模型与传统控制怎么配合』；", "display": "比如「VLA 模型与传统控制怎么配合」"},
            {"speak": "回答基于站内知识生成，", "display": "回答基于站内知识生成"},
            {"speak": "点开『显示摘录』就能核对原文段落，", "display": "点开「显示摘录」就能核对原文段落"},
            {"speak": "一键直达来源知识页。", "display": "一键直达来源知识页"},
        ],
        "visual": "实录点击右下角聊天按钮 → 展开知识问答抽屉 → 点击示例题『VLA 模型与传统控制怎么配合？』→ 点击『显示摘录』展开原文并悬停来源链接。",
        "on_screen_badges": ["STEP 2/4 · AI 引用问答", "点击「显示摘录」核对原文", "一键直达来源知识页"],
    },
    {
        "id": "s4_step3_graph",
        "title": "04 · 第三步：2D 定位 → 3D 地形图谱",
        "target_window": "43s - 66s",
        "clauses": [
            {"speak": "第三步，打开完整知识图谱：", "display": "第三步，打开完整知识图谱"},
            {"speak": "在 2 D 图谱里，颜色区分 20 个技术社区；", "display": "在 2D 图谱里，颜色区分 20 个技术社区"},
            {"speak": "搜索 V L A 就能瞬间定位核心节点，", "display": "搜索 VLA 就能瞬间定位核心节点"},
            {"speak": "悬停看简介，", "display": "悬停看简介"},
            {"speak": "点开右侧详情栏就能看连接数和相邻论文。", "display": "点开右侧详情栏就能看连接数和相邻论文"},
            {"speak": "再点顶部一键切到 3 D 地形——", "display": "再点顶部一键切到 3D 地形", "marker": "3d_switch"},
            {"speak": "山峰越高代表越核心，", "display": "山峰越高代表越核心"},
            {"speak": "拖动空白处自由旋转，", "display": "拖动空白处自由旋转"},
            {"speak": "滚轮放大就能逐峰探索。", "display": "滚轮放大就能逐峰探索"},
        ],
        "visual": "实录 graph.html 完整流程：2D 彩色 20 社区 → 左上搜 VLA 定位枢纽 → 悬停简介卡 → 点击展开详情侧栏 → 顶部切换 3D 地形旋转并滚轮放大山峰。",
        "on_screen_badges": ["STEP 3/4 · 2D 搜节点开侧栏", "一键切 3D 地形山峰", "拖动旋转 / 滚轮放大"],
    },
    {
        "id": "s5_step4_deepdive",
        "title": "05 · 第四步：纵深路线、论文与公司对标",
        "target_window": "66s - 86s",
        "clauses": [
            {"speak": "想系统推进，从首页点『探索入口』，", "display": "想系统推进，从首页点「探索入口」"},
            {"speak": "既能进全栈主路线，", "display": "既能进全栈主路线"},
            {"speak": "也能在『更多路线』里展开或搜索", "display": "也能在「更多路线」里展开或搜索"},
            {"speak": "三十多条纵深路线，按方向一键直达；", "display": "30 多条纵深路线，按方向一键直达"},
            {"speak": "点进论文页，配齐了架构流程图", "display": "点进论文页，配齐了架构流程图", "marker": "beat2"},
            {"speak": "和源码运行时序图；", "display": "和源码运行时序图"},
            {"speak": "站里还整理了三十多家机器人公司", "display": "站里还整理了 30 多家机器人公司", "marker": "beat3"},
            {"speak": "和多所顶级实验室的技术路线对比。", "display": "和多所顶级实验室的技术路线对比"},
        ],
        "visual": "三段实录快切：① 首页点击『探索入口』→ 展开『更多路线』30+ 纵深路线并点进 VLA 纵深路线；② detail.html π₀ 论文 Mermaid 架构图与源码时序图滚动；③ company.html 公司与实验室路线切换。",
        "on_screen_badges": ["STEP 4/4 · 探索入口 → 更多路线", "论文架构图 + 源码时序图", "35+ 家公司 & 7+ 实验室"],
    },
    {
        "id": "s6_cta",
        "title": "06 · 开源入口与收藏",
        "target_window": "86s - 100s",
        "clauses": [
            {"speak": "项目采用 M I T 协议完全开源免费，", "display": "项目采用 MIT 协议完全开源免费"},
            {"speak": "打开网页就能用，也在持续更新。", "display": "打开网页就能用，也在持续更新"},
            {"speak": "GitHub 搜 Robotics Notebooks，", "display": "GitHub 搜 Robotics_Notebooks"},
            {"speak": "欢迎先收藏当全栈地图查，", "display": "欢迎先收藏当全栈地图查"},
            {"speak": "也欢迎点个 Star 一起完善。", "display": "也欢迎点个 Star 一起完善"},
        ],
        "visual": "居中对称高对比入口卡（官方描边 SVG Logo、GitHub 仓库名、GitHub Pages 网址、900+ Stars 徽标）。",
        "on_screen_badges": ["MIT 开源免费", "900+ GitHub Stars", "欢迎收藏与 Star 共建"],
    },
]

def gemini_speak_text(clauses: list[dict]) -> str:
    """将面向 edge-tts 的字母分词空格还原为适合 Gemini TTS 的自然中英混读文本。"""
    raw = "".join(c["speak"] for c in clauses)
    return (
        raw.replace("V L A", "VLA")
        .replace("2 D", "2D")
        .replace("3 D", "3D")
        .replace("M I T", "MIT")
    )


SCENES = [
    {
        **scene,
        "narration": "".join(c["speak"] for c in scene["clauses"]),
        "narration_gemini": gemini_speak_text(scene["clauses"]),
        "subtitle": "\n".join(c["display"] for c in scene["clauses"]),
    }
    for scene in RAW_SCENES
]
