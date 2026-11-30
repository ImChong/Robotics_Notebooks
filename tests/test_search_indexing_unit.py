import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from search_indexing import (
    extract_summary,
    extract_title,
    parse_frontmatter,
    strip_frontmatter,
    tokenize_text,
)
from search_wiki import _filter_doc, _find_matched_lines


class TestSearchIndexingUnit(unittest.TestCase):
    def test_parse_frontmatter_empty(self):
        self.assertEqual(parse_frontmatter(""), {})

    def test_parse_frontmatter_no_delimiter(self):
        self.assertEqual(parse_frontmatter("title: Hello\nNo frontmatter here"), {})

    def test_parse_frontmatter_incomplete(self):
        self.assertEqual(parse_frontmatter("---\ntitle: Hello\n"), {})

    def test_parse_frontmatter_basic(self):
        content = "---\ntitle: Test\nauthor: Jules\n---\nBody content"
        expected = {"title": "Test", "author": "Jules"}
        self.assertEqual(parse_frontmatter(content), expected)

    def test_parse_frontmatter_list(self):
        content = "---\ntags: [robotics, control, ai]\n---\n"
        expected = {"tags": ["robotics", "control", "ai"]}
        self.assertEqual(parse_frontmatter(content), expected)

    def test_parse_frontmatter_list_with_quotes(self):
        content = "---\ntags: [\"robotics\", 'control', ai]\n---\n"
        expected = {"tags": ["robotics", "control", "ai"]}
        self.assertEqual(parse_frontmatter(content), expected)

    def test_parse_frontmatter_quoted_value(self):
        content = "---\ntitle: \"Quoted Title\"\ndescription: 'Single Quoted'\n---\n"
        expected = {"title": "Quoted Title", "description": "Single Quoted"}
        self.assertEqual(parse_frontmatter(content), expected)

    def test_parse_frontmatter_comments_and_empty_lines(self):
        content = """---
title: Test
# This is a comment

key: value
---
"""
        expected = {"title": "Test", "key": "value"}
        self.assertEqual(parse_frontmatter(content), expected)

    def test_parse_frontmatter_unescapes_yaml_quotes(self):
        content = '---\nsummary: "ZeroWBC 把\\"教人形机器人做事\\"的重心搬到视频"\n---\n'
        expected = {"summary": 'ZeroWBC 把"教人形机器人做事"的重心搬到视频'}
        self.assertEqual(parse_frontmatter(content), expected)


class TestSearchIndexingText(unittest.TestCase):
    def test_strip_frontmatter_removes_block(self) -> None:
        raw = "---\ntitle: X\n---\n\n# Body\n"
        self.assertTrue(strip_frontmatter(raw).lstrip().startswith("# Body"))

    def test_strip_frontmatter_no_block(self) -> None:
        self.assertEqual(strip_frontmatter("# Only\n"), "# Only\n")

    def test_extract_title(self) -> None:
        self.assertEqual(extract_title("# Title Here\n\nx"), "Title Here")

    def test_extract_title_unescapes_markdown(self) -> None:
        self.assertEqual(extract_title("# A\\* 全局路径规划\n\nx"), "A* 全局路径规划")

    def test_extract_title_fallback(self) -> None:
        self.assertEqual(extract_title("no h1", "fb"), "fb")

    def test_extract_summary_from_frontmatter(self) -> None:
        fm = {"summary": "  from fm  "}
        self.assertEqual(extract_summary("ignored body", fm), "from fm")

    def test_extract_summary_first_paragraph(self) -> None:
        body = "# T\n\nHello  world.\n"
        self.assertEqual(extract_summary(body, {}), "Hello world.")

    def test_extract_summary_cleans_metadata_and_uses_description(self) -> None:
        fm = {"summary": "**首屏导读**：", "description": "**PPO** [策略](ppo.md)"}
        self.assertEqual(extract_summary("ignored", fm), "PPO 策略")

    def test_extract_summary_skips_structure_and_code(self) -> None:
        body = (
            "# 标题\n\n**学习目标**：\n\n\x60\x60\x60mermaid\nflowchart LR\n\x60\x60\x60\n"
            "| 字段 | 内容 |\n\n- **学习** [控制](control.md) 与 \x60RL\x60。\n"
        )
        self.assertEqual(extract_summary(body), "学习 控制 与 RL。")

    def test_extract_summary_roadmap_guide(self) -> None:
        body = (
            "# 感知越障\n\n**首屏导读**：\n\n"
            "- **为谁**：想让机器人看着地形上楼梯、跨障碍、跑酷的人。\n"
            "- **路径**：盲走基线 → 感知与地形表征 → 真机整合。\n"
            "- **纵深路线**：[运动控制](motion-control.md)\n"
        )
        self.assertEqual(
            extract_summary(body),
            "想让机器人看着地形上楼梯、跨障碍、跑酷的人。 盲走基线 → 感知与地形表征 → 真机整合。",
        )

    def test_extract_summary_no_content(self) -> None:
        self.assertEqual(extract_summary("# 标题\n**首屏导读**：\n"), "")

    def test_extract_summary_preserves_technical_symbols(self) -> None:
        self.assertEqual(
            extract_summary(r"A\* 与 ros2_control、$x^2$"), "A* 与 ros2_control、$x^2$"
        )

    def test_tokenize_text_synonym_expansion(self) -> None:
        toks = tokenize_text("强化学习")
        self.assertIn("强化学习", toks)
        self.assertIn("rl", toks)

    def test_tokenize_text_drops_long_cjk_phrases_but_keeps_synonyms_and_bigrams(self) -> None:
        phrase_toks = tokenize_text("端到端机器人策略学习")
        self.assertNotIn("端到端机器人策略学习", phrase_toks)
        self.assertIn("策略", phrase_toks)
        self.assertIn("器", phrase_toks)

        # >4 字但登记在 TOKEN_SYNONYMS 中的专业短语保留整词与英文同义词
        syn_toks = tokenize_text("模型预测控制")
        self.assertIn("模型预测控制", syn_toks)
        self.assertIn("mpc", syn_toks)

        # keep_long_cjk=True 用于人工 alias 与查询串，保留完整长词组
        alias_toks = tokenize_text("机器人学习论文笔记", keep_long_cjk=True)
        self.assertIn("机器人学习论文笔记", alias_toks)


class TestSearchWikiHelpers(unittest.TestCase):
    def test_filter_doc_type(self):
        self.assertTrue(
            _filter_doc({"page_type_l": "concept"}, type_filter_l="concept", tag_filters_l=None)
        )
        self.assertFalse(
            _filter_doc({"page_type_l": "concept"}, type_filter_l="method", tag_filters_l=None)
        )

    def test_filter_doc_tags(self):
        self.assertTrue(
            _filter_doc(
                {"page_tags_l": ["rl", "control"]}, type_filter_l=None, tag_filters_l=["rl"]
            )
        )
        self.assertTrue(
            _filter_doc(
                {"page_tags_l": ["rl", "control"]},
                type_filter_l=None,
                tag_filters_l=["rl", "control"],
            )
        )
        self.assertFalse(
            _filter_doc(
                {"page_tags_l": ["rl", "control"]},
                type_filter_l=None,
                tag_filters_l=["rl", "missing"],
            )
        )

    def test_filter_doc_both(self):
        self.assertTrue(
            _filter_doc(
                {"page_type_l": "concept", "page_tags_l": ["rl"]},
                type_filter_l="concept",
                tag_filters_l=["rl"],
            )
        )
        self.assertFalse(
            _filter_doc(
                {"page_type_l": "concept", "page_tags_l": ["rl"]},
                type_filter_l="method",
                tag_filters_l=["rl"],
            )
        )
        self.assertFalse(
            _filter_doc(
                {"page_type_l": "concept", "page_tags_l": ["rl"]},
                type_filter_l="concept",
                tag_filters_l=["missing"],
            )
        )

    def test_find_matched_lines_no_words(self):
        lines = ["hello world", "test line"]
        lines_lower = [l.lower() for l in lines]
        self.assertEqual(_find_matched_lines(lines, lines_lower, [], 1), [])

    def test_find_matched_lines_match(self):
        lines = ["line 1", "hello world", "line 3", "line 4"]
        lines_lower = [l.lower() for l in lines]
        matches = _find_matched_lines(lines, lines_lower, ["hello"], 1)
        # Expect [(line_num_1_based, [context_lines], match_offset_in_context)]
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0][0], 2)  # line index 1 is line 2
        self.assertEqual(matches[0][1], ["line 1", "hello world", "line 3"])
        self.assertEqual(matches[0][2], 1)

    def test_find_matched_lines_case_insensitive(self):
        lines = ["line 1", "HELLO WORLD", "line 3", "line 4"]
        lines_lower = [l.lower() for l in lines]
        matches = _find_matched_lines(lines, lines_lower, ["hello"], 1)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0][0], 2)
        self.assertEqual(matches[0][1], ["line 1", "HELLO WORLD", "line 3"])
        self.assertEqual(matches[0][2], 1)


if __name__ == "__main__":
    unittest.main()
