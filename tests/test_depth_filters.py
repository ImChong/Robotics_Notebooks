"""Regression tests for docs/depth-filters.js route-view matching."""

from __future__ import annotations

import json
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPTH_FILTERS_JS = ROOT / "docs" / "depth-filters.js"


def _run_depth_filters_node(script: str) -> str:
    """Load depth-filters.js in Node and run a small script; return stdout."""
    prologue = f"""
const fs = require('fs');
const vm = require('vm');
const sandbox = {{ window: {{}} }};
sandbox.window = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync({json.dumps(str(DEPTH_FILTERS_JS))}, 'utf8'), sandbox);
const DF = sandbox.RNDepthFilters;
"""
    proc = subprocess.run(
        ["node", "-e", prologue + script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"node failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
    return proc.stdout


class DepthFiltersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assertTrue(DEPTH_FILTERS_JS.exists(), "docs/depth-filters.js should exist")

    def test_module_exports_expected_api(self):
        out = _run_depth_filters_node(
            """
const keys = ['DEPTH_ORDER','DEPTH_FILTERS','DEPTH_META','matches','segmentHits','nodePathKey','depthsForNode'];
for (const k of keys) {
  if (DF[k] == null) { console.error('missing', k); process.exit(2); }
}
console.log(JSON.stringify({
  orderLen: DF.DEPTH_ORDER.length,
  metaLen: Object.keys(DF.DEPTH_META).length,
  hasLoco: DF.DEPTH_ORDER.includes('loco-manipulation'),
  hasMotionGen: DF.DEPTH_ORDER.includes('motion-generation'),
}));
"""
        )
        data = json.loads(out.strip())
        self.assertGreater(data["orderLen"], 0)
        self.assertEqual(data["orderLen"], data["metaLen"])
        self.assertTrue(data["hasLoco"])
        self.assertTrue(data["hasMotionGen"])

    def test_route_indexes_and_graph_follow_the_same_order(self):
        order = json.loads(
            _run_depth_filters_node(
                """
const keys = DF.DEPTH_ORDER.filter(k => k !== 'motion-control');
for (const key of keys) {
  const id = 'roadmap/depth-' + key + '.md';
  if (DF.DEPTH_META[key].wikiPath !== id || !DF.matches({id}, key)) throw Error(key);
}
console.log(JSON.stringify(keys));
"""
            )
        )
        homepage = (ROOT / "docs/index.html").read_text(encoding="utf-8")
        links = homepage.split('id="homeRouteLinks"')[1].split("</div>")[0]
        self.assertEqual(re.findall(r'id=roadmap-depth-([\w-]+)"', links), order)
        routes = ROOT / "roadmap"
        self.assertCountEqual(order, [p.stem[6:] for p in routes.glob("depth-*.md")])
        for file, heading in [
            (ROOT / "README.md", ""),
            (ROOT / "README.en.md", ""),
            (routes / "README.md", "## 纵深路线"),
            (routes / "motion-control.md", "## 可选纵深"),
        ]:
            section = file.read_text(encoding="utf-8")
            if heading:
                section = section.split(heading, 1)[1].split("\n## ", 1)[0]
            keys = re.findall(r"\]\((?:roadmap/)?depth-([\w-]+)\.md\)", section)
            self.assertEqual(keys, order, file.name)

    def test_shared_experiments_reach_both_downstream_exercises(self):
        roadmap = ROOT / "roadmap"
        for key, tag, consumers in [
            ("state-estimation", "lab-n1", ("classical-control", "rl-locomotion")),
            ("motion-planning", "lab-n2", ("contact-manipulation", "loco-manipulation")),
            ("realtime-systems", "lab-n3", ("teleoperation", "sim2real")),
        ]:
            source = (roadmap / f"depth-{key}.md").read_text(encoding="utf-8")
            self.assertEqual(source.count(f'<a id="{tag}"></a>'), 1)
            for name in consumers:
                text = (roadmap / f"depth-{name}.md").read_text(encoding="utf-8")
                self.assertIn(f"(depth-{key}.md#{tag})", text)
                self.assertIn(f"(depth-{name}.md", source)

    def test_hyphenated_segments_match_normalized_path_substring(self):
        """Multi-token segments must survive [/._-] splitting (the historic bug)."""
        out = _run_depth_filters_node(
            """
const cases = [
  // loco-manip stem must hit full loco-manipulation filenames
  ['loco-manipulation', 'wiki/entities/paper-halomi-humanoid-loco-manipulation.md', true],
  ['loco-manipulation', 'wiki/entities/paper-abot-m05-mobile-manipulation-wam.md', true],
  ['loco-manipulation', 'wiki/entities/paper-deep-whole-body-control-loco-manip.md', true],
  ['loco-manipulation', 'wiki/tasks/loco-manipulation.md', true],
  // underscore form of sim-to-real
  ['sim2real', 'wiki/entities/paper-hrl-stack-39-closing_sim_to_real_gap_for_heavy_lo.md', true],
  // diffusion-policy / motion-generation compounds
  ['imitation-learning', 'wiki/methods/diffusion-policy.md', true],
  ['motion-generation', 'wiki/methods/diffusion-motion-generation.md', true],
  ['motion-generation', 'wiki/entities/awesome-text-to-motion-zilize.md', true],
  // cross-route negative: plain WBC is not loco-manip by path
  ['loco-manipulation', 'wiki/concepts/whole-body-control.md', false],
];
const failed = [];
for (const [depth, id, expect] of cases) {
  const got = DF.matches({ id }, depth);
  if (got !== expect) failed.push({ depth, id, expect, got });
}
console.log(JSON.stringify({ failed }));
"""
        )
        data = json.loads(out.strip())
        self.assertEqual(data["failed"], [], msg=json.dumps(data["failed"], indent=2))

    def test_route_anchor_pages_always_match(self):
        out = _run_depth_filters_node(
            """
const failed = [];
for (const key of DF.DEPTH_ORDER) {
  const hub = DF.DEPTH_HUB_IDS[key];
  if (!hub) { failed.push({ key, reason: 'no hub' }); continue; }
  if (!DF.matches({ id: hub }, key)) failed.push({ key, hub, reason: 'hub miss' });
  if (!DF.isDepthHub({ id: hub }, key)) failed.push({ key, hub, reason: 'isDepthHub' });
}
console.log(JSON.stringify({ failed }));
"""
        )
        data = json.loads(out.strip())
        self.assertEqual(data["failed"], [])

    def test_explicit_anchor_ids_for_sparse_routes(self):
        """Routes whose core papers lack path keywords still need explicit ids."""
        out = _run_depth_filters_node(
            """
const cases = [
  ['humanoid-boxing', 'wiki/entities/paper-notebook-robostriker.md'],
  ['humanoid-boxing', 'wiki/entities/rek.md'],
  ['humanoid-boxing', 'wiki/entities/urkl.md'],
  ['humanoid-soccer', 'wiki/entities/paper-notebook-soccerdiffusion-toward-learning-end-to-end-human.md'],
  ['motion-generation', 'wiki/entities/kimodo.md'],
  ['motion-generation', 'wiki/comparisons/hy-motion-vs-genmo-vs-kimodo.md'],
  ['real2sim', 'wiki/entities/articraft.md'],
  ['wam', 'wiki/entities/cosmos-3.md'],
  ['cross-embodiment', 'wiki/entities/paper-x-wbc.md'],
  ['loco-manipulation', 'wiki/entities/paper-resmimic.md'],
  ['robot-modeling-digital-twin', 'wiki/concepts/digital-twin.md'],
  ['robot-modeling-digital-twin', 'wiki/comparisons/urdf-vs-mjcf-vs-sdf-vs-openusd.md'],
  ['multi-robot-collaboration', 'wiki/concepts/multi-robot-collaboration.md'],
  ['multi-robot-collaboration', 'wiki/concepts/collaborative-object-transport.md'],
  ['multi-robot-collaboration', 'wiki/entities/paper-decentralized-multi-humanoid-pickup.md'],
  ['car-racing', 'wiki/tasks/autonomous-car-racing.md'],
  ['car-racing', 'wiki/concepts/vehicle-tire-dynamics-friction-circle.md'],
  ['car-racing', 'wiki/concepts/autonomous-drifting-control.md'],
  ['car-racing', 'wiki/comparisons/grip-racing-vs-drifting-control.md'],
  ['car-racing', 'wiki/entities/paper-gt-sophy.md'],
  ['car-racing', 'wiki/entities/f1tenth-gym.md'],
  ['drone-racing', 'wiki/tasks/autonomous-drone-racing.md'],
  ['drone-racing', 'wiki/concepts/quadrotor-differential-flatness.md'],
  ['drone-racing', 'wiki/entities/paper-swift-drone-racing.md'],
  ['drone-racing', 'wiki/entities/paper-monorace-champion-level-drone-racing.md'],
  ['agentic-robotics', 'wiki/entities/paper-envisioning-agentic-robotics.md'],
  ['agentic-robotics', 'wiki/entities/paper-towards-agentic-robots-survey.md'],
  ['agentic-robotics', 'wiki/methods/robot-agent-harness.md'],
  ['agentic-robotics', 'wiki/entities/paper-apple-amp1.md'],
  ['agentic-robotics', 'wiki/entities/paper-gap-graph-as-policy.md'],
  ['agentic-robotics', 'wiki/entities/paper-pear-robot-use-rl.md'],
  ['agentic-robotics', 'wiki/entities/paper-saycan.md'],
  ['agentic-robotics', 'wiki/entities/paper-agentic-2603-22435.md'],
];
const failed = [];
for (const [depth, id] of cases) {
  if (!DF.matches({ id }, depth)) failed.push({ depth, id });
}
const negatives = [
  ['car-racing', 'wiki/entities/driftworld.md'],
  ['car-racing', 'wiki/concepts/drifting-action-head.md'],
  ['agentic-robotics', 'wiki/concepts/agentic-coding-trust-pyramid.md'],
];
for (const [depth, id] of negatives) {
  if (DF.matches({ id }, depth)) failed.push({ depth, id, expected: false });
}
console.log(JSON.stringify({ failed }));
"""
        )
        data = json.loads(out.strip())
        self.assertEqual(data["failed"], [])

    def test_loco_manipulation_route_recovers_corpus(self):
        """After the hyphen bugfix, loco-manip route must surface the named corpus."""
        wiki_root = ROOT / "wiki"
        candidates = sorted(
            str(p.relative_to(ROOT)).replace("\\", "/")
            for p in wiki_root.rglob("*.md")
            if "loco-manip" in p.name or "mobile-manip" in p.name
        )
        self.assertGreaterEqual(len(candidates), 20, "fixture corpus unexpectedly small")
        payload = json.dumps(candidates)
        out = _run_depth_filters_node(
            f"""
const ids = {payload};
const missed = ids.filter(id => !DF.matches({{ id }}, 'loco-manipulation'));
console.log(JSON.stringify({{ total: ids.length, missed }}));
"""
        )
        data = json.loads(out.strip())
        self.assertEqual(
            data["missed"],
            [],
            msg=f"missed {len(data['missed'])}/{data['total']}: {data['missed'][:10]}",
        )

    def test_single_token_segments_remain_exact(self):
        """Single-token rules must not become raw substring matches."""
        out = _run_depth_filters_node(
            """
// 'ball' / 'football' are exact tokens in humanoid-soccer; a token that only
// contains 'ball' as a substring ('ballistic') must NOT match by substring.
const football = DF.matches({ id: 'wiki/entities/paper-humanoid-football-demo.md' }, 'humanoid-soccer');
const ballistic = DF.matches({ id: 'wiki/entities/paper-humanoid-ballistic-jump.md' }, 'humanoid-soccer');
const ball = DF.matches({ id: 'wiki/entities/paper-learning-to-ball.md' }, 'humanoid-soccer');
// segmentHits API: multi vs single
const multi = DF.segmentHits(
  { id: 'wiki/entities/paper-halomi-humanoid-loco-manipulation.md' },
  DF.nodeSegments({ id: 'wiki/entities/paper-halomi-humanoid-loco-manipulation.md' }),
  'loco-manip'
);
const singleExact = DF.segmentHits(
  { id: 'wiki/tasks/locomotion.md' },
  DF.nodeSegments({ id: 'wiki/tasks/locomotion.md' }),
  'locomotion'
);
console.log(JSON.stringify({ football, ballistic, ball, multi, singleExact }));
"""
        )
        data = json.loads(out.strip())
        self.assertTrue(data["football"])
        self.assertFalse(data["ballistic"])
        self.assertTrue(data["ball"])
        self.assertTrue(data["multi"])
        self.assertTrue(data["singleExact"])


class GraphDepthChipsTests(unittest.TestCase):
    """docs/graph.html 的路线视图 chip 必须由 DEPTH_ORDER 渲染，不能再写死列表。"""

    GRAPH_HTML = ROOT / "docs" / "graph.html"
    GRAPH_PAGE_JS = ROOT / "docs" / "graph-page.js"

    def test_static_markup_only_keeps_the_all_chip(self):
        html = self.GRAPH_HTML.read_text(encoding="utf-8")
        hardcoded = re.findall(
            r'<button class="filter-depth-chip[^"]*"[^>]*data-depth="([a-z0-9-]+)"', html
        )
        self.assertEqual(hardcoded, ["all"])

    def test_rendered_chips_cover_every_route(self):
        script = self.GRAPH_PAGE_JS.read_text(encoding="utf-8")
        start = script.index("function renderDepthChips() {")
        end = script.index("renderDepthChips();", start)
        out = _run_depth_filters_node(
            """
const chunks = [];
const window = { RNDepthFilters: DF };
const DEPTH_META = DF.DEPTH_META;
const topicChipsEl = { insertAdjacentHTML: (_pos, html) => chunks.push(html) };
function escapeHtml(s) { return String(s); }
"""
            + script[start:end]
            + """
renderDepthChips();
const keys = [...chunks.join('').matchAll(/data-depth="([a-z0-9-]+)"/g)].map(m => m[1]);
console.log(JSON.stringify({ keys, order: DF.DEPTH_ORDER }));
"""
        )
        data = json.loads(out.strip())
        self.assertGreater(len(data["order"]), 0)
        self.assertEqual(data["keys"], data["order"])


if __name__ == "__main__":
    unittest.main()
