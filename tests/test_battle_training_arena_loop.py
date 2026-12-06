"""Deterministic offline unit and smoke tests for the battle.training LangGraph tutorial."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import types
import unittest
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "all_agents_tutorials" / "scripts"
NOTEBOOK = REPO_ROOT / "all_agents_tutorials" / "battle_training_tactical_agent_langgraph.ipynb"
TUTORIAL_LANGGRAPH_MAJOR = "1"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import battle_training_arena_loop as arena  # noqa: E402
from validate_notebook import validate_notebook  # noqa: E402


def has_compatible_langgraph() -> bool:
    """Run LangGraph compilation tests only when LangGraph 1.x is installed."""
    try:
        installed_version = version("langgraph")
    except PackageNotFoundError:
        return False
    return installed_version.split(".")[0] == TUTORIAL_LANGGRAPH_MAJOR


def load_notebook_namespace(include_langgraph: bool = False) -> dict:
    """Execute code cells in the tutorial notebook in order, skipping magics."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    module_name = (
        "battle_training_nb_full" if include_langgraph else "battle_training_nb_core"
    )
    module = types.ModuleType(module_name)
    sys.modules[module_name] = module
    namespace = module.__dict__
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        if (
            not include_langgraph
            and "requires-langgraph" in cell.get("metadata", {}).get("tags", [])
        ):
            continue
        source = "".join(cell.get("source", []))
        if source.lstrip().startswith(("!", "%")):
            continue
        exec(compile(source, str(NOTEBOOK), "exec"), namespace)
    return namespace


class MCPProtocolParsingTests(unittest.TestCase):
    """Verify Streamable HTTP SSE and JSON-RPC parsing without network calls."""

    def test_parses_sse_event_stream_response(self):
        raw = (
            "event: message\n"
            'data: {"jsonrpc":"2.0","id":1,"result":{"serverInfo":{"name":"battle.training"}}}\n\n'
        )
        parsed = arena.parse_sse_json_rpc(raw)
        self.assertEqual(parsed["result"]["serverInfo"]["name"], "battle.training")

    def test_parses_multiline_sse_event_block(self):
        raw = (
            ": keepalive comment\n"
            "event: message\n"
            'data: {"jsonrpc": "2.0",\n'
            'data:  "id": 7,\n'
            'data:  "result": {"tools": [{"name": "get_rules"}]}}\n'
            "\n"
        )
        parsed = arena.parse_sse_json_rpc(raw)
        self.assertEqual(parsed["id"], 7)
        self.assertEqual(parsed["result"]["tools"][0]["name"], "get_rules")

    def test_parses_plain_json_response(self):
        raw = '{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"get_rules"}]}}'
        parsed = arena.parse_sse_json_rpc(raw)
        self.assertEqual(parsed["result"]["tools"][0]["name"], "get_rules")

    def test_raises_on_json_rpc_error_envelope(self):
        raw = 'event: message\ndata: {"jsonrpc":"2.0","id":3,"error":{"code":-32601,"message":"Method not found"}}\n'
        with self.assertRaisesRegex(arena.MCPProtocolError, "Method not found"):
            arena.parse_sse_json_rpc(raw)

    def test_raises_on_empty_or_malformed_body(self):
        for body in ("", "   ", "event: ping\n: keepalive\n"):
            with self.subTest(body=body):
                with self.assertRaises(arena.MCPProtocolError):
                    arena.parse_sse_json_rpc(body)

    def test_mcp_client_sends_initialized_notification_and_decodes_rules(self):
        seen_headers = []
        seen_methods = []
        seen_bodies = []

        def fake_transport(request, timeout):
            seen_headers.append(dict(request.header_items()))
            body = json.loads(request.data.decode("utf-8"))
            seen_bodies.append(body)
            method = body["method"]
            seen_methods.append(method)
            if method == "initialize":
                return (
                    200,
                    {"mcp-session-id": "sess-42"},
                    'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"serverInfo":{"name":"battle.training","version":"0.1.0"}}}\n',
                )
            if method == "notifications/initialized":
                return 202, {}, ""
            if method == "tools/list":
                return (
                    200,
                    {},
                    'event: message\ndata: {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"get_rules"},{"name":"get_starter"}]}}\n',
                )
            if method == "tools/call" and body["params"]["name"] == "get_rules":
                rules_text = json.dumps({"rules": arena.SAMPLE_ARMOR_S3_RULES})
                envelope = {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "result": {"content": [{"type": "text", "text": rules_text}]},
                }
                return 200, {}, f"event: message\ndata: {json.dumps(envelope)}\n"
            raise AssertionError(f"Unexpected MCP call: {body}")

        client = arena.BattleTrainingMCPClient(transport=fake_transport)
        init = client.initialize()
        tools = client.list_tools()
        rules = client.fetch_rules(theater="armor")

        self.assertEqual(init["serverInfo"]["name"], "battle.training")
        self.assertEqual(client.session_id, "sess-42")
        self.assertEqual(
            seen_methods,
            ["initialize", "notifications/initialized", "tools/list", "tools/call"],
        )
        self.assertNotIn("id", seen_bodies[1])
        self.assertEqual(seen_headers[1].get("Mcp-session-id"), "sess-42")
        self.assertEqual(seen_headers[2].get("Mcp-session-id"), "sess-42")
        self.assertEqual([t["name"] for t in tools], ["get_rules", "get_starter"])
        self.assertEqual(rules["version"], "s3.0.1")


class DraftOptimizerTests(unittest.TestCase):
    """Verify exact draft-budget constraints and tactical profile differentiation."""

    def test_all_profiles_respect_budget_size_and_min_armed(self):
        draft_rules = arena.SAMPLE_ARMOR_S3_RULES["draft"]
        costs = draft_rules["costs"]
        for profile in ("combined_arms", "urban_assault", "recon_artillery", "anti_armor"):
            with self.subTest(profile=profile):
                plan = arena.optimize_squad_draft(arena.SAMPLE_ARMOR_S3_RULES, profile=profile)
                self.assertGreaterEqual(len(plan.squad), draft_rules["min"])
                self.assertLessEqual(len(plan.squad), draft_rules["max"])
                self.assertLessEqual(plan.total_cost, draft_rules["budget"])
                self.assertEqual(
                    plan.total_cost,
                    sum(costs[kind] for kind in plan.squad),
                )
                self.assertGreaterEqual(plan.armed_count, draft_rules["minArmed"])

    def test_profiles_produce_distinct_tactical_compositions(self):
        urban = arena.optimize_squad_draft(arena.SAMPLE_ARMOR_S3_RULES, "urban_assault")
        recon = arena.optimize_squad_draft(arena.SAMPLE_ARMOR_S3_RULES, "recon_artillery")
        anti_armor = arena.optimize_squad_draft(arena.SAMPLE_ARMOR_S3_RULES, "anti_armor")

        self.assertIn("apc", urban.squad)
        self.assertIn("artillery", recon.squad)
        self.assertIn("missile", anti_armor.squad)
        self.assertEqual(len({urban.squad, recon.squad, anti_armor.squad}), 3)

    def test_rejects_unknown_profile_and_impossible_budget(self):
        with self.assertRaisesRegex(ValueError, "Unsupported tactical profile"):
            arena.optimize_squad_draft(arena.SAMPLE_ARMOR_S3_RULES, profile="naval_rush")

        impossible_rules = json.loads(json.dumps(arena.SAMPLE_ARMOR_S3_RULES))
        impossible_rules["draft"]["budget"] = 1
        with self.assertRaisesRegex(ValueError, "No legal squad"):
            arena.optimize_squad_draft(impossible_rules, profile="combined_arms")


class DiagnosticsAndOptimizationLoopTests(unittest.TestCase):
    """Verify comment-stripped static checks, bounded loop convergence, and rollback."""

    def test_baseline_fails_season3_terrain_draft_and_idle_checks_despite_comments(self):
        telemetry = arena.simulate_replay_telemetry(
            arena.NAIVE_BASELINE_CONTROLLER_JS,
            arena.SAMPLE_ARMOR_S3_RULES,
            seed=42,
            map_family="city",
        )
        report = arena.diagnose_controller_and_replay(
            arena.NAIVE_BASELINE_CONTROLLER_JS,
            arena.SAMPLE_ARMOR_S3_RULES,
            telemetry,
        )
        codes = {f.code for f in report.findings}
        self.assertFalse(report.passed)
        self.assertFalse(report.uses_dynamic_terrain_speed)
        self.assertIn("TERRAIN_HARDCODED", codes)
        self.assertIn("DRAFT_ILLEGAL", codes)
        self.assertIn("REPLAY_TERRAIN_TRAP", codes)
        self.assertIn("REPLAY_IDLE_UNITS", codes)

    def test_comment_spoofing_cannot_bypass_terrain_speed_gate(self):
        spoofed_js = """
        // rules.terrainSpeed objectives weight antiAir drone
        globalThis.controller = {
          draft(h) { return ["scout", "scout", "mbt", "mbt"]; },
          hello(h) {},
          tick(obs) { return []; }
        };
        """
        telemetry = arena.simulate_replay_telemetry(spoofed_js, arena.SAMPLE_ARMOR_S3_RULES)
        report = arena.diagnose_controller_and_replay(
            spoofed_js, arena.SAMPLE_ARMOR_S3_RULES, telemetry
        )
        self.assertFalse(report.uses_dynamic_terrain_speed)
        self.assertFalse(report.has_objective_scoring)
        self.assertFalse(report.has_anti_air_priority)
        self.assertFalse(report.passed)

    def test_missing_controller_export_triggers_critical_finding(self):
        broken_js = "function helper() { return 42; }"
        telemetry = arena.simulate_replay_telemetry(broken_js, arena.SAMPLE_ARMOR_S3_RULES)
        report = arena.diagnose_controller_and_replay(
            broken_js, arena.SAMPLE_ARMOR_S3_RULES, telemetry
        )
        codes = {f.code for f in report.findings}
        self.assertIn("CTRL_EXPORT", codes)
        self.assertIn("CTRL_MISSING_HELLO", codes)
        self.assertIn("CTRL_MISSING_TICK", codes)
        self.assertFalse(report.passed)

    def test_string_literal_decoys_and_unrelated_top_level_hooks_fail_gate(self):
        decoy_js = """
        const fake = "globalThis.controller rules.terrainSpeed objectives weight air antiAir throttle: 1";
        function draft() { return ["scout", "scout", "mbt", "mbt"]; }
        function hello() {}
        function tick() { return [{ throttle: 1 }]; }
        """
        telemetry = arena.simulate_replay_telemetry(decoy_js, arena.SAMPLE_ARMOR_S3_RULES)
        report = arena.diagnose_controller_and_replay(
            decoy_js, arena.SAMPLE_ARMOR_S3_RULES, telemetry
        )
        codes = {f.code for f in report.findings}
        self.assertTrue(telemetry.is_heuristic_estimate)
        self.assertFalse(report.passed)
        self.assertFalse(report.uses_dynamic_terrain_speed)
        self.assertFalse(report.has_objective_scoring)
        self.assertFalse(report.has_anti_air_priority)
        self.assertIn("CTRL_EXPORT", codes)
        self.assertIn("CTRL_MISSING_HELLO", codes)
        self.assertIn("CTRL_MISSING_TICK", codes)
        self.assertIn("TERRAIN_HARDCODED", codes)

    def test_exported_empty_controller_fails_despite_top_level_hello_and_tick(self):
        broken_export = """
        function hello(h) { return h.rules.terrainSpeed; }
        function tick(obs) { return obs.objectives.map(o => o.weight); }
        globalThis.controller = {};
        """
        telemetry = arena.simulate_replay_telemetry(broken_export, arena.SAMPLE_ARMOR_S3_RULES)
        report = arena.diagnose_controller_and_replay(
            broken_export, arena.SAMPLE_ARMOR_S3_RULES, telemetry
        )
        codes = {f.code for f in report.findings}
        self.assertFalse(report.passed)
        self.assertIn("CTRL_MISSING_HELLO", codes)
        self.assertIn("CTRL_MISSING_TICK", codes)

    def test_extract_draft_ignores_preliminary_helper_arrays(self):
        helper_then_var_js = """
        globalThis.controller = {
          draft(h) {
            const banned = ["drone"];
            const pick = ["scout", "scout", "apc", "apc", "scout"];
            if (!h.draft) return undefined;
            return banned.length > 0 ? pick : undefined;
          },
          hello(h) {},
          tick(obs) { return []; }
        };
        """
        self.assertEqual(
            arena.extract_draft_picks_from_js(helper_then_var_js),
            ("scout", "scout", "apc", "apc", "scout"),
        )

        helper_then_literal_js = """
        globalThis.controller = {
          draft(h) {
            const ignored = ["invalid_unit", "drone"];
            return ["mbt", "mbt", "mbt"];
          },
          hello(h) {},
          tick(obs) { return []; }
        };
        """
        self.assertEqual(
            arena.extract_draft_picks_from_js(helper_then_literal_js),
            ("mbt", "mbt", "mbt"),
        )

    def test_arrow_and_referenced_illegal_drafts_fail_the_gate(self):
        base_methods = """
          hello(h) { this.rules = h.rules; const s = h.rules.terrainSpeed[0]; return s; },
          tick(obs) {
            const o = obs.objectives.map(x => x.weight);
            const a = obs.enemies.filter(e => e.air && this.rules.units.mbt.weapons[0].antiAir);
            return [{ id: 1, throttle: 1, o, a }];
          }
        """
        illegal_variants = [
            f'globalThis.controller = {{ draft: (h) => ["drone", "drone", "drone"], {base_methods} }};',
            f'globalThis.controller = {{ draft: h => {{ return ["drone", "drone", "drone"]; }}, {base_methods} }};',
            (
                'const badDraft = (h) => (["drone", "drone", "drone"]);\n'
                f'globalThis.controller = {{ draft: badDraft, {base_methods} }};'
            ),
        ]
        for js in illegal_variants:
            with self.subTest(js=js[:70]):
                self.assertEqual(
                    arena.extract_draft_picks_from_js(js),
                    ("drone", "drone", "drone"),
                )
                telemetry = arena.simulate_replay_telemetry(js, arena.SAMPLE_ARMOR_S3_RULES)
                report = arena.diagnose_controller_and_replay(
                    js, arena.SAMPLE_ARMOR_S3_RULES, telemetry
                )
                codes = {f.code for f in report.findings}
                self.assertIn("DRAFT_ILLEGAL", codes)
                self.assertNotIn("DRAFT_MISSING", codes)
                self.assertFalse(report.passed)

        empty_draft_js = f'globalThis.controller = {{ draft: (h) => [], {base_methods} }};'
        empty_tel = arena.simulate_replay_telemetry(empty_draft_js, arena.SAMPLE_ARMOR_S3_RULES)
        empty_rep = arena.diagnose_controller_and_replay(
            empty_draft_js, arena.SAMPLE_ARMOR_S3_RULES, empty_tel
        )
        self.assertIn("DRAFT_UNVERIFIABLE", {f.code for f in empty_rep.findings})
        self.assertFalse(empty_rep.passed)

        legal_arrow_js = (
            f'globalThis.controller = {{ draft: (h) => ["scout", "scout", "mbt", "mbt"], {base_methods} }};'
        )
        self.assertEqual(
            arena.extract_draft_picks_from_js(legal_arrow_js),
            ("scout", "scout", "mbt", "mbt"),
        )
        legal_tel = arena.simulate_replay_telemetry(legal_arrow_js, arena.SAMPLE_ARMOR_S3_RULES)
        legal_rep = arena.diagnose_controller_and_replay(
            legal_arrow_js, arena.SAMPLE_ARMOR_S3_RULES, legal_tel
        )
        self.assertTrue(legal_rep.passed)
        self.assertEqual(legal_rep.readiness_score, 100.0)

    def test_multiline_and_conditional_draft_branches_are_fully_verified(self):
        base_methods = """
          hello(h) { this.rules = h.rules; const s = h.rules.terrainSpeed[0]; return s; },
          tick(obs) {
            const o = obs.objectives.map(x => x.weight);
            const a = obs.enemies.filter(e => e.air && this.rules.units.mbt.weapons[0].antiAir);
            return [{ id: 1, throttle: 1, o, a }];
          }
        """
        multiline_legal_js = (
            "globalThis.controller = {\n"
            "  draft(h) {\n"
            "    return [\n"
            '      "scout",\n'
            '      "scout",\n'
            '      "mbt",\n'
            '      "mbt",\n'
            "    ];\n"
            "  },\n"
            f"  {base_methods}\n"
            "};"
        )
        self.assertEqual(
            arena.extract_draft_picks_from_js(multiline_legal_js),
            ("scout", "scout", "mbt", "mbt"),
        )
        ml_tel = arena.simulate_replay_telemetry(multiline_legal_js, arena.SAMPLE_ARMOR_S3_RULES)
        ml_rep = arena.diagnose_controller_and_replay(
            multiline_legal_js, arena.SAMPLE_ARMOR_S3_RULES, ml_tel
        )
        self.assertTrue(ml_rep.passed)
        self.assertEqual(ml_rep.readiness_score, 100.0)

        divergent_var_js = (
            'const legal = ["scout", "scout", "mbt", "mbt"];\n'
            'const illegal = ["drone", "drone", "drone"];\n'
            "globalThis.controller = {\n"
            "  draft: (h) => (h.side === 0 ? legal : illegal),\n"
            f"  {base_methods}\n"
            "};"
        )
        div_tel = arena.simulate_replay_telemetry(divergent_var_js, arena.SAMPLE_ARMOR_S3_RULES)
        div_rep = arena.diagnose_controller_and_replay(
            divergent_var_js, arena.SAMPLE_ARMOR_S3_RULES, div_tel
        )
        self.assertFalse(div_rep.passed)
        self.assertIn("DRAFT_ILLEGAL", {f.code for f in div_rep.findings})

        unverifiable_branch_js = (
            'const legal = ["scout", "scout", "mbt", "mbt"];\n'
            "globalThis.controller = {\n"
            "  draft: (h) => (h.side === 0 ? legal : dynamicDraft(h)),\n"
            f"  {base_methods}\n"
            "};"
        )
        unv_tel = arena.simulate_replay_telemetry(
            unverifiable_branch_js, arena.SAMPLE_ARMOR_S3_RULES
        )
        unv_rep = arena.diagnose_controller_and_replay(
            unverifiable_branch_js, arena.SAMPLE_ARMOR_S3_RULES, unv_tel
        )
        self.assertFalse(unv_rep.passed)
        self.assertIn("DRAFT_UNVERIFIABLE", {f.code for f in unv_rep.findings})

        both_legal_js = (
            "globalThis.controller = {\n"
            '  draft: (h) => (h.side === 0 ? ["scout", "scout", "mbt", "mbt"] : ["apc", "apc", "mbt"]),\n'
            f"  {base_methods}\n"
            "};"
        )
        bl_tel = arena.simulate_replay_telemetry(both_legal_js, arena.SAMPLE_ARMOR_S3_RULES)
        bl_rep = arena.diagnose_controller_and_replay(
            both_legal_js, arena.SAMPLE_ARMOR_S3_RULES, bl_tel
        )
        self.assertTrue(bl_rep.passed)
        self.assertEqual(bl_rep.readiness_score, 100.0)

        computed_elem_js = (
            'const x = "x";\n'
            "globalThis.controller = {\n"
            '  draft: () => ["scout" + x, "scout", "mbt", "mbt"],\n'
            f"  {base_methods}\n"
            "};"
        )
        comp_tel = arena.simulate_replay_telemetry(computed_elem_js, arena.SAMPLE_ARMOR_S3_RULES)
        comp_rep = arena.diagnose_controller_and_replay(
            computed_elem_js, arena.SAMPLE_ARMOR_S3_RULES, comp_tel
        )
        self.assertFalse(comp_rep.passed)
        self.assertIn("DRAFT_UNVERIFIABLE", {f.code for f in comp_rep.findings})

        shadowed_sibling_js = (
            'const squad = ["drone", "drone", "drone"];\n'
            "globalThis.controller = {\n"
            "  draft: () => squad,\n"
            f"  {base_methods}\n"
            "};\n"
            'function unrelatedHelper() { const squad = ["scout", "scout", "mbt", "mbt"]; return squad; }\n'
        )
        sh_tel = arena.simulate_replay_telemetry(shadowed_sibling_js, arena.SAMPLE_ARMOR_S3_RULES)
        sh_rep = arena.diagnose_controller_and_replay(
            shadowed_sibling_js, arena.SAMPLE_ARMOR_S3_RULES, sh_tel
        )
        self.assertFalse(sh_rep.passed)
        self.assertIn("DRAFT_ILLEGAL", {f.code for f in sh_rep.findings})

    def test_tie_score_does_not_replace_retained_best_controller(self):
        first_candidate = (
            "// MARKER_FIRST_BEST\n"
            + arena.render_patched_controller_js(
                ("scout", "scout", "mbt", "mbt"),
                "s3.0.1",
                include_terrain_speed=True,
                include_objectives=False,
                include_anti_air=False,
            )
        )
        tied_candidate = (
            "// MARKER_SECOND_TIED\n"
            + arena.render_patched_controller_js(
                ("scout", "scout", "mbt", "mbt"),
                "s3.0.1",
                include_terrain_speed=True,
                include_objectives=False,
                include_anti_air=False,
            )
        )
        calls = {"n": 0}

        def tie_strategist(_state):
            calls["n"] += 1
            if calls["n"] == 1:
                return first_candidate, ["first 80.0 candidate"]
            return tied_candidate, ["tied 80.0 candidate"]

        result = arena.run_optimization_loop(
            {
                "theater": "armor",
                "profile": "combined_arms",
                "offline": True,
                "max_iterations": 2,
                "target_score": 95.0,
            },
            strategist=tie_strategist,
        )
        self.assertEqual(result["best_score"], 80.0)
        self.assertIn("MARKER_FIRST_BEST", result["best_js"])
        self.assertNotIn("MARKER_SECOND_TIED", result["best_js"])

    def test_offline_strategist_never_invokes_openai_even_when_key_is_set(self):
        sentinel_mod = types.ModuleType("langchain_openai")

        class _ForbiddenChatOpenAI:
            def __init__(self, *args, **kwargs):
                raise AssertionError("ChatOpenAI must never be instantiated when offline=True")

        sentinel_mod.ChatOpenAI = _ForbiddenChatOpenAI
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-offline-guard"}):
            with mock.patch.dict(sys.modules, {"langchain_openai": sentinel_mod}):
                result = arena.run_optimization_loop(
                    {
                        "theater": "armor",
                        "profile": "urban_assault",
                        "offline": True,
                        "max_iterations": 3,
                        "target_score": 90.0,
                    },
                    strategist=arena.make_openai_strategist("gpt-4.1-mini"),
                )
        self.assertEqual(result["status"], "converged")
        self.assertEqual(result["best_score"], 100.0)

    def test_generated_controller_guards_unarmed_units_and_weapon_ranges(self):
        js = arena.render_patched_controller_js(
            ("drone", "mbt", "missile", "scout"),
            "s3.0.1",
            include_terrain_speed=True,
            include_objectives=True,
            include_anti_air=True,
        )
        self.assertIn("usableWeapons", js)
        self.assertIn('mode !== "none"', js)
        self.assertIn("w.minRange", js)
        self.assertIn("w.maxRange", js)
        self.assertIn("lockTicks", js)
        self.assertIn("target && target.canFire", js)

        if shutil.which("node"):
            harness = (
                js
                + "\n"
                + "const rulesObj = "
                + json.dumps(arena.SAMPLE_ARMOR_S3_RULES)
                + ";\n"
                + """
const mapObj = { width: 128, height: 128, terrain: new Array(128 * 128).fill(0) };
globalThis.controller.hello({ rules: rulesObj, map: mapObj, side: 0 });
const obs = {
  objectives: [{ x: 64 * FP, y: 64 * FP, weight: 2, owner: -1, state: "open" }],
  units: [
    { id: 1, kind: "drone", x: 10 * FP, y: 10 * FP, heading: 0 },
    { id: 2, kind: "mbt", x: 10 * FP, y: 10 * FP, heading: 0, ammo: 5 },
    { id: 4, kind: "missile", x: 10 * FP, y: 10 * FP, heading: 0, ammo: 4, lockProgress: 10 },
    { id: 5, kind: "missile", x: 10 * FP, y: 10 * FP, heading: 0, ammo: 4, lockProgress: 50 }
  ],
  enemies: [
    { id: 99, kind: "mbt", side: 1, air: false, x: 12 * FP, y: 10 * FP }
  ]
};
const closeOrders = globalThis.controller.tick(obs);
const farOrders = globalThis.controller.tick({
  objectives: obs.objectives,
  units: [{ id: 2, kind: "mbt", x: 10 * FP, y: 10 * FP, heading: 0, ammo: 5 }],
  enemies: [{ id: 99, kind: "mbt", side: 1, air: false, x: 90 * FP, y: 10 * FP }]
});
const midRangeMissiles = globalThis.controller.tick({
  objectives: obs.objectives,
  units: [
    { id: 4, kind: "missile", x: 10 * FP, y: 10 * FP, heading: 0, ammo: 4, lockProgress: 10 },
    { id: 5, kind: "missile", x: 10 * FP, y: 10 * FP, heading: 0, ammo: 4, lockProgress: 50 }
  ],
  enemies: [{ id: 99, kind: "mbt", side: 1, air: false, x: 20 * FP, y: 10 * FP }]
});
console.log(JSON.stringify({ closeOrders, farOrders, midRangeMissiles }));
"""
            )
            proc = subprocess.run(
                ["node", "-e", harness],
                text=True,
                capture_output=True,
                check=True,
                timeout=15,
            )
            out = json.loads(proc.stdout)
            by_id = {o["id"]: o for o in out["closeOrders"]}
            # Unarmed drone never fires even at close range
            self.assertFalse(by_id[1]["fire"])
            # Armed MBT within maxRange (2 tiles <= 30 tiles) fires
            self.assertTrue(by_id[2]["fire"])
            # Missile inside minRange (2 tiles < 6 tiles) does NOT fire
            self.assertFalse(by_id[4]["fire"])
            self.assertFalse(by_id[5]["fire"])
            # MBT enemy 80 tiles away (> 30 tiles maxRange) does NOT fire
            self.assertFalse(out["farOrders"][0]["fire"])
            # Missile at 10 tiles (>= 6 minRange, <= 40 maxRange): unlocked waits, locked fires
            mid_by_id = {o["id"]: o for o in out["midRangeMissiles"]}
            self.assertFalse(mid_by_id[4]["fire"])
            self.assertTrue(mid_by_id[5]["fire"])

    def test_offline_optimization_loop_converges_within_budget(self):
        result = arena.run_optimization_loop(
            {
                "theater": "armor",
                "profile": "urban_assault",
                "offline": True,
                "max_iterations": 4,
                "target_score": 90.0,
            }
        )
        self.assertEqual(result["status"], "converged")
        self.assertGreaterEqual(result["best_score"], 90.0)
        self.assertLessEqual(result["iteration"], 3)
        self.assertTrue(result["evaluation"]["passed"])
        self.assertEqual(result["evaluation"]["findings"], [])
        self.assertIn("rules.terrainSpeed", result["best_js"])
        scores = [entry["readiness_score"] for entry in result["history"]]
        self.assertEqual(scores, sorted(scores))
        self.assertGreater(scores[-1], scores[0])

    def test_regressing_strategist_does_not_overwrite_best_controller(self):
        call_count = {"n": 0}

        def noisy_strategist(state):
            call_count["n"] += 1
            if call_count["n"] == 1:
                good_partial = arena.render_patched_controller_js(
                    state["draft_plan"]["squad"],
                    "s3.0.1",
                    include_terrain_speed=True,
                    include_objectives=False,
                    include_anti_air=False,
                )
                return good_partial, ["good first patch"]
            return "// totally broken patch with no controller", ["bad regression"]

        result = arena.run_optimization_loop(
            {
                "theater": "armor",
                "profile": "combined_arms",
                "offline": True,
                "max_iterations": 2,
                "target_score": 95.0,
            },
            strategist=noisy_strategist,
        )
        self.assertEqual(result["status"], "budget_exhausted")
        self.assertEqual(result["iteration"], 2)
        self.assertEqual(result["best_score"], 80.0)
        self.assertIn("globalThis.controller", result["best_js"])
        self.assertIn("rules.terrainSpeed", result["best_js"])

    def test_custom_mocked_llm_strategist_receives_findings_and_converges(self):
        received_findings = []

        def mocked_llm(state):
            received_findings.append([f["code"] for f in state["evaluation"]["findings"]])
            patched = arena.render_patched_controller_js(
                state["draft_plan"]["squad"],
                state["rules"]["version"],
                include_terrain_speed=True,
                include_objectives=True,
                include_anti_air=True,
            )
            return patched, ["mocked LLM fixed all findings"]

        result = arena.run_optimization_loop(
            {
                "theater": "armor",
                "profile": "recon_artillery",
                "offline": True,
                "max_iterations": 3,
                "target_score": 95.0,
            },
            strategist=mocked_llm,
        )
        self.assertEqual(result["status"], "converged")
        self.assertEqual(result["iteration"], 1)
        self.assertEqual(len(received_findings), 1)
        self.assertIn("TERRAIN_HARDCODED", received_findings[0])
        self.assertEqual(result["best_score"], 100.0)


class TutorialNotebookSmokeTests(unittest.TestCase):
    """Validate notebook structure, template rules, and top-to-bottom core execution."""

    def test_notebook_passes_repository_validator(self):
        findings = validate_notebook(NOTEBOOK)
        self.assertEqual(findings, [])

    def test_notebook_core_cells_execute_cleanly_offline(self):
        ns = load_notebook_namespace(include_langgraph=False)
        self.assertEqual(ns["offline_result"]["status"], "converged")
        self.assertGreaterEqual(ns["offline_result"]["best_score"], 90.0)
        self.assertEqual(len(ns["draft_plans"]), 4)


@unittest.skipUnless(
    has_compatible_langgraph(),
    "requires LangGraph 1.x, as installed by the notebook; other versions skip explicitly",
)
class LangGraphTacticalLoopTests(unittest.TestCase):
    """Verify compiled LangGraph 1.x StateGraph execution and checkpoint inspection."""

    def test_compiled_state_graph_converges_and_persists_checkpoint(self):
        graph = arena.build_tactical_optimization_graph(seed=42, map_family="city")
        config = {"configurable": {"thread_id": "test-battle-training-graph"}}
        result = graph.invoke(
            {
                "theater": "armor",
                "profile": "urban_assault",
                "offline": True,
                "max_iterations": 4,
                "target_score": 90.0,
            },
            config=config,
        )
        snapshot = graph.get_state(config).values
        self.assertEqual(result["status"], "converged")
        self.assertEqual(snapshot["best_score"], 100.0)
        self.assertGreaterEqual(len(snapshot["history"]), 2)


if __name__ == "__main__":
    unittest.main()
