"""Deterministic offline unit and smoke tests for the battle.training LangGraph tutorial."""

from __future__ import annotations

import json
import sys
import types
import unittest
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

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

    def test_mcp_client_propagates_session_header_and_decodes_rules(self):
        seen_headers = []

        def fake_transport(request, timeout):
            seen_headers.append(dict(request.header_items()))
            body = json.loads(request.data.decode("utf-8"))
            method = body["method"]
            if method == "initialize":
                return (
                    200,
                    {"mcp-session-id": "sess-42"},
                    'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"serverInfo":{"name":"battle.training","version":"0.1.0"}}}\n',
                )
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
        self.assertEqual([t["name"] for t in tools], ["get_rules", "get_starter"])
        self.assertEqual(rules["version"], "s3.0.1")
        self.assertEqual(seen_headers[1].get("Mcp-session-id"), "sess-42")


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
