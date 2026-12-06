"""Iterative Tactical Bot-Optimization Agent for battle.training (LangGraph + MCP).

This supporting module backs ``all_agents_tutorials/battle_training_tactical_agent_langgraph.ipynb``.
It demonstrates a bounded, evidence-gated self-improvement loop:

1. **Ingest arena context** from the live public ``battle.training`` Streamable HTTP
   MCP endpoint (``https://api.battle.training/mcp``) — or from a faithful offline
   Season 3 (``s3.0.1``) rules snapshot when running without network access.
2. **Plan a valid squad draft** via a deterministic combinatorial budget optimizer
   enforcing ``rules["draft"]`` constraints (``budget``, ``min``, ``max``, ``minArmed``).
3. **Evaluate a candidate JavaScript controller** with deterministic static rules checks
   and replay telemetry diagnostics (catching Season 3 pitfalls such as hardcoded terrain
   class lists that crash into urban buildings, class ``8``).
4. **Mutate & iterate** within a bounded iteration budget, using either an optional LLM
   strategist (configurable via ``OPENAI_MODEL``, default ``gpt-4.1-mini``) or a
   deterministic rule-guided patcher, while retaining the highest-scoring verified
   controller across rounds.

All core components use only the Python standard library; ``langgraph`` and
``langchain_openai`` are imported lazily inside the graph/LLM wrappers so tests and
offline walkthroughs run without API keys.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import urllib.error
import urllib.request
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypedDict


DEFAULT_MCP_URL = "https://api.battle.training/mcp"
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
MCP_PROTOCOL_VERSION = "2025-03-26"


# Faithful offline snapshot of the live battle.training Armor s3.0.1 ruleset so
# deterministic tutorials and CI tests run with zero network dependency.
SAMPLE_ARMOR_S3_RULES: Dict[str, Any] = {
    "version": "s3.0.1",
    "tickHz": 20,
    "maxTicks": 4800,
    "width": 128,
    "height": 128,
    "terrainSpeed": {
        "0": 65536,  # open
        "1": 32768,  # forest
        "2": 0,      # water
        "3": 39322,  # mud / rough
        "4": 0,      # rock
        "5": 104858, # road
        "6": 0,      # ruins
        "7": 65536,  # bridge
        "8": 0,      # urban buildings (added in Season 3)
    },
    "draft": {
        "roster": ["scout", "mbt", "artillery", "drone", "missile", "engineer", "apc"],
        "costs": {
            "scout": 2,
            "mbt": 4,
            "artillery": 4,
            "drone": 2,
            "missile": 4,
            "engineer": 3,
            "apc": 3,
        },
        "budget": 12,
        "min": 3,
        "max": 5,
        "minArmed": 1,
    },
    "units": {
        "scout": {
            "kind": "scout",
            "hp": 60,
            "armor": [4, 2, 0],
            "maxSpeed": 19661,
            "sensorRange": 1966080,
            "captureWeight": 1,
            "air": False,
            "gun": {"mode": "direct", "damage": 8, "maxRange": 1179648, "reload": 20, "antiAir": True},
        },
        "mbt": {
            "kind": "mbt",
            "hp": 160,
            "armor": [20, 10, 4],
            "maxSpeed": 11469,
            "sensorRange": 1310720,
            "captureWeight": 1,
            "air": False,
            "gun": {"mode": "direct", "damage": 45, "maxRange": 1966080, "reload": 80, "antiAir": False},
        },
        "artillery": {
            "kind": "artillery",
            "hp": 70,
            "armor": [6, 4, 2],
            "maxSpeed": 6554,
            "sensorRange": 786432,
            "captureWeight": 1,
            "air": False,
            "gun": {"mode": "indirect", "damage": 60, "maxRange": 3932160, "reload": 140, "antiAir": False},
            "secondary": {"mode": "direct", "damage": 6, "maxRange": 524288, "reload": 30, "antiAir": True},
        },
        "drone": {
            "kind": "drone",
            "hp": 30,
            "armor": [0, 0, 0],
            "maxSpeed": 22938,
            "sensorRange": 2359296,
            "captureWeight": 0,
            "air": True,
            "gun": {"mode": "none", "damage": 0, "maxRange": 0, "reload": 0, "antiAir": False},
        },
        "missile": {
            "kind": "missile",
            "hp": 90,
            "armor": [8, 4, 2],
            "maxSpeed": 9830,
            "sensorRange": 1179648,
            "captureWeight": 1,
            "air": False,
            "gun": {"mode": "direct", "damage": 70, "maxRange": 2621440, "reload": 200, "antiAir": False},
        },
        "engineer": {
            "kind": "engineer",
            "hp": 80,
            "armor": [8, 6, 4],
            "maxSpeed": 11469,
            "sensorRange": 917504,
            "captureWeight": 1,
            "air": False,
            "gun": {"mode": "none", "damage": 0, "maxRange": 0, "reload": 0, "antiAir": False},
            "secondary": {"mode": "direct", "damage": 6, "maxRange": 524288, "reload": 30, "antiAir": True},
            "abilities": {"smoke": {"charges": 3}, "mine": {"charges": 4}},
        },
        "apc": {
            "kind": "apc",
            "hp": 110,
            "armor": [12, 8, 4],
            "maxSpeed": 14746,
            "sensorRange": 1048576,
            "captureWeight": 2,
            "air": False,
            "gun": {"mode": "direct", "damage": 10, "maxRange": 917504, "reload": 30, "antiAir": True},
        },
    },
}


# Deliberately flawed Season 2-style baseline controller used to teach why
# deterministic rule diagnostics catch real arena regressions before upload.
NAIVE_BASELINE_CONTROLLER_JS = """// Naive Season 2 baseline controller with planted Season 3 regressions:
// 1) Hardcodes impassable terrain classes [2, 4, 6] instead of querying rules.terrainSpeed
//    (drives into Season 3 urban buildings, terrain class 8).
// 2) Uses a static 2-unit draft below min=3 and lacks objective weighting or anti-air focus.
let rules, map, side;
const FP = 65536;

function passable(x, y) {
  const tx = Math.floor(x / FP), ty = Math.floor(y / FP);
  if (tx < 0 || ty < 0 || tx >= map.width || ty >= map.height) return false;
  const cls = map.terrain[ty * map.width + tx];
  return cls !== 2 && cls !== 4 && cls !== 6;
}

globalThis.controller = {
  draft(h) {
    return ["mbt", "mbt"];
  },
  hello(h) {
    rules = h.rules;
    map = h.map;
    side = h.side;
  },
  tick(obs) {
    const orders = [];
    for (const u of obs.units || []) {
      orders.push({ id: u.id, throttle: 0, steer: 0, fire: false });
    }
    return orders;
  },
};
"""


class MCPProtocolError(RuntimeError):
    """Raised when an MCP endpoint returns malformed SSE/JSON or a JSON-RPC error."""


@dataclass(frozen=True)
class DraftPlan:
    """A validated squad composition selected against ``rules['draft']``."""

    profile: str
    squad: Tuple[str, ...]
    total_cost: int
    budget: int
    armed_count: int
    score: float
    rationale: str


@dataclass(frozen=True)
class ReplayTelemetry:
    """Compact deterministic telemetry summary from a local or arena replay."""

    seed: int
    map_family: str
    ticks_survived: int
    objectives_captured: int
    units_lost_to_terrain_trap: int
    friendly_fire_hits: int
    anti_air_shots: int
    idle_unit_ticks: int
    score_delta: int


@dataclass(frozen=True)
class DiagnosticFinding:
    """One deterministic finding produced by static or replay inspection."""

    code: str
    severity: str  # "critical" | "warning" | "info"
    message: str
    fix_hint: str


@dataclass(frozen=True)
class EvaluationReport:
    """Deterministic readiness report combining static rules checks and telemetry."""

    readiness_score: float
    passed: bool
    findings: Tuple[DiagnosticFinding, ...]
    detected_draft: Tuple[str, ...]
    uses_dynamic_terrain_speed: bool
    has_objective_scoring: bool
    has_anti_air_priority: bool


class OptimizationState(TypedDict, total=False):
    """Serializable state shared across the LangGraph iterative optimization loop."""

    theater: str
    profile: str
    offline: bool
    rules: Dict[str, Any]
    starter_js: str
    mcp_server_info: Dict[str, Any]
    available_tools: List[str]
    draft_plan: Dict[str, Any]
    candidate_js: str
    telemetry: Dict[str, Any]
    evaluation: Dict[str, Any]
    readiness_score: float
    best_score: float
    best_js: str
    iteration: int
    max_iterations: int
    target_score: float
    status: str
    history: List[Dict[str, Any]]


def parse_sse_json_rpc(raw_body: str) -> Dict[str, Any]:
    """Parse a Streamable HTTP MCP response encoded as SSE or plain JSON.

    Args:
        raw_body: Raw UTF-8 HTTP response text from an MCP server.

    Returns:
        The decoded JSON-RPC envelope dictionary.

    Raises:
        MCPProtocolError: If no JSON payload can be decoded or the JSON-RPC
            payload contains an ``error`` object.
    """
    text = raw_body.strip()
    if not text:
        raise MCPProtocolError("Empty response body from MCP server")

    payload: Optional[Dict[str, Any]] = None
    if text.startswith("{"):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise MCPProtocolError(f"Invalid JSON response from MCP server: {exc}") from exc
    else:
        data_lines: List[str] = []
        for line in text.splitlines():
            if line.startswith("data:"):
                chunk = line[5:].strip()
                if chunk:
                    data_lines.append(chunk)
        for candidate in reversed(data_lines):
            try:
                decoded = json.loads(candidate)
                if isinstance(decoded, dict):
                    payload = decoded
                    break
            except json.JSONDecodeError:
                continue

    if not isinstance(payload, dict):
        raise MCPProtocolError("No valid JSON-RPC object found in MCP response")

    if "error" in payload and payload["error"] is not None:
        err = payload["error"]
        msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        code = err.get("code", "unknown") if isinstance(err, dict) else "unknown"
        raise MCPProtocolError(f"MCP JSON-RPC error ({code}): {msg}")

    return payload


class BattleTrainingMCPClient:
    """Minimal stdlib Streamable HTTP MCP client for ``https://api.battle.training/mcp``.

    Supports read-only arena discovery (``initialize``, ``tools/list``, ``get_rules``,
    ``get_starter``, ``list_ladders``) with zero external dependencies and no
    hardcoded credentials.
    """

    def __init__(
        self,
        endpoint: Optional[str] = None,
        timeout: float = 20.0,
        transport: Optional[Callable[[urllib.request.Request, float], Tuple[int, Dict[str, str], str]]] = None,
    ) -> None:
        self.endpoint = endpoint or os.getenv("BATTLE_TRAINING_MCP_URL", DEFAULT_MCP_URL)
        self.timeout = timeout
        self._transport = transport or self._default_transport
        self._req_id = 0
        self.session_id: Optional[str] = None

    @staticmethod
    def _default_transport(
        request: urllib.request.Request, timeout: float
    ) -> Tuple[int, Dict[str, str], str]:
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                headers = {k.lower(): v for k, v in resp.headers.items()}
                body = resp.read().decode("utf-8", errors="replace")
                return resp.status, headers, body
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise MCPProtocolError(f"HTTP {exc.code} from MCP endpoint: {detail}") from exc
        except urllib.error.URLError as exc:
            raise MCPProtocolError(f"Network error contacting MCP endpoint: {exc.reason}") from exc

    def _rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._req_id += 1
        envelope = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": method,
            "params": params or {},
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "GenAI-Agents-BattleTraining-Tutorial/1.0",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id

        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(envelope).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        status, resp_headers, raw_body = self._transport(req, self.timeout)
        if status >= 400:
            raise MCPProtocolError(f"Unexpected HTTP status {status} from MCP endpoint")
        if "mcp-session-id" in resp_headers:
            self.session_id = resp_headers["mcp-session-id"]
        parsed = parse_sse_json_rpc(raw_body)
        return parsed.get("result", {})

    def initialize(self) -> Dict[str, Any]:
        """Perform the MCP ``initialize`` handshake and return server metadata."""
        return self._rpc(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {
                    "name": "genai-agents-tactical-optimizer",
                    "version": "1.0.0",
                },
            },
        )

    def list_tools(self) -> List[Dict[str, Any]]:
        """Return the tool descriptors advertised by the MCP server."""
        result = self._rpc("tools/list", {})
        tools = result.get("tools", [])
        return tools if isinstance(tools, list) else []

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Any:
        """Invoke a public MCP tool and decode JSON text payloads automatically."""
        result = self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
        content = result.get("content", [])
        texts = [
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        ]
        joined = "\n".join(texts).strip()
        if joined.startswith("{") or joined.startswith("["):
            try:
                return json.loads(joined)
            except json.JSONDecodeError:
                return joined
        return joined

    def fetch_rules(self, theater: str = "armor") -> Dict[str, Any]:
        """Fetch machine-readable arena rules for ``theater``."""
        payload = self.call_tool("get_rules", {"theater": theater})
        if isinstance(payload, dict) and "rules" in payload and isinstance(payload["rules"], dict):
            return payload["rules"]
        if isinstance(payload, dict):
            return payload
        raise MCPProtocolError(f"Unexpected get_rules payload type: {type(payload).__name__}")

    def fetch_starter(self, theater: str = "armor") -> str:
        """Fetch the official JavaScript starter controller for ``theater``."""
        payload = self.call_tool("get_starter", {"theater": theater})
        return payload if isinstance(payload, str) else json.dumps(payload, indent=2)

    def fetch_ladders(self) -> List[Dict[str, Any]]:
        """Fetch active public and preview ladders."""
        payload = self.call_tool("list_ladders", {})
        if isinstance(payload, dict) and isinstance(payload.get("ladders"), list):
            return payload["ladders"]
        return []


def _is_armed_unit(unit_spec: Dict[str, Any]) -> bool:
    """Return True when a unit has a primary or secondary weapon."""
    gun_mode = (unit_spec.get("gun") or {}).get("mode", "none")
    sec_mode = (unit_spec.get("secondary") or {}).get("mode", "none")
    return gun_mode != "none" or sec_mode != "none"


def _has_anti_air(unit_spec: Dict[str, Any]) -> bool:
    """Return True when a unit can fire at airborne scouts/drones."""
    return bool((unit_spec.get("gun") or {}).get("antiAir")) or bool(
        (unit_spec.get("secondary") or {}).get("antiAir")
    )


def _score_squad_for_profile(
    squad: Sequence[str],
    units: Dict[str, Dict[str, Any]],
    profile: str,
) -> float:
    """Compute a transparent, deterministic heuristic score for a valid squad."""
    total_hp = 0.0
    total_armor = 0.0
    total_dps = 0.0
    total_sensor = 0.0
    total_capture = 0.0
    anti_air_units = 0
    indirect_units = 0
    smoke_mine_units = 0
    armor_piercing_burst = 0.0

    for kind in squad:
        spec = units[kind]
        total_hp += float(spec.get("hp", 0))
        armor = spec.get("armor") or [0, 0, 0]
        total_armor += float(armor[0]) if armor else 0.0
        gun = spec.get("gun") or {}
        reload_ticks = max(float(gun.get("reload", 0) or 0), 1.0)
        if gun.get("mode", "none") != "none":
            dmg = float(gun.get("damage", 0))
            total_dps += (dmg / reload_ticks) * 20.0
            armor_piercing_burst += max(0.0, dmg - 20.0)
        total_sensor += float(spec.get("sensorRange", 0)) / 65536.0
        capture_w = 0.0 if spec.get("air") else float(spec.get("captureWeight", 1))
        total_capture += capture_w
        if _has_anti_air(spec):
            anti_air_units += 1
        if gun.get("mode") == "indirect":
            indirect_units += 1
        if spec.get("abilities"):
            smoke_mine_units += 1

    diversity_bonus = len(set(squad)) * 4.5
    aa_bonus = 10.0 if anti_air_units >= 1 else -12.0

    if profile == "urban_assault":
        return round(
            total_hp * 0.16
            + total_armor * 0.9
            + total_dps * 2.1
            + total_capture * 11.5
            + smoke_mine_units * 8.0
            + total_sensor * 0.25
            + aa_bonus
            + diversity_bonus,
            2,
        )
    if profile == "recon_artillery":
        return round(
            total_hp * 0.08
            + total_dps * 1.9
            + total_sensor * 0.95
            + indirect_units * 22.0
            + total_capture * 3.0
            + aa_bonus
            + diversity_bonus,
            2,
        )
    if profile == "anti_armor":
        return round(
            total_hp * 0.14
            + total_armor * 1.2
            + armor_piercing_burst * 2.2
            + total_dps * 1.6
            + total_sensor * 0.25
            + total_capture * 2.0
            + aa_bonus
            + diversity_bonus,
            2,
        )
    if profile == "combined_arms":
        return round(
            total_hp * 0.14
            + total_armor * 0.7
            + total_dps * 2.4
            + total_sensor * 0.55
            + total_capture * 7.5
            + aa_bonus
            + diversity_bonus * 1.4,
            2,
        )
    raise ValueError(
        f"Unsupported tactical profile '{profile}'. Expected one of: "
        "combined_arms, urban_assault, recon_artillery, anti_armor."
    )


def optimize_squad_draft(rules: Dict[str, Any], profile: str = "combined_arms") -> DraftPlan:
    """Find the highest-scoring budget-legal squad under ``rules['draft']``.

    Performs an exact bounded search over all multisets of size ``[min, max]``
    from ``draft['roster']`` that fit within ``draft['budget']`` and contain at
    least ``draft['minArmed']`` armed units.
    """
    draft = rules.get("draft") or {}
    units = rules.get("units") or {}
    roster = [k for k in draft.get("roster", []) if k in units]
    costs = draft.get("costs") or {}
    budget = int(draft.get("budget", 0))
    min_units = int(draft.get("min", 1))
    max_units = int(draft.get("max", 5))
    min_armed = int(draft.get("minArmed", 1))

    if not roster or budget <= 0 or min_units > max_units:
        raise ValueError("Invalid draft rules: empty roster, non-positive budget, or min > max")

    best_squad: Optional[Tuple[str, ...]] = None
    best_cost = 0
    best_armed = 0
    best_score = float("-inf")

    for size in range(min_units, max_units + 1):
        for combo in itertools.combinations_with_replacement(roster, size):
            cost = sum(int(costs.get(kind, 999)) for kind in combo)
            if cost > budget:
                continue
            armed = sum(1 for kind in combo if _is_armed_unit(units[kind]))
            if armed < min_armed:
                continue
            score = _score_squad_for_profile(combo, units, profile)
            if score > best_score or (score == best_score and cost > best_cost):
                best_squad = combo
                best_cost = cost
                best_armed = armed
                best_score = score

    if best_squad is None:
        raise ValueError(
            f"No legal squad satisfies budget={budget}, size={min_units}..{max_units}, minArmed={min_armed}"
        )

    rationale = (
        f"Selected {list(best_squad)} for '{profile}' profile: "
        f"cost {best_cost}/{budget}, {best_armed} armed units, deterministic score {best_score}."
    )
    return DraftPlan(
        profile=profile,
        squad=best_squad,
        total_cost=best_cost,
        budget=budget,
        armed_count=best_armed,
        score=best_score,
        rationale=rationale,
    )


def _strip_js_comments(source: str) -> str:
    """Remove JavaScript line and block comments so comments cannot spoof static checks."""
    without_block = re.sub(r"/\*[\s\S]*?\*/", "", source)
    return re.sub(r"//[^\n]*", "", without_block)


def extract_draft_picks_from_js(source: str) -> Tuple[str, ...]:
    """Extract the first string-array literal inside ``draft(h)`` for static verification."""
    code = _strip_js_comments(source)
    draft_block = re.search(r"draft\s*\([^)]*\)\s*\{([\s\S]{0,600}?)\}", code)
    if not draft_block:
        return ()
    arr_match = re.search(r"\[([^\]]+)\]", draft_block.group(1))
    if not arr_match:
        return ()
    picks = re.findall(r"""["']([a-z0-9_-]+)["']""", arr_match.group(1))
    return tuple(picks)


def simulate_replay_telemetry(
    source: str,
    rules: Dict[str, Any],
    seed: int = 42,
    map_family: str = "city",
) -> ReplayTelemetry:
    """Deterministically estimate replay telemetry for a controller on a Season 3 map.

    This local surrogate lets the tutorial and tests run end-to-end without requiring
    a live battle.training account or Node runtime, while reflecting the exact rules
    features checked by the arena smoke test (dynamic ``terrainSpeed`` passability,
    legal draft, objective weighting, anti-air targeting, and non-idle throttle logic).
    """
    code = _strip_js_comments(source)
    uses_terrain_speed = "terrainSpeed" in code
    has_objectives = "objectives" in code and "weight" in code
    has_anti_air = "air" in code and ("antiAir" in code or "drone" in code)
    has_active_throttle = bool(re.search(r"throttle\s*:\s*(?!0(?:\.0+)?\b)\S", code))

    picks = extract_draft_picks_from_js(code)
    draft_rules = rules.get("draft") or {}
    costs = draft_rules.get("costs") or {}
    roster = set(draft_rules.get("roster") or [])
    legal_draft = (
        draft_rules.get("min", 1) <= len(picks) <= draft_rules.get("max", 5)
        and all(p in roster for p in picks)
        and sum(int(costs.get(p, 999)) for p in picks) <= int(draft_rules.get("budget", 12))
    )

    terrain_traps = 0 if uses_terrain_speed else (2 if map_family == "city" else 1)
    idle_ticks = 35 if has_active_throttle else 420
    objectives_captured = (3 if has_objectives else 0) + (1 if legal_draft and has_active_throttle else 0)
    anti_air_shots = 14 if has_anti_air else 0
    ticks_survived = 4800 if (uses_terrain_speed and legal_draft and has_active_throttle) else 1950
    friendly_fire = 0 if "friendly" not in code or "side" in code else 1

    score_delta = (
        objectives_captured * 140
        + anti_air_shots * 8
        + (260 if legal_draft else -180)
        - terrain_traps * 220
        - int(idle_ticks * 0.6)
        - friendly_fire * 150
    )

    return ReplayTelemetry(
        seed=seed,
        map_family=map_family,
        ticks_survived=ticks_survived,
        objectives_captured=objectives_captured,
        units_lost_to_terrain_trap=terrain_traps,
        friendly_fire_hits=friendly_fire,
        anti_air_shots=anti_air_shots,
        idle_unit_ticks=idle_ticks,
        score_delta=score_delta,
    )


def diagnose_controller_and_replay(
    source: str,
    rules: Dict[str, Any],
    telemetry: ReplayTelemetry,
) -> EvaluationReport:
    """Run deterministic static rules checks and replay diagnostics.

    Every deduction maps to an actionable ``DiagnosticFinding`` so the next iteration
    of the agent receives concrete evidence rather than vague self-critique.
    """
    code = _strip_js_comments(source)
    findings: List[DiagnosticFinding] = []
    score = 100.0

    # 1. Controller contract hooks
    if "globalThis.controller" not in code:
        findings.append(
            DiagnosticFinding(
                code="CTRL_EXPORT",
                severity="critical",
                message="Missing `globalThis.controller` export required by the arena sandbox.",
                fix_hint="Assign `{ draft(h), hello(h), tick(obs) }` to `globalThis.controller`.",
            )
        )
        score -= 35.0
    for hook in ("hello", "tick"):
        if not re.search(rf"\b{hook}\s*\(", code):
            findings.append(
                DiagnosticFinding(
                    code=f"CTRL_MISSING_{hook.upper()}",
                    severity="critical",
                    message=f"Controller is missing required `{hook}()` lifecycle method.",
                    fix_hint=f"Implement `{hook}()` on `globalThis.controller`.",
                )
            )
            score -= 25.0

    # 2. Season 3 dynamic terrain passability check (avoids class 8 buildings)
    uses_terrain_speed = "terrainSpeed" in code
    if not uses_terrain_speed:
        impassable = sorted(
            int(k) for k, v in (rules.get("terrainSpeed") or {}).items() if int(v) == 0
        )
        findings.append(
            DiagnosticFinding(
                code="TERRAIN_HARDCODED",
                severity="critical",
                message=(
                    f"Controller does not read `rules.terrainSpeed`; Season {rules.get('version', 's3')} "
                    f"impassable terrain classes are {impassable} (including class 8 buildings)."
                ),
                fix_hint="Replace hardcoded terrain checks with `(rules.terrainSpeed[cls] ?? 0) > 0`.",
            )
        )
        score -= 28.0

    # 3. Draft budget & roster validation
    picks = extract_draft_picks_from_js(code)
    draft_rules = rules.get("draft") or {}
    costs = draft_rules.get("costs") or {}
    roster = set(draft_rules.get("roster") or [])
    units = rules.get("units") or {}
    budget = int(draft_rules.get("budget", 12))
    min_u = int(draft_rules.get("min", 3))
    max_u = int(draft_rules.get("max", 5))
    min_armed = int(draft_rules.get("minArmed", 1))

    if not picks:
        findings.append(
            DiagnosticFinding(
                code="DRAFT_MISSING",
                severity="warning",
                message="No explicit `draft(h)` squad list detected; controller relies on default squad.",
                fix_hint="Implement `draft(h)` returning an optimized budget-validated squad array.",
            )
        )
        score -= 15.0
    else:
        invalid_kinds = [k for k in picks if k not in roster]
        total_cost = sum(int(costs.get(k, 999)) for k in picks)
        armed_count = sum(1 for k in picks if k in units and _is_armed_unit(units[k]))
        if invalid_kinds or len(picks) < min_u or len(picks) > max_u or total_cost > budget or armed_count < min_armed:
            findings.append(
                DiagnosticFinding(
                    code="DRAFT_ILLEGAL",
                    severity="critical",
                    message=(
                        f"Draft {list(picks)} violates rules: size={len(picks)} (allowed {min_u}..{max_u}), "
                        f"cost={total_cost}/{budget}, armed={armed_count} (min {min_armed}), invalid={invalid_kinds}."
                    ),
                    fix_hint="Replace `draft(h)` pick array with the optimizer's validated squad.",
                )
            )
            score -= 22.0

    # 4. Objective prioritization and anti-air focus
    has_objectives = "objectives" in code and "weight" in code
    if not has_objectives:
        findings.append(
            DiagnosticFinding(
                code="TACTIC_NO_OBJECTIVES",
                severity="warning",
                message="Controller ignores weighted map objectives (`obs.objectives` / `o.weight`).",
                fix_hint="Score unheld objectives by `o.weight / (1 + dist / FP)` and route ground units there.",
            )
        )
        score -= 12.0

    has_anti_air = "air" in code and ("antiAir" in code or "drone" in code)
    if not has_anti_air:
        findings.append(
            DiagnosticFinding(
                code="TACTIC_NO_ANTI_AIR",
                severity="warning",
                message="Controller lacks explicit anti-air targeting for enemy scout/drone eyes.",
                fix_hint="Prioritize `enemy.air` targets when a unit's gun supports `antiAir`.",
            )
        )
        score -= 8.0

    # 5. Replay telemetry regressions
    if telemetry.units_lost_to_terrain_trap > 0:
        findings.append(
            DiagnosticFinding(
                code="REPLAY_TERRAIN_TRAP",
                severity="critical",
                message=(
                    f"Replay seed {telemetry.seed} ({telemetry.map_family}) lost "
                    f"{telemetry.units_lost_to_terrain_trap} unit(s) to impassable terrain traps."
                ),
                fix_hint="Check ahead along heading using `passable()` backed by `rules.terrainSpeed`.",
            )
        )
        score -= min(20.0, telemetry.units_lost_to_terrain_trap * 10.0)

    if telemetry.idle_unit_ticks > 150:
        findings.append(
            DiagnosticFinding(
                code="REPLAY_IDLE_UNITS",
                severity="warning",
                message=f"High idle telemetry ({telemetry.idle_unit_ticks} idle unit-ticks) stalls map control.",
                fix_hint="Issue non-zero throttle and heading steering toward active objectives each tick.",
            )
        )
        score -= 12.0

    if telemetry.friendly_fire_hits > 0:
        findings.append(
            DiagnosticFinding(
                code="REPLAY_FRIENDLY_FIRE",
                severity="critical",
                message=f"Replay recorded {telemetry.friendly_fire_hits} friendly-fire hit(s).",
                fix_hint="Filter targets strictly by `e.side !== side` and check line-of-fire clearance.",
            )
        )
        score -= 15.0

    clamped = round(max(0.0, min(100.0, score)), 2)
    has_critical = any(f.severity == "critical" for f in findings)
    passed = clamped >= 85.0 and not has_critical

    return EvaluationReport(
        readiness_score=clamped,
        passed=passed,
        findings=tuple(findings),
        detected_draft=picks,
        uses_dynamic_terrain_speed=uses_terrain_speed,
        has_objective_scoring=has_objectives,
        has_anti_air_priority=has_anti_air,
    )


def render_patched_controller_js(
    draft_squad: Sequence[str],
    rules_version: str,
    include_terrain_speed: bool = True,
    include_objectives: bool = True,
    include_anti_air: bool = True,
) -> str:
    """Synthesize a clean, Season 3-compliant JavaScript controller for battle.training."""
    squad_json = json.dumps(list(draft_squad))
    passable_body = (
        "return (rules.terrainSpeed[map.terrain[ty * map.width + tx]] ?? 0) > 0;"
        if include_terrain_speed
        else "const cls = map.terrain[ty * map.width + tx]; return cls !== 2 && cls !== 4 && cls !== 6;"
    )
    objective_fn = (
        """function pickObjective(objectives, x, y) {
  let best = null, bestScore = -1;
  for (const o of objectives || []) {
    if (o.owner === side && o.state === "held") continue;
    const d = Math.hypot(o.x - x, o.y - y) / FP;
    const score = (o.weight || 1) / (1 + d);
    if (score > bestScore) { bestScore = score; best = o; }
  }
  return best ? [best.x, best.y] : [Math.floor(map.width / 2) * FP, Math.floor(map.height / 2) * FP];
}"""
        if include_objectives
        else """function pickObjective(_objectives, _x, _y) {
  return [Math.floor(map.width / 2) * FP, Math.floor(map.height / 2) * FP];
}"""
    )
    target_fn = (
        """function pickTarget(unit, enemies) {
  const spec = rules.units[unit.kind] || {};
  const canAntiAir = Boolean((spec.gun && spec.gun.antiAir) || (spec.secondary && spec.secondary.antiAir));
  let best = null, bestScore = -1;
  for (const e of enemies || []) {
    if (e.side === side) continue;
    if (e.air && !canAntiAir) continue;
    const d = Math.hypot(e.x - unit.x, e.y - unit.y) / FP;
    const airBonus = (e.air || e.kind === "drone") && canAntiAir ? 2.2 : 1.0;
    const score = airBonus / (1 + d);
    if (score > bestScore) { bestScore = score; best = e; }
  }
  return best;
}"""
        if include_anti_air
        else """function pickTarget(unit, enemies) {
  for (const e of enemies || []) {
    if (e.side !== side && !e.air) return e;
  }
  return null;
}"""
    )

    return f"""// Generated by GenAI_Agents Tactical Bot-Optimization Loop ({rules_version})
let rules, map, side;
const FP = 65536;
const FULL = 4096;

function bearing(ax, ay, bx, by) {{
  return Math.round((Math.atan2(by - ay, bx - ax) / (2 * Math.PI)) * FULL) & (FULL - 1);
}}

function angDiff(a, b) {{
  const d = (b - a) & (FULL - 1);
  return d > FULL / 2 ? d - FULL : d;
}}

function passable(x, y) {{
  const tx = Math.floor(x / FP), ty = Math.floor(y / FP);
  if (tx < 0 || ty < 0 || tx >= map.width || ty >= map.height) return false;
  {passable_body}
}}

{objective_fn}

{target_fn}

globalThis.controller = {{
  draft(h) {{
    const d = h.draft;
    if (!d) return undefined;
    const pick = {squad_json};
    const cost = pick.reduce((c, k) => c + (d.costs[k] ?? 99), 0);
    return cost <= d.budget && pick.every(k => d.roster.includes(k)) ? pick : undefined;
  }},

  hello(h) {{
    rules = h.rules;
    map = h.map;
    side = h.side;
  }},

  tick(obs) {{
    const orders = [];
    for (const u of obs.units || []) {{
      const [gx, gy] = pickObjective(obs.objectives, u.x, u.y);
      const desired = bearing(u.x, u.y, gx, gy);
      const aheadX = u.x + Math.round(Math.cos((desired / FULL) * 2 * Math.PI) * FP * 2);
      const aheadY = u.y + Math.round(Math.sin((desired / FULL) * 2 * Math.PI) * FP * 2);
      const steer = passable(aheadX, aheadY) ? Math.max(-1, Math.min(1, Math.sign(angDiff(u.heading || 0, desired)))) : 1;
      const target = pickTarget(u, obs.enemies);
      orders.push({{
        id: u.id,
        throttle: passable(aheadX, aheadY) ? 1 : 0.35,
        steer,
        aim: target ? bearing(u.x, u.y, target.x, target.y) : desired,
        fire: Boolean(target),
      }});
    }}
    return orders;
  }},
}};
"""


def deterministic_tactical_mutator(
    state: OptimizationState,
) -> Tuple[str, List[str]]:
    """Apply progressive, finding-driven mutations so each round fixes concrete defects.

    Round 1 repairs critical Season 3 compliance failures (dynamic ``terrainSpeed``
    and legal draft budget). Round 2 adds weighted objective routing and anti-air
    target prioritization if still flagged.
    """
    evaluation = state.get("evaluation") or {}
    findings = evaluation.get("findings") or []
    codes = {f["code"] for f in findings}
    rules = state["rules"]
    squad = state["draft_plan"]["squad"]

    current_has_terrain = bool(evaluation.get("uses_dynamic_terrain_speed"))
    current_has_objectives = bool(evaluation.get("has_objective_scoring"))
    current_has_aa = bool(evaluation.get("has_anti_air_priority"))

    applied: List[str] = []
    next_terrain = current_has_terrain
    next_objectives = current_has_objectives
    next_aa = current_has_aa

    if not current_has_terrain or "TERRAIN_HARDCODED" in codes or "REPLAY_TERRAIN_TRAP" in codes:
        next_terrain = True
        applied.append("switched passable() to rules.terrainSpeed lookup")
    if "DRAFT_ILLEGAL" in codes or "DRAFT_MISSING" in codes or "CTRL_EXPORT" in codes:
        applied.append(f"updated draft(h) to validated squad {list(squad)}")
    if not applied:
        if not current_has_objectives or "TACTIC_NO_OBJECTIVES" in codes:
            next_objectives = True
            applied.append("added distance-weighted objective scoring")
        if not current_has_aa or "TACTIC_NO_ANTI_AIR" in codes:
            next_aa = True
            applied.append("added anti-air drone/scout target prioritization")
    elif not current_has_objectives and len(codes) <= 2:
        next_objectives = True
        applied.append("added distance-weighted objective scoring")

    patched = render_patched_controller_js(
        draft_squad=squad,
        rules_version=str(rules.get("version", "s3.0.1")),
        include_terrain_speed=next_terrain,
        include_objectives=next_objectives,
        include_anti_air=next_aa,
    )
    return patched, applied or ["refined controller heuristics"]


StrategistFn = Callable[[OptimizationState], Tuple[str, List[str]]]


def make_openai_strategist(model: Optional[str] = None) -> StrategistFn:
    """Create an optional LLM-backed strategist using ``OPENAI_MODEL`` from the environment.

    Falls back cleanly if ``OPENAI_API_KEY`` is unset or if ``langchain_openai`` is
    not installed, so tutorial readers never hit an unexpected crash offline.
    """
    resolved_model = model or os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)

    def _strategist(state: OptimizationState) -> Tuple[str, List[str]]:
        if not os.getenv("OPENAI_API_KEY"):
            return deterministic_tactical_mutator(state)
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            return deterministic_tactical_mutator(state)

        findings = (state.get("evaluation") or {}).get("findings") or []
        prompt = (
            "You are optimizing a JavaScript controller for battle.training.\n"
            f"Rules version: {state['rules'].get('version')}\n"
            f"Validated draft squad: {state['draft_plan']['squad']}\n"
            f"Deterministic findings to fix:\n{json.dumps(findings, indent=2)}\n"
            "Return ONLY valid JavaScript defining globalThis.controller = { draft(h), hello(h), tick(obs) }.\n"
            f"Current controller:\n{state['candidate_js']}"
        )
        llm = ChatOpenAI(model=resolved_model, temperature=0.1)
        response = llm.invoke(prompt)
        content = getattr(response, "content", str(response))
        fenced = re.search(r"```(?:javascript|js)?\s*([\s\S]*?)```", content)
        code = fenced.group(1).strip() if fenced else content.strip()
        if "globalThis.controller" not in code:
            return deterministic_tactical_mutator(state)
        return code, [f"LLM strategist ({resolved_model}) patched {len(findings)} finding(s)"]

    return _strategist


def make_nodes(
    mcp_client: Optional[BattleTrainingMCPClient] = None,
    strategist: Optional[StrategistFn] = None,
    seed: int = 42,
    map_family: str = "city",
) -> Dict[str, Callable[[OptimizationState], OptimizationState]]:
    """Construct the pure state-transition node functions shared by LangGraph and pure Python."""
    client = mcp_client or BattleTrainingMCPClient()
    mutate_fn = strategist or deterministic_tactical_mutator

    def ingest_arena_context(state: OptimizationState) -> OptimizationState:
        updated = deepcopy(dict(state))
        theater = updated.get("theater", "armor")
        offline = bool(updated.get("offline", True))

        if offline:
            rules = deepcopy(updated.get("rules") or SAMPLE_ARMOR_S3_RULES)
            starter = updated.get("starter_js") or NAIVE_BASELINE_CONTROLLER_JS
            server_info = {"name": "battle.training", "mode": "offline-snapshot"}
            tools = ["get_started", "controller_api", "get_starter", "get_rules", "list_ladders"]
        else:
            init = client.initialize()
            server_info = init.get("serverInfo") or {"name": "battle.training"}
            tools = [t.get("name", "") for t in client.list_tools() if isinstance(t, dict)]
            rules = client.fetch_rules(theater=theater)
            starter = updated.get("starter_js") or client.fetch_starter(theater=theater)

        updated["rules"] = rules
        updated["starter_js"] = starter
        updated["candidate_js"] = updated.get("candidate_js") or NAIVE_BASELINE_CONTROLLER_JS
        updated["mcp_server_info"] = server_info
        updated["available_tools"] = tools
        updated["iteration"] = int(updated.get("iteration", 0))
        updated["max_iterations"] = int(updated.get("max_iterations", 4))
        updated["target_score"] = float(updated.get("target_score", 90.0))
        updated["best_score"] = float(updated.get("best_score", -1.0))
        updated["best_js"] = updated.get("best_js") or updated["candidate_js"]
        updated["history"] = list(updated.get("history") or [])
        updated["status"] = "context_loaded"
        return updated

    def plan_draft(state: OptimizationState) -> OptimizationState:
        updated = deepcopy(dict(state))
        profile = updated.get("profile", "combined_arms")
        plan = optimize_squad_draft(updated["rules"], profile=profile)
        updated["draft_plan"] = asdict(plan)
        updated["status"] = "draft_planned"
        return updated

    def evaluate_candidate(state: OptimizationState) -> OptimizationState:
        updated = deepcopy(dict(state))
        candidate = updated["candidate_js"]
        rules = updated["rules"]
        telemetry = simulate_replay_telemetry(candidate, rules, seed=seed, map_family=map_family)
        report = diagnose_controller_and_replay(candidate, rules, telemetry)

        updated["telemetry"] = asdict(telemetry)
        updated["evaluation"] = {
            "readiness_score": report.readiness_score,
            "passed": report.passed,
            "findings": [asdict(f) for f in report.findings],
            "detected_draft": list(report.detected_draft),
            "uses_dynamic_terrain_speed": report.uses_dynamic_terrain_speed,
            "has_objective_scoring": report.has_objective_scoring,
            "has_anti_air_priority": report.has_anti_air_priority,
        }
        updated["readiness_score"] = report.readiness_score

        if report.readiness_score >= updated.get("best_score", -1.0):
            updated["best_score"] = report.readiness_score
            updated["best_js"] = candidate

        updated["history"].append(
            {
                "iteration": updated["iteration"],
                "at": datetime.now(timezone.utc).isoformat(),
                "readiness_score": report.readiness_score,
                "passed": report.passed,
                "score_delta": telemetry.score_delta,
                "finding_codes": [f.code for f in report.findings],
            }
        )

        if report.passed and report.readiness_score >= updated["target_score"]:
            updated["status"] = "converged"
        elif updated["iteration"] >= updated["max_iterations"]:
            updated["status"] = "budget_exhausted"
        else:
            updated["status"] = "needs_mutation"
        return updated

    def mutate_controller(state: OptimizationState) -> OptimizationState:
        updated = deepcopy(dict(state))
        patched_js, changes = mutate_fn(updated)
        updated["candidate_js"] = patched_js
        updated["iteration"] = int(updated["iteration"]) + 1
        updated["status"] = "mutated"
        if updated["history"]:
            updated["history"][-1]["applied_changes"] = changes
        return updated

    return {
        "ingest_arena_context": ingest_arena_context,
        "plan_draft": plan_draft,
        "evaluate_candidate": evaluate_candidate,
        "mutate_controller": mutate_controller,
    }


def route_after_evaluate(state: OptimizationState) -> str:
    """Stop on convergence or budget exhaustion; otherwise route to mutation."""
    if state.get("status") in {"converged", "budget_exhausted"}:
        return "end"
    if int(state.get("iteration", 0)) >= int(state.get("max_iterations", 4)):
        return "end"
    return "mutate_controller"


def run_optimization_loop(
    initial_state: Optional[OptimizationState] = None,
    mcp_client: Optional[BattleTrainingMCPClient] = None,
    strategist: Optional[StrategistFn] = None,
    seed: int = 42,
    map_family: str = "city",
) -> OptimizationState:
    """Execute the exact graph transitions in pure Python (no LangGraph required)."""
    nodes = make_nodes(
        mcp_client=mcp_client,
        strategist=strategist,
        seed=seed,
        map_family=map_family,
    )
    state: OptimizationState = deepcopy(
        initial_state
        or {
            "theater": "armor",
            "profile": "urban_assault",
            "offline": True,
            "max_iterations": 4,
            "target_score": 90.0,
        }
    )
    state = nodes["ingest_arena_context"](state)
    state = nodes["plan_draft"](state)
    while True:
        state = nodes["evaluate_candidate"](state)
        if route_after_evaluate(state) == "end":
            break
        state = nodes["mutate_controller"](state)
    return state


def build_tactical_optimization_graph(
    mcp_client: Optional[BattleTrainingMCPClient] = None,
    strategist: Optional[StrategistFn] = None,
    seed: int = 42,
    map_family: str = "city",
    checkpointer: Any = None,
) -> Any:
    """Compile the iterative tactical optimization loop as a LangGraph 1.x StateGraph."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph

    nodes = make_nodes(
        mcp_client=mcp_client,
        strategist=strategist,
        seed=seed,
        map_family=map_family,
    )
    builder = StateGraph(OptimizationState)
    builder.add_node("ingest_arena_context", nodes["ingest_arena_context"])
    builder.add_node("plan_draft", nodes["plan_draft"])
    builder.add_node("evaluate_candidate", nodes["evaluate_candidate"])
    builder.add_node("mutate_controller", nodes["mutate_controller"])

    builder.add_edge(START, "ingest_arena_context")
    builder.add_edge("ingest_arena_context", "plan_draft")
    builder.add_edge("plan_draft", "evaluate_candidate")
    builder.add_conditional_edges(
        "evaluate_candidate",
        route_after_evaluate,
        {"mutate_controller": "mutate_controller", "end": END},
    )
    builder.add_edge("mutate_controller", "evaluate_candidate")

    return builder.compile(checkpointer=checkpointer or InMemorySaver())


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI smoke runner for offline or live read-only MCP optimization demos."""
    parser = argparse.ArgumentParser(
        description="Run the battle.training iterative tactical bot-optimization loop."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Fetch live public rules from https://api.battle.training/mcp.",
    )
    parser.add_argument(
        "--profile",
        default="urban_assault",
        choices=("combined_arms", "urban_assault", "recon_artillery", "anti_armor"),
        help="Tactical squad profile for deterministic draft optimization.",
    )
    parser.add_argument("--max-iterations", type=int, default=4)
    args = parser.parse_args(argv)

    result = run_optimization_loop(
        {
            "theater": "armor",
            "profile": args.profile,
            "offline": not args.live,
            "max_iterations": args.max_iterations,
            "target_score": 90.0,
        }
    )
    summary = {
        "rules_version": result["rules"].get("version"),
        "mcp_server": result.get("mcp_server_info"),
        "tool_count": len(result.get("available_tools", [])),
        "draft_plan": result["draft_plan"],
        "status": result["status"],
        "iterations": result["iteration"],
        "best_score": result["best_score"],
        "history": result["history"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
