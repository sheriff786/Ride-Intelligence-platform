"""Ops copilot: answers operations questions in plain English from the platform's live data.

"Where are drivers most needed right now?", "How busy will JFK be in the next hour?",
"Why is the forecast for Midtown so high?", "Is the demand model drifting?"

Claude (Messages API, tool use) decides which platform endpoints to call, reads their JSON
and writes the answer. It never computes forecasts itself: every number comes from a tool.

    question ─▶ Claude ─▶ tool calls ─▶ the Ride Intelligence API (same answers as /docs)
                   ▲                        │
                   └──── tool results ◀─────┘          ... until it answers

Guardrails
  * Grounding check: every number in the answer must appear in a tool result or the
    question (allowing rounding). Answers with unsupported numbers are flagged in the
    response and counted by the eval (serving/copilot_eval.py).
  * Strict tool schemas (`strict: true`): tool inputs always match the schema.
  * Bounded loop: at most `max_tool_rounds` rounds of tool calls per question.
  * Read-only tools: the copilot can look things up but cannot change anything.
  * Refusals: `fallbacks: "default"` retries a safety decline on Anthropic's recommended
    fallback model; a final refusal is returned as such, never as an answer.

Cost and latency: the system prompt and the tool definitions are a stable prefix, cached
with `cache_control` (render order: tools, then system), so repeat questions pay for them at
the cache-read rate. Effort is set explicitly (`medium`): lookups do not need deep thinking.

Credentials: the zero-argument Anthropic() client (ANTHROPIC_API_KEY, or an `ant auth
login` profile). Without them POST /copilot/ask answers 503.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

MODEL = os.environ.get("COPILOT_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("COPILOT_EFFORT", "medium")
FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = """You are the operations copilot of a ride-hailing marketplace in New York City.
Dispatchers and operations managers ask you about demand, supply, trip times and model health.

How to answer:
- Use the tools for every fact. Never estimate, recall or invent a number; if no tool gives
  it, say that you do not have that information.
- Zones: people use names ("Midtown", "JFK"). Call find_zone to get the zone id first, unless
  the question gives an id.
- "Next 15 minutes" / "right now" means horizon 15; "next hour" means horizon 60. Default to 15.
- Lead with the answer in one or two sentences, then the key supporting numbers. Keep it short:
  a dispatcher reads this between tasks.
- Quote numbers as the tools return them (you may round to one decimal or to whole requests).
  Say which time slot a forecast is for (New York time), and name zones, not only ids.
- If a tool returns an error, say what failed in plain words; do not guess the missing value.
- Forecasts have uncertainty: when a tool gives an interval, mention it for the key number.
- You can only read data. If asked to change something (move drivers, retrain a model), say what
  the data suggests and that a person has to act on it."""


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"name": name, "description": description, "strict": True,
            "input_schema": {"type": "object", "properties": properties, "required": required,
                             "additionalProperties": False}}


ZONE = {"type": "integer", "description": "TLC taxi zone id, 1-263"}
HORIZON = {"type": "integer", "enum": [15, 60], "description": "minutes ahead: 15 or 60"}

TOOLS = [
    _tool("find_zone", "Look up taxi zones by (part of) their name or borough. Returns zone ids and names.",
          {"query": {"type": "string", "description": "e.g. 'midtown', 'JFK', 'Williamsburg'"}}, ["query"]),
    _tool("get_zone_forecast", "Demand forecast for one zone: expected ride requests in the coming 15-min slot "
          "(horizon 15) or the slot 60 minutes ahead (horizon 60), with last slot, same slot last week, the "
          "typical value for this time, and 80%/90% prediction intervals.",
          {"zone_id": ZONE, "horizon": HORIZON}, ["zone_id", "horizon"]),
    _tool("get_top_zones", "The busiest zones by forecast ride requests, city total included.",
          {"horizon": HORIZON, "top": {"type": "integer", "description": "how many zones, 1-50"}}, ["horizon", "top"]),
    _tool("explain_forecast", "Why the model forecasts what it does for a zone: exact feature attributions "
          "(TreeSHAP) as multiplicative factors, by feature and by group (recent demand, weekly pattern, ...).",
          {"zone_id": ZONE, "horizon": HORIZON}, ["zone_id", "horizon"]),
    _tool("get_eta", "Predicted trip duration between two zones for a ride requested now.",
          {"pickup_zone_id": ZONE, "dropoff_zone_id": ZONE}, ["pickup_zone_id", "dropoff_zone_id"]),
    _tool("get_zone_live", "Live state of a zone: requests in the current and previous slot, free drivers, "
          "demand/supply ratio, and its forecasts.", {"zone_id": ZONE}, ["zone_id"]),
    _tool("get_rebalance", "Where supply is short or in surplus: zones where forecast demand exceeds free "
          "drivers the most, and zones with the most idle drivers.",
          {"n": {"type": "integer", "description": "zones per list, 1-50"}}, ["n"]),
    _tool("get_driver_recommendation", "For one idle driver: the best zones to move to, with travel time.",
          {"driver_id": {"type": "string", "description": "e.g. D01234"}}, ["driver_id"]),
    _tool("get_model_health", "Champion models (version, test error) and live accuracy: live error vs the "
          "test error at the same hours (ratio above 1.2 = drifting).", {}, []),
]


# ------------------------------------------------------------------ tool execution (HTTP to the API)
def http_tools(api_url: str | None = None, timeout: float = 30) -> Callable[[str, dict], Any]:
    """Tool executor that calls the running API, so answers match what /docs returns."""
    import httpx

    client = httpx.Client(base_url=api_url or os.environ.get("API_URL", "http://localhost:8000"), timeout=timeout)
    zones_cache: list[dict] = []

    def get(path, **params):
        r = client.get(path, params=params or None)
        if r.status_code >= 400:
            raise ToolError(f"{r.status_code}: {r.json().get('detail', r.text) if r.headers.get('content-type', '').startswith('application/json') else r.text}")
        return r.json()

    def run(name: str, args: dict) -> Any:
        if name == "find_zone":
            if not zones_cache:
                zones_cache.extend(get("/zones"))
            q = args["query"].lower().strip()
            hits = [z for z in zones_cache if q in z["zone_name"].lower() or q == z["borough"].lower()]
            return {"matches": hits[:15], "count": len(hits)} if hits else {"matches": [], "note": f"no zone matches '{args['query']}'"}
        if name == "get_zone_forecast":
            return get(f"/forecast/{args['zone_id']}", horizon=args["horizon"])
        if name == "get_top_zones":
            return get("/forecast", horizon=args["horizon"], top=max(1, min(50, args["top"])))
        if name == "explain_forecast":
            return get(f"/forecast/{args['zone_id']}/explain", horizon=args["horizon"])
        if name == "get_eta":
            r = client.post("/eta", json=args)
            if r.status_code >= 400:
                raise ToolError(f"{r.status_code}: {r.text}")
            return r.json()
        if name == "get_zone_live":
            return get(f"/zones/{args['zone_id']}/live")
        if name == "get_rebalance":
            return get("/rebalance", n=max(1, min(50, args["n"])))
        if name == "get_driver_recommendation":
            return get(f"/drivers/{args['driver_id']}/recommendation")
        if name == "get_model_health":
            return get("/models/health")
        raise ToolError(f"unknown tool {name}")

    return run


class ToolError(Exception):
    pass


# ------------------------------------------------------------------ grounding check
_NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> list[float]:
    out = []
    for m in _NUM.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def _numbers_in_json(obj, acc: set) -> set:
    if isinstance(obj, bool):
        return acc
    if isinstance(obj, (int, float)):
        acc.add(float(obj))
    elif isinstance(obj, str):
        acc.update(numbers_in(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _numbers_in_json(k, acc)
            _numbers_in_json(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _numbers_in_json(v, acc)
    return acc


def grounding(answer: str, sources: list[Any], question: str = "") -> dict:
    """Numbers in the answer that no tool result (or the question) supports.

    A number is supported if a source number equals it after rounding to the precision the
    answer used, or the answer gives it in minutes/percent of a source value (s/60, x100).
    Small counting words (0-10) and years/times of day are ignored."""
    known: set[float] = set()
    for s in sources:
        _numbers_in_json(s, known)
    known.update(numbers_in(question))
    derived = {k / 60 for k in known} | {k * 100 for k in known} | {k / 1000 for k in known}

    def supported(x: float, raw: str) -> bool:
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        tol = 0.5 * 10 ** -decimals + 1e-9
        return any(abs(x - k) <= tol for k in known | derived)

    ungrounded = []
    checked = 0
    for m in _NUM.finditer(answer):
        raw = m.group()
        x = float(raw.replace(",", ""))
        if raw in ("80", "90") and answer[m.end():m.end() + 1] == "%":   # interval level, not a data value
            continue
        if 0 <= x <= 10 and "." not in raw:                 # "top 3", "2 zones"
            continue
        if re.fullmatch(r"20\d\d", raw):                    # years
            continue
        checked += 1
        if not supported(x, raw):
            ungrounded.append(raw)
    times = re.findall(r"\b\d{1,2}:\d{2}\b", answer)        # clock times are checked as text
    src_text = json.dumps(sources)
    ungrounded += [t for t in times if t not in src_text]
    return {"numbers_checked": checked + len(times), "ungrounded": ungrounded, "grounded": not ungrounded}


# ------------------------------------------------------------------ the agent loop
@dataclass
class CopilotAnswer:
    answer: str
    stop_reason: str
    tool_calls: list[dict] = field(default_factory=list)
    grounding: dict = field(default_factory=dict)
    model: str = MODEL
    usage: dict = field(default_factory=dict)
    latency_ms: float = 0.0

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class Copilot:
    def __init__(self, run_tool: Callable[[str, dict], Any], client=None, model: str = MODEL,
                 effort: str = EFFORT, max_tool_rounds: int = 6, use_fallbacks: bool = True):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client, self.run_tool, self.model, self.effort = client, run_tool, model, effort
        self.max_tool_rounds, self.use_fallbacks = max_tool_rounds, use_fallbacks

    def _create(self, messages: list) -> Any:
        kwargs = dict(
            model=self.model, max_tokens=16000,
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            tools=TOOLS, messages=messages,
            thinking={"type": "adaptive"}, output_config={"effort": self.effort},
        )
        if self.use_fallbacks:
            return self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
        return self.client.messages.create(**kwargs)

    def ask(self, question: str) -> CopilotAnswer:
        t0 = time.perf_counter()
        messages: list = [{"role": "user", "content": question}]
        calls: list[dict] = []
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
        response = None
        for _ in range(self.max_tool_rounds + 1):
            response = self._create(messages)
            for k in usage:
                usage[k] += getattr(response.usage, k, 0) or 0
            if response.stop_reason == "refusal":
                return CopilotAnswer("I can't help with that request.", "refusal", calls, {}, self.model, usage,
                                     round((time.perf_counter() - t0) * 1000, 1))
            tool_uses = [b for b in response.content if b.type == "tool_use"]
            if response.stop_reason != "tool_use" or not tool_uses:
                break
            messages.append({"role": "assistant", "content": response.content})   # thinking blocks kept unchanged
            results = []
            for tu in tool_uses:                       # all results go back in one user message
                t = time.perf_counter()
                try:
                    out, is_error = self.run_tool(tu.name, dict(tu.input)), False
                except Exception as exc:               # ToolError, HTTP errors: Claude sees them and explains
                    out, is_error = {"error": str(exc)}, True
                calls.append({"tool": tu.name, "input": dict(tu.input), "is_error": is_error,
                              "ms": round((time.perf_counter() - t) * 1000, 1), "result": out})
                results.append({"type": "tool_result", "tool_use_id": tu.id,
                                "content": json.dumps(out, default=str)[:20000], "is_error": is_error})
            messages.append({"role": "user", "content": results})
        else:
            stop = "max_tool_rounds"
            text = "I could not finish looking this up (too many steps). Please ask a narrower question."
            return CopilotAnswer(text, stop, calls, {}, self.model, usage, round((time.perf_counter() - t0) * 1000, 1))

        text = "\n".join(b.text for b in response.content if b.type == "text").strip()
        if response.stop_reason == "max_tokens":
            text += "\n\n(answer cut off)"
        ground = grounding(text, [c["result"] for c in calls if not c["is_error"]], question)
        return CopilotAnswer(text, response.stop_reason, calls, ground, getattr(response, "model", self.model),
                             usage, round((time.perf_counter() - t0) * 1000, 1))
