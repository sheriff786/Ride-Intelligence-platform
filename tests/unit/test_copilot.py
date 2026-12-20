"""Ops copilot (serving/copilot.py): the tool loop and the grounding check, with a scripted
fake Claude client (no network, no credentials, no cost)."""
from types import SimpleNamespace as NS

from serving import copilot as C


def block_text(text):
    return NS(type="text", text=text)


def block_tool(id_, name, input_):
    return NS(type="tool_use", id=id_, name=name, input=input_)


def response(blocks, stop):
    return NS(content=blocks, stop_reason=stop, model="claude-opus-5-5",
              usage=NS(input_tokens=100, output_tokens=20, cache_read_input_tokens=80, cache_creation_input_tokens=0))


class FakeClient:
    """Returns scripted responses and records every request."""

    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.beta = NS(messages=NS(create=self._create))
        self.messages = NS(create=self._create)

    def _create(self, **kw):
        self.requests.append({**kw, "messages": list(kw["messages"])})   # snapshot: the SDK serializes at call time
        return self.script.pop(0)


def test_tool_loop_answers_from_tool_results():
    client = FakeClient([
        response([block_tool("t1", "find_zone", {"query": "midtown"})], "tool_use"),
        response([block_tool("t2", "get_zone_forecast", {"zone_id": 161, "horizon": 15})], "tool_use"),
        response([block_text("Midtown Center expects 47.1 requests in the 14:00 slot (last slot 24).")], "end_turn"),
    ])
    calls = []

    def tools(name, args):
        calls.append(name)
        if name == "find_zone":
            return {"matches": [{"zone_id": 161, "zone_name": "Midtown Center"}]}
        return {"zone_id": 161, "forecast_requests": 47.1, "last_slot_requests": 24,
                "target_slot_local": "2025-03-17 14:00:00"}

    out = C.Copilot(tools, client=client).ask("How busy will Midtown be?")
    assert calls == ["find_zone", "get_zone_forecast"]
    assert out.stop_reason == "end_turn" and "47.1" in out.answer
    assert out.grounding["grounded"] and out.grounding["numbers_checked"] >= 2
    assert out.usage["input_tokens"] == 300 and out.usage["cache_read_input_tokens"] == 240
    # every request: cached system prompt, strict tools, fallbacks opted in, explicit effort
    req = client.requests[0]
    assert req["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert all(t["strict"] for t in req["tools"]) and req["fallbacks"] == "default"
    assert req["output_config"] == {"effort": "medium"} and req["model"] == "claude-opus-5-5"
    # tool results go back as one user message right after the assistant turn that asked
    second = client.requests[1]["messages"]
    assert second[-1]["role"] == "user" and second[-1]["content"][0]["tool_use_id"] == "t1"


def test_tool_errors_are_returned_to_claude_not_raised():
    client = FakeClient([
        response([block_tool("t1", "get_zone_forecast", {"zone_id": 999, "horizon": 15})], "tool_use"),
        response([block_text("There is no zone 999.")], "end_turn"),
    ])

    def tools(name, args):
        raise C.ToolError("404: unknown zone 999")

    out = C.Copilot(tools, client=client).ask("forecast for zone 999")
    result = client.requests[1]["messages"][-1]["content"][0]
    assert result["is_error"] is True and "unknown zone" in result["content"]
    assert out.tool_calls[0]["is_error"] and out.answer == "There is no zone 999."


def test_loop_is_bounded():
    client = FakeClient([response([block_tool(f"t{i}", "get_model_health", {})], "tool_use") for i in range(10)])
    out = C.Copilot(lambda n, a: {"ok": True}, client=client, max_tool_rounds=3).ask("?")
    assert out.stop_reason == "max_tool_rounds" and len(client.requests) == 4


def test_refusal_is_not_returned_as_an_answer():
    out = C.Copilot(lambda n, a: {}, client=FakeClient([response([], "refusal")])).ask("...")
    assert out.stop_reason == "refusal" and out.tool_calls == []


def test_grounding_flags_invented_numbers():
    sources = [{"forecast_requests": 47.13, "eta_seconds": 3870, "interval_80": [38.2, 56.9]}]
    ok = C.grounding("About 47 requests (80% interval 38.2-56.9); trip takes 64.5 minutes.", sources)
    assert ok["grounded"], ok                          # 47 rounds 47.13; 3870 s = 64.5 min
    bad = C.grounding("Expect 52 requests, up 30% on last week.", sources)
    assert not bad["grounded"] and set(bad["ungrounded"]) == {"52", "30"}
    assert C.grounding("Top 3 zones are busy.", sources)["grounded"]          # small counts ignored
    assert not C.grounding("Peak at 17:30.", sources)["grounded"]              # times must come from a tool
