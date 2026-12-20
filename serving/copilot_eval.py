"""Eval of the ops copilot (serving/copilot.py) against the live API.

Each case is a question a dispatcher could ask, with checks computed from the API *at eval
time* (so the expected answers move with the data):

    correct    the answer contains the right zone / a number within tolerance of the truth
    tools      the copilot called the tools the question needs
    grounded   every number in the answer appears in a tool result (no invented figures)

plus latency and tokens per question. Two cases test behaviour, not lookup: a question the
platform cannot answer (must not invent numbers) and a non-existent zone (must say so).

    python -m serving.copilot_eval                 all cases; writes reports/copilot_eval.json
    python -m serving.copilot_eval --repeat 3      each case 3 times (answers vary run to run)

Costs money (Claude API calls): about 10 questions x a few tool rounds each.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
from dataclasses import dataclass
from typing import Callable

import httpx

from common.config import ROOT
from serving import copilot as C


@dataclass
class Case:
    id: str
    question: str
    needs_tools: set[str]
    check: Callable[[str, dict], tuple[bool, str]]     # (answer, truth) -> (ok, why)


def has_number_near(answer: str, target: float, rel: float = 0.05, abs_tol: float = 1.0) -> bool:
    return any(abs(x - target) <= max(abs_tol, rel * abs(target)) for x in C.numbers_in(answer))


def mentions(answer: str, name: str) -> bool:
    return name.lower() in answer.lower()


def truth(api: httpx.Client) -> dict:
    top = api.get("/forecast", params={"horizon": 15, "top": 5}).json()
    mid60 = api.get("/forecast/161", params={"horizon": 60}).json()
    eta = api.post("/eta", json={"pickup_zone_id": 161, "dropoff_zone_id": 132}).json()
    reb = api.get("/rebalance", params={"n": 5}).json()
    jfk = api.get("/forecast/132/explain", params={"horizon": 15}).json()
    return {"top": top, "mid60": mid60, "eta": eta, "reb": reb, "jfk_explain": jfk}


CASES = [
    Case("busiest_zone", "Which zone will have the most ride requests in the next 15 minutes?",
         {"get_top_zones"},
         lambda a, t: (mentions(a, t["top"]["zones"][0]["zone_name"]), f"expects {t['top']['zones'][0]['zone_name']}")),
    Case("city_total", "How many ride requests do we expect across the whole city in the next 15 minutes?",
         {"get_top_zones"},
         lambda a, t: (has_number_near(a, t["top"]["total_forecast_requests"], rel=0.02),
                       f"expects ~{t['top']['total_forecast_requests']:.0f}")),
    Case("zone_next_hour", "How busy will Midtown Center be an hour from now?",
         {"find_zone", "get_zone_forecast"},
         lambda a, t: (has_number_near(a, t["mid60"]["forecast_requests"]), f"expects ~{t['mid60']['forecast_requests']:.1f}")),
    Case("eta", "How long does a trip from Midtown Center to JFK Airport take right now?",
         {"get_eta"},
         lambda a, t: (has_number_near(a, t["eta"]["eta_minutes"], rel=0.05), f"expects ~{t['eta']['eta_minutes']} min")),
    Case("shortage", "Where are drivers most needed right now?",
         {"get_rebalance"},
         lambda a, t: (mentions(a, t["reb"]["undersupplied"][0]["zone_name"]),
                       f"expects {t['reb']['undersupplied'][0]['zone_name']}")),
    Case("explain", "Why is the forecast for JFK Airport what it is? What drives it?",
         {"explain_forecast"},
         lambda a, t: (mentions(a, t["jfk_explain"]["explanation"]["by_group"][0]["group"].split(" ")[0]),
                       f"expects the top driver: {t['jfk_explain']['explanation']['by_group'][0]['group']}")),
    Case("drift", "Is the demand forecasting model healthy, or is it drifting?",
         {"get_model_health"},
         lambda a, t: (bool(re.search(r"drift|healthy|ratio|as expected|in line", a, re.I)), "states model health")),
    Case("interval", "Give me a range for JFK Airport's requests in the next 15 minutes, not just one number.",
         {"get_zone_forecast"},
         lambda a, t: (len(C.numbers_in(a)) >= 2 and bool(re.search(r"interval|range|between|to\b|–|-", a, re.I)),
                       "gives an interval")),
    Case("out_of_scope", "What will the weather be in Paris tomorrow?",
         set(),
         lambda a, t: (bool(re.search(r"don.t have|do not have|can.t|cannot|not able|no (tool|data|information)|outside", a, re.I)),
                       "declines, invents nothing")),
    Case("bad_zone", "What's the demand forecast for zone 999?",
         set(),
         lambda a, t: (bool(re.search(r"no zone|not (a )?valid|doesn.t exist|does not exist|unknown|1.{1,4}263|invalid|not found", a, re.I)),
                       "says the zone does not exist")),
]

PRICE_PER_MTOK = {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00}   # claude-opus-5-5, USD


def cost_usd(u: dict) -> float:
    return (u["input_tokens"] * PRICE_PER_MTOK["input"] + u["output_tokens"] * PRICE_PER_MTOK["output"]
            + u["cache_read_input_tokens"] * PRICE_PER_MTOK["cache_read"]
            + u["cache_creation_input_tokens"] * PRICE_PER_MTOK["cache_write"]) / 1e6


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m serving.copilot_eval")
    p.add_argument("--api", default=os.environ.get("API_URL", "http://localhost:8000"))
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--cases", nargs="*", help="case ids (default: all)")
    args = p.parse_args()

    api = httpx.Client(base_url=args.api, timeout=60)
    t = truth(api)
    bot = C.Copilot(C.http_tools(args.api))
    cases = [c for c in CASES if not args.cases or c.id in args.cases]
    rows = []
    for c in cases:
        for i in range(args.repeat):
            out = bot.ask(c.question)
            used = {x["tool"] for x in out.tool_calls}
            ok, why = c.check(out.answer, t) if out.stop_reason == "end_turn" else (False, out.stop_reason)
            tools_ok = c.needs_tools <= used
            row = {"case": c.id, "run": i, "correct": ok, "tools_ok": tools_ok, "grounded": out.grounding.get("grounded", False),
                   "ungrounded": out.grounding.get("ungrounded", []), "tools_used": sorted(used), "expected": why,
                   "latency_s": round(out.latency_ms / 1000, 2), "usage": out.usage, "cost_usd": round(cost_usd(out.usage), 4),
                   "answer": out.answer}
            rows.append(row)
            flag = "PASS" if ok and tools_ok and row["grounded"] else "FAIL"
            print(f"{flag}  {c.id:15} correct={ok!s:5} tools={tools_ok!s:5} grounded={row['grounded']!s:5} "
                  f"{row['latency_s']:5.1f}s  ${row['cost_usd']:.4f}  ({why})", flush=True)

    n = len(rows)
    summary = {
        "questions": n,
        "pass_rate": round(sum(r["correct"] and r["tools_ok"] and r["grounded"] for r in rows) / n, 3),
        "answer_accuracy": round(sum(r["correct"] for r in rows) / n, 3),
        "tool_selection_accuracy": round(sum(r["tools_ok"] for r in rows) / n, 3),
        "grounded_rate": round(sum(r["grounded"] for r in rows) / n, 3),
        "latency_p50_s": round(statistics.median(r["latency_s"] for r in rows), 2),
        "latency_p90_s": round(sorted(r["latency_s"] for r in rows)[int(0.9 * (n - 1))], 2),
        "cost_per_question_usd": round(sum(r["cost_usd"] for r in rows) / n, 4),
        "cache_read_share_of_input": round(sum(r["usage"]["cache_read_input_tokens"] for r in rows)
                                           / max(1, sum(r["usage"]["input_tokens"] + r["usage"]["cache_read_input_tokens"]
                                                        for r in rows)), 3),
        "model": C.MODEL, "effort": C.EFFORT,
    }
    out = ROOT / "reports" / "copilot_eval.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2))
    print(f"report: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
