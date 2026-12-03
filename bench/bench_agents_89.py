#!/usr/bin/env python3
"""Replay real TB2.1 agent turns concurrently against an OpenAI-compatible API."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import aiohttp


DEFAULT_TRACES = Path(
    "/home/jonathan/.cache/i2m-simple/tb21/evals/all89_opd_high_s30/proxy"
)


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    low = math.floor(pos)
    high = math.ceil(pos)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def estimate_prompt_tokens(request: dict[str, Any]) -> int:
    """A tokenizer-free dry-run estimate; runtime prompt counts come from usage."""
    return max(1, math.ceil(len(json.dumps(request, ensure_ascii=False)) / 4))


def read_trajectories(directory: Path) -> list[tuple[str, list[dict[str, Any]]]]:
    files = sorted(directory.glob("*.jsonl"))
    if not files:
        raise ValueError(f"no *.jsonl traces found in {directory}")
    trajectories: list[tuple[str, list[dict[str, Any]]]] = []
    skipped_records = 0
    for path in files:
        turns = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # Some captured proxy directories contain diagnostic/tool output
                # appended as non-JSON lines. Keep usable request records and
                # make the skipped count visible in the dry-run/run summary.
                skipped_records += 1
                continue
            request = row.get("request", row)
            if not isinstance(request, dict) or not isinstance(request.get("messages"), list):
                skipped_records += 1
                continue
            turns.append(request)
        if turns:
            trajectories.append((path.stem, turns))
    if skipped_records:
        print(f"Warning: skipped {skipped_records} malformed/non-request trace lines", file=sys.stderr)
    return trajectories


def select_turns(
    trajectories: list[tuple[str, list[dict[str, Any]]]],
    count: int,
    mode: str,
    start_turn: int | None,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    modes = ("early", "mid", "peak")
    for agent_index, (agent, turns) in enumerate(trajectories):
        effective_mode = mode if mode != "mixed" else modes[agent_index % len(modes)]
        if start_turn is not None:
            begin = min(start_turn, max(0, len(turns) - 1))
        elif effective_mode == "early":
            begin = 0
        elif effective_mode == "mid":
            begin = max(0, (len(turns) - min(count or len(turns), len(turns))) // 2)
        else:  # peak
            take = min(count or len(turns), len(turns))
            begin = max(0, len(turns) - take)
        end = len(turns) if count == 0 else min(len(turns), begin + count)
        for turn_index in range(begin, end):
            req = dict(turns[turn_index])
            selected.append(
                {
                    "agent": agent,
                    "turn_index": turn_index,
                    "request": req,
                    "estimated_prompt_tokens": estimate_prompt_tokens(req),
                    "agent_index": agent_index,
                }
            )
    return selected


def metrics_url(base_url: str) -> str:
    parts = urlsplit(base_url)
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3]
    return urlunsplit((parts.scheme, parts.netloc, path + "/metrics", "", ""))


async def fetch_metrics(session: aiohttp.ClientSession, base_url: str) -> dict[str, Any]:
    url = metrics_url(base_url)
    try:
        async with session.get(url) as response:
            text = await response.text()
            return {"available": response.status == 200, "status": response.status, "body": text}
    except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
        return {"available": False, "error": str(exc)}


def tool_call_count(tool_calls: dict[int, dict[str, Any]]) -> tuple[int, int]:
    count = valid = 0
    for tool in tool_calls.values():
        count += 1
        function = tool.get("function", {})
        if function.get("name") and isinstance(function.get("arguments", ""), str):
            try:
                json.loads(function.get("arguments", ""))
                valid += 1
            except (json.JSONDecodeError, TypeError):
                pass
    return count, valid


async def send_turn(
    session: aiohttp.ClientSession,
    base_url: str,
    item: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    trace_request = item["request"]
    body = {
        "model": trace_request.get("model", "default"),
        "messages": trace_request["messages"],
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": args.temperature,
    }
    for key in ("tools", "reasoning_effort"):
        if key in trace_request:
            body[key] = trace_request[key]
    cap = args.max_completion_tokens or trace_request.get("max_completion_tokens")
    if cap:
        body["max_completion_tokens"] = cap

    started = time.perf_counter()
    first_token_at: float | None = None
    messages: dict[str, str] = {"content": "", "reasoning_content": "", "reasoning": ""}
    tool_calls: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    finish_reason = None
    saw_done = False
    malformed: list[str] = []
    stream_errors: list[str] = []
    status = None
    error = None
    event_data: list[str] = []

    def process_event(data: str) -> None:
        nonlocal first_token_at, finish_reason, saw_done
        if data == "[DONE]":
            saw_done = True
            return
        try:
            event = json.loads(data)
        except json.JSONDecodeError as exc:
            malformed.append(f"invalid SSE JSON: {exc}")
            return
        if not isinstance(event, dict):
            malformed.append("SSE event was not an object")
            return
        if isinstance(event.get("usage"), dict):
            usage.update(event["usage"])
        if event.get("error"):
            stream_errors.append(str(event["error"]))
        for choice in event.get("choices", []) or []:
            delta = choice.get("delta") or {}
            for key in messages:
                val = delta.get(key)
                if isinstance(val, str) and val:
                    messages[key] += val
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
            delta_tools = delta.get("tool_calls") or []
            for part in delta_tools:
                index = part.get("index", 0)
                current = tool_calls.setdefault(index, {"function": {}})
                if part.get("id"):
                    current["id"] = part["id"]
                if part.get("type"):
                    current["type"] = part["type"]
                function = part.get("function") or {}
                for key, val in function.items():
                    if isinstance(val, str):
                        current["function"][key] = current["function"].get(key, "") + val
                    elif val is not None:
                        current["function"][key] = val
                if first_token_at is None:
                    first_token_at = time.perf_counter()
            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]

    try:
        async with session.post(f"{base_url.rstrip('/')}/chat/completions", json=body) as response:
            status = response.status
            if status != 200:
                error = (await response.text())[:1000]
            else:
                async for raw_line in response.content:
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                    if not line:
                        if event_data:
                            process_event("\n".join(event_data))
                            event_data = []
                    elif line.startswith("data:"):
                        event_data.append(line[5:].lstrip(" "))
                if event_data:
                    process_event("\n".join(event_data))
                if not saw_done:
                    malformed.append("stream ended without [DONE]")
    except (aiohttp.ClientError, asyncio.TimeoutError, asyncio.CancelledError) as exc:
        if isinstance(exc, asyncio.CancelledError):
            raise
        error = f"{type(exc).__name__}: {exc}"
    finished = time.perf_counter()
    completion_tokens = usage.get("completion_tokens", 0) or 0
    prompt_tokens = usage.get("prompt_tokens", item["estimated_prompt_tokens"]) or 0
    cached_tokens = 0
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    if isinstance(details, dict):
        cached_tokens = details.get("cached_tokens", details.get("cache_read_input_tokens", 0)) or 0
    calls, valid_calls = tool_call_count(tool_calls)
    reasons = messages["reasoning_content"] + messages["reasoning"]
    output_text = messages["content"] + reasons
    failures = []
    if status != 200:
        failures.append(f"http_{status}" if status is not None else "http_error")
    if error:
        failures.append("request_error")
    if stream_errors:
        failures.append("stream_error")
    failures.extend("malformed_sse" for _ in malformed)
    if not completion_tokens:
        failures.append("zero_completion_tokens")
    truncated_tool = (not output_text and not tool_calls and finish_reason == "length"
                      and args.max_completion_tokens and completion_tokens >= args.max_completion_tokens)
    if not output_text and not tool_calls and not truncated_tool:
        failures.append("empty_output")
    return {
        "agent": item["agent"], "turn_index": item["turn_index"],
        "status": status, "success": not failures, "failures": failures,
        "error": error or ("; ".join(stream_errors + malformed) if stream_errors or malformed else None),
        "ttft_ms": (first_token_at - started) * 1000 if first_token_at else None,
        "total_ms": (finished - started) * 1000,
        "prompt_tokens": prompt_tokens, "prompt_tokens_estimated": "prompt_tokens" not in usage,
        "cached_tokens": cached_tokens, "completion_tokens": completion_tokens,
        "finish_reason": finish_reason, "tool_calls": calls, "valid_tool_calls": valid_calls,
        "reasoning_chars": len(reasons), "nonempty_output": bool(output_text or tool_calls),
        "saw_done": saw_done,
    }


async def run(args: argparse.Namespace) -> dict[str, Any]:
    trajectories = read_trajectories(args.traces_dir)
    if args.agents > len(trajectories):
        raise ValueError(f"requested {args.agents} agents but found {len(trajectories)} trace files")
    chosen = trajectories[: args.agents]
    tasks = select_turns(chosen, args.turns_per_agent, args.mode, args.start_turn)
    if not tasks:
        raise ValueError("turn selection produced no requests")
    summary_stats = {
        "agents": len(chosen), "requests": len(tasks),
        "estimated_prompt_tokens_min": min(x["estimated_prompt_tokens"] for x in tasks),
        "estimated_prompt_tokens_p50": percentile([x["estimated_prompt_tokens"] for x in tasks], .5),
        "estimated_prompt_tokens_max": max(x["estimated_prompt_tokens"] for x in tasks),
    }
    if args.dry_run:
        print(f"Dry run: {len(chosen)} agents, {len(tasks)} turns")
        print("Agent             turns   estimated prompt tokens (min / p50 / max)")
        for name, turns in chosen:
            rows = [x for x in tasks if x["agent"] == name]
            if rows:
                sizes = [x["estimated_prompt_tokens"] for x in rows]
                print(f"{name:18} {len(rows):5d}   {min(sizes):7d} / {percentile(sizes, .5):.0f} / {max(sizes):7d}")
        print(f"All requests: {summary_stats['estimated_prompt_tokens_min']} / "
              f"{summary_stats['estimated_prompt_tokens_p50']:.0f} / "
              f"{summary_stats['estimated_prompt_tokens_max']} estimated tokens")
        return {"dry_run": True, **summary_stats}

    timeout = aiohttp.ClientTimeout(total=None, connect=60, sock_read=None)
    connector = aiohttp.TCPConnector(limit=0)
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    async with aiohttp.ClientSession(connector=connector, timeout=timeout, headers=headers) as session:
        before = await fetch_metrics(session, args.base_url)
        by_agent: dict[int, list[dict[str, Any]]] = {}
        for item in tasks:
            by_agent.setdefault(item["agent_index"], []).append(item)
        results: list[dict[str, Any]] = []
        results_lock = asyncio.Lock()
        wall_start = time.perf_counter()

        async def worker(agent_index: int, items: list[dict[str, Any]]) -> None:
            if args.stagger_ms:
                await asyncio.sleep(agent_index * args.stagger_ms / 1000)
            for turn_position, item in enumerate(items):
                result = await send_turn(session, args.base_url, item, args)
                result["turn_position"] = turn_position
                async with results_lock:
                    results.append(result)
                if turn_position + 1 < len(items) and args.think_pause_ms:
                    jitter = random.uniform(.8, 1.2)
                    await asyncio.sleep(args.think_pause_ms * jitter / 1000)

        stop_progress = asyncio.Event()

        async def progress_reporter() -> None:
            while not stop_progress.is_set():
                try:
                    await asyncio.wait_for(stop_progress.wait(), timeout=10.0)
                    break
                except asyncio.TimeoutError:
                    pass
                elapsed = time.perf_counter() - wall_start
                async with results_lock:
                    done = len(results)
                    ok = sum(r["success"] for r in results)
                    err = done - ok
                    p_tok = sum(r["prompt_tokens"] for r in results)
                    c_tok = sum(r["cached_tokens"] for r in results)
                    g_tok = sum(r["completion_tokens"] for r in results)
                raw_m = await fetch_metrics(session, args.base_url) or {}
                m = raw_m.get("body") if isinstance(raw_m.get("body"), dict) else raw_m
                print(
                    f"[+{elapsed:5.1f}s] done={done}/{len(tasks)} ok={ok} err={err} "
                    f"gen={g_tok} ({g_tok/elapsed:.0f} tok/s) cache={100*c_tok/p_tok if p_tok else 0:.1f}% | "
                    f"dec={m.get('active_decode')} pre={m.get('active_prefill')} wait={m.get('waiting')} "
                    f"gpu_blk={m.get('gpu_blocks_active')}/{m.get('gpu_blocks_cached')}/{m.get('gpu_blocks_total')} "
                    f"cpu_blk={m.get('cpu_blocks_cached')} cpu_tail={m.get('cpu_tails_cached')}",
                    flush=True,
                )

        prog_task = asyncio.create_task(progress_reporter())
        try:
            await asyncio.gather(*(worker(i, items) for i, items in by_agent.items()))
        finally:
            stop_progress.set()
            await prog_task
        wall_seconds = time.perf_counter() - wall_start
        after = await fetch_metrics(session, args.base_url)

    succeeded = sum(r["success"] for r in results)
    failed = len(results) - succeeded
    errors = Counter(failure for result in results for failure in result["failures"])
    prompt_total = sum(r["prompt_tokens"] for r in results)
    cached_total = sum(r["cached_tokens"] for r in results)
    completion_total = sum(r["completion_tokens"] for r in results)
    turn2 = [r for r in results if r.get("turn_position", 0) >= 1]
    turn2_prompt = sum(r["prompt_tokens"] for r in turn2)
    turn2_cached = sum(r["cached_tokens"] for r in turn2)
    ttfts = [r["ttft_ms"] for r in results if r["ttft_ms"] is not None]
    latencies = [r["total_ms"] for r in results]
    prompt_vals = [r["prompt_tokens"] for r in results]
    summary = {
        **summary_stats, "succeeded": succeeded, "failed": failed,
        "error_breakdown": dict(errors), "wall_seconds": wall_seconds,
        "completion_tokens": completion_total, "prompt_tokens": prompt_total,
        "aggregate_output_tokens_per_second": completion_total / wall_seconds if wall_seconds else 0,
        "aggregate_prompt_tokens_per_second": prompt_total / wall_seconds if wall_seconds else 0,
        "prefix_cache_hit_rate": cached_total / prompt_total if prompt_total else 0,
        "turn2_plus_prefix_cache_hit_rate": turn2_cached / turn2_prompt if turn2_prompt else 0,
        "ttft_ms": {"p50": percentile(ttfts, .5), "p90": percentile(ttfts, .9),
                    "p99": percentile(ttfts, .99), "max": max(ttfts, default=None)},
        "latency_ms": {"p50": percentile(latencies, .5), "p90": percentile(latencies, .9),
                       "p99": percentile(latencies, .99)},
        "prompt_tokens_distribution": {"min": min(prompt_vals, default=None),
                                       "p50": percentile(prompt_vals, .5),
                                       "p90": percentile(prompt_vals, .9),
                                       "max": max(prompt_vals, default=None)},
        "tool_calls": sum(r["tool_calls"] for r in results),
        "valid_tool_calls": sum(r["valid_tool_calls"] for r in results),
        "reasoning_responses": sum(r["reasoning_chars"] > 0 for r in results),
        "metrics_before": before, "metrics_after": after,
    }
    print(f"Requests: {len(results)} | succeeded: {succeeded} | failed: {failed} | wall: {wall_seconds:.2f}s")
    if errors:
        print("Errors: " + ", ".join(f"{key}={value}" for key, value in sorted(errors.items())))
    print(f"Tokens: output {completion_total} ({summary['aggregate_output_tokens_per_second']:.1f}/s), "
          f"prompt {prompt_total} ({summary['aggregate_prompt_tokens_per_second']:.1f}/s), "
          f"cache hit {summary['prefix_cache_hit_rate']:.1%}, turn 2+ {summary['turn2_plus_prefix_cache_hit_rate']:.1%}")
    def stats_line(label: str, values: dict[str, Any]) -> None:
        print(f"{label}: " + " / ".join("n/a" if values.get(k) is None else f"{values[k]:.1f}ms" for k in ("p50", "p90", "p99"))
              + (f" / {values['max']:.1f}ms" if values.get("max") is not None else ""))
    stats_line("TTFT p50/p90/p99/max", summary["ttft_ms"])
    stats_line("Latency p50/p90/p99", summary["latency_ms"])
    dist = summary["prompt_tokens_distribution"]
    print(f"Prompt tokens min/p50/p90/max: {dist['min']} / {dist['p50']:.0f} / {dist['p90']:.0f} / {dist['max']}")
    print(f"Tool calls: {summary['tool_calls']} ({summary['valid_tool_calls']} valid JSON); "
          f"responses with reasoning: {summary['reasoning_responses']}")
    for label, snapshot in (("before", before), ("after", after)):
        if snapshot.get("available"):
            print(f"Engine /metrics {label} (HTTP {snapshot['status']}):\n{snapshot['body'].rstrip()}")
        else:
            print(f"Engine /metrics {label}: unavailable ({snapshot.get('error', snapshot.get('status'))})")
    return {"summary": summary, "requests": results}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces-dir", type=Path, default=DEFAULT_TRACES)
    parser.add_argument("--agents", type=int, default=89)
    parser.add_argument("--turns-per-agent", type=int, default=3,
                        help="0 replays every selected turn in each task")
    parser.add_argument("--start-turn", type=int, default=None,
                        help="start at this trace turn index (overrides mode's start)")
    parser.add_argument("--max-completion-tokens", type=int, default=128,
                        help="0 uses each trace request's cap")
    parser.add_argument("--think-pause-ms", type=float, default=150)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--stagger-ms", type=float, default=20)
    parser.add_argument("--mode", choices=("early", "mid", "peak", "mixed"), default="mixed")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--api-key", default=None, help="optional bearer token")
    args = parser.parse_args()
    if args.agents <= 0 or args.turns_per_agent < 0 or args.max_completion_tokens < 0:
        parser.error("agents must be positive; turns and completion-token cap must be nonnegative")
    if args.start_turn is not None and args.start_turn < 0:
        parser.error("--start-turn must be nonnegative")
    return args


def main() -> None:
    args = parse_args()
    try:
        result = asyncio.run(run(args))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    if not args.dry_run and result["summary"]["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
