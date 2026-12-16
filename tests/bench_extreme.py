#!/usr/bin/env python3
"""Comprehensive throughput, concurrency, long-context, capacity, and accuracy benchmark
for Qwen4-35B-A3B on Ascend 910B4 (Baseline :8012 vs Card 4-5 Extreme :8013).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import statistics
import time
from typing import Any

import aiohttp


async def fetch_metrics(session: aiohttp.ClientSession, base_url: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        async with session.get(f"{base_url}/metrics", timeout=aiohttp.ClientTimeout(total=10)) as resp:
            text = await resp.text()
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) != 2:
                continue
            key, val = parts
            base_key = key.split("{")[0]
            try:
                fval = float(val)
            except ValueError:
                continue
            # Keep spec-decode & kv-cache metrics
            if any(k in base_key for k in ("spec_decode", "kv_cache_usage", "num_requests")):
                out[key] = fval
    except Exception:
        pass
    return out


def extract_spec_stats(m_before: dict[str, float], m_after: dict[str, float]) -> dict[str, float]:
    def delta(metric_name: str) -> float:
        prefix = f"vllm:{metric_name}{{"
        s0 = sum(v for k, v in m_before.items() if k.startswith(prefix) or k == f"vllm:{metric_name}")
        s1 = sum(v for k, v in m_after.items() if k.startswith(prefix) or k == f"vllm:{metric_name}")
        return s1 - s0

    drafts = delta("spec_decode_num_drafts_total")
    draft_toks = delta("spec_decode_num_draft_tokens_total")
    acc_toks = delta("spec_decode_num_accepted_tokens_total")
    if drafts > 0:
        return {
            "drafts": drafts,
            "draft_tokens": draft_toks,
            "accepted_tokens": acc_toks,
            "mean_accept_len": (acc_toks / drafts) + 1.0,
            "accept_rate": acc_toks / max(draft_toks, 1.0),
        }
    return {}


async def stream_chat(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 256,
    temperature: float = 0.0,
    reasoning_effort: str = "off",
    extra_body: dict[str, Any] | None = None,
    timeout_s: int = 600,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    if extra_body:
        payload.update(extra_body)

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks_text: list[str] = []
    reasoning_text: list[str] = []
    usage: dict[str, int] = {}
    err: str | None = None

    try:
        async with session.post(
            f"{base_url}/v1/chat/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=timeout_s),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                return {"ok": False, "error": f"HTTP {resp.status}: {body[:200]}"}
            async for raw_line in resp.content:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    c = delta.get("content") or ""
                    r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if (c or r) and first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    if c:
                        chunks_text.append(c)
                    if r:
                        reasoning_text.append(r)
    except Exception as exc:
        err = repr(exc)

    t1 = time.perf_counter()
    if err:
        return {"ok": False, "error": err}
    ttft = (first_tok_t - t0) if first_tok_t is not None else (t1 - t0)
    gen_t = max(t1 - (first_tok_t or t0), 1e-6)
    comp_toks = int(usage.get("completion_tokens", 0))
    prompt_toks = int(usage.get("prompt_tokens", 0))
    decode_tps = max(comp_toks - 1, 0) / gen_t if comp_toks > 1 else comp_toks / max(t1 - t0, 1e-6)
    return {
        "ok": True,
        "ttft": ttft,
        "total_t": t1 - t0,
        "gen_t": gen_t,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "decode_tps": decode_tps,
        "tpot_ms": (gen_t / max(comp_toks - 1, 1)) * 1000.0,
        "text": "".join(chunks_text),
        "reasoning": "".join(reasoning_text),
    }


async def bench_single_stream(session: aiohttp.ClientSession, base_url: str, model: str) -> dict[str, Any]:
    prompts = [
        (
            "code",
            "Write a complete, clean Python implementation of a Red-Black Tree with insert, delete, "
            "search, in-order traversal, and self-checking invariant validation. Include docstrings.",
            "off",
        ),
        (
            "chat",
            "Explain in thorough technical detail how modern SSD wear leveling, garbage collection, "
            "write amplification, FTL mapping tables, and SLC caching work together.",
            "off",
        ),
        (
            "json",
            "Generate a valid JSON object containing an array of 15 detailed synthetic cloud Kubernetes "
            "microservice deployment specs (name, namespace, replicas, cpu_m, mem_mi, env_vars, healthcheck).",
            "off",
        ),
        (
            "reason",
            "Solve step by step: How many 5-digit positive integers have the property that the sum of "
            "their digits is 12 and no digit is 0? Verify your answer by two independent counting methods.",
            "low",
        ),
    ]
    print(f"\n=== [1] SINGLE-STREAM DECODE BENCHMARK ({base_url}, model={model}) ===", flush=True)
    # Warmup 1 request
    await stream_chat(session, base_url, model, [{"role": "user", "content": "Say hello in 10 words."}], max_tokens=24)

    results = {}
    for name, prompt, effort in prompts:
        m0 = await fetch_metrics(session, base_url)
        r = await stream_chat(
            session,
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.0,
            reasoning_effort=effort,
        )
        m1 = await fetch_metrics(session, base_url)
        sp = extract_spec_stats(m0, m1)
        results[name] = {**r, "spec": sp}
        if r["ok"]:
            sp_str = f" | accept_len={sp['mean_accept_len']:.2f} ({sp['accept_rate']*100:.1f}%)" if sp else ""
            print(
                f"  [{name:6s}] out={r['completion_tokens']:4d} tok | TTFT={r['ttft']*1000:6.1f} ms | "
                f"decode={r['decode_tps']:6.1f} tok/s | TPOT={r['tpot_ms']:5.2f} ms{sp_str}",
                flush=True,
            )
        else:
            print(f"  [{name:6s}] ERROR: {r['error']}", flush=True)
    return results


async def bench_concurrency(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    levels: list[int],
    prompt_chars: int = 2000,
    max_tokens: int = 192,
) -> dict[int, dict[str, Any]]:
    print(f"\n=== [2] CONCURRENCY SCALING ({base_url}, levels={levels}, max_tokens={max_tokens}) ===", flush=True)
    filler_base = (
        "Distributed inference engines balance HBM bandwidth, KV cache compression, speculative verification, "
        "and paged block tables to maximize aggregate throughput under high concurrency. "
    )
    results = {}
    for c in levels:
        m0 = await fetch_metrics(session, base_url)
        t0 = time.perf_counter()
        tasks = []
        for i in range(c):
            # Unique prefix per request so prefix cache doesn't fake concurrency!
            unique_pad = f"[REQ-{c}-{i}-{random.randint(100000, 999999)}] " + (filler_base * max(1, prompt_chars // len(filler_base)))
            prompt = (
                f"{unique_pad[:prompt_chars]}\n\n"
                f"Task #{i}: Write a clean Python function `solve_{i}(nums: list[int]) -> dict` that computes "
                f"mean, median, variance, min, max, and 3-bucket histogram, then give 3 usage examples."
            )
            tasks.append(
                stream_chat(
                    session,
                    base_url,
                    model,
                    [{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=0.0,
                    reasoning_effort="off",
                )
            )
        res = await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0
        m1 = await fetch_metrics(session, base_url)
        sp = extract_spec_stats(m0, m1)
        ok_res = [r for r in res if r.get("ok")]
        tot_out = sum(r["completion_tokens"] for r in ok_res)
        tot_in = sum(r["prompt_tokens"] for r in ok_res)
        agg_tps = tot_out / max(wall, 1e-6)
        p50_ttft = statistics.median(r["ttft"] for r in ok_res) * 1000 if ok_res else -1
        p95_ttft = sorted(r["ttft"] for r in ok_res)[int(0.95 * (len(ok_res) - 1))] * 1000 if ok_res else -1
        med_tps = statistics.median(r["decode_tps"] for r in ok_res) if ok_res else 0
        sp_str = f" | accept={sp['mean_accept_len']:.2f}" if sp else ""
        print(
            f"  C={c:3d}: ok={len(ok_res):3d}/{c:<3d} | wall={wall:5.2f}s | "
            f"agg_out={agg_tps:7.1f} tok/s | med_user={med_tps:5.1f} tok/s | "
            f"TTFT p50={p50_ttft:6.0f}ms p95={p95_ttft:6.0f}ms | in={tot_in} out={tot_out}{sp_str}",
            flush=True,
        )
        results[c] = {
            "ok": len(ok_res),
            "total": c,
            "wall_s": wall,
            "agg_out_tps": agg_tps,
            "med_user_tps": med_tps,
            "p50_ttft_ms": p50_ttft,
            "p95_ttft_ms": p95_ttft,
            "total_in": tot_in,
            "total_out": tot_out,
            "spec": sp,
        }
    return results


def build_haystack(target_tokens: int, needle: str, depth_frac: float, seed: int) -> str:
    rng = random.Random(seed)
    # Diverse pseudo-prose sentences (~20 tokens each) so KV isn't trivially repetitive
    topics = [
        "Oceanographic buoy station {id} recorded salinity {a}.{b} PSU and deep current velocity {c} cm/s near sector {d}.",
        "Archive log {id}: railway timetable revision {a} adjusted freight corridor {d} clearance by {b} minutes at junction {c}.",
        "Botanical field note {id}: alpine specimen {d}-{a} flowered after {b} days at elevation {c} meters with dry winds.",
        "Telemetry digest {id}: geothermal borehole {d} measured pressure {a}.{b} MPa and thermal gradient {c} C/km overnight.",
        "Workshop ledger {id}: ceramic kiln batch {d} completed annealing cycle {a} at {c} degrees with {b}% yield.",
    ]
    # Qwen4 tokenizes digits individually -> ~36.5 tokens per sentence
    est_sents = max(10, int(target_tokens / 36.5))
    needle_pos = max(1, min(est_sents - 1, int(est_sents * depth_frac)))
    lines = []
    for i in range(est_sents):
        if i == needle_pos:
            lines.append(f"\n[CRITICAL RECORD] The secret verification passkey for audit vault is: {needle}. Remember this exact passkey.\n")
        tmpl = topics[i % len(topics)]
        lines.append(
            tmpl.format(
                id=10000 + i + rng.randint(0, 999),
                a=rng.randint(10, 99),
                b=rng.randint(1, 99),
                c=rng.randint(100, 999),
                d=f"{chr(65 + (i % 26))}{rng.randint(1, 99)}",
            )
        )
    return " ".join(lines)


async def bench_long_context_and_niah(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    lengths: list[int],
) -> dict[int, dict[str, Any]]:
    print(f"\n=== [3] LONG-CONTEXT PREFILL + DECODE + NIAH ({base_url}, lengths={lengths}) ===", flush=True)
    results = {}
    for L in lengths:
        needle = f"ALPHA-{L}-{random.randint(100000, 999999)}-OMEGA"
        hay = build_haystack(L, needle, depth_frac=0.52, seed=L + 7)
        prompt = (
            f"Read the following archive carefully and find the secret verification passkey for the audit vault.\n\n"
            f"{hay}\n\n"
            f"Question: What is the exact secret verification passkey for the audit vault? "
            f"First state the exact passkey verbatim, then write a 3-sentence summary of the archive."
        )
        m0 = await fetch_metrics(session, base_url)
        r = await stream_chat(
            session,
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=128,
            temperature=0.0,
            reasoning_effort="off",
            timeout_s=900,
        )
        m1 = await fetch_metrics(session, base_url)
        sp = extract_spec_stats(m0, m1)
        if r["ok"]:
            hit = needle in r["text"]
            prefill_tps = r["prompt_tokens"] / max(r["ttft"], 1e-6)
            sp_str = f" | accept={sp['mean_accept_len']:.2f}" if sp else ""
            extra = "" if hit else f" | got={r['text'][:80]!r}"
            print(
                f"  L={L:7d} (actual={r['prompt_tokens']:7d}): NIAH={'PASS' if hit else 'FAIL'} | "
                f"TTFT={r['ttft']:6.2f}s (prefill={prefill_tps:8.0f} tok/s) | "
                f"decode={r['decode_tps']:6.1f} tok/s ({r['completion_tokens']} tok){sp_str}{extra}",
                flush=True,
            )
            results[L] = {
                "ok": True,
                "niah_pass": hit,
                "needle": needle,
                "text_head": r["text"][:200],
                "prompt_tokens": r["prompt_tokens"],
                "ttft_s": r["ttft"],
                "prefill_tps": prefill_tps,
                "decode_tps": r["decode_tps"],
                "completion_tokens": r["completion_tokens"],
                "spec": sp,
            }
        else:
            print(f"  L={L:7d}: ERROR {r['error']}", flush=True)
            results[L] = {"ok": False, "error": r["error"]}
    return results


async def bench_multi_long_capacity(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    concurrency: int,
    ctx_tokens: int,
) -> dict[str, Any]:
    print(
        f"\n=== [4] CONCURRENT LONG-CONTEXT KV CAPACITY STRESS ({base_url}, C={concurrency} x {ctx_tokens//1000}K = {concurrency*ctx_tokens/1e6:.2f}M tok) ===",
        flush=True,
    )
    needles = [f"VAULT-{i}-{random.randint(10000,99999)}" for i in range(concurrency)]
    prompts = []
    for i in range(concurrency):
        hay = build_haystack(ctx_tokens, needles[i], depth_frac=0.35 + 0.05 * (i % 10), seed=5000 + i)
        prompts.append(
            f"Archive #{i}:\n{hay}\n\n"
            f"State the exact secret verification passkey verbatim and explain in 2 sentences."
        )
    t0 = time.perf_counter()
    res = await asyncio.gather(
        *[
            stream_chat(
                session,
                base_url,
                model,
                [{"role": "user", "content": p}],
                max_tokens=96,
                temperature=0.0,
                reasoning_effort="off",
                timeout_s=1800,
            )
            for p in prompts
        ]
    )
    wall = time.perf_counter() - t0
    ok_res = [r for r in res if r.get("ok")]
    hits = sum(1 for i, r in enumerate(res) if r.get("ok") and needles[i] in r["text"])
    tot_in = sum(r["prompt_tokens"] for r in ok_res)
    tot_out = sum(r["completion_tokens"] for r in ok_res)
    print(
        f"  C={concurrency} x {ctx_tokens//1000}K: ok={len(ok_res)}/{concurrency}, NIAH={hits}/{concurrency} | "
        f"total_active_in={tot_in/1e6:.2f}M tok | wall={wall:.1f}s | agg_in={tot_in/wall:.0f} tok/s | agg_out={tot_out/wall:.1f} tok/s",
        flush=True,
    )
    return {
        "concurrency": concurrency,
        "ctx_tokens": ctx_tokens,
        "ok": len(ok_res),
        "niah_hits": hits,
        "total_in": tot_in,
        "total_out": tot_out,
        "wall_s": wall,
    }


async def bench_quality_suite(session: aiohttp.ClientSession, base_url: str, model: str) -> dict[str, Any]:
    print(f"\n=== [5] OBJECTIVE CAPABILITY & ACCURACY SUITE ({base_url}) ===", flush=True)
    # A. Deterministic math/logic (exact numeric answer inside \boxed{} or final number)
    math_cases = [
        ("What is 347 * 892? Give only the exact integer.", "309524"),
        ("What is the sum of all prime numbers strictly less than 50? Give only the exact integer.", "328"),
        ("If 3x + 7 = 52 and y = x^2 - 4x, what is y? Give only the exact integer.", "165"),
        ("How many trailing zeros are in 100! (100 factorial)? Give only the exact integer.", "24"),
        ("A train travels 180 km at 60 km/h and returns 180 km at 90 km/h. What is the average speed in km/h? Give only the integer.", "72"),
        ("What is 2^15 - 3^7? Give only the exact integer.", "30581"),
        ("Find the GCD of 1071 and 462. Give only the exact integer.", "21"),
        ("In a standard 52-card deck, how many distinct 2-card unordered pairs contain two aces? Give only the exact integer.", "6"),
    ]
    math_pass = 0
    for q, ans in math_cases:
        r = await stream_chat(
            session, base_url, model, [{"role": "user", "content": q}], max_tokens=256, temperature=0.0, reasoning_effort="low"
        )
        nums = re.findall(r"-?\d+", (r.get("text") or "").replace(",", ""))
        ok = r.get("ok") and (ans in nums[-2:] if nums else False)
        if ok:
            math_pass += 1
        else:
            print(f"    [MATH MISS] Q={q[:45]}... expected={ans} got={r.get('text','')[:80]!r}", flush=True)

    # B. Code execution unit tests
    code_cases = [
        (
            "Write ONLY a Python function `def longest_palindromic_substring(s: str) -> str:` with no extra text.",
            "longest_palindromic_substring",
            [("babad", lambda o: o in ("bab", "aba")), ("cbbd", lambda o: o == "bb"), ("racecar", lambda o: o == "racecar")],
        ),
        (
            "Write ONLY a Python function `def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:` with no extra text.",
            "merge_intervals",
            [([[1, 3], [2, 6], [8, 10], [15, 18]], lambda o: o == [[1, 6], [8, 10], [15, 18]]), ([[4, 5], [1, 4]], lambda o: o == [[1, 5]])],
        ),
        (
            "Write ONLY a Python function `def eval_rpn(tokens: list[str]) -> int:` (truncate division toward zero) with no extra text.",
            "eval_rpn",
            [(["2", "1", "+", "3", "*"], lambda o: o == 9), (["4", "13", "5", "/", "+"], lambda o: o == 6), (["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"], lambda o: o == 22)],
        ),
        (
            "Write ONLY a Python function `def min_edit_distance(a: str, b: str) -> int:` (Levenshtein distance) with no extra text.",
            "min_edit_distance",
            [(("horse", "ros"), lambda o: o == 3), (("intention", "execution"), lambda o: o == 5)],
        ),
    ]
    code_pass = 0
    for q, fn_name, tests in code_cases:
        r = await stream_chat(
            session, base_url, model, [{"role": "user", "content": q}], max_tokens=512, temperature=0.0, reasoning_effort="off"
        )
        src = r.get("text", "")
        m = re.search(r"```(?:python)?\s*(.*?)```", src, re.S)
        code = m.group(1) if m else src
        ns: dict[str, Any] = {}
        try:
            exec(code, ns)
            fn = ns[fn_name]
            all_ok = True
            for inp, check in tests:
                out = fn(*inp) if isinstance(inp, tuple) else fn(inp)
                if not check(out):
                    all_ok = False
                    break
            if all_ok:
                code_pass += 1
            else:
                print(f"    [CODE FAIL] {fn_name} failed unit test", flush=True)
        except Exception as exc:
            print(f"    [CODE ERR] {fn_name}: {exc}", flush=True)

    # C. Strict JSON schema adherence
    json_pass = 0
    for idx in range(4):
        q = (
            f"Return ONLY raw valid JSON (no markdown fences) with exact keys: "
            f'`"id"` (int={idx+1}), `"service"` (str), `"ports"` (list of 2 ints), `"enabled"` (bool=true).'
        )
        r = await stream_chat(
            session, base_url, model, [{"role": "user", "content": q}], max_tokens=160, temperature=0.0, reasoning_effort="off"
        )
        txt = (r.get("text") or "").strip()
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt)
        try:
            obj = json.loads(txt)
            if (
                obj.get("id") == idx + 1
                and isinstance(obj.get("service"), str)
                and isinstance(obj.get("ports"), list)
                and len(obj["ports"]) == 2
                and all(isinstance(x, int) for x in obj["ports"])
                and obj.get("enabled") is True
            ):
                json_pass += 1
        except Exception:
            print(f"    [JSON FAIL] #{idx}: {txt[:80]!r}", flush=True)

    print(
        f"  QUALITY SUMMARY: Math={math_pass}/{len(math_cases)}, Code={code_pass}/{len(code_cases)}, JSON={json_pass}/4",
        flush=True,
    )
    return {
        "math": f"{math_pass}/{len(math_cases)}",
        "code": f"{code_pass}/{len(code_cases)}",
        "json": f"{json_pass}/4",
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8013")
    ap.add_argument("--model", default="")
    ap.add_argument("--concurrency", default="1,4,8,16,32,64,96,128")
    ap.add_argument("--lengths", default="32768,131072,262144,524288,1000000")
    ap.add_argument("--capacity", default="16x131072")
    ap.add_argument("--skip", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    skip = set(x.strip() for x in args.skip.split(",") if x.strip())
    conn = aiohttp.TCPConnector(limit=256)
    async with aiohttp.ClientSession(connector=conn) as session:
        model = args.model
        if not model:
            async with session.get(f"{args.url}/v1/models") as resp:
                data = await resp.json()
                model = data["data"][0]["id"]
        print(f"Target: {args.url} | Model: {model}", flush=True)

        report: dict[str, Any] = {"url": args.url, "model": model}
        if "single" not in skip:
            report["single"] = await bench_single_stream(session, args.url, model)
        if "concurrency" not in skip:
            levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
            report["concurrency"] = await bench_concurrency(session, args.url, model, levels)
        if "long" not in skip:
            lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
            report["long_context"] = await bench_long_context_and_niah(session, args.url, model, lengths)
        if "capacity" not in skip and args.capacity:
            c_str, l_str = args.capacity.split("x")
            report["capacity"] = await bench_multi_long_capacity(session, args.url, model, int(c_str), int(l_str))
        if "quality" not in skip:
            report["quality"] = await bench_quality_suite(session, args.url, model)

        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            print(f"\nSaved full benchmark report to {args.out}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
