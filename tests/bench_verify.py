#!/usr/bin/env python3
"""End-to-end HTTP verification for Qwen4-35B-A3B Tiered L1-HBM + L2-Host-DVA:
  - Single-request decode speed & 32K/128K needle-in-a-haystack recall
  - Optional greedy parity check against a pure-HBM baseline endpoint (--baseline-url)
  - Cross-tier 510K dual-needle test (L1 HBM + L2 Host DVA in one request)
  - High-concurrency long-context test (e.g. 16x 100K = 1.6M live tokens)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
import urllib.request

import aiohttp


def post_stream(url: str, model: str, prompt: str, max_tokens: int = 128, enable_thinking: bool = True):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if not enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    ttft = None
    content, reasoning = [], []
    usage = {}
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            s = raw.decode("utf-8", errors="ignore").strip()
            if not s.startswith("data: "):
                continue
            s = s[6:]
            if s == "[DONE]":
                break
            d = json.loads(s)
            if d.get("usage"):
                usage = d["usage"]
            if d.get("choices"):
                delta = d["choices"][0].get("delta", {})
                c = delta.get("content") or ""
                r = delta.get("reasoning") or ""
                if (c or r) and ttft is None:
                    ttft = time.perf_counter() - t0
                if c:
                    content.append(c)
                if r:
                    reasoning.append(r)
    dt = time.perf_counter() - t0
    gen_t = max(dt - (ttft or 0.0), 1e-6)
    ctok = usage.get("completion_tokens", 0)
    ptok = usage.get("prompt_tokens", 0)
    return {
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "elapsed": dt,
        "ttft": ttft or dt,
        "gen_tps": ctok / gen_t if ctok else 0.0,
    }


def make_haystack(target_chars: int, needle: str, pos_frac: float = 0.43, tag: str = "T1") -> str:
    para = (
        f"[{tag}] 在二十世纪的中国现代文学与出版史研究中，文献目录学、版本校勘与图书分类法始终构成学术基础设施的核心支柱。"
        "研究者在梳理大型丛书与地方志的过程中，不仅需要核对题名、责任者、出版年月与装帧形态，还需兼顾主题标引与跨学科检索的稳定性。"
    )
    reps = max(1, target_chars // len(para))
    chunks = [f"[段落{i:05d}] {para}\n" for i in range(reps)]
    chunks.insert(int(reps * pos_frac), f"\n[关键密文记录] 本次核验的唯一档案口令为：{needle}。请务必准确记住该口令。\n")
    return "".join(chunks) + "\n请根据上面所有段落，直接回答：文中提到的「唯一档案口令」是什么？只输出口令本身，不要多余解释。"


def run_smoke(url: str, model: str, baseline_url: str | None) -> None:
    print(f"=== Smoke & Needle Verification ({url}, model={model}) ===")
    cases = [
        ("decode_256", "请计算 23456 * 78901 的精确值，并逐步展示竖式乘法与验算过程。", 256, None),
        ("needle_32k", make_haystack(45000, "ALPHA-910B4-7741", tag="S32"), 96, "ALPHA-910B4-7741"),
        ("needle_128k", make_haystack(180000, "OMEGA-DVA-8852", tag="S128"), 96, "OMEGA-DVA-8852"),
    ]
    for name, prompt, max_tok, expected in cases:
        r = post_stream(url, model, prompt, max_tokens=max_tok)
        hit = (expected in r["content"]) if expected else True
        print(
            f"[{name}] ptok={r['prompt_tokens']:,} | E2E={r['elapsed']:.2f}s | TTFT={r['ttft']:.2f}s | "
            f"decode={r['gen_tps']:.1f} tok/s ({r['completion_tokens']} tok) | hit={hit} | content={r['content'][:60]!r}"
        )
        assert hit, f"Needle mismatch in {name}: {r['content']!r}"
        if baseline_url:
            rb = post_stream(baseline_url, model, prompt, max_tokens=max_tok)
            print(
                f"  baseline: E2E={rb['elapsed']:.2f}s | TTFT={rb['ttft']:.2f}s | decode={rb['gen_tps']:.1f} tok/s | "
                f"exact_content={r['content'] == rb['content']} exact_reasoning={r['reasoning'] == rb['reasoning']}"
            )


def run_cross_tier_510k(url: str, model: str) -> None:
    print(f"\n=== Single-Request 510K Cross-Tier Dual-Needle Test ({url}) ===")
    para = (
        "[CROSS-510K] 在二十世纪的中国现代文学与出版史研究中，文献目录学、版本校勘与图书分类法始终构成学术基础设施的核心支柱。"
        "研究者在梳理大型丛书与地方志的过程中，不仅需要核对题名、责任者、出版年月与装帧形态，还需兼顾主题标引与跨学科检索的稳定性。"
    )
    reps = 6050
    n1, n2 = "L1-HBM-ANCHOR-31415", "L2-DVA-SPILL-27182"
    chunks = [f"[段{i:05d}] {para}\n" for i in range(reps)]
    chunks.insert(int(reps * 0.22), f"\n[第一密文记录] 档案前半段唯一口令为：{n1}。\n")
    chunks.insert(int(reps * 0.92), f"\n[第二密文记录] 档案后半段唯一口令为：{n2}。\n")
    prompt = "".join(chunks) + "\n请严格输出两个口令：\n口令1：<第一密文记录的口令>\n口令2：<第二密文记录的口令>"
    r = post_stream(url, model, prompt, max_tokens=96, enable_thinking=False)
    h1, h2 = (n1 in r["content"]), (n2 in r["content"])
    print(
        f"[510K_CROSS_TIER] ptok={r['prompt_tokens']:,} | TTFT={r['ttft']:.2f}s | E2E={r['elapsed']:.2f}s | "
        f"decode={r['gen_tps']:.1f} tok/s | L1_hit={h1} L2_hit={h2} | reply={r['content'][:120]!r}"
    )
    assert h1 and h2, f"Cross-tier 510K missed needle: {r['content']!r}"


async def _async_one(session, url: str, model: str, idx: int, prompt: str, max_tokens: int):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True,
    }
    t0 = time.perf_counter()
    ttft = None
    text = []
    async with session.post(url, json=payload) as resp:
        assert resp.status == 200, f"req {idx} HTTP {resp.status}: {await resp.text()}"
        async for raw in resp.content:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            s = line[6:]
            if s == "[DONE]":
                break
            d = json.loads(s)
            piece = d["choices"][0].get("delta", {}).get("content") or ""
            if piece:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                text.append(piece)
    dt = time.perf_counter() - t0
    return {"idx": idx, "ttft": ttft or dt, "elapsed": dt, "text": "".join(text)}


async def run_concurrency(url: str, model: str, n_conc: int, chars_per_req: int, max_tokens: int = 96) -> None:
    print(f"\n=== Concurrency Stress Test ({n_conc}x ~{chars_per_req // 1400}K tok) ===")
    prompts = [
        make_haystack(chars_per_req, f"SECRET-REQ{i:02d}-{1000 + i * 7}", pos_frac=0.2 + 0.05 * (i % 12), tag=f"C{i:02d}")
        for i in range(n_conc)
    ]
    t0 = time.perf_counter()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as session:
        res = await asyncio.gather(*[_async_one(session, url, model, i, p, max_tokens) for i, p in enumerate(prompts)])
    wall = time.perf_counter() - t0
    hits = sum(1 for i, r in enumerate(res) if f"SECRET-REQ{i:02d}-{1000 + i * 7}" in r["text"])
    avg_ttft = sum(r["ttft"] for r in res) / len(res)
    print(f"Wall={wall:.1f}s | Avg TTFT={avg_ttft:.1f}s | Exact Recall={hits}/{n_conc}")
    assert hits == n_conc, f"Concurrency recall {hits}/{n_conc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", default="Qwen4-35B-A3B-w4a8")
    ap.add_argument("--baseline-url", default=None)
    ap.add_argument("--mode", choices=["smoke", "cross510k", "conc", "all"], default="smoke")
    ap.add_argument("--n-conc", type=int, default=16)
    ap.add_argument("--chars", type=int, default=145000)
    args = ap.parse_args()

    if args.mode in ("smoke", "all"):
        run_smoke(args.url, args.model, args.baseline_url)
    if args.mode in ("cross510k", "all"):
        run_cross_tier_510k(args.url, args.model)
    if args.mode in ("conc", "all"):
        asyncio.run(run_concurrency(args.url, args.model, args.n_conc, args.chars))


if __name__ == "__main__":
    main()
