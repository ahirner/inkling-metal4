#!/usr/bin/env python3
"""
Immutable Autoresearch Benchmark & Quality Verification Harness for Inkling-2-Mini.

DO NOT MODIFY BENCHMARK PROMPTS OR METRIC DEFINITIONS AFTER BASELINE IS RECORDED.
Measures:
  1. prose_256:  Database transaction explanation (same prompt as local-model bench), 256 tokens
  2. code_256:   C++ lock-free ring buffer implementation, 256 tokens
  3. long_512:   Sustained 512-token generation (tests KV/context scaling)
  4. prefill_1k: ~1024-token technical document + summary (64 tokens), tests prefill & TTFT

Primary North Star Metric:
  decode_tps = mean of predicted_per_second across (prose_256, code_256, long_512)
  e2e_tps    = total_output_tokens / total_wall_seconds across decode tasks
  prefill_tps = prompt_per_second on prefill_1k

Quality Guardrail:
  - Compares deterministic (temp=0) output prefix / token overlap vs baseline reference
  - Checks coherence, non-repetition, and factual/code sanity markers
"""
import argparse
import difflib
import json
import os
import statistics
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF_PATH = ROOT / "bench" / "baseline_reference.json"

PROMPTS = {
    "prose_256": {
        "max_tokens": 256,
        "prompt": (
            "Explain how a database transaction works, including atomicity, consistency, "
            "isolation, durability, a bank-transfer example, and common implementation "
            "tradeoffs. Write a detailed answer of at least 600 words. Do not include a preamble."
        ),
        "must_contain": ["atom", "transact"],
    },
    "code_256": {
        "max_tokens": 256,
        "prompt": (
            "Write a complete, single-header C++20 single-producer single-consumer (SPSC) "
            "lock-free ring buffer using std::atomic with acquire/release memory ordering, "
            "cache-line padding to prevent false sharing, and push/pop methods."
        ),
        "must_contain": ["atomic", "ring"],
    },
    "long_512": {
        "max_tokens": 512,
        "prompt": (
            "Derive the roofline performance model for transformer LLM inference on unified "
            "memory GPUs, comparing prefill vs decode, KV cache bandwidth, GQA, MoE active "
            "parameters, and speculative decoding acceptance rate. Be rigorous and detailed."
        ),
        "must_contain": ["bandwidth", "decode"],
    },
    "prefill_1k": {
        "max_tokens": 64,
        "prompt": (
            "Analyze the following system architecture notes and list the 3 primary bottlenecks "
            "in concise bullet points.\n\n"
            + (
                "Architecture Note Block: Modern Mixture-of-Experts looped transformers execute a "
                "prelude of 6 layers, a recurrent core of 12 physical layers iterated 3 times with "
                "cross-pass low-rank gated residual controllers and block attention residuals, and "
                "a 6-layer coda. Each layer pairs grouped-query sliding-window or global attention "
                "with causal short convolutions of kernel width 4, learned relative position bias "
                "projections over 16 basis channels up to extent 1024, per-query attention sinks, "
                "L2 Q/K/R clipping, and 128 routed MoE experts with top-8 sigmoid gating and SiTU "
                "activations. On Apple Silicon unified memory architectures, single-token decode is "
                "dominated by reading active weights and dispatch latency across 48 logical layers, "
                "while speculative verification with a 3-layer DSpark block-diffusion drafter "
                "amortizes dense attention and vocabulary projection weights across K candidate "
                "tokens while introducing expert fan-out across the 128-expert pool.\n"
            )
            * 8
            + "\nSummarize the 3 primary bottlenecks now."
        ),
        "must_contain": ["bottleneck"],
    },
}


def query_server(base_url: str, model: str, prompt: str, max_tokens: int, timeout: int = 180):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    ttft = None
    chunks = []
    reasoning = []
    usage = {}
    timings = {}
    finish = None
    done = False

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                done = True
                break
            data = json.loads(data_str)
            if data.get("error"):
                raise RuntimeError(f"Server error: {data['error']}")
            if data.get("usage"):
                usage = data["usage"]
            if data.get("timings"):
                timings = data["timings"]
            for ch in data.get("choices", []):
                delta = ch.get("delta", {})
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or r) and ttft is None:
                    ttft = time.monotonic() - t0
                if c:
                    chunks.append(c)
                if r:
                    reasoning.append(r)
                finish = ch.get("finish_reason") or finish

    wall_s = time.monotonic() - t0
    full_text = "".join(reasoning) + "\n" + "".join(chunks)
    out_tokens = usage.get("completion_tokens") or timings.get("predicted_n") or 0
    prompt_tokens = usage.get("prompt_tokens") or timings.get("prompt_n") or 0

    decode_tps = timings.get("predicted_per_second")
    if not decode_tps and out_tokens > 1 and ttft is not None and wall_s > ttft:
        decode_tps = (out_tokens - 1) / (wall_s - ttft)
    elif not decode_tps and out_tokens > 0:
        decode_tps = out_tokens / wall_s

    prefill_tps = timings.get("prompt_per_second")
    if not prefill_tps and prompt_tokens > 0 and ttft:
        prefill_tps = prompt_tokens / ttft

    return {
        "prompt_tokens": prompt_tokens,
        "output_tokens": out_tokens,
        "wall_s": round(wall_s, 4),
        "ttft_ms": round((ttft or wall_s) * 1000.0, 2),
        "decode_tps": round(decode_tps or 0.0, 2),
        "e2e_tps": round(out_tokens / wall_s if wall_s > 0 else 0.0, 2),
        "prefill_tps": round(prefill_tps or 0.0, 2),
        "draft_n": timings.get("draft_n"),
        "draft_n_accepted": timings.get("draft_n_accepted"),
        "finish_reason": finish,
        "done": done,
        "reasoning": "".join(reasoning),
        "content": "".join(chunks),
        "full_text": full_text,
        "timings": timings,
    }


def check_quality(results: dict, ref: dict | None):
    issues = []
    exact_matches = 0
    sim_scores = []

    for name, cfg in PROMPTS.items():
        r = results[name]
        txt = r["full_text"].lower()
        if r["output_tokens"] < min(32, cfg["max_tokens"]):
            issues.append(f"{name}: too few tokens ({r['output_tokens']})")
        # Repetition / collapse check
        words = txt.split()
        if len(words) > 40:
            uniq_ratio = len(set(words)) / len(words)
            if uniq_ratio < 0.18:
                issues.append(f"{name}: degenerate repetition (uniq_ratio={uniq_ratio:.2f})")
        for kw in cfg["must_contain"]:
            if kw not in txt:
                issues.append(f"{name}: missing expected keyword '{kw}'")

        if ref and name in ref:
            ref_txt = ref[name]["full_text"]
            cur_txt = r["full_text"]
            if cur_txt == ref_txt:
                exact_matches += 1
                sim_scores.append(1.0)
            else:
                ratio = difflib.SequenceMatcher(None, ref_txt[:800], cur_txt[:800]).ratio()
                sim_scores.append(ratio)

    mean_sim = round(statistics.mean(sim_scores), 4) if sim_scores else 1.0
    if issues:
        status = f"FAIL ({'; '.join(issues)})"
    elif ref and exact_matches == len(PROMPTS):
        status = "EXACT_MATCH"
    elif ref:
        status = f"PASS (sim={mean_sim:.3f}, exact={exact_matches}/{len(PROMPTS)})"
    else:
        status = "BASELINE_REF"
    return status, mean_sim, issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8002/v1")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--save-baseline", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--quick", action="store_true", help="Run 1 repeat for rapid autoresearch screening")
    args = ap.parse_args()

    repeats = 1 if args.quick else args.repeats

    # Warmup
    print("Warming up server...", flush=True)
    _ = query_server(args.url, args.model, "Hello, reply in one sentence.", 24)

    ref = json.loads(REF_PATH.read_text()) if REF_PATH.exists() and not args.save_baseline else None

    task_runs = {}
    task_medians = {}

    for name, cfg in PROMPTS.items():
        runs = []
        for rep in range(repeats):
            r = query_server(args.url, args.model, cfg["prompt"], cfg["max_tokens"])
            runs.append(r)
            acc_str = ""
            if r["draft_n"]:
                acc_rate = r["draft_n_accepted"] / max(1, r["draft_n"])
                acc_str = f" | draft={r['draft_n_accepted']}/{r['draft_n']} ({acc_rate:.1%})"
            print(
                f"  [{name} #{rep+1}] decode={r['decode_tps']:.2f} t/s | e2e={r['e2e_tps']:.2f} t/s "
                f"| pp={r['prefill_tps']:.1f} t/s | ttft={r['ttft_ms']:.1f}ms | n={r['output_tokens']}{acc_str}",
                flush=True,
            )
        task_runs[name] = runs
        # Pick median run by decode_tps
        runs_sorted = sorted(runs, key=lambda x: x["decode_tps"])
        med = runs_sorted[len(runs_sorted) // 2]
        task_medians[name] = med

    decode_tasks = ["prose_256", "code_256", "long_512"]
    mean_decode_tps = round(statistics.mean(task_medians[k]["decode_tps"] for k in decode_tasks), 2)
    tot_out = sum(task_medians[k]["output_tokens"] for k in decode_tasks)
    tot_wall = sum(task_medians[k]["wall_s"] for k in decode_tasks)
    e2e_tps = round(tot_out / tot_wall, 2)
    prefill_1k_tps = task_medians["prefill_1k"]["prefill_tps"]
    ttft_1k_ms = task_medians["prefill_1k"]["ttft_ms"]
    ttft_short_ms = round(statistics.mean(task_medians[k]["ttft_ms"] for k in decode_tasks), 2)

    q_status, mean_sim, issues = check_quality(task_medians, ref)

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "decode_tps": mean_decode_tps,
        "e2e_tps": e2e_tps,
        "prose_tps": task_medians["prose_256"]["decode_tps"],
        "code_tps": task_medians["code_256"]["decode_tps"],
        "long_tps": task_medians["long_512"]["decode_tps"],
        "prefill_1k_tps": prefill_1k_tps,
        "ttft_short_ms": ttft_short_ms,
        "ttft_1k_ms": ttft_1k_ms,
        "quality_status": q_status,
        "similarity": mean_sim,
        "tasks": task_medians,
    }

    if args.save_baseline:
        REF_PATH.write_text(json.dumps(task_medians, indent=2))
        print(f"Saved baseline reference to {REF_PATH}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2))

    print("\n=== SUMMARY ===")
    print(f"  Mean Decode TPS : {mean_decode_tps:.2f} tok/s  (prose={summary['prose_tps']}, code={summary['code_tps']}, long={summary['long_tps']})")
    print(f"  End-to-End TPS  : {e2e_tps:.2f} tok/s")
    print(f"  Prefill 1K TPS  : {prefill_1k_tps:.2f} tok/s  (TTFT 1K={ttft_1k_ms:.1f}ms, short={ttft_short_ms:.1f}ms)")
    print(f"  Quality         : {q_status}")


if __name__ == "__main__":
    main()
