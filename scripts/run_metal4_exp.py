#!/usr/bin/env python3
"""Launch InklingMetal4 OpenAI server, run immutable eval_harness.py, log to results.tsv."""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def wait_ready(port: int, proc: subprocess.Popen, timeout: int = 120):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"Metal4 server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                d = json.load(r)
                if d.get("data"):
                    return
        except Exception:
            pass
        time.sleep(0.25)
    raise RuntimeError("Metal4 server startup timed out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--track", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dspark", default="")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--n-draft", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--top-k-core", type=int, default=0)
    ap.add_argument("--top-k-pass", default="")
    ap.add_argument("--moe-q2", type=int, default=0)
    ap.add_argument("--attn-q2", type=int, default=0)
    ap.add_argument("--moe-pool", type=int, default=0)
    ap.add_argument("--moe-asym", type=int, default=0)
    ap.add_argument("--skip-p1-moe", type=int, default=0)
    ap.add_argument("--dspark-lm-q2", type=int, default=0)
    ap.add_argument("--lm-q2", type=int, default=0)
    ap.add_argument("--conf-boost", type=float, default=0.0)
    ap.add_argument("--accept-delta", type=float, default=0.0)
    ap.add_argument("--n-passes", type=int, default=3)
    ap.add_argument("--tau", type=float, default=0.0)
    ap.add_argument("--ngram", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--notes", default="")
    ap.add_argument("--best-tps", type=float, default=47.74)
    ap.add_argument("--force-status", default="")
    args = ap.parse_args()

    cmd = [
        sys.executable, str(ROOT / "scripts/metal4_server.py"),
        "--model", args.model,
        "--ctx", str(args.ctx),
        "--port", str(args.port),
        "--n-draft", str(args.n_draft),
        "--top-k", str(args.top_k),
        "--top-k-core", str(args.top_k_core),
        "--moe-q2", str(args.moe_q2),
        "--attn-q2", str(args.attn_q2),
        "--moe-pool", str(args.moe_pool),
        "--moe-asym", str(args.moe_asym),
        "--skip-p1-moe", str(args.skip_p1_moe),
        "--dspark-lm-q2", str(args.dspark_lm_q2),
        "--lm-q2", str(args.lm_q2),
        "--conf-boost", str(args.conf_boost),
        "--accept-delta", str(args.accept_delta),
        "--n-passes", str(args.n_passes),
        "--tau", str(args.tau),
    ]
    if args.top_k_pass:
        cmd += ["--top-k-pass", args.top_k_pass]
    if args.dspark:
        cmd += ["--dspark", args.dspark]
    if args.ngram:
        cmd.append("--ngram")

    log_path = ROOT / "logs" / f"{args.id.lower()}.log"
    out_json = ROOT / "results" / f"{args.id.lower()}.json"
    print(f"=== Running {args.id}: {args.name} ===", flush=True)

    with log_path.open("w") as logf:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT)
        try:
            wait_ready(args.port, proc)
            bench_cmd = [
                sys.executable, str(ROOT / "bench/eval_harness.py"),
                "--url", f"http://127.0.0.1:{args.port}/v1",
                "--out", str(out_json),
                "--repeats", str(args.repeats),
            ]
            if args.quick:
                bench_cmd.append("--quick")
            subprocess.check_call(bench_cmd)
            res = json.loads(out_json.read_text())
            tps = float(res["decode_tps"])
            q_ok = not res["quality_status"].startswith("FAIL")
            status = args.force_status or ("keep" if (q_ok and tps > args.best_tps) else "discard")
            subprocess.check_call([
                sys.executable, str(ROOT / "scripts/log_exp.py"),
                "--id", args.id, "--track", args.track, "--name", args.name,
                "--status", status, "--json", str(out_json), "--notes", args.notes,
            ])
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
