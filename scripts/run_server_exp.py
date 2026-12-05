#!/usr/bin/env python3
"""Launch a llama-server configuration, run immutable eval_harness, log to results.tsv, and stop server."""
import argparse
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INKLING_DIR = Path(os.environ.get("INKLING_LLAMA_DIR", str(Path.home() / "local-models/inkling-2-mini")))
DEFAULT_SERVER = INKLING_DIR / "llama.cpp/llama-server"
DEFAULT_MODEL = INKLING_DIR / "gguf/Inkling-2-Mini-UD-Q8_K_XL.gguf"
DEFAULT_DRAFT = INKLING_DIR / "gguf/dspark-Inkling-2-Mini-Q8_0.gguf"


def wait_ready(port: int, proc: subprocess.Popen, timeout: int = 180):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                d = json.load(r)
                if d.get("data"):
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("Server startup timed out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--track", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--server", type=Path, default=DEFAULT_SERVER)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--draft", type=Path, default=None)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--env", nargs="*", default=[], help="KEY=VAL pairs")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--notes", default="")
    ap.add_argument("--best-tps", type=float, default=41.18)
    args = ap.parse_args()

    cmd = [
        str(args.server),
        "--model", str(args.model),
        "--alias", "inkling-2-mini",
        "--jinja",
        "--ctx-size", str(args.ctx),
        "--n-gpu-layers", "99",
        "--flash-attn", "on",
        "--parallel", "1",
        "--temp", "1.0", "--top-p", "1.0", "--top-k", "0", "--min-p", "0.0",
        "--host", "127.0.0.1", "--port", str(args.port),
    ]
    if args.draft:
        cmd += ["--model-draft", str(args.draft), "--spec-type", "draft-dspark", "--n-gpu-layers-draft", "99"]
    if args.extra_args:
        cmd += shlex.split(args.extra_args)

    env = dict(os.environ)
    for k in ("MTL_DEBUG_LAYER", "MTL_SHADER_VALIDATION"):
        env.pop(k, None)
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    log_path = ROOT / "logs" / f"{args.id.lower()}.log"
    out_json = ROOT / "results" / f"{args.id.lower()}.json"
    print(f"=== Running {args.id}: {args.name} ===", flush=True)
    print("CMD:", " ".join(cmd), flush=True)

    with log_path.open("w") as logf:
        proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT)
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
            status = "keep" if (q_ok and tps > args.best_tps) else "discard"
            subprocess.check_call([
                sys.executable, str(ROOT / "scripts/log_exp.py"),
                "--id", args.id, "--track", args.track, "--name", args.name,
                "--status", status, "--json", str(out_json), "--notes", args.notes,
            ])
        except Exception as e:
            print(f"ERROR in {args.id}: {e}", file=sys.stderr)
            raise
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
