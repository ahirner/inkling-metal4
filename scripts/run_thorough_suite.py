#!/usr/bin/env python3
"""Run thorough_eval.py apples-to-apples across llama.cpp baseline and Metal 4 profiles."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


def wait_ready(url: str, timeout: int = 180) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


PROFILES = {
    "llama_cpp": {
        "kind": "local-model",
        "out": "results/eval_v2_llama_cpp.json",
    },
    "m4_fast_v12_1": {
        "kind": "metal4",
        "out": "results/eval_v2_m4_fast_v12_1.json",
        "args": [
            "--model", str(MODELS / "inkling-surg-q4_0-outq4_0.gguf"),
            "--dspark", str(MODELS / "dspark-surg-q4.gguf"),
            "--ctx", "32768", "--n-draft", "7", "--top-k", "2",
            "--moe-q2", "4", "--moe-asym", "1",
            "--accept-delta", "3.25", "--conf-boost", "1.5", "--ngram",
        ],
    },
    "m4_exact_q2s16": {
        "kind": "metal4",
        "out": "results/eval_v2_m4_exact_q2s16.json",
        "args": [
            "--model", str(MODELS / "inkling-surg-q4_0-outq4_0.gguf"),
            "--dspark", str(MODELS / "dspark-surg-q4.gguf"),
            "--ctx", "32768", "--n-draft", "7", "--top-k", "2",
            "--moe-q2", "4", "--moe-asym", "1",
            "--accept-delta", "0.0", "--ngram",
        ],
    },
    "m4_nvfp4_top3": {
        "kind": "metal4",
        "out": "results/eval_v2_m4_nvfp4_top3.json",
        "args": [
            "--model", str(MODELS / "inkling-surg-q4_0-outq4_0.gguf"),
            "--dspark", str(MODELS / "dspark-surg-q4.gguf"),
            "--ctx", "32768", "--n-draft", "7", "--top-k", "3",
            "--moe-q2", "0", "--moe-asym", "1",
            "--accept-delta", "2.5", "--conf-boost", "1.5", "--ngram",
        ],
    },
    "m4_q8_top4_exact": {
        "kind": "metal4",
        "out": "results/eval_v2_m4_q8_top4_exact.json",
        "args": [
            "--model", str(MODELS / "inkling-surg-q8.gguf"),
            "--dspark", str(MODELS / "dspark-q4_0.gguf"),
            "--ctx", "32768", "--n-draft", "3", "--top-k", "4",
            "--moe-q2", "0", "--accept-delta", "0.0", "--ngram",
        ],
    },
    "m4_q8_top8_exact": {
        "kind": "metal4",
        "out": "results/eval_v2_m4_q8_top8_exact.json",
        "args": [
            "--model", str(MODELS / "inkling-surg-q8.gguf"),
            "--ctx", "32768", "--top-k", "8",
            "--moe-q2", "0", "--accept-delta", "0.0", "--ngram",
        ],
    },
    "m4_q4_top8_ds3_d0": {
        "kind": "metal4",
        "out": "results/eval_v2_m4_q4_top8_ds3_d0.json",
        "args": [
            "--model", str(MODELS / "inkling-surg-q4_0-outq4_0.gguf"),
            "--dspark", str(MODELS / "dspark-surg-q4.gguf"),
            "--ctx", "32768", "--n-draft", "3", "--top-k", "8",
            "--moe-q2", "0", "--accept-delta", "0.0", "--ngram",
        ],
    },
    "m4_q4_top6_ds3_d0": {
        "kind": "metal4",
        "out": "results/eval_v2_m4_q4_top6_ds3_d0.json",
        "args": [
            "--model", str(MODELS / "inkling-surg-q4_0-outq4_0.gguf"),
            "--dspark", str(MODELS / "dspark-surg-q4.gguf"),
            "--ctx", "32768", "--n-draft", "3", "--top-k", "6",
            "--moe-q2", "0", "--accept-delta", "0.0", "--ngram",
        ],
    },
    "m4_q4_top4_ds3_d0": {
        "kind": "metal4",
        "out": "results/eval_v2_m4_q4_top4_ds3_d0.json",
        "args": [
            "--model", str(MODELS / "inkling-surg-q4_0-outq4_0.gguf"),
            "--dspark", str(MODELS / "dspark-surg-q4.gguf"),
            "--ctx", "32768", "--n-draft", "3", "--top-k", "4",
            "--moe-q2", "0", "--accept-delta", "0.0", "--ngram",
        ],
    },
    "m4_q4_top4_ds5_d1_5": {
        "kind": "metal4",
        "out": "results/eval_v2_m4_q4_top4_ds5_d1_5.json",
        "args": [
            "--model", str(MODELS / "inkling-surg-q4_0-outq4_0.gguf"),
            "--dspark", str(MODELS / "dspark-surg-q4.gguf"),
            "--ctx", "32768", "--n-draft", "5", "--top-k", "4",
            "--moe-q2", "0", "--accept-delta", "1.5", "--ngram",
        ],
    },
    "m4_v156_default": {
        "kind": "metal4",
        "out": "results/eval_v2_m4_v156_nvfp4a_dk2_optk_q2.json",
        "args": [
            "--model", str(MODELS / "inkling-surg-q4_0-outq4_0.gguf"),
            "--dspark", str(MODELS / "dspark-surg-q4.gguf"),
            "--ctx", "262144", "--nvfp4a", "--top-k", "8",
            "--moe-v12-mode", "1", "--moe-draft-k", "2",
            "--n-draft", "7", "--tau", "-1",
            "--tree-thresh", "1.5", "--tree-b-k", "1",
            "--dspark-lm-q2", "1", "--accept-delta", "0.0", "--ngram",
        ],
    },
    "m4_v145_default": {
        "kind": "metal4",
        "out": "results/eval_v2_m4_v14_safe8_3_nd4_tree_d0.json",
        "args": [
            "--model", str(MODELS / "inkling-surg-q4_0-outq4_0.gguf"),
            "--dspark", str(MODELS / "dspark-surg-q4.gguf"),
            "--ctx", "262144", "--nvfp4a", "--top-k", "8",
            "--moe-v12-mode", "1", "--moe-draft-k", "3",
            "--n-draft", "4", "--tree-thresh", "1.5", "--tree-b-k", "1",
            "--accept-delta", "0.0", "--ngram",
        ],
    },
    "m4_v156_vq6_s16": {
        "kind": "metal4",
        "out": "results/eval_v2_m4_v156_vq6_s16_dk2_optk.json",
        "args": [
            "--model", str(MODELS / "inkling-surg-q4_0-outq4_0.gguf"),
            "--dspark", str(MODELS / "dspark-surg-q4.gguf"),
            "--ctx", "262144", "--nvfp4a", "--moe-vq", "6", "--top-k", "8",
            "--moe-v12-mode", "1", "--moe-draft-k", "2",
            "--n-draft", "7", "--tau", "-1",
            "--tree-thresh", "1.5", "--tree-b-k", "1",
            "--accept-delta", "0.0", "--ngram",
        ],
    },
    "m4_q4_q2s16_top4_ds5_d0": {
        "kind": "metal4",
        "out": "results/eval_v2_m4_q4_q2s16_top4_ds5_d0.json",
        "args": [
            "--model", str(MODELS / "inkling-surg-q4_0-outq4_0.gguf"),
            "--dspark", str(MODELS / "dspark-surg-q4.gguf"),
            "--ctx", "32768", "--n-draft", "5", "--top-k", "4",
            "--moe-q2", "4", "--accept-delta", "0.0", "--ngram",
        ],
    },
}


def run_profile(name: str):
    cfg = PROFILES[name]
    out_path = ROOT / cfg["out"]
    print(f"\n============================================================", flush=True)
    print(f"STARTING PROFILE: {name}", flush=True)
    print(f"============================================================", flush=True)
    proc = None
    try:
        if cfg["kind"] == "local-model":
            subprocess.run(["local-model", "use", "inkling-llama"], check=True)
        else:
            subprocess.run(["local-model", "stop"], check=False)
            cmd = [sys.executable, str(ROOT / "scripts/metal4_server.py"), "--port", "8002", *cfg["args"]]
            log_file = (ROOT / f"logs/eval_{name}.log")
            log_file.parent.mkdir(parents=True, exist_ok=True)
            lf = log_file.open("w")
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            if not wait_ready("http://127.0.0.1:8002/v1", timeout=180):
                raise RuntimeError(f"Server {name} failed to become ready; see {log_file}")

        subprocess.run(
            [
                sys.executable, str(ROOT / "bench/thorough_eval.py"),
                "--url", "http://127.0.0.1:8002/v1",
                "--model", "inkling-2-mini",
                "--label", name,
                "--out", str(out_path),
            ],
            check=True,
        )
    finally:
        if cfg["kind"] == "local-model":
            subprocess.run(["local-model", "stop"], check=False)
        elif proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
        time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profiles", nargs="+", choices=list(PROFILES.keys()))
    args = ap.parse_args()
    for name in args.profiles:
        run_profile(name)

    print("\n================ COMPARISON TABLE ================", flush=True)
    print(f"{'Profile':18s} | {'Core':10s} | {'All':7s} | {'Degen':5s} | {'Dec t/s':8s} | {'Wall s':7s} | {'None':6s} | {'Low':6s} | {'High':6s}", flush=True)
    print("-" * 96, flush=True)
    for name in args.profiles:
        p = ROOT / PROFILES[name]["out"]
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        be = d["by_effort"]
        print(
            f"{name:18s} | {d['core_passed']:2d}/{d['core_tasks']:2d} {d['core_pct']:4.1f}% | "
            f"{d['total_passed']:2d}/{d['total_tasks']:2d}   | {d['degenerate_count']:5d} | "
            f"{d['mean_decode_tps']:8.1f} | {d['total_time_s']:7.1f} | "
            f"{be.get('none',{}).get('pct',0):5.1f}% | {be.get('low',{}).get('pct',0):5.1f}% | {be.get('high',{}).get('pct',0):5.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
