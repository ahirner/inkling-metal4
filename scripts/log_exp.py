#!/usr/bin/env python3
"""Append an experiment JSON summary to results.tsv."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TSV = ROOT / "results.tsv"

BASE_TPS = 33.50   # Updated once EXP-000 completes
DSPARK_TPS = 37.30 # Updated once EXP-001 completes


def load_baselines():
    base, dspark = None, None
    if TSV.exists():
        for line in TSV.read_text().splitlines()[1:]:
            if not line.strip():
                continue
            cols = line.split("\t")
            if cols[0] == "EXP-000":
                base = float(cols[5])
            elif cols[0] == "EXP-001":
                dspark = float(cols[5])
    return base, dspark


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--track", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--status", required=True, choices=["baseline", "keep", "discard", "crash"])
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    d = json.loads(args.json.read_text())
    base, dspark = load_baselines()
    tps = float(d["decode_tps"])
    if args.id == "EXP-000":
        base = tps
    if args.id == "EXP-001":
        dspark = tps
    sp_base = f"{tps / base:.2f}x" if base else "1.00x"
    sp_dspark = f"{tps / dspark:.2f}x" if dspark else "-"

    row = [
        args.id,
        d["timestamp"],
        args.track,
        args.name,
        args.status,
        f"{tps:.2f}",
        f"{d['prose_tps']:.2f}",
        f"{d['code_tps']:.2f}",
        f"{d['long_tps']:.2f}",
        f"{d['e2e_tps']:.2f}",
        f"{d['prefill_1k_tps']:.1f}",
        f"{d['ttft_1k_ms']:.1f}",
        sp_base,
        sp_dspark,
        d["quality_status"],
        args.notes.replace("\t", " ").replace("\n", " "),
    ]
    with TSV.open("a") as f:
        f.write("\t".join(row) + "\n")
    print("Logged:", "\t".join(row[:14]))


if __name__ == "__main__":
    main()
