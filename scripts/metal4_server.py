#!/usr/bin/env python3
"""OpenAI-compatible HTTP/SSE server for InklingMetal4 native Metal 4 engine."""
import argparse
import ctypes
import json
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TOK_MSG_MODEL = 200001
TOK_CONTENT_TEXT = 200004
TOK_EOS = 200006
TOK_CONTENT_THINK = 200008
TOK_END_MSG = 200010
TOK_EOT = 199999

EFFORT_MAP = {
    "none": "0", "minimal": "0.1", "low": "0.2", "medium": "0.7",
    "high": "0.9", "xhigh": "0.99", "max": "0.99",
}


class InklingGenStats(ctypes.Structure):
    _fields_ = [
        ("prefill_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("prompt_tokens", ctypes.c_int32),
        ("generated_tokens", ctypes.c_int32),
        ("draft_n", ctypes.c_int32),
        ("draft_accepted", ctypes.c_int32),
    ]


TOKEN_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_void_p)


def format_inkling_prompt(messages: list, effort=None) -> str:
    role_tok = {
        "user": "<|message_user|>",
        "assistant": "<|message_model|>",
        "system": "<|message_system|>",
        "tool": "<|message_tool|>",
    }
    if effort is None:
        eff_str = "0.9"
    elif isinstance(effort, str):
        eff_str = EFFORT_MAP.get(effort.strip(), effort.strip())
    else:
        eff_str = "0" if float(effort) == 0.0 else str(float(effort))

    out = []
    effort_emitted = False
    for m in messages:
        role = m["role"]
        if not effort_emitted and role != "system":
            out.append(f"<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>")
            effort_emitted = True
        rt = role_tok[role]
        content = m.get("content") or ""
        out.append(f"{rt}<|content_text|>{content}<|end_message|>")
    if not effort_emitted:
        out.append(f"<|message_system|><|content_text|>Thinking effort level: {eff_str}<|end_message|>")
    return "".join(out)


class Metal4Runtime:
    def __init__(self, model_path: str, dspark_path: str, max_ctx: int,
                 n_draft: int, top_k: int, n_passes: int, tau: float, ngram: bool,
                 moe_q2: int = 0, attn_q2: int = 0, top_k_core: int = 0,
                 accept_delta: float = 0.0, tk_pass: tuple = (0, 0, 0),
                 moe_pool: int = 0, moe_asym: int = 0, skip_p1_moe: int = 0,
                 dspark_lm_q2: int = 0, lm_q2: int = 0, conf_boost: float = 0.0):
        self.lock = threading.Lock()
        self.tok_lib = ctypes.CDLL(str(ROOT / "build/libtok_bridge.dylib"))
        self.tok_lib.tok_open.restype = ctypes.c_void_p
        self.tok_lib.tok_encode.restype = ctypes.c_int32
        self.tok_lib.tok_piece.restype = ctypes.c_int32

        self.eng_lib = ctypes.CDLL(str(ROOT / "build/libinkling_metal4.dylib"))
        self.eng_lib.inkling_create.restype = ctypes.c_void_p
        self.eng_lib.inkling_generate.restype = ctypes.c_int

        self.tok_h = ctypes.c_void_p(self.tok_lib.tok_open(model_path.encode()))
        if not self.tok_h.value:
            raise RuntimeError(f"Failed to load tokenizer from {model_path}")

        self.eng_h = ctypes.c_void_p(self.eng_lib.inkling_create(
            model_path.encode(),
            dspark_path.encode() if dspark_path else b"",
            str(ROOT / "engine/kernels.metal").encode(),
            str(ROOT / "engine/dspark_kernels.metal").encode(),
            ctypes.c_uint32(max_ctx),
        ))
        if not self.eng_h.value:
            raise RuntimeError(f"Failed to initialize InklingMetal4Engine from {model_path}")

        self.eng_lib.inkling_set_config(
            self.eng_h,
            ctypes.c_uint32(n_draft),
            ctypes.c_uint32(top_k),
            ctypes.c_uint32(n_passes),
            ctypes.c_float(tau),
            ctypes.c_int(1 if ngram else 0),
        )
        if moe_q2 > 0 or attn_q2 > 0 or top_k_core > 0:
            self.eng_lib.inkling_set_q2(
                self.eng_h,
                ctypes.c_uint32(moe_q2),
                ctypes.c_uint32(attn_q2),
                ctypes.c_uint32(top_k_core),
            )
        if accept_delta > 0.0 or any(tk_pass):
            self.eng_lib.inkling_set_accept_delta(
                self.eng_h,
                ctypes.c_float(accept_delta),
                ctypes.c_uint32(tk_pass[0]),
                ctypes.c_uint32(tk_pass[1]),
                ctypes.c_uint32(tk_pass[2]),
                ctypes.c_int(0),
            )
        if moe_pool > 0 or moe_asym > 0 or skip_p1_moe > 0 or dspark_lm_q2 > 0 or lm_q2 > 0 or conf_boost > 0.0:
            self.eng_lib.inkling_set_v11(self.eng_h, ctypes.c_uint32(moe_pool), ctypes.c_uint32(moe_asym), ctypes.c_uint32(skip_p1_moe), ctypes.c_uint32(dspark_lm_q2), ctypes.c_uint32(lm_q2), ctypes.c_float(conf_boost))
        self.piece_buf = ctypes.create_string_buffer(256)

    def encode(self, text: str) -> list[int]:
        b = text.encode("utf-8")
        cap = max(256, len(b) + 64)
        arr = (ctypes.c_int32 * cap)()
        n = self.tok_lib.tok_encode(self.tok_h, b, len(b), arr, cap)
        if n < 0:
            cap = -n + 16
            arr = (ctypes.c_int32 * cap)()
            n = self.tok_lib.tok_encode(self.tok_h, b, len(b), arr, cap)
        return list(arr[:n])

    def decode_piece(self, tid: int) -> bytes:
        n = self.tok_lib.tok_piece(self.tok_h, ctypes.c_int32(tid), self.piece_buf, 256, 0)
        if n <= 0:
            return b""
        return self.piece_buf.raw[:n]


def make_handler(rt: Metal4Runtime, alias: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/v1/models"):
                self._send_json(200, {"object": "list", "data": [{"id": alias, "object": "model"}]})
            elif self.path.startswith("/health"):
                self._send_json(200, {"status": "ok"})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if not self.path.startswith("/v1/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = req.get("messages", [])
            max_tokens = int(req.get("max_tokens", 256))
            stream = bool(req.get("stream", False))
            effort = (req.get("chat_template_kwargs") or {}).get("reasoning_effort", req.get("reasoning_effort"))

            prompt_str = format_inkling_prompt(messages, effort)
            prompt_ids = rt.encode(prompt_str)
            p_arr = (ctypes.c_int32 * len(prompt_ids))(*prompt_ids)
            stats = InklingGenStats()

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                state = {"mode": "text", "buf": b"", "finish": "length"}
                tok_q: queue.Queue = queue.Queue()

                def write_sse(obj: dict):
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                def writer_loop():
                    while True:
                        tid = tok_q.get()
                        if tid is None:
                            break
                        if tid in (TOK_EOS, TOK_EOT):
                            state["finish"] = "stop"
                            continue
                        if tid == TOK_CONTENT_THINK:
                            state["mode"] = "reasoning"
                            continue
                        if tid == TOK_CONTENT_TEXT:
                            state["mode"] = "text"
                            continue
                        if tid in (TOK_MSG_MODEL, TOK_END_MSG):
                            continue
                        piece = rt.decode_piece(tid)
                        if not piece:
                            continue
                        state["buf"] += piece
                        try:
                            text = state["buf"].decode("utf-8")
                            state["buf"] = b""
                        except UnicodeDecodeError:
                            continue
                        delta = {"reasoning_content": text} if state["mode"] == "reasoning" else {"content": text}
                        write_sse({"id": "cmpl-m4", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})

                wt = threading.Thread(target=writer_loop, daemon=True)
                wt.start()

                @TOKEN_CB
                def on_tok(toks, n_toks, _ud):
                    for i in range(n_toks):
                        tok_q.put(toks[i])
                    return 0

                with rt.lock:
                    rt.eng_lib.inkling_generate(
                        rt.eng_h, p_arr, len(prompt_ids), max_tokens,
                        TOK_EOS, TOK_EOT, on_tok, None, ctypes.byref(stats)
                    )
                tok_q.put(None)
                wt.join()

                if state["buf"]:
                    text = state["buf"].decode("utf-8", errors="replace")
                    delta = {"reasoning_content": text} if state["mode"] == "reasoning" else {"content": text}
                    write_sse({"id": "cmpl-m4", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})

                pred_n = stats.generated_tokens
                dec_s = stats.decode_ms / 1000.0
                pre_s = stats.prefill_ms / 1000.0
                pred_tps = (max(pred_n - 1, 1) / dec_s) if dec_s > 0 else 0.0
                pre_tps = (stats.prompt_tokens / pre_s) if pre_s > 0 else 0.0
                timings = {
                    "prompt_n": stats.prompt_tokens,
                    "prompt_ms": round(stats.prefill_ms, 2),
                    "prompt_per_second": round(pre_tps, 2),
                    "predicted_n": pred_n,
                    "predicted_ms": round(stats.decode_ms, 2),
                    "predicted_per_second": round(pred_tps, 2),
                    "draft_n": stats.draft_n,
                    "draft_n_accepted": stats.draft_accepted,
                }
                write_sse({
                    "id": "cmpl-m4", "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": state["finish"]}],
                    "usage": {"prompt_tokens": stats.prompt_tokens, "completion_tokens": pred_n, "total_tokens": stats.prompt_tokens + pred_n},
                    "timings": timings,
                })
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                # Non-streaming path
                state = {"mode": "text", "r": bytearray(), "c": bytearray(), "finish": "length"}

                @TOKEN_CB
                def on_tok(toks, n_toks, _ud):
                    for i in range(n_toks):
                        tid = toks[i]
                        if tid in (TOK_EOS, TOK_EOT): state["finish"] = "stop"; continue
                        if tid == TOK_CONTENT_THINK: state["mode"] = "reasoning"; continue
                        if tid == TOK_CONTENT_TEXT: state["mode"] = "text"; continue
                        if tid in (TOK_MSG_MODEL, TOK_END_MSG): continue
                        p = rt.decode_piece(tid)
                        if state["mode"] == "reasoning": state["r"].extend(p)
                        else: state["c"].extend(p)
                    return 0

                with rt.lock:
                    rt.eng_lib.inkling_generate(
                        rt.eng_h, p_arr, len(prompt_ids), max_tokens,
                        TOK_EOS, TOK_EOT, on_tok, None, ctypes.byref(stats)
                    )
                pred_n = stats.generated_tokens
                dec_s = stats.decode_ms / 1000.0
                pre_s = stats.prefill_ms / 1000.0
                self._send_json(200, {
                    "id": "cmpl-m4", "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": state["c"].decode("utf-8", "replace"), "reasoning_content": state["r"].decode("utf-8", "replace")}, "finish_reason": state["finish"]}],
                    "usage": {"prompt_tokens": stats.prompt_tokens, "completion_tokens": pred_n, "total_tokens": stats.prompt_tokens + pred_n},
                    "timings": {
                        "prompt_n": stats.prompt_tokens, "prompt_per_second": round(stats.prompt_tokens / max(pre_s, 1e-6), 2),
                        "predicted_n": pred_n, "predicted_per_second": round(max(pred_n - 1, 1) / max(dec_s, 1e-6), 2),
                        "draft_n": stats.draft_n, "draft_n_accepted": stats.draft_accepted,
                    },
                })
    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dspark", default="")
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--ctx", type=int, default=4096)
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
    ap.add_argument("--alias", default="inkling-2-mini")
    args = ap.parse_args()

    tk_pass = tuple(int(x) for x in args.top_k_pass.split(",")) if args.top_k_pass else (0, 0, 0)
    rt = Metal4Runtime(args.model, args.dspark, args.ctx, args.n_draft, args.top_k, args.n_passes, args.tau, args.ngram,
                       args.moe_q2, args.attn_q2, args.top_k_core, args.accept_delta, tk_pass,
                       args.moe_pool, args.moe_asym, args.skip_p1_moe, args.dspark_lm_q2, args.lm_q2, args.conf_boost)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(rt, args.alias))
    print(f"InklingMetal4 server ready on http://127.0.0.1:{args.port}/v1 (top_k={args.top_k}, moe_q2={args.moe_q2}, moe_asym={args.moe_asym}, skip_p1_moe={args.skip_p1_moe}, delta={args.accept_delta}, n_draft={args.n_draft}, ngram={args.ngram})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
