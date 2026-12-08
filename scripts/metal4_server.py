#!/usr/bin/env python3
"""OpenAI-compatible HTTP/SSE server for InklingMetal4 native Metal 4 engine.

Supports:
  - GET  /v1/models, /health
  - POST /v1/chat/completions (streaming & non-streaming, reasoning_effort, tools, tool_calls, stop)
  - POST /v1/responses        (streaming & non-streaming, OpenAI Responses API for Codex/downstream clients)
"""
import argparse
import base64
import ctypes
import hashlib
import json
import queue
import random
import sys
import threading
import time
import urllib.request
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_tokenizer import GGUFBpeTokenizer

TOK_EOT = 199999
TOK_MSG_USER = 200000
TOK_MSG_MODEL = 200001
TOK_MSG_SYSTEM = 200002
TOK_MSG_TOOL = 200003
TOK_CONTENT_TEXT = 200004
TOK_CONTENT_IMAGE = 200005
TOK_EOS = 200006
TOK_CONTENT_THINK = 200008
TOK_END_MSG = 200010
TOK_CONTENT_XML = 200024
TOK_INVOKE_TOOL_JSON = 200049
TOK_IMAGE_PAD = 200054
TOK_INVOKE_TOOL_TEXT = 200057

EFFORT_MAP = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
}

ROLE_TOKEN = {
    "user": "<|message_user|>",
    "assistant": "<|message_model|>",
    "system": "<|message_system|>",
    "developer": "<|message_system|>",
    "tool": "<|message_tool|>",
}


class InklingGenStats(ctypes.Structure):
    _fields_ = [
        ("prefill_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("prompt_tokens", ctypes.c_int32),
        ("generated_tokens", ctypes.c_int32),
        ("draft_n", ctypes.c_int32),
        ("draft_accepted", ctypes.c_int32),
        ("cached_tokens", ctypes.c_int32),
    ]


SSE_KEEPALIVE_S = 15.0


def next_token_or_keepalive(tok_q: "queue.Queue", wfile):
    """Next queued token id (None ends the stream). While none arrives, as during a long prefill,
    writes an SSE comment every SSE_KEEPALIVE_S so clients' body timeouts (Node fetch: 300 s) do not fire."""
    while True:
        try:
            return tok_q.get(timeout=SSE_KEEPALIVE_S)
        except queue.Empty:
            wfile.write(b": keepalive\n\n")
            wfile.flush()


TOKEN_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_void_p)


def _parse_effort_num(effort) -> float:
    if effort is None:
        return 0.9
    if isinstance(effort, str):
        key = effort.strip().lower()
        num = EFFORT_MAP[key] if key in EFFORT_MAP else float(key)
    else:
        num = float(effort)
    return max(0.0, min(0.99, num))


def _format_effort(effort) -> str:
    num = _parse_effort_num(effort)
    eff_s = "0" if num == 0.0 else str(num)
    return f"<|message_system|><|content_text|>Thinking effort level: {eff_s}<|end_message|>"


def _extract_image_source(part: dict) -> str:
    """Extract URL, data URI, or file path from OpenAI chat/responses image part."""
    img = part.get("image_url")
    if isinstance(img, dict):
        url = img.get("url") or img.get("path") or ""
        if url:
            return url
    elif isinstance(img, str) and img:
        return img
    for k in ("url", "image", "data", "path"):
        v = part.get(k)
        if isinstance(v, str) and v:
            return v
    raise ValueError("Image content part missing image_url / url")


def _load_image_bytes(src: str) -> bytes:
    if src.startswith("data:"):
        comma = src.find(",")
        if comma < 0:
            raise ValueError("Malformed data URI for image")
        header, payload = src[:comma], src[comma + 1 :]
        if ";base64" in header.lower():
            return base64.b64decode(payload)
        return payload.encode("utf-8")
    if src.startswith("file://"):
        return Path(src[7:]).read_bytes()
    if src.startswith("http://") or src.startswith("https://"):
        req = urllib.request.Request(src, headers={"User-Agent": "InklingMetal4/17.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.read()
    p = Path(src)
    if p.is_file():
        return p.read_bytes()
    return base64.b64decode(src)


def format_inkling_segments(messages: list, effort=None, tools=None, allow_images: bool = False) -> list:
    """Faithfully matches Inkling-2-Mini's GGUF Jinja chat_template, preserving image positions."""
    segs = []
    out = []

    def flush():
        if out:
            segs.append(("text", "".join(out)))
            out.clear()

    if tools:
        specs = []
        for tool in tools:
            fn = tool.get("function", tool) if isinstance(tool, dict) else {}
            specs.append({
                "description": fn.get("description") or "",
                "name": fn.get("name", ""),
                "parameters": fn.get("parameters") or {},
                "type": tool.get("type") or "function",
            })
        spec_json = json.dumps(specs, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        out.append(f"<|message_system|>tool_declare<|content_xml|>{spec_json}<|end_message|>")

    effort_emitted = False
    for m in messages:
        raw_role = m.get("role", "user")
        role = "system" if raw_role == "developer" else raw_role
        if role not in ROLE_TOKEN:
            raise ValueError(f"Unsupported message role: {raw_role}")
        if not effort_emitted and role != "system":
            out.append(_format_effort(effort))
            effort_emitted = True

        header = ROLE_TOKEN[role]
        if role == "tool":
            tname = m.get("name") or ""
            if not tname and m.get("tool_call_id"):
                tcid = m["tool_call_id"]
                for prev in messages:
                    if prev.get("role") == "assistant" and prev.get("tool_calls"):
                        for tc in prev["tool_calls"]:
                            if tc.get("id") == tcid:
                                tname = (tc.get("function") or {}).get("name", "")
            header += tname
        elif role == "assistant" and m.get("name"):
            header += m["name"]

        rc = m.get("reasoning_content")
        if role == "assistant" and rc:
            out.append(f"{header}<|content_thinking|>{rc}<|end_message|>")

        content = m.get("content")
        tool_calls = m.get("tool_calls") or []
        if isinstance(content, str):
            if content or not (role == "assistant" and (tool_calls or rc)):
                out.append(f"{header}<|content_text|>{content}<|end_message|>")
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    out.append(f"{header}<|content_text|>{part}<|end_message|>")
                elif isinstance(part, dict):
                    ptype = part.get("type", "text")
                    if ptype in ("text", "input_text", "output_text"):
                        out.append(f"{header}<|content_text|>{part.get('text', '')}<|end_message|>")
                    elif ptype in ("image", "input_image", "image_url"):
                        if not allow_images:
                            raise ValueError("Image inputs require --mmproj to be loaded on the Metal 4 server.")
                        if role not in ("user", "tool"):
                            raise ValueError("Image content is only supported for user and tool messages")
                        img_src = _extract_image_source(part)
                        out.append(f"{header}<|content_image|>")
                        flush()
                        segs.append(("image", img_src))
                        out.append("<|end_message|>")
                    else:
                        raise ValueError(f"Unsupported content part type: {ptype}")
        elif content is None and not (role == "assistant" and (tool_calls or rc)):
            out.append(f"{header}<|content_text|><|end_message|>")

        if role == "assistant" and tool_calls:
            for tc in tool_calls:
                fn = tc.get("function") or {}
                fname = fn.get("name", "")
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        args_obj = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        args_obj = {}
                elif isinstance(raw_args, dict):
                    args_obj = raw_args
                else:
                    args_obj = {}
                args_parts = [
                    f"{json.dumps(k, ensure_ascii=False)}:{json.dumps(args_obj[k], separators=(',', ':'), ensure_ascii=False)}"
                    for k in sorted(args_obj.keys())
                ]
                fn_json = json.dumps(fname, ensure_ascii=False)
                out.append(f"<|message_model|>{fname}<|content_invoke_tool_json|>{{\"name\":{fn_json},\"args\":{{{','.join(args_parts)}}}}}<|end_message|>")

        if role == "assistant":
            out.append("<|content_model_end_sampling|>")

    if not effort_emitted:
        out.append(_format_effort(effort))
    if _parse_effort_num(effort) == 0.0 and not tools:
        # Force immediate visible answer when thinking is explicitly disabled (reasoning_effort="none").
        out.append("<|message_model|><|content_text|>")
    flush()
    return segs


def format_inkling_prompt(messages: list, effort=None, tools=None) -> str:
    segs = format_inkling_segments(messages, effort=effort, tools=tools, allow_images=False)
    return "".join(s for k, s in segs if k == "text")


def _parse_tool_payload(raw_text: str, header_hint: str = "") -> dict:
    raw = raw_text.strip()
    name = header_hint.strip()
    args_str = "{}"
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            name = obj.get("name") or name
            args = obj.get("args") if "args" in obj else obj.get("arguments", {})
            args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    except json.JSONDecodeError:
        args_str = raw or "{}"
    return {
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {"name": name, "arguments": args_str},
    }


class InklingStreamParser:
    """State machine translating Inkling special tokens into text / reasoning / tool_calls."""

    def __init__(self, stop_seqs=None):
        self.mode = "text"
        self.utf8_buf = bytearray()
        self.header_buf = bytearray()
        self.tool_buf = bytearray()
        self.finish = "length"
        self.tool_calls = []
        self.stop_seqs = [s for s in (stop_seqs or []) if isinstance(s, str) and s]
        self.acc_text = ""
        self.stopped_by_seq = False

    def feed(self, tid: int, decode_fn):
        """Returns list of events: ('text', s) | ('reasoning', s) | ('tool_call', tc_dict, idx)."""
        events = []
        if tid in (TOK_EOS, TOK_EOT):
            self.finish = "tool_calls" if self.tool_calls else "stop"
            return events
        if tid == TOK_MSG_MODEL:
            self._flush_utf8(events)
            self.mode = "header"
            self.header_buf.clear()
            return events
        if tid == TOK_CONTENT_THINK:
            self._flush_utf8(events)
            self.header_buf.clear()
            self.mode = "reasoning"
            return events
        if tid == TOK_CONTENT_TEXT:
            self._flush_utf8(events)
            self.header_buf.clear()
            self.mode = "text"
            return events
        if tid in (TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT):
            self._flush_utf8(events)
            self.tool_buf.clear()
            self.mode = "tool_json"
            return events
        if tid == TOK_END_MSG:
            self._flush_utf8(events)
            if self.mode == "tool_json":
                hint = self.header_buf.decode("utf-8", errors="replace")
                raw = self.tool_buf.decode("utf-8", errors="replace")
                tc = _parse_tool_payload(raw, hint)
                idx = len(self.tool_calls)
                self.tool_calls.append(tc)
                events.append(("tool_call", tc, idx))
                self.tool_buf.clear()
                self.header_buf.clear()
            self.mode = "idle"
            return events
        if tid >= 200000:
            return events

        piece = decode_fn(tid)
        if not piece:
            return events
        if self.mode == "header":
            self.header_buf.extend(piece)
            return events
        if self.mode == "tool_json":
            self.tool_buf.extend(piece)
            return events
        if self.mode == "idle":
            return events

        self.utf8_buf.extend(piece)
        try:
            text = self.utf8_buf.decode("utf-8")
            self.utf8_buf.clear()
        except UnicodeDecodeError:
            return events

        if self.mode == "reasoning":
            events.append(("reasoning", text))
        else:
            if self.stop_seqs:
                self.acc_text += text
                for s in self.stop_seqs:
                    idx = self.acc_text.find(s)
                    if idx >= 0:
                        trim = len(self.acc_text) - idx
                        if trim < len(text):
                            events.append(("text", text[: len(text) - trim]))
                        self.finish = "stop"
                        self.stopped_by_seq = True
                        return events
            events.append(("text", text))
        return events

    def _flush_utf8(self, events):
        if not self.utf8_buf:
            return
        text = self.utf8_buf.decode("utf-8", errors="replace")
        self.utf8_buf.clear()
        if self.mode == "reasoning":
            events.append(("reasoning", text))
        elif self.mode == "text":
            events.append(("text", text))

    def finish_flush(self):
        events = []
        self._flush_utf8(events)
        if self.mode == "tool_json" and self.tool_buf:
            hint = self.header_buf.decode("utf-8", errors="replace")
            raw = self.tool_buf.decode("utf-8", errors="replace")
            tc = _parse_tool_payload(raw, hint)
            idx = len(self.tool_calls)
            self.tool_calls.append(tc)
            events.append(("tool_call", tc, idx))
            self.tool_buf.clear()
        if self.tool_calls and self.finish == "stop":
            self.finish = "tool_calls"
        return events


class Metal4Runtime:
    def __init__(self, model_path: str, dspark_path: str, max_ctx: int,
                 n_draft: int, top_k: int, n_passes: int, tau: float, ngram: bool,
                 moe_q2: int = 0, attn_q2: int = 0, top_k_core: int = 0,
                 accept_delta: float = 0.0, tk_pass: tuple = (0, 0, 0),
                 moe_pool: int = 0, moe_asym: int = 0, skip_p1_moe: int = 0,
                 dspark_lm_q2: int = 0, lm_q2: int = 0, conf_boost: float = 0.0,
                 moe_v12_mode: int = 0, moe_draft_k: int = 4, moe_mass: float = 0.85,
                 tree_thresh: float = 0.0, tree_b_k: int = 2, dspark_q2: int = 0,
                 nvfp4a: bool = False, moe_vq: int = 0, chain_thresh: float = 0.0,
                 mmproj_path: str = ""):
        self.lock = threading.Lock()
        self.max_ctx = max_ctx
        self.has_vision = False
        self.img_embed_cache: OrderedDict = OrderedDict()
        eng_path = ROOT / "build/libinkling_metal4.dylib"
        if not eng_path.is_file():
            raise FileNotFoundError(f"Missing {eng_path}. Build the native engine first with: make")

        self.tok = GGUFBpeTokenizer(model_path)

        self.eng_lib = ctypes.CDLL(str(eng_path))
        self.eng_lib.inkling_create.restype = ctypes.c_void_p
        self.eng_lib.inkling_generate.restype = ctypes.c_int
        self.eng_lib.inkling_load_vision.restype = ctypes.c_int
        self.eng_lib.inkling_encode_image_bytes.restype = ctypes.c_int
        self.eng_lib.inkling_generate_multimodal.restype = ctypes.c_int
        self.eng_lib.inkling_set_sampling.restype = ctypes.c_int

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
        if accept_delta > 0.0 or any(tk_pass) or dspark_q2 > 0:
            self.eng_lib.inkling_set_accept_delta(
                self.eng_h,
                ctypes.c_float(accept_delta),
                ctypes.c_uint32(tk_pass[0]),
                ctypes.c_uint32(tk_pass[1]),
                ctypes.c_uint32(tk_pass[2]),
                ctypes.c_int(1 if dspark_q2 else 0),
            )
        if moe_pool > 0 or moe_asym > 0 or skip_p1_moe > 0 or dspark_lm_q2 > 0 or lm_q2 > 0 or conf_boost > 0.0:
            self.eng_lib.inkling_set_v11(
                self.eng_h,
                ctypes.c_uint32(moe_pool),
                ctypes.c_uint32(moe_asym),
                ctypes.c_uint32(skip_p1_moe),
                ctypes.c_uint32(dspark_lm_q2),
                ctypes.c_uint32(lm_q2),
                ctypes.c_float(conf_boost),
            )
        if moe_v12_mode > 0:
            self.eng_lib.inkling_set_v12(
                self.eng_h,
                ctypes.c_uint32(moe_v12_mode),
                ctypes.c_uint32(moe_draft_k),
                ctypes.c_float(moe_mass),
            )
        if tree_thresh > 0.0:
            self.eng_lib.inkling_set_tree(
                self.eng_h,
                ctypes.c_float(tree_thresh),
                ctypes.c_uint32(tree_b_k),
            )
        if moe_vq > 0:
            self.eng_lib.inkling_set_vq(self.eng_h, ctypes.c_uint32(moe_vq))
        if chain_thresh > 0.0:
            self.eng_lib.inkling_set_chain(self.eng_h, ctypes.c_float(chain_thresh))
        if nvfp4a:
            self.eng_lib.inkling_set_nvfp4a(self.eng_h, ctypes.c_int(1))
        if mmproj_path:
            rc_v = self.eng_lib.inkling_load_vision(self.eng_h, mmproj_path.encode())
            if rc_v != 0:
                raise RuntimeError(f"Failed to load vision mmproj from {mmproj_path}")
            self.has_vision = True

    def encode_image_cached(self, img_bytes: bytes) -> tuple[int, bytes, int, float]:
        """Encode image bytes on Metal 4 NAX ViT (cached by content hash for instant multi-turn hits).
        Must be called while holding self.lock.
        Returns: (n_toks, raw_f32_bytes, hash64, vis_ms)
        """
        digest = hashlib.blake2b(img_bytes, digest_size=8).digest()
        h64 = int.from_bytes(digest, "little")
        cached = self.img_embed_cache.get(h64)
        if cached is not None:
            self.img_embed_cache.move_to_end(h64)
            n_toks, raw_bytes = cached
            return n_toks, raw_bytes, h64, 0.0
        n_toks = ctypes.c_uint32(0)
        mh = ctypes.c_uint32(0)
        mw = ctypes.c_uint32(0)
        vis_ms = ctypes.c_double(0.0)
        rc = self.eng_lib.inkling_encode_image_bytes(
            self.eng_h, img_bytes, ctypes.c_int(len(img_bytes)),
            ctypes.byref(n_toks), ctypes.byref(mh), ctypes.byref(mw), ctypes.byref(vis_ms),
        )
        if rc != 0:
            raise ValueError(f"Failed to decode/encode image (rc={rc})")
        nt = int(n_toks.value)
        fbuf = (ctypes.c_float * (nt * 2304))()
        self.eng_lib.inkling_copy_last_image_embeds(self.eng_h, fbuf)
        raw_bytes = bytes(fbuf)
        self.img_embed_cache[h64] = (nt, raw_bytes)
        if len(self.img_embed_cache) > 16:
            self.img_embed_cache.popitem(last=False)
        return nt, raw_bytes, h64, float(vis_ms.value)

    def set_sampling(self, temperature: float):
        """Temperature sampling (0: greedy) with a fresh seed; call under self.lock."""
        rc = self.eng_lib.inkling_set_sampling(
            self.eng_h, ctypes.c_float(temperature), ctypes.c_uint32(random.getrandbits(32)))
        if rc != 0:
            raise ValueError(f"temperature {temperature} is not supported by this model's output head")

    def prepare_and_generate(self, segments: list, max_tokens: int, temperature: float, cache_prompt: bool,
                             on_tok, stats: InklingGenStats) -> tuple[int, float]:
        """Prepare text or multimodal prompt and run engine generation under self.lock.
        Returns (rc, total_vision_ms). Raises ValueError on bad image, context overflow or unsupported sampling.
        """
        has_img = any(k == "image" for k, _ in segments)
        if not has_img:
            prompt_ids = self.encode("".join(s for _, s in segments))
            if len(prompt_ids) + 8 >= self.max_ctx:
                raise ValueError(f"Prompt length {len(prompt_ids)} exceeds max_ctx {self.max_ctx}")
            p_arr = (ctypes.c_int32 * len(prompt_ids))(*prompt_ids)
            with self.lock:
                self.set_sampling(temperature)
                self.eng_lib.inkling_set_cache(self.eng_h, ctypes.c_int(1 if cache_prompt else 0))
                rc = self.eng_lib.inkling_generate(
                    self.eng_h, p_arr, len(prompt_ids), max_tokens,
                    TOK_EOS, TOK_EOT, on_tok, None, ctypes.byref(stats),
                )
            return rc, 0.0

        # Fetch image bytes outside engine lock (network/base64/disk I/O)
        fetched = []
        for k, v in segments:
            if k == "image":
                fetched.append(("image", _load_image_bytes(v)))
            else:
                fetched.append(("text", v))

        prompt_ids = []
        cache_keys = []
        slot_map = []
        embed_chunks = []
        total_img_toks = 0
        total_vis_ms = 0.0

        with self.lock:
            for k, v in fetched:
                if k == "text":
                    ids = self.encode(v)
                    prompt_ids.extend(ids)
                    cache_keys.extend(ids)
                    slot_map.extend([-1] * len(ids))
                else:
                    nt, raw_bytes, h64, vms = self.encode_image_cached(v)
                    total_vis_ms += vms
                    base_slot = total_img_toks
                    total_img_toks += nt
                    embed_chunks.append(raw_bytes)
                    prompt_ids.extend([TOK_IMAGE_PAD] * nt)
                    cache_keys.extend([0x40000000 | ((h64 + j) & 0x3FFFFFFF) for j in range(nt)])
                    slot_map.extend(range(base_slot, base_slot + nt))

            if len(prompt_ids) + 8 >= self.max_ctx:
                raise ValueError(f"Prompt length {len(prompt_ids)} exceeds max_ctx {self.max_ctx}")

            p_arr = (ctypes.c_int32 * len(prompt_ids))(*prompt_ids)
            k_arr = (ctypes.c_int32 * len(cache_keys))(*cache_keys)
            s_arr = (ctypes.c_int32 * len(slot_map))(*slot_map)
            all_emb = b"".join(embed_chunks)
            e_buf = (ctypes.c_char * len(all_emb)).from_buffer_copy(all_emb)

            self.set_sampling(temperature)
            self.eng_lib.inkling_set_cache(self.eng_h, ctypes.c_int(1 if cache_prompt else 0))
            rc = self.eng_lib.inkling_generate_multimodal(
                self.eng_h, p_arr, k_arr, s_arr,
                ctypes.cast(e_buf, ctypes.POINTER(ctypes.c_float)), ctypes.c_int(total_img_toks),
                ctypes.c_int(len(prompt_ids)), ctypes.c_int(max_tokens),
                ctypes.c_int32(TOK_EOS), ctypes.c_int32(TOK_EOT),
                on_tok, None, ctypes.byref(stats),
            )
        return rc, total_vis_ms

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text)

    def decode_piece(self, tid: int) -> bytes:
        return self.tok.decode_piece(tid)


def _make_timings(stats: InklingGenStats) -> dict:
    pred_n = stats.generated_tokens
    dec_s = stats.decode_ms / 1000.0
    pre_s = stats.prefill_ms / 1000.0
    eval_prompt_n = max(stats.prompt_tokens - stats.cached_tokens, 0)
    pred_tps = (max(pred_n - 1, 1) / dec_s) if dec_s > 0 else 0.0
    pre_tps = (eval_prompt_n / pre_s) if (pre_s > 0 and eval_prompt_n > 0) else 0.0
    return {
        "cache_n": stats.cached_tokens,
        "prompt_n": eval_prompt_n,
        "prompt_ms": round(stats.prefill_ms, 2),
        "prompt_per_second": round(pre_tps, 2),
        "predicted_n": pred_n,
        "predicted_ms": round(stats.decode_ms, 2),
        "predicted_per_second": round(pred_tps, 2),
        "draft_n": stats.draft_n,
        "draft_n_accepted": stats.draft_accepted,
    }


def _responses_to_messages(req: dict) -> tuple[list, object, list | None]:
    messages = []
    instructions = req.get("instructions")
    if instructions:
        messages.append({"role": "system", "content": instructions})
    inp = req.get("input")
    if isinstance(inp, str):
        messages.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        for item in inp:
            if not isinstance(item, dict):
                continue
            itype = item.get("type", "message")
            if itype == "function_call":
                messages.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": item.get("call_id") or item.get("id") or "call_0",
                        "type": "function",
                        "function": {
                            "name": item.get("name", ""),
                            "arguments": item.get("arguments", "{}"),
                        },
                    }],
                })
            elif itype == "function_call_output":
                messages.append({
                    "role": "tool",
                    "tool_call_id": item.get("call_id", ""),
                    "content": str(item.get("output", "")),
                })
            elif "role" in item:
                messages.append({"role": item["role"], "content": item.get("content", "")})
    reasoning_obj = req.get("reasoning") or {}
    effort = reasoning_obj.get("effort") if isinstance(reasoning_obj, dict) else None
    if effort is None:
        effort = req.get("reasoning_effort")
    tools = req.get("tools")
    return messages, effort, tools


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
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": alias,
                        "object": "model",
                        "owned_by": "inkling-metal4",
                        "meta": {"n_ctx_train": rt.max_ctx},
                    }],
                })
            elif self.path.startswith("/health"):
                self._send_json(200, {"status": "ok", "model": alias, "ctx": rt.max_ctx, "vision": rt.has_vision})
            else:
                self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            try:
                req = json.loads(self.rfile.read(length).decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                return

            if self.path.startswith("/v1/chat/completions"):
                self._handle_chat_completions(req)
            elif self.path.startswith("/v1/responses"):
                self._handle_responses(req)
            elif self.path.startswith("/tokenize"):
                # llama.cpp-compatible: {"content": str} -> {"tokens": [int]}
                self._send_json(200, {"tokens": rt.tok.encode(str(req.get("content", "")))})
            else:
                self._send_json(404, {"error": {"message": "not found"}})

        def _handle_chat_completions(self, req: dict):
            messages = req.get("messages", [])
            max_tokens = int(req.get("max_completion_tokens") or req.get("max_tokens") or 2048)
            temperature = float(req.get("temperature") or 0.0)
            stream = bool(req.get("stream", False))
            effort = (req.get("chat_template_kwargs") or {}).get("reasoning_effort", req.get("reasoning_effort"))
            tools = req.get("tools")
            stop = req.get("stop")
            if isinstance(stop, str):
                stop = [stop]

            try:
                segments = format_inkling_segments(messages, effort=effort, tools=tools, allow_images=rt.has_vision)
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc)}})
                return

            stats = InklingGenStats()
            cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            cache_prompt = bool(req.get("cache_prompt", True))

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                parser = InklingStreamParser(stop_seqs=stop)
                tok_q: queue.Queue = queue.Queue()
                stop_flag = {"hit": False}

                def write_sse(obj: dict):
                    self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                def emit_events(events):
                    for ev in events:
                        kind = ev[0]
                        if kind == "reasoning":
                            delta = {"reasoning_content": ev[1]}
                        elif kind == "text":
                            delta = {"content": ev[1]}
                        elif kind == "tool_call":
                            tc, idx = ev[1], ev[2]
                            delta = {"tool_calls": [{"index": idx, **tc}]}
                        else:
                            continue
                        write_sse({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": alias,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        })

                def writer_loop():
                    while True:
                        tid = next_token_or_keepalive(tok_q, self.wfile)
                        if tid is None:
                            break
                        evs = parser.feed(tid, rt.decode_piece)
                        if evs:
                            emit_events(evs)
                        if parser.stopped_by_seq:
                            stop_flag["hit"] = True

                wt = threading.Thread(target=writer_loop, daemon=True)
                wt.start()

                @TOKEN_CB
                def on_tok(toks, n_toks, _ud):
                    if stop_flag["hit"]:
                        return 1
                    for i in range(n_toks):
                        tok_q.put(toks[i])
                    return 0

                try:
                    rc, vis_ms = rt.prepare_and_generate(segments, max_tokens, temperature, cache_prompt, on_tok, stats)
                except ValueError as exc:
                    tok_q.put(None)
                    wt.join()
                    write_sse({"error": {"message": str(exc)}})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                tok_q.put(None)
                wt.join()

                if rc != 0:
                    write_sse({"error": {"message": "Engine generation error"}})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                emit_events(parser.finish_flush())
                timings = _make_timings(stats)
                if vis_ms > 0.0:
                    timings["vision_ms"] = round(vis_ms, 2)
                write_sse({
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": alias,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": parser.finish}],
                    "usage": {
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.generated_tokens,
                        "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                    },
                    "timings": timings,
                })
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                parser = InklingStreamParser(stop_seqs=stop)
                c_parts, r_parts = [], []

                @TOKEN_CB
                def on_tok(toks, n_toks, _ud):
                    for i in range(n_toks):
                        for ev in parser.feed(toks[i], rt.decode_piece):
                            if ev[0] == "reasoning":
                                r_parts.append(ev[1])
                            elif ev[0] == "text":
                                c_parts.append(ev[1])
                        if parser.stopped_by_seq:
                            return 1
                    return 0

                try:
                    rc, vis_ms = rt.prepare_and_generate(segments, max_tokens, temperature, cache_prompt, on_tok, stats)
                except ValueError as exc:
                    self._send_json(400, {"error": {"message": str(exc)}})
                    return
                if rc != 0:
                    self._send_json(500, {"error": {"message": "Engine generation error"}})
                    return

                for ev in parser.finish_flush():
                    if ev[0] == "reasoning":
                        r_parts.append(ev[1])
                    elif ev[0] == "text":
                        c_parts.append(ev[1])

                msg = {"role": "assistant", "content": "".join(c_parts)}
                if r_parts:
                    msg["reasoning_content"] = "".join(r_parts)
                if parser.tool_calls:
                    msg["tool_calls"] = parser.tool_calls

                timings = _make_timings(stats)
                if vis_ms > 0.0:
                    timings["vision_ms"] = round(vis_ms, 2)
                self._send_json(200, {
                    "id": cmpl_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": alias,
                    "choices": [{"index": 0, "message": msg, "finish_reason": parser.finish}],
                    "usage": {
                        "prompt_tokens": stats.prompt_tokens,
                        "completion_tokens": stats.generated_tokens,
                        "total_tokens": stats.prompt_tokens + stats.generated_tokens,
                    },
                    "timings": timings,
                })

        def _handle_responses(self, req: dict):
            messages, effort, tools = _responses_to_messages(req)
            max_tokens = int(req.get("max_output_tokens") or req.get("max_tokens") or 4096)
            temperature = float(req.get("temperature") or 0.0)
            stream = bool(req.get("stream", False))
            try:
                segments = format_inkling_segments(messages, effort=effort, tools=tools, allow_images=rt.has_vision)
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc)}})
                return

            stats = InklingGenStats()
            resp_id = f"resp_{uuid.uuid4().hex[:12]}"
            msg_id = f"msg_{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            cache_prompt = bool(req.get("cache_prompt", True))

            parser = InklingStreamParser()
            c_parts, r_parts = [], []

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def send_ev(ev_type: str, payload: dict):
                    self.wfile.write(f"event: {ev_type}\ndata: {json.dumps(payload)}\n\n".encode("utf-8"))
                    self.wfile.flush()

                send_ev("response.created", {"type": "response.created", "response": {"id": resp_id, "object": "response", "status": "in_progress", "model": alias, "output": []}})
                tok_q: queue.Queue = queue.Queue()
                msg_started = {"v": False}

                def writer_loop():
                    while True:
                        tid = next_token_or_keepalive(tok_q, self.wfile)
                        if tid is None:
                            break
                        for ev in parser.feed(tid, rt.decode_piece):
                            if ev[0] == "reasoning":
                                r_parts.append(ev[1])
                            elif ev[0] == "text":
                                if not msg_started["v"]:
                                    msg_started["v"] = True
                                    send_ev("response.output_item.added", {
                                        "type": "response.output_item.added", "output_index": 0,
                                        "item": {"id": msg_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []},
                                    })
                                c_parts.append(ev[1])
                                send_ev("response.output_text.delta", {
                                    "type": "response.output_text.delta", "item_id": msg_id, "output_index": 0, "content_index": 0, "delta": ev[1],
                                })

                wt = threading.Thread(target=writer_loop, daemon=True)
                wt.start()

                @TOKEN_CB
                def on_tok(toks, n_toks, _ud):
                    for i in range(n_toks):
                        tok_q.put(toks[i])
                    return 0

                rt.prepare_and_generate(segments, max_tokens, temperature, cache_prompt, on_tok, stats)
                tok_q.put(None)
                wt.join()
                for ev in parser.finish_flush():
                    if ev[0] == "text":
                        c_parts.append(ev[1])
                        send_ev("response.output_text.delta", {
                            "type": "response.output_text.delta", "item_id": msg_id, "output_index": 0, "content_index": 0, "delta": ev[1],
                        })

                full_text = "".join(c_parts)
                output_items = []
                if full_text or not parser.tool_calls:
                    item = {"id": msg_id, "type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": full_text}]}
                    output_items.append(item)
                    send_ev("response.output_text.done", {"type": "response.output_text.done", "item_id": msg_id, "output_index": 0, "content_index": 0, "text": full_text})
                    send_ev("response.output_item.done", {"type": "response.output_item.done", "output_index": 0, "item": item})
                for tc in parser.tool_calls:
                    fc_item = {
                        "id": f"fc_{uuid.uuid4().hex[:10]}", "type": "function_call", "status": "completed",
                        "call_id": tc["id"], "name": tc["function"]["name"], "arguments": tc["function"]["arguments"],
                    }
                    output_items.append(fc_item)
                    send_ev("response.output_item.done", {"type": "response.output_item.done", "output_index": len(output_items) - 1, "item": fc_item})

                send_ev("response.completed", {
                    "type": "response.completed",
                    "response": {
                        "id": resp_id, "object": "response", "created_at": created, "status": "completed", "model": alias,
                        "output": output_items, "output_text": full_text,
                        "usage": {"input_tokens": stats.prompt_tokens, "output_tokens": stats.generated_tokens, "total_tokens": stats.prompt_tokens + stats.generated_tokens},
                    },
                })
                return

            @TOKEN_CB
            def on_tok(toks, n_toks, _ud):
                for i in range(n_toks):
                    for ev in parser.feed(toks[i], rt.decode_piece):
                        if ev[0] == "reasoning":
                            r_parts.append(ev[1])
                        elif ev[0] == "text":
                            c_parts.append(ev[1])
                return 0

            try:
                rc, vis_ms = rt.prepare_and_generate(segments, max_tokens, temperature, cache_prompt, on_tok, stats)
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc)}})
                return
            if rc != 0:
                self._send_json(500, {"error": {"message": "Engine generation error"}})
                return
            for ev in parser.finish_flush():
                if ev[0] == "text":
                    c_parts.append(ev[1])
            full_text = "".join(c_parts)
            output_items = []
            if full_text or not parser.tool_calls:
                output_items.append({"id": msg_id, "type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": full_text}]})
            for tc in parser.tool_calls:
                output_items.append({
                    "id": f"fc_{uuid.uuid4().hex[:10]}", "type": "function_call", "status": "completed",
                    "call_id": tc["id"], "name": tc["function"]["name"], "arguments": tc["function"]["arguments"],
                })
            timings = _make_timings(stats)
            if vis_ms > 0.0:
                timings["vision_ms"] = round(vis_ms, 2)
            self._send_json(200, {
                "id": resp_id, "object": "response", "created_at": created, "status": "completed", "model": alias,
                "output": output_items, "output_text": full_text,
                "usage": {"input_tokens": stats.prompt_tokens, "output_tokens": stats.generated_tokens, "total_tokens": stats.prompt_tokens + stats.generated_tokens},
                "timings": timings,
            })

    return Handler


def arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dspark", default="")
    ap.add_argument("--mmproj", default="")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--n-draft", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--top-k-core", type=int, default=0)
    ap.add_argument("--top-k-pass", default="")
    ap.add_argument("--moe-q2", type=int, default=0)
    ap.add_argument("--attn-q2", type=int, default=0)
    ap.add_argument("--moe-pool", type=int, default=0)
    ap.add_argument("--moe-asym", type=int, default=0)
    ap.add_argument("--moe-v12-mode", type=int, default=0)
    ap.add_argument("--moe-draft-k", type=int, default=4)
    ap.add_argument("--moe-mass", type=float, default=0.85)
    ap.add_argument("--skip-p1-moe", type=int, default=0)
    ap.add_argument("--dspark-q2", type=int, default=0)
    ap.add_argument("--dspark-lm-q2", type=int, default=0)
    ap.add_argument("--lm-q2", type=int, default=0)
    ap.add_argument("--conf-boost", type=float, default=0.0)
    ap.add_argument("--accept-delta", type=float, default=0.0)
    ap.add_argument("--tree-thresh", type=float, default=0.0)
    ap.add_argument("--tree-b-k", type=int, default=2)
    ap.add_argument("--nvfp4a", action="store_true")
    ap.add_argument("--moe-vq", type=int, default=0)
    ap.add_argument("--chain-thresh", type=float, default=0.0)
    ap.add_argument("--n-passes", type=int, default=3)
    ap.add_argument("--tau", type=float, default=0.0)
    ap.add_argument("--ngram", action="store_true")
    ap.add_argument("--alias", default="inkling-2-mini")
    return ap


def runtime_from_args(args: argparse.Namespace) -> Metal4Runtime:
    tk_pass = tuple(int(x) for x in args.top_k_pass.split(",")) if args.top_k_pass else (0, 0, 0)
    return Metal4Runtime(
        args.model, args.dspark, args.ctx, args.n_draft, args.top_k, args.n_passes, args.tau, args.ngram,
        args.moe_q2, args.attn_q2, args.top_k_core, args.accept_delta, tk_pass,
        args.moe_pool, args.moe_asym, args.skip_p1_moe, args.dspark_lm_q2, args.lm_q2, args.conf_boost,
        args.moe_v12_mode, args.moe_draft_k, args.moe_mass,
        args.tree_thresh, args.tree_b_k, args.dspark_q2, args.nvfp4a, args.moe_vq, args.chain_thresh,
        args.mmproj,
    )


def main():
    args = arg_parser().parse_args()
    rt = runtime_from_args(args)
    srv =ThreadingHTTPServer((args.host, args.port), make_handler(rt, args.alias))
    print(
        f"InklingMetal4 v17.0 server ready on http://{args.host}:{args.port}/v1 "
        f"(ctx={args.ctx}, nvfp4a={args.nvfp4a}, vision={rt.has_vision}, top_k={args.top_k}, v12={args.moe_v12_mode}/{args.moe_draft_k}, "
        f"n_draft={args.n_draft}, tau={args.tau}, tree={args.tree_thresh}/{args.tree_b_k}, "
        f"ds_lm_q2={args.dspark_lm_q2}, moe_vq={args.moe_vq}, ngram={args.ngram})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
