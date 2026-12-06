#!/usr/bin/env python3
"""Standalone, zero-dependency GGUF byte-level BPE tokenizer for Inkling-2-Mini.

Reads vocab, token types, and BPE merges directly from a GGUF v3 file using only
the Python standard library (no llama.cpp, no tiktoken, no transformers, no regex).
Implements the exact o200k / inkling2 Unicode pre-tokenizer via `unicodedata`.
"""
from __future__ import annotations

import heapq
import re
import struct
import unicodedata
from pathlib import Path


def _bytes_to_unicode() -> tuple[dict[int, str], dict[str, int]]:
    """Standard GPT-2 / tiktoken reversible byte <-> unicode mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2u, u2b


_BYTE_TO_UNI, _UNI_TO_BYTE = _bytes_to_unicode()

# ASCII fast-path classification table for the inkling2 / o200k pre-tokenizer
# Category codes:
#   0 = newline (\r, \n)
#   1 = other whitespace (\s except \r\n)
#   2 = uppercase/titlecase letter (\p{Lu}|\p{Lt})
#   3 = lowercase letter (\p{Ll})
#   4 = other letter / mark (\p{Lm}|\p{Lo}|\p{M})
#   5 = digit (\p{N})
#   6 = other (punctuation / symbol)
_ASCII_CAT = [6] * 128
for _c in range(128):
    _ch = chr(_c)
    if _ch in ("\r", "\n"):
        _ASCII_CAT[_c] = 0
    elif _ch.isspace():
        _ASCII_CAT[_c] = 1
    elif "A" <= _ch <= "Z":
        _ASCII_CAT[_c] = 2
    elif "a" <= _ch <= "z":
        _ASCII_CAT[_c] = 3
    elif "0" <= _ch <= "9":
        _ASCII_CAT[_c] = 5

_UNI_CAT_CACHE: dict[str, int] = {}


def _char_cat(ch: str) -> int:
    o = ord(ch)
    if o < 128:
        return _ASCII_CAT[o]
    c = _UNI_CAT_CACHE.get(ch)
    if c is not None:
        return c
    if ch in ("\u0085", "\u2028", "\u2029"):
        c = 1
    elif ch.isspace():
        c = 1
    else:
        uc = unicodedata.category(ch)
        if uc in ("Lu", "Lt"):
            c = 2
        elif uc == "Ll":
            c = 3
        elif uc in ("Lm", "Lo", "Mn", "Mc", "Me"):
            c = 4
        elif uc[0] == "N":
            c = 5
        else:
            c = 6
    _UNI_CAT_CACHE[ch] = c
    return c


def _match_contraction(text: str, pos: int, n: int) -> int:
    """Match (?i:'s|'t|'re|'ve|'m|'ll|'d) at text[pos:]. Returns length (0, 2, or 3)."""
    if pos + 1 >= n or text[pos] != "'":
        return 0
    c1 = text[pos + 1].lower()
    if c1 in ("s", "t", "m", "d"):
        return 2
    if pos + 2 < n:
        c2 = text[pos + 1 : pos + 3].lower()
        if c2 in ("re", "ve", "ll"):
            return 3
    return 0


def pretokenize_inkling2(text: str) -> list[str]:
    r"""Exact pure-Python implementation of Inkling-2's o200k pre-tokenizer regex:
      1. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
      2. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
      3. \p{N}{1,3}
      4.  ?[^\s\p{L}\p{N}]+[\r\n/]*
      5. \s*[\r\n]+
      6. \s+(?!\S)
      7. \s+
    """
    n = len(text)
    if n == 0:
        return []
    cats = [_char_cat(ch) for ch in text]
    out: list[str] = []
    i = 0

    while i < n:
        c0 = cats[i]

        # Try Alternatives 1 & 2 (word with optional leading non-\r\n\p{L}\p{N})
        # Check if optional prefix [^\r\n\p{L}\p{N}] applies
        best_word = -1
        for has_prefix in (True, False):
            j = i
            if has_prefix:
                # [^\r\n\p{L}\p{N}] => cat in (1, 4_mark_only? Wait: \p{M} is NOT \p{L}, so cat 4 marks could match,
                # but for normal text cat in (1, 6)). Handle exact \p{L}/\p{N}:
                if c0 in (0, 2, 3, 5) or (c0 == 4 and unicodedata.category(text[i])[0] == "L"):
                    continue
                j = i + 1
                if j >= n:
                    continue
            # Alternative 1: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]* [\p{Ll}\p{Lm}\p{Lo}\p{M}]+
            # Because \p{Lm}\p{Lo}\p{M} (cat 4) is in BOTH groups, greedy first group backtracks by 1 if needed.
            k = j
            while k < n and cats[k] in (2, 4):
                k += 1
            if k < n and cats[k] == 3:
                while k < n and cats[k] in (3, 4):
                    k += 1
                k += _match_contraction(text, k, n)
                best_word = k
                break
            elif k > j and cats[k - 1] == 4:
                # Last char(s) of greedy first group were cat 4 (which belongs to second group [\p{Ll}\p{Lm}\p{Lo}\p{M}]+)
                k += _match_contraction(text, k, n)
                best_word = k
                break

            # Alternative 2: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+ [\p{Ll}\p{Lm}\p{Lo}\p{M}]*
            if k > j:
                while k < n and cats[k] in (3, 4):
                    k += 1
                k += _match_contraction(text, k, n)
                best_word = k
                break

        if best_word > i:
            out.append(text[i:best_word])
            i = best_word
            continue

        # Alternative 3: \p{N}{1,3}
        if c0 == 5:
            k = i + 1
            lim = min(n, i + 3)
            while k < lim and cats[k] == 5:
                k += 1
            out.append(text[i:k])
            i = k
            continue

        # Alternative 4: " ?" [^\s\p{L}\p{N}]+ [\r\n/]*
        j = i
        if text[j] == " " and j + 1 < n and (cats[j + 1] == 6 or (cats[j + 1] == 4 and unicodedata.category(text[j + 1])[0] == "M")):
            j += 1
        if cats[j] == 6 or (cats[j] == 4 and unicodedata.category(text[j])[0] == "M"):
            k = j + 1
            while k < n and (cats[k] == 6 or (cats[k] == 4 and unicodedata.category(text[k])[0] == "M")):
                k += 1
            while k < n and text[k] in ("\r", "\n", "/"):
                k += 1
            out.append(text[i:k])
            i = k
            continue

        # Alternative 5: \s*[\r\n]+
        if c0 in (0, 1):
            k = i
            last_nl = -1
            while k < n and cats[k] in (0, 1):
                if cats[k] == 0:
                    last_nl = k
                k += 1
            if last_nl >= i:
                out.append(text[i : last_nl + 1])
                i = last_nl + 1
                continue

            # Alternative 6: \s+(?!\S)  (all whitespace up to EOF or before another whitespace char)
            # If whitespace run reaches EOF -> take whole run.
            # If whitespace run length >= 2 and followed by non-whitespace -> leave last space for next token!
            if k == n:
                out.append(text[i:k])
                i = k
                continue
            if k - i > 1:
                out.append(text[i : k - 1])
                i = k - 1
                continue
            # Alternative 7: \s+ (single whitespace before non-whitespace)
            out.append(text[i:k])
            i = k
            continue

        # Fallback: single char (should never happen)
        out.append(text[i : i + 1])
        i += 1

    return out


def _read_gguf_tokenizer_kv(gguf_path: str | Path) -> tuple[list[str], list[int], list[str]]:
    """Fast GGUF v3 header parser extracting only tokenizer.ggml.{tokens,token_type,merges}."""
    tokens: list[str] = []
    token_types: list[int] = []
    merges: list[str] = []

    with open(gguf_path, "rb") as f:
        magic, ver, _nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path}")

        def rstr_bytes() -> bytes:
            ln = struct.unpack("<Q", f.read(8))[0]
            return f.read(ln)

        _SCALAR_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip_val(t: int):
            if t in _SCALAR_SZ:
                f.seek(_SCALAR_SZ[t], 1)
            elif t == 8:
                ln = struct.unpack("<Q", f.read(8))[0]
                f.seek(ln, 1)
            elif t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in _SCALAR_SZ:
                    f.seek(_SCALAR_SZ[et] * cnt, 1)
                else:
                    for _ in range(cnt):
                        skip_val(et)
            else:
                raise ValueError(f"Unknown GGUF KV type {t}")

        need = 3
        for _ in range(nkv):
            key = rstr_bytes().decode("utf-8", "replace")
            vt = struct.unpack("<I", f.read(4))[0]
            if key == "tokenizer.ggml.tokens" and vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                assert et == 8
                tokens = [rstr_bytes().decode("utf-8") for _ in range(cnt)]
                need -= 1
            elif key == "tokenizer.ggml.token_type" and vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                assert et in (4, 5)
                fmt = f"<{cnt}{'I' if et == 4 else 'i'}"
                token_types = list(struct.unpack(fmt, f.read(4 * cnt)))
                need -= 1
            elif key == "tokenizer.ggml.merges" and vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                assert et == 8
                merges = [rstr_bytes().decode("utf-8") for _ in range(cnt)]
                need -= 1
            else:
                skip_val(vt)
            if need == 0:
                break

    if not tokens or not merges:
        raise RuntimeError(f"GGUF missing tokenizer.ggml.tokens/merges: {gguf_path}")
    return tokens, token_types, merges


class GGUFBpeTokenizer:
    """Pure-Python zero-dependency GPT-2/o200k byte-level BPE tokenizer loaded from GGUF."""

    def __init__(self, gguf_path: str | Path):
        tokens, token_types, merges = _read_gguf_tokenizer_kv(gguf_path)
        self.id_to_token: list[str] = tokens
        self.token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(tokens)}

        # Build BPE merge rank table: (a, b) -> rank
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        ranks = self.bpe_ranks
        for rank, m in enumerate(merges):
            a, b = m.split(" ", 1)
            ranks[(a, b)] = rank

        # Identify special / control / user-defined tokens (GGUF token_type != 1: 3=control, 4=user_defined)
        specials: dict[str, int] = {}
        self.id_to_bytes: list[bytes] = [b""] * len(tokens)
        u2b = _UNI_TO_BYTE
        for tid, tok in enumerate(tokens):
            tt = token_types[tid] if tid < len(token_types) else 1
            if tt in (3, 4):
                specials[tok] = tid
                # llama.cpp tok_piece(..., special=0) returns empty bytes for control tokens (type 3)
                self.id_to_bytes[tid] = b"" if tt == 3 else tok.encode("utf-8")
            else:
                try:
                    self.id_to_bytes[tid] = bytes(u2b[ch] for ch in tok)
                except KeyError:
                    self.id_to_bytes[tid] = tok.encode("utf-8")

        self.special_to_id = specials
        if specials:
            # Longest-first alternation for exact special-token splitting
            pat = "|".join(re.escape(s) for s in sorted(specials.keys(), key=len, reverse=True))
            self._special_re = re.compile(f"({pat})")
        else:
            self._special_re = None

        self._bpe_cache: dict[str, list[int]] = {}

    def _bpe_encode_piece(self, piece_uni: str) -> list[int]:
        cached = self._bpe_cache.get(piece_uni)
        if cached is not None:
            return cached

        # Fast path: single-char or whole-piece lookup if no merges needed (only safe for len==1!)
        n = len(piece_uni)
        if n == 1:
            tid = self.token_to_id.get(piece_uni)
            res = [tid] if tid is not None else []
            self._bpe_cache[piece_uni] = res
            return res

        ranks = self.bpe_ranks
        if n <= 32:
            # Fast O(k^2) loop for typical words (average len ~5)
            word = list(piece_uni)
            while len(word) > 1:
                best_rank = 1 << 30
                best_pair = None
                for j in range(len(word) - 1):
                    r = ranks.get((word[j], word[j + 1]))
                    if r is not None and r < best_rank:
                        best_rank = r
                        best_pair = (word[j], word[j + 1])
                if best_pair is None:
                    break
                a, b = best_pair
                ab = a + b
                new_word: list[str] = []
                j = 0
                lw = len(word)
                while j < lw:
                    if j + 1 < lw and word[j] == a and word[j + 1] == b:
                        new_word.append(ab)
                        j += 2
                    else:
                        new_word.append(word[j])
                        j += 1
                word = new_word
        else:
            # O(n log n) linked-list + min-heap BPE for very long runs (e.g. long whitespace/hex)
            syms = list(piece_uni)
            prev = list(range(-1, n - 1))
            nxt = list(range(1, n)) + [-1]
            alive = [True] * n
            heap: list[tuple[int, int]] = []
            for j in range(n - 1):
                r = ranks.get((syms[j], syms[j + 1]))
                if r is not None:
                    heapq.heappush(heap, (r, j))
            while heap:
                r, j = heapq.heappop(heap)
                if not alive[j]:
                    continue
                k = nxt[j]
                if k == -1 or not alive[k]:
                    continue
                cur_r = ranks.get((syms[j], syms[k]))
                if cur_r != r:
                    continue
                syms[j] = syms[j] + syms[k]
                alive[k] = False
                kn = nxt[k]
                nxt[j] = kn
                if kn != -1:
                    prev[kn] = j
                pj = prev[j]
                if pj != -1:
                    nr = ranks.get((syms[pj], syms[j]))
                    if nr is not None:
                        heapq.heappush(heap, (nr, pj))
                if kn != -1:
                    nr = ranks.get((syms[j], syms[kn]))
                    if nr is not None:
                        heapq.heappush(heap, (nr, j))
            word = [syms[j] for j in range(n) if alive[j]]

        t2i = self.token_to_id
        res = [t2i[s] for s in word]
        if len(self._bpe_cache) < 65536:
            self._bpe_cache[piece_uni] = res
        return res

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        b2u = _BYTE_TO_UNI
        specials = self.special_to_id

        chunks = self._special_re.split(text) if self._special_re is not None else [text]
        for chunk in chunks:
            if not chunk:
                continue
            sid = specials.get(chunk)
            if sid is not None:
                ids.append(sid)
                continue
            for piece in pretokenize_inkling2(chunk):
                piece_uni = "".join(b2u[b] for b in piece.encode("utf-8"))
                ids.extend(self._bpe_encode_piece(piece_uni))
        return ids

    def decode_piece(self, tid: int) -> bytes:
        if 0 <= tid < len(self.id_to_bytes):
            return self.id_to_bytes[tid]
        return b""

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.decode_piece(t) for t in ids).decode("utf-8", errors="replace")
