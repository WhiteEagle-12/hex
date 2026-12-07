#!/usr/bin/env python3
"""Convert Anomaly's HexTypingLM-38M-v1-fp16.zip (Core ML) into a single
mmap-friendly Android Q8_0 binary + embedded HXTK flat BPE tokenizer table.

Format (all little-endian, 64-byte aligned sections):
  Header (64 bytes):
    magic:          u32 = 0x4D4C5848 ("HXLM")
    version:        u32 = 1
    vocab_size:     u32 = 48128
    hidden_size:    u32 = 384
    inter_size:     u32 = 1024
    n_layers:       u32 = 12
    n_heads:        u32 = 6
    n_kv_heads:     u32 = 2
    max_seq_len:    u32 = 32
    bos_id:         u32 = 0
    rms_eps:        f32 = 1e-5
    rope_theta:     f32 = 10000.0
    tok_offset:     u64 (byte offset of embedded HXTK table)
    tok_size:       u64 (byte length of embedded HXTK table)
  Weights (starting at offset 64, contiguous):
    embed_tokens:   Q8_0 matrix [vocab_size, hidden_size] (tied with lm_head)
    For each layer l in 0..n_layers:
      input_norm:   f32[hidden_size]
      q_proj:       Q8_0 matrix [hidden_size, hidden_size]
      k_proj:       Q8_0 matrix [kv_dim, hidden_size]
      v_proj:       Q8_0 matrix [kv_dim, hidden_size]
      o_proj:       Q8_0 matrix [hidden_size, hidden_size]
      post_norm:    f32[hidden_size]
      gate_proj:    Q8_0 matrix [inter_size, hidden_size]
      up_proj:      Q8_0 matrix [inter_size, hidden_size]
      down_proj:    Q8_0 matrix [hidden_size, inter_size]
    final_norm:     f32[hidden_size]
  (padded to 64 bytes)
  HXTK tokenizer table (identical binary layout to iOS TypingLMTokenizer)

Each Q8_0 matrix [rows, cols] (cols % 32 == 0) stores per row:
  n_blocks = cols // 32
  scales: f16[n_blocks]  (or stored interleaved? Interleaved blocks: 34 bytes/block:
          f16 scale (2B) + int8[32] (32B) -> sequential cache-friendly dot product!)
Actually we store per-row interleaved blocks of 36 bytes (f32 scale + int8[32]) so
every int8[32] is 4-byte aligned for ARM64 vdotq_s32 with zero fp16 decode overhead!
Total size: 37.36M * (36/32) = 42.0 MB!
"""

import hashlib
import json
import struct
import sys
import zipfile
from pathlib import Path
import numpy as np


def read_varint(buf: bytes, i: int):
    res, shift = 0, 0
    while True:
        if i >= len(buf) or shift > 63:
            return None, i
        b = buf[i]
        i += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, i
        shift += 7


def parse_fields(buf: bytes):
    i, n = 0, len(buf)
    out = []
    try:
        while i < n:
            tag, i = read_varint(buf, i)
            if tag is None or tag == 0:
                return None
            fn, wt = tag >> 3, tag & 7
            if fn == 0:
                return None
            if wt == 0:
                v, i = read_varint(buf, i)
                if v is None:
                    return None
            elif wt == 1:
                if i + 8 > n:
                    return None
                v = struct.unpack_from("<Q", buf, i)[0]
                i += 8
            elif wt == 2:
                ln, i = read_varint(buf, i)
                if ln is None or i + ln > n:
                    return None
                v = buf[i : i + ln]
                i += ln
            elif wt == 5:
                if i + 4 > n:
                    return None
                v = struct.unpack_from("<I", buf, i)[0]
                i += 4
            else:
                return None
            out.append((fn, wt, v))
    except Exception:
        return None
    return out


def extract_coreml_tensors(zip_path: Path):
    with zipfile.ZipFile(zip_path) as z:
        w = z.read("HexTypingLM.mlpackage/Data/com.apple.CoreML/weights/weight.bin")
        m = z.read("HexTypingLM.mlpackage/Data/com.apple.CoreML/model.mlmodel")
        tok_raw = z.read("tokenizer.json")
        meta = json.loads(z.read("metadata.json"))

    pos = 64
    blobs = {}
    while pos + 64 <= len(w):
        sent, dtype, size, data_off = struct.unpack_from("<IIQQ", w, pos)
        assert sent == 0xDEADBEEF, f"Bad blob sentinel at {pos}"
        blobs[pos] = (dtype, size, data_off)
        nxt = data_off + size
        if nxt % 64 != 0:
            nxt += 64 - (nxt % 64)
        pos = nxt

    tensors = {}

    def walk(buf, depth=0):
        if depth > 12:
            return
        fields = parse_fields(buf)
        if not fields:
            return
        if any(fn == 1 and wt == 2 and v == b"const" for fn, wt, v in fields):
            name, shape, offset = None, [], None
            for fn, wt, v in fields:
                if fn == 3 and wt == 2:
                    for nfn, nwt, nv in (parse_fields(v) or []):
                        if nfn == 1 and nwt == 2:
                            name = nv.decode("utf-8", errors="ignore")
                        elif nfn == 2 and nwt == 2:
                            for vfn, vwt, vv in (parse_fields(nv) or []):
                                if vfn == 1 and vwt == 2:
                                    for tfn, twt, tv in (parse_fields(vv) or []):
                                        if tfn == 3 and twt == 2:
                                            for dfn, dwt, dv in (parse_fields(tv) or []):
                                                if dfn == 1 and dwt == 2:
                                                    for cfn, cwt, cv in (parse_fields(dv) or []):
                                                        if cfn == 1 and cwt == 0:
                                                            shape.append(cv)
                elif fn == 5 and wt == 2:
                    key, val = None, None
                    for efn, ewt, ev in (parse_fields(v) or []):
                        if efn == 1 and ewt == 2:
                            key = ev
                        elif efn == 2 and ewt == 2:
                            val = ev
                    if key == b"val" and val is not None:
                        for vfn, vwt, vv in (parse_fields(val) or []):
                            if vfn == 5 and vwt == 2:
                                for bfn, bwt, bv in (parse_fields(vv) or []):
                                    if bfn == 2 and bwt == 0:
                                        offset = bv
            if name and offset is not None:
                dtype, size, data_off = blobs[offset]
                assert dtype == 1, f"Unexpected dtype {dtype} for {name}"
                arr = np.frombuffer(w, dtype=np.float16, count=size // 2, offset=data_off).copy()
                tensors[name] = arr.reshape(shape)
            return
        for fn, wt, v in fields:
            if wt == 2 and len(v) > 4:
                walk(v, depth + 1)

    walk(m)
    return tensors, tok_raw, meta


def compile_hxtk(tok_raw: bytes) -> bytes:
    """Compile tokenizer.json into the exact HXTK binary table used by iOS TypingLMTokenizer."""
    root = json.loads(tok_raw)
    model = root["model"]
    vocab = model["vocab"]  # dict: str -> int
    merges = model["merges"]  # list of [a, b] or "a b"

    # GPT-2 byte-to-unicode map (reverse: char -> byte)
    byte_to_char = {}
    nxt = 256
    for b in range(256):
        if (0x21 <= b <= 0x7E) or (0xA1 <= b <= 0xAC) or (0xAE <= b <= 0xFF):
            byte_to_char[b] = chr(b)
        else:
            byte_to_char[b] = chr(nxt)
            nxt += 1
    char_to_byte = {c: b for b, c in byte_to_char.items()}

    # Special tokens from added_tokens
    special_ids = set()
    bos_id, eos_id, pad_id = 0xFFFFFFFF, 0xFFFFFFFF, 2
    for tok in root.get("added_tokens", []):
        tid = tok["id"]
        if tok.get("special"):
            special_ids.add(tid)
        content = tok["content"]
        if content == "<|begin_of_text|>":
            bos_id = tid
        elif content == "<|end_of_text|>":
            eos_id = tid
        elif content == "<|pad|>":
            pad_id = tid

    vocab_size = max(vocab.values()) + 1
    assert vocab_size == 48128, f"Expected vocab_size 48128, got {vocab_size}"

    token_bytes = [b""] * vocab_size
    byte_ids = [0xFFFFFFFF] * 256
    for piece_str, tid in vocab.items():
        if tid in special_ids:
            token_bytes[tid] = b""
            continue
        raw = bytes(char_to_byte[ch] for ch in piece_str)
        token_bytes[tid] = raw
        if len(raw) == 1:
            byte_ids[raw[0]] = tid

    # Offsets + blob
    offsets = [0]
    blob_parts = []
    cur = 0
    for tb in token_bytes:
        blob_parts.append(tb)
        cur += len(tb)
        offsets.append(cur)
    blob = b"".join(blob_parts)

    # Sorted index of non-empty non-special tokens
    indexed = [tid for tid in range(vocab_size) if tid not in special_ids and len(token_bytes[tid]) > 0]
    indexed.sort(key=lambda tid: token_bytes[tid])

    # Merges sorted by (left << 32) | right
    merge_entries = []
    for rank, m in enumerate(merges):
        if isinstance(m, str):
            a, b = m.split(" ", 1)
        else:
            a, b = m[0], m[1]
        la = vocab[a]
        rb = vocab[b]
        merged_id = vocab[a + b]
        key = (la << 32) | rb
        merge_entries.append((key, rank, merged_id))
    merge_entries.sort(key=lambda x: x[0])

    # Pack HXTK (exact match to TypingLMTokenizer.swift)
    out = bytearray()
    # 40-byte header
    out += struct.pack(
        "<IIIIIIIIII",
        0x4B545848,  # "HXTK"
        1,           # version
        vocab_size,
        len(merge_entries),
        len(blob),
        len(indexed),
        bos_id,
        eos_id,
        pad_id,
        0,
    )
    # 256 byte token IDs
    out += struct.pack("<256I", *byte_ids)
    # offsets[vocab_size + 1]
    out += struct.pack(f"<{vocab_size + 1}I", *offsets)
    # blob
    out += blob
    # align to 4
    while len(out) % 4 != 0:
        out.append(0)
    # indexed
    out += struct.pack(f"<{len(indexed)}I", *indexed)
    # align to 8
    while len(out) % 8 != 0:
        out.append(0)
    # keys (u64), ranks (u32), merged (u32)
    out += struct.pack(f"<{len(merge_entries)}Q", *(e[0] for e in merge_entries))
    out += struct.pack(f"<{len(merge_entries)}I", *(e[1] for e in merge_entries))
    out += struct.pack(f"<{len(merge_entries)}I", *(e[2] for e in merge_entries))
    return bytes(out)


def quantize_q8_32(mat_f32: np.ndarray) -> bytes:
    """Quantize [rows, cols] float32 into per-32-element blocks: (f32 scale, int8[32]) = 36 bytes/block."""
    rows, cols = mat_f32.shape
    assert cols % 32 == 0
    blocks = mat_f32.reshape(rows, cols // 32, 32)
    amax = np.max(np.abs(blocks), axis=2)  # [rows, n_blocks]
    scales = np.where(amax > 0, amax / 127.0, 0.0).astype(np.float32)
    inv_scales = np.where(scales > 0, 1.0 / scales, 0.0)
    q = np.clip(np.rint(blocks * inv_scales[:, :, None]), -127, 127).astype(np.int8)
    # Pack as structured array so each block is 4B scale + 32B int8 = 36B
    dt = np.dtype([("scale", "<f4"), ("q", "i1", (32,))])
    packed = np.empty((rows, cols // 32), dtype=dt)
    packed["scale"] = scales
    packed["q"] = q
    return packed.tobytes()


def dequantize_q8_32(raw: bytes, rows: int, cols: int) -> np.ndarray:
    dt = np.dtype([("scale", "<f4"), ("q", "i1", (32,))])
    packed = np.frombuffer(raw, dtype=dt).reshape(rows, cols // 32)
    return (packed["q"].astype(np.float32) * packed["scale"][:, :, None]).reshape(rows, cols)


def llama_forward(tokens, weights_f32, meta):
    """Exact FP32 Llama-GQA forward pass returning logits for last token."""
    d = meta["hidden_size"]
    n_heads = meta["num_attention_heads"]
    n_kv = meta["num_key_value_heads"]
    head_dim = d // n_heads
    eps = meta["rms_norm_eps"]
    theta = meta["rope_theta"]
    T = len(tokens)

    def rmsnorm(x, w):
        return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w

    # RoPE cos/sin (HuggingFace half-split convention)
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    pos = np.arange(T, dtype=np.float32)
    freqs = np.outer(pos, inv_freq)  # [T, head_dim/2]
    cos = np.concatenate([np.cos(freqs), np.cos(freqs)], axis=-1)  # [T, head_dim]
    sin = np.concatenate([np.sin(freqs), np.sin(freqs)], axis=-1)

    def apply_rope(x):
        # x: [T, H, D]
        half = head_dim // 2
        rot = np.concatenate([-x[:, :, half:], x[:, :, :half]], axis=-1)
        return x * cos[:, None, :] + rot * sin[:, None, :]

    x = weights_f32["embed"][tokens].copy()  # [T, d]
    for l in range(meta["num_hidden_layers"]):
        h = rmsnorm(x, weights_f32[f"l{l}_in_norm"])
        q = (h @ weights_f32[f"l{l}_q"].T).reshape(T, n_heads, head_dim)
        k = (h @ weights_f32[f"l{l}_k"].T).reshape(T, n_kv, head_dim)
        v = (h @ weights_f32[f"l{l}_v"].T).reshape(T, n_kv, head_dim)
        q = apply_rope(q)
        k = apply_rope(k)
        # Repeat KV heads
        rep = n_heads // n_kv
        k = np.repeat(k, rep, axis=1)
        v = np.repeat(v, rep, axis=1)
        # Causal attention
        scores = np.einsum("thd,shd->hts", q, k) / np.sqrt(head_dim)
        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
        scores = scores + mask[None, :, :]
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        attn = np.einsum("hts,shd->thd", probs, v).reshape(T, d)
        x = x + attn @ weights_f32[f"l{l}_o"].T

        h2 = rmsnorm(x, weights_f32[f"l{l}_post_norm"])
        gate = h2 @ weights_f32[f"l{l}_gate"].T
        up = h2 @ weights_f32[f"l{l}_up"].T
        silu = gate / (1.0 + np.exp(-gate))
        x = x + (silu * up) @ weights_f32[f"l{l}_down"].T

    x = rmsnorm(x, weights_f32["final_norm"])
    logits = x[-1] @ weights_f32["embed"].T
    return logits


def main():
    zip_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])

    tensors, tok_raw, meta = extract_coreml_tensors(zip_path)
    print(f"Extracted {len(tensors)} CoreML tensors.")

    # Verify dummy biases are strictly zero
    for name, arr in tensors.items():
        if "bias" in name:
            max_abs = float(np.max(np.abs(arr.astype(np.float32))))
            print(f"  bias check {name}: max_abs={max_abs}")
            assert max_abs == 0.0, f"Non-zero bias in {name}!"

    # Verify RoPE cos/sin matches standard HF half-split
    c_ref = tensors["cos_5_to_fp16"].astype(np.float32)[0, 0]
    s_ref = tensors["sin_5_to_fp16"].astype(np.float32)[0, 0]
    inv_freq = 1.0 / (meta["rope_theta"] ** (np.arange(0, 64, 2, dtype=np.float32) / 64))
    freqs = np.outer(np.arange(32, dtype=np.float32), inv_freq)
    cos_ours = np.concatenate([np.cos(freqs), np.cos(freqs)], axis=-1)
    sin_ours = np.concatenate([np.sin(freqs), np.sin(freqs)], axis=-1)
    print(f"  RoPE cos max diff: {np.max(np.abs(c_ref - cos_ours)):.6f}, sin max diff: {np.max(np.abs(s_ref - sin_ours)):.6f}")
    assert np.max(np.abs(c_ref - cos_ours)) < 2e-3

    # Gather weights
    fp32_w = {"embed": tensors["model_model_embed_tokens_weight_to_fp16"].astype(np.float32)}
    q8_w = {}
    weight_blob = bytearray()

    embed_q = quantize_q8_32(fp32_w["embed"])
    weight_blob += embed_q
    q8_w["embed"] = dequantize_q8_32(embed_q, 48128, 384)

    for l in range(meta["num_hidden_layers"]):
        in_norm = tensors[f"model_model_layers_{l}_input_layernorm_weight_to_fp16"].astype(np.float32)
        q = tensors[f"model_model_layers_{l}_self_attn_q_proj_weight_to_fp16"].astype(np.float32)
        k = tensors[f"model_model_layers_{l}_self_attn_k_proj_weight_to_fp16"].astype(np.float32)
        v = tensors[f"model_model_layers_{l}_self_attn_v_proj_weight_to_fp16"].astype(np.float32)
        o = tensors[f"model_model_layers_{l}_self_attn_o_proj_weight_to_fp16"].astype(np.float32)
        post_norm = tensors[f"model_model_layers_{l}_post_attention_layernorm_weight_to_fp16"].astype(np.float32)
        gate = tensors[f"model_model_layers_{l}_mlp_gate_proj_weight_to_fp16"].astype(np.float32)
        up = tensors[f"model_model_layers_{l}_mlp_up_proj_weight_to_fp16"].astype(np.float32)
        down = tensors[f"model_model_layers_{l}_mlp_down_proj_weight_to_fp16"].astype(np.float32)

        fp32_w[f"l{l}_in_norm"] = in_norm
        fp32_w[f"l{l}_q"] = q; fp32_w[f"l{l}_k"] = k; fp32_w[f"l{l}_v"] = v; fp32_w[f"l{l}_o"] = o
        fp32_w[f"l{l}_post_norm"] = post_norm
        fp32_w[f"l{l}_gate"] = gate; fp32_w[f"l{l}_up"] = up; fp32_w[f"l{l}_down"] = down

        weight_blob += in_norm.tobytes()
        for key, mat in [(f"l{l}_q", q), (f"l{l}_k", k), (f"l{l}_v", v), (f"l{l}_o", o)]:
            qb = quantize_q8_32(mat)
            weight_blob += qb
            q8_w[key] = dequantize_q8_32(qb, mat.shape[0], mat.shape[1])
        weight_blob += post_norm.tobytes()
        for key, mat in [(f"l{l}_gate", gate), (f"l{l}_up", up), (f"l{l}_down", down)]:
            qb = quantize_q8_32(mat)
            weight_blob += qb
            q8_w[key] = dequantize_q8_32(qb, mat.shape[0], mat.shape[1])
        q8_w[f"l{l}_in_norm"] = in_norm
        q8_w[f"l{l}_post_norm"] = post_norm

    final_norm = tensors["model_model_norm_weight_to_fp16"].astype(np.float32)
    fp32_w["final_norm"] = final_norm
    q8_w["final_norm"] = final_norm
    weight_blob += final_norm.tobytes()

    # Align to 64 bytes before HXTK table
    while (64 + len(weight_blob)) % 64 != 0:
        weight_blob.append(0)

    hxtk = compile_hxtk(tok_raw)
    tok_offset = 64 + len(weight_blob)
    header = struct.pack(
        "<IIIIIIIIIIffQQ",
        0x4D4C5848,  # "HXLM"
        1,
        meta["vocab_size"],
        meta["hidden_size"],
        meta["intermediate_size"],
        meta["num_hidden_layers"],
        meta["num_attention_heads"],
        meta["num_key_value_heads"],
        meta["max_seq_len"],
        meta["special_tokens"]["bos_id"],
        float(meta["rms_norm_eps"]),
        float(meta["rope_theta"]),
        tok_offset,
        len(hxtk),
    )
    assert len(header) == 64

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        f.write(weight_blob)
        f.write(hxtk)

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    size = out_path.stat().st_size
    print(f"Wrote {out_path}: {size:,} bytes ({size/1024/1024:.2f} MiB), HXTK={len(hxtk):,} bytes, SHA-256={sha}")

    # Sanity-check forward pass FP32 vs Q8_0!
    vocab = json.loads(tok_raw)["model"]["vocab"]
    inv_vocab = {v: k for k, v in vocab.items()}

    def log_softmax(logits):
        m = np.max(logits)
        return logits - m - np.log(np.sum(np.exp(logits - m)))

    # "can you fix" -> tokens [BOS, "can", " you", " fix"]
    prompt_toks = [0, vocab["can"], vocab["Ġyou"], vocab["Ġfix"]]
    l_fp32 = log_softmax(llama_forward(prompt_toks, fp32_w, meta))
    l_q8 = log_softmax(llama_forward(prompt_toks, q8_w, meta))
    top10_fp32 = np.argsort(-l_fp32)[:10]
    top10_q8 = np.argsort(-l_q8)[:10]
    overlap = len(set(top10_fp32) & set(top10_q8)) / 10.0
    mae = float(np.mean(np.abs(l_fp32 - l_q8)))
    print(f"Prompt 'can you fix': Q8 vs FP32 logprob MAE={mae:.4f}, top10 overlap={overlap:.1f}")
    print(f"  top 5 Q8: {[(inv_vocab[i], round(float(l_q8[i]), 2)) for i in top10_q8[:5]]}")
    t_this = vocab["Ġthis"]
    t_thus = vocab["Ġthus"]
    print(f"  ln P(' this')={l_q8[t_this]:.2f} (fp32 {l_fp32[t_this]:.2f}) vs ln P(' thus')={l_q8[t_thus]:.2f} (fp32 {l_fp32[t_thus]:.2f}), delta={l_q8[t_this]-l_q8[t_thus]:.2f} nats")


if __name__ == "__main__":
    main()
