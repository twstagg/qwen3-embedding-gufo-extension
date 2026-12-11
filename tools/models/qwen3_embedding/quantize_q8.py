#!/usr/bin/env python3
"""Quantize the Qwen3-Embedding-0.6B BF16 checkpoint to Q8_0-packed safetensors.

Reads the official BF16 `model.safetensors` and writes a Q8 checkpoint file
with the same tensor names, where the seven linear projections per layer and
`embed_tokens.weight` become dtype U8 with shape [rows, cols/32*34]: each
packed row holds, per 32-element block, the GGML block_q8_0 bytes (fp16-LE
scale d, then 32 int8 codes; value = fp32(d) * q). All RMSNorm weights stay
BF16. See docs/qwen3-embedding-0.6b.md for the layout and docs/QUALITY.md
for the measured accuracy.

Usage:
  python3 tools/models/qwen3_embedding/quantize_q8.py \
      --input models/qwen3-embedding-0.6b/model.safetensors \
      --output models/qwen3-embedding-0.6b-q8/model.safetensors

Requires: numpy only. Copy the rest of the model directory (config.json,
tokenizer files, pooling configs) unchanged alongside the output.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

Q8_SUFFIXES = (
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "o_proj.weight",
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
)


def is_q8_tensor(name):
    return name == "embed_tokens.weight" or name.endswith(Q8_SUFFIXES)


def quantize_q8_row_packed(f32_2d):
    """float32 [rows, cols] (cols % 32 == 0) -> uint8 [rows, cols//32*34].

    Per 32-element block: d = max|x|/127, stored fp16-LE; q = clamp(round(x/d),
    -127, 127); an all-zero block encodes as d = 0, q = 0. Matches GGML Q8_0
    and gufo::quant::DequantizeQ8_0's decode (value = fp32(d) * q).
    """
    rows, cols = f32_2d.shape
    assert cols % 32 == 0, cols
    nblocks = cols // 32
    blk = f32_2d.reshape(rows * nblocks, 32)
    amax = np.abs(blk).max(axis=1)
    d = (amax / np.float32(127.0)).astype(np.float32)
    d_fp16 = d.astype(np.float16)
    d_fp16_f32 = d_fp16.astype(np.float32)
    inv = np.zeros_like(d)
    nz = d != 0
    inv[nz] = np.float32(1.0) / d[nz]
    q = np.round(blk * inv[:, None])
    np.clip(q, -127, 127, out=q)
    out = np.empty((rows * nblocks, 34), dtype=np.uint8)
    out[:, 0:2] = d_fp16.view(np.uint8).reshape(-1, 2)
    out[:, 2:34] = q.astype(np.int8).view(np.uint8)
    del blk, amax, d, d_fp16, d_fp16_f32, inv, q
    return out.reshape(rows, nblocks * 34)


def bf16_bytes_to_f32(raw, n):
    u16 = np.frombuffer(raw, dtype=np.uint16).copy()
    assert u16.size == n, (u16.size, n)
    f32 = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    del u16
    return f32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True,
                    help="BF16 model.safetensors")
    ap.add_argument("--output", required=True,
                    help="destination Q8 model.safetensors")
    args = ap.parse_args()

    with open(args.input, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen).decode("utf-8"),
                            object_pairs_hook=dict)
        data_start = 8 + hlen
        items = [(k, v) for k, v in header.items() if k != "__metadata__"]
        payloads = []
        for name, meta in items:
            dtype, shape, off = (meta["dtype"], meta["shape"],
                                 meta["data_offsets"])
            n = 1
            for d in shape:
                n *= d
            f.seek(data_start + off[0])
            raw = f.read(off[1] - off[0])
            if len(raw) != off[1] - off[0]:
                raise SystemExit(f"short read for {name}")
            if dtype != "BF16":
                raise SystemExit(f"unsupported dtype for {name}: {dtype}")
            if len(raw) != n * 2:
                raise SystemExit(f"byte count mismatch for {name}")
            if is_q8_tensor(name):
                rows, cols = shape
                assert len(shape) == 2 and cols % 32 == 0, (name, shape)
                f32 = bf16_bytes_to_f32(raw, n)
                del raw
                packed = quantize_q8_row_packed(
                    np.ascontiguousarray(f32.reshape(rows, cols)))
                del f32
                payloads.append((name, "U8", [rows, packed.shape[1]],
                                 packed.tobytes()))
                del packed
                print(f"Q8 {name} {shape} -> U8 {[rows, shape[1] // 32 * 34]}")
            else:
                # Norms and any other dense tensor stay BF16, byte-identical.
                payloads.append((name, "BF16", shape, raw))

    new_header = {}
    if "__metadata__" in header:
        new_header["__metadata__"] = header["__metadata__"]
    offset = 0
    for name, dtype, shape, blob in payloads:
        new_header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(blob)],
        }
        offset += len(blob)
    header_json = json.dumps(new_header).encode("utf-8")
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "wb") as f:
        f.write(struct.pack("<Q", len(header_json)))
        f.write(header_json)
        for _, _, _, blob in payloads:
            f.write(blob)
    total = os.path.getsize(args.output)
    print(f"wrote {args.output}: {total} bytes ({total / 1024**2:.2f} MiB, "
          f"{total / 1024**3:.4f} GiB)")


if __name__ == "__main__":
    sys.exit(main())
