"""DFly2 draft-only INT4 projection for TensorFold's fn_int4 dense kernel.

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai). The target head is never replaced.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import numpy as np

N, K, GS = 248320, 2048, 128


def pack_rows(x):
    """Return n8 tiled GPTQ codes and group scales, in kernel order."""
    n, k = x.shape
    if n % 8 or k % GS or not np.isfinite(x).all():
        raise ValueError("Invalid source rows")
    groups = x.reshape(n, -1, GS)
    peak = np.maximum(groups.max(2) / 7, -groups.min(2) / 8)
    scales = np.where(peak == 0, 1, peak).astype("<f2")
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Unrepresentable scale")
    q = np.clip(np.rint(groups / scales[..., None].astype("f")), -8, 7)
    codes = (q + 8).astype("u1").reshape(n // 8, 8, k // GS, 4, 4, 8)
    # [tile, column, group, block, lane, input] -> [tile, group, column, lane, block, pair].
    # Match int4.zig shuffle. Each word stores even inputs before odd inputs.
    codes = codes[..., [0, 2, 4, 6, 1, 3, 5, 7]]
    pairs = codes[..., ::2] | (codes[..., 1::2] << 4)
    packed = pairs.transpose(0, 2, 1, 4, 3, 5)
    scale = scales.reshape(n // 8, 8, k // GS).transpose(0, 2, 1)
    return packed.tobytes(), scale.tobytes()


def build(path, dst):
    with path.open("rb") as f:
        header_len, = struct.unpack("<Q", f.read(8))
        if not 0 < header_len <= 100_000_000:
            raise ValueError("Invalid safetensors header")
        rec = json.loads(f.read(header_len))["lm_head.weight"]
        a, b = rec["data_offsets"]
        if rec["shape"] != [N, K] or rec["dtype"] != "BF16" or a < 0 or b - a != N*K*2:
            raise ValueError("Expected Qwen4 BF16 lm_head.weight")
        f.seek(8 + header_len + a)
        source = hashlib.sha256()
        payload = hashlib.sha256()
        scales = bytearray()
        with dst.open("xb") as out:
            for i in range(0, N, 1024):
                rows = min(1024, N-i)
                raw = f.read(rows*K*2)
                source.update(raw)
                x = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
                codes, s = pack_rows(x.reshape(rows, K))
                out.write(codes)
                payload.update(codes)
                scales.extend(s)
            out.write(scales)
            payload.update(scales)
    print(json.dumps(dict(bf16_head_sha256=source.hexdigest(), packed_sha256=payload.hexdigest(),
                          bytes=dst.stat().st_size, n=N, k=K, group=GS)))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("safetensors", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.safetensors, args.output)
