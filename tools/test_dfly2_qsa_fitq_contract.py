#!/usr/bin/env python3
"""Offline CPU-only FITQ 1.0 DFly2-QSA loader contract & fixture verification suite.

Optional external fixture checks read from `TF_DFLY2_COMPAT_KIT_DIR` when set.
Zero builds, zero GPU calls, zero network calls.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ZIG_FN = REPO_ROOT / "zig" / "src" / "families" / "flashnext"
KIT_DIR = Path(os.environ["TF_DFLY2_COMPAT_KIT_DIR"]) if os.environ.get("TF_DFLY2_COMPAT_KIT_DIR") else None
EXPECTED_MANIFEST_SHA256 = "93effd6f34db415cbc4b8ab7b4add20b516028b6457e3b01809d14ea95bff7b3"

FITQ_MAGIC = b"FITQ"
ALIGN = 64

# FITQ 1.0 split-trellis Q3 constants matching zig/src/core/fitq_codes.zig (SPEC §6.1, §6.6)
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)

CODE_SPECS = {
    "t4": dict(V=4, L=32, kS=16, W=32, centre256=7296, kS_c=8, f_bits=2, sc=1, delta=4),
    "t6": dict(V=4, L=32, kS=24, W=48, centre256=28800, kS_c=8, f_bits=4, sc=4, delta=3),
}

ALLOWED_LINEAR_CODES = ("plain8", "t6", "t4")


def align_up(n: int, a: int) -> int:
    return ((max(n, 1) + a - 1) // a) * a


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_pow2(v: int) -> bool:
    return v >= 1 and (v & (v - 1)) == 0


def bf16_to_f32_list(raw: bytes) -> list[float]:
    n = len(raw) // 2
    u16s = struct.unpack(f"<{n}H", raw)
    return list(struct.unpack(f"<{n}f", struct.pack(f"<{n}I", *(u << 16 for u in u16s))))


def f16_to_f32_list(raw: bytes) -> list[float]:
    n = len(raw) // 2
    return list(struct.unpack(f"<{n}e", raw))


def read_safetensors_f32(path: Path) -> dict[str, tuple[tuple[int, ...], list[float]]]:
    data = path.read_bytes()
    hlen = struct.unpack("<Q", data[:8])[0]
    hdr = json.loads(data[8 : 8 + hlen].decode("utf-8"))
    base = 8 + hlen
    out: dict[str, tuple[tuple[int, ...], list[float]]] = {}
    for name, ent in hdr.items():
        if name == "__metadata__":
            continue
        assert ent["dtype"] == "F32", f"{name} ref dtype {ent['dtype']} != F32"
        b0, b1 = ent["data_offsets"]
        raw = data[base + b0 : base + b1]
        n = (b1 - b0) // 4
        out[name] = (tuple(ent["shape"]), list(struct.unpack(f"<{n}f", raw)))
    return out


class FitqFile:
    """Minimal strict SPEC §3.4 FITQ 1.0 reader mirroring zig/src/core/fitq.zig."""

    def __init__(self, path: Path) -> None:
        raw = path.read_bytes()
        if len(raw) < 16:
            raise ValueError("BadHeaderLength: shorter than 16 bytes")
        if raw[:4] != FITQ_MAGIC:
            raise ValueError("BadMagic")
        ver = struct.unpack("<I", raw[4:8])[0]
        if ver != 1:
            raise ValueError(f"BadContainerVersion: {ver}")
        hlen = struct.unpack("<Q", raw[8:16])[0]
        if hlen > len(raw) - 16 or (16 + hlen) % ALIGN != 0:
            raise ValueError("BadHeaderLength")
        hdr_raw = raw[16 : 16 + hlen]
        hdr_text = hdr_raw.rstrip(b" ")
        if ((16 + len(hdr_text) + ALIGN - 1) // ALIGN) * ALIGN - 16 != hlen:
            raise ValueError("BadHeaderPadding")
        obj = json.loads(hdr_text.decode("utf-8"))
        if sorted(obj.keys()) != ["format", "meta", "tensors", "version"]:
            raise ValueError("BadTopLevel")
        if obj["format"] != "FITQ" or obj["version"] != 1:
            raise ValueError("BadFormatName/BadVersion")
        self.meta: dict = obj["meta"]
        self.tensors: dict[str, dict] = obj["tensors"]
        self.payload: bytes = raw[16 + hlen :]
        self.file_bytes = len(raw)

        # Layout & zero-gap & integrity check
        spans = []
        for tname, rec in self.tensors.items():
            for pname, (off, nb) in rec["parts"].items():
                if off % ALIGN != 0 or off + nb > len(self.payload):
                    raise ValueError(f"BadLayout: {tname}.{pname}")
                spans.append((off, off + nb, tname, pname))
        spans.sort()
        cursor = 0
        for s0, s1, tname, pname in spans:
            if s0 < cursor:
                raise ValueError(f"BadLayout overlap at {tname}.{pname}")
            if any(b != 0 for b in self.payload[cursor:s0]):
                raise ValueError(f"NonZeroGap before {tname}.{pname}")
            cursor = s1
        if cursor != len(self.payload):
            raise ValueError("TrailingBytes")

        # Per-tensor SHA-256 and weights_sha256 + signature (SPEC §4.2.1, mirrors zig/src/core/fitq_payload.zig)
        tensor_sha = self.meta.get("tensor_sha256")
        if not isinstance(tensor_sha, dict) or set(tensor_sha.keys()) != set(self.tensors.keys()):
            raise ValueError("BadTensorHashes")
        for tname in sorted(self.tensors.keys()):
            rec = self.tensors[tname]
            th = hashlib.sha256()
            for pname in sorted(rec["parts"].keys()):
                off, nb = rec["parts"][pname]
                th.update(self.payload[off : off + nb])
            got_hex = th.hexdigest()
            if got_hex != tensor_sha[tname]:
                raise ValueError(f"TensorHashMismatch: {tname}")
        w_canon = json.dumps(
            {"tensor_sha256": tensor_sha, "tensors": self.tensors},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        if sha256_bytes(w_canon) != self.meta.get("weights_sha256"):
            raise ValueError("WeightsMismatch")

        # Signature binds the stored header text with the 64 digits of meta.signature zeroed ('0' * 64)
        sig_want = self.meta.get("signature")
        if not isinstance(sig_want, str) or len(sig_want) != 64:
            raise ValueError("MissingIntegrity: signature")
        sig_needle = f'"signature":"{sig_want}"'.encode("utf-8")
        sig_zeroed = (f'"signature":"{"0" * 64}"').encode("utf-8")
        if hdr_text.count(sig_needle) != 1:
            raise ValueError("SignatureMismatch")
        if sha256_bytes(hdr_text.replace(sig_needle, sig_zeroed, 1)) != sig_want:
            raise ValueError("SignatureMismatch")

    def part_bytes(self, name: str, part: str) -> bytes:
        off, nb = self.tensors[name]["parts"][part]
        return self.payload[off : off + nb]

    def target_identity(self) -> dict[str, str | None]:
        m = self.meta.get("model") or {}
        return {
            "model_type": m.get("model_type"),
            "config_sha256": m.get("config_sha256"),
            "weights_sha256": self.meta.get("weights_sha256"),
        }


def pair_drafter(drafter: FitqFile, target: dict[str, str | None] | None) -> None:
    if target is None:
        raise ValueError("DFly2QSAFitqTargetRequired")
    d = drafter.meta.get("drafter")
    t = d.get("target") if isinstance(d, dict) else None
    if not isinstance(t, dict):
        raise ValueError("DrafterTargetMismatch: missing meta.drafter.target")
    d_mt = t.get("model_type")
    d_cs = t.get("config_sha256")
    if not isinstance(d_mt, str) or not d_mt:
        raise ValueError("DrafterTargetMismatch: missing model_type")
    if not isinstance(d_cs, str) or len(d_cs) != 64:
        raise ValueError("DrafterTargetMismatch: missing/bad config_sha256")
    if d_mt != target.get("model_type"):
        raise ValueError(f"DrafterTargetMismatch: model_type {d_mt} != {target.get('model_type')}")
    if d_cs != target.get("config_sha256"):
        raise ValueError(f"DrafterTargetMismatch: config_sha256 mismatch")
    if "weights_sha256" in t and t["weights_sha256"] != target.get("weights_sha256"):
        raise ValueError("DrafterTargetMismatch: weights_sha256 mismatch")


def decode_ring_split_q3(code: str, tile_bytes: bytes) -> list[int]:
    """Exact pure-Python mirror of zig/src/core/fitq_codes.zig:decodeRing for t4/t6 (Q3)."""
    s = CODE_SPECS[code]
    steps = 64  # 256 / V (V=4)
    kS_c = s["kS_c"]
    L = s["L"]
    nbits_c = steps * kS_c  # 512
    w_c = nbits_c // 32  # 16
    coarse_words = struct.unpack(f"<{w_c}I", tile_bytes[: 4 * w_c])
    wf_bytes = tile_bytes[4 * w_c :]
    f_bits = s["f_bits"]
    sc = s["sc"]
    delta = s["delta"]
    q = [0] * 256

    for t in range(steps):
        first = ((t + 1) * kS_c + nbits_c - L) % nbits_c
        j = first // 32
        off = first % 32
        comb = (coarse_words[j] << 32) | coarse_words[(j + 1) % w_c]
        state = (comb >> (64 - off - L)) & 0xFFFFFFFF

        a = (state * K0[t & 3]) & 0xFFFFFFFF
        b = (state * K1[t & 3]) & 0xFFFFFFFF
        cv = ((a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F) + (b & 0x0F0F0F0F)) & 0xFFFFFFFF

        if f_bits == 2:
            w = struct.unpack_from("<I", wf_bytes, 4 * (t >> 2))[0]
            fv = (w >> (2 * (t & 3))) & 0x03030303
        else:  # f_bits == 4
            w = struct.unpack_from("<I", wf_bytes, 4 * (t >> 1))[0]
            fv = (w >> (4 * (t & 1))) & 0x0F0F0F0F

        r = (sc * cv + delta * fv) & 0xFFFFFFFF
        for v in range(4):
            q[4 * t + v] = (r >> (8 * v)) & 0xFF
    return q


def hadamard_inplace(vec: list[float], start: int, block: int) -> None:
    h = 1
    while h < block:
        for i in range(0, block, 2 * h):
            for j in range(i, i + h):
                a = vec[start + j]
                c = vec[start + j + h]
                vec[start + j] = a + c
                vec[start + j + h] = a - c
        h *= 2
    inv = 1.0 / math.sqrt(float(block))
    for j in range(block):
        vec[start + j] *= inv


def decode_linear_f32(f: FitqFile, name: str) -> list[float]:
    rec = f.tensors[name]
    N, K = rec["shape"]
    s_row = f16_to_f32_list(f.part_bytes(name, "s_row"))
    kind = rec["kind"]
    if kind == "plain8":
        u8 = f.part_bytes(name, "u8")
        wt = [s_row[r] * (float(u8[r * K + c]) - 128.0) for r in range(N) for c in range(K)]
    else:
        code = rec["code"]
        unit = float(rec["unit"])
        centre = CODE_SPECS[code]["centre256"] / 256.0
        streams = f.part_bytes(name, "streams")
        wb = CODE_SPECS[code]["W"] * 4
        q_mat = [0] * (N * K)
        for tr in range(N // 16):
            for tc in range(K // 16):
                tidx = tr * (K // 16) + tc
                tile = decode_ring_split_q3(code, streams[tidx * wb : (tidx + 1) * wb])
                for r0 in range(16):
                    row_off = (tr * 16 + r0) * K + tc * 16
                    q_mat[row_off : row_off + 16] = tile[r0 * 16 : (r0 + 1) * 16]
        wt = [((float(q_mat[r * K + c]) - centre) * unit) * s_row[r] for r in range(N) for c in range(K)]

    rot_in = rec["rot_in"]
    if rot_in > 1:
        sign_bits = f.part_bytes(rec["sign_in"], "bits")
        neg = [((sign_bits[c // 8] >> (c % 8)) & 1) == 1 for c in range(K)]
        out = [0.0] * (N * K)
        for r in range(N):
            row = wt[r * K : (r + 1) * K]
            for b0 in range(0, K, rot_in):
                hadamard_inplace(row, b0, rot_in)
            for c in range(K):
                if neg[c]:
                    row[c] = -row[c]
            # Round once to fp32
            out[r * K : (r + 1) * K] = list(struct.unpack(f"<{K}f", struct.pack(f"<{K}f", *row)))
        return out
    return list(struct.unpack(f"<{N * K}f", struct.pack(f"<{N * K}f", *wt)))


def is_gemma_norm(name: str) -> bool:
    if name in {
        "norm.weight",
        "mtp_fusion.enorm.weight",
        "mtp_fusion.hnorm.weight",
        "hidden_correction.hidden_norm.weight",
        "hidden_correction.embed_norm.weight",
        "hidden_correction.attention.q_norm.weight",
        "hidden_correction.attention.k_norm.weight",
    }:
        return True
    return name.startswith("layers.") and name.endswith((
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        ".self_attn.q_norm.weight",
        ".self_attn.k_norm.weight",
    ))


def validate_dfly2_fitq(f: FitqFile, geom: dict[str, int], target: dict[str, str | None] | None) -> dict:
    pair_drafter(f, target)
    if f.meta.get("partial") is not None:
        raise ValueError("DFly2QSAFitqPartial")
    if f.meta.get("snapshot") != "1.0":
        raise ValueError("DFly2QSAFitqSnapshot")
    if f.meta.get("names", {}).get("layers") != "layers.":
        raise ValueError("DFly2QSAFitqNames")
    dmeta = f.meta.get("drafter", {})
    if dmeta.get("schema") != "dfly2_qsa":
        raise ValueError("DFly2QSAFitqSchema")
    linear_code = dmeta.get("linear")
    if linear_code not in ALLOWED_LINEAR_CODES:
        raise ValueError(f"DFly2QSAFitqCode: {linear_code}")

    H = geom["hidden"]
    I = geom["intermediate"]
    L = geom["layers"]
    HQ = geom["heads"]
    HKV = geom["kv_heads"]
    D = geom["head_dim"]
    HC_I = geom["hc_intermediate"]
    QW = HQ * D
    QPW = QW * 2
    KVW = HKV * D

    expected_exact = {
        "norm.weight": (H,),
        "mtp_fusion.enorm.weight": (H,),
        "mtp_fusion.hnorm.weight": (H,),
        "mtp_fusion.gate": (H,),
        "hidden_correction.hidden_norm.weight": (H,),
        "hidden_correction.embed_norm.weight": (H,),
        "hidden_correction.attention.q_norm.weight": (D,),
        "hidden_correction.attention.k_norm.weight": (D,),
        "confidence_head.proj.weight": (1, H),
        "confidence_head.proj.bias": (1,),
    }
    expected_linear = {
        "mtp_fusion.eh_proj.weight": (H, 2 * H),
        "hidden_correction.gate_proj.weight": (HC_I, 2 * H),
        "hidden_correction.up_proj.weight": (HC_I, 2 * H),
        "hidden_correction.down_proj.weight": (H, HC_I),
        "hidden_correction.attention.q_in.weight": (QW, 2 * H),
        "hidden_correction.attention.k_in.weight": (KVW, H),
        "hidden_correction.attention.v_in.weight": (KVW, H),
        "hidden_correction.attention.o_proj.weight": (H, QW),
    }
    for li in range(L):
        expected_exact[f"layers.{li}.input_layernorm.weight"] = (H,)
        expected_exact[f"layers.{li}.post_attention_layernorm.weight"] = (H,)
        expected_exact[f"layers.{li}.self_attn.q_norm.weight"] = (D,)
        expected_exact[f"layers.{li}.self_attn.k_norm.weight"] = (D,)
        expected_linear[f"layers.{li}.self_attn.q_proj.weight"] = (QPW, H)
        expected_linear[f"layers.{li}.self_attn.k_proj.weight"] = (KVW, H)
        expected_linear[f"layers.{li}.self_attn.v_proj.weight"] = (KVW, H)
        expected_linear[f"layers.{li}.self_attn.o_proj.weight"] = (H, QW)
        expected_linear[f"layers.{li}.mlp.gate_proj.weight"] = (I, H)
        expected_linear[f"layers.{li}.mlp.up_proj.weight"] = (I, H)
        expected_linear[f"layers.{li}.mlp.down_proj.weight"] = (H, I)

    non_signs = {k: v for k, v in f.tensors.items() if v["kind"] != "signs"}
    signs = {k: v for k, v in f.tensors.items() if v["kind"] == "signs"}
    if set(non_signs.keys()) != set(expected_exact.keys()) | set(expected_linear.keys()):
        raise ValueError("DFly2QSAFitqTensorCount")

    for name, shape in expected_exact.items():
        rec = non_signs[name]
        if rec["role"] != "drafter" or rec["kind"] != "exact" or rec["dtype"] != "BF16":
            raise ValueError(f"DFly2QSAFitqNotBf16: {name}")
        if tuple(rec["shape"]) != shape:
            raise ValueError(f"DFly2QSAFitqBadShape: {name}")
        vals = bf16_to_f32_list(f.part_bytes(name, "data"))
        if not all(math.isfinite(x) for x in vals):
            raise ValueError(f"DFly2QSAFitqNonFinite: {name}")

    used_signs: set[str] = set()
    hc_max_rot = 1
    for name, (N, K) in expected_linear.items():
        rec = non_signs[name]
        if rec["role"] != "drafter" or tuple(rec["shape"]) != (N, K):
            raise ValueError(f"DFly2QSAFitqBadShape: {name}")
        if linear_code == "plain8":
            if rec["kind"] != "plain8":
                raise ValueError(f"DFly2QSAFitqCode: {name}")
        else:
            if rec["kind"] != "packed" or rec.get("code") != linear_code:
                raise ValueError(f"DFly2QSAFitqCode: {name}")
            if not (math.isfinite(rec["unit"]) and rec["unit"] > 0.0):
                raise ValueError(f"DFly2QSAFitqNonFinite: {name}")
        if rec["rot_out"] != 1 or "out_signs" in rec["parts"]:
            raise ValueError(f"DFly2QSAFitqBadRotation: {name}")
        rot_in = rec["rot_in"]
        if not is_pow2(rot_in) or rot_in > 4096 or K % rot_in != 0:
            raise ValueError(f"DFly2QSAFitqBadRotation: {name}")
        scales = f16_to_f32_list(f.part_bytes(name, "s_row"))
        if len(scales) != N or not all(math.isfinite(x) and x != 0.0 for x in scales):
            raise ValueError(f"DFly2QSAFitqNonFinite: {name}")
        if rot_in == 1:
            if rec["sign_in"] is not None:
                raise ValueError(f"DFly2QSAFitqBadSigns: {name}")
        else:
            sn = rec["sign_in"]
            if sn not in signs:
                raise ValueError(f"DFly2QSAFitqBadSigns: {name}")
            sr = signs[sn]
            if sr["role"] != "signs" or sr["n"] != K or sr["block"] != rot_in:
                raise ValueError(f"DFly2QSAFitqBadSigns: {sn}")
            used_signs.add(sn)
        if name in {
            "hidden_correction.gate_proj.weight",
            "hidden_correction.up_proj.weight",
            "hidden_correction.attention.q_in.weight",
        }:
            hc_max_rot = max(hc_max_rot, rot_in)

    if used_signs != set(signs.keys()):
        raise ValueError("DFly2QSAFitqOrphanSigns")

    return {
        "linear_code": linear_code,
        "exact_count": len(expected_exact),
        "linear_count": len(expected_linear),
        "sign_count": len(used_signs),
        "hc_max_rot_in": hc_max_rot,
        "hc_requires_concat": hc_max_rot > H,
    }


def estimate_full_budget_py(code: str, max_bs: int = 16, sms: int = 188, own_kernels: bool = False) -> dict[str, int]:
    """Exact Python mirror of dfly2_qsa_fitq_read.zig:estimateRuntimeBudget for cross-checking."""
    words = {"plain8": 64, "t6": 48, "t4": 32}[code]
    has_vsum = code in ("t6", "t4")
    has_signs = code != "plain8"
    H, I, L, QW, QPW, KVW, HC_I, D = 2048, 6144, 5, 4096, 8192, 512, 2048, 256

    linears = [
        (H, 2 * H, 1),
        (QPW, H, L),
        (KVW, H, 2 * L),
        (H, QW, L),
        (I, H, 2 * L),
        (H, I, L),
        (HC_I, 2 * H, 2),
        (H, HC_I, 1),
        (QW, 2 * H, 1),
        (KVW, H, 2),
        (H, QW, 1),
    ]
    rows128 = lambda n: ((n + 127) // 128) * 128
    row_pitch = lambda k: ((k + 63) // 64) * 64

    packed_b = repacked_b = scales_signs_b = vsum_b = max_stage = k_most = 0
    for n, k, cnt in linears:
        part_b = (n // 16) * (k // 16) * words * 4
        srow_b = n * 2
        sign_b = (((k + 31) // 32) * 4) if has_signs else 0
        lay_b = (rows128(n) // 128) * ((k + 63) // 64) * words * 32 * 4
        vs_b = (rows128(n) * 4) if has_vsum else 0

        packed_b += cnt * (part_b + srow_b + sign_b)
        repacked_b += cnt * align_up(lay_b, 256)
        scales_signs_b += cnt * (align_up(srow_b, 256) + (align_up(sign_b, 256) if has_signs else 0))
        vsum_b += cnt * (align_up(vs_b, 256) if vs_b else 0)
        max_stage = max(max_stage, part_b)
        k_most = max(k_most, k)

    n_h_norms = 5 + 2 * L  # 15
    n_d_norms = 2 + 2 * L  # 12
    exact_disk_b = (n_h_norms * H + n_d_norms * D + H + H + 1) * 2
    packed_b += exact_disk_b
    exact_dev_b = n_h_norms * align_up(H * 4, 256) + n_d_norms * align_up(D * 4, 256) + align_up(H * 2, 256) + align_up(H * 4, 256)

    cap_rows = max_bs * 8
    rows_b = align_up(cap_rows * row_pitch(k_most) + 2 * cap_rows * 4, 256)
    acc_gu = 2 * align_up(128 * rows128(I) * 4, 256)
    acc_qkv = align_up(128 * rows128(QPW) * 4, 256) + 2 * align_up(128 * rows128(KVW) * 4, 256)
    acc_most = max(acc_gu, acc_qkv)
    cnt_gu = 2 * align_up(4 * (rows128(I) // 128) * 4, 256)
    cnt_qkv = align_up(4 * (rows128(QPW) // 128) * 4, 256) + 2 * align_up(4 * (rows128(KVW) // 128) * 4, 256)
    cnt_most = max(cnt_gu, cnt_qkv)
    rot_spread_b = align_up(16 * 64 * 4, 256)
    kt_most = (k_most + 63) // 64
    nb_h = max(1, rows128(H) // 128)
    nks_most = max(1, min((2 * max(sms, 1)) // nb_h, kt_most // 4))
    nacc_most = align_up(nks_most * 16 * rows128(H) * 4, 256)
    seg_bytes = (1 + 4 * L + 4) * align_up(3 * 144, 256)
    dense_work_b = rows_b + acc_most + cnt_most + rot_spread_b + nacc_most + seg_bytes
    dense_once_b = (nb_h * 2 * ((k_most + 255) // 256) * 128 * 128) if (cap_rows > 64 and code != "plain8") else 0
    own_sk_b = (192 * 16384 * 4 + 64 * 4) if own_kernels else 0
    ones_stage_b = align_up(row_pitch(k_most), 256) if has_vsum else 0
    steady = repacked_b + scales_signs_b + vsum_b + exact_dev_b + dense_work_b + dense_once_b + own_sk_b
    peak = steady + align_up(max_stage, 256) + ones_stage_b
    return dict(
        packed_storage_bytes=packed_b,
        repacked_tiles_bytes=repacked_b,
        scales_and_signs_bytes=scales_signs_b,
        vsum_bytes=vsum_b,
        exact_device_bytes=exact_dev_b,
        dense_kit_work_bytes=dense_work_b,
        dense_kit_once_bytes=dense_once_b,
        own_kernels_sk_bytes=own_sk_b,
        peak_upload_stage_bytes=align_up(max_stage, 256) + ones_stage_b,
        steady_state_fitq_bytes=steady,
        peak_load_fitq_bytes=peak,
    )


class TestDFly2QSAFitqContract(unittest.TestCase):
    TINY_GEOM = dict(hidden=16, intermediate=16, layers=1, heads=2, kv_heads=1, head_dim=16, hc_intermediate=16)
    QWEN4_GEOM = dict(hidden=2048, intermediate=6144, layers=5, heads=16, kv_heads=2, head_dim=256, hc_intermediate=2048)

    def test_kit_manifest_intact(self) -> None:
        if KIT_DIR is None or not KIT_DIR.is_dir():
            self.skipTest("set TF_DFLY2_COMPAT_KIT_DIR to run external loader compat kit checks")
        manifest = KIT_DIR / "manifest.sha256"
        self.assertTrue(manifest.is_file(), f"missing {manifest}")
        self.assertEqual(sha256_file(manifest), EXPECTED_MANIFEST_SHA256)
        lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(lines), 21)
        for ln in lines:
            want_sha, rel = ln.split(None, 1)
            self.assertEqual(sha256_file(KIT_DIR / rel), want_sha, f"checksum mismatch on {rel}")

    def test_valid_fixtures_pairing_validation_and_fp32_dequant_parity(self) -> None:
        if KIT_DIR is None or not KIT_DIR.is_dir():
            self.skipTest("set TF_DFLY2_COMPAT_KIT_DIR to run external loader compat kit checks")
        t1 = FitqFile(KIT_DIR / "target" / "qwen4_target_tier1.fitq").target_identity()
        t2 = FitqFile(KIT_DIR / "target" / "qwen4_target_tier2.fitq").target_identity()
        self.assertEqual(t1["model_type"], t2["model_type"])
        self.assertEqual(t1["config_sha256"], t2["config_sha256"])
        self.assertNotEqual(t1["weights_sha256"], t2["weights_sha256"])

        cases = [
            ("fixtures/plain8", "plain8", False, 0),
            ("fixtures/t6", "t6", True, 15),
            ("fixtures/t4", "t4", True, 15),
            ("fixtures/t6_rot16", "t6", False, 15),
        ]
        for rel_dir, want_code, want_concat, want_signs in cases:
            f = FitqFile(KIT_DIR / rel_dir / "drafter.fitq")
            s1 = validate_dfly2_fitq(f, self.TINY_GEOM, t1)
            s2 = validate_dfly2_fitq(f, self.TINY_GEOM, t2)
            self.assertEqual(s1, s2)
            self.assertEqual(s1["linear_code"], want_code)
            self.assertEqual(s1["exact_count"], 14)
            self.assertEqual(s1["linear_count"], 15)
            self.assertEqual(s1["sign_count"], want_signs)
            self.assertEqual(s1["hc_requires_concat"], want_concat)

            # Fail closed on missing target or wrong geometry
            with self.assertRaisesRegex(ValueError, "DFly2QSAFitqTargetRequired"):
                validate_dfly2_fitq(f, self.TINY_GEOM, None)
            with self.assertRaisesRegex(ValueError, "DFly2QSAFitqTensorCount"):
                validate_dfly2_fitq(f, self.QWEN4_GEOM, t1)

            # Exact FP32 reference parity for all 29 tensors (14 exact + 15 linear)
            ref = read_safetensors_f32(KIT_DIR / rel_dir / "dequantized_ref_fp32.safetensors")
            self.assertEqual(len(ref), 29)
            gemma_norms = 0
            non_norms = 0
            for name, (rshape, rvals) in ref.items():
                rec = f.tensors[name]
                self.assertEqual(tuple(rec["shape"]), rshape)
                if rec["kind"] == "exact":
                    got = bf16_to_f32_list(f.part_bytes(name, "data"))
                    self.assertEqual(got, rvals, f"exact tensor mismatch on {rel_dir}/{name}")
                    if is_gemma_norm(name):
                        gemma_norms += 1
                    else:
                        non_norms += 1
                        self.assertIn(
                            name,
                            {"mtp_fusion.gate", "confidence_head.proj.weight", "confidence_head.proj.bias"},
                        )
                else:
                    got = decode_linear_f32(f, name)
                    N, K = rshape
                    for r in range(N):
                        g_row = got[r * K : (r + 1) * K]
                        w_row = rvals[r * K : (r + 1) * K]
                        max_diff = max(abs(a - b) for a, b in zip(g_row, w_row))
                        max_ref = max(abs(b) for b in w_row)
                        self.assertLessEqual(
                            max_diff,
                            (2.0 ** -22) * max(max_ref, 1.0),
                            f"linear dequant drift on {rel_dir}/{name} row {r}: {max_diff}",
                        )
            self.assertEqual(gemma_norms, 11)
            self.assertEqual(non_norms, 3)

    def test_malformed_fixtures_and_negative_cases_fail_closed(self) -> None:
        if KIT_DIR is None or not KIT_DIR.is_dir():
            self.skipTest("set TF_DFLY2_COMPAT_KIT_DIR to run external loader compat kit checks")
        t1 = FitqFile(KIT_DIR / "target" / "qwen4_target_tier1.fitq").target_identity()
        with self.assertRaises(ValueError):
            FitqFile(KIT_DIR / "malformed" / "corrupt_payload_byte.fitq")
        with self.assertRaises(ValueError):
            FitqFile(KIT_DIR / "malformed" / "truncated_64b.fitq")
        with self.assertRaises(ValueError):
            FitqFile(KIT_DIR / "malformed" / "missing_target_config_sha.fitq")

        valid_p8 = FitqFile(KIT_DIR / "fixtures" / "plain8" / "drafter.fitq")
        wrong_mt = FitqFile(KIT_DIR / "malformed" / "wrong_target_model_type.fitq").target_identity()
        wrong_cfg = FitqFile(KIT_DIR / "malformed" / "wrong_target_config_sha.fitq").target_identity()
        with self.assertRaisesRegex(ValueError, "model_type"):
            validate_dfly2_fitq(valid_p8, self.TINY_GEOM, wrong_mt)
        with self.assertRaisesRegex(ValueError, "config_sha256"):
            validate_dfly2_fitq(valid_p8, self.TINY_GEOM, wrong_cfg)

    def test_73_tensor_byte_budget_matches_kit_and_separates_runtime_vram(self) -> None:
        if KIT_DIR is None or not KIT_DIR.is_dir():
            self.skipTest("set TF_DFLY2_COMPAT_KIT_DIR to run external loader compat kit checks")
        kit_budget = json.loads((KIT_DIR / "byte_budget_73tensor.json").read_text(encoding="utf-8"))
        for code in ("plain8", "t6", "t4"):
            b = estimate_full_budget_py(code, max_bs=16, sms=188, own_kernels=False)
            self.assertEqual(
                b["packed_storage_bytes"],
                kit_budget["variants"][code]["bytes"]["raw_payload_sum"],
                f"packed_storage_bytes drift for {code}",
            )
            self.assertGreater(b["steady_state_fitq_bytes"], b["packed_storage_bytes"])
            self.assertGreater(b["peak_load_fitq_bytes"], b["steady_state_fitq_bytes"])
            if code == "plain8":
                self.assertEqual(b["vsum_bytes"], 0)
                self.assertEqual(b["dense_kit_once_bytes"], 0)
            else:
                self.assertGreater(b["vsum_bytes"], 0)
                self.assertEqual(b["dense_kit_once_bytes"], 12_582_912)

    def test_zig_sources_invariants_and_cross_file_wiring(self) -> None:
        cfg_src = (ZIG_FN / "dfly2_qsa_config.zig").read_text(encoding="utf-8")
        read_src = (ZIG_FN / "dfly2_qsa_fitq_read.zig").read_text(encoding="utf-8")
        fitq_src = (ZIG_FN / "dfly2_qsa_fitq.zig").read_text(encoding="utf-8")
        load_src = (ZIG_FN / "dfly2_qsa_load.zig").read_text(encoding="utf-8")
        drv_src = (ZIG_FN / "dfly2_qsa.zig").read_text(encoding="utf-8")
        lanes_load = (ZIG_FN / "cuda_lanes_load.zig").read_text(encoding="utf-8")
        solo_fit = (ZIG_FN / "cuda_solo_fit.zig").read_text(encoding="utf-8")
        lanes = (ZIG_FN / "cuda_lanes.zig").read_text(encoding="utf-8")
        test_root = (REPO_ROOT / "zig" / "src" / "flashnext_drafter_fitq_tests.zig").read_text(encoding="utf-8")

        # 1. Explicit opt-in gate strictly defaults OFF; no fallback in either direction.
        self.assertIn('TF_DFLY2_FITQ', cfg_src)
        self.assertIn("DFly2QSAFitqOptInRequired", load_src)
        self.assertIn("DFly2QSAFitqMissing", load_src)
        self.assertIn("DFly2QSAAmbiguousCheckpoint", load_src)

        # 2. Host validator has ZERO @import("cuda") and is wired into test-drafter-fitq.
        self.assertNotIn('@import("cuda")', read_src)
        self.assertIn("dfly2_qsa_fitq_read.zig", test_root)
        self.assertIn("pub const safetensors", test_root)
        self.assertIn("dfly2_qsa_fitq_read.zig", lanes)
        self.assertIn("dfly2_qsa_fitq.zig", lanes)

        # 3. HC K=4096 concatenated execution (no column splitting of rotated HC weights).
        self.assertIn("canColumnSplitHc", read_src)
        self.assertIn("dr.w.hc.guq", drv_src)
        self.assertIn(".w_h = null", fitq_src)
        self.assertIn(".w_e = null", fitq_src)
        self.assertIn("try sc.fill8(0, null);", drv_src)

        # 4. Target pairing & kernel borrowing wired in cuda_lanes_load and solo_fit.
        self.assertIn("own.engine.store.target()", lanes_load)
        self.assertIn("target_fk", lanes_load)
        self.assertIn("dfly2_fitq", solo_fit)
        self.assertIn("deviceBytesUpperBound", solo_fit)

        # 5. BF16 default, Gemma +1.0 vs non-norm gate/conf_head, zero persistent drafter KV preserved.
        self.assertIn('uploadNormF32("confidence_head.proj.weight", false)', fitq_src)
        self.assertIn('uploadRawBf16("mtp_fusion.gate")', fitq_src)
        self.assertIn("persistent_drafter_kv=0B", drv_src)


if __name__ == "__main__":
    unittest.main()
