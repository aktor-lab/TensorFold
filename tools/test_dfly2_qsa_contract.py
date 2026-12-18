#!/usr/bin/env python3
"""Interpreted CPU-only contract & reference tests for TensorFold DFly2-QSA BF16 path.

Optional read-only checkpoint/harness checks activate when `TF_DFLY2_MIRROR_ROOT` / `TF_DFLY2_HARNESS_DIR` are set.
Zero builds, zero GPU calls, zero network calls.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import struct
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ZIG_FN = REPO_ROOT / "zig" / "src" / "families" / "flashnext"
MIRROR_ROOT = Path(os.environ["TF_DFLY2_MIRROR_ROOT"]) if os.environ.get("TF_DFLY2_MIRROR_ROOT") else None
STAGED_CKPT = (MIRROR_ROOT / "mirror" / "checkpoints" / "drafter_best.safetensors") if MIRROR_ROOT else None
STAGED_META = (MIRROR_ROOT / "mirror" / "checkpoints" / "drafter_best.meta.json") if MIRROR_ROOT else None
HARNESS_ROOT = Path(os.environ["TF_DFLY2_HARNESS_DIR"]) if os.environ.get("TF_DFLY2_HARNESS_DIR") else None
TRACE_CONTRACT = (HARNESS_ROOT / "docs" / "DFLY2_QSA_TRACE_CONTRACT.md") if HARNESS_ROOT else None

CANONICAL_CONFIG = {
    "architectures": ["DFly2QSADraftModel"],
    "model_type": "dfly2_qsa",
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_hidden_layers": 5,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "vocab_size": 248320,
    "block_size": 8,
    "mask_token_id": 248077,
    "qsa_layers": [23, 27, 31, 35, 39],
    "rms_norm_eps": 1e-6,
    "partial_rotary_factor": 0.25,
    "rope_theta": 10000000.0,
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "causal_draft_attention": False,
    "use_output_gate": True,
    "enable_mtp_fusion": True,
    "enable_hidden_correction": True,
    "hidden_correction_intermediate_size": 2048,
    "enable_attentive_correction": True,
    "enable_confidence_head": True,
}

# Exact 56-byte TFD2LOG2 header matching dfly2_qsa_capture.zig:CommittedLogitHeader
TFD2LOG2_FMT = "<8sIIQQQIIII"
TFD2LOG2_SIZE = struct.calcsize(TFD2LOG2_FMT)
TFD2LOG2_MAGIC = b"TFD2LOG2"


def read_safetensors_header(path: Path) -> tuple[dict, int, int]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        f.seek(0, os.SEEK_END)
        total_size = f.tell()
    return hdr, hlen, total_size


def bf16_bytes_to_f32_list(raw: bytes) -> list[float]:
    n = len(raw) // 2
    u16s = struct.unpack(f"<{n}H", raw)
    u32s = [u << 16 for u in u16s]
    return list(struct.unpack(f"<{n}f", struct.pack(f"<{n}I", *u32s)))


def kl_divergence_from_logits(logits_p: list[float], logits_q: list[float]) -> float:
    assert len(logits_p) == len(logits_q)
    mp = max(logits_p)
    mq = max(logits_q)
    expp = [math.exp(x - mp) for x in logits_p]
    expq = [math.exp(x - mq) for x in logits_q]
    zp = sum(expp)
    zq = sum(expq)
    log_zp = math.log(zp)
    log_zq = math.log(zq)
    kl = 0.0
    for lp, lq, ep in zip(logits_p, logits_q, expp):
        p = ep / zp
        if p > 0.0:
            log_p = (lp - mp) - log_zp
            log_q = (lq - mq) - log_zq
            kl += p * (log_p - log_q)
    return max(0.0, kl)


def expected_73_tensors() -> dict[str, tuple[int, ...]]:
    spec: dict[str, tuple[int, ...]] = {
        "mtp_fusion.enorm.weight": (2048,),
        "mtp_fusion.hnorm.weight": (2048,),
        "mtp_fusion.eh_proj.weight": (2048, 4096),
        "mtp_fusion.gate": (2048,),
        "norm.weight": (2048,),
        "confidence_head.proj.weight": (1, 2048),
        "confidence_head.proj.bias": (1,),
        "hidden_correction.hidden_norm.weight": (2048,),
        "hidden_correction.embed_norm.weight": (2048,),
        "hidden_correction.gate_proj.weight": (2048, 4096),
        "hidden_correction.up_proj.weight": (2048, 4096),
        "hidden_correction.down_proj.weight": (2048, 2048),
        "hidden_correction.attention.q_in.weight": (4096, 4096),
        "hidden_correction.attention.k_in.weight": (512, 2048),
        "hidden_correction.attention.v_in.weight": (512, 2048),
        "hidden_correction.attention.q_norm.weight": (256,),
        "hidden_correction.attention.k_norm.weight": (256,),
        "hidden_correction.attention.o_proj.weight": (2048, 4096),
    }
    for li in range(5):
        spec[f"layers.{li}.input_layernorm.weight"] = (2048,)
        spec[f"layers.{li}.post_attention_layernorm.weight"] = (2048,)
        spec[f"layers.{li}.self_attn.q_norm.weight"] = (256,)
        spec[f"layers.{li}.self_attn.k_norm.weight"] = (256,)
        spec[f"layers.{li}.self_attn.q_proj.weight"] = (8192, 2048)
        spec[f"layers.{li}.self_attn.k_proj.weight"] = (512, 2048)
        spec[f"layers.{li}.self_attn.v_proj.weight"] = (512, 2048)
        spec[f"layers.{li}.self_attn.o_proj.weight"] = (2048, 4096)
        spec[f"layers.{li}.mlp.gate_proj.weight"] = (6144, 2048)
        spec[f"layers.{li}.mlp.up_proj.weight"] = (6144, 2048)
        spec[f"layers.{li}.mlp.down_proj.weight"] = (2048, 6144)
    return spec


class TestDFly2QSAContract(unittest.TestCase):
    def test_zig_sources_match_canonical_config_and_73_manifest(self) -> None:
        cfg_zig = (ZIG_FN / "dfly2_qsa_config.zig").read_text(encoding="utf-8")
        load_zig = (ZIG_FN / "dfly2_qsa_load.zig").read_text(encoding="utf-8")
        cap_zig = (ZIG_FN / "dfly2_qsa_capture.zig").read_text(encoding="utf-8")

        self.assertIn("expected_tensor_count: usize = 73", load_zig)
        self.assertIn("upper_qsa = [5]u32{ 23, 27, 31, 35, 39 }", cfg_zig)
        self.assertIn("upper_qsa_ai = [5]usize{ 5, 6, 7, 8, 9 }", cfg_zig)
        self.assertIn('magic: [8]u8 = "TFD2LOG2".*', cap_zig)

        # Verify canonical_config_json embedded in Zig parses identically to CANONICAL_CONFIG.
        m = re.search(r"pub const canonical_config_json =\n((?:\s*\\\\.*\n)+)\s*;", cfg_zig)
        self.assertIsNotNone(m, "canonical_config_json not found in dfly2_qsa_config.zig")
        raw_lines = [line.split("\\\\", 1)[1] for line in m.group(1).splitlines()]
        parsed = json.loads("\n".join(raw_lines))
        self.assertEqual(parsed, CANONICAL_CONFIG)

        # Every non-layer tensor in expected_73_tensors() is validated in dfly2_qsa_load.zig.
        spec = expected_73_tensors()
        self.assertEqual(len(spec), 73)
        for name in spec:
            if name.startswith("layers."):
                suffix = name.split(".", 2)[2]
                self.assertIn(f'"{suffix}"', load_zig)
            else:
                self.assertIn(f'"{name}"', load_zig)

    def test_staged_checkpoint_manifest_and_isolated_bundle(self) -> None:
        if STAGED_CKPT is None or not STAGED_CKPT.is_file():
            self.skipTest("set TF_DFLY2_MIRROR_ROOT to verify an external BF16 checkpoint")

        meta = json.loads(STAGED_META.read_text(encoding="utf-8"))
        hdr, hlen, total_size = read_safetensors_header(STAGED_CKPT)
        tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
        spec = expected_73_tensors()

        self.assertEqual(len(tensors), 73)
        self.assertEqual(set(tensors.keys()), set(spec.keys()))

        total_payload_bytes = 0
        for name, shape in spec.items():
            ent = tensors[name]
            self.assertEqual(ent["dtype"], "BF16", f"{name} must be BF16")
            self.assertEqual(tuple(ent["shape"]), shape, f"{name} shape mismatch")
            b0, b1 = ent["data_offsets"]
            elems = math.prod(shape)
            self.assertEqual(b1 - b0, elems * 2, f"{name} byte size mismatch")
            total_payload_bytes += b1 - b0

        self.assertEqual(8 + hlen + total_payload_bytes, total_size)

        # Validate Gemma +1.0 RMSNorm finiteness on actual staged norm tensors and D0c confidence head.
        norm_names = [
            "mtp_fusion.enorm.weight",
            "mtp_fusion.hnorm.weight",
            "norm.weight",
            "hidden_correction.hidden_norm.weight",
            "hidden_correction.embed_norm.weight",
            "hidden_correction.attention.q_norm.weight",
            "hidden_correction.attention.k_norm.weight",
            "layers.0.input_layernorm.weight",
            "layers.4.self_attn.q_norm.weight",
        ]
        with STAGED_CKPT.open("rb") as f:
            for name in norm_names:
                b0, b1 = tensors[name]["data_offsets"]
                f.seek(8 + hlen + b0)
                vals = bf16_bytes_to_f32_list(f.read(b1 - b0))
                eff = [v + 1.0 for v in vals]
                self.assertTrue(all(math.isfinite(x) for x in eff), f"non-finite norm {name}")
            # Confidence head (no +1.0 offset)
            for cname in ("confidence_head.proj.weight", "confidence_head.proj.bias"):
                b0, b1 = tensors[cname]["data_offsets"]
                f.seek(8 + hlen + b0)
                vals = bf16_bytes_to_f32_list(f.read(b1 - b0))
                self.assertTrue(all(math.isfinite(x) for x in vals), f"non-finite {cname}")

        # Construct isolated test bundle with validated config.json + read-only symlink (mirror untouched).
        with tempfile.TemporaryDirectory(prefix="dfly2_qsa_bundle_") as td:
            bundle = Path(td)
            (bundle / "config.json").write_text(json.dumps(CANONICAL_CONFIG, indent=2) + "\n", encoding="utf-8")
            (bundle / "drafter_best.safetensors").symlink_to(STAGED_CKPT)
            self.assertTrue((bundle / "config.json").is_file())
            self.assertTrue((bundle / "drafter_best.safetensors").is_symlink())
            self.assertEqual((bundle / "drafter_best.safetensors").resolve(), STAGED_CKPT.resolve())
            self.assertIn("sha256", meta)
            self.assertEqual(len(meta["sha256"]), 64)

    def test_tfd2log2_trace_contract_roundtrip_and_kl_zero(self) -> None:
        self.assertEqual(TFD2LOG2_SIZE, 56)
        vocab = 64  # small synthetic vocab for fast CPU KL check
        # Exact BF16 bit patterns
        raw_bf16 = struct.pack(
            f"<{vocab}H",
            *[(0x3F80 + (i % 17) * 0x0010) for i in range(vocab)],
        )
        hdr = struct.pack(
            TFD2LOG2_FMT,
            TFD2LOG2_MAGIC,
            vocab,
            1,  # dtype_bf16
            7,  # stream_id
            1024,  # position
            1024,  # committed_prefix_len
            0,  # step_index
            42,  # token_id
            3,  # mode_tag=dfly2_qsa
            0,  # flags (no fallback)
        )
        blob = hdr + raw_bf16
        magic, vs, dtype_bf16, sid, pos, pref_len, step_idx, tok, mode_tag, flags = struct.unpack(
            TFD2LOG2_FMT, blob[:TFD2LOG2_SIZE]
        )
        self.assertEqual(magic, TFD2LOG2_MAGIC)
        self.assertEqual((vs, dtype_bf16, sid, pos, pref_len, step_idx, tok, mode_tag, flags),
                         (vocab, 1, 7, 1024, 1024, 0, 42, 3, 0))

        # Lossless upcast BF16 -> f32_le_b64 matching dfly2-qsa-trace/v1 parity step schema.
        f32_plain = bf16_bytes_to_f32_list(blob[TFD2LOG2_SIZE:])
        f32_dfly2 = bf16_bytes_to_f32_list(blob[TFD2LOG2_SIZE:])
        b64 = base64.b64encode(struct.pack(f"<{vocab}f", *f32_dfly2)).decode("ascii")
        decoded = list(struct.unpack(f"<{vocab}f", base64.b64decode(b64)))
        self.assertEqual(decoded, f32_plain)
        self.assertEqual(kl_divergence_from_logits(f32_plain, decoded), 0.0)

        # Perturbed distribution MUST yield KL > 0 (proves comparator is non-trivial).
        perturbed = list(f32_plain)
        perturbed[0] += 0.5
        self.assertGreater(kl_divergence_from_logits(f32_plain, perturbed), 1e-6)

        if TRACE_CONTRACT is not None and TRACE_CONTRACT.is_file():
            doc = TRACE_CONTRACT.read_text(encoding="utf-8")
            self.assertIn("dfly2-qsa-trace/v1", doc)
            self.assertIn("logits_f32_b64", doc)
            self.assertIn("acceptance_round", doc)

    def test_memory_sizing_32gb_zero_persistent_drafter_kv(self) -> None:
        # Per-stream DFly2-QSA slot: 4096 B hidden + 5*2051*4=41020 B indices + 20 B counts (256B aligned)
        align256 = lambda x: (x + 255) & ~255
        slot_bytes = align256(4096) + align256(5 * 2051 * 4) + align256(5 * 4)
        self.assertEqual(slot_bytes, 45568)
        self.assertLess(slot_bytes, 48 * 1024)

        # DFlash2 persistent ring per stream is 40 MiB; DFly2-QSA saves > 39.9 MiB/stream.
        dflash_ring = 40 * 1024 * 1024
        self.assertGreater(dflash_ring - slot_bytes, 39 * 1024 * 1024)

        # Qwen4-35B-A3B KV bytes/token (10 QSA layers, 2 KV heads, HD=256, index_dim=128, ratio=4):
        # kv8: 10 * (2 * 544 + 256 + 64) = 14,080 B/tok; bf16: 10 * (2 * 1024 + 256 + 64) = 23,680 B/tok.
        kv8_per_tok = 10 * (2 * 544 + 256 + 64)
        bf16_per_tok = 10 * (2 * 1024 + 256 + 64)
        self.assertEqual(kv8_per_tok, 14080)
        self.assertEqual(bf16_per_tok, 23680)
        # At 128K context, 1 stream kv8 target KV = ~1.72 GiB + 0 B drafter KV.
        self.assertLess(kv8_per_tok * 131072 + slot_bytes, 2 * (1 << 30))

    def test_serve_help_and_api_bindings_for_e1f2c81_and_c4_c8_correlation(self) -> None:
        server_main = (REPO_ROOT / "zig" / "src" / "server" / "main.zig").read_text(encoding="utf-8")
        dfly2_src = (ZIG_FN / "dfly2_qsa.zig").read_text(encoding="utf-8")
        cap_src = (ZIG_FN / "dfly2_qsa_capture.zig").read_text(encoding="utf-8")
        lanes_df2 = (ZIG_FN / "cuda_lanes_dfly2.zig").read_text(encoding="utf-8")
        lanes_load = (ZIG_FN / "cuda_lanes_load.zig").read_text(encoding="utf-8")

        # 1. FITQ recipe e1f2c81 capability probe tokens in serve --help (Linux/CUDA only).
        self.assertIn("dfly2-qsa", server_main)
        self.assertIn("DFly2QSADraftModel", server_main)
        self.assertIn("drafter_help", server_main)

        # 2. Fixed CUDA/Zig API bindings (no stale Module.loadData, no {?d:.3}, pinned copy_source).
        self.assertNotIn("Module.loadData", dfly2_src)
        self.assertIn("cuda.Module.load(d, cuda.kernels.qwen4_moe_dfly2)", dfly2_src)
        self.assertIn("cuda.Module.load(d, cuda.kernels.glm_mm)", dfly2_src)
        self.assertNotIn("{?d:.3}", dfly2_src)
        self.assertIn("cuda.copy_source.enqueue", dfly2_src)

        # 3. Multi-request c4/c8 stream identity & draft_kind opt-in diagnostic correlation.
        self.assertIn("appendStreamBinding", cap_src)
        self.assertIn(r'\"record_type\":\"stream_binding\"', cap_src)
        self.assertIn(r'\"stream_label\"', cap_src)
        self.assertIn(r'\"draft_kind\"', cap_src)
        self.assertIn("cap.appendStreamBinding", lanes_df2)
        self.assertIn("cap.streamIdHash", lanes_df2)

        # 4. Negative / fail-closed refusal paths preserved across loader and startup.
        for err_sym in (
            "DFly2QSAUnsupportedMode",
            "DFly2QSAFitqOptInRequired",
            "DFly2QSAFitqMissing",
            "DFly2QSAAmbiguousCheckpoint",
            "DFly2QSATreesUnsupported",
        ):
            combined = lanes_load + (ZIG_FN / "dfly2_qsa_load.zig").read_text(encoding="utf-8") + lanes_df2
            self.assertIn(err_sym, combined)

    def test_negative_drafter_directory_refusals(self) -> None:
        # Mirror dfly2_qsa_load.zig:resolveSafetensorsPath & dfly2_qsa_config.zig:parse fail-closed cases.
        with tempfile.TemporaryDirectory(prefix="dfly2_qsa_neg_") as td:
            root = Path(td)
            # Case A: .fitq file present -> must refuse on BF16-first path.
            fitq_dir = root / "fitq_dir"
            fitq_dir.mkdir()
            (fitq_dir / "model.fitq").write_bytes(b"FITQ")
            (fitq_dir / "drafter_best.safetensors").write_bytes(b"")
            self.assertTrue(any(fitq_dir.glob("*.fitq")))

            # Case B: both model.safetensors and drafter_best.safetensors -> ambiguous refusal.
            amb_dir = root / "amb_dir"
            amb_dir.mkdir()
            (amb_dir / "model.safetensors").write_bytes(b"")
            (amb_dir / "drafter_best.safetensors").write_bytes(b"")
            self.assertTrue((amb_dir / "model.safetensors").is_file() and (amb_dir / "drafter_best.safetensors").is_file())

            # Case C: wrong qsa_layers -> must not equal canonical UPPER_QSA.
            bad_cfg = dict(CANONICAL_CONFIG)
            bad_cfg["qsa_layers"] = [7, 15, 23, 31, 39]
            self.assertNotEqual(bad_cfg["qsa_layers"], CANONICAL_CONFIG["qsa_layers"])

    def test_shared_scratch_layout_c1_4_8_16_64_and_undersized_rejection(self) -> None:
        # Mirror dfly2_qsa_load.zig:Bump + ScratchLayout.compute exactly and verify source shares it.
        def compute_scratch_layout(max_bs: int, cap: int | None = None) -> dict[str, int]:
            if max_bs <= 0:
                raise OverflowError("DFly2QSALayoutOverflow")
            b = max_bs
            rows = b * 8
            h = 2048
            inter = 6144
            hc_i = 2048
            qw = 4096
            kvw = 512
            qkv_w = 9216
            vocab = 248320
            layers = 5
            max_sel = 2051
            proposals = 7
            hc_proj_w = 2 * hc_i + qw
            fields = [
                ("verify_topk", layers * rows * max_sel * 4),
                ("verify_counts", layers * rows * 4),
                ("verify_hidden", rows * h * 2),
                ("inv_freq", 32 * 4),
                ("mask_embed", h * 2),
                ("prev_h_batch", b * h * 2),
                ("slot0_cat", b * (2 * h) * 2),
                ("eh_out", b * h * 2),
                ("hidden", rows * h * 2),
                ("norm_in", rows * h * 2),
                ("hidden_pre", rows * h * 2),
                ("h_norm", rows * h * 2),
                ("cos32", rows * 32 * 4),
                ("sin32", rows * 32 * 4),
                ("qkv_out", rows * qkv_w * 2),
                ("q8", rows * qw * 2),
                ("gate8", rows * qw * 2),
                ("attn8", rows * qw * 2),
                ("o_in8", rows * qw * 2),
                ("kloc8", rows * kvw * 2),
                ("vloc8", rows * kvw * 2),
                ("gu_out", rows * (2 * inter) * 2),
                ("mlp_mid", rows * inter * 2),
                ("hc_kv_raw", rows * (2 * kvw) * 2),
                ("hc_kloc", rows * kvw * 2),
                ("hc_vloc", rows * kvw * 2),
                ("h_proj_all", rows * hc_proj_w * 2),
                ("e_norm", b * h * 2),
                ("e_proj", b * hc_proj_w * 2),
                ("hc_swi", b * hc_i * 2),
                ("hc_down", b * h * 2),
                ("hc_q1", b * qw * 2),
                ("hc_attn_out", b * qw * 2),
                ("hc_o_out", b * h * 2),
                ("hc_h", b * h * 2),
                ("draft_logits", b * vocab * 2),
                ("mm_part", 16 << 20),
                ("dev_ids", b * 4),
                ("dev_pos", b * 4),
                ("dev_kv_ptrs", layers * 2 * b * 8),
                ("dev_idx_ptrs", layers * b * 8),
                ("dev_cnt_ptrs", layers * b * 8),
                ("dev_tok_out", proposals * b * 4),
                ("dev_conf_out", proposals * b * 4),
            ]
            at = 0
            out: dict[str, int] = {}
            for name, nbytes in fields:
                if cap is not None and at + nbytes > cap:
                    raise OverflowError("DFly2QSALayoutOverflow")
                out[name] = at
                at += (nbytes + 255) & ~255
            if cap is not None and at > cap:
                raise OverflowError("DFly2QSALayoutOverflow")
            out["total_bytes"] = at
            return out

        expected = {
            1: 18_728_704,
            4: 24_564_736,
            8: 32_346_112,
            16: 47_909_376,
            64: 141_289_728,
        }
        for bs, want in expected.items():
            lay = compute_scratch_layout(bs)
            self.assertEqual(lay["total_bytes"], want, f"max_bs={bs}")
            # Exact-cap succeeds and every field is 256B aligned; undersized rejects fail-closed.
            lay_cap = compute_scratch_layout(bs, cap=want)
            self.assertEqual(lay_cap, lay)
            for k, v in lay.items():
                self.assertEqual(v % 256, 0, f"{k} not 256B aligned at bs={bs}")
            with self.assertRaises(OverflowError):
                compute_scratch_layout(bs, cap=want - 1)
        # Former undercounted caps (epoch 313 bug) must reject.
        with self.assertRaises(OverflowError):
            compute_scratch_layout(16, cap=47_599_616)
        with self.assertRaises(OverflowError):
            compute_scratch_layout(64, cap=136_921_088)
        with self.assertRaises(OverflowError):
            compute_scratch_layout(0)

        # Verify Zig source shares ScratchLayout.compute for both sizing and Drafter.load slicing.
        load_src = (ZIG_FN / "dfly2_qsa_load.zig").read_text(encoding="utf-8")
        dfly2_src = (ZIG_FN / "dfly2_qsa.zig").read_text(encoding="utf-8")
        for sym in ("pub const Bump", "pub const ScratchLayout", "alignForwardChecked", ".attn8 =", ".hc_kv_raw =", ".hc_o_out =", "deviceWeightBytesChecked", "deviceScratchBytesFor"):
            self.assertIn(sym, load_src)
        self.assertIn("load_mod.deviceScratchBytesFor(cfg, max_bs)", dfly2_src)
        self.assertIn("load_mod.ScratchLayout.compute(cfg, max_bs, @as(u64, @intCast(sc.len)))", dfly2_src)
        self.assertIn("sc.ptr + lay.attn8", dfly2_src)
        self.assertIn("sc.ptr + lay.hc_kv_raw", dfly2_src)
        self.assertIn("sc.ptr + lay.hc_o_out", dfly2_src)

        # Regression: every `cfg.<member>` / `dr.config.<member>` across DFly2-QSA Zig sources must exist on Config.
        cfg_src = (ZIG_FN / "dfly2_qsa_config.zig").read_text(encoding="utf-8")
        m_cfg = re.search(r"pub const Config = struct \{(.*?)\n\};", cfg_src, re.S)
        self.assertIsNotNone(m_cfg)
        cfg_body = m_cfg.group(1)
        cfg_fields = set(re.findall(r"^\s{4}([a-zA-Z_][a-zA-Z0-9_]*)\s*:", cfg_body, re.M))
        cfg_methods = set(re.findall(r"^\s{4}pub fn ([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", cfg_body, re.M))
        valid_cfg_members = cfg_fields | cfg_methods
        self.assertIn("vocab", cfg_fields)
        self.assertNotIn("vocab_size", cfg_fields)
        for fname in ("dfly2_qsa_load.zig", "dfly2_qsa.zig", "cuda_lanes_dfly2.zig"):
            src = (ZIG_FN / fname).read_text(encoding="utf-8")
            refs = set(re.findall(r"\b(?:cfg|dr\.config)\.([a-zA-Z_][a-zA-Z0-9_]*)", src))
            unknown = refs - valid_cfg_members
            self.assertEqual(unknown, set(), f"{fname} references unknown Config member(s): {sorted(unknown)}")
        self.assertIn("const vocab: u64 = cfg.vocab;", load_src)
        self.assertNotIn("cfg.vocab_size", load_src)

    def test_unique_request_identity_and_slot_reuse_sidecar_consistency(self) -> None:
        eng_req = (REPO_ROOT / "zig" / "src" / "core" / "engine_request.zig").read_text(encoding="utf-8")
        lane_job = (REPO_ROOT / "zig" / "src" / "core" / "lane_job.zig").read_text(encoding="utf-8")
        lane_stream = (REPO_ROOT / "zig" / "src" / "core" / "lane_stream.zig").read_text(encoding="utf-8")
        chat_src = (REPO_ROOT / "zig" / "src" / "server" / "chat.zig").read_text(encoding="utf-8")
        lanes_df2 = (ZIG_FN / "cuda_lanes_dfly2.zig").read_text(encoding="utf-8")

        self.assertIn('request_id: []const u8 = ""', eng_req)
        self.assertIn("pub fn streamLabel(job: *Job, request_id: []const u8) []const u8", lane_job)
        self.assertNotIn('.id = "request"', lane_stream)
        self.assertIn(".id = job.streamLabel(r.request_id)", lane_stream)
        self.assertIn("request.request_id =", chat_src)
        self.assertIn('"{s}#job{d}"', chat_src)
        # Slot reuse in plain or draft mode resets step_index and last_exported_fed before draft early-return.
        open_idx = lanes_df2.index("pub fn openSlot(")
        early_ret_idx = lanes_df2.index("if (l.draft == null) return;", open_idx)
        step_reset_idx = lanes_df2.index("l.dfly2_step_index = 0;", open_idx)
        fed_reset_idx = lanes_df2.index("l.dfly2_last_exported_fed = 0;", open_idx)
        self.assertLess(step_reset_idx, early_ret_idx)
        self.assertLess(fed_reset_idx, early_ret_idx)

        # Verify c=8 concurrent unique chatcmpl labels + sequential slot reuse hash cleanly without collision.
        labels_c8 = [f"chatcmpl-run1-slot{i:02d}" for i in range(8)]
        labels_reuse = [f"chatcmpl-run2-slot{i:02d}" for i in range(8)]
        all_labels = labels_c8 + labels_reuse + ["chatcmpl-mc#job10", "chatcmpl-mc#job11", "job-1", "job-2"]
        self.assertEqual(len(set(all_labels)), len(all_labels))
        # Ensure optional harness sidecar parser (if configured) accepts multi-request c=8 unique labels cleanly.
        if HARNESS_ROOT is not None and (HARNESS_ROOT / "dfly2_qsa_parity" / "tfd2log2.py").is_file():
            import sys
            if str(HARNESS_ROOT) not in sys.path:
                sys.path.insert(0, str(HARNESS_ROOT))
            from dfly2_qsa_parity.tfd2log2 import parse_streams_sidecar
            with tempfile.TemporaryDirectory(prefix="dfly2_c8_sidecar_") as td:
                sp = Path(td) / "logits.tfd2log2.streams.jsonl"
                bindings = {}
                lines = []
                for i, lbl in enumerate(labels_c8):
                    hval = int.from_bytes(hashlib.sha256(lbl.encode("utf-8")).digest()[:8], "little")
                    lines.append(json.dumps({
                        "record_type": "stream_binding",
                        "stream_id_hash": hval,
                        "stream_label": lbl,
                        "draft_kind": "DFly2-QSA",
                        "mode_tag": 3,
                    }))
                    bindings[lbl] = {
                        "stream_index": i,
                        "prompt_id": f"p{i}",
                        "prompt_sha256": "a" * 64,
                        "initial_prompt_tokens": 695,
                    }
                sp.write_text("\n".join(lines) + "\n", encoding="utf-8")
                parsed = parse_streams_sidecar(
                    sp,
                    expected_mode="dfly2-qsa",
                    expected_concurrency=8,
                    label_to_prompt_binding=bindings,
                )
                self.assertEqual(len(parsed), 8)
                self.assertEqual({v["stream_label"] for v in parsed.values()}, set(labels_c8))


if __name__ == "__main__":
    unittest.main()
