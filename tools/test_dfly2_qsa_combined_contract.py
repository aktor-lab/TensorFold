#!/usr/bin/env python3
"""Offline CPU-only combined contract test for TensorFold DFly2-QSA (BF16 + FITQ t6 + control/split-K + stage prof).

Verifies:
1. Pinned BF16 drafter checkpoint byte size & SHA-256 read-only.
2. Compatibility with the FITQ drafter converter (optional via `TF_DFLY2_CONVERTER_REPO`),
   including folder-without-config.json outputs, direct `.fitq` file outputs, embedded `meta.drafter.source.config`,
   and fail-closed refusal of unsupported codes (`t5`) or missing config.
3. Combined same-binary source invariants (BF16 defaults, stage timers off by default, control vs split-K,
   strict opt-in/no-fallback, `DFly2QSADispatchMismatch`, `sc.fill8(0, null)`, `cuda_solo_fit`).
4. Execution-proving `engine.log` parser (`verify_dispatch_log`) positive & negative cases across all 4
   (BF16 vs FITQ t6) x (control_serial vs split_k) modes.
5. Stage profiler `run_header` dispatch consistency & Zig 0.17 static hygiene checks.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path(__file__).resolve().parent
ZIG_FN = REPO_ROOT / "zig" / "src" / "families" / "flashnext"
CONVERTER_REPO = Path(os.environ["TF_DFLY2_CONVERTER_REPO"]) if os.environ.get("TF_DFLY2_CONVERTER_REPO") else None
PINNED_CKPT = Path(os.environ["TF_DFLY2_BF16_CKPT"]) if os.environ.get("TF_DFLY2_BF16_CKPT") else None
PINNED_CKPT_BYTES = 763_446_802
PINNED_CKPT_SHA256 = "a8f29cccc60aca794bcf5d8621ca3df3c54459aee6c7a8c9e52cde6c512d686a"
KIT_DIR = Path(os.environ["TF_DFLY2_COMPAT_KIT_DIR"]) if os.environ.get("TF_DFLY2_COMPAT_KIT_DIR") else None

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import test_dfly2_qsa_fitq_contract as fitq_c  # noqa: E402
import tf_dfly2_stage_prof_parser as prof_p  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_dfly2_qsa_fitq_meta(meta: dict) -> bool:
    d = meta.get("drafter")
    if not isinstance(d, dict):
        return False
    if d.get("schema") == "dfly2_qsa":
        return True
    src = d.get("source")
    cfg = src.get("config") if isinstance(src, dict) else None
    if not isinstance(cfg, dict):
        return False
    if "dfly2_qsa_config" in cfg or cfg.get("model_type") == "dfly2_qsa":
        return True
    arch = cfg.get("architectures")
    return isinstance(arch, list) and len(arch) == 1 and arch[0] == "DFly2QSADraftModel"


def _embedded_config(meta: dict) -> dict | None:
    d = meta.get("drafter")
    src = d.get("source") if isinstance(d, dict) else None
    cfg = src.get("config") if isinstance(src, dict) else None
    if isinstance(cfg, dict) and len(cfg) > 0:
        return cfg
    return None


class TestDFly2QSACombinedContract(unittest.TestCase):
    def test_pinned_bf16_input_checkpoint_intact(self) -> None:
        if PINNED_CKPT is None or not PINNED_CKPT.is_file():
            self.skipTest("set TF_DFLY2_BF16_CKPT to verify a local BF16 drafter checkpoint")
        self.assertEqual(PINNED_CKPT.stat().st_size, PINNED_CKPT_BYTES)
        self.assertEqual(_sha256_file(PINNED_CKPT), PINNED_CKPT_SHA256)

    def test_converter_and_loader_compat_kit_header_detection(self) -> None:
        if KIT_DIR is None or not KIT_DIR.is_dir():
            self.skipTest("set TF_DFLY2_COMPAT_KIT_DIR to run external loader compat kit checks")

        # Target FITQ must NOT classify as DFly2-QSA and has no embedded drafter config.
        tgt_f = fitq_c.FitqFile(KIT_DIR / "target" / "qwen4_target_tier1.fitq")
        self.assertFalse(_is_dfly2_qsa_fitq_meta(tgt_f.meta))
        self.assertIsNone(_embedded_config(tgt_f.meta))

        # Every converter fixture has NO sibling config.json on disk, yet carries
        # meta.drafter.schema == "dfly2_qsa" and full meta.drafter.source.config.
        for rel in ("fixtures/plain8", "fixtures/t6", "fixtures/t4", "fixtures/t6_rot16"):
            fdir = KIT_DIR / rel
            self.assertFalse((fdir / "config.json").exists(), f"unexpected config.json in {fdir}")
            ff = fitq_c.FitqFile(fdir / "drafter.fitq")
            self.assertTrue(_is_dfly2_qsa_fitq_meta(ff.meta))
            emb = _embedded_config(ff.meta)
            self.assertIsNotNone(emb)
            self.assertEqual(emb["architectures"], ["DFly2QSADraftModel"])
            self.assertEqual(emb["model_type"], "dfly2_qsa")

    def test_live_cpu_tiny_conversion_with_converter(self) -> None:
        """Run the FITQ drafter converter on CPU in a temp dir for t6 (folder + direct file), t5 refusal, and no-config."""
        if CONVERTER_REPO is None or not CONVERTER_REPO.is_dir():
            self.skipTest("set TF_DFLY2_CONVERTER_REPO to run live CPU tiny conversion test")
        py = os.environ.get("TF_DFLY2_TORCH_PYTHON") or sys.executable
        try:
            subprocess.check_call(
                [py, "-c", "import torch, safetensors"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError:
            self.skipTest("no CPU torch/safetensors Python available")

        with tempfile.TemporaryDirectory(prefix="dfly2_conv_compat_") as td:
            script = r"""
import json, sys
from pathlib import Path
import torch
from safetensors.torch import save_file
sys.path.insert(0, sys.argv[1])
from fitq.convert import drafter as d
from fitq.format import container as hx
from fitq.format.records import ExactTensor

td = Path(sys.argv[2])
tgt = td / "target.fitq"
hx.write(
    tgt,
    [ExactTensor(name="lm_head.weight", tensor=torch.ones(16, 16, dtype=torch.bfloat16), role="head")],
    {
        "snapshot": "1.0",
        "partial": None,
        "names": {
            "layers": "model.language_model.layers.",
            "experts": "mlp.experts",
            "embedding": "model.language_model.embed_tokens.weight",
            "head": "lm_head.weight",
        },
        "model": {"model_type": "qwen4_moe", "config_sha256": "1" * 64},
    },
    spool_dir=td,
)
g = torch.Generator().manual_seed(42)
def w(sh):
    return (torch.randn(sh, generator=g, dtype=torch.float32) * 0.05 + 0.02).to(torch.bfloat16)

H, I, L, HQ, HKV, D, HC = 16, 16, 1, 2, 1, 16, 16
QW, QPW, KVW = HQ * D, 2 * HQ * D, HKV * D
cfg = {
    "architectures": ["DFly2QSADraftModel"],
    "model_type": "dfly2_qsa",
    "hidden_size": H,
    "intermediate_size": I,
    "num_hidden_layers": L,
    "num_attention_heads": HQ,
    "num_key_value_heads": HKV,
    "head_dim": D,
    "vocab_size": 248320,
    "block_size": 8,
    "mask_token_id": 248077,
    "qsa_layers": [39],
    "rms_norm_eps": 1e-6,
    "partial_rotary_factor": 0.25,
    "rope_theta": 10000000.0,
    "mrope_interleaved": True,
    "mrope_section": [11, 11, 10],
    "causal_draft_attention": False,
    "use_output_gate": True,
    "enable_mtp_fusion": True,
    "enable_hidden_correction": True,
    "hidden_correction_intermediate_size": HC,
    "enable_attentive_correction": True,
    "enable_confidence_head": True,
}
tensors = {
    "norm.weight": w((H,)),
    "mtp_fusion.enorm.weight": w((H,)),
    "mtp_fusion.hnorm.weight": w((H,)),
    "mtp_fusion.gate": w((H,)),
    "mtp_fusion.eh_proj.weight": w((H, 2 * H)),
    "hidden_correction.hidden_norm.weight": w((H,)),
    "hidden_correction.embed_norm.weight": w((H,)),
    "hidden_correction.gate_proj.weight": w((HC, 2 * H)),
    "hidden_correction.up_proj.weight": w((HC, 2 * H)),
    "hidden_correction.down_proj.weight": w((H, HC)),
    "hidden_correction.attention.q_norm.weight": w((D,)),
    "hidden_correction.attention.k_norm.weight": w((D,)),
    "hidden_correction.attention.q_in.weight": w((QW, 2 * H)),
    "hidden_correction.attention.k_in.weight": w((KVW, H)),
    "hidden_correction.attention.v_in.weight": w((KVW, H)),
    "hidden_correction.attention.o_proj.weight": w((H, QW)),
    "confidence_head.proj.weight": w((1, H)),
    "confidence_head.proj.bias": w((1,)),
    "layers.0.input_layernorm.weight": w((H,)),
    "layers.0.post_attention_layernorm.weight": w((H,)),
    "layers.0.self_attn.q_norm.weight": w((D,)),
    "layers.0.self_attn.k_norm.weight": w((D,)),
    "layers.0.self_attn.q_proj.weight": w((QPW, H)),
    "layers.0.self_attn.k_proj.weight": w((KVW, H)),
    "layers.0.self_attn.v_proj.weight": w((KVW, H)),
    "layers.0.self_attn.o_proj.weight": w((H, QW)),
    "layers.0.mlp.gate_proj.weight": w((I, H)),
    "layers.0.mlp.up_proj.weight": w((I, H)),
    "layers.0.mlp.down_proj.weight": w((H, I)),
}
src = td / "src"
src.mkdir()
(src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
save_file(tensors, str(src / "drafter_best.safetensors"))

# 1. Folder output (--out td/out_t6_dir) -> produces drafter.fitq + .sha256, NO config.json
assert d.main(["--model", str(src), "--target", str(tgt), "--out", str(td / "out_t6_dir"), "--linear", "t6", "--effort", "keep1", "--device", "cpu"]) == 0
# 2. Direct file output (--out td/direct_t6.fitq)
assert d.main(["--model", str(src), "--target", str(tgt), "--out", str(td / "direct_t6.fitq"), "--linear", "t6", "--effort", "keep1", "--device", "cpu"]) == 0
# 3. Unsupported code t5 (must be refused by TensorFold loader)
assert d.main(["--model", str(src), "--target", str(tgt), "--out", str(td / "unsupported_t5.fitq"), "--linear", "t5", "--effort", "keep1", "--device", "cpu"]) == 0
# 4. Standalone safetensors without config.json (embedded config is empty -> TensorFold refuses unless config.json provided)
lone = td / "lone.safetensors"
save_file(tensors, str(lone))
assert d.main(["--model", str(lone), "--target", str(tgt), "--out", str(td / "nocfg_t6.fitq"), "--linear", "t6", "--effort", "keep1", "--device", "cpu"]) == 0
"""
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = "4"
            env["OPENBLAS_NUM_THREADS"] = "4"
            env["MKL_NUM_THREADS"] = "4"
            subprocess.check_call([py, "-c", script, str(CONVERTER_REPO), td], env=env)

            td_p = Path(td)
            tgt_ident = fitq_c.FitqFile(td_p / "target.fitq").target_identity()
            tiny_geom = dict(hidden=16, intermediate=16, layers=1, heads=2, kv_heads=1, head_dim=16, hc_intermediate=16)

            # 1. Folder output: no config.json on disk, drafter.fitq + .sha256 present, validates cleanly
            out_dir = td_p / "out_t6_dir"
            self.assertFalse((out_dir / "config.json").exists())
            self.assertTrue((out_dir / "drafter.fitq").is_file())
            self.assertTrue((out_dir / "drafter.fitq.sha256").is_file())
            f_dir = fitq_c.FitqFile(out_dir / "drafter.fitq")
            self.assertTrue(_is_dfly2_qsa_fitq_meta(f_dir.meta))
            self.assertIsNotNone(_embedded_config(f_dir.meta))
            s_dir = fitq_c.validate_dfly2_fitq(f_dir, tiny_geom, tgt_ident)
            self.assertEqual(s_dir["linear_code"], "t6")
            self.assertTrue(s_dir["hc_requires_concat"])

            # 2. Direct file output validates identically
            f_direct = fitq_c.FitqFile(td_p / "direct_t6.fitq")
            self.assertEqual(fitq_c.validate_dfly2_fitq(f_direct, tiny_geom, tgt_ident), s_dir)

            # 3. Unsupported t5 pack is refused fail-closed (no fallback)
            f_t5 = fitq_c.FitqFile(td_p / "unsupported_t5.fitq")
            with self.assertRaisesRegex(ValueError, "DFly2QSAFitqCode"):
                fitq_c.validate_dfly2_fitq(f_t5, tiny_geom, tgt_ident)

            # 4. Standalone safetensors conversion has empty embedded config (loader refuses without config.json)
            f_nocfg = fitq_c.FitqFile(td_p / "nocfg_t6.fitq")
            self.assertTrue(_is_dfly2_qsa_fitq_meta(f_nocfg.meta))
            self.assertIsNone(_embedded_config(f_nocfg.meta))

    def test_combined_zig_sources_wiring_defaults_and_zig017_hygiene(self) -> None:
        cfg_src = (ZIG_FN / "dfly2_qsa_config.zig").read_text(encoding="utf-8")
        read_src = (ZIG_FN / "dfly2_qsa_fitq_read.zig").read_text(encoding="utf-8")
        fitq_src = (ZIG_FN / "dfly2_qsa_fitq.zig").read_text(encoding="utf-8")
        load_src = (ZIG_FN / "dfly2_qsa_load.zig").read_text(encoding="utf-8")
        drv_src = (ZIG_FN / "dfly2_qsa.zig").read_text(encoding="utf-8")
        prof_src = (ZIG_FN / "dfly2_stage_prof.zig").read_text(encoding="utf-8")
        lanes_load = (ZIG_FN / "cuda_lanes_load.zig").read_text(encoding="utf-8")
        lanes_dfly2 = (ZIG_FN / "cuda_lanes_dfly2.zig").read_text(encoding="utf-8")
        solo_fit = (ZIG_FN / "cuda_solo_fit.zig").read_text(encoding="utf-8")

        # 1. Converter embedded-config & direct-path compatibility wired cleanly.
        self.assertIn("pub fn isDfly2QsaFitqMeta(", read_src)
        self.assertIn("pub fn embeddedConfigSlice(", read_src)
        self.assertIn("pub fn validateFile(", read_src)
        self.assertIn("pub fn validateFileWithWhy(", read_src)
        self.assertIn("return validateFileWithWhy(gpa, f, geom, target, null);", read_src)
        self.assertIn('std.log.err("dfly2-qsa fitq: " ++ fmt, args);', read_src)
        self.assertNotIn("t.log_level", read_src)
        self.assertIn(".why = &why", read_src)
        self.assertIn("error.TensorHashMismatch", read_src)
        self.assertIn("error.BadLayout", read_src)
        self.assertIn("error.SignatureMismatch", read_src)
        self.assertIn("pub fn loadConfigForCheckpoint(", cfg_src)
        self.assertIn("fitq_read.isDfly2QsaFitqMeta(", cfg_src)
        self.assertIn("cfg_mod.loadConfigForCheckpoint(", drv_src)
        self.assertIn("error.NotDir =>", load_src)

        # 2. Defaults preserved: BF16 default, FITQ opt-in off, split-K off, stage timers off.
        self.assertIn('std.c.getenv("TF_DFLY2_FITQ") orelse return false', cfg_src)
        self.assertIn('std.c.getenv("TF_DFLY2_GQA_SPLIT") orelse return false', cfg_src)
        self.assertIn('std.c.getenv("TF_DFLY2_STAGE_PROF_PATH") orelse return null', prof_src)

        # 3. Same-binary BF16 vs FITQ x control vs split-K + zeroed scratch for HC concat + solo fit budget.
        self.assertIn("try sc.fill8(0, null);", drv_src)
        self.assertIn("pub const SPLIT_TOTAL_BYTES", drv_src)
        self.assertIn("SPLIT_TOTAL_BYTES", solo_fit)
        self.assertIn("deviceBytesUpperBound", solo_fit)
        self.assertIn("fitq_mod.planKit(", drv_src)

        # 4. Strict runtime dispatch proof counters & fail-closed mismatch guards + execution logs.
        self.assertGreaterEqual(drv_src.count("error.DFly2QSADispatchMismatch"), 5)
        for token in (
            "resolved_file=",
            "fitq_weights_sha256=",
            "weight_path=fitq",
            "weight_path=bf16",
            "linear_dispatch=cuda_fitq_dense_kit",
            "linear_dispatch=glm_mm_bf16",
            "first draft batch executed",
            "shutdown dispatch summary",
            "bf16_linear_calls=",
            "fitq_linear_calls=",
            "gqa_control_calls=",
            "gqa_split_calls=",
        ):
            self.assertIn(token, drv_src, f"missing dispatch proof token {token!r} in dfly2_qsa.zig")
        self.assertIn("weight_path={s} linear_code={s} gqa_kernel_path={s}", lanes_dfly2)

        # 5. Stage profiler header propagates weight_path / linear_code / linear_dispatch.
        for token in (r'\"weight_path\":\"{s}\"', r'\"linear_code\":\"{s}\"', r'\"linear_dispatch\":\"{s}\"'):
            self.assertIn(token, prof_src)
        self.assertIn("dr.weightPathName()", lanes_load)
        self.assertIn("dr.linearCodeName()", lanes_load)
        self.assertIn("dr.linearDispatchName()", lanes_load)

        # 6. Zig 0.17 static hygiene & zero conflict markers across modified Zig sources.
        self.assertNotIn('@import("cuda")', read_src)
        for name in (
            "dfly2_qsa_fitq_read.zig",
            "dfly2_qsa_fitq.zig",
            "dfly2_qsa_config.zig",
            "dfly2_qsa_load.zig",
            "dfly2_qsa.zig",
            "dfly2_stage_prof.zig",
            "cuda_lanes.zig",
            "cuda_lanes_load.zig",
            "cuda_lanes_dfly2.zig",
            "cuda_solo_fit.zig",
        ):
            txt = (ZIG_FN / name).read_text(encoding="utf-8")
            self.assertNotIn("<<<<<<<", txt, f"conflict marker in {name}")
            self.assertNotIn(">>>>>>>", txt, f"conflict marker in {name}")
            self.assertIsNone(
                re.search(r'@typeInfo\([^)]*\)\.\@"enum"\.fields\b', txt),
                f"Zig 0.16 .fields found in {name}",
            )

    def test_verify_dispatch_log_all_four_modes_and_negative_refusals(self) -> None:
        sha = "9" * 64
        cases = [
            ("bf16", "bf16", "glm_mm_bf16", "control_serial", "false", 44, 0, 12, 0, None),
            ("bf16", "bf16", "glm_mm_bf16", "split_k", "true", 44, 0, 0, 12, None),
            ("fitq", "t6", "cuda_fitq_dense_kit", "control_serial", "false", 0, 43, 12, 0, sha),
            ("fitq", "t6", "cuda_fitq_dense_kit", "split_k", "true", 0, 43, 0, 12, sha),
        ]
        for wp, lc, ld, gqa, gs, b1, f1, c1, s1, exp_sha in cases:
            if wp == "fitq":
                load_ln = (
                    f"info: dfly2-qsa: loaded FITQ ({lc}) drafter from /tmp/fitq-6bpw "
                    f"(resolved_file=/tmp/fitq-6bpw/drafter.fitq, fitq_weights_sha256={sha}, "
                    f"weight_path=fitq, linear_code={lc}, linear_dispatch={ld}, layers=23/27/31/35/39, "
                    f"B8, kv8=true, gqa_split={gs}, gqa_kernel_path={gqa}, stage_prof_on=false, "
                    f"clip_on=false, clip=0.000, hc_concat=true, hc_max_rot_in=4096, "
                    f"fitq_linear_tensors=43, fitq_exact_tensors=30, fitq_sign_vectors=43, "
                    f"packed_mib=273.36, dev_weights_mib=285.00, dev_exact_mib=0.14, dense_kit_mib=20.00, "
                    f"scratch_mib=118.43, borrowed_target_fk=true, persistent_drafter_kv=0B)"
                )
            else:
                load_ln = (
                    f"info: dfly2-qsa: loaded BF16 drafter from /tmp/bf16 "
                    f"(resolved_file=/tmp/bf16/drafter_best.safetensors, weight_path=bf16, linear_code=bf16, "
                    f"linear_dispatch={ld}, layers=23/27/31/35/39, B8, kv8=true, gqa_split={gs}, "
                    f"gqa_kernel_path={gqa}, stage_prof_on=false, clip_on=false, clip=0.000, persistent_drafter_kv=0B)"
                )
            first_ln = (
                f"info: dfly2-qsa: first draft batch executed (weight_path={wp}, linear_code={lc}, "
                f"linear_dispatch={ld}, gqa_kernel_path={gqa}, kv8=true, bf16_linear_calls={b1}, "
                f"fitq_linear_calls={f1}, gqa_control_calls={c1}, gqa_split_calls={s1})"
            )
            batches = 17
            shut_ln = (
                f"info: dfly2-qsa: shutdown dispatch summary (weight_path={wp}, linear_code={lc}, "
                f"linear_dispatch={ld}, gqa_kernel_path={gqa}, kv8=true, draft_batches={batches}, "
                f"bf16_linear_calls={b1 * batches}, fitq_linear_calls={f1 * batches}, "
                f"gqa_control_calls={c1 * batches}, gqa_split_calls={s1 * batches}, "
                f"rounds={batches}, proposed={batches * 7}, accepted=50)"
            )
            res = prof_p.verify_dispatch_log(
                "\n".join([load_ln, first_ln, shut_ln]),
                expected_weight_path=wp,
                expected_linear_code=lc,
                expected_gqa_kernel_path=gqa,
                expected_fitq_sha256=exp_sha,
            )
            self.assertEqual(res["shutdown"]["batches"], batches)

        # Negative 1: FITQ run with BF16 fallback call (bf16_linear_calls=1) must fail closed.
        bad_fallback = "\n".join([
            f"info: dfly2-qsa: loaded FITQ (t6) drafter from /tmp/f (resolved_file=/tmp/f/drafter.fitq, fitq_weights_sha256={sha}, weight_path=fitq, linear_code=t6, linear_dispatch=cuda_fitq_dense_kit, gqa_split=true, gqa_kernel_path=split_k, fitq_linear_tensors=43, fitq_exact_tensors=30, persistent_drafter_kv=0B)",
            "info: dfly2-qsa: first draft batch executed (weight_path=fitq, linear_code=t6, linear_dispatch=cuda_fitq_dense_kit, gqa_kernel_path=split_k, kv8=true, bf16_linear_calls=1, fitq_linear_calls=42, gqa_control_calls=0, gqa_split_calls=12)",
            "info: dfly2-qsa: shutdown dispatch summary (weight_path=fitq, linear_code=t6, linear_dispatch=cuda_fitq_dense_kit, gqa_kernel_path=split_k, kv8=true, draft_batches=1, bf16_linear_calls=1, fitq_linear_calls=42, gqa_control_calls=0, gqa_split_calls=12, rounds=1, proposed=7, accepted=4)",
        ])
        with self.assertRaises(prof_p.StageProfError):
            prof_p.verify_dispatch_log(
                bad_fallback,
                expected_weight_path="fitq",
                expected_linear_code="t6",
                expected_gqa_kernel_path="split_k",
                expected_fitq_sha256=sha,
            )

        # Negative 2: split_k run that executed control_serial GQA must fail closed.
        bad_gqa = bad_fallback.replace("bf16_linear_calls=1, fitq_linear_calls=42", "bf16_linear_calls=0, fitq_linear_calls=43").replace(
            "gqa_control_calls=0, gqa_split_calls=12", "gqa_control_calls=12, gqa_split_calls=0"
        )
        with self.assertRaises(prof_p.StageProfError):
            prof_p.verify_dispatch_log(
                bad_gqa,
                expected_weight_path="fitq",
                expected_linear_code="t6",
                expected_gqa_kernel_path="split_k",
                expected_fitq_sha256=sha,
            )

        # Negative 3: load-only log without any executed draft batch must fail closed.
        load_only = bad_fallback.splitlines()[0]
        with self.assertRaises(prof_p.StageProfError):
            prof_p.verify_dispatch_log(
                load_only,
                expected_weight_path="fitq",
                expected_linear_code="t6",
                expected_gqa_kernel_path="split_k",
                expected_fitq_sha256=sha,
            )

        # Negative 4: wrong fitq_weights_sha256 must fail closed.
        good_fitq = bad_fallback.replace("bf16_linear_calls=1, fitq_linear_calls=42", "bf16_linear_calls=0, fitq_linear_calls=43")
        with self.assertRaises(prof_p.StageProfError):
            prof_p.verify_dispatch_log(
                good_fitq,
                expected_weight_path="fitq",
                expected_linear_code="t6",
                expected_gqa_kernel_path="split_k",
                expected_fitq_sha256="0" * 64,
            )

    def test_stage_prof_header_dispatch_consistency(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dfly2_prof_hdr_") as td:
            p = Path(td) / "good_fitq.jsonl"
            p.write_text(
                json.dumps({
                    "record_type": "run_header",
                    "schema": prof_p.SCHEMA_VERSION,
                    "run_id": "test-fitq-split",
                    "draft_kind": "DFly2-QSA",
                    "weight_path": "fitq",
                    "linear_code": "t6",
                    "linear_dispatch": "cuda_fitq_dense_kit",
                    "gqa_kernel_path": "split_k",
                    "kv8": True,
                    "pool_pairs": 4096,
                    "keep_full_lone": False,
                    "deferred_readback": True,
                    "wall_ms": 1,
                }) + "\n",
                encoding="utf-8",
            )
            rep = prof_p.parse_and_validate(p)
            self.assertEqual(rep["header"]["weight_path"], "fitq")
            self.assertEqual(rep["header"]["linear_code"], "t6")
            self.assertEqual(rep["header"]["linear_dispatch"], "cuda_fitq_dense_kit")
            self.assertEqual(rep["header"]["gqa_kernel_path"], "split_k")

            bad = Path(td) / "bad_mismatch.jsonl"
            bad.write_text(
                json.dumps({
                    "record_type": "run_header",
                    "schema": prof_p.SCHEMA_VERSION,
                    "run_id": "test-bad",
                    "draft_kind": "DFly2-QSA",
                    "weight_path": "fitq",
                    "linear_code": "t6",
                    "linear_dispatch": "glm_mm_bf16",
                    "gqa_kernel_path": "split_k",
                    "kv8": True,
                    "pool_pairs": 4096,
                    "keep_full_lone": False,
                    "deferred_readback": True,
                    "wall_ms": 1,
                }) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(prof_p.StageProfError):
                prof_p.parse_and_validate(bad)


if __name__ == "__main__":
    unittest.main()
