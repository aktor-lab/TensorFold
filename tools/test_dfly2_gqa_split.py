#!/usr/bin/env python3
"""Offline CPU numerical equivalence, edge-case, and source-contract tests for opt-in split-K DFly2-QSA GQA."""

from __future__ import annotations

import math
import random
import re
import struct
import unittest
from pathlib import Path
from typing import List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

NQ = 16
NKV = 2
G = NQ // NKV
HD = 256
KV8_GROUP = 32
SCALE = 1.0 / math.sqrt(HD)
SPLIT_MAX_SLOTS = 1024


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16_round(x: float) -> float:
    bits = struct.unpack("<I", struct.pack("<f", f32(x)))[0]
    if (bits & 0x7F800000) == 0x7F800000:
        return struct.unpack("<f", struct.pack("<I", bits & 0xFFFF0000))[0]
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def f16_round(x: float) -> float:
    return float(struct.unpack("<e", struct.pack("<e", x))[0])


def split_count_for(b: int, s_q: int) -> int:
    bs = max(1, b * s_q)
    if bs == 1:
        return 64
    if bs <= 4:
        return 48
    if bs <= 8:
        return 32
    return max(1, min(32, SPLIT_MAX_SLOTS // bs))


def quantize_kv8_row(vec: Sequence[float]) -> Tuple[List[int], List[float]]:
    codes: List[int] = []
    scales: List[float] = []
    for grp in range(HD // KV8_GROUP):
        seg = vec[grp * KV8_GROUP : (grp + 1) * KV8_GROUP]
        amax = max(abs(v) for v in seg)
        sc = f16_round(amax / 127.0)
        scales.append(sc)
        for v in seg:
            if sc > 0.0:
                q = max(-127, min(127, int(round(v / sc))))
            else:
                q = 0
            codes.append(q)
    return codes, scales


def gqa_control_kv8_one_head(
    q: Sequence[float],
    kc_codes: Sequence[Sequence[int]],
    kc_scales: Sequence[Sequence[float]],
    vc_codes: Sequence[Sequence[int]],
    vc_scales: Sequence[Sequence[float]],
    ids: Sequence[int],
    n_ctx: int,
    k_loc: Sequence[Sequence[float]],
    v_loc: Sequence[Sequence[float]],
    s_loc_active: int,
) -> List[float]:
    m = -math.inf
    l = 0.0
    acc = [0.0] * HD
    for i in range(n_ctx):
        key = ids[i]
        if key < 0:
            continue
        k_c, k_s = kc_codes[key], kc_scales[key]
        v_c, v_s = vc_codes[key], vc_scales[key]
        dot = 0.0
        for d in range(HD):
            kd = f32(float(k_c[d]) * k_s[d >> 5])
            dot = f32(dot + f32(q[d] * kd))
        score = f32(dot * SCALE)
        new_m = max(m, score)
        alpha = 0.0 if m == -math.inf else f32(math.exp(f32(m - new_m)))
        p = f32(math.exp(f32(score - new_m)))
        l = f32(f32(l * alpha) + p)
        for d in range(HD):
            vd = f32(float(v_c[d]) * v_s[d >> 5])
            acc[d] = f32(f32(acc[d] * alpha) + f32(p * vd))
        m = new_m

    for loc in range(s_loc_active):
        dot = 0.0
        for d in range(HD):
            dot = f32(dot + f32(q[d] * k_loc[loc][d]))
        score = f32(dot * SCALE)
        new_m = max(m, score)
        alpha = 0.0 if m == -math.inf else f32(math.exp(f32(m - new_m)))
        p = f32(math.exp(f32(score - new_m)))
        l = f32(f32(l * alpha) + p)
        for d in range(HD):
            acc[d] = f32(f32(acc[d] * alpha) + f32(p * v_loc[loc][d]))
        m = new_m

    inv_l = f32(1.0 / l) if l > 0.0 else 0.0
    return [bf16_round(f32(a * inv_l)) for a in acc]


def gqa_split_kv8_one_head(
    q: Sequence[float],
    kc_codes: Sequence[Sequence[int]],
    kc_scales: Sequence[Sequence[float]],
    vc_codes: Sequence[Sequence[int]],
    vc_scales: Sequence[Sequence[float]],
    ids: Sequence[int],
    n_ctx: int,
    k_loc: Sequence[Sequence[float]],
    v_loc: Sequence[Sequence[float]],
    s_loc_active: int,
    n_splits: int,
) -> List[float]:
    eff_n_ctx = max(0, n_ctx)
    chunk = (eff_n_ctx + n_splits - 1) // n_splits if eff_n_ctx > 0 else 0
    po: List[List[float]] = []
    pm: List[float] = []
    pl: List[float] = []

    for sp in range(n_splits):
        i0 = sp * chunk
        i1 = min(eff_n_ctx, i0 + chunk)
        if i0 >= eff_n_ctx or eff_n_ctx == 0:
            po.append([0.0] * HD)
            pm.append(-math.inf)
            pl.append(0.0)
            continue
        m = -math.inf
        l = 0.0
        acc = [0.0] * HD
        for i in range(i0, i1):
            key = ids[i]
            if key < 0:
                continue
            k_c, k_s = kc_codes[key], kc_scales[key]
            v_c, v_s = vc_codes[key], vc_scales[key]
            dot = 0.0
            for lane in range(32):
                d0 = lane * 8
                grp = lane >> 2
                dl = 0.0
                for u in range(8):
                    dl = f32(dl + f32(q[d0 + u] * float(k_c[d0 + u])))
                dl = f32(dl * k_s[grp])
                dot = f32(dot + dl)
            score = f32(dot * SCALE)
            new_m = max(m, score)
            alpha = 0.0 if m == -math.inf else f32(math.exp(f32(m - new_m)))
            p = 0.0 if score == -math.inf else f32(math.exp(f32(score - new_m)))
            l = f32(f32(l * alpha) + p)
            for lane in range(32):
                d0 = lane * 8
                grp = lane >> 2
                pv = f32(p * v_s[grp])
                for u in range(8):
                    acc[d0 + u] = f32(f32(acc[d0 + u] * alpha) + f32(pv * float(v_c[d0 + u])))
            m = new_m
        po.append(acc)
        pm.append(m)
        pl.append(l)

    # Merge kernel
    m = -math.inf
    l = 0.0
    acc = [0.0] * HD
    for sp in range(n_splits):
        cl = pl[sp]
        if cl <= 0.0:
            continue
        cm = pm[sp]
        next_m = max(m, cm)
        a = 0.0 if m == -math.inf else f32(math.exp(f32(m - next_m)))
        bw = f32(math.exp(f32(cm - next_m)))
        l = f32(f32(l * a) + f32(cl * bw))
        for d in range(HD):
            acc[d] = f32(f32(acc[d] * a) + f32(po[sp][d] * bw))
        m = next_m

    for loc in range(s_loc_active):
        dot = 0.0
        for d in range(HD):
            dot = f32(dot + f32(q[d] * k_loc[loc][d]))
        score = f32(dot * SCALE)
        new_m = max(m, score)
        alpha = 0.0 if m == -math.inf else f32(math.exp(f32(m - new_m)))
        p = 0.0 if score == -math.inf else f32(math.exp(f32(score - new_m)))
        l = f32(f32(l * alpha) + p)
        for d in range(HD):
            acc[d] = f32(f32(acc[d] * alpha) + f32(p * v_loc[loc][d]))
        m = new_m

    inv_l = f32(1.0 / l) if l > 0.0 else 0.0
    return [bf16_round(f32(a * inv_l)) for a in acc]


class TestDFly2GQASplitMath(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = random.Random(20261217)

    def _make_problem(self, pool_keys: int, s_loc: int, scale_mag: float = 1.0):
        q = [bf16_round(self.rng.gauss(0.0, scale_mag)) for _ in range(HD)]
        kc_codes, kc_scales, vc_codes, vc_scales = [], [], [], []
        for k in range(pool_keys):
            raw_k = [self.rng.gauss(0.0, scale_mag) for _ in range(HD)]
            raw_v = [self.rng.gauss(0.0, 1.0) for _ in range(HD)]
            # Exercise exact zero-scale KV8 group on key 0, group 3.
            if k == 0:
                for d in range(3 * KV8_GROUP, 4 * KV8_GROUP):
                    raw_k[d] = 0.0
                    raw_v[d] = 0.0
            kc, ks = quantize_kv8_row(raw_k)
            vc, vs = quantize_kv8_row(raw_v)
            kc_codes.append(kc)
            kc_scales.append(ks)
            vc_codes.append(vc)
            vc_scales.append(vs)
        k_loc = [[bf16_round(self.rng.gauss(0.0, scale_mag)) for _ in range(HD)] for _ in range(s_loc)]
        v_loc = [[bf16_round(self.rng.gauss(0.0, 1.0)) for _ in range(HD)] for _ in range(s_loc)]
        return q, kc_codes, kc_scales, vc_codes, vc_scales, k_loc, v_loc

    def _assert_close(self, ref: Sequence[float], got: Sequence[float], tol: float = 2e-2) -> None:
        self.assertEqual(len(ref), len(got))
        for d, (a, b) in enumerate(zip(ref, got)):
            self.assertTrue(math.isfinite(b), f"non-finite output at dim {d}: {b}")
            self.assertLessEqual(abs(a - b), tol, f"dim {d}: ref={a} got={b}")

    def test_split_plan_bounds_all_batch_and_sq(self) -> None:
        for b in range(1, 17):
            for s_q in (1, 2, 4, 8):
                ns = split_count_for(b, s_q)
                self.assertGreaterEqual(ns, 1)
                self.assertLessEqual(ns, 64)
                self.assertLessEqual(b * s_q * ns, SPLIT_MAX_SLOTS)

    def test_tail_and_selection_and_holes_match_control(self) -> None:
        q, kc_c, kc_s, vc_c, vc_s, k_loc, v_loc = self._make_problem(150, 8)
        for n_ctx, n_splits, s_loc_active in (
            (1, 64, 1),
            (7, 64, 2),
            (31, 32, 3),
            (32, 32, 4),
            (33, 32, 5),
            (65, 64, 6),
            (137, 64, 8),
            (137, 32, 8),
            (137, 16, 8),
        ):
            ids = [self.rng.randrange(150) for _ in range(n_ctx)]
            # Inject sparse holes (-1) including an entire empty split when n_ctx >= 65.
            if n_ctx >= 7:
                ids[3] = -1
            if n_ctx >= 65:
                for idx in range(10, 20):
                    ids[idx] = -1
            ref = gqa_control_kv8_one_head(q, kc_c, kc_s, vc_c, vc_s, ids, n_ctx, k_loc, v_loc, s_loc_active)
            got = gqa_split_kv8_one_head(q, kc_c, kc_s, vc_c, vc_s, ids, n_ctx, k_loc, v_loc, s_loc_active, n_splits)
            self._assert_close(ref, got)

    def test_zero_context_and_zero_local_and_all_masked_holes(self) -> None:
        q, kc_c, kc_s, vc_c, vc_s, k_loc, v_loc = self._make_problem(8, 8)
        # 1. n_ctx == 0, s_loc_active == 0 -> exact zeros, no NaN
        got_empty = gqa_split_kv8_one_head(q, kc_c, kc_s, vc_c, vc_s, [], 0, k_loc, v_loc, 0, 64)
        self.assertEqual(got_empty, [0.0] * HD)
        # 2. n_ctx == 0, s_loc_active == 4 -> matches local-only control
        ref_loc = gqa_control_kv8_one_head(q, kc_c, kc_s, vc_c, vc_s, [], 0, k_loc, v_loc, 4)
        got_loc = gqa_split_kv8_one_head(q, kc_c, kc_s, vc_c, vc_s, [], 0, k_loc, v_loc, 4, 64)
        self._assert_close(ref_loc, got_loc)
        # 3. n_ctx == 40, all ids == -1, s_loc_active == 0 -> exact zeros
        got_masked = gqa_split_kv8_one_head(q, kc_c, kc_s, vc_c, vc_s, [-1] * 40, 40, k_loc, v_loc, 0, 32)
        self.assertEqual(got_masked, [0.0] * HD)
        # 4. n_ctx == 40, s_loc_active == 0 -> context-only matches control
        ids = [i % 8 for i in range(40)]
        ref_ctx = gqa_control_kv8_one_head(q, kc_c, kc_s, vc_c, vc_s, ids, 40, k_loc, v_loc, 0)
        got_ctx = gqa_split_kv8_one_head(q, kc_c, kc_s, vc_c, vc_s, ids, 40, k_loc, v_loc, 0, 64)
        self._assert_close(ref_ctx, got_ctx)

    def test_causal_masking_ignores_future_local_slots(self) -> None:
        q, kc_c, kc_s, vc_c, vc_s, k_loc, v_loc = self._make_problem(32, 8)
        ids = list(range(32))
        for j in range(1, 8):
            s_loc_active = j + 1
            got_a = gqa_split_kv8_one_head(q, kc_c, kc_s, vc_c, vc_s, ids, 32, k_loc, v_loc, s_loc_active, 64)
            # Corrupt all future local slots [s_loc_active .. 8)
            k_mut = [list(row) for row in k_loc]
            v_mut = [list(row) for row in v_loc]
            for fut in range(s_loc_active, 8):
                k_mut[fut] = [999.0] * HD
                v_mut[fut] = [-999.0] * HD
            got_b = gqa_split_kv8_one_head(q, kc_c, kc_s, vc_c, vc_s, ids, 32, k_mut, v_mut, s_loc_active, 64)
            self.assertEqual(got_a, got_b)

    def test_extreme_score_stability_across_splits(self) -> None:
        q, kc_c, kc_s, vc_c, vc_s, k_loc, v_loc = self._make_problem(70, 4, scale_mag=2.5)
        ids = list(range(70))
        ref = gqa_control_kv8_one_head(q, kc_c, kc_s, vc_c, vc_s, ids, 70, k_loc, v_loc, 4)
        got = gqa_split_kv8_one_head(q, kc_c, kc_s, vc_c, vc_s, ids, 70, k_loc, v_loc, 4, 64)
        self._assert_close(ref, got)

    def test_partition_coverage_for_2051_keys(self) -> None:
        for n_splits in (64, 48, 32, 16, 8):
            n_ctx = 2051
            chunk = (n_ctx + n_splits - 1) // n_splits
            covered: List[int] = []
            for sp in range(n_splits):
                i0 = sp * chunk
                i1 = min(n_ctx, i0 + chunk)
                if i0 < n_ctx:
                    covered.extend(range(i0, i1))
            self.assertEqual(covered, list(range(n_ctx)))


class TestDFly2GQASplitSourceContract(unittest.TestCase):
    def test_default_off_zero_extra_scratch_and_zero_persistent_kv(self) -> None:
        cfg = (REPO_ROOT / "zig/src/families/flashnext/dfly2_qsa_config.zig").read_text(encoding="utf-8")
        self.assertIn('std.c.getenv("TF_DFLY2_GQA_SPLIT") orelse return false', cfg)
        dfly2 = (REPO_ROOT / "zig/src/families/flashnext/dfly2_qsa.zig").read_text(encoding="utf-8")
        self.assertIn("var split_buf: ?cuda.DeviceBuffer = if (gqa_split)", dfly2)
        self.assertIn("persistent_drafter_kv=0B", dfly2)
        self.assertIn("gqa_split_kv8", dfly2)
        self.assertIn("gqa_split_bf16", dfly2)
        self.assertIn("gqa_split_merge", dfly2)
        self.assertIn("if (dr.gqa_split)", dfly2)
        load_zig = (REPO_ROOT / "zig/src/families/flashnext/cuda_lanes_load.zig").read_text(encoding="utf-8")
        self.assertIn("dr.gqaKernelPath()", load_zig)

    def test_cuda_kernels_have_zero_syncthreads_in_split_and_merge_and_graph_safe_grid(self) -> None:
        cu = (REPO_ROOT / "zig/kernels/cuda/flashnext_dfly2.cu").read_text(encoding="utf-8")
        self.assertIn("df2q_gqa_kv8(", cu)
        self.assertIn("df2q_gqa_bf16(", cu)
        self.assertIn("df2q_gqa_split_kv8(", cu)
        self.assertIn("df2q_gqa_split_bf16(", cu)
        self.assertIn("df2q_gqa_split_merge(", cu)
        # Extract warp_sum_all + split + merge section and verify zero __syncthreads.
        m = re.search(r"float warp_sum_all\(.*?df2q_attn_gate", cu, flags=re.S)
        self.assertIsNotNone(m)
        section = m.group(0)
        self.assertNotIn("__syncthreads", section)
        self.assertIn("__shfl_xor_sync", section)
        self.assertIn("warp_sum_all(", section)
        self.assertIn("KV8_ROW_BYTES", section)
        self.assertIn("if (key < 0) continue;", section)
        self.assertIn("if (i0 >= n_ctx || n_ctx == 0)", section)
        self.assertIn("if (cl <= 0.0f) continue;", section)
        self.assertIn("const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;", section)


if __name__ == "__main__":
    unittest.main()
