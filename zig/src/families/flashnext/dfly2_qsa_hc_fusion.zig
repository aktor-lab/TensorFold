//! Opt-in exact fused FITQ `t6` hidden-correction `guq` preparation and multi-output GEMV path
//! (`TF_DFLY2_HC_GUQ_FUSED=1`, strictly OFF by default).
//!
//! Replaces, ONLY for the verified `t6` DFly2-QSA `hc.guq` shape (`[2048, 2048, 4096] x 4096`,
//! `rot_in = 4096`, `rot_out = 1`, `osign = 0`, 3 individual `sign_in` vectors, `vsum != 0`):
//! - `2 * B` D2D memcpys (`h_norm[b*8+j]` + `e_norm[b]` -> `slot0_cat`),
//! - `3` serial `tf_fitq_rot_4096_32` launches, and
//! - `3` separate `decode4` / `decode` GEMV launches,
//! with:
//! - `0` D2D memcpys,
//! - `1` parallel `tf_fitq_rot_pair_multi_4096_32` launch (`grid = (B, 3, 1)`, `block = 128`, `smem = 16 KiB`)
//!   reading `(h_norm + j*2048*2, ld_lo = 16384)` and `(e_norm, ld_hi = 2048)` directly with individual signs,
//! - `1` multi-output 3-segment `t6` GEMV launch (`decode4` for `B <= 4` -> `sk_t6_4v`/`t6_4v`,
//!   `decode` for `5 <= B <= 16` -> `t6_p_1`/`t6_p_2`) writing `[gate(2048) | up(2048) | q_in(4096)]` into `e_proj`.
//!
//! Preserves exact signs, exact IEEE-754 RNE FWHT butterfly order, exact integer dot-product accumulation,
//! exact checkpoint bytes, and leaves all unsupported drafters/shapes/defaults untouched.
//! Equal credit: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai).
const std = @import("std");
const cuda = @import("cuda");
const fitq_mod = @import("dfly2_qsa_fitq.zig");

const fq = cuda.fitq;
const fd = fq.dense;
const DeviceBuffer = cuda.DeviceBuffer;

pub const hc_guq_slots: usize = 3;
pub const hc_half_k: u32 = 2048;
pub const hc_full_k: u32 = 4096;
pub const hc_rot_in: u32 = 4096;
pub const hc_member_n = [hc_guq_slots]u32{ 2048, 2048, 4096 };
pub const hc_member_col = [hc_guq_slots]u32{ 0, 2048, 4096 };
pub const hc_total_n: u32 = 8192;
pub const hc_block_size: usize = 8;
pub const hc_max_rows: u32 = fq.decode_rows; // 16

/// Fail-closed eligibility verdict for the opt-in fused `t6` `hc.guq` path.
pub const Eligibility = enum {
    eligible,
    disabled_default,
    unsupported_bf16,
    unsupported_member_count,
    unsupported_code,
    unsupported_shape,
    unsupported_rot_in,
    unsupported_rot_out,
    missing_isign,
    missing_vsum,
    bad_alignment,
    bad_unit,
    bad_output,
    bad_cap,
};

/// Verify every invariant required for the exact fused `t6` `hc.guq` path without GPU contact.
/// Any non-`.eligible` return leaves the caller on the untouched default path.
pub fn checkEligibility(opt_in: bool, guq_opt: ?fitq_mod.FitqLin, out_ptr: u64, cap: u32) Eligibility {
    if (!opt_in) return .disabled_default;
    const guq = guq_opt orelse return .unsupported_bf16;
    if (guq.count != hc_guq_slots) return .unsupported_member_count;
    if (guq.k != hc_full_k or guq.n != hc_total_n) return .unsupported_shape;
    if (out_ptr == 0 or out_ptr % 8 != 0) return .bad_output;
    if (cap == 0 or cap > hc_max_rows) return .bad_cap;

    for (0..hc_guq_slots) |i| {
        const mat = guq.ms[i];
        const m = mat.m;
        if (m.code != .t6) return .unsupported_code;
        if (m.n != hc_member_n[i] or m.k != hc_full_k or guq.col[i] != hc_member_col[i]) return .unsupported_shape;
        if (m.rot_in != hc_rot_in) return .unsupported_rot_in;
        if (m.rot_out != 1 or m.osign != 0) return .unsupported_rot_out;
        if (mat.isign == 0 or mat.isign % 4 != 0) return .missing_isign;
        if (m.vsum == 0 or m.vsum % 16 != 0) return .missing_vsum;
        if (m.w == 0 or m.w % 16 != 0 or m.srow == 0 or m.srow % 8 != 0) return .bad_alignment;
        if (!(m.unit > 0.0) or !std.math.isFinite(m.unit)) return .bad_unit;
    }
    return .eligible;
}

/// 256-byte-aligned non-overlapping device scratch layout for 3 activation slots + 3 split-K `acc`/`cnt` regions.
pub const ScratchLayout = struct {
    slot_off: [hc_guq_slots]usize,
    acc_off: [hc_guq_slots]usize,
    cnt_off: [hc_guq_slots]usize,
    slot_bytes: usize,
    total_bytes: usize,

    pub fn compute(cap: u32) !ScratchLayout {
        if (cap == 0 or cap > hc_max_rows) return error.FitqShape;
        const slot_b = fd.aligned(fq.rowsBytes(cap, hc_full_k));
        var off: usize = 0;
        var slot_off: [hc_guq_slots]usize = undefined;
        for (0..hc_guq_slots) |i| {
            slot_off[i] = off;
            off += slot_b;
        }
        var acc_off: [hc_guq_slots]usize = undefined;
        for (0..hc_guq_slots) |i| {
            acc_off[i] = off;
            off += fd.aligned(fq.accBytes(hc_member_n[i]));
        }
        var cnt_off: [hc_guq_slots]usize = undefined;
        for (0..hc_guq_slots) |i| {
            cnt_off[i] = off;
            off += fd.aligned(fq.countBytes(hc_member_n[i]));
        }
        return .{
            .slot_off = slot_off,
            .acc_off = acc_off,
            .cnt_off = cnt_off,
            .slot_bytes = slot_b,
            .total_bytes = @max(off, 256),
        };
    }
};

/// Owned GPU scratch and pre-planned 3-segment multi-output `t6` launch for DFly2-QSA `hc.guq`.
pub const Plan = struct {
    work: DeviceBuffer,
    slots: [hc_guq_slots]fq.Rows,
    segs: [hc_guq_slots]fq.Seg,
    vs: [hc_guq_slots]u64,
    isign: [hc_guq_slots]u64,
    cap: u32,
    total_blocks: u32,
    total_units: u32,

    pub fn init(
        d: *const cuda.Driver,
        fk: *const fq.Kernels,
        guq: fitq_mod.FitqLin,
        out_ptr: u64,
        cap: u32,
    ) !Plan {
        if (checkEligibility(true, guq, out_ptr, cap) != .eligible) return error.FitqShape;
        const lay = try ScratchLayout.compute(cap);
        var buf = try DeviceBuffer.alloc(d, lay.total_bytes);
        errdefer buf.free();
        try buf.fill8(0, null);

        const ldx = fq.rowPitch(hc_full_k);
        var slots: [hc_guq_slots]fq.Rows = undefined;
        var segs: [hc_guq_slots]fq.Seg = undefined;
        var vs: [hc_guq_slots]u64 = undefined;
        var isign: [hc_guq_slots]u64 = undefined;
        for (0..hc_guq_slots) |i| {
            const sbase = buf.ptr + lay.slot_off[i];
            slots[i] = .{
                .xq = sbase,
                .ldx = ldx,
                .amax = sbase + @as(usize, cap) * ldx,
                .sum = sbase + @as(usize, cap) * ldx + @as(usize, cap) * 4,
            };
            const mat = guq.ms[i];
            segs[i] = try fq.segment(mat.m, slots[i], .{
                .y = out_ptr + @as(u64, guq.col[i]) * 2,
                .ldo = hc_total_n,
                .acc = buf.ptr + lay.acc_off[i],
                .cnt = buf.ptr + lay.cnt_off[i],
            });
            vs[i] = mat.m.vsum;
            isign[i] = mat.isign;
        }
        const planned = fq.plan(&segs, fk.sms, 0);
        return .{
            .work = buf,
            .slots = slots,
            .segs = segs,
            .vs = vs,
            .isign = isign,
            .cap = cap,
            .total_blocks = planned.blocks,
            .total_units = planned.units,
        };
    }

    pub fn deinit(p: *Plan) void {
        p.work.free();
        p.* = undefined;
    }

    pub fn bytes(p: *const Plan) u64 {
        return @intCast(p.work.len);
    }

    /// Build exact `RotPairMulti4096` descriptor for step `step_j` (`0..7`) over `(h_norm, e_norm)`.
    pub fn makeRotArgs(p: *const Plan, h_norm: u64, e_norm: u64, step_j: usize) !fq.host.RotPairMulti4096 {
        if (step_j >= hc_block_size) return error.FitqShape;
        if (h_norm == 0 or h_norm % 16 != 0 or e_norm == 0 or e_norm % 16 != 0) return error.FitqShape;
        var rm: fq.host.RotPairMulti4096 = .{
            .in_lo = h_norm + @as(u64, step_j) * @as(u64, hc_half_k) * 2,
            .in_hi = e_norm,
            .isign = p.isign,
            .n = @intCast(hc_guq_slots),
            .ld_lo = @intCast(hc_block_size * hc_half_k),
            .ld_hi = @intCast(hc_half_k),
            .ldq = @intCast(p.slots[0].ldx),
        };
        for (0..hc_guq_slots) |i| {
            rm.xq[i] = p.slots[i].xq;
            rm.xamax[i] = p.slots[i].amax;
            rm.xsum[i] = p.slots[i].sum;
        }
        return rm;
    }

    /// Execute fused 1-launch 3-slot split-input rotation + 1-launch 3-segment multi-output `t6` GEMV.
    pub fn run(
        p: *const Plan,
        st: cuda.Stream,
        fk: *const fq.Kernels,
        h_norm: u64,
        e_norm: u64,
        step_j: usize,
        rows: u32,
    ) !void {
        return p.runObserved(st, fk, h_norm, e_norm, step_j, rows, .{});
    }

    /// Same as `run`, with an optional comptime observer (`beforeProduce`/`afterProduce`/`beforeExec`/`afterExec`).
    pub fn runObserved(
        p: *const Plan,
        st: cuda.Stream,
        fk: *const fq.Kernels,
        h_norm: u64,
        e_norm: u64,
        step_j: usize,
        rows: u32,
        obs: anytype,
    ) !void {
        if (rows == 0) return;
        if (rows > p.cap) return error.FitqShape;
        const rm = try p.makeRotArgs(h_norm, e_norm, step_j);
        const Obs = switch (@typeInfo(@TypeOf(obs))) {
            .pointer => |pi| pi.child,
            else => @TypeOf(obs),
        };
        const has_prod_hooks = comptime (@hasDecl(Obs, "beforeProduce") and @hasDecl(Obs, "afterProduce"));
        const has_exec_hooks = comptime (@hasDecl(Obs, "beforeExec") and @hasDecl(Obs, "afterExec"));
        {
            var ptok = if (has_prod_hooks) obs.beforeProduce(st) else {};
            defer if (has_prod_hooks) obs.afterProduce(&ptok);
            try fk.producePairMulti4096(st, rm, rows);
        }
        {
            var etok = if (has_exec_hooks) obs.beforeExec(st) else {};
            defer if (has_exec_hooks) obs.afterExec(&etok);
            // Piped t6_p_1 / t6_p_2 beats t6_4v / sk_t6_4v across both 48-SM GB10 and 188-SM PRO 6000.
            try fk.decode(st, .t6, &p.segs, rows);
        }
    }
};

// ---------------- Pure-CPU exact IEEE-754 RNE mirrors for executable equivalence tests ----------------

pub fn bf2f(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn f2bf(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if ((u & 0x7FFFFFFF) > 0x7F800000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

pub fn h2f(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

inline fn fnegIf(x: f32, bit: u32) f32 {
    return @bitCast(@as(u32, @bitCast(x)) ^ (bit << 31));
}

pub const RotOut = struct {
    amax_bits: u32,
    sum: i32,
};

/// Exact IEEE-754 RNE CPU mirror of `fitq_rot.cuh:fwht_cta<32, 4096>` (BS = 128 * E):
/// stages h=1..16 in-thread, h=32..512 warp XOR, then 4-warp bank-conflict-free h=1024 then h=2048.
fn fwht4096CtaOrder(x: *[4096]f32) void {
    // Stage 1: in-thread h = 1, 2, 4, 8, 16 for each tid in 0..127 (32 elements per thread).
    for (0..128) |tid| {
        const base = tid * 32;
        var h: usize = 1;
        while (h < 32) : (h <<= 1) {
            for (0..32) |j| {
                if ((j & h) == 0) {
                    const a = x[base + j];
                    const b = x[base + j + h];
                    x[base + j] = a + b;
                    x[base + j + h] = a - b;
                }
            }
        }
    }
    // Stage 2: warp-level __shfl_xor_sync for dl = 1, 2, 4, 8, 16 (h = 32..512).
    var next: [4096]f32 = undefined;
    var dl: usize = 1;
    while (dl < 32) : (dl <<= 1) {
        for (0..128) |tid| {
            const lane = tid & 31;
            const partner = tid ^ dl;
            const up: u32 = if ((lane & dl) != 0) 1 else 0;
            for (0..32) |j| {
                const y = x[partner * 32 + j];
                const xv = x[tid * 32 + j];
                next[tid * 32 + j] = y + fnegIf(xv, up);
            }
        }
        x.* = next;
    }
    // Stage 3: 4-warp SMEM exchange (`h = 1024` then `h = 2048` in exact IEEE RNE order).
    var sm: [4096]f32 = undefined;
    for (0..128) |tid| {
        for (0..32) |j| sm[j * 128 + tid] = x[tid * 32 + j];
    }
    for (0..128) |tid| {
        const lane = tid & 31;
        const lw = tid >> 5;
        for (0..32) |j| {
            const v0 = sm[j * 128 + lane];
            const v1 = sm[j * 128 + lane + 32];
            const v2 = sm[j * 128 + lane + 64];
            const v3 = sm[j * 128 + lane + 96];
            const a = if ((lw & 1) != 0) v0 - v1 else v0 + v1;
            const c = if ((lw & 1) != 0) v2 - v3 else v2 + v3;
            x[tid * 32 + j] = if ((lw & 2) != 0) a - c else a + c;
        }
    }
}

fn finalizeRot4096(x: *[4096]f32, xq_out: *[4096]i8) RotOut {
    var r_mx: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
    for (0..4) |w| {
        var wm: f32 = 0.0;
        for (0..32) |lane| {
            const base = (w * 32 + lane) * 32;
            var tm: f32 = 0.0;
            for (0..32) |j| {
                const a = @abs(x[base + j]);
                const cand: f32 = if (a == a) a else @bitCast(@as(u32, 0x7F800000));
                tm = @max(tm, cand);
            }
            wm = @max(wm, tm);
        }
        r_mx[w] = wm;
    }
    var amax = r_mx[0];
    for (1..4) |w| amax = @max(amax, r_mx[w]);
    const bad = @as(u32, @bitCast(amax)) == 0x7F800000;
    if (bad) {
        for (x) |*v| v.* = 0.0;
    }
    const s: f32 = if (amax > 0.0 and !bad) 127.0 / amax else 0.0;
    var tot: i32 = 0;
    for (0..4096) |idx| {
        const q_bits: u32 = @bitCast(x[idx] * s + 12582912.0);
        const q_i8: i8 = @bitCast(@as(u8, @truncate(q_bits)));
        xq_out[idx] = q_i8;
        tot += q_i8;
    }
    return .{
        .amax_bits = if (bad) 0x7FFFFFFF else @bitCast(amax),
        .sum = tot,
    };
}

/// Reference CPU mirror of `tf_fitq_rot_4096_32` on a contiguous 4096-element bf16 vector.
pub fn rotRow4096Ref(in_4096: *const [4096]u16, isign: *const [128]u32, xq_out: *[4096]i8) RotOut {
    var x: [4096]f32 = undefined;
    for (0..4096) |i| {
        const bit = (isign[i >> 5] >> @intCast(i & 31)) & 1;
        x[i] = fnegIf(bf2f(in_4096[i]), bit);
    }
    fwht4096CtaOrder(&x);
    return finalizeRot4096(&x, xq_out);
}

/// Exact CPU mirror of `tf_fitq_rot_pair_multi_4096_32` (`rot_row_pair_4096_32`) reading split
/// `(in_lo[row * ld_lo], in_hi[row * ld_hi])` across 128 simulated threads (`tid < 64` -> lo, `tid >= 64` -> hi).
pub fn rotRowPair4096Mirror(
    in_lo: []const u16,
    ld_lo: usize,
    in_hi: []const u16,
    ld_hi: usize,
    row: usize,
    isign: *const [128]u32,
    xq_out: *[4096]i8,
) RotOut {
    var x: [4096]f32 = undefined;
    for (0..128) |tid| {
        const base = tid * 32;
        const sw = isign[tid];
        if (base < 2048) {
            const src = in_lo[row * ld_lo + base ..][0..32];
            for (0..32) |j| x[base + j] = fnegIf(bf2f(src[j]), (sw >> @intCast(j)) & 1);
        } else {
            const src = in_hi[row * ld_hi + (base - 2048) ..][0..32];
            for (0..32) |j| x[base + j] = fnegIf(bf2f(src[j]), (sw >> @intCast(j)) & 1);
        }
    }
    fwht4096CtaOrder(&x);
    return finalizeRot4096(&x, xq_out);
}

/// Exact CPU mirror of the FITQ A8 epilogue (`fitq_common.cuh:epi_z` + `f2bf_bits`) for `rot_out = 1, osign = 0`.
pub fn epilogueBf16(acc: i32, xsum: i32, xamax_bits: u32, g: f32, c: f32, srow_f16: u16) u16 {
    const xamax: f32 = @bitCast(xamax_bits);
    const cx: f32 = c * @as(f32, @floatFromInt(xsum));
    const mg: f32 = xamax * g;
    const z: f32 = (@as(f32, @floatFromInt(acc)) - cx) * (mg * h2f(srow_f16));
    return f2bf(z);
}
