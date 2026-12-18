//! Synthetic CUDA device verification for the opt-in fused DFly2-QSA `t6` hidden-correction `guq` path
//! (`tf_fitq_rot_pair_multi_4096_32` + 3-segment multi-output `t6` GEMV vs D2D concat + `fd.Kit` baseline).
//! Wired into `tf-cuda-test flashnext-dfly2-hc-guq` for separate Stage C gated GPU execution.
//! Equal credit: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai).
const std = @import("std");
const cuda = @import("cuda");
const flashnext = @import("flashnext");
const check = @import("check.zig");
const rig = @import("flashnext_rig.zig");
const ref = @import("fitq_ref.zig");

const fq = cuda.fitq;
const fd = fq.dense;
const dfly2_fitq = flashnext.dfly2_fitq;
const hc_fusion = flashnext.dfly2_hc_fusion;

const H: usize = 2048;
const K: usize = 4096;
const BLOCK: usize = 8;
const TOTAL_N: usize = 8192;
const MEMBER_N = [3]u32{ 2048, 2048, 4096 };
const UNIT: f64 = 0.015625;

fn eqBytes(r: *rig.Rig, name: []const u8, a_ptr: u64, b_ptr: u64, nbytes: usize) !void {
    const a_b = try r.back(u8, a_ptr, nbytes);
    const b_b = try r.back(u8, b_ptr, nbytes);
    if (!std.mem.eql(u8, a_b, b_b)) {
        for (a_b, b_b, 0..) |x, y, i| if (x != y) {
            std.debug.print("FAIL {s}: byte {d} got 0x{x:0>2} want 0x{x:0>2}\n", .{ name, i, x, y });
            return error.Mismatch;
        };
    }
}

fn eqRows(r: *rig.Rig, name: []const u8, a_x: fq.Rows, b_x: fq.Rows, rows: usize) !void {
    try eqBytes(r, name, a_x.xq, b_x.xq, rows * a_x.ldx);
    try eqBytes(r, name, a_x.amax, b_x.amax, rows * 4);
    try eqBytes(r, name, a_x.sum, b_x.sum, rows * 4);
}

fn makeRows(r: *rig.Rig, rows: usize, d: usize) !fq.Rows {
    const ldx = fq.rowPitch(@intCast(d));
    const b = try r.out(fq.rowsBytes(rows, @intCast(d)));
    return .{ .xq = b, .ldx = ldx, .amax = b + rows * ldx, .sum = b + rows * ldx + rows * 4 };
}

fn copyAsync(st: cuda.Stream, dst: u64, src: u64, n: usize) !void {
    try st.d.check(st.d.api.cuMemcpyDtoDAsync_v2(dst, src, n, st.handle), "cuMemcpyDtoDAsync");
}

fn makeSynthT6Mat(
    r: *rig.Rig,
    fk: *const fq.Kernels,
    ones_ptr: u64,
    n: u32,
    isign_ptr: u64,
    seed: u64,
) !fd.Mat {
    const fbytes = fq.fileBytes(.t6, n, K);
    const raw_u32 = try r.a.alloc(u32, fbytes / 4);
    for (raw_u32, 0..) |*w, i| w.* = ref.rndWord(seed, i);
    const stage_ptr = try r.dev(std.mem.sliceAsBytes(raw_u32));

    const packed_bytes = try fq.layout(.t6, n, K);
    const w_ptr = try r.out(packed_bytes);
    try fk.repack(r.s, .t6, stage_ptr, n, K, w_ptr);

    const srow_h = try r.a.alloc(u16, n);
    for (srow_h, 0..) |*sv, i| {
        const f: f32 = 0.05 + @as(f32, @floatFromInt(ref.rndWord(seed + 17, i) % 1024)) / 2048.0;
        sv.* = @bitCast(@as(f16, @floatCast(f)));
    }
    const srow_ptr = try r.dev(std.mem.sliceAsBytes(srow_h));

    var m: fq.Matrix = .{
        .code = .t6,
        .w = w_ptr,
        .n = n,
        .k = K,
        .srow = srow_ptr,
        .osign = 0,
        .rot_in = K,
        .rot_out = 1,
        .unit = UNIT,
    };
    const vsum_ptr = try r.out(@as(usize, fq.host.rows128(n)) * 4);
    try fd.rowSumsInto(r.s, fk, ones_ptr, m, vsum_ptr);
    try r.s.synchronize();
    m.vsum = vsum_ptr;
    return .{ .m = m, .isign = isign_ptr };
}

pub fn run(gpu: check.Gpu) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var rng = std.Random.DefaultPrng.init(0xdf12_c601);
    var r = try rig.Rig.init(gpu, a, rng.random());
    defer r.deinit();

    var fk = try fq.Kernels.load(gpu.d);
    defer fk.unload();

    const max_b: usize = 16;
    const h_norm_h = r.bfs(max_b * BLOCK * H, 1.0);
    const e_norm_h = r.bfs(max_b * H, 1.0);
    const d_h_norm = try r.dev(std.mem.sliceAsBytes(h_norm_h));
    const d_e_norm = try r.dev(std.mem.sliceAsBytes(e_norm_h));

    var d_signs: [3]u64 = undefined;
    for (0..3) |s| {
        const sg = try a.alloc(u32, K / 32);
        for (sg, 0..) |*v, i| v.* = ref.rndWord(0x9001 + s, i);
        d_signs[s] = try r.dev(std.mem.sliceAsBytes(sg));
    }

    const d_slot0_cat = try r.out(max_b * K * 2);

    // 1. Bit-exact rotation parity: tf_fitq_rot_pair_multi_4096_32 vs D2D concat + 3x tf_fitq_rot_4096_32.
    var rot_checks: usize = 0;
    for ([_]usize{ 1, 4, 8, 16 }) |b| {
        for ([_]usize{ 1, 4, 7 }) |j| {
            for (0..b) |bi| {
                const dst = d_slot0_cat + @as(u64, bi * K * 2);
                try copyAsync(r.s, dst, d_h_norm + @as(u64, (bi * BLOCK + j) * H * 2), H * 2);
                try copyAsync(r.s, dst + @as(u64, H * 2), d_e_norm + @as(u64, bi * H * 2), H * 2);
            }
            var refs: [3]fq.Rows = undefined;
            var gots: [3]fq.Rows = undefined;
            var rm: fq.host.RotPairMulti4096 = .{
                .in_lo = d_h_norm + @as(u64, j * H * 2),
                .in_hi = d_e_norm,
                .isign = d_signs,
                .n = 3,
                .ld_lo = @intCast(BLOCK * H),
                .ld_hi = @intCast(H),
                .ldq = @intCast(fq.rowPitch(K)),
            };
            for (0..3) |i| {
                refs[i] = try makeRows(&r, b, K);
                gots[i] = try makeRows(&r, b, K);
                try fk.produce(r.s, d_slot0_cat, K, K, K, d_signs[i], 0, 0, refs[i], @intCast(b), 0);
                rm.xq[i] = gots[i].xq;
                rm.xamax[i] = gots[i].amax;
                rm.xsum[i] = gots[i].sum;
            }
            try fk.producePairMulti4096(r.s, rm, @intCast(b));
            for (0..3) |i| {
                try eqRows(&r, "tf_fitq_rot_pair_multi_4096_32 slot", gots[i], refs[i], b);
            }
            rot_checks += 1;
        }
    }

    // 2. Non-finite rotation parity (qNaN in h_norm, +Inf and -Inf in e_norm).
    {
        const h_bad = try a.dupe(u16, h_norm_h[0 .. 4 * BLOCK * H]);
        const e_bad = try a.dupe(u16, e_norm_h[0 .. 4 * H]);
        h_bad[(1 * BLOCK + 2) * H + 17] = 0x7FC0; // row 1: qNaN in in_lo
        e_bad[2 * H + 91] = 0x7F80; // row 2: +Inf in in_hi
        e_bad[3 * H + 123] = 0xFF80; // row 3: -Inf in in_hi
        const d_h_bad = try r.dev(std.mem.sliceAsBytes(h_bad));
        const d_e_bad = try r.dev(std.mem.sliceAsBytes(e_bad));
        for (0..4) |bi| {
            const dst = d_slot0_cat + @as(u64, bi * K * 2);
            try copyAsync(r.s, dst, d_h_bad + @as(u64, (bi * BLOCK + 2) * H * 2), H * 2);
            try copyAsync(r.s, dst + @as(u64, H * 2), d_e_bad + @as(u64, bi * H * 2), H * 2);
        }
        var refs: [3]fq.Rows = undefined;
        var gots: [3]fq.Rows = undefined;
        var rm: fq.host.RotPairMulti4096 = .{
            .in_lo = d_h_bad + @as(u64, 2 * H * 2),
            .in_hi = d_e_bad,
            .isign = d_signs,
            .n = 3,
            .ld_lo = @intCast(BLOCK * H),
            .ld_hi = @intCast(H),
            .ldq = @intCast(fq.rowPitch(K)),
        };
        for (0..3) |i| {
            refs[i] = try makeRows(&r, 4, K);
            gots[i] = try makeRows(&r, 4, K);
            try fk.produce(r.s, d_slot0_cat, K, K, K, d_signs[i], 0, 0, refs[i], 4, 0);
            rm.xq[i] = gots[i].xq;
            rm.xamax[i] = gots[i].amax;
            rm.xsum[i] = gots[i].sum;
        }
        try fk.producePairMulti4096(r.s, rm, 4);
        for (0..3) |i| try eqRows(&r, "tf_fitq_rot_pair_multi_4096_32 nonfinite", gots[i], refs[i], 4);
        rot_checks += 1;
    }

    // 3. End-to-end bit-exact `t6` `hc.guq` GEMV parity: `hc_fusion.Plan` vs D2D concat + `fd.Kit`.
    var ones_buf = try cuda.DeviceBuffer.alloc(gpu.d, std.mem.alignForward(usize, fq.rowPitch(K), 256));
    defer ones_buf.free();
    try ones_buf.fill8(1, r.s.handle);

    var guq: dfly2_fitq.FitqLin = .{};
    for (MEMBER_N, 0..) |n, i| {
        try guq.push(try makeSynthT6Mat(&r, &fk, ones_buf.ptr, n, d_signs[i], 0x5000 + i * 101));
    }

    const d_out_ref = try r.out(max_b * TOTAL_N * 2);
    const d_out_got = try r.out(max_b * TOTAL_N * 2);
    const ref_calls = [1]fd.Call{try guq.call(d_out_ref, @intCast(max_b))};
    var kit = try fd.Kit.init(gpu.gpa, gpu.d, &fk, @intCast(max_b), &ref_calls);
    defer kit.deinit();
    const ref_tab = try kit.table(guq.ms[0].m.w, d_out_ref);

    var fused = try hc_fusion.Plan.init(gpu.d, &fk, guq, d_out_got, @intCast(max_b));
    defer fused.deinit();

    var gemv_checks: usize = 0;
    for ([_]usize{ 1, 4, 8, 16 }) |b| {
        for ([_]usize{ 1, 7 }) |j| {
            for (0..b) |bi| {
                const dst = d_slot0_cat + @as(u64, bi * K * 2);
                try copyAsync(r.s, dst, d_h_norm + @as(u64, (bi * BLOCK + j) * H * 2), H * 2);
                try copyAsync(r.s, dst + @as(u64, H * 2), d_e_norm + @as(u64, bi * H * 2), H * 2);
            }
            try kit.run(r.s, &fk, ref_tab, d_slot0_cat, @intCast(b));
            try fused.run(r.s, &fk, d_h_norm, d_e_norm, j, @intCast(b));
            try eqBytes(&r, "dfly2_hc_guq_fused e_proj", d_out_got, d_out_ref, b * TOTAL_N * 2);
            gemv_checks += 1;
        }
    }

    // 4. Planted red controls (2/2 must diverge):
    //    Control A: swapping sign[0] with sign[1] must change slot 0 output.
    {
        const row_a = try makeRows(&r, 1, K);
        const row_b = try makeRows(&r, 1, K);
        const rm_a: fq.host.RotPairMulti4096 = .{
            .in_lo = d_h_norm + @as(u64, H * 2),
            .in_hi = d_e_norm,
            .isign = .{ d_signs[0], d_signs[1], d_signs[2] },
            .xq = .{ row_a.xq, row_a.xq, row_a.xq },
            .xamax = .{ row_a.amax, row_a.amax, row_a.amax },
            .xsum = .{ row_a.sum, row_a.sum, row_a.sum },
            .n = 1,
            .ld_lo = @intCast(BLOCK * H),
            .ld_hi = @intCast(H),
            .ldq = @intCast(row_a.ldx),
        };
        var rm_b = rm_a;
        rm_b.isign[0] = d_signs[1];
        rm_b.xq[0] = row_b.xq;
        rm_b.xamax[0] = row_b.amax;
        rm_b.xsum[0] = row_b.sum;
        try fk.producePairMulti4096(r.s, rm_a, 1);
        try fk.producePairMulti4096(r.s, rm_b, 1);
        const ba = try r.back(u8, row_a.xq, row_a.ldx);
        const bb = try r.back(u8, row_b.xq, row_b.ldx);
        if (std.mem.eql(u8, ba, bb)) return error.ControlMissed;
    }
    //    Control B: wrong step_j (j=2 vs j=1) must change e_proj output.
    {
        const d_wrong = try r.out(TOTAL_N * 2);
        var fused_wrong = try hc_fusion.Plan.init(gpu.d, &fk, guq, d_wrong, 1);
        defer fused_wrong.deinit();
        try fused.run(r.s, &fk, d_h_norm, d_e_norm, 1, 1);
        try fused_wrong.run(r.s, &fk, d_h_norm, d_e_norm, 2, 1);
        const ba = try r.back(u8, d_out_got, TOTAL_N * 2);
        const bb = try r.back(u8, d_wrong, TOTAL_N * 2);
        if (std.mem.eql(u8, ba, bb)) return error.ControlMissed;
    }

    std.debug.print(
        "PASS flashnext-dfly2-hc-guq: {d} rot bit-exact checks, {d} end-to-end t6 GEMV bit-exact checks (B=1,4,8,16), 2/2 planted controls red\n",
        .{ rot_checks, gemv_checks },
    );
}
