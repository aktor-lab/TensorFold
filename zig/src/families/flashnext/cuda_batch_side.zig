//! A decode or verify pass's shared expert on its own stream beside the routed experts (TF_FLASHNEXT_SHARED_SIDE).
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const ops = @import("cuda_batch_ops.zig");

const dims = wt.dims;

/// On by default: its slot rows of y are apart from the routed experts', so the bits match; =0 runs it after them.
pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_SHARED_SIDE", true) catch true;
}

/// The shared expert's stream and the two points it forks and joins at.
pub const Side = struct {
    stream: cuda.Stream,
    fork: cuda.Event,
    join: cuda.Event,

    pub fn init(d: *const cuda.Driver) !Side {
        var st = if (@import("dflash.zig").overlapOptOn())
            try cuda.Stream.initPriority(d, .highest)
        else
            try cuda.Stream.init(d, true);
        errdefer st.deinit();
        var f = try cuda.Event.init(d, false);
        errdefer f.deinit();
        return .{ .stream = st, .fork = f, .join = try cuda.Event.init(d, false) };
    }

    pub fn deinit(x: *Side) void {
        x.join.deinit();
        x.fork.deinit();
        x.stream.deinit();
    }
};

/// On by default: a one-row pass's shared down goes straight into y's shared slot; TF_FLASHNEXT_SHARED_SLOT=0 scatters.
pub fn slotOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return true;
}

/// Where the shared expert's fp32 down rows go: y's shared slot of a one-row pass (slotOn), else shared_out.
pub fn downOut(pass: anytype, n: usize) u64 {
    const s = pass.s;
    return if (n == 1 and slotOn()) s.y + (s.slots - 1) * pass.s.hidden * 4 else s.shared_out;
}

/// shared_out's rows into y's shared s.slots, unless downOut wrote them there.
pub fn scatter(pass: anytype, glue: anytype, st: cuda.Stream, n: usize) !void {
    const s = pass.s;
    if (downOut(pass, n) == s.shared_out) try glue.sharedScatter(st, s.shared_out, s.y, n, pass.s.hidden, s.slots);
}

/// True when any of the layer's shared-expert projections (gate, up or down) is FITQ-coded.
pub fn hasFitqShared(native: anytype) bool {
    return native.shared[0].fitq != null or native.shared[1].fitq != null or native.shared[2].fitq != null;
}

/// The shared expert over the pass's `n` rows on `st`: gate and up from the MoE input, SwiGLU, down, into y's slot.
pub fn run(pass: anytype, st: cuda.Stream, native: anytype, n: usize) !void {
    return runWith(pass, st, native, n, false);
}

pub fn runWith(pass: anytype, st: cuda.Stream, native: anytype, n: usize, keep_bf16: bool) !void {
    const sh = &native.shared;
    if (sh[0].fitq != null and sh[1].fitq != null) return @import("cuda_fitq_pass.zig").shared(pass, st, native, n, keep_bf16);
    const s = pass.s;
    const glue = pass.tri.own orelse return error.NativeGlueRequired;
    const gate_n: usize = if (sh[0].fitq == null and sh[1].fitq == null) blk: {
        const gate = sh[0].native orelse return error.UnexpectedTensor;
        const up = sh[1].native orelse return error.UnexpectedTensor;
        if (pass.k.native_lane.group) |grp| {
            if (gate.k == pass.s.hidden and up.k == pass.s.hidden) {
                if (cuda.qmmf_group.planDecode(pass.k.native_lane, &.{ gate, up }, &.{ s.shared_gate, s.shared_up }, n)) |shape| {
                    try grp.launch(st, s.mixed, n, pass.s.hidden, shape, pass.k.native_lane.pdl);
                    break :blk gate.n;
                }
            }
        }
        try pass.k.nativeMatmul(st, s.mixed, pass.s.hidden, n, gate, s.shared_gate, s.native_part, .bf16);
        try pass.k.nativeMatmul(st, s.mixed, pass.s.hidden, n, up, s.shared_up, s.native_part, .bf16);
        break :blk gate.n;
    } else blk: {
        const gn: usize = if (sh[0].fitq) |fg| inner: {
            const kit = pass.k.fitq orelse return error.UnsupportedQuantization;
            try kit.runSide(st, try kit.table(fg.first(), s.shared_gate), s.mixed, n);
            break :inner sh[0].n;
        } else inner: {
            const gate = sh[0].native orelse return error.UnexpectedTensor;
            try pass.k.nativeMatmul(st, s.mixed, pass.s.hidden, n, gate, s.shared_gate, s.native_part, .bf16);
            break :inner gate.n;
        };
        if (sh[1].fitq) |fu| {
            const kit = pass.k.fitq orelse return error.UnsupportedQuantization;
            try kit.runSide(st, try kit.table(fu.first(), s.shared_up), s.mixed, n);
        } else {
            const up = sh[1].native orelse return error.UnexpectedTensor;
            try pass.k.nativeMatmul(st, s.mixed, pass.s.hidden, n, up, s.shared_up, s.native_part, .bf16);
        }
        break :blk gn;
    };
    try glue.sharedSwiGLU(st, s.shared_gate, s.shared_up, s.shared_act, n, gate_n);
    try downWith(pass, st, s.shared_act, native, n, keep_bf16);
}

/// The shared down into y's slot at any eligible rows; else into downOut's rows, scattered from shared_out if there.
pub fn down(pass: anytype, st: cuda.Stream, input: u64, native: anytype, n: usize) !void {
    return downWith(pass, st, input, native, n, false);
}

pub fn downWith(pass: anytype, st: cuda.Stream, input: u64, native: anytype, n: usize, keep_bf16: bool) !void {
    if (native.shared[2].fitq != null) return @import("cuda_fitq_pass.zig").sharedDown(pass, st, input, native, n, keep_bf16);
    const s = pass.s;
    const w = native.shared[2].native orelse return error.UnexpectedTensor;
    const col: usize = if (w.n == pass.s.hidden) 0 else if (pass.m.tp2 != null and 2 * w.n == pass.s.hidden) native.rank * w.n else return error.UnexpectedTensor;
    if (keep_bf16 and col == 0 and w.n == pass.s.hidden) {
        if (cuda.qmmf_shared.eligible(pass.k.native_lane, n, w, w.k, pass.s.hidden))
            return pass.k.native_lane.matmulF32Strided(st, input, w.k, n, w, s.shared_out, pass.s.hidden);
        return pass.k.nativeMatmul(st, input, w.k, n, w, s.shared_out, s.native_part, .f32);
    }
    const slot = s.y + (s.slots - 1) * pass.s.hidden * 4 + col * 4;
    // the input rows are w.k wide (wt.moe_w; half of it under .width)
    if (cuda.qmmf_shared.eligible(pass.k.native_lane, n, w, w.k, s.slots * pass.s.hidden))
        return pass.k.native_lane.matmulF32Strided(st, input, w.k, n, w, slot, s.slots * pass.s.hidden);
    const glue = pass.tri.own orelse return error.NativeGlueRequired;
    if (col == 0 and w.n == pass.s.hidden) {
        try pass.k.nativeMatmul(st, input, w.k, n, w, downOut(pass, n), s.native_part, .f32);
        return scatter(pass, glue, st, n);
    }
    // fp32 rows [n][w.n] moved as 16-bit words (two a value, every bit kept) into the slot's columns
    try pass.k.nativeMatmul(st, input, w.k, n, w, s.shared_out, s.native_part, .f32);
    if (comptime @TypeOf(pass.k) == *const @import("cuda_batch_kernels.zig").Kernels) {
        try ops.copyCols(pass.k, st, s.shared_out, w.n * 2, slot, s.slots * pass.s.hidden * 2, w.n * 2, n);
    } else return error.UnexpectedTensor;
}

/// After y is cleared: the shared expert forked onto the side stream (one GPU or each of two cards split by heads, not
pub fn fork(pass: anytype, native: anytype, n: usize) !?Side {
    return forkWith(pass, native, n, false);
}

pub fn forkWith(pass: anytype, native: anytype, n: usize, keep_bf16: bool) !?Side {
    const x = pass.s.side orelse return null;
    // a rank the plan gives none of this layer's shared expert (cuda_shared_plan) has nothing to fork
    if (!native.shared_part.runs()) return null;
    // any FITQ shared projection forks only when the kit planned it into side rows of its own (Kit.ys, TF_FLASHNEXT_SHA
    if (hasFitqShared(native)) {
        const kit = pass.k.fitq orelse return null;
        if (kit.ys == 0 or n > @import("cuda_fitq_proj.zig").chunk_rows) return null;
    }
    const lone = native.world == 1 and native.rank == 0;
    if (!(lone or pass.m.tp2 != null) or pass.hooks.prompt) return null;
    try x.fork.record(pass.stream);
    try x.stream.wait(x.fork);
    try runWith(pass, x.stream, native, n, keep_bf16);
    try x.join.record(x.stream);
    return x;
}

/// After the routed experts: the forked shared expert joined, or run here on rank 0 as before (on both of two cards
pub fn join(pass: anytype, side: ?Side, native: anytype, n: usize) !void {
    return joinWith(pass, side, native, n, false);
}

pub fn joinWith(pass: anytype, side: ?Side, native: anytype, n: usize, keep_bf16: bool) !void {
    if (side) |x| return pass.stream.wait(x.join);
    if (!native.shared_part.runs()) return;
    if (native.rank == 0 or pass.m.tp2 != null) try runWith(pass, pass.stream, native, n, keep_bf16);
}

test "shared side: all 4 exact/FITQ combinations dispatch cleanly, gate side-stream fork, and refuse null down" {
    const t = std.testing;
    const mixed = @import("cuda_mixed_experts.zig");
    const fp = @import("cuda_fitq_proj.zig");
    const Q4 = wt.Q4;

    const mkFitq = struct {
        fn f(w_ptr: u64, n: usize, k: usize) Q4 {
            var q: Q4 = undefined;
            @memset(std.mem.asBytes(&q), 0);
            q.n = n;
            q.k = k;
            var fitq: @import("cuda_projection.zig").Fitq = .{};
            fitq.count = 1;
            fitq.ms[0].m.w = w_ptr;
            q.fitq = fitq;
            return q;
        }
        fn exact(n: usize, k: usize) Q4 {
            var q: Q4 = undefined;
            @memset(std.mem.asBytes(&q), 0);
            q.n = n;
            q.k = k;
            var w = cuda.modelopt.bf16Weight(0x9000, n, k);
            w.sk = 2; // exercise nativeMatmul + scatter fallback path on host without a live CUDA driver
            q.native = w;
            return q;
        }
    };

    const MockKit = struct {
        ys: u64 = 0x40000,
        ybf: u64 = 0x30000,
        runs: usize = 0,
        widens: usize = 0,
        last_w: u64 = 0,
        last_out: u64 = 0,
        pub fn table(self: *@This(), w: u64, out: u64) !struct { w: u64, out: u64 } {
            self.last_w = w;
            self.last_out = out;
            return .{ .w = w, .out = out };
        }
        pub fn runSide(self: *@This(), _: cuda.Stream, _: anytype, _: u64, _: usize) !void {
            self.runs += 1;
        }
        pub fn widen(self: *@This(), _: cuda.Stream, _: u64, _: u64, _: usize) !void {
            self.widens += 1;
        }
    };
    const MockGlue = struct {
        swiglus: usize = 0,
        scatters: usize = 0,
        pub fn sharedSwiGLU(self: *@This(), _: cuda.Stream, _: u64, _: u64, _: u64, _: usize, _: usize) !void {
            self.swiglus += 1;
        }
        pub fn sharedScatter(self: *@This(), _: cuda.Stream, _: u64, _: u64, _: usize, _: usize, _: usize) !void {
            self.scatters += 1;
        }
    };
    const MockKernels = struct {
        fitq: ?*MockKit = null,
        native_lane: cuda.qmmf.Lane = undefined,
        matmuls: usize = 0,
        pub fn nativeMatmul(self: *@This(), _: cuda.Stream, _: u64, _: usize, _: usize, _: cuda.qmmf.Weight, _: u64, _: u64, _: cuda.qmmf.Out) !void {
            self.matmuls += 1;
        }
    };
    const MockScratch = struct {
        side: ?Side = null,
        slots: usize = wt.slots,
        hidden: usize = dims,
        mixed: u64 = 0x1000,
        shared_gate: u64 = 0x2000,
        shared_up: u64 = 0x3000,
        shared_act: u64 = 0x4000,
        shared_out: u64 = 0x5000,
        native_part: u64 = 0x6000,
        y: u64 = 0x7000,
    };
    const MockPass = struct {
        s: *MockScratch,
        k: *MockKernels,
        tri: struct { own: ?*MockGlue },
        m: struct { tp2: ?*const u8 = null } = .{},
        hooks: struct { prompt: bool = false } = .{},
        stream: cuda.Stream = .{ .d = undefined, .handle = null },
    };

    const st: cuda.Stream = .{ .d = undefined, .handle = null };
    const Case = struct { gu: bool, dn: bool, keep_bf16: bool, want_mm: usize, want_fitq: usize, want_widen: usize, want_scatter: usize };
    const cases = [_]Case{
        .{ .gu = false, .dn = false, .keep_bf16 = false, .want_mm = 3, .want_fitq = 0, .want_widen = 0, .want_scatter = 1 },
        .{ .gu = false, .dn = true, .keep_bf16 = false, .want_mm = 2, .want_fitq = 1, .want_widen = 1, .want_scatter = 1 }, // Layer 20
        .{ .gu = false, .dn = true, .keep_bf16 = true, .want_mm = 2, .want_fitq = 1, .want_widen = 0, .want_scatter = 0 }, // Layer 20 TP2 masked_sum
        .{ .gu = true, .dn = false, .keep_bf16 = false, .want_mm = 1, .want_fitq = 1, .want_widen = 0, .want_scatter = 1 },
        .{ .gu = true, .dn = true, .keep_bf16 = false, .want_mm = 0, .want_fitq = 2, .want_widen = 1, .want_scatter = 1 },
        .{ .gu = true, .dn = true, .keep_bf16 = true, .want_mm = 0, .want_fitq = 2, .want_widen = 0, .want_scatter = 0 },
    };

    for (cases) |c| {
        var ne: mixed.Owned = undefined;
        @memset(std.mem.asBytes(&ne), 0);
        ne.world = 1;
        ne.rank = 0;
        ne.shared_part = .whole;
        ne.shared[0] = if (c.gu) mkFitq.f(0xB001, wt.moe_w, dims) else mkFitq.exact(wt.moe_w, dims);
        ne.shared[1] = if (c.gu) mkFitq.f(0xB002, wt.moe_w, dims) else mkFitq.exact(wt.moe_w, dims);
        ne.shared[2] = if (c.dn) mkFitq.f(0xB003, dims, wt.moe_w) else mkFitq.exact(dims, wt.moe_w);
        try t.expectEqual(c.gu or c.dn, hasFitqShared(&ne));

        var mk: MockKit = .{};
        var mg: MockGlue = .{};
        var k: MockKernels = .{ .fitq = &mk };
        @memset(std.mem.asBytes(&k.native_lane), 0);
        var sc: MockScratch = .{};
        var pass: MockPass = .{ .s = &sc, .k = &k, .tri = .{ .own = &mg } };
        try runWith(&pass, st, &ne, 4, c.keep_bf16);
        try t.expectEqual(c.want_mm, k.matmuls);
        try t.expectEqual(c.want_fitq, mk.runs);
        try t.expectEqual(c.want_widen, mk.widens);
        try t.expectEqual(c.want_scatter, mg.scatters);
        try t.expectEqual(@as(usize, 1), mg.swiglus);

        // Verify forkWith keeps (exact, FITQ) off the side stream when kit.ys == 0 or n > chunk_rows
        if (!c.gu and c.dn and !c.keep_bf16) {
            var dummy_drv: cuda.Driver = undefined;
            sc.side = .{
                .stream = .{ .d = &dummy_drv, .handle = null },
                .fork = .{ .d = &dummy_drv, .handle = null },
                .join = .{ .d = &dummy_drv, .handle = null },
            };
            mk.ys = 0;
            try t.expect((try forkWith(&pass, &ne, 4, false)) == null);
            mk.ys = 0x40000;
            try t.expect((try forkWith(&pass, &ne, fp.chunk_rows + 1, false)) == null);
            // Planted control: missing both fitq and native on shared[2] MUST fail with UnexpectedTensor
            ne.shared[2].fitq = null;
            ne.shared[2].native = null;
            try t.expectError(error.UnexpectedTensor, runWith(&pass, st, &ne, 4, false));
        }
    }
}
