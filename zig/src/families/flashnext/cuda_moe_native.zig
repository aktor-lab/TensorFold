//! The MoE pass's native experts: NVFP4 or block-FP8 pairs (whole experts a rank at --tp), shared on rank 0, rank sum.
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const mixed = @import("cuda_mixed_experts.zig");
const nvfp4_tile = @import("cuda_nvfp4_tile.zig");
const zs = @import("cuda_zero_slice.zig");
const shared = @import("cuda_batch_side.zig");
const exchange = @import("cuda_moe_exchange.zig");
const Kernels = @import("cuda_batch_kernels.zig").Kernels;
const fitq_experts = @import("cuda_fitq_experts.zig");


const experts_n = wt.experts_n;

/// moeBlockKeep's native layer: each routed pair's fp32 row into y [pairs, dims], the shared slot's on rank 0 (two
pub fn run(self: anytype, native: *const mixed.Owned, n: usize, pairs: usize, plan: cuda.grouped.Plan, xin_ready: bool, ep_ready: bool) !void {
    const s = self.s;
    const dims = s.hidden;
    if (native.tfq3) |*tl| {
        const tk = if (self.k.tfq3) |*t| t else return error.UnsupportedQuantization;
        const y_bytes = exchange.clearedRows(native.world, n) * s.slots * dims * 4;
        if (zs.clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_bytes, self.stream.handle), "cuMemsetD8Async");
        const side = try shared.fork(self, native, n);
        const sl: u32 = @intCast(s.slots);
        try tk.moe(self.stream, tl.layer, s.mixed, dims, s.picks, sl, s.y, sl, n, sl - 1, 0.0, 1, true);
        if (side != null) try shared.join(self, side, native, n) else try @import("cuda_shared_split.zig").run(self, native, n);
        return;
    }
    const owned = &native.experts;
    // the rank's experts and one skip id past them (the shared slot at world 1; every other rank's pick at --tp)
    const e = owned.count + 1;
    const skip: i32 = @intCast(owned.count);
    const picks = if (native.world == 1) s.picks else if (ep_ready) s.picks_ep else try ownPicks(self, s.picks, s.picks_ep, pairs, owned.first, owned.stride, owned.count);
    const y_rows = exchange.clearedRows(native.world, n);
    // Serving TP2 (non-exact, non-cols shared): fn_moe_sum_masked skips unowned routed slots via picks_ep and optional
    const masked_sum = if (self.m.tp2) |t|
        !t.exact and (owned.format == .fitq or owned.format == .nvfp4) and native.shared_part != .cols
    else
        false;
    const shared_bf16: u64 = if (masked_sum and native.shared_part == .whole and
        native.shared[2].fitq != null and native.shared[2].n == dims)
    blk: {
        const kit = self.k.fitq orelse break :blk 0;
        break :blk if (kit.ys != 0) kit.ys else kit.ybf;
    } else 0;
    // two cards (exact or cols shared): -0.0 in every slot, so the cross-card sum leaves each card's own values' bits
    if (self.m.tp2 != null) {
        if (!masked_sum) try @import("cuda_tp2.zig").clearY(self, y_rows);
    } else if (zs.clearsY(native.world, native.rank)) try self.stream.d.check(self.stream.d.api.cuMemsetD8Async(s.y, 0, y_rows * s.slots * dims * 4, self.stream.handle), "cuMemsetD8Async");
    const y_bf16 = self.moe_y_bf16 and native.world == 1 and owned.format == .fitq;
    const keep_sh_bf16 = shared_bf16 != 0 or y_bf16;
    const side = try shared.forkWith(self, native, n, keep_sh_bf16);
    switch (owned.format) {
        .nvfp4 => {
            const pt = nvfp4_tile.size(self.k, n);
            try self.k.router.route(self.stream, picks, pairs, e, pt, plan);
            const items = cuda.grouped.maxItems(pairs, e, pt);
            try nvfp4_tile.run(self.k, pt, self.stream, .up, .{ .x = s.mixed, .stride = dims, .slots = s.slots }, owned.view(), plan, s.moe_act, items, skip);
            try nvfp4_tile.run(self.k, pt, self.stream, .down_f32, .{ .x = s.moe_act, .stride = owned.width }, owned.view(), plan, s.y, items, skip);
        },
        .fp8g => try fp8(self.k, self.stream, s.picks, s.mixed, owned.view(), plan, pairs, n, s.y, s.moe_act, s.slots),
        .fitq => {
            const f = if (native.fitq) |*f| f else return error.UnsupportedQuantization;
            try fitq_experts.runWith(self.stream, self.k.router, f, s.mixed, n, picks, plan, s.y, xin_ready, y_bf16);
        },
        else => return error.UnsupportedQuantization,
    }
    // a FITQ shared expert runs on the kit (cuda_batch_side.run), never the native lanes cuda_shared_split launches;
    if (side != null or shared.hasFitqShared(native) or self.m.tp2 != null or keep_sh_bf16) try shared.joinWith(self, side, native, n, keep_sh_bf16) else try @import("cuda_shared_split.zig").run(self, native, n);
    if (native.world != 1) {
        if (self.m.tp2) |t| return @import("cuda_tp2.zig").expertSum(self, t, n, if (masked_sum) .{
            .picks_ep = picks,
            .skip = skip,
            .has_shared = native.shared_part.runs(),
            .shared_bf16 = shared_bf16,
        } else null);
        const collective = self.m.collective orelse return error.TensorParallelUnavailable;
        if (exchange.rowSplit(native.world, n)) return exchange.run(self, collective, n);
        try collective.sum(self.stream, s.y, pairs * dims);
    }
}

/// Off by default (measured ~1 % slower at 8 and 16 users with drafting off than the default fused path).
pub fn earlyOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return false;
}

/// Before the router: a FITQ layer's token-row producer forked onto the side stream (one GPU, not a prompt fill, earlyO
pub fn produceEarly(self: anytype, native: *const mixed.Owned, n: usize, plan: cuda.grouped.Plan) !?shared.Side {
    const s = self.s;
    const x = s.side orelse return null;
    const f = if (native.fitq) |*f| f else return null;
    if (!earlyOn() or native.experts.format != .fitq or native.world != 1 or self.hooks.prompt) return null;
    if (!try fitq_experts.producesInput(f, s.mixed, n, s.picks, plan, s.y)) return null;
    try x.fork.record(self.stream);
    try x.stream.wait(x.fork);
    try fitq_experts.produceEarly(x.stream, f, s.mixed, n, s.picks, plan, s.y);
    try x.join.record(x.stream);
    return x;
}

/// `picks` as this rank's expert ids into `out`: its own experts (`count` from `first`, `stride` apart) from 0, every
fn ownPicks(self: anytype, picks: u64, out: u64, pairs: usize, first: usize, stride: usize, count: usize) !u64 {
    var a: cuda.Args = .{};
    a.add(picks);
    a.add(out);
    if (stride == 1) {
        for ([_]usize{ pairs, first, count }) |v| a.add(@as(i32, @intCast(v)));
    } else for ([_]usize{ pairs, first, stride, count }) |v| a.add(@as(i32, @intCast(v)));
    try cuda.launch.launch(if (stride == 1) self.k.ep_picks else self.k.ep_picks_strided, .{ .grid = .{ .x = @intCast((pairs + 255) / 256) }, .block = .{ .x = 256 } }, self.stream, &a);
    return out;
}

/// Block-FP8 pairs (W8A16) at NVFP4's decode/prompt tile: `act` bf16, `out` fp32; the shared slot is skipped.
pub fn fp8(k: *const Kernels, stream: cuda.Stream, picks: u64, x: u64, layer: cuda.experts.Layer, plan: cuda.grouped.Plan, pairs: usize, n: usize, out: u64, act: u64, slot_n: usize) !void {
    if (layer.format != .fp8g) return error.UnsupportedQuantization;
    const e = experts_n + 1;
    const prompt = nvfp4_tile.size(k, n) != 16;
    const tile: usize = if (prompt) cuda.experts.promptTile(.fp8g) else 16;
    try k.router.route(stream, picks, pairs, e, tile, plan);
    const items = cuda.grouped.maxItems(pairs, e, tile);
    try k.fp8.run(stream, .up, .{ .x = x, .stride = layer.dims, .slots = slot_n }, layer, plan, prompt, act, items, experts_n);
    try k.fp8.run(stream, .down_f32, .{ .x = act, .stride = layer.width }, layer, plan, prompt, out, items, experts_n);
}
