//! Flash-Next's routed experts from a FITQ folder: records on the card, the layer's device tables and the MoE call.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const fm = @import("cuda_fitq_matrix.zig");
const mixed = @import("cuda_mixed_experts.zig");
const offload_mod = @import("cuda_fitq_offload.zig");

const moe = cuda.fitq.moe;

/// Every layer's launches: the A8 kernels (the dense lane's), the experts' kernels and one scratch up to `cap` rows.
pub const Kit = struct {
    slots: u32 = wt.slots,
    count: u32 = wt.experts_n,
    width: u32 = wt.moe_w,
    hidden: u32 = wt.dims,
    fq: *const cuda.fitq.Kernels,
    experts: moe.Experts,
    /// prepare()'s scratch: none until the pass knows its rows
    work: ?moe.Work = null,
    /// Phase 1 sm_120 GPU<->CPU expert offload pool (null when TF_FITQ_EXPERT_OFFLOAD=0 -> 0% overhead).
    offload_pool: ?*offload_mod.Pool = null,

    pub fn init(d: *const cuda.Driver, fq: *const cuda.fitq.Kernels) !Kit {
        return .{ .fq = fq, .experts = try moe.Experts.load(d) };
    }

    /// The scratch for calls up to `cap` rows, allocated again (outside any graph: a captured call holds the last one).
    pub fn prepare(k: *Kit, d: *const cuda.Driver, cap: usize) !void {
        const w = try moe.Work.init(d, @intCast(cap), k.slots, k.count, k.width, k.hidden);
        if (k.work) |*old| old.free();
        k.work = w;
    }

    pub fn deinit(k: *Kit) void {
        if (k.offload_pool) |p| {
            p.deinit();
            k.offload_pool = null;
        }
        if (k.work) |*w| w.free();
        k.experts.unload();
    }
};

/// One layer's routed experts: their device tables (the matrices are the Uploads') and the kit that runs them.
pub const Layer = struct {
    owned: moe.Owned,
    kit: *const Kit,
    /// Optional Phase 1 sm_120 expert offload state (null when offload is OFF -> full-VRAM path untouched).
    offload: ?*offload_mod.Layer = null,

    pub fn free(l: *Layer) void {
        if (l.offload) |o| {
            o.deinit();
            l.offload = null;
        }
        l.owned.free();
    }
};

fn refuse(prefix: []const u8, comptime what: []const u8, args: anytype) error{UnexpectedTensor} {
    std.log.warn("FITQ experts {s}: " ++ what, .{prefix} ++ args);
    return error.UnexpectedTensor;
}

fn name(buf: []u8, prefix: []const u8, e: usize, part: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}.experts.{d}.{s}", .{ prefix, e, part });
}

/// The layer's `count` experts under `prefix` admitted without a card: experts.E.gate_up [2 width, dims] and .down,
pub fn admit(store: anytype, prefix: []const u8, count: usize, width: usize, dims: usize) !void {
    var buf: [256]u8 = undefined;
    var first: [2]fm.Admitted = undefined;
    var shared_sign: [256]u8 = undefined;
    var shared_len: usize = 0;
    for (0..count) |e| {
        const got = [2]fm.Admitted{ try fm.admit(store, try name(&buf, prefix, e, "gate_up"), 2 * width, dims), try fm.admit(store, try name(&buf, prefix, e, "down"), dims, width) };
        if (e == 0) {
            first = got;
            if (got[0].r.sign_in) |sn| {
                if (sn.len > shared_sign.len) return refuse(prefix, "sign record name {s} too long", .{sn});
                @memcpy(shared_sign[0..sn.len], sn);
                shared_len = sn.len;
            }
        }
        for (got, first, [_][]const u8{ "gate_up", "down" }) |g, f, kind| if (g.r.rot_in != f.r.rot_in)
            return refuse(prefix, "expert {d}'s {s} is at block {d}, expert 0's at block {d}", .{ e, kind, g.r.rot_in, f.r.rot_in });
        const sn = got[0].r.sign_in orelse "";
        if (!std.mem.eql(u8, sn, shared_sign[0..shared_len]))
            return refuse(prefix, "expert {d}'s gate_up reads input signs {s}, expert 0's {s}: one producer serves the layer", .{ e, sn, shared_sign[0..shared_len] });
    }
}

/// The experts a rank holds of a layer of `count` at `world` ranks: every `world`-th id from `rank` (two cards: even id
pub const Owned = struct {
    first: usize,
    stride: usize,
    count: usize,

    pub fn of(count: usize, world: usize, rank: usize) !Owned {
        if (world == 0 or rank >= world or count % world != 0) return error.UnevenExpertSplit;
        return .{ .first = rank, .stride = world, .count = count / world };
    }

    /// The global id of local expert `i`.
    pub fn id(o: Owned, i: usize) usize {
        return o.first + o.stride * i;
    }
};

/// The layer's experts on the card (admit() first: every expert of the layer, on every rank), the rank's `own` of them
pub fn load(gpa: std.mem.Allocator, u: *fm.Uploads, kit: *const Kit, store: anytype, prefix: []const u8, count: usize, width: usize, dims: usize, own: Owned) !Layer {
    return loadAt(gpa, u, kit, store, prefix, 0, count, width, dims, own);
}

/// As load(), with explicit `layer_idx` for Phase 1 sm_120 expert offload profile warm-pinning and telemetry.
pub fn loadAt(gpa: std.mem.Allocator, u: *fm.Uploads, kit: *const Kit, store: anytype, prefix: []const u8, layer_idx: usize, count: usize, width: usize, dims: usize, own: Owned) !Layer {
    if (kit.offload_pool) |pool| {
        return offload_mod.loadLayer(gpa, u, kit, pool, store, prefix, @intCast(layer_idx), count, width, dims, own);
    }
    try admit(store, prefix, count, width, dims);
    const local = own.count;
    const ms = try gpa.alloc(cuda.fitq.Matrix, 2 * local);
    defer gpa.free(ms);
    const signs = try gpa.alloc(u64, 2 * local);
    defer gpa.free(signs);
    var buf: [256]u8 = undefined;
    for (0..local) |i| {
        const e = own.id(i);
        const gu = try fm.upload(u, store, try name(&buf, prefix, e, "gate_up"), 2 * width, dims);
        const dn = try fm.upload(u, store, try name(&buf, prefix, e, "down"), dims, width);
        ms[i] = gu.m;
        signs[i] = gu.isign;
        ms[local + i] = dn.m;
        signs[local + i] = dn.isign;
    }
    var owned = try moe.Owned.init(u.d, u.stream, gpa, ms[0..local], signs[0..local], ms[local..], signs[local..]);
    owned.layer.ranks = @intCast(own.stride);
    return .{ .owned = owned, .kit = kit };
}

/// moe_native's value for a FITQ layer: the rank's routed experts (format .fitq; at two ranks every second id, picked
pub fn native(gpa: std.mem.Allocator, d: *const cuda.Driver, u: *fm.Uploads, kit: *const Kit, store: anytype, prefix: []const u8, world: usize, rank: usize, shared: [3]wt.Q4, part: @import("cuda_shared_plan.zig").Part) !mixed.Owned {
    return nativeAt(gpa, d, u, kit, store, prefix, 0, world, rank, shared, part);
}

/// As native(), with explicit decoder `layer_idx`.
pub fn nativeAt(gpa: std.mem.Allocator, d: *const cuda.Driver, u: *fm.Uploads, kit: *const Kit, store: anytype, prefix: []const u8, layer_idx: usize, world: usize, rank: usize, shared: [3]wt.Q4, part: @import("cuda_shared_plan.zig").Part) !mixed.Owned {
    if (world != 1 and world != 2) return refuse(prefix, "unsupported --tp {d}", .{world});
    const own = Owned.of(kit.count, world, rank) catch return refuse(prefix, "--tp {d} rank {d}: {d} experts do not split evenly", .{ world, rank, kit.count });
    const none: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0, .borrowed = true };
    const layer = try loadAt(gpa, u, kit, store, prefix, layer_idx, kit.count, kit.width, kit.hidden, own);
    return .{
        .experts = .{ .up = none, .down = none, .up_scale = none, .down_scale = none, .width = kit.width, .dims = kit.hidden, .count = own.count, .first = own.first, .stride = own.stride, .format = .fitq },
        .shared = shared,
        .shared_part = part,
        .shared_width = kit.width,
        .rank = rank,
        .world = world,
        .fitq = layer,
    };
}

/// moeBlockKeep's FITQ layer: `n` rows of x routed at smem-capped tileFor (16 decode, 64/128/256 prompt).
pub fn run(s: cuda.Stream, router: cuda.grouped.Router, l: *const Layer, x: u64, n: usize, picks: u64, plan: cuda.grouped.Plan, y: u64, xin_ready: bool) !void {
    return runWith(s, router, l, x, n, picks, plan, y, xin_ready, false);
}

pub fn runWith(s: cuda.Stream, router: cuda.grouped.Router, l: *const Layer, x: u64, n: usize, picks: u64, plan: cuda.grouped.Plan, y: u64, xin_ready: bool, y_bf16: bool) !void {
    if (l.offload) |o| return o.runWith(s, router, l, x, n, picks, plan, y, xin_ready, y_bf16);
    const lay = l.owned.layer;
    const t = moe.capTileForSmem(moe.tileFor(lay, n, l.kit.slots), l.kit.fq.smem_optin);
    if (!moe.plansItself(lay, n, l.kit.slots)) try router.route(s, picks, n * l.kit.slots, lay.experts + 1, t, plan);
    var c = call(l, x, n, picks, plan, y);
    c.xin_ready = xin_ready;
    c.y_bf16 = y_bf16;
    try l.kit.experts.run(l.kit.fq, s, lay, try work(l), c);
}

/// Whether run() makes this call's token rows with a launch of its own (every call but a fed one, whose gate_up makes
pub fn producesInput(l: *const Layer, x: u64, n: usize, picks: u64, plan: cuda.grouped.Plan, y: u64) !bool {
    return moe.Experts.producesInput(l.owned.layer, try work(l), call(l, x, n, picks, plan, y));
}

/// run()'s token-row producer on `s` (the same launch: it reads x alone, no plan or picks), for run() with xin_ready
pub fn produceEarly(s: cuda.Stream, l: *const Layer, x: u64, n: usize, picks: u64, plan: cuda.grouped.Plan, y: u64) !void {
    try moe.Experts.produceInput(l.kit.fq, s, l.owned.layer, try work(l), call(l, x, n, picks, plan, y));
}

fn call(l: *const Layer, x: u64, n: usize, picks: u64, plan: cuda.grouped.Plan, y: u64) moe.Call {
    return .{ .x = x, .ldx = l.owned.layer.dims, .rows = @intCast(n), .topk = l.kit.slots - 1, .picks = picks, .plan = plan, .y = y, .ldy = l.owned.layer.dims };
}

fn work(l: *const Layer) !*const moe.Work {
    return if (l.kit.work) |*w| w else error.FitqExpertsUnprepared;
}

test {
    _ = @import("cuda_fitq_experts_test.zig");
    _ = @import("cuda_fitq_offload.zig");
}
