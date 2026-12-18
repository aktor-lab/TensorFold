//! Drafted windows' passes (one GPU), the draft head's pieces and rollback replays (any rank) as CUDA graphs.
const std = @import("std");
const cuda = @import("cuda");
const parts = @import("cuda_batch_state.zig");
const wt = @import("cuda_prompt_wt.zig");
const stage_prof = @import("dfly2_stage_prof.zig");

// A key holds every host value its kernels take; uploads stay outside the graph (stageWindow); caches clear on realloc.

/// Graphs a cache holds at most; past it the cache starts over (finished sequences' graphs stay until then).
const max_graphs = 128;

/// Graphs a slot holds side by side at most, the least recently used one updated past them. Without the pending-row log
const max_ways = 4;

/// Host values a slot remembers having run without holding them (Slot.recent).
const max_recent = 8;

/// TF_FLASHNEXT_GRAPH_WAYS: graphs a slot holds, 1 through 4 (default 4); 1 is one graph a slot, updated on each new ke
pub fn waysSetting() usize {
    // the startup check refused every malformed value already, so a plain default stands here
    const v = @import("sys").environment.read(usize, "TF_FLASHNEXT_GRAPH_WAYS", max_ways) catch max_ways;
    return std.math.clamp(v, 1, max_ways);
}

var gens = std.atomic.Value(u64).init(1);

/// A sequence's or a draft's own number (Seq.gen, Draft.gen).
pub fn nextGen() u64 {
    return gens.fetchAdd(1, .monotonic);
}

/// TF_FLASHNEXT_GRAPH_REUSE (default on): keys hold no sequence number, so a lane's next stream on the same buffers
pub fn reuseSetting() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_GRAPH_REUSE", true) catch true;
}

/// What a key takes of a sequence's or draft's number: none while graphs are reused across streams.
fn genOf(gen: u64) u64 {
    return if (reuseSetting()) 0 else gen;
}

/// On by default (the same kernels, launched from a graph); TF_FLASHNEXT_WINDOW_GRAPH=0: every pass eagerly.
pub fn enabled() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_WINDOW_GRAPH", true) catch true;
}

/// TF_FLASHNEXT_SHARED_GRAPH_FLEX (default 1): staged shared verify graphs use fixed max-chunks (wt.nch),
pub fn sharedFlexOn() bool {
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_SHARED_GRAPH_FLEX", true) catch true;
}

/// Power-of-2 bucketed QSA score grid for staged shared graphs: 0 only when `cap` can never enter sparse QSA,
pub fn bucketScoreGrid(max_blocks: usize, nb: usize, cap: usize) usize {
    if (nb == 0 or cap / wt.index_ratio <= wt.index_top) return 0;
    const max_g = (nb + 255) / 256;
    const raw = @max((max_blocks + 255) / 256, 4);
    const pow = std.math.ceilPowerOfTwo(usize, raw) catch max_g;
    return @min(pow, max_g);
}

/// attnRows' host values for rows ending at `ends` in a `cap`-token cache: dense chunks, the score grid (0: none).
pub const Geometry = struct {
    chunks: u32,
    score_grid: u32,

    pub fn at(ends: usize, cap: usize) Geometry {
        const ratio = wt.index_ratio;
        const nb = parts.scoreStride(cap);
        const scored = ends / ratio > wt.index_top;
        return .{
            .chunks = @intCast((@min(ends, wt.dense_keys) + 511) / 512),
            .score_grid = if (scored) @intCast((@min(nb, (ends + ratio - 1) / ratio) + 63) / 64) else 0,
        };
    }
};

/// A key's two hashes: `shape` decides which kernels launch (the graph's slot), `moving` holds every other host value.
const Hash = struct {
    shape: std.hash.Wyhash = .init(0),
    moving: std.hash.Wyhash = .init(0),

    fn fixed(h: *Hash, v: u64) void {
        h.shape.update(std.mem.asBytes(&v));
    }

    /// Values a held graph takes in place (buffers, lengths, the sequence's number); whether each is 0 stays a shape.
    fn values(h: *Hash, vs: []const u64) void {
        for (vs) |v| {
            h.moving.update(std.mem.asBytes(&v));
            h.fixed(@intFromBool(v != 0));
        }
    }

    /// The length's host values: the score grid on or off launches other kernels, its size and the chunks do not.
    fn geometry(h: *Hash, g: Geometry) void {
        h.values(&[_]u64{ g.chunks, g.score_grid });
    }

    fn keep(h: *Hash, k: ?*const parts.Keep) void {
        const kept = k orelse return h.fixed(0);
        h.fixed(1);
        h.values(std.mem.bytesAsSlice(u64, std.mem.asBytes(kept)));
    }
};

/// Every buffer a pass takes from a sequence's tables (conv windows, states, caches, tail, page table) as one value.
pub fn pieces(seq: anytype) u64 {
    const S = switch (@typeInfo(@TypeOf(seq))) {
        .pointer => |p| p.child,
        else => @TypeOf(seq),
    };
    var d: Digest = .{};
    inline for (.{ "conv", "state", "kc", "vc", "ikc", "pooled" }) |f| {
        for (@field(seq, f)) |b| d.add(b.ptr);
    }
    const pg = if (@hasField(S, "pg")) seq.pg else seq.pg();
    for ([_]u64{ seq.tail.ptr, pg.pt, @bitCast(pg.ps), @as(u32, @bitCast(pg.ptok)) }) |v| d.add(v);
    return d.final();
}

/// Values hashed in blocks (one update a block, not one a value).
const Digest = struct {
    h: std.hash.Wyhash = .init(0),
    buf: [64]u64 = undefined,
    n: usize = 0,

    fn add(d: *Digest, v: u64) void {
        if (d.n == d.buf.len) {
            d.h.update(std.mem.sliceAsBytes(&d.buf));
            d.n = 0;
        }
        d.buf[d.n] = v;
        d.n += 1;
    }

    fn final(d: *Digest) u64 {
        d.h.update(std.mem.sliceAsBytes(d.buf[0..d.n]));
        return d.h.final();
    }
};

/// Pure-CPU fail-closed eligibility check for DFly2-QSA single-stream (`c = 1`) verify CUDA graphs.
/// Returns `null` when `hooks.dfly2` is absent OR satisfies every graph-safety invariant:
/// explicit opt-in (`graph_opt_in`), non-null device-position kernel (`capture_devpos_fn`),
/// non-prefill (`!last_only`), non-null capture buffers, `1 <= rows <= row_cap`, single `s.pos` tile
/// (`rows <= att_rows_cap`), and linear window (`tree_parents == null`).
pub fn dfly2WindowGraphBlockReason(hooks: parts.Hooks, rows: usize, att_rows_cap: usize) ?[]const u8 {
    const df2 = hooks.dfly2 orelse return null;
    if (!df2.graph_opt_in) return "dfly2_capture_hook_bypasses_window_graph";
    if (df2.last_only) return "dfly2_graph_blocked_last_only_prefill";
    const devpos_fn = df2.capture_devpos_fn orelse return "dfly2_graph_blocked_missing_devpos_kernel";
    if (devpos_fn.handle == null) return "dfly2_graph_blocked_missing_devpos_kernel";
    if (df2.topk_out == 0 or df2.counts_out == 0 or df2.hidden_out == 0) return "dfly2_graph_blocked_null_capture_buffer";
    if (rows == 0 or rows > df2.row_cap) return "dfly2_graph_blocked_row_cap_exceeded";
    if (rows > att_rows_cap) return "dfly2_graph_blocked_multi_tile";
    if (hooks.tree_parents != null) return "dfly2_graph_blocked_tree_unsupported";
    return null;
}

/// Pure-CPU fail-closed eligibility check for DFly2-QSA shared (`c > 1`) verify CUDA graphs.
pub fn dfly2SharedGraphBlockReason(dfly2: ?@import("dfly2_qsa_capture.zig").CaptureHook, rows: usize, att_rows_cap: usize) ?[]const u8 {
    const df2 = dfly2 orelse return null;
    if (!df2.graph_opt_in) return "dfly2_capture_hook_bypasses_shared_graph";
    if (df2.last_only) return "dfly2_shared_graph_blocked_last_only";
    const lanes_fn = df2.capture_lanes_fn orelse return "dfly2_shared_graph_blocked_missing_lanes_kernel";
    if (lanes_fn.handle == null) return "dfly2_shared_graph_blocked_missing_lanes_kernel";
    if (df2.topk_out == 0 or df2.counts_out == 0 or df2.hidden_out == 0) return "dfly2_shared_graph_blocked_null_capture_buffer";
    if (rows == 0 or rows > df2.row_cap) return "dfly2_shared_graph_blocked_row_cap_exceeded";
    if (rows > att_rows_cap) return "dfly2_shared_graph_blocked_multi_tile";
    return null;
}

/// A verify window's pass (Engine.forward): its rows and `hooks`' outputs, then the sequence's buffers and length.
pub const Key = struct {
    rows: u32,
    shape: u64,
    moving: u64,

    pub fn init(seq: anytype, pos0: usize, rows: usize, s: *const parts.Scratch, scores: u64, model: u64, hooks: parts.Hooks) Key {
        var h: Hash = .{};
        h.geometry(.at(pos0 + rows, seq.cap));
        h.values(&[_]u64{ genOf(seq.gen), seq.cap, pieces(seq), s.h, s.cap, scores, model, hooks.logits_out, hooks.streams, if (hooks.taps) |t| t.out else 0, hooks.head_pick, hooks.head_topk_buf, hooks.head_topk_k });
        h.fixed(@intFromBool(hooks.tree_parents != null));
        if (hooks.tree_parents != null) h.values(&[_]u64{s.tree_desc});
        h.keep(hooks.keep);
        if (hooks.tail) |tail| { // absent (the switch off): the key hashes as before
            h.fixed(1);
            const tv = tail.values();
            h.values(&tv);
        }
        if (hooks.dfly2) |df2| {
            h.fixed(1);
            h.fixed(@intFromBool(df2.graph_opt_in));
            h.fixed(@intFromBool(df2.capture_devpos_fn != null and df2.capture_devpos_fn.?.handle != null));
            const active_fn_ptr: u64 = if (df2.graph_opt_in)
                (if (df2.capture_devpos_fn) |f| @intFromPtr(f.handle) else 0)
            else
                @intFromPtr(df2.capture_fn.handle);
            h.values(&[_]u64{
                df2.topk_out,
                df2.counts_out,
                df2.hidden_out,
                df2.row_cap,
                @intFromBool(df2.last_only),
                s.pos,
                active_fn_ptr,
            });
        }
        return .{ .rows = @intCast(rows), .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

/// One piece of the draft head's pass (forwardHead): its rows, whether it is the last and scores, then its buffers.
pub const HeadKey = struct {
    rows: u32,
    last: bool,
    scores: bool,
    shape: u64,
    moving: u64,

    pub fn init(d: anytype, rows: usize, last: bool, scores: bool, input: u64, s: *const parts.Scratch, score_rows: u64) HeadKey {
        var h: Hash = .{};
        h.geometry(.at(d.len + rows, d.cap));
        h.values(&[_]u64{ d.gen, d.cap, d.kc.ptr, input, d.out.ptr, d.dlogits.ptr, s.h, s.cap, score_rows });
        return .{ .rows = @intCast(rows), .last = last, .scores = scores, .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

/// Several streams' drafted windows in one pass (Engine.windows): each lane's rows and outputs, then its buffers.
pub const SharedKey = struct {
    lanes: u32,
    rows: u32,
    /// The round's attention in one launch (cuda_batch_lanes.useAttn), other kernels than the per-lane ones.
    attn: bool,
    /// Per-lane GDN + PLE descriptors are device-staged so graphs replay across differing per-lane row splits/buffers.
    staged: bool = false,
    shape: u64,
    moving: u64,

    pub fn init(lanes: []const parts.Lane, s: *const parts.Scratch, scores: u64, model: u64, out: u64, taps: u64, head_pick: u64, head_topk_buf: u64, head_topk_k: u16, attn: bool, staged: bool) SharedKey {
        return initDfly2(lanes, s, scores, model, out, taps, null, head_pick, head_topk_buf, head_topk_k, attn, staged);
    }

    pub fn initDfly2(lanes: []const parts.Lane, s: *const parts.Scratch, scores: u64, model: u64, out: u64, taps: u64, dfly2: ?@import("dfly2_qsa_capture.zig").CaptureHook, head_pick: u64, head_topk_buf: u64, head_topk_k: u16, attn: bool, staged: bool) SharedKey {
        var h: Hash = .{};
        if (dfly2) |df2| {
            h.fixed(1);
            h.fixed(@intFromBool(df2.graph_opt_in));
            const fn_ptr: u64 = if (df2.capture_lanes_fn) |f| @intFromPtr(f.handle) else 0;
            h.values(&[_]u64{ df2.topk_out, df2.counts_out, df2.hidden_out, df2.row_cap, fn_ptr });
        } else {
            h.fixed(0);
        }
        var rows: usize = 0;
        if (staged) {
            const flex = sharedFlexOn();
            var max_chunks: usize = 0;
            var max_blocks: usize = 0;
            var max_cap: usize = 0;
            var max_rows: usize = 0;
            var has_keep = false;
            for (lanes) |l| {
                const ends = l.pos + l.rows;
                if (ends / wt.index_ratio > wt.index_top) {
                    const nb = parts.scoreStride(l.seq.cap);
                    max_blocks = @max(max_blocks, @min(nb, (ends + wt.index_ratio - 1) / wt.index_ratio));
                }
                max_chunks = @max(max_chunks, (@min(ends, wt.dense_keys) + 511) / 512);
                max_cap = @max(max_cap, l.seq.cap);
                max_rows = @max(max_rows, l.rows);
                if (!has_keep) if (l.keep) |kp| for (kp.layers) |lk| {
                    if (lk.proj != 0 or lk.hist != 0) {
                        has_keep = true;
                        break;
                    }
                };
                rows += l.rows;
            }
            const nb_max = parts.scoreStride(max_cap);
            const bl = @import("cuda_batch_lanes.zig");
            if (flex and lanes.len > 1) max_chunks = wt.nch else max_chunks = @max(max_chunks, 1);
            const score_grid: usize = if (flex) bucketScoreGrid(max_blocks, nb_max, max_cap) else if (max_blocks > 0) (max_blocks + 255) / 256 else 0;
            const row_cap: u64 = if (max_rows <= 8) 8 else if (max_rows <= 16) 16 else 32;
            const key_lanes: u32 = if (flex) bl.bucketLanes(lanes.len) else @intCast(lanes.len);
            h.fixed(@intFromBool(has_keep));
            h.fixed(row_cap);
            h.values(&[_]u64{ max_chunks, score_grid, nb_max, s.h, s.cap, scores, model, out, taps, head_pick, head_topk_buf, head_topk_k, s.lanes_tab, s.gdn_lanes_tab });
            return .{ .lanes = key_lanes, .rows = @intCast(rows), .attn = attn, .staged = true, .shape = h.shape.final(), .moving = h.moving.final() };
        }
        for (lanes) |l| {
            h.fixed(l.rows);
            h.geometry(.at(l.pos + l.rows, l.seq.cap));
            h.values(&[_]u64{ genOf(l.seq.gen), pieces(l.seq), l.seq.cap, l.streams, l.logits });
            h.keep(l.keep);
            rows += l.rows;
        }
        h.values(&[_]u64{ s.h, s.cap, scores, model, out, taps, head_pick, head_topk_buf, head_topk_k });
        return .{ .lanes = @intCast(lanes.len), .rows = @intCast(rows), .attn = attn, .staged = false, .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

/// A group of streams' draft-head pieces in one pass (Ops.headGroup): each lane's rows, then its buffers.
pub const HeadManyKey = struct {
    lanes: u32,
    rows: u32,
    scores: bool,
    shape: u64,
    moving: u64,

    pub fn init(ds: anytype, nexts: anytype, inputs: []const u64, total: usize, scores: bool, s: *const parts.Scratch, score_rows: u64) HeadManyKey {
        var h: Hash = .{};
        for (ds, nexts, inputs) |d, nx, input| {
            h.fixed(nx.len);
            h.geometry(.at(d.len + nx.len, d.cap));
            h.values(&[_]u64{ d.gen, d.kc.ptr, d.cap, input, d.out.ptr, d.dlogits.ptr });
        }
        h.values(&[_]u64{ s.h, s.cap, score_rows });
        return .{ .lanes = @intCast(ds.len), .rows = @intCast(total), .scores = scores, .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

/// A partial keep's replay over the DeltaNet layers (Ops.rollback): rows kept, then every buffer it touches.
pub const RollbackKey = struct {
    keep: u32,
    shape: u64,
    moving: u64,

    pub fn init(seq: anytype, d: anytype, keep: usize, s: *const parts.Scratch) RollbackKey {
        var h: Hash = .{};
        h.values(&[_]u64{ seq.gen, d.gen, seq.tail.ptr, d.saved.ptr, s.h, s.cap });
        for (seq.conv) |b| h.values(&[_]u64{b.ptr});
        for (seq.state) |b| h.values(&[_]u64{b.ptr});
        h.keep(&d.keep);
        return .{ .keep = @intCast(keep), .shape = h.shape.final(), .moving = h.moving.final() };
    }

    /// Device-staged winning-path tree rollback (`fn_gdn_front_path` + `fn_gdn_rows_path` + `fn_late_roll_path`):
    /// one constant CUDA graph across all `path.len` (reused across streams when `TF_FLASHNEXT_GRAPH_REUSE=1`).
    pub fn initTree(seq: anytype, d: anytype, s: *const parts.Scratch) RollbackKey {
        var h: Hash = .{};
        h.fixed(1);
        h.values(&[_]u64{ genOf(seq.gen), genOf(d.gen), seq.tail.ptr, d.saved.ptr, s.h, s.cap, s.tree_keep });
        for (seq.conv) |b| h.values(&[_]u64{b.ptr});
        for (seq.state) |b| h.values(&[_]u64{b.ptr});
        h.keep(&d.keep);
        return .{ .keep = 0x8000_0000, .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

/// Staged batched rollback replay over 1..16 lanes (roll.replayMany): one reusable graph per bucketed (row_cap, lanes).
pub const RollbackManyKey = struct {
    row_cap: u32,
    lanes: u32 = 16,
    shape: u64,
    moving: u64,

    pub fn init(row_cap: u32, nl: u32, n_linear: usize, heads_nk: u32, heads_nv: u32, layers_ptr: u64, s: *const parts.Scratch) RollbackManyKey {
        var h: Hash = .{};
        h.fixed(n_linear);
        h.fixed(heads_nk);
        h.fixed(heads_nv);
        h.values(&[_]u64{ layers_ptr, s.h, s.cap, s.gdn_lanes_tab });
        return .{ .row_cap = row_cap, .lanes = nl, .shape = h.shape.final(), .moving = h.moving.final() };
    }
};

/// A key without what moves between runs of one held graph (`moving`): the graph's slot.
pub fn slotOf(key: anytype) @TypeOf(key) {
    var slot = key;
    slot.moving = 0;
    return slot;
}

/// A pass's decision (cuda.step_graph.Action): its slot is the slot's number, its way the graph's place in the slot.
pub const Action = cuda.step_graph.Action;

pub fn Cache(comptime K: type) type {
    return struct {
        const Self = @This();
        /// A held graph, the whole key it was last recorded for and when it last ran (the cache's tick).
        const Held = struct { key: K, exec: cuda.graph.Exec, used: u64 };
        /// A slot's held graphs (slotOf: the same launches), up to `ways` of them for different host values, and the
        const Slot = struct {
            held: [max_ways]?Held = @splat(null),
            recent: [max_recent]u64 = @splat(0),
            next: usize = 0,

            /// Whether `moving` ran here lately without a graph of its own (0 marks an empty entry: a hash of 0 counts
            fn cameBack(sl: *const Slot, moving: u64) bool {
                return moving != 0 and std.mem.indexOfScalar(u64, &sl.recent, moving) != null;
            }

            fn remember(sl: *Slot, moving: u64) void {
                sl.recent[sl.next] = moving;
                sl.next = (sl.next + 1) % max_recent;
            }
        };
        /// Slots by number: the deciding rank's numbers, which the other rank's cache takes from its actions.
        slots: std.AutoHashMapUnmanaged(u32, Slot) = .empty,
        /// The deciding rank's number for each slot it captured (slotOf of a key).
        ids: std.AutoHashMapUnmanaged(K, u32) = .empty,
        /// Slot numbers are never reused, so an action never names a cleared slot's graphs.
        next_id: u32 = 1,
        /// Slots run once eagerly and are captured the second time (a one-off pass would never pay its capture back).
        seen: std.AutoHashMapUnmanaged(K, void) = .empty,
        /// Graphs held in all slots.
        held: usize = 0,
        tick: u64 = 0,
        captures: u64 = 0,
        replays: u64 = 0,
        /// Passes run eagerly (a new slot's first sighting, a full cache, a failed capture).
        eagers: u64 = 0,
        /// Held graphs re-recorded at a new length, for a new sequence or on other buffers and updated in place.
        updates: u64 = 0,
        /// The other rank: graphs recorded where the leader replayed (its own buffers moved where the leader's did not)
        mended: u64 = 0,
        /// Graphs a slot holds (TF_FLASHNEXT_GRAPH_WAYS), read at the first run (0: not yet).
        ways: usize = 0,
        /// TF_FLASHNEXT_GRAPH_REUSE, read at the first run (null: not yet); off: every new key fills a free way.
        reuse: ?bool = null,
        /// A capture failed: every later pass runs eagerly (logged once).
        off: bool = false,
        /// Exact execution outcome of the most recent `apply` call (replay/capture/update/eager/fallback).
        last_exec: stage_prof.VerifyExec = .{},

        pub fn clear(c: *Self, gpa: std.mem.Allocator) void {
            var it = c.slots.valueIterator();
            while (it.next()) |sl| for (&sl.held) |*h| if (h.*) |*x| x.exec.deinit();
            c.slots.clearAndFree(gpa);
            c.ids.clearAndFree(gpa);
            c.seen.clearAndFree(gpa);
            c.held = 0;
        }

        /// `pass.run()` (kernels only: its uploads already queued) as `key`'s graph, captured first when new.
        pub fn run(c: *Self, gpa: std.mem.Allocator, stream: cuda.Stream, key: K, pass: anytype) !void {
            return c.apply(gpa, stream, try c.decide(gpa, key), key, pass);
        }

        /// The policy for `key`: replay a held graph of its slot, capture it beside them, update the least recently
        pub fn decide(c: *Self, gpa: std.mem.Allocator, key: K) !Action {
            if (c.off) return .{};
            if (c.ways == 0) c.ways = waysSetting();
            if (c.reuse == null) c.reuse = reuseSetting();
            const slot = slotOf(key);
            if (c.ids.get(slot)) |id| {
                const sl = c.slots.getPtr(id) orelse return .{};
                var free: ?usize = null;
                var lru: ?usize = null;
                for (sl.held[0..c.ways], 0..) |h, i| {
                    if (h) |x| {
                        if (std.meta.eql(x.key, key)) return .{ .op = .replay, .slot = id, .way = @intCast(i) };
                        if (lru == null or x.used < sl.held[lru.?].?.used) lru = i;
                    } else if (free == null) free = i;
                }
                // values met before (the other set of a kept window's states): a graph of its own beside the others
                if (free != null and c.held < max_graphs and (!c.reuse.? or sl.cameBack(key.moving))) return .{ .op = .capture, .slot = id, .way = @intCast(free.?) };
                // the same pass at another length, sequence or lane: recorded again, the oldest graph updated in place
                const way = lru orelse return .{};
                // the key it held, met once: a way of its own if it comes back (Slot.recent)
                sl.remember(sl.held[way].?.key.moving);
                return .{ .op = .update, .slot = id, .way = @intCast(way) };
            }
            if (c.held >= max_graphs or c.seen.count() >= 4 * max_graphs) return .{ .clear = true };
            const eager_first = if (K == SharedKey) !(key.staged and key.lanes == 1 and @import("dflash.zig").overlapOptOn()) else if (K == RollbackManyKey) !(key.lanes == 1 and @import("dflash.zig").overlapOptOn()) else true;
            if (eager_first and !c.seen.contains(slot)) return .{};
            const id = c.next_id;
            c.next_id += 1;
            try c.ids.put(gpa, slot, id);
            return .{ .op = .capture, .slot = id };
        }

        /// `pass.run()` as `a` says, on this cache's slot `a.slot` and way `a.way`. A held graph recorded for another
        pub fn apply(c: *Self, gpa: std.mem.Allocator, stream: cuda.Stream, a: Action, key: K, pass: anytype) !void {
            if (a.clear) c.clear(gpa);
            if (c.off) {
                c.last_exec = .{ .mode = .fallback, .reason = "graph_cache_off_prior_capture_failure" };
                return pass.run();
            }
            if (a.op == .eager) {
                // a new slot's first sighting (the deciding rank's next sighting captures it)
                try c.seen.put(gpa, slotOf(key), {});
                c.eagers += 1;
                c.last_exec = .{ .mode = .eager, .reason = if (a.clear) "graph_cache_cleared_eager" else "graph_first_sighting_eager" };
                c.report();
                return pass.run();
            }
            if (a.way >= max_ways or a.slot == 0) return error.BadGraphAction;
            c.tick += 1;
            const got = try c.slots.getOrPut(gpa, a.slot);
            if (!got.found_existing) got.value_ptr.* = .{};
            const h = &got.value_ptr.held[a.way];
            if (h.*) |*x| {
                if (a.op == .replay and std.meta.eql(x.key, key)) {
                    x.used = c.tick;
                    c.replays += 1;
                    c.last_exec = .{ .mode = .graph_replay, .reason = "graph_cache_hit_replay" };
                    c.report();
                    return x.exec.launchOn(stream);
                }
                refresh(stream, pass, &x.exec) catch |err| return c.fail(err, pass);
                x.key = key;
                x.used = c.tick;
                if (a.op == .update) {
                    c.updates += 1;
                    c.last_exec = .{ .mode = .graph_update, .reason = "graph_key_changed_update" };
                } else {
                    c.mended += 1;
                    c.last_exec = .{ .mode = .graph_update, .reason = "graph_mended_update" };
                }
                c.report();
                return x.exec.launchOn(stream);
            }
            const exec = capture(stream, pass) catch |err| return c.fail(err, pass);
            h.* = .{ .key = key, .exec = exec, .used = c.tick };
            c.held += 1;
            c.captures += 1;
            if (a.op != .capture) c.mended += 1;
            c.last_exec = .{ .mode = .graph_capture, .reason = "graph_captured_and_launched" };
            c.report();
            return exec.launchOn(stream);
        }

        /// One line every 256 passes: what the cache did with them (the counts since the start).
        fn report(c: *const Self) void {
            const n = c.captures + c.updates + c.replays + c.eagers;
            if (n % 256 != 0) return;
            std.log.info("{s} graphs after {d} passes: {d} captured, {d} updated, {d} replayed, {d} eager, {d} mended, {d} held", .{ @typeName(K), n, c.captures, c.updates, c.replays, c.eagers, c.mended, c.held });
        }

        /// The stream is out of capture again: this pass eagerly, and the ones after it.
        fn fail(c: *Self, err: anyerror, pass: anytype) !void {
            std.log.warn("{s} graphs off: capture failed ({s}), eager from here", .{ @typeName(K), @errorName(err) });
            c.off = true;
            c.last_exec = .{ .mode = .fallback, .reason = "graph_capture_failed_fallback_eager" };
            return pass.run();
        }
    };
}

/// The engine's graph caches, one per kind of pass.
pub const Graphs = struct {
    window: Cache(Key) = .{},
    head: Cache(HeadKey) = .{},
    rollback: Cache(RollbackKey) = .{},
    rollback_many: Cache(RollbackManyKey) = .{},
    shared: Cache(SharedKey) = .{},
    head_many: Cache(HeadManyKey) = .{},
    halves: @import("cuda_tp2_halves_graph.zig").Cache = .{},

    pub fn clear(g: *Graphs, gpa: std.mem.Allocator) void {
        g.window.clear(gpa);
        g.head.clear(gpa);
        g.rollback.clear(gpa);
        g.rollback_many.clear(gpa);
        g.shared.clear(gpa);
        g.head_many.clear(gpa);
        g.halves.clear();
    }
};

/// The pass's kernels recorded into a graph, nothing launched; the stream left uncaptured.
fn record(stream: cuda.Stream, pass: anytype) !cuda.graph.Graph {
    try cuda.graph.beginCapture(stream, .thread_local);
    pass.run() catch |err| {
        if (cuda.graph.endCapture(stream)) |g| {
            var discarded = g;
            discarded.deinit();
        } else |_| {}
        return err;
    };
    return cuda.graph.endCapture(stream);
}

/// The pass's kernels captured and instantiated (uploaded to the device), nothing launched.
fn capture(stream: cuda.Stream, pass: anytype) !cuda.graph.Exec {
    var graph = try record(stream, pass);
    defer graph.deinit();
    var exec = try graph.instantiate();
    errdefer exec.deinit();
    try exec.upload(stream);
    return exec;
}

/// `exec` with the pass's values recorded now; a pass of other launches (another topology) gets a new executable.
fn refresh(stream: cuda.Stream, pass: anytype, exec: *cuda.graph.Exec) !void {
    var graph = try record(stream, pass);
    defer graph.deinit();
    if (try exec.update(graph) == .success) return;
    var fresh = try graph.instantiate();
    errdefer fresh.deinit();
    try fresh.upload(stream);
    exec.deinit();
    exec.* = fresh;
}

/// A window's uploads ahead of its pass: ids and positions, then its n-gram inputs (Pass.stageNgram) behind one fence.
pub fn stageWindow(p: anytype, ids: []const u32, pos0: usize) !void {
    const s = p.s;
    const n = ids.len;
    if (n == 0 or n > s.cap) return error.UnexpectedTensor;
    try s.ready();
    p.pos0 = pos0;
    const was = p.prepared;
    p.prepared = true;
    defer p.prepared = was;
    try p.stage(ids);
    try p.stageNgram(ids);
    try s.uploaded();
    p.staged = true;
}

/// A pass over a window whose uploads stageWindow queued: Pass.chunk launches its kernels alone.
pub fn Chunk(comptime P: type) type {
    return struct {
        p: *P,
        ids: []const u32,
        pos0: usize,

        pub fn run(r: @This()) !void {
            const tail = r.p.hooks.tail;
            if (tail) |t| try t.first(r.p.stream);
            try r.p.chunk(r.ids, r.pos0, null);
            if (tail) |t| try t.last(r.p.stream, r.p.s.ple_nrow);
        }
    };
}

test {
    _ = @import("cuda_window_graph_test.zig");
}
