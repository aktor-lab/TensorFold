//! Flash Next's MTP drafts on CUDA (Python qwen4_exp/cuda/mtp.py): the head, its draft chains and verify windows.

const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const wt = @import("cuda_prompt_wt.zig");
const load = @import("cuda_prompt_load.zig");
const batch = @import("cuda_batch.zig");
const prompt = @import("cuda_prompt.zig");
const gdn = @import("cuda_gdn.zig");
const engine_widths = @import("cuda_widths.zig");
const mtp_bytes = @import("cuda_mtp_bytes.zig");
const fitq_load = @import("cuda_fitq_load.zig");

const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;
const vocab = wt.vocab;
const eps = wt.eps;
const layers_n = wt.layers_n;
const linear_n = wt.linear_n;
const state_n = wt.state_n;
const out_sk = wt.out_sk;
const kv_heads = wt.kv_heads;
const head_dim = wt.head_dim;
const index_dim = wt.index_dim;
const ple_tail_n = wt.ple_tail_n;
const Q4 = wt.Q4;
const HcW = wt.HcW;

pub const Sampling = lanes.sampling.Sampling;

/// Drafts an MTP chain holds at most beside its pending token.
pub const max_chain: usize = 15;
/// Preserve the existing recipe unless an explicit depth is selected.
pub const default_depth: usize = 6;
/// A greedy stream's chain at most (TF_FLASHNEXT_DRAFTS_GREEDY): greedy drafts land more often, so a deeper chain pays.
pub const default_depth_greedy: usize = 8;

/// A drafted stream's first token is sent before its first drafts are asked (core/lanes/open_first.zig).
pub fn firstEarly() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_FIRST_EARLY", true) catch true;
}

/// The chain a stream drafts at most: `greedy` for greedy streams (no sampling or temperature 0), else `depth`.
pub fn depthFor(sm: ?Sampling, depth: usize, greedy: usize) usize {
    return if (isSampled(sm)) depth else greedy;
}
/// The chain's stop rule (Stop): the running product of the drafts' probabilities at 0.4; 0.6 per draft before it.
pub const default_confidence: f64 = -0.4;

/// TF_FLASHNEXT_CONFIDENCE c > 0: a later draft only at or above c; c < 0: while p1 * ... * pj >= -c; 0: every draft.
pub const Stop = struct {
    c: f64,
    product: f64 = 1.0,

    /// Whether draft j (0-based) with probability `p` is proposed, and whether the chain may go on.
    pub fn take(s: *Stop, j: usize, p: f64) struct { propose: bool, more: bool } {
        if (s.c > 0) {
            const low = p < s.c;
            if (low and j > 0) return .{ .propose = false, .more = false };
            return .{ .propose = true, .more = !low };
        }
        if (s.c < 0) {
            s.product *= p;
            // below the line it ends the chain: no later product can reach it again
            if (s.product < -s.c) return .{ .propose = j == 0, .more = false };
        }
        return .{ .propose = true, .more = true };
    }
};

test "the stop rule: per draft above zero, the running product below it, every draft at zero" {
    var per: Stop = .{ .c = 0.6 };
    try std.testing.expect(per.take(0, 0.5).propose and !per.take(0, 0.5).more);
    try std.testing.expect(!per.take(1, 0.5).propose);
    var prod: Stop = .{ .c = -0.4 };
    try std.testing.expect(prod.take(0, 0.8).more); // 0.8
    try std.testing.expect(prod.take(1, 0.6).more); // 0.48
    const t = prod.take(2, 0.8); // 0.384: below 0.4
    try std.testing.expect(!t.propose and !t.more);
    var all: Stop = .{ .c = 0 };
    try std.testing.expect(all.take(5, 0.01).propose and all.take(6, 0.01).more);
}
/// A verify window's rows at most: a window's rows are the pending-row log's, and that log holds this many.
pub const max_rows: usize = batch.late_rows;
/// The verify window's rows a load serves before the boot check proves more: the width the engine ships.
pub const base_rows: usize = 32;
/// A lone greedy stream's widest copy window (its prompt's own text drafted): `wideCopies` grants it at load. Its scores go
/// to the shared rounds' slab, so a stream's own scores, host rows and the pending-row log keep `base_rows`.
pub const wide_rows: usize = 128;
/// The window a lone stream's copy may fill via shared wide buffers (cuda_mtp_wide.zig) on loads that keep `buffer_rows` at `base_rows` (GB10).
pub var lone_rows: usize = base_rows;
pub const Wide = @import("cuda_mtp_wide.zig").Wide;
/// The rows a load's window buffers hold: `max_rows` for a load whose boot check runs, else `base_rows`.
pub var buffer_rows: usize = base_rows;
/// The window a load serves: the boot check's largest row-exact width past `base_rows`, else `base_rows`.
pub var served_rows: usize = base_rows;

pub fn window() usize {
    return served_rows;
}

pub fn bufferRows() usize {
    return buffer_rows;
}

/// The rows a load's window buffers hold: the pending-row log's `max_rows` only when its boot check runs.
pub fn bufferWidth(check_runs: bool) usize {
    return if (check_runs) max_rows else base_rows;
}

/// Sizes every window buffer a load makes from here on, the check's own first: set before any is sized.
pub fn sizeWindow(check_runs: bool) void {
    buffer_rows = bufferWidth(check_runs);
}

/// Sizes and serves a lone stream's copy window of `rows` (set before any buffer is sized; `base_rows`: the shipped one).
pub fn widen(rows: usize) void {
    buffer_rows = @min(@max(rows, base_rows), wide_rows);
    served_rows = buffer_rows;
}

/// The rows a stream's own score buffers hold: never past the pending-row log's.
pub fn scoreRows(rows: usize) usize {
    return if (rows > max_rows) base_rows else rows;
}

/// Whether a load's lone stream copies up to `wide_rows`: one Qwen4 card of sm_120 with 80 SMs or more, one slot, DFlash2.
pub fn wideCopies(qwen: bool, tp: usize, slots: u32, drafter: bool, capability: u32, sms: u32) bool {
    return qwen and tp == 1 and slots <= 1 and drafter and capability == 120 and sms >= 80;
}

/// Whether a load's lone stream copies up to `wide_rows` using one shared buffer set (cuda_mtp_wide.zig): one Qwen4 GB10 (sm_121) with DFlash2.
pub fn wideCopiesShared(qwen: bool, tp: usize, drafter: bool, capability: u32) bool {
    return qwen and tp == 1 and drafter and capability == 121;
}

/// Sets the window a load serves from the boot check's outcome (null: it did not run, or it failed).
pub fn serveWindow(check_on: bool, proved: ?usize) void {
    served_rows = servedWidth(check_on, proved);
}

/// The width a load serves: a run past `base_rows` only when the boot check ran and proved it, within the buffers.
pub fn servedWidth(check_on: bool, proved: ?usize) usize {
    if (!check_on) return base_rows;
    const run = proved orelse return base_rows;
    return @min(@max(run, base_rows), buffer_rows);
}

/// Whether a verify window of `n` rows is served: one row to the served window's, the engine's one bound.
pub fn rowsOk(n: usize) bool {
    return n >= 1 and n <= served_rows;
}

/// The boot check's widths and the window it measures them in: every width the buffers hold, served meanwhile.
pub fn probeWidths(rows: *[max_rows]usize) usize {
    served_rows = buffer_rows; // the sweep measures every width its own draft holds, so it serves them all
    for (rows[0..buffer_rows], 0..) |*w, i| w.* = i + 1;
    return buffer_rows;
}

/// A drafting round's rows at most: a shared verify's (TF_FLASHNEXT_WINDOW_ROWS lowers it; 0: each alone).
pub const round_rows: usize = 128;
/// qmm.split_for(2560, 2560): fc_embedding and fc_hidden sum K in four slices, in order.
pub const fc_sk: usize = 4;
/// Head rows one launch takes at most (a prompt's rows go through in pieces).
pub const piece_rows: usize = 256;

/// Whether prefill retains only the head's caches and skips unread proposals (default off).
pub fn prefillLean() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_PREFILL_MTP_LEAN", false) catch false;
}
/// Normed-stream partial sums a row (cuda_batch.zig's pss_n).
pub const pss_n = (dims / 256) * streams;
pub const conv_bytes = (gdn.taps - 1) * gdn.conv_dim * 2;
pub const proj_bytes = gdn.proj_width * 2;

const core = @import("core");
const proposal = core.proposal_vocab;

fn cint(v: usize) c_int {
    return @intCast(v);
}

/// The draft vocabulary's ids, sorted (Python draft_token_ids("default")): column j of the draft head is ids[j].
pub fn draftIds(gpa: std.mem.Allocator) ![]u32 {
    return proposal.legacy.ids(gpa, @import("proposal_table.zig").text, .{ .vocab = vocab, .skip_past_vocab = true, .delimiters = " \t\r\n," });
}

// ---- sampling ------------------------------------------------------------------------------------------------------

pub fn promote(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// A row's first maximum (argmax's choice): its column.
pub fn argmaxRow(row: []const u16) usize {
    var best = promote(row[0]);
    var at: usize = 0;
    for (row[1..], 1..) |b, i| {
        const v = promote(b);
        if (v > best) {
            best = v;
            at = i;
        }
    }
    return at;
}

/// Structured output: every token whose bit is clear in `bits` (token i in word i / 32) scores bf16 -inf.
pub fn maskRow(row: []u16, bits: []const u32) void {
    for (row, 0..) |*v, i| {
        if (i / 32 >= bits.len or (bits[i / 32] >> @intCast(i % 32)) & 1 == 0) v.* = 0xFF80;
    }
}

/// The keyed draw over one bf16 score row, column j being token ids[j] (or j), as lanes.sampling.choose draws.
pub fn drawRow(gpa: std.mem.Allocator, row: []const u16, ids: ?[]const u32, position: u64, sm: ?Sampling) !u32 {
    const id = struct {
        fn of(map: ?[]const u32, col: usize) u64 {
            return if (map) |m| m[col] else col;
        }
    }.of;
    const s = sm orelse return @intCast(id(ids, argmaxRow(row)));
    if (s.temperature <= 0) return @intCast(id(ids, argmaxRow(row)));
    const n = row.len;
    const k = if (s.top_k == 0 or s.top_k >= n) n else @as(usize, s.top_k);
    // a top_p cut over every column: the full sort's order counted from the bf16 keys (lanes.sampling_wide)
    if (k == n) if (try lanes.sampling_wide.choose(gpa, row, if (ids) |m| m[0..n] else null, position, s)) |token| return @intCast(token);
    const vals = try gpa.alloc(f64, k);
    defer gpa.free(vals);
    const keys = try gpa.alloc(u64, k);
    defer gpa.free(keys);
    if (k == n) {
        for (vals, keys, row, 0..) |*v, *key, b, col| {
            v.* = promote(b);
            key.* = id(ids, col);
        }
    } else {
        // the k best columns, best first; a later column with an equal value ranks below (the id order)
        const top_v = try gpa.alloc(f32, k);
        defer gpa.free(top_v);
        const top_c = try gpa.alloc(usize, k);
        defer gpa.free(top_c);
        var held: usize = 0;
        for (row, 0..) |b, col| {
            const v = promote(b);
            if (held == k and !(v > top_v[k - 1])) continue;
            var at: usize = if (held < k) held else k - 1;
            if (held < k) held += 1;
            while (at > 0 and v > top_v[at - 1]) : (at -= 1) {
                top_v[at] = top_v[at - 1];
                top_c[at] = top_c[at - 1];
            }
            top_v[at] = v;
            top_c[at] = col;
        }
        for (vals, keys, top_v, top_c) |*v, *key, tv, c| {
            v.* = tv;
            key.* = id(ids, c);
        }
    }
    return @intCast(try lanes.sampling.choose(gpa, vals, keys, position, s));
}

/// Whether a stream's rule draws its drafts (a temperature above zero) rather than taking each row's best column.
pub fn isSampled(sm: ?Sampling) bool {
    return if (sm) |s| s.temperature > 0 else false;
}

/// A draft drawn from a downloaded score row (column j is token ids[j]) and its probability under the row's lse.
pub fn drawPick(gpa: std.mem.Allocator, row: []const u16, ids: []const u32, lse: f32, position: u64, sm: ?Sampling) !Pick {
    const tok = try drawRow(gpa, row, ids, position, sm);
    const col = std.sort.binarySearch(u32, ids, tok, struct {
        fn order(t: u32, x: u32) std.math.Order {
            return std.math.order(t, x);
        }
    }.order) orelse return .{ .token = tok, .prob = 0 };
    return .{ .token = tok, .prob = @exp(@as(f64, promote(row[col])) - @as(f64, lse)) };
}

// ---- the head's weights --------------------------------------------------------------------------------------------

pub const Head = struct {
    gpa: std.mem.Allocator,
    /// The engine whose store, kits and (FITQ) head this one shares.
    e: *prompt.Engine,
    norm_e: cuda.DeviceBuffer, // [D] fp32
    norm_h: cuda.DeviceBuffer, // [S D] fp32
    fc_e: Q4,
    fc_h: Q4,
    layer: load.Layer,
    mixer: HcW,
    /// lm_head's rows at `ids`, in their order; a FITQ engine's own head (every id), borrowed (`shared`).
    draft: Q4,
    shared: bool,
    ids: []const u32,
    artifact: proposal.Artifact,
    service: lanes.proposal_head.Service,
    module: cuda.Module,
    best_fn: cuda.Function,
    /// fn_row_best_max then fn_row_best_sum, the same bytes as best_fn over several CTAs a row (splitParts: when).
    best_split: ?[2]cuda.Function,
    draw_batch: @import("cuda_draw_batch.zig").Batch,
    topk_fn: cuda.Function, // fn_row_topk: a row's top_k candidates as drawRow ranks them (cuda_mtp_draw.zig)
    /// The MTP layer's own weights (norms, fc, mixer, layer) are on the device; false: the head only draws (--drafter).
    weights: bool,

    /// The head from the engine's open store (no second open of the folder) through its kits; FITQ records via uploads.
    pub fn init(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: *cuda.Stream, e: *prompt.Engine, weights: bool) !*Head {
        const batch_on = try @import("cuda_draw_batch.zig").enabled();
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        const store = &e.store;
        // what the head read leaves as the trunk's load left it: no stage, borrowed plane or open shard while serving
        defer store.loaded();
        defer if (e.fitq) |k| k.up.dropStage();
        var buf: [160]u8 = undefined;
        if (weights and e.fitq != null) {
            if (store.isQwen4Moe()) try fitq_load.admitHeadFor(fitq_load.qwen4, store, &buf) else try fitq_load.admitHead(store, &buf);
        }
        const h = try gpa.create(Head);
        errdefer gpa.destroy(h);
        h.gpa = gpa;
        h.e = e;
        h.weights = weights;
        if (weights) try h.loadWeights(driver, stream);
        errdefer if (weights) h.freeWeights();
        // a FITQ folder drafts with the trunk's head over every id (no draft rows to extract or upload)
        h.shared = e.fitq != null;
        if (h.shared) {
            const ids = try gpa.alloc(u32, vocab);
            defer gpa.free(ids);
            for (ids, 0..) |*id, i| id.* = @intCast(i);
            h.artifact = try proposal.legacy.artifact(gpa, ids, .{ .vocab = vocab, .hidden = @intCast(e.heads.hidden()), .format = "fitq", .group = 0, .scale_recipe = "the trunk's head, shared" });
            errdefer h.artifact.deinit();
            h.ids = h.artifact.ids();
            h.service = try lanes.proposal_head.Service.legacy(gpa, &h.artifact);
            h.draft = e.head_q;
        } else {
            const ids = try draftIds(gpa);
            defer gpa.free(ids);
            const head_load = @import("cuda_mtp_load.zig");
            const role = try head_load.mode();
            const head_t = try store.tensor("language_model.lm_head.weight");
            const dense_head = head_t.dtype == .bf16 or (head_t.dtype == .u32 and head_t.rank == 2 and head_t.dim(1) == dims / 4);
            h.artifact = try proposal.legacy.artifact(gpa, ids, .{ .vocab = vocab, .hidden = dims, .format = if (dense_head) "bf16" else "affine4", .group = if (dense_head) 0 else 32, .scale_recipe = if (dense_head) @tagName(role) else "stored affine4 group32" });
            errdefer h.artifact.deinit();
            h.ids = h.artifact.ids();
            h.service = try lanes.proposal_head.Service.legacy(gpa, &h.artifact);
            h.draft = try head_load.draft(gpa, driver, store, &h.artifact, role);
        }
        errdefer h.artifact.deinit();
        errdefer if (!h.shared) h.draft.free();
        h.module = try cuda.Module.load(driver, cuda.kernels.flashnext_mtp);
        errdefer h.module.unload();
        h.best_fn = try h.module.function("fn_row_best");
        h.best_split = .{ try h.module.function("fn_row_best_max"), try h.module.function("fn_row_best_sum") };
        h.topk_fn = try h.module.function("fn_row_topk");
        h.draw_batch = try @import("cuda_draw_batch.zig").Batch.init(gpa, driver, batch_on, h.ids.len);
        errdefer h.draw_batch.deinit(gpa);
        if (weights) try e.planHead(.{ .layer = &h.layer, .mixer = h.mixer, .fc_e = h.fc_e, .fc_h = h.fc_h });
        return h;
    }

    /// The MTP layer's norms, fc projections, mixer and decoder layer onto the device.
    fn loadWeights(h: *Head, driver: *cuda.Driver, stream: *cuda.Stream) !void {
        const gpa = h.gpa;
        const e = h.e;
        const store = &e.store;
        const ne = try store.normScale(gpa, try store.tensor(fitq_load.mtp_root ++ ".pre_fc_norm_embedding.weight"));
        defer gpa.free(ne);
        const nh = try store.normScale(gpa, try store.tensor(fitq_load.mtp_root ++ ".pre_fc_norm_hidden.weight"));
        defer gpa.free(nh);
        if (ne.len != e.heads.hidden() or nh.len != e.heads.wide()) return error.UnexpectedTensor;
        h.norm_e = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(ne));
        errdefer h.norm_e.free();
        h.norm_h = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(nh));
        errdefer h.norm_h.free();
        const fc_roles = if (store.isQwen4Moe()) fitq_load.qwen4.mtp_fc else fitq_load.mtp_fc;
        h.fc_e = try fc(gpa, driver, e, fc_roles[0]);
        errdefer h.fc_e.free();
        h.fc_h = try fc(gpa, driver, e, fc_roles[1]);
        errdefer h.fc_h.free();
        h.mixer = if (e.fitq) |k| try fitq_load.hc(gpa, driver, &k.up, store, fitq_load.mtp_mixer, false) else try wt.loadHc(gpa, driver, store, fitq_load.mtp_mixer, false);
        errdefer h.mixer.free();
        {
            var pack_mod = try cuda.Module.load(driver, cuda.kernels.experts_pack);
            defer pack_mod.unload();
            const pack_fn = try pack_mod.function(wt.pack_symbol);
            h.layer = try load.loadLayerAtKits(gpa, driver, stream, store, pack_fn, fitq_load.mtp_layer, e.fitq);
        }
        store.dropStaging(); // the head's experts are on the device
        if (h.layer.native_experts) |moe| if (engine_widths.mtp(e.widths, moe.shared_width) == null) {
            std.log.err("flashnext: mtp.layers.0.mlp.shared_expert.gate_proj has {d} rows; neither the main layers' width nor the routed width", .{moe.shared_width});
            h.layer.free(gpa);
            return error.UnexpectedTensor;
        };
    }

    fn freeWeights(h: *Head) void {
        h.layer.free(h.gpa);
        h.mixer.free();
        h.fc_h.free();
        h.fc_e.free();
        h.norm_h.free();
        h.norm_e.free();
    }

    /// fc_embedding or fc_hidden ([D, D]) through the engine's FITQ uploads, else as stored.
    fn fc(gpa: std.mem.Allocator, driver: *cuda.Driver, e: *prompt.Engine, role: fitq_load.Role) !Q4 {
        if (e.fitq) |k| return fitq_load.load(gpa, &k.up, &e.store, fitq_load.mtp_root, role);
        var buf: [80]u8 = undefined;
        return @import("cuda_projection_load.zig").load(gpa, driver, &e.store, try std.fmt.bufPrint(&buf, "{s}{s}", .{ fitq_load.mtp_root, role.ms[0].name }), dims, dims);
    }

    pub fn deinit(h: *Head) void {
        h.e.mtp_plan = null;
        h.draw_batch.deinit(h.gpa);
        h.module.unload();
        if (!h.shared) h.draft.free();
        h.artifact.deinit();
        if (h.weights) h.freeWeights();
        h.gpa.destroy(h);
    }

    pub fn view(h: *const Head) core.proposal_rows.Scores {
        const map = h.service.compact.map.?;
        return .{ .vocab = vocab, .logical = @intCast(map.ids.len), .stride = @intCast(map.ids.len), .ids = map.ids };
    }

    /// The BF16 legacy lane is the same qlinear owner; group-32 affine keeps its existing unqualified callback.
    pub fn project(h: *const Head, pass: anytype, input: u64, sums: u64, out: u64, rows: usize) !void {
        if (h.draft.fitq != null) {
            // a pass without the batched scratch's mixed rows (upstream's proposal host test) has no FITQ head to run
            if (comptime !@hasField(@TypeOf(pass.s.*), "mixed")) return error.UnsupportedQuantization;
            if (input != pass.s.mixed) return error.UnexpectedTensor;
            return @import("cuda_fitq_pass.zig").head(pass, h.draft, out, rows);
        }
        if (h.draft.native) |weight| {
            const view_: cuda.qlinear.proposal.Head = .{ .weight = .{ .bf16 = weight }, .role = .decode, .vocab = vocab, .logical = @intCast(h.ids.len), .stride = @intCast(h.ids.len), .ids = h.ids, .generation = h.artifact.fingerprint };
            return view_.project(.{ .lane = &pass.k.native_lane }, pass.stream, .{ .x = input, .sums = sums, .part = pass.s.native_part }, out, rows);
        }
        _ = try pass.lane(input, sums, h.draft, out, pass.s.dummy, rows, 1);
    }

    fn bestSplit(h: *const Head, stream: cuda.Stream, scratch: u64, scores: u64, v: usize, ld: usize, rows: usize, out: u64) !void {
        const part = scratch;
        const sums = part + round_rows * 32 * 8;
        const done = sums + round_rows * 32 * 4;
        const grid: cuda.launch.Dim3 = .{ .x = @intCast(rows), .y = 32 };
        var a: cuda.Args = .{};
        a.add(scores);
        a.add(cint(v));
        a.add(@as(c_longlong, @intCast(ld)));
        a.add(part);
        try cuda.launch.launch(h.split_fns[0], .{ .grid = grid, .block = .{ .x = 32 } }, stream, &a);
        var b: cuda.Args = .{};
        b.add(scores);
        b.add(cint(v));
        b.add(@as(c_longlong, @intCast(ld)));
        b.add(part);
        b.add(sums);
        b.add(done);
        b.add(out);
        try cuda.launch.launch(h.split_fns[1], .{ .grid = grid, .block = .{ .x = 32 } }, stream, &b);
    }

    /// Each of `rows` rows' `k` best of its first `v` values (fn_row_topk): bf16 bits to out_v, columns to out_c.
    pub fn topk(h: *const Head, stream: cuda.Stream, scores: u64, v: usize, ld: usize, rows: usize, k: usize, out_v: u64, out_c: u64) !void {
        var a: cuda.Args = .{};
        a.add(scores);
        a.add(cint(v));
        a.add(@as(c_longlong, @intCast(ld)));
        a.add(cint(k));
        a.add(out_v);
        a.add(out_c);
        try cuda.launch.launch(h.topk_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &a);
    }

    /// fn_row_best over `rows` rows of `v` scores `ld` apart into [rows, 4] fp32 at `out`.
    pub fn best(h: *const Head, stream: cuda.Stream, scores: u64, v: usize, ld: usize, rows: usize, out: u64) !void {
        var a: cuda.Args = .{};
        a.add(scores);
        a.add(cint(v));
        a.add(@as(c_longlong, @intCast(ld)));
        a.add(out);
        if (h.best_split) |fs| if (splitParts(rows, v)) |parts| {
            try cuda.launch.launch(fs[0], .{ .grid = .{ .x = @intCast(rows), .y = parts }, .block = .{ .x = 256 } }, stream, &a);
            return cuda.launch.launch(fs[1], .{ .grid = .{ .x = @intCast(rows), .y = 16 }, .block = .{ .x = 64 } }, stream, &a);
        };
        try cuda.launch.launch(h.best_fn, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &a);
    }
};

/// The head's device bytes beyond the main model's, and the split best's scratch (cuda_mtp_bytes.zig).
pub const split_bytes = mtp_bytes.split_bytes;
pub const Format = mtp_bytes.Format;
pub const Shared = mtp_bytes.Shared;
pub const headBytes = mtp_bytes.headBytes;

/// The max's CTAs a row where the split beat one CTA a row on a 170HX (V 154880 and 248320, rows 1-128), else null.
pub fn splitParts(rows: usize, v: usize) ?u32 {
    if (rows == 0 or v < 100_000 or v > 243 * 1024) return null;
    const big = v >= 200_000;
    if (rows <= 8) return 64;
    if (rows <= 16) return 32;
    if (rows <= 32) return 16;
    if (rows <= 44) return 8;
    if (rows <= @as(usize, if (big) 52 else 48)) return 4;
    // past 74 rows fn_row_best takes a second wave (one 1024-thread CTA an SM at 40 registers, 74 SMs)
    if (rows >= 75 and rows <= @as(usize, if (big) 128 else 104)) return 4;
    return null;
}

test "Flash Next batch draws: fn_row_best's split bands stay inside the kernels' scratch (256 rows, 64 parts)" {
    try std.testing.expectEqual(@as(?u32, 64), splitParts(1, 248_320));
    try std.testing.expectEqual(@as(?u32, 8), splitParts(33, 154_880));
    try std.testing.expectEqual(@as(?u32, 4), splitParts(52, 248_320));
    try std.testing.expectEqual(@as(?u32, null), splitParts(52, 154_880));
    try std.testing.expectEqual(@as(?u32, null), splitParts(74, 248_320));
    try std.testing.expectEqual(@as(?u32, 4), splitParts(75, 154_880));
    try std.testing.expectEqual(@as(?u32, null), splitParts(105, 154_880));
    try std.testing.expectEqual(@as(?u32, 4), splitParts(128, 248_320));
    try std.testing.expectEqual(@as(?u32, null), splitParts(129, 248_320));
    try std.testing.expectEqual(@as(?u32, null), splitParts(8, 38_720));
    for (1..300) |rows| for ([_]usize{ 38_720, 100_000, 154_880, 199_999, 200_000, 248_320, 248_832, 248_833 }) |v| {
        if (splitParts(rows, v)) |parts| try std.testing.expect(rows <= 256 and parts >= 1 and parts <= 64);
    };
}

pub const Pick = @import("cuda_mtp_draft.zig").Pick;
pub const Chain = @import("cuda_mtp_draft.zig").Chain;
pub const Draft = @import("cuda_mtp_draft.zig").Draft;
pub const Ops = @import("cuda_mtp_ops.zig").Ops;
pub const check = @import("cuda_mtp_check.zig").check;


test {
    _ = @import("cuda_mtp_bytes.zig");
    _ = @import("cuda_mtp_nonfinite_test.zig");
    _ = @import("cuda_mtp_load.zig");
    _ = @import("cuda_mtp_prefill_test.zig");
    _ = @import("cuda_mtp_test.zig");
}
