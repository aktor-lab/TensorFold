//! DFlash2's device passes: the context ingest (taps through fc into the rings) and the block (embed to candidates).
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const batch = @import("cuda_batch.zig");
const window_graph = @import("cuda_window_graph.zig");
const mm = @import("dflash_mm.zig");
const df = @import("dflash.zig");
const Drafter = df.Drafter;

fn go(f: cuda.Function, grid: cuda.Dim3, threads: u32, s: cuda.Stream, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, a);
}

fn cols(n: usize) u32 {
    return @intCast((n + 1023) / 1024);
}

pub fn copy(s: cuda.Stream, dst: u64, src: u64, bytes: usize) !void {
    try s.d.check(s.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, s.handle), "cuMemcpyDtoDAsync");
}

/// Host bytes onto the device in stream order: the host table must stay unchanged until the stream reaches it.
pub fn upload(s: cuda.Stream, dst: u64, bytes: []const u8) !void {
    try s.d.check(s.d.api.cuMemcpyHtoDAsync_v2(dst, bytes.ptr, bytes.len, s.handle), "cuMemcpyHtoDAsync");
}

/// After the pass: the stream idle, `src` read into `dst`.
pub fn download(s: cuda.Stream, dst: []u8, src: u64) !void {
    try s.synchronize();
    try cuda.memory.download(s.d, src, dst);
}

/// Queue an asynchronous device-to-host copy into pinned host memory `dst` on `s`.
pub fn downloadAsync(s: cuda.Stream, dst: []u8, src: u64) !void {
    try s.d.check(s.d.api.cuMemcpyDtoHAsync_v2(dst.ptr, src, dst.len, s.handle), "cuMemcpyDtoHAsync");
}

/// x [m][k] (`ldx` apart) by `w` into out [m][n]: bf16 rows, fp32 when `wide`. bf16 tiles on glm_mm (mk.tip under
fn lin(dr: *const Drafter, s: cuda.Stream, x: u64, ldx: usize, w: df.Lin, out: u64, m: usize, wide: bool) !void {
    switch (w) {
        .bf16 => |t| try mm.matmul(&dr.mk, s, x, ldx, t, out, dr.part, m, wide),
        .fitq => |f| {
            // the kit's producer reads rows k apart: every call here passes its rows contiguous (fc's taps: 5 D apart)
            if (ldx != f.k) return error.BadShape;
            if (m == 0) return;
            const kit = dr.kit.?;
            const y = if (wide) kit.ybf else out;
            try kit.run(s, try kit.table(f.ms[0].m.w, y), x, m);
            if (wide) try kit.widen(s, y, out, m * f.n);
        },
    }
}

/// Qwen3's RMSNorm of `rows` rows of D (`ldx` apart) into out, with each 32 outputs' sum into xs when given.
fn rmsnorm(dr: *const Drafter, s: cuda.Stream, x: u64, ldx: usize, w: u64, out: u64, xs: u64, rows: usize) !void {
    try launchRmsnorm(dr.k.rmsnorm, s, x, ldx, w, out, xs, rows);
}

/// Output RMSNorm before lm_head: compacts out slot-0 anchor rows (and trims to `p_rows` when `< BLOCK - 1`).
fn rmsnormOut(dr: *const Drafter, s: cuda.Stream, x: u64, ldx: usize, w: u64, out: u64, xs: u64, rows: usize, p_rows: usize) !void {
    if (!dr.head64) return launchRmsnorm(dr.k.rmsnorm, s, x, ldx, w, out, xs, rows);
    if (p_rows == df.BLOCK - 1) return launchRmsnorm(dr.k.rmsnorm_pred, s, x, ldx, w, out, xs, rows);
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(c_longlong, @intCast(ldx)));
    a.add(w);
    a.add(out);
    a.add(xs);
    a.add(df.EPS);
    a.add(@as(i32, @intCast(p_rows)));
    try go(dr.k.rmsnorm_pred_k, .{ .x = @intCast(rows) }, 256, s, &a);
}

fn launchRmsnorm(f: cuda.Function, s: cuda.Stream, x: u64, ldx: usize, w: u64, out: u64, xs: u64, rows: usize) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(c_longlong, @intCast(ldx)));
    a.add(w);
    a.add(out);
    a.add(xs);
    a.add(df.EPS);
    try go(f, .{ .x = @intCast(rows) }, 256, s, &a);
}

fn top16Part(dr: *const Drafter, st: cuda.Stream, logits: u64, n_cols: usize, offset: usize, row0: usize, rows: usize, chunks: usize) !void {
    const off_elems = row0 * chunks * df.TOPK;
    var a: cuda.Args = .{};
    a.add(logits);
    a.add(@as(i32, @intCast(n_cols)));
    a.add(@as(i32, @intCast(offset)));
    a.add(dr.pv + off_elems * 4);
    a.add(dr.pi + off_elems * 4);
    try go(dr.k.top16_part, .{ .x = @intCast(rows), .y = @intCast(chunks) }, 256, st, &a);
}

fn top16LsePart(dr: *const Drafter, st: cuda.Stream, logits: u64, n_cols: usize, offset: usize, row0: usize, rows: usize, chunks: usize) !void {
    const off_elems = row0 * chunks * df.TOPK;
    const off_lse = row0 * chunks * 2;
    var a: cuda.Args = .{};
    a.add(logits);
    a.add(@as(i32, @intCast(n_cols)));
    a.add(@as(i32, @intCast(offset)));
    a.add(dr.pv + off_elems * 4);
    a.add(dr.pi + off_elems * 4);
    a.add(dr.plse + off_lse * 4);
    try go(dr.k.top16_lse_part, .{ .x = @intCast(rows), .y = @intCast(chunks) }, 256, st, &a);
}

fn top16Merge(dr: *const Drafter, st: cuda.Stream, chunks: usize, out: u64, rows: usize) !void {
    var b: cuda.Args = .{};
    b.add(dr.pv);
    b.add(dr.pi);
    b.add(@as(i32, @intCast(chunks)));
    b.add(out);
    try go(dr.k.top16_merge, .{ .x = @intCast(rows) }, 256, st, &b);
}

fn top16LseMerge(dr: *const Drafter, st: cuda.Stream, chunks: usize, out: u64, tail_lse: u64, rows: usize) !void {
    var b: cuda.Args = .{};
    b.add(dr.pv);
    b.add(dr.pi);
    b.add(dr.plse);
    b.add(@as(i32, @intCast(chunks)));
    b.add(out);
    b.add(tail_lse);
    try go(dr.k.top16_lse_merge, .{ .x = @intCast(rows) }, 256, st, &b);
}

/// Fixed offsets inside `dr.h_fused_ul` so metadata HtoD copies are captured directly into the fused graph.
pub const fused_off_cpos: usize = 0;
pub const fused_off_crings: usize = df.MAX_CTX * 8;
pub const fused_off_ids: usize = fused_off_crings + df.MAX_CTX * 8;
pub const fused_off_bpos: usize = fused_off_ids + df.MAX_M * 4;
pub const fused_off_rings: usize = fused_off_bpos + df.MAX_M * 4;
pub const fused_off_starts: usize = fused_off_rings + df.MAX_S * 8;
pub const fused_off_froms: usize = fused_off_starts + df.MAX_S * 8;
pub const fused_off_tap_path: usize = fused_off_froms + df.MAX_S * 8;
pub const fused_ul_bytes: usize = fused_off_tap_path + 32 * 4;

pub const TreeOpts = struct {
    tree_nodes: u8 = 0,
    tree_branch: u8 = 4,
    gather_taps: bool = false,
    tap_row0: u32 = 0,
};

/// Host values baked into a captured single-graph DFlash2 pass (HtoD + Ingest + Block + Head + Top16-LSE + df_select[_tree] + DtoH).
pub const FusedGraphKey = struct {
    n_ingest: u16,
    direct_taps: bool,
    gather_taps: bool = false,
    tap_row0: u32 = 0,
    s: u8,
    p: u8,
    tree_nodes: u8 = 0,
    tree_branch: u8 = 4,
    attn_mode: u8,
    head64: bool,
    banded: bool = false,
    sc_h: u64,
    sc_mixed: u64,
    sc_xsm: u64,
    kit_gen: u64 = 0,
    fitq_head: u64 = 0,
};

/// Fixed-capacity LRU cache of fused DFlash2 commit+draft+select CUDA-graph executables.
pub const FusedGraphCache = struct {
    pub const cap: usize = 64;
    const Entry = struct { key: FusedGraphKey, exec: cuda.graph.Exec, used: u64 };
    entries: [cap]?Entry = @splat(null),
    tick: u64 = 0,
    pub fn lookup(c: *FusedGraphCache, key: FusedGraphKey) ?*const cuda.graph.Exec {
        for (&c.entries) |*slot| if (slot.*) |*e| if (std.meta.eql(e.key, key)) {
            c.tick += 1;
            e.used = c.tick;
            return &e.exec;
        };
        return null;
    }
    pub fn put(c: *FusedGraphCache, key: FusedGraphKey, exec: cuda.graph.Exec) void {
        c.tick += 1;
        var victim: usize = 0;
        var oldest: u64 = std.math.maxInt(u64);
        for (&c.entries, 0..) |*slot, i| {
            if (slot.* == null) {
                slot.* = .{ .key = key, .exec = exec, .used = c.tick };
                return;
            }
            if (slot.*.?.used < oldest) {
                oldest = slot.*.?.used;
                victim = i;
            }
        }
        c.entries[victim].?.exec.deinit();
        c.entries[victim] = .{ .key = key, .exec = exec, .used = c.tick };
    }
    pub fn clear(c: *FusedGraphCache) void {
        for (&c.entries) |*slot| if (slot.*) |*e| {
            e.exec.deinit();
            slot.* = null;
        };
    }
};

/// CUDA-graphed `ingestPass` keyed by `(n, kit_gen)` (falls back cleanly to eager on capture error).
pub fn ingestPassCached(dr: *Drafter, s: cuda.Stream, n: usize) !void {
    if (dr.graph_off or !window_graph.enabled() or n > 64) {
        return ingestPass(dr, s, n);
    }
    const kit_gen: u64 = if (dr.kit) |k| k.gen else 0;
    if (dr.ingest_graphs_gen != kit_gen) {
        dr.ingest_graphs.clear();
        dr.ingest_graphs_gen = kit_gen;
    }
    const key: df.IngestGraphKey = .{ .n = @intCast(n), .kit_gen = kit_gen };
    if (dr.ingest_graphs.lookup(key)) |exec| return exec.launchOn(s);
    var graph = recordIngest(dr, s, n) catch {
        return ingestPass(dr, s, n);
    };
    defer graph.deinit();
    var exec = graph.instantiate() catch {
        return ingestPass(dr, s, n);
    };
    exec.upload(s) catch {
        exec.deinit();
        return ingestPass(dr, s, n);
    };
    dr.ingest_graphs.put(key, exec);
    return exec.launchOn(s);
}

fn recordIngest(dr: *Drafter, s: cuda.Stream, n: usize) !cuda.graph.Graph {
    try cuda.graph.beginCapture(s, .thread_local);
    ingestPass(dr, s, n) catch |err| {
        if (cuda.graph.endCapture(s)) |g| {
            var discarded = g;
            discarded.deinit();
        } else |_| {}
        return err;
    };
    return cuda.graph.endCapture(s);
}

/// `n` context rows (cin, cpos, crings uploaded) through fc, the hidden norm and each layer's k, v into the rings.
pub fn ingestPass(dr: *Drafter, s: cuda.Stream, n: usize) !void {
    return ingestPassFrom(dr, s, dr.cin, n);
}

/// `n` context rows starting at `src_taps` (`dr.taps_step` direct or `dr.cin` coalesced) through fc + hidden norm + KV rings.
pub fn ingestPassFrom(dr: *Drafter, s: cuda.Stream, src_taps: u64, n: usize) !void {
    try lin(dr, s, src_taps, 5 * dr.config.hidden, dr.fc, dr.c1, n, false);
    try rmsnorm(dr, s, dr.c1, dr.config.hidden, dr.hnorm, dr.ctx, 0, n);
    for (dr.layers, 0..) |l, li| {
        const done = if (dr.p5) |p5| try p5.tryIngestKv(dr, s, li, n) else false;
        if (!done) try lin(dr, s, dr.ctx, dr.config.hidden, l.kv, dr.ckv, n, false);
        var a: cuda.Args = .{};
        a.add(dr.ckv);
        a.add(l.kn);
        a.add(dr.cpos);
        a.add(dr.crings);
        a.add(@as(i32, @intCast(li)));
        a.add(df.EPS);
        a.add(dr.config.theta);
        try go(dr.k.ctx_kv, .{ .x = @intCast(n), .y = dr.config.kv_heads }, 64, s, &a);
    }
}

fn conv(dr: *const Drafter, s: cuda.Stream, z: u64, which: i32, base: u64, out: u64, add: bool, m: usize) !void {
    var a: cuda.Args = .{};
    a.add(z);
    a.add(dr.dyn);
    a.add(which);
    a.add(base);
    a.add(out);
    a.add(@as(i32, @intFromBool(add)));
    try go(dr.k.conv, .{ .x = @intCast(m), .y = cols(dr.config.hidden) }, 256, s, &a);
}

/// Keys at most a block row of the pass sees: its ring window (from its start, at most WIN) and the block's.
fn mostKeys(dr: *const Drafter, off: usize, S: usize) usize {
    var most: i64 = 0;
    for (dr.h_starts[off..][0..S], dr.h_froms[off..][0..S]) |start, from| most = @max(most, @min(@max(start - @max(from, 0), 0), df.WIN - 1));
    return @as(usize, @intCast(most)) + df.BLOCK;
}

/// Measured (tf-cuda-test dflash-attn, lab card 3): the fused launch wins at one stream and at 300 keys; past ~500 keys
const fused_keys = 512;

/// Kernel selection for block attention, baked into `df.BlockGraphKey`:
pub fn attnMode(tip: bool, mma: bool, S: usize, keys: usize) u8 {
    if (mma and keys > fused_keys) return 3;
    if (!tip and (S <= 2 or keys <= fused_keys)) return 0;
    return if (tip) 2 else 1;
}

/// The block's attention for layer `li` into dr.att. Same bytes as the tip: df_attn_fused (the chunks' partials and
fn attention(dr: *const Drafter, st: cuda.Stream, li: usize, S: usize, mode: u8) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ dr.q, dr.kb, dr.vb, dr.rings, dr.starts, dr.froms }) |p| a.add(p);
    a.add(@as(i32, @intCast(li)));
    a.add(df.SCALE);
    if (mode == 0) {
        a.add(dr.att);
        return go(dr.k.attn_fused, .{ .x = @intCast(S), .y = dr.config.heads / 4, .z = df.BLOCK }, 512, st, &a);
    }
    for ([_]u64{ dr.pm, dr.pl, dr.pacc }) |p| a.add(p);
    if (mode == 3) {
        try go(dr.k.attn_mma, .{ .x = @intCast(S), .y = dr.config.heads / 4, .z = df.CH }, 128, st, &a);
    } else {
        try go(dr.k.attn_part, .{ .x = @intCast(S), .y = dr.config.heads / 4, .z = df.CH }, 256, st, &a);
    }
    var b: cuda.Args = .{};
    for ([_]u64{ dr.pm, dr.pl, dr.pacc, dr.att }) |p| b.add(p);
    try go(dr.k.attn_merge, .{ .x = @intCast(S * df.BLOCK), .y = dr.config.heads }, df.HD, st, &b);
}

/// Whether this single-rank plain8 drafter head supports the 2-band [0, 98304) U [247936, 248320) projection.
pub fn canUseBandedHead(dr: *const Drafter, e: anytype, M_head: usize) bool {
    if (!dr.banded or dr.world != 1 or dr.tip) return false;
    const kit = e.batch_k.fitq orelse return false;
    const f = e.model().head.fitq orelse return false;
    if (f.count != 1 or f.tail != null or M_head == 0 or M_head > kit.head_rows or M_head > 4 * cuda.fitq.decode_rows or kit.work == null) return false;
    const m = f.ms[0].m;
    return m.code == .plain8 and m.n == df.VOCAB and m.rot_out == 1 and m.osign == 0 and m.vsum == 0;
}

/// Bitmask of active streams taking the 2-band head (per-stream so mixed English+CJK batches stay --alone invariant).
pub fn bandedMask(dr: *const Drafter, e: anytype, M_head: usize, active: []const df.Req) u64 {
    if (active.len == 0 or active.len > 64 or !canUseBandedHead(dr, e, M_head)) return 0;
    var mask: u64 = 0;
    for (active, 0..) |q, i| {
        if (q.slot.mid_vocab_hits < 2) mask |= @as(u64, 1) << @intCast(i);
    }
    return mask;
}

/// Single-graph fused TP=1 DFlash2 pass: captured pinned HtoD metadata + optional direct/gathered Ingest
/// + 5-layer Block + Target Head + Top16-LSE + GPU-resident df_select[_tree] + compact DtoH (`dr.h_sel_dl`).
pub fn fusedDraftPass(dr: *Drafter, comptime Tri: type, e: anytype, tri: Tri, S: usize, p_rows: usize, n_ingest: usize, direct_taps: bool, banded_mask: u64, tree: TreeOpts) !void {
    const M = S * df.BLOCK;
    const keys = mostKeys(dr, 0, S);
    const mode = attnMode(dr.tip, dr.mma, S, keys);
    const st = e.stream.*;
    const sc = try e.reserve(M);
    const all_mask: u64 = if (S == 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(S)) - 1;
    const mixed_banded = banded_mask != 0 and banded_mask != all_mask;
    if (dr.graph_off or !window_graph.enabled() or mixed_banded) {
        return fusedDraftBody(dr, Tri, e, tri, sc, S, p_rows, n_ingest, direct_taps, banded_mask, tree, mode);
    }
    const banded = banded_mask != 0;
    const e_gen: u64 = if (e.fitq) |k| k.gen else 0;
    const dr_gen: u64 = if (dr.kit) |k| k.gen else 0;
    const kit_gen: u64 = e_gen ^ (dr_gen *% 0x9e3779b97f4a7c15);
    const fitq_head: u64 = if (e.fitq) |k| k.head else 0;
    if (dr.fused_graphs_gen != kit_gen) {
        dr.fused_graphs.clear();
        dr.fused_graphs_gen = kit_gen;
    }
    const key: FusedGraphKey = .{
        .n_ingest = @intCast(n_ingest),
        .direct_taps = direct_taps,
        .gather_taps = tree.gather_taps,
        .tap_row0 = tree.tap_row0,
        .s = @intCast(S),
        .p = @intCast(p_rows),
        .tree_nodes = tree.tree_nodes,
        .tree_branch = tree.tree_branch,
        .attn_mode = mode,
        .head64 = dr.head64,
        .banded = banded,
        .sc_h = sc.h,
        .sc_mixed = sc.mixed,
        .sc_xsm = sc.xsm,
        .kit_gen = kit_gen,
        .fitq_head = fitq_head,
    };
    if (dr.fused_graphs.lookup(key)) |exec| return exec.launchOn(st);
    var graph = recordFused(dr, Tri, e, tri, sc, S, p_rows, n_ingest, direct_taps, banded_mask, tree, mode, st) catch |err| {
        std.log.warn("dflash2 fused graph off: capture failed ({s}), eager from here", .{@errorName(err)});
        dr.graph_off = true;
        return fusedDraftBody(dr, Tri, e, tri, sc, S, p_rows, n_ingest, direct_taps, banded_mask, tree, mode);
    };
    defer graph.deinit();
    var exec = graph.instantiate() catch |err| {
        std.log.warn("dflash2 fused graph off: instantiate failed ({s}), eager from here", .{@errorName(err)});
        dr.graph_off = true;
        return fusedDraftBody(dr, Tri, e, tri, sc, S, p_rows, n_ingest, direct_taps, banded_mask, tree, mode);
    };
    exec.upload(st) catch |err| {
        exec.deinit();
        std.log.warn("dflash2 fused graph off: upload failed ({s}), eager from here", .{@errorName(err)});
        dr.graph_off = true;
        return fusedDraftBody(dr, Tri, e, tri, sc, S, p_rows, n_ingest, direct_taps, banded_mask, tree, mode);
    };
    dr.fused_graphs.put(key, exec);
    return exec.launchOn(st);
}

fn recordFused(dr: *Drafter, comptime Tri: type, e: anytype, tri: Tri, sc: anytype, S: usize, p_rows: usize, n_ingest: usize, direct_taps: bool, banded_mask: u64, tree: TreeOpts, mode: u8, st: cuda.Stream) !cuda.graph.Graph {
    try cuda.graph.beginCapture(st, .thread_local);
    fusedDraftBody(dr, Tri, e, tri, sc, S, p_rows, n_ingest, direct_taps, banded_mask, tree, mode) catch |err| {
        if (cuda.graph.endCapture(st)) |g| {
            var discarded = g;
            discarded.deinit();
        } else |_| {}
        return err;
    };
    return cuda.graph.endCapture(st);
}

fn fusedDraftBody(dr: *Drafter, comptime Tri: type, e: anytype, tri: Tri, sc: anytype, S: usize, p_rows: usize, n_ingest: usize, direct_taps: bool, banded_mask: u64, tree: TreeOpts, mode: u8) !void {
    const st = e.stream.*;
    const ul = dr.h_fused_ul.?.bytes;
    if (n_ingest > 0) {
        try upload(st, dr.cpos, ul[fused_off_cpos..][0 .. n_ingest * 8]);
        try upload(st, dr.crings, ul[fused_off_crings..][0 .. n_ingest * 8]);
        if (tree.gather_taps) {
            try upload(st, dr.tap_path, ul[fused_off_tap_path..][0 .. n_ingest * 4]);
            const tb = dr.config.tapBytes();
            const row_u4: usize = tb / 16;
            var ga: cuda.Args = .{};
            ga.add(dr.taps_step + @as(u64, tree.tap_row0) * tb);
            ga.add(dr.cin);
            ga.add(dr.tap_path);
            ga.add(@as(i32, @intCast(n_ingest)));
            ga.add(@as(i32, @intCast(row_u4)));
            try go(dr.k.gather_taps, .{ .x = @intCast(n_ingest), .y = @intCast((row_u4 + 255) / 256) }, 256, st, &ga);
            try ingestPassFrom(dr, st, dr.cin, n_ingest);
        } else {
            try ingestPassFrom(dr, st, if (direct_taps) dr.taps_step else dr.cin, n_ingest);
        }
    }
    const my_m = S * df.BLOCK;
    try upload(st, dr.ids, ul[fused_off_ids..][0 .. my_m * 4]);
    try upload(st, dr.bpos, ul[fused_off_bpos..][0 .. my_m * 4]);
    try upload(st, dr.rings, ul[fused_off_rings..][0 .. S * 8]);
    try upload(st, dr.starts, ul[fused_off_starts..][0 .. S * 8]);
    try upload(st, dr.froms, ul[fused_off_froms..][0 .. S * 8]);
    const sp: df.Split = .{ .off = 0, .count = S, .half = S, .dp = false };
    try passBody(dr, Tri, e, tri, sc, S, p_rows, sp, mode, true, banded_mask, tree.tree_nodes, tree.tree_branch);
    const dl = dr.h_sel_dl.?.bytes;
    const dl_bytes: usize = if (tree.tree_nodes > 0) @as(usize, tree.tree_nodes) * 16 else S * p_rows * 8;
    try downloadAsync(st, dl[0..dl_bytes], dr.sel_out);
}

/// The block pass for `S` streams (tables uploaded for `sp`): the target's embedding, 5 layers, and LM head.
pub fn pass(dr: *Drafter, comptime Tri: type, e: anytype, tri: Tri, S: usize, p_rows: usize, sp: df.Split, banded_mask: u64) !void {
    const M = S * df.BLOCK;
    const my_s = sp.count;
    const keys = mostKeys(dr, sp.off, my_s);
    const mode = attnMode(dr.tip, dr.mma, my_s, keys);
    const st = e.stream.*;
    const sc = try e.reserve(M);
    const all_mask: u64 = if (S == 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(S)) - 1;
    const mixed_banded = banded_mask != 0 and banded_mask != all_mask;
    if (dr.graph_off or !window_graph.enabled() or mixed_banded) {
        return passBody(dr, Tri, e, tri, sc, S, p_rows, sp, mode, false, banded_mask, 0, 4);
    }
    const banded = banded_mask != 0;
    const e_gen: u64 = if (e.fitq) |k| k.gen else 0;
    const dr_gen: u64 = if (dr.kit) |k| k.gen else 0;
    const kit_gen: u64 = e_gen ^ (dr_gen *% 0x9e3779b97f4a7c15);
    const fitq_head: u64 = if (e.fitq) |k| k.head else 0;
    if (dr.block_graphs_gen != kit_gen) {
        dr.block_graphs.clear();
        dr.block_graphs_gen = kit_gen;
    }
    const P: usize = if (dr.head64) p_rows else df.BLOCK;
    const key: df.BlockGraphKey = .{
        .s = @intCast(S),
        .p = @intCast(p_rows),
        .attn_mode = mode,
        .dp = sp.dp,
        .gather_mixed = sp.dp and sc.cap >= 2 * sp.half * P,
        .banded = banded,
        .sc_h = sc.h,
        .sc_mixed = sc.mixed,
        .sc_xsm = sc.xsm,
        .kit_gen = kit_gen,
        .fitq_head = fitq_head,
    };
    if (dr.block_graphs.lookup(key)) |exec| return exec.launchOn(st);
    var graph = recordPass(dr, Tri, e, tri, sc, S, p_rows, sp, mode, banded_mask, st) catch |err| {
        std.log.warn("dflash2 block graph off: capture failed ({s}), eager from here", .{@errorName(err)});
        dr.graph_off = true;
        return passBody(dr, Tri, e, tri, sc, S, p_rows, sp, mode, false, banded_mask, 0, 4);
    };
    defer graph.deinit();
    var exec = graph.instantiate() catch |err| {
        std.log.warn("dflash2 block graph off: instantiate failed ({s}), eager from here", .{@errorName(err)});
        dr.graph_off = true;
        return passBody(dr, Tri, e, tri, sc, S, p_rows, sp, mode, false, banded_mask, 0, 4);
    };
    exec.upload(st) catch |err| {
        exec.deinit();
        std.log.warn("dflash2 block graph off: upload failed ({s}), eager from here", .{@errorName(err)});
        dr.graph_off = true;
        return passBody(dr, Tri, e, tri, sc, S, p_rows, sp, mode, false, banded_mask, 0, 4);
    };
    dr.block_graphs.put(key, exec);
    return exec.launchOn(st);
}

fn recordPass(dr: *Drafter, comptime Tri: type, e: anytype, tri: Tri, sc: anytype, S: usize, p_rows: usize, sp: df.Split, mode: u8, banded_mask: u64, st: cuda.Stream) !cuda.graph.Graph {
    try cuda.graph.beginCapture(st, .thread_local);
    passBody(dr, Tri, e, tri, sc, S, p_rows, sp, mode, false, banded_mask, 0, 4) catch |err| {
        if (cuda.graph.endCapture(st)) |g| {
            var discarded = g;
            discarded.deinit();
        } else |_| {}
        return err;
    };
    return cuda.graph.endCapture(st);
}

fn passBody(dr: *Drafter, comptime Tri: type, e: anytype, tri: Tri, sc: anytype, S: usize, p_rows: usize, sp: df.Split, mode: u8, gpu_select: bool, banded_mask: u64, tree_nodes: u8, tree_branch: u8) !void {
    const my_s = sp.count;
    const my_m = my_s * df.BLOCK;
    const st = e.stream.*;
    // the target's embedding: written into every stream of the scratch's rows, stream 0 taken
    try tri.embedRows(e.table.view(), dr.ids, sc.h, dr.config.hidden, wt.streams, my_m);
    {
        var a: cuda.Args = .{};
        a.add(sc.h);
        a.add(dr.x);
        try go(dr.k.stream0, .{ .x = @intCast(my_m), .y = cols(dr.config.hidden) }, 256, st, &a);
    }
    const p5_st = if (cuda.fitq.p5.on()) dr.p5 else null;
    for (dr.layers, 0..) |l, li| {
        const lp = if (p5_st) |p5| p5.layers[li] else null;
        // attention, wrapped in the attention conv
        if (p5_st) |p5| {
            if (li == 0) {
                if (lp.?.a_proj_fed) |fl| {
                    try p5.rmsnormRot512(st, dr.x, l.in_norm, dr.y, fl.isign, dr.kit.?.x, my_m);
                    try dr.kit.?.runFed(st, fl, my_m);
                } else {
                    try rmsnorm(dr, st, dr.x, dr.config.hidden, l.in_norm, dr.y, 0, my_m);
                    try lin(dr, st, dr.y, dr.config.hidden, l.a_proj, dr.dyn, my_m, false);
                }
            } else {
                const prev = dr.layers[li - 1];
                if (lp.?.a_proj_fed) |fl| {
                    try p5.convRmsnormRot512(st, dr.a, dr.dyn, 1, prev.m_base + 2 * dr.config.hidden * 2, dr.x, l.in_norm, dr.y, fl.isign, dr.kit.?.x, my_m);
                    try dr.kit.?.runFed(st, fl, my_m);
                } else {
                    try p5.convRmsnorm(st, dr.a, dr.dyn, 1, prev.m_base + 2 * dr.config.hidden * 2, dr.x, l.in_norm, dr.y, my_m);
                    try lin(dr, st, dr.y, dr.config.hidden, l.a_proj, dr.dyn, my_m, false);
                }
            }
            if (lp.?.qkv_ok and my_m <= 8) {
                try p5.convRot512Multi(st, dr.y, dr.dyn, 0, l.a_base, 0, &lp.?.qkv_signs, my_m);
                if (my_m <= 4) try dr.kit.?.k.decode4(st, .t6, &lp.?.qkv_segs, @intCast(my_m), &lp.?.qkv_vs) else try dr.kit.?.k.decode(st, .t6, &lp.?.qkv_segs, @intCast(my_m));
            } else {
                try conv(dr, st, dr.y, 0, l.a_base, dr.y2, false, my_m);
                try lin(dr, st, dr.y2, dr.config.hidden, l.qkv, dr.qkv, my_m, false);
            }
        } else {
            try rmsnorm(dr, st, dr.x, dr.config.hidden, l.in_norm, dr.y, 0, my_m);
            try lin(dr, st, dr.y, dr.config.hidden, l.a_proj, dr.dyn, my_m, false);
            try conv(dr, st, dr.y, 0, l.a_base, dr.y2, false, my_m);
            try lin(dr, st, dr.y2, dr.config.hidden, l.qkv, dr.qkv, my_m, false);
        }
        {
            var a: cuda.Args = .{};
            a.add(dr.qkv);
            a.add(@as(i32, @intCast(dr.config.fusedWidth())));
            a.add(l.qn);
            a.add(l.kn);
            a.add(dr.bpos);
            a.add(df.EPS);
            a.add(dr.config.theta);
            a.add(dr.q);
            a.add(dr.kb);
            a.add(dr.vb);
            try go(dr.k.block_qkv, .{ .x = @intCast(my_m), .y = dr.config.heads + dr.config.kv_heads }, 64, st, &a);
        }
        try attention(dr, st, li, my_s, mode);
        try lin(dr, st, dr.att, dr.config.queryWidth(), l.o, dr.a, my_m, false);
        // the MLP, wrapped in the MLP conv
        if (p5_st) |p5| {
            if (lp.?.m_proj_fed) |fl| {
                try p5.convRmsnormRot512(st, dr.a, dr.dyn, 1, l.a_base + 2 * dr.config.hidden * 2, dr.x, l.post_norm, dr.y, fl.isign, dr.kit.?.x, my_m);
                try dr.kit.?.runFed(st, fl, my_m);
            } else {
                try p5.convRmsnorm(st, dr.a, dr.dyn, 1, l.a_base + 2 * dr.config.hidden * 2, dr.x, l.post_norm, dr.y, my_m);
                try lin(dr, st, dr.y, dr.config.hidden, l.m_proj, dr.dyn, my_m, false);
            }
            if (lp.?.gu_ok and my_m <= 8) {
                try p5.convRot512Multi(st, dr.y, dr.dyn, 0, l.m_base, 0, &lp.?.gu_signs, my_m);
                if (my_m <= 4) try dr.kit.?.k.decode4(st, .t6, &lp.?.gu_segs, @intCast(my_m), &lp.?.gu_vs) else try dr.kit.?.k.decode(st, .t6, &lp.?.gu_segs, @intCast(my_m));
            } else {
                try conv(dr, st, dr.y, 0, l.m_base, dr.y2, false, my_m);
                try lin(dr, st, dr.y2, dr.config.hidden, l.gu, dr.gu, my_m, false);
            }
            if (lp.?.down_fed) |fl| {
                try p5.swigluRot512(st, dr.gu, fl.isign, dr.kit.?.x, my_m);
                try dr.kit.?.runFed(st, fl, my_m);
            } else {
                var a: cuda.Args = .{};
                a.add(dr.gu);
                a.add(dr.act);
                a.add(@as(i32, @intCast(dr.config.intermediate)));
                try go(dr.k.swiglu, .{ .x = @intCast(my_m), .y = cols(dr.config.intermediate) }, 256, st, &a);
                try lin(dr, st, dr.act, dr.config.intermediate, l.down, dr.a, my_m, false);
            }
            if (li + 1 == dr.layers.len) try conv(dr, st, dr.a, 1, l.m_base + 2 * dr.config.hidden * 2, dr.x, true, my_m);
        } else {
            try conv(dr, st, dr.a, 1, l.a_base + 2 * dr.config.hidden * 2, dr.x, true, my_m);
            try rmsnorm(dr, st, dr.x, dr.config.hidden, l.post_norm, dr.y, 0, my_m);
            try lin(dr, st, dr.y, dr.config.hidden, l.m_proj, dr.dyn, my_m, false);
            try conv(dr, st, dr.y, 0, l.m_base, dr.y2, false, my_m);
            try lin(dr, st, dr.y2, dr.config.hidden, l.gu, dr.gu, my_m, false);
            {
                var a: cuda.Args = .{};
                a.add(dr.gu);
                a.add(dr.act);
                a.add(@as(i32, @intCast(dr.config.intermediate)));
                try go(dr.k.swiglu, .{ .x = @intCast(my_m), .y = cols(dr.config.intermediate) }, 256, st, &a);
            }
            try lin(dr, st, dr.act, dr.config.intermediate, l.down, dr.a, my_m, false);
            try conv(dr, st, dr.a, 1, l.m_base + 2 * dr.config.hidden * 2, dr.x, true, my_m);
        }
    }
    // every prediction row normed into the scratch's head input (and its 32-group sums), through the target's own head;
    const P: usize = if (dr.head64) p_rows else df.BLOCK;
    const M_head = S * P;
    const my_m_head = my_s * P;
    if (sp.dp) {
        const half_m = sp.half * P;
        const n_gather = half_m * dr.config.hidden * 2;
        const x = dr.exchange.?;
        if (sc.cap >= 2 * half_m) {
            const mine = sc.mixed + dr.rank * n_gather;
            try rmsnormOut(dr, st, dr.x, dr.config.hidden, dr.norm, mine, 0, my_m_head, p_rows);
            try x.gather(x.ctx, mine, sc.mixed, n_gather, st.handle);
        } else {
            // odd S with scratch capped below 2 * half_m: gather in dr.y (always MAX_M rows) then copy M_head rows to s
            const mine = dr.y + dr.rank * n_gather;
            try rmsnormOut(dr, st, dr.x, dr.config.hidden, dr.norm, mine, 0, my_m_head, p_rows);
            try x.gather(x.ctx, mine, dr.y, n_gather, st.handle);
            try copy(st, sc.mixed, dr.y, M_head * dr.config.hidden * 2);
        }
    } else {
        try rmsnormOut(dr, st, dr.x, dr.config.hidden, dr.norm, sc.mixed, sc.xsm, M_head, p_rows);
    }
    var p: batch.Pass(Tri) = .{ .gpa = e.gpa, .io = e.io, .stream = st, .tri = tri, .k = &e.batch_k, .s = sc, .m = e.model(), .seq = undefined, .hooks = .{ .logits = .none } };
    const all_mask: u64 = if (S == 64) ~@as(u64, 0) else (@as(u64, 1) << @intCast(S)) - 1;
    const all_banded = banded_mask != 0 and banded_mask == all_mask;
    const mixed_banded = banded_mask != 0 and banded_mask != all_mask;
    const best = if (dr.world == 1) dr.gtk else dr.xg.?.ptr + dr.rank * M_head * df.CW * 4;
    if (mixed_banded) {
        const band_chunks = (df.BAND_COLS + 4095) / 4096;
        const full_chunks = (df.VOCAB + 4095) / 4096;
        const kit = p.k.fitq.?;
        const full_tab = try kit.table(p.m.head.fitq.?.first(), kit.head);
        var s0: usize = 0;
        while (s0 < S) {
            const is_b = (banded_mask & (@as(u64, 1) << @intCast(s0))) != 0;
            var s1 = s0 + 1;
            while (s1 < S and ((banded_mask & (@as(u64, 1) << @intCast(s1))) != 0) == is_b) : (s1 += 1) {}
            const row0 = s0 * P;
            const rows = (s1 - s0) * P;
            const x_ptr = sc.mixed + row0 * dr.config.hidden * 2;
            const best_ptr = best + row0 * df.CW * 4;
            const tail_ptr = dr.tail_lse + row0 * 2 * 4;
            if (is_b) {
                const h = try headBandedSlice(&p, x_ptr, rows);
                if (gpu_select) {
                    try top16LsePart(dr, st, h.at, h.cols, 0, 0, rows, band_chunks);
                    try top16LseMerge(dr, st, band_chunks, best_ptr, tail_ptr, rows);
                } else {
                    try top16Part(dr, st, h.at, h.cols, 0, 0, rows, band_chunks);
                    try top16Merge(dr, st, band_chunks, best_ptr, rows);
                }
            } else {
                try kit.run(st, full_tab, x_ptr, rows);
                if (gpu_select) {
                    try top16LsePart(dr, st, kit.head, df.VOCAB, 0, 0, rows, full_chunks);
                    try top16LseMerge(dr, st, full_chunks, best_ptr, tail_ptr, rows);
                } else {
                    try top16Part(dr, st, kit.head, df.VOCAB, 0, 0, rows, full_chunks);
                    try top16Merge(dr, st, full_chunks, best_ptr, rows);
                }
            }
            s0 = s1;
        }
    } else {
        const n_cols = if (all_banded) df.BAND_COLS else if (dr.world == 1) df.VOCAB else p.headCols();
        const chunks = (n_cols + 4095) / 4096;
        const b0 = (M_head + 1) / 2;
        if (all_banded) {
            const h = try headBandedSlice(&p, sc.mixed, M_head);
            if (gpu_select) try top16LsePart(dr, st, h.at, h.cols, 0, 0, M_head, chunks) else try top16Part(dr, st, h.at, h.cols, 0, 0, M_head, chunks);
        } else if (dr.head64 and !dr.tip and p.k.fitq != null and p.m.head.fitq != null and M_head > 64 and b0 <= p.k.fitq.?.head_rows) {
            if (dr.world > 1) if (p.m.tp2) |t| if (t.rank != dr.rank) return error.BadRank;
            const kit = p.k.fitq.?;
            const f = p.m.head.fitq.?;
            const tab = try kit.table(f.first(), kit.head);
            const b1 = M_head - b0;
            try kit.run(st, tab, sc.mixed, b0);
            if (gpu_select) try top16LsePart(dr, st, kit.head, n_cols, dr.rank * n_cols, 0, b0, chunks) else try top16Part(dr, st, kit.head, n_cols, dr.rank * n_cols, 0, b0, chunks);
            try kit.run(st, tab, sc.mixed + b0 * dr.config.hidden * 2, b1);
            if (gpu_select) try top16LsePart(dr, st, kit.head, n_cols, dr.rank * n_cols, b0, b1, chunks) else try top16Part(dr, st, kit.head, n_cols, dr.rank * n_cols, b0, b1, chunks);
        } else {
            const h = try head(dr, &p, M_head); // this rank's vocabulary columns (all of them on one card)
            if (gpu_select) try top16LsePart(dr, st, h.at, h.cols, dr.rank * h.cols, 0, M_head, chunks) else try top16Part(dr, st, h.at, h.cols, dr.rank * h.cols, 0, M_head, chunks);
        }
        if (gpu_select) {
            try top16LseMerge(dr, st, chunks, best, dr.tail_lse, M_head);
        } else {
            try top16Merge(dr, st, chunks, best, M_head);
        }
    }
    if (dr.world > 1) {
        const x = dr.exchange.?;
        try x.gather(x.ctx, best, dr.xg.?.ptr, M_head * df.CW * 4, st.handle);
    }
    // Only rank 0 runs select() and reads dr.g; skip the selector projection on peer ranks.
    if (dr.rank == 0) try lin(dr, st, sc.mixed, dr.config.hidden, dr.hproj, dr.g, M_head, true);
    if (gpu_select) {
        const row_stride: usize = if (dr.head64) p_rows else df.BLOCK;
        const row_off: usize = if (dr.head64) 0 else 1;
        const inv_temp: f32 = @floatCast(1.0 / dr.temp);
        if (tree_nodes > 0 and S == 1) {
            var a: cuda.Args = .{};
            a.add(dr.ids);
            a.add(dr.gtk);
            a.add(dr.tail_lse);
            a.add(dr.g);
            a.add(dr.pred_dev);
            a.add(dr.succ_dev);
            a.add(@as(i32, @intCast(p_rows)));
            a.add(@as(i32, @intCast(row_off)));
            a.add(@as(i32, @intCast(tree_nodes)));
            a.add(@as(i32, @intCast(tree_branch)));
            a.add(inv_temp);
            a.add(banded_mask);
            a.add(dr.sel_out);
            try go(dr.k.select_tree, .{ .x = 1 }, 512, st, &a);
        } else {
            var a: cuda.Args = .{};
            a.add(dr.ids);
            a.add(dr.gtk);
            a.add(dr.tail_lse);
            a.add(dr.g);
            a.add(dr.pred_dev);
            a.add(dr.succ_dev);
            a.add(@as(i32, @intCast(p_rows)));
            a.add(@as(i32, @intCast(row_stride)));
            a.add(@as(i32, @intCast(row_off)));
            a.add(inv_temp);
            a.add(banded_mask);
            a.add(dr.sel_out);
            try go(dr.k.select, .{ .x = @intCast(S) }, 512, st, &a);
        }
    }
}

/// The target's head over the pass's `M` normed rows (the scratch's mixed): this rank's vocabulary columns (`cols`; all
fn head(dr: *const Drafter, p: anytype, M: usize) !Head {
    if (dr.world > 1) if (p.m.tp2) |t| if (t.rank != dr.rank) return error.BadRank;
    const n = if (dr.world == 1) df.VOCAB else p.headCols();
    if (!dr.tip) if (p.k.fitq) |kit| if (p.m.head.fitq) |f| if (M <= kit.head_rows) {
        try kit.run(p.stream, try kit.table(f.first(), kit.head), p.s.mixed, M);
        return .{ .at = kit.head, .cols = n };
    };
    if (dr.world == 1) try p.projectHead(dr.logits, M) else try p.projectHeadLocal(dr.logits, M);
    return .{ .at = dr.logits, .cols = n };
}

fn headBandedSlice(p: anytype, x_ptr: u64, M: usize) !Head {
    const kit = p.k.fitq.?;
    const fq = p.m.head.fitq.?.ms[0];
    const m = fq.m;
    const r: u32 = @intCast(M);
    try kit.k.produce(p.stream, x_ptr, m.k, m.k, m.rot_in, fq.isign, 0, 0, kit.x, r, kit.rot_spread);
    const kt: u64 = (m.k + 63) / 64;
    const blk_bytes: u64 = kt * @as(u64, m.code.words()) * 32 * 4;
    var m0 = m;
    m0.n = df.BAND0_N;
    var m1 = m;
    m1.n = df.BAND1_N;
    m1.w = m.w + (@as(u64, df.BAND1_OFF) / 128) * blk_bytes;
    m1.srow = m.srow + @as(u64, df.BAND1_OFF) * 2;
    var segs = [2]cuda.fitq.Seg{
        try cuda.fitq.segment(m0, kit.x, .{ .y = kit.head, .ldo = @intCast(df.BAND_COLS), .acc = 0, .cnt = 0 }),
        try cuda.fitq.segment(m1, kit.x, .{ .y = kit.head + @as(u64, df.BAND0_N) * 2, .ldo = @intCast(df.BAND_COLS), .acc = 0, .cnt = 0 }),
    };
    _ = cuda.fitq.plan(&segs, kit.k.sms, 1);
    try kit.k.decode(p.stream, .plain8, &segs, r);
    return .{ .at = kit.head, .cols = df.BAND_COLS };
}

const Head = struct { at: u64, cols: usize };

comptime {
    std.debug.assert((df.VOCAB + 4095) / 4096 <= 64); // df_top16_merge's shared rows: 64 chunks' 16 at most
    std.debug.assert(df.VOCAB / 2 == 124160 and df.VOCAB % 2 == 0); // --tp 2's vocabulary halves (TENSORSPLIT_FN §3.2)
    std.debug.assert(df.BAND0_N % 128 == 0 and df.BAND1_OFF % 128 == 0 and df.BAND1_N % 128 == 0);
    std.debug.assert(df.BAND0_N < df.BAND1_OFF and df.BAND1_OFF + df.BAND1_N == df.VOCAB);
}

test "FusedGraphKey distinguishes n_ingest, direct_taps, p_rows, attn_mode, head64, banded, scratch and kit_gen" {
    const base: FusedGraphKey = .{
        .n_ingest = 3,
        .direct_taps = true,
        .s = 1,
        .p = 7,
        .attn_mode = 0,
        .head64 = true,
        .banded = false,
        .sc_h = 0x1000,
        .sc_mixed = 0x2000,
        .sc_xsm = 0x3000,
        .kit_gen = 1,
        .fitq_head = 0x4000,
    };
    var diff = base;
    diff.n_ingest = 4;
    try std.testing.expect(!std.meta.eql(base, diff));
    diff = base;
    diff.direct_taps = false;
    try std.testing.expect(!std.meta.eql(base, diff));
    diff = base;
    diff.attn_mode = 3;
    try std.testing.expect(!std.meta.eql(base, diff));
    diff = base;
    diff.banded = true;
    try std.testing.expect(!std.meta.eql(base, diff));
    diff = base;
    diff.kit_gen = 2;
    try std.testing.expect(!std.meta.eql(base, diff));
    diff = base;
    diff.fitq_head = 0x5000;
    try std.testing.expect(!std.meta.eql(base, diff));
}
