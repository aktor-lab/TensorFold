//! Flash Next's own glue kernels (flashnext_hc.cu, flashnext_attn.cu) with the core's shared rows: the default path.

const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const Heads = @import("cuda_heads.zig").Heads;
const feed_ = @import("cuda_glue_feed.zig");
const bf16_ = @import("cuda_glue_bf16.zig");

const shapes = @import("cuda_glue_shapes.zig");
const lanes_ = @import("cuda_glue_lanes.zig");
const tile_head_dim = shapes.tile_head_dim;
const tile_heads = shapes.tile_heads;
const chunkSmem = shapes.chunkSmem;
const oneSmem = shapes.oneSmem;
const pairsSmem = shapes.pairsSmem;
const scoreTile = shapes.scoreTile;
/// Rows up to which attention reads the next tile ahead (fewer blocks, so latency, not occupancy, sets the time).
pub const ahead_rows = 16;

fn int(x: usize) c_int {
    return @intCast(x);
}

pub fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

/// flashnext_attn.cu's Pg, each cache launch's `pg`: its table, elements and positions a page (pt 0: contiguous).
pub const Pg = extern struct { pt: u64 = 0, ps: i64 = 0, ptok: c_int = 0 };

pub const HcFeed = feed_.HcFeed;
pub const FeedGeometry = feed_.FeedGeometry;
pub const feed_down = feed_.feed_down;
pub const feed_up = feed_.feed_up;
pub const feed_down_w8192 = feed_.feed_down_w8192;
pub const feed_up_w8192 = feed_.feed_up_w8192;
pub const rows_from = feed_.rows_from;
pub const wbnRows = feed_.wbnRows;
pub const readout = feed_.readout;
pub const readout_w8192 = feed_.readout_w8192;
pub const pdlW8192Eligible = feed_.pdlW8192Eligible;
pub const ReadoutArgs = feed_.ReadoutArgs;
pub const ReadoutPlan = feed_.ReadoutPlan;

/// The native kernels, by their extern "C" names.
const fns_mod = @import("cuda_glue_fns.zig");
pub const Fns = fns_mod.Fns;
pub const entries = fns_mod.entries;
pub const entryBit = fns_mod.entryBit;
const mixedFromEnv = fns_mod.mixedFromEnv;
pub const mix_lut_blocks_per_sm = fns_mod.mix_lut_blocks_per_sm;
pub const mixLutOn = fns_mod.mixLutOn;
pub const rows2On = fns_mod.rows2On;

pub const Glue = struct {
    /// Entries ours run even with a captured set loaded (TF_FLASHNEXT_OWNED, read once at load).
    mixed: u32 = 0,
    /// --kv-cache fp8: the attention caches are kv8 rows (set by the family's open, before any launch).
    kv8: bool = false,
    hc: cuda.Module,
    attn: cuda.Module,
    emb: cuda.embed_rows.EmbedRows,
    norms: cuda.norms.Norms,
    route: cuda.route_rows.RouteRows,
    f: Fns,
    /// The fused read-out's plan for plain8 (null: this device runs the launches it replaces).
    hro: ?feed_.ReadoutPlan = null,
    /// Fused wide=8192, low=256 plain8 read-out plan (major >= 8, fits 99 KiB SMEM at 2 CTAs/SM).
    hro_w8192: ?feed_.ReadoutPlan = null,
    /// True on sm_80+ where flashnext_hc_bf16.cuh's cp.async / ldmatrix kernels are built and configured.
    bf16_hc_fast: bool = false,
    /// True on sm_90+ where programmatic dependent launches (PDL) are supported.
    pdl: bool = false,
    /// The device's multiprocessors (fn_hc_dense_mix_lut's grid).
    sms: u32 = 1,

    pub fn load(d: *const cuda.Driver) !Glue {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var g: Glue = undefined;
        g.mixed = mixedFromEnv();
        g.kv8 = false;
        g.hc = try cuda.Module.load(d, cuda.kernels.flashnext_hc);
        errdefer g.hc.unload();
        g.attn = try cuda.Module.load(d, cuda.kernels.flashnext_attn);
        errdefer g.attn.unload();
        g.emb = try cuda.embed_rows.EmbedRows.load(d);
        errdefer g.emb.unload();
        g.norms = try cuda.norms.Norms.load(d);
        errdefer g.norms.unload();
        g.route = try cuda.route_rows.RouteRows.load(d);
        errdefer g.route.unload();
        g.f = try fns_mod.loadFns(&g.hc, &g.attn);
        try lanes_.allowShared(&g.f);
        g.hro = null;
        g.hro_w8192 = null;
        var dev: cuda.abi.Device = 0;
        try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        var major: c_int = 0;
        var sms: c_int = 0;
        try d.check(d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev), "cuDeviceGetAttribute");
        try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
        g.sms = @intCast(@max(sms, 1));
        g.bf16_hc_fast = major >= 8;
        g.pdl = major >= 9;
        if (g.bf16_hc_fast) {
            for ([_]cuda.Function{ g.f.bf16_dn8_act, g.f.bf16_dn8, g.f.bf16_dn16, g.f.bf16_up32_mix, g.f.bf16_up32, g.f.bf16_dn8_act_q4, g.f.bf16_dn8_q4, g.f.bf16_dn16_q4, g.f.bf16_up32_mix_q4, g.f.bf16_up32_q4 }) |f| {
                try f.setAttribute(.preferred_shared_memory_carveout, 100);
            }
        }
        if (major >= 8) {
            var smem_optin: c_int = 0;
            d.check(d.api.cuDeviceGetAttribute(&smem_optin, .max_shared_memory_per_block_optin, dev), "cuDeviceGetAttribute") catch {};
            if (smem_optin >= @as(c_int, @intCast(feed_.readout.smem_most))) {
                try g.f.readout_p8.allowDynamicShared(feed_.readout.smem_most);
                try g.f.readout_v8.allowDynamicShared(feed_.readout.smem_most);
                try g.f.readout_p8.setAttribute(.preferred_shared_memory_carveout, 100);
                try g.f.readout_v8.setAttribute(.preferred_shared_memory_carveout, 100);
                g.hro = try feed_.readoutPlan(g.f.readout_p8, g.f.readout_v8, .plain8, @intCast(@max(sms, 1)));
            }
            if (smem_optin >= @as(c_int, @intCast(feed_.readout_w8192.smem_most))) {
                try g.f.readout_p8_w8192.allowDynamicShared(feed_.readout_w8192.smem_most);
                try g.f.readout_v8_w8192.allowDynamicShared(feed_.readout_w8192.smem_most);
                try g.f.readout_p8_w8192.setAttribute(.preferred_shared_memory_carveout, 100);
                try g.f.readout_v8_w8192.setAttribute(.preferred_shared_memory_carveout, 100);
                g.hro_w8192 = try feed_.readoutPlanW8192(g.f.readout_p8_w8192, g.f.readout_v8_w8192, .plain8, @intCast(@max(sms, 1)));
            }
            if (g.pdl and smem_optin >= @as(c_int, @intCast(feed_.readout_w8192.pdl_dn_smem))) {
                try g.f.w8192_dn8_s8.allowDynamicShared(feed_.readout_w8192.pdl_dn_smem);
                try g.f.w8192_dn8_s8.setAttribute(.preferred_shared_memory_carveout, 100);
                try g.f.w8192_dn8_s8_mid.allowDynamicShared(feed_.readout_w8192.pdl_dn_smem);
                try g.f.w8192_dn8_s8_mid.setAttribute(.preferred_shared_memory_carveout, 100);
            } else {
                g.pdl = false;
            }
        }
        return g;
    }

    /// The fused read-out's plan for `code` on this device, or null.
    pub fn readoutPlanOf(g: *const Glue, code: cuda.fitq.Code) ?feed_.ReadoutPlan {
        return if (code == .plain8) g.hro else null;
    }

    /// The fused wide=8192 read-out's plan for `code` on this device, or null.
    pub fn readoutPlanW8192Of(g: *const Glue, code: cuda.fitq.Code) ?feed_.ReadoutPlan {
        return if (code == .plain8) g.hro_w8192 else null;
    }

    pub fn deinit(g: *Glue) void {
        g.route.unload();
        g.norms.unload();
        g.emb.unload();
        g.attn.unload();
        g.hc.unload();
    }

    pub fn go(f: cuda.Function, s: cuda.Stream, grid: [3]usize, block: u32, shared: u32, a: *cuda.Args) !void {
        if (grid[0] == 0 or grid[1] == 0 or grid[2] == 0) return;
        const cfg: cuda.Config = .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = block }, .shared = shared };
        try cuda.launch.launch(f, cfg, s, a);
    }

    pub fn ptrs(a: *cuda.Args, xs: []const u64) void {
        for (xs) |x| a.add(x);
    }

    pub fn ints(a: *cuda.Args, xs: []const usize) void {
        for (xs) |x| a.add(int(x));
    }

    /// Token rows of the MLX 4-bit group-32 table into `copies` streams each (the core's embed rows).
    pub fn embed(g: *const Glue, s: cuda.Stream, ids: u64, w: u64, sc: u64, b: u64, out: u64, dims: usize, copies: usize, rows: usize) !void {
        try g.emb.affine4Groups(s, ids, w, sc, b, out, rows, dims, 32, copies);
    }

    pub fn embedDense(g: *const Glue, s: cuda.Stream, ids: u64, w: u64, out: u64, dims: usize, copies: usize, rows: usize) !void {
        try g.emb.bf16Copies(s, ids, w, out, rows, dims, copies);
    }

    /// FITQ int8 rows widened as looked up (u8 [vocab, dims], fp16 scale [vocab]) into `copies` streams each.
    pub fn embedInt8Rows(g: *const Glue, s: cuda.Stream, ids: u64, u: u64, scale: u64, out: u64, dims: usize, copies: usize, rows: usize) !void {
        try g.emb.int8RowCopies(s, ids, u, scale, out, rows, dims, copies);
    }

    /// FITQ packedrow rows (streams, fp16 scale [vocab]) of code type `c` widened into `copies` streams each.
    pub fn embedCodedRows(g: *const Glue, s: cuda.Stream, ids: u64, streams: u64, scale: u64, out: u64, dims: usize, copies: usize, rows: usize, c: cuda.embed_rows.EmbedRows.Coded) !void {
        try g.emb.codedRowCopies(s, ids, streams, scale, out, rows, dims, copies, c);
    }

    /// One RMS norm over each row's `dims` features (rows `x_stride` apart), bf16 out and 32-group sums (core norms).
    pub fn rmsnorm(g: *const Glue, s: cuda.Stream, x: u64, w: u64, out: u64, xs: u64, eps: f32, x_stride: usize, rows: usize, dims: usize, group: usize) !void {
        if (group != dims) return error.RowShape; // the head norms each row whole
        try g.norms.rmsSums(s, x, x_stride, w, out, xs, rows, dims, 32, eps);
    }

    pub fn addStreams(g: *const Glue, s: cuda.Stream, e: u64, hs: u64, out: u64, rows: usize, dims: usize, streams: usize) !void {
        var a: cuda.Args = .{};
        ptrs(&a, &.{ e, hs, out });
        ints(&a, &.{ dims, streams });
        try go(g.f.add_streams, s, .{ rows, cdiv(dims, 256), 1 }, 256, 0, &a);
    }

    pub fn attnGate(g: *const Glue, s: cuda.Stream, o: u64, proj: u64, out: u64, xs: u64, rows: usize, pair_width: usize, q_heads: usize, head_dim: usize) !void {
        if (head_dim != tile_head_dim) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ o, proj, out, xs });
        ints(&a, &.{ pair_width, q_heads });
        try go(g.f.gate, s, .{ rows, q_heads, 1 }, tile_head_dim, 0, &a);
    }

    /// Text positions, a bf16 cache: the layer's heads `h` and the whole indexer normed, roped and stored.
    pub fn attnPrep(g: *const Glue, s: cuda.Stream, proj: u64, pos: u64, q_scale: u64, k_scale: u64, i_scale: u64, inv: u64, q: u64, kc: u64, vc: u64, iq: u64, ikc: u64, eps: f32, rows: usize, h: Heads, pg: Pg) !void {
        if (wt.head_dim != tile_head_dim) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ proj, pos, q_scale, k_scale, i_scale, inv, q, kc, vc, iq, ikc });
        a.add(eps);
        ints(&a, &.{ h.projN(), h.q, h.kv, wt.index_heads, wt.index_dim, wt.half });
        if (pg.pt != 0) a.add(pg);
        if (g.kv8 and pg.pt != 0) return error.Kv8OnPages;
        const f = if (pg.pt != 0) g.f.prep_paged else if (g.kv8) g.f.prep8 else g.f.prep;
        try go(f, s, .{ rows, h.q + h.kv + wt.index_heads + 1, 1 }, tile_head_dim, 0, &a);
    }

    /// Attention over 512-key chunks; `qsa` the sparse form (NCH 5, rows' key lists), else dense (NCH 3).
    pub fn attnChunks(g: *const Glue, s: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, po: u64, pm: u64, pl: u64, ids: u64, nk: u64, sparse: u64, rows: usize, h: Heads, chunks: usize, qsa: bool, pg: Pg) !void {
        const kv: usize = h.kv;
        const group = h.q / kv;
        if (group > tile_heads) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ q, kc, vc, pos, po, pm, pl, ids, nk, sparse });
        ints(&a, &.{ h.q, kv, group, 512, if (qsa) wt.nch else wt.dense_nch });
        a.add(@as(f32, 0.0625));
        ints(&a, &.{ wt.index_idw, @intFromBool(qsa) });
        if (pg.pt != 0) a.add(pg);
        if (g.kv8 and pg.pt != 0) return error.Kv8OnPages;
        const ahead = rows <= ahead_rows;
        const f = if (pg.pt != 0) (if (ahead) g.f.chunks_ahead_paged else g.f.chunks_one_paged) else if (g.kv8) (if (ahead) g.f.chunks_pairs8 else g.f.chunks_one8) else if (ahead) g.f.chunks_ahead else g.f.chunks_one;
        try go(f, s, .{ rows, kv, chunks }, if (g.kv8 and ahead) 256 else 128, if (g.kv8 and ahead) pairsSmem(group) else if (ahead) chunkSmem(2) else oneSmem(), &a);
    }

    /// Prompt rows' attention with every chunk merged in the program (fn_attn_fused): out bf16, attnChunks then
    pub fn attnFused(g: *const Glue, s: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, out: u64, ids: u64, nk: u64, sparse: u64, rows: usize, h: Heads, pg: Pg) !void {
        const kv: usize = h.kv;
        const group = h.q / kv;
        if (group > tile_heads) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ q, kc, vc, pos, out, ids, nk, sparse });
        ints(&a, &.{ h.q, kv, group, 512 });
        a.add(@as(f32, 0.0625));
        ints(&a, &.{ wt.index_idw, 1 });
        if (pg.pt != 0) a.add(pg);
        if (g.kv8 and pg.pt != 0) return error.Kv8OnPages;
        if (g.kv8 and group <= 8 and fns_mod.fused8PipeOn()) {
            return go(g.f.fused8_g8_pipe, s, .{ rows, kv, 1 }, 128, shapes.fused8G8PipeSmem(), &a);
        }
        const smem = if (pg.pt != 0 or g.kv8) oneSmem() else chunkSmem(1);
        try go(if (pg.pt != 0) g.f.fused_paged else if (g.kv8) g.f.fused8 else g.f.fused, s, .{ rows, kv, 1 }, 128, smem, &a);
    }

    /// attnFused's bytes for dense rows (keys 0 .. pos, no QSA selection) two a block (fn_attn_fused2 / fn_attn_fused8_g8_rows2).
    pub fn attnFused2(g: *const Glue, s: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, out: u64, ids: u64, nk: u64, sparse: u64, rows: usize, h: Heads) !void {
        const kv: usize = h.kv;
        const group = h.q / kv;
        if (group > tile_heads) return error.RowShape;
        if (g.kv8) {
            if (group <= 8 and fns_mod.fused8DenseOn()) {
                var a: cuda.Args = .{};
                ptrs(&a, &.{ q, kc, vc, pos, out, ids, nk, sparse });
                ints(&a, &.{ rows, h.q, kv, group, 512 });
                a.add(@as(f32, 0.0625));
                ints(&a, &.{ wt.index_idw, 1 });
                return go(g.f.fused8_g8_rows2, s, .{ cdiv(rows, 2), kv, 1 }, 128, shapes.fused8G8Rows2Smem(), &a);
            }
            return g.attnFused(s, q, kc, vc, pos, out, ids, nk, sparse, rows, h, .{});
        }
        var a: cuda.Args = .{};
        ptrs(&a, &.{ q, kc, vc, pos, out, ids, nk, sparse });
        ints(&a, &.{ rows, h.q, kv, group, 512 });
        a.add(@as(f32, 0.0625));
        ints(&a, &.{ wt.index_idw, 1 });
        try go(g.f.fused2, s, .{ cdiv(rows, shapes.rows2_rows), kv, 1 }, 128 * shapes.rows2_rows, shapes.rows2Smem(), &a);
    }

    pub fn attnMerge(g: *const Glue, s: cuda.Stream, po: u64, pm: u64, pl: u64, pos: u64, out: u64, nk: u64, sparse: u64, rows: usize, h: Heads, qsa: bool) !void {
        var a: cuda.Args = .{};
        ptrs(&a, &.{ po, pm, pl, pos, out, nk, sparse });
        ints(&a, &.{ h.q, h.kv, h.q / h.kv, 512, if (qsa) wt.nch else wt.dense_nch, @intFromBool(qsa) });
        try go(g.f.merge, s, .{ rows, h.q, 1 }, tile_head_dim, 0, &a);
    }

    /// attnMerge into `out`, then attnGate's rows from it: `gated`, its sums `xs`, the gates from `proj` (pw wide).
    pub fn attnMergeGate(g: *const Glue, s: cuda.Stream, po: u64, pm: u64, pl: u64, pos: u64, out: u64, nk: u64, sparse: u64, rows: usize, h: Heads, qsa: bool, proj: u64, gated: u64, xs: u64, pw: usize) !void {
        var a: cuda.Args = .{};
        ptrs(&a, &.{ po, pm, pl, pos, out, nk, sparse });
        ints(&a, &.{ h.q, h.kv, h.q / h.kv, 512, if (qsa) wt.nch else wt.dense_nch, @intFromBool(qsa) });
        ptrs(&a, &.{ proj, gated, xs });
        ints(&a, &.{pw});
        try go(g.f.merge_gate, s, .{ rows, h.q, 1 }, tile_head_dim, 0, &a);
    }

    pub fn qsaPool(g: *const Glue, s: cuda.Stream, ikc: u64, pooled: u64, pos: u64, k_scale: u64, inv: u64, eps: f32, rows: usize, pg: Pg) !void {
        var a: cuda.Args = .{};
        ptrs(&a, &.{ ikc, pooled, pos, k_scale, inv });
        a.add(eps);
        ints(&a, &.{ rows, wt.index_dim, wt.half, wt.index_ratio });
        if (pg.pt != 0) a.add(pg);
        const f = if (pg.pt != 0) g.f.pool_paged else g.f.pool;
        try go(f, s, .{ rows / wt.index_ratio + 2, 1, 1 }, wt.index_dim, 0, &a);
    }

    /// Scalar bit-exact QSA indexer scores (decode and speculative verify at any row count).
    pub fn qsaScores(g: *const Glue, s: cuda.Stream, iq: u64, pooled: u64, pos: u64, sc: u64, nb: usize, rows: usize, blocks: usize, pg: Pg) !void {
        return g.qsaScoresPhase(s, iq, pooled, pos, sc, nb, rows, blocks, pg, false);
    }

    /// Prompt-prefill QSA indexer scores: allows BF16 TC (rows >= 16) unless TF_FLASHNEXT_QSA_TC=0.
    pub fn qsaScoresPrompt(g: *const Glue, s: cuda.Stream, iq: u64, pooled: u64, pos: u64, sc: u64, nb: usize, rows: usize, blocks: usize, pg: Pg) !void {
        return g.qsaScoresPhase(s, iq, pooled, pos, sc, nb, rows, blocks, pg, true);
    }

    fn qsaScoresPhase(g: *const Glue, s: cuda.Stream, iq: u64, pooled: u64, pos: u64, sc: u64, nb: usize, rows: usize, blocks: usize, pg: Pg, is_prompt: bool) !void {
        if (wt.index_dim != 128 or wt.index_heads > 8) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ iq, pooled, pos, sc });
        if (wt.index_heads == 4) {
            // 8 rows (decode: 1, 2 or 4) and 256 blocks a CTA, every head, fn_qsa_scores' sums in its order (its bits)
            ints(&a, &.{ nb, wt.index_ratio, wt.index_top, rows });
            if (pg.pt != 0) a.add(pg);
            if (is_prompt and g.bf16_hc_fast and fns_mod.qsaTcOn() and rows >= 16) {
                const f_tc = if (pg.pt != 0) g.f.scores_tc_paged else g.f.scores_tc;
                return go(f_tc, s, .{ cdiv(rows, 64), cdiv(blocks, 64), 1 }, 128, 0, &a);
            }
            const t: u2 = if (pg.pt != 0) 3 else scoreTile(rows);
            const f = if (pg.pt != 0) g.f.scores_paged else g.f.scores_tile[t];
            return go(f, s, .{ cdiv(rows, @as(usize, 1) << t), cdiv(blocks, 256), 1 }, 256, if (t < 3) shapes.scores_staged else 0, &a);
        }
        if (pg.pt != 0) return error.RowShape; // pages hold the tiles' four indexer heads only
        ints(&a, &.{ nb, wt.index_heads, wt.index_ratio, wt.index_top });
        try go(g.f.scores, s, .{ rows, cdiv(blocks, 64), 1 }, 256, 0, &a);
    }

    // ---- a shared round's lanes in one launch (cuda_glue_lanes.zig)
    pub const attnPrepLanes = lanes_.attnPrepLanes;
    pub const qsaPoolLanes = lanes_.qsaPoolLanes;
    pub const qsaScoresLanes = lanes_.qsaScoresLanes;
    pub const attnChunksLanes = lanes_.attnChunksLanes;
    pub const attnMergeLanes = lanes_.attnMergeLanes;
    pub const attnMergeGateLanes = lanes_.attnMergeGateLanes;

    pub fn hcNormalize(g: *const Glue, s: cuda.Stream, h: u64, pss: u64, scale: u64, out: u64, eps: f32, rows: usize, dims: usize, streams: usize) !void {
        var args: cuda.Args = .{};
        for ([_]u64{ h, pss, scale, out }) |v| args.add(v);
        args.add(eps);
        args.add(int(dims));
        args.add(int(streams));
        // prompt rows: a block a row in 16-byte steps, the same per-element operations (fn_hc_normalize_cols' bits)
        if (rows > cuda.launch.few_rows and dims % 256 == 0 and streams <= 8 and (h | scale | out) % 16 == 0)
            return cuda.launch.launch(g.f.normalize_rows, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, s, &args);
        // a block a 256-column slice: the same stream sum in each, so fn_hc_normalize's bits with more blocks
        if (dims % 256 == 0) return cuda.launch.launch(g.f.normalize_cols, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(streams), .z = @intCast(dims / 256) }, .block = .{ .x = 256 } }, s, &args);
        try cuda.launch.launch(g.f.normalize, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(streams) }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn hcDenseMix(g: *const Glue, s: cuda.Stream, up: u64, norm: u64, mixed: u64, sums: u64, rows: usize, dims: usize, streams: usize) !void {
        var args: cuda.Args = .{};
        for ([_]u64{ up, norm, mixed, sums }) |v| args.add(v);
        args.add(int(dims));
        args.add(int(streams));
        // prompt rows: SMEM sigmoid LUT exact dense mix, each block stages the table once for its rows
        if (rows > cuda.launch.few_rows and mixLutOn() and dims % 256 == 0 and (up | norm | mixed) % 16 == 0) {
            var a: cuda.Args = .{};
            ptrs(&a, &.{ up, norm, mixed, sums });
            ints(&a, &.{ rows, dims, streams, 0 });
            return go(g.f.dense_mix_lut_smem, s, .{ @min(rows, g.sms * mix_lut_blocks_per_sm), 1, 1 }, @min(dims / 8, 320), 0, &a);
        }
        // prompt rows: a block a row in 16-byte steps, its row's mixed values in shared memory (33 floats a 32-column g
        if (rows > cuda.launch.few_rows and dims % 32 == 0 and dims / 32 * 33 * 4 <= 48 * 1024 and (up | norm | mixed) % 16 == 0)
            return cuda.launch.launch(g.f.dense_mix_rows, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 }, .shared = @intCast(dims / 32 * 33 * 4) }, s, &args);
        // eight 32-column groups a block, a warp each: fn_hc_dense_mix's bits with an eighth of its blocks
        try cuda.launch.launch(g.f.dense_mix8, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((dims / 32 + 7) / 8) }, .block = .{ .x = 256 } }, s, &args);
    }

    pub fn sharedSwiGLU(g: *const Glue, s: cuda.Stream, gate: u64, up: u64, act: u64, rows: usize, width: usize) !void {
        var a: cuda.Args = .{};
        ptrs(&a, &.{ gate, up, act });
        ints(&a, &.{width});
        try go(g.f.shared_swiglu, s, .{ rows, cdiv(width, 256), 1 }, 256, 0, &a);
    }

    pub fn sharedScatter(g: *const Glue, s: cuda.Stream, shared: u64, out: u64, rows: usize, dims: usize, slots: usize) !void {
        if (slots == 0) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ shared, out });
        ints(&a, &.{ dims, slots });
        try go(g.f.shared_scatter, s, .{ rows, cdiv(dims, 256), 1 }, 256, 0, &a);
    }

    pub fn hcReduceAct(g: *const Glue, s: cuda.Stream, part: u64, act: u64, xs: u64, inj: u64, sk: usize, rows: usize, streams: usize, low: usize, ndn: usize, has_inj: usize) !void {
        const cols = low + has_inj * streams;
        if (cols > 1024 or sk > 32) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ part, act, xs, inj });
        ints(&a, &.{ sk, rows, streams, low, has_inj, ndn });
        try go(g.f.reduce_act, s, .{ rows, 1, 1 }, @intCast(cdiv(@max(cols, low / 32), 32) * 32), 0, &a);
    }

    /// fn_hc_norm's 1 / rms of each row's streams [rows, streams].
    pub fn hcRinv(g: *const Glue, s: cuda.Stream, pss: u64, rinv: u64, eps: f32, rows: usize, dims: usize, nc: usize, streams: usize) !void {
        var a: cuda.Args = .{};
        ptrs(&a, &.{ pss, rinv });
        a.add(int(rows));
        a.add(eps);
        ints(&a, &.{ dims, nc, streams });
        try go(g.f.rinv, s, .{ cdiv(rows * streams, 256), 1, 1 }, 256, 0, &a);
    }

    /// hcMix with the normed values recomputed from the streams h, rinv and scale.
    pub fn hcMixH(g: *const Glue, s: cuda.Stream, up: u64, h: u64, rinv: u64, scale: u64, mixed: u64, xsm: u64, rows: usize, dims: usize, streams: usize) !void {
        if (dims % 32 != 0) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ up, h, rinv, scale, mixed, xsm });
        ints(&a, &.{ dims, streams });
        try go(g.f.mix_h, s, .{ rows, cdiv(dims, 256), 1 }, 256, 0, &a);
    }

    pub fn hcUpmix(g: *const Glue, s: cuda.Stream, act: u64, xs: u64, w: u64, sc: u64, b: u64, normed: u64, mixed: u64, xs_mixed: u64, rows: usize, n: usize, k: usize, dims: usize, streams: usize) !void {
        if (streams != 4 or dims % 32 != 0 or k % 32 != 0) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ act, xs, w, sc, b, normed, mixed, xs_mixed });
        ints(&a, &.{ rows, n, k, dims, streams });
        const shared: u32 = @intCast(16 * (k + 8) * 2 + streams * 16 * 32 * 4);
        try go(g.f.upmix, s, .{ cdiv(rows, 16), dims / 32, 1 }, 256, shared, &a);
    }

    /// hcUpmix that also keeps the up rows `up` [rows, n] bf16 the mix read, the same mixed bits.
    pub fn hcUpmixUp(g: *const Glue, s: cuda.Stream, act: u64, xs: u64, w: u64, sc: u64, b: u64, normed: u64, mixed: u64, xs_mixed: u64, up: u64, rows: usize, n: usize, k: usize, dims: usize, streams: usize) !void {
        if (streams != 4 or dims % 32 != 0 or k % 32 != 0) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ act, xs, w, sc, b, normed, mixed, xs_mixed, up });
        ints(&a, &.{ rows, n, k, dims, streams });
        const shared: u32 = @intCast(16 * (k + 8) * 2 + streams * 16 * 32 * 4);
        try go(g.f.upmix_up, s, .{ cdiv(rows, 16), dims / 32, 1 }, 256, shared, &a);
    }

    /// The normed streams times the down rows, each K slice's fp32 sums to `part` [sk, rows, n] (sk > 1).
    pub fn hcDown(g: *const Glue, s: cuda.Stream, h: u64, pss: u64, scale: u64, normed: u64, w: u64, sc: u64, b: u64, out: u64, part: u64, eps: f32, rows: usize, n: usize, k: usize, dims: usize, nc: usize, streams: usize, sk: usize) !void {
        _ = out;
        const per = k / 32 / sk;
        if (sk < 2 or k % (32 * sk) != 0 or dims % (per * 32) != 0) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ h, pss, scale, normed, w, sc, b, part });
        a.add(int(rows));
        a.add(eps);
        ints(&a, &.{ n, k, dims, nc, streams, sk });
        const shared: u32 = @intCast(16 * (per * 32 + 8) * 2 + 16 * per * 4);
        try go(g.f.down, s, .{ cdiv(rows, 16), cdiv(n, 64), sk }, 128, shared, &a);
    }

    /// hcWriteback then hcNormalize with `scale` into `norm`, one block a row: Flash Next's 2560 columns and 4 streams.
    pub fn hcWritebackNorm(g: *const Glue, s: cuda.Stream, h: u64, hout: u64, pss: u64, branch: u64, inj: u64, y: u64, wts: u64, scale: u64, norm: u64, eps: f32, rs: usize, rows: usize, dims: usize, streams: usize, mode: usize, topk: usize, slots: usize, world: usize) !void {
        return g.hcWritebackNormFeed(s, h, hout, pss, branch, inj, y, wts, scale, norm, eps, rs, rows, dims, streams, mode, topk, slots, world, null);
    }

    pub const hcWritebackNormFeed = feed_.hcWritebackNormFeed;
    pub const hcWritebackNormFeedTail = feed_.hcWritebackNormFeedTail;
    pub const hcReduceActFitq = feed_.hcReduceActFitq;
    pub const hcRotDown = feed_.hcRotDown;
    pub const spread_rows = feed_.spread_rows;
    pub const Spread = feed_.Spread;
    pub const spread_bytes = feed_.spread_bytes;
    pub const spreadAt = feed_.spreadAt;
    pub const hcRotDownSpread = feed_.hcRotDownSpread;
    pub const hcReadout = feed_.hcReadout;
    pub const hcInject = feed_.hcInject;
    pub const bf16_cnt_bytes = bf16_.cnt_bytes;
    pub const hcBf16Wbn = bf16_.hcBf16Wbn;
    pub const hcBf16Dn8Act = bf16_.hcBf16Dn8Act;
    pub const hcBf16Dn8 = bf16_.hcBf16Dn8;
    pub const hcBf16Dn16 = bf16_.hcBf16Dn16;
    pub const hcBf16Up32Mix = bf16_.hcBf16Up32Mix;
    pub const hcBf16Up32 = bf16_.hcBf16Up32;

    /// Mode 0: the streams' sums; 2: the MoE slots (fp32 y and weights) written back; 4: `world` fp32 K slices.
    pub fn hcWriteback(g: *const Glue, s: cuda.Stream, h: u64, hout: u64, pss: u64, branch: u64, inj: u64, y: u64, wts: u64, rs: usize, rows: usize, dims: usize, streams: usize, mode: usize, topk: usize, slots: usize, world: usize) !void {
        if (dims % 256 != 0 or streams > 8) return error.RowShape;
        var a: cuda.Args = .{};
        const grid: [3]usize = .{ rows, dims / 256, 1 };
        switch (mode) {
            0 => {
                ptrs(&a, &.{ h, pss });
                ints(&a, &.{ dims, streams });
                try go(g.f.wb0, s, grid, 256, 0, &a);
            },
            2 => {
                ptrs(&a, &.{ h, hout, pss, inj, y, wts });
                ints(&a, &.{ dims, streams, topk, slots });
                try go(g.f.wb_moe, s, grid, 256, 0, &a);
            },
            4 => {
                ptrs(&a, &.{ h, hout, pss, branch, inj });
                a.add(@as(i64, @intCast(rs)));
                ints(&a, &.{ dims, streams, world });
                try go(g.f.wb_slices, s, grid, 256, 0, &a);
            },
            5 => {
                ptrs(&a, &.{ h, hout, pss, branch, inj });
                ints(&a, &.{ dims, streams });
                try go(g.f.wb_bf16, s, grid, 256, 0, &a);
            },
            else => return error.RowShape,
        }
    }

    pub fn pleGate(g: *const Glue, s: cuda.Stream, keys: u64, vals: u64, h: u64, norm_key: u64, norm_query: u64, gated: u64, pss: u64, eps: f32, rows: usize, dims: usize, streams: usize) !void {
        var a: cuda.Args = .{};
        ptrs(&a, &.{ keys, vals, h, norm_key, norm_query, gated, pss });
        a.add(eps);
        ints(&a, &.{ dims, streams });
        try go(g.f.ple_gate, s, .{ rows, 1, 1 }, 512, 0, &a);
    }

    pub fn pleConv(g: *const Glue, s: cuda.Stream, gated: u64, pss: u64, norm_conv: u64, tail: u64, conv_w: u64, h: u64, hout: u64, nrow: u64, eps: f32, rows: usize, dims: usize, streams: usize, taps: usize, dilation: usize) !void {
        var a: cuda.Args = .{};
        ptrs(&a, &.{ gated, pss, norm_conv, tail, conv_w, h, hout, nrow });
        a.add(eps);
        ints(&a, &.{ dims, streams, taps, dilation });
        try go(g.f.ple_conv, s, .{ rows, cdiv(streams * dims, 512), 1 }, 512, 0, &a);
    }

    pub fn pleConvTree(g: *const Glue, s: cuda.Stream, gated: u64, pss: u64, norm_conv: u64, tail: u64, conv_w: u64, h: u64, hout: u64, nrow: u64, eps: f32, rows: usize, dims: usize, streams: usize, taps: usize, dilation: usize, tree_desc: u64) !void {
        var a: cuda.Args = .{};
        ptrs(&a, &.{ gated, pss, norm_conv, tail, conv_w, h, hout, nrow });
        a.add(eps);
        ints(&a, &.{ dims, streams, taps, dilation });
        a.add(tree_desc);
        try go(g.f.ple_conv_tree, s, .{ rows, cdiv(streams * dims, 512), 1 }, 512, 0, &a);
    }

    pub fn attnPrepTree(g: *const Glue, s: cuda.Stream, proj: u64, tree_desc: u64, q_scale: u64, k_scale: u64, i_scale: u64, inv: u64, q: u64, kc: u64, vc: u64, iq: u64, ikc: u64, eps: f32, rows: usize, h: Heads) !void {
        if (wt.head_dim != tile_head_dim) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ proj, tree_desc, q_scale, k_scale, i_scale, inv, q, kc, vc, iq, ikc });
        a.add(eps);
        ints(&a, &.{ h.projN(), h.q, h.kv, wt.index_heads, wt.index_dim, wt.half });
        const f = if (g.kv8) g.f.prep8_tree else g.f.prep_tree;
        try go(f, s, .{ rows, h.q + h.kv + wt.index_heads + 1, 1 }, tile_head_dim, 0, &a);
    }

    pub fn qsaScoresTree(g: *const Glue, s: cuda.Stream, iq: u64, pooled: u64, ikc: u64, ik_scale: u64, inv: u64, tree_desc: u64, sc: u64, eps: f32, nb: usize, rows: usize, blocks: usize) !void {
        if (wt.index_dim != 128 or wt.index_heads > 8) return error.RowShape;
        var a: cuda.Args = .{};
        ptrs(&a, &.{ iq, pooled, tree_desc, sc });
        ints(&a, &.{ nb, wt.index_heads, wt.index_ratio, wt.index_top });
        try go(g.f.scores_tree_prefix, s, .{ rows, cdiv(blocks, 64), 1 }, 256, 0, &a);
        var b: cuda.Args = .{};
        ptrs(&b, &.{ iq, ikc, ik_scale, inv, tree_desc, sc });
        b.add(eps);
        ints(&b, &.{ nb, wt.index_heads, wt.half, wt.index_ratio, wt.index_top });
        try go(g.f.scores_tree_tail, s, .{ rows, cdiv(rows, wt.index_ratio), 1 }, 128, 0, &b);
    }

    pub fn attnKeepTree(g: *const Glue, s: cuda.Stream, ak: @import("cuda_tree.zig").AttnKeep, kp_dev: u64, inv: u64, eps: f32) !void {
        if (ak.n_layers <= 0) return;
        var a: cuda.Args = .{};
        a.add(ak);
        a.add(kp_dev);
        a.add(inv);
        a.add(eps);
        ints(&a, &.{ wt.half, wt.index_ratio });
        try go(g.f.attn_keep_tree, s, .{ @intCast(ak.n_layers), 1, 1 }, 256, 0, &a);
    }

    /// On by default: 17..128-row router logits use 32x16/64x16 mid-batch MMA tiles (same bits).
    pub fn routeMidOn() bool {
        return true;
    }

    /// Router logits [rows, experts + 1] fp32: the experts' rows, then the shared expert's gate row (core route rows).
    pub fn routerMany(g: *const Glue, s: cuda.Stream, x: u64, w: u64, out: u64, x_stride: usize, rows: usize) !void {
        if (routeMidOn()) {
            try g.route.logitsMid(s, x, x_stride, w, out, rows, wt.dims, wt.experts_n + 1);
        } else {
            try g.route.logits(s, x, x_stride, w, out, rows, wt.dims, wt.experts_n + 1);
        }
    }

    /// Each row's top-k experts and the shared one: picks and weights [rows, slots] (core route rows).
    pub fn topkMany(g: *const Glue, s: cuda.Stream, logits: u64, pick: u64, wts: u64, rows: usize, slots: usize) !void {
        try g.route.topk(s, logits, wt.experts_n + 1, wt.experts_n, slots - 1, pick, wts, slots, rows, true);
    }

    /// On by default: fuse strided EP pick remap into warp top-k for M > 16 passes (same bits).
    pub fn topkEpFuseOn() bool {
        return true;
    }

    /// Warp top-k with fused strided EP pick remap into `picks_ep` (bit-identical to `topkMany` + `ep_picks_strided`).
    pub fn topkManyEp(g: *const Glue, s: cuda.Stream, logits: u64, pick: u64, wts: u64, picks_ep: u64, ep_first: usize, ep_stride: usize, ep_local: usize, rows: usize) !void {
        try g.route.topkEp(s, logits, wt.experts_n + 1, wt.experts_n, wt.slots - 1, pick, wts, wt.slots, rows, true, picks_ep, ep_first, ep_stride, ep_local);
    }

    /// On by default: decode rows <= 16 fuse router logits + top-k + optional TP2 EP remap into one launch;
    pub fn routeFuseOn() bool {
        return true;
    }

    /// Fused decode router + softmax top-k + optional strided EP remap in one launch (rows <= 16).
    pub fn routeFused(g: *const Glue, s: cuda.Stream, x: u64, x_stride: usize, w: u64, logits: u64, pick: u64, wts: u64, picks_ep: u64, ep_first: usize, ep_stride: usize, ep_local: usize, arrive: u64, rows: usize) !void {
        try g.route.fusedDecode(s, x, x_stride, w, logits, rows, wt.dims, wt.experts_n + 1, wt.experts_n, wt.slots - 1, pick, wts, wt.slots, true, picks_ep, ep_first, ep_stride, ep_local, arrive);
    }
};

test "every entry point has its own bit" {
    try std.testing.expectEqual(@as(u32, 1), entryBit("_embed"));
    try std.testing.expectEqual(@as(u32, 1) << 16, entryBit("_topk_rows"));
}

test "the attention tiles hold the model's heads" {
    try std.testing.expect(wt.head_dim == tile_head_dim and wt.q_heads / wt.kv_heads <= tile_heads);
}

test "Pg lays out as flashnext_attn.cu's: the table, elements a page at 8, positions a page at 16, 24 bytes" {
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(Pg));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(Pg, "ps"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(Pg, "ptok"));
}

test {
    _ = @import("cuda_paging_launch_test.zig");
    _ = @import("cuda_glue_shapes.zig");
    _ = @import("cuda_glue_lanes.zig");
    _ = bf16_;
}
