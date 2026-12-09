//! DFlash2 drafts for Flash Next (--drafter): incoai/Qwen3.8-Flash-Next-DFlash2 (Apache-2.0, read unmodified), after
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const mm = @import("dflash_mm.zig");
const fm = @import("cuda_fitq_matrix.zig");
const fp = @import("cuda_fitq_proj.zig");
const taps_mod = @import("dflash_taps.zig");
const select = @import("dflash_select.zig");
const block = @import("dflash_block.zig");
const ranks = @import("dflash_ranks.zig");
const frame = @import("dflash_frame.zig");
const graph = @import("dflash_graph.zig");
pub const policy_mod = @import("dflash_policy.zig");
pub const BLOCK: usize = 8;
pub const MASK: u32 = 248077;
pub const WIN: i64 = 2048; // the context window (and a ring's slots)
pub const LAYERS: usize = 5;
pub const D: usize = wt.dims;
pub const QH: usize = 32;
pub const HD: usize = 128;
pub const QW: usize = QH * HD; // the queries' width, 4096
pub const KVW: usize = 8 * HD;
pub const QKV: usize = QW + 2 * KVW;
pub const FF: usize = 7680;
pub const PROJ: usize = 4 * D / 16; // a conv's dynamic taps: 2 convs' 2 taps a 16-channel group
pub const RANK: usize = 256;
pub const TOPK: usize = 16;
pub const THETA: f32 = 10000;
pub const EPS: f32 = 1e-6;
pub const SCALE: f32 = 0.08838834764831845; // 128^-0.5
pub const VOCAB: usize = wt.vocab;
pub const BAND0_N: u32 = 98304;
pub const BAND1_OFF: u32 = 247936;
pub const BAND1_N: u32 = 384;
pub const BAND_COLS: usize = BAND0_N + BAND1_N;
pub const BAND_SHIFT: usize = BAND1_OFF - BAND0_N;

/// Saturating mid-vocab [BAND0_N, BAND1_OFF) hysteresis (+2 capped at 8 on hit, -1 on in-band) for banded fallback.
pub fn noteMidVocab(hits: *u8, token: u32) void {
    if (token >= BAND0_N and token < BAND1_OFF) {
        hits.* = @min(hits.* + 2, 8);
    } else if (hits.* > 0) hits.* -= 1;
}
pub const CH: usize = 16; // key chunks of the chunked attention (df_attn_part)
pub const CW: usize = 2 * TOPK; // a row's candidates: 16 ids, then 16 values' bits
pub const MAX_S: usize = 16; // streams one block pass drafts for
pub const MAX_M: usize = MAX_S * BLOCK; // block rows at most
pub const MAX_CTX: usize = 2048; // context rows one ingest takes
pub const STEP_ROWS: usize = 32 * 32; // a round's verify rows at most (its streams' windows)
pub const TAP_ROW: usize = taps_mod.row_bytes;
/// Device bytes a stream's context ring takes (K and V of every layer).
pub const ring_bytes: u64 = LAYERS * 2 * @as(u64, @intCast(WIN)) * KVW * 2;
/// flashnext_dflash's functions (glm_dflash.cu at Flash Next's width).
pub const Kernels = struct {
    tap: cuda.Function,
    block_qkv: cuda.Function,
    ctx_kv: cuda.Function,
    conv: cuda.Function,
    swiglu: cuda.Function,
    attn_fused: cuda.Function,
    attn_part: cuda.Function, // 8 keys ahead, then attn_merge: past ~500 keys at 3+ streams
    attn_mma: cuda.Function, // tensor cores (other bits), then attn_merge
    attn_merge: cuda.Function,
    top16_part: cuda.Function,
    top16_merge: cuda.Function,
    top16_lse_part: cuda.Function,
    top16_lse_merge: cuda.Function,
    select: cuda.Function,
    gather_taps: cuda.Function,
    select_tree: cuda.Function,
    rmsnorm: cuda.Function,
    rmsnorm_pred: cuda.Function,
    rmsnorm_pred_k: cuda.Function,
    stream0: cuda.Function,
    pub fn load(m: cuda.Module) !Kernels {
        var k: Kernels = undefined;
        inline for (@typeInfo(Kernels).@"struct".field_names) |n| @field(k, n) = try m.function("df_" ++ n);
        return k;
    }
};
/// A FITQ linear (a model.fitq drafter): its stacked members, each its own matrix reading the same input, and each
pub const FitqLin = struct {
    ms: [fp.most]fm.Fq = undefined,
    col: [fp.most]u32 = undefined,
    count: u8 = 0,
    n: usize = 0,
    k: usize = 0,
    /// `m` [r][k] stacked after the members so far.
    pub fn push(f: *FitqLin, m: fm.Fq) !void {
        if (f.count == fp.most or m.m.k != f.k) return error.DrafterLayout;
        f.ms[f.count] = m;
        f.col[f.count] = @intCast(f.n);
        f.count += 1;
        f.n += m.m.n;
    }
    /// The members from `first` on, stacked from column 0 (k | v of q | k | v: the same matrices, uploaded once).
    pub fn from(f: FitqLin, first: usize) !FitqLin {
        var o: FitqLin = .{ .k = f.k };
        for (f.ms[first..f.count]) |m| try o.push(m);
        return o;
    }
    /// The kit's call writing each member's columns of `out` (bf16 rows, pitch n); the kit finds it by (ms[0], out).
    pub fn call(f: FitqLin, out: u64) fp.Call {
        var c: fp.Call = .{};
        for (f.ms[0..f.count], f.col[0..f.count], 0..) |m, col, i| {
            c.ms[i] = m;
            c.outs[i] = out + @as(u64, col) * 2;
            c.ldo[i] = @intCast(f.n);
        }
        c.n = f.count;
        return c;
    }
};
/// A drafter linear: bf16 tiles (model.safetensors) or FITQ members on the drafter's kit (model.fitq).
pub const Lin = union(enum) { bf16: mm.Tiled, fitq: FitqLin };
pub const LayerW = struct { in_norm: u64, post_norm: u64, qn: u64, kn: u64, a_base: u64, m_base: u64, qkv: Lin, kv: Lin, o: Lin, gu: Lin, down: Lin, a_proj: Lin, m_proj: Lin };
/// A stream's drafter state: its ring, where its context starts, and its last verify's tap rows.
pub const Slot = struct {
    ring: cuda.DeviceBuffer,
    from: i64 = 0, // the first position the ring holds for this sequence
    v_step: u64 = 0, // the round whose verify wrote its rows (Drafter.rounds then)
    v_row0: usize = 0,
    v_rows: usize = 0,
    v_pos0: i64 = 0,
    mid_vocab_hits: u8 = 0,
    pub fn init(d: *const cuda.Driver) !Slot {
        return .{ .ring = try cuda.DeviceBuffer.alloc(d, ring_bytes) };
    }
    pub fn initIn(ring: cuda.DeviceBuffer) Slot {
        std.debug.assert(ring.len >= ring_bytes);
        return .{ .ring = ring };
    }
    pub fn takeRing(s: *Slot) cuda.DeviceBuffer {
        const b = s.ring;
        s.ring.ptr = 0;
        s.ring.len = 0;
        return b;
    }
    pub fn deinit(s: *Slot) void {
        s.ring.free();
    }
};
/// One stream's request: `n` rows of its last verify into its context first (0: none), its anchor at `pos`, its drafts.
pub const Req = struct {
    slot: *Slot,
    pos: i64,
    n: usize,
    anchor: u32,
    propose: bool = true,
    depth: u8 = BLOCK - 1,
    out: *[BLOCK - 1]u32,
    probs: *[BLOCK - 1]f64,
    path: ?[]const u32 = null,
    tree_nodes: u8 = 0,
    tree_branch: u8 = 4,
    tree_out: ?*[15]@import("cuda_tree.zig").NodeOut = null,
};
/// A round's requests sorted: their kept rows as context runs, and those that propose, in order.
pub const Sorted = struct { runs: []const Run, active: []const Req };
/// Each request's kept rows still in taps_step (written in round `rounds`) as a run, else its context restarts at its
pub fn sort(tap_bytes: usize, rounds: u64, taps_step: u64, reqs: []const Req, runs: *[MAX_S]Run, active: *[MAX_S]Req, lost: *u64) Sorted {
    var nr: usize = 0;
    var na: usize = 0;
    for (reqs) |q| {
        if (q.propose) {
            active[na] = q;
            na += 1;
        }
        const s = q.slot;
        if (q.n == 0) continue;
        if (s.v_step != rounds or q.n > s.v_rows or s.v_pos0 + @as(i64, @intCast(q.n)) != q.pos) {
            s.from = q.pos; // its verify rows were overwritten (or never written): its context restarts here
            lost.* += 1;
            continue;
        }
        runs[nr] = .{ .ring = s.ring.ptr, .taps = taps_step + s.v_row0 * tap_bytes, .n = q.n, .pos0 = s.v_pos0, .path = q.path, .row0 = s.v_row0 };
        nr += 1;
    }
    return .{ .runs = runs[0..nr], .active = active[0..na] };
}
/// TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS / _CONTEXT's defaults: at 5 streams and 2,048 tokens of mean context, the block
pub const plain_streams: usize = 5;
pub const plain_context: usize = 2048;
/// Where a draft call's streams draft none: at least `streams` of them whose mean context is at least `context`
pub const Plain = struct {
    streams: usize = plain_streams,
    context: usize = plain_context,
    /// Whether `n` streams whose contexts sum to `positions` run plain.
    pub fn holds(p: Plain, n: usize, positions: u64) bool {
        if (p.streams == 0 or p.context == 0 or n == 0 or n < p.streams) return false;
        return positions >= @as(u64, p.context) * n;
    }
};
/// The rank engine's byte gather for --tp 2 (fabric/tp's Mailbox.allGatherBytes behind it): `mine` (inside `all`) of
pub const Exchange = struct {
    ctx: *anyopaque,
    gather: *const fn (ctx: *anyopaque, mine: u64, all: u64, n: usize, stream: cuda.abi.Stream) anyerror!void,
    check: *const fn (ctx: *anyopaque) anyerror!void,
};
/// Context runs: `n` tap rows at `taps` (consecutive, or indexed by `path`), positions pos0.., into `ring`.
pub const Run = struct { ring: u64, taps: u64, n: usize, pos0: i64, path: ?[]const u32 = null, row0: usize = 0 };
/// Data-parallel stream partition across 2 ranks for `S` active streams in blockPass:
pub const Split = struct { off: usize, count: usize, half: usize, dp: bool };
pub fn splitStreams(world: usize, rank: usize, S: usize, dp_ok: bool) Split {
    if (world == 2 and S >= 2 and dp_ok) {
        const half = (S + 1) / 2;
        return .{
            .off = if (rank == 0) 0 else half,
            .count = if (rank == 0) half else S - half,
            .half = half,
            .dp = true,
        };
    }
    return .{ .off = 0, .count = S, .half = S, .dp = false };
}
/// Pinned async ingest, graph cache, parallel select, deferred ack.
pub fn overlapOptOn() bool {
    return true;
}

pub const CopySpan = graph.CopySpan;
pub const coalesceRuns = graph.coalesceRuns;
pub const IngestGraphKey = graph.IngestGraphKey;
pub const IngestGraphCache = graph.IngestGraphCache;
pub const BlockGraphKey = graph.BlockGraphKey;
pub const BlockGraphCache = graph.BlockGraphCache;
pub const Drafter = struct {
    config: @import("dflash2_config.zig").Config = .{},
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    module: cuda.Module,
    mm_module: cuda.Module,
    k: Kernels,
    mk: mm.Kernels,
    weights: cuda.DeviceBuffer,
    layers: [LAYERS]LayerW = undefined,
    fc: Lin = undefined,
    hproj: Lin = undefined,
    /// A model.fitq drafter's FITQ kernels, uploads, and planned tables (null: bf16).
    kit: ?*fp.Kit = null,
    hnorm: u64 = 0,
    norm: u64 = 0,
    pred: []u16 = &.{}, // host copy of selector codebooks (TP=2 & OOM fallback)
    succ: []u16 = &.{},
    codebooks: ?cuda.DeviceBuffer = null, // device-resident pred + succ bf16 [2][VOCAB][RANK] (~242.5 MiB)
    pred_dev: u64 = 0,
    succ_dev: u64 = 0,
    temp: f64 = 1.0, // the selector's softmax temperature for the drafts' chances
    tap_rows: usize, // taps_prefill's rows: a prompt chunk's at most
    scratch: cuda.DeviceBuffer = undefined,
    rounds: u64 = 0, // verify rounds so far: a slot's rows are still in taps_step while its v_step is the latest
    cursor: usize = 0, // taps_step's next free row in this round
    lost: u64 = 0, // drafts whose verify rows were gone (their context restarted)
    calls: u64 = 0,
    log: u64 = 0,
    tip: bool = false, // TF_FLASHNEXT_DFLASH2_KERNELS=0: the tip's kernels and launches (A/B runs; mk.tip the same: bf1
    plain: Plain = .{}, // TF_FLASHNEXT_DFLASH2_PLAIN_*: where a round's streams draft none
    asks: u64 = 0, // the lanes' draft calls (TF_FLASHNEXT_DEPTH_LOG=2 counts them)
    plain_asks: u64 = 0, // and those the plain rule made plain
    suffix_rounds: u64 = 0, // draft requests evaluated when TF_DFLASH2_SUFFIX=1 (0 when flag OFF)
    suffix_hits: u64 = 0, // rounds served by in-session suffix fallback (skips DFlash2 block pass)
    suffix_tokens_proposed: u64 = 0, // total suffix draft tokens proposed across active session
    policy: policy_mod.DraftPolicy = .{}, // online empirical cost_ms(t) + 9-bin chance_rate(p)
    policy_mode: policy_mod.Mode = .empirical,
    explicit_row_cost: ?f64 = null, // TF_DFLASH2_ROW_COST explicit override
    use_legacy_stop: bool = false, // TF_FLASHNEXT_CONFIDENCE without TF_DFLASH2_ROW_COST
    skip_ingest: bool = true, // TF_DFLASH2_SKIP_INGEST (default on): skip drafter ingest & use plain round when plain holds
    plain_acc_min: f64 = 0.0, // TF_DFLASH2_PLAIN_ACC: adaptive plain fallback when c>=5, mean_ctx>=plain_ctx, mean(acc_ema)<plain_acc_min
    plain_probe_period: u64 = 32, // TF_DFLASH2_PLAIN_PROBE: probe 1 draft round every N adaptive-plain rounds
    adaptive_plain_streak: u64 = 0,
    last_skip_plain: bool = false, // true when the latest draft() chose fast skip_ingest plain (static or adaptive)
    max_draft_c4: usize = 0, // TF_DFLASH2_MAX_DRAFT_C4 (0 = uncapped 7)
    policy_log: bool = false, // TF_DFLASH2_POLICY_LOG=1: periodic empirical cost/chance summary
    sm_major: u32 = 0,
    sm_minor: u32 = 0,
    sms: u32 = 0,
    // Contamination-free verify timing handed from verifyFn to draft() for online DraftPolicy
    last_verify_ms: f64 = 0.0,
    last_verify_streams: usize = 0,
    last_verify_rows: usize = 0,
    last_verify_round: u64 = 0,
    last_verify_had_plain_only: bool = false,
    mma: bool = false, // TF_FLASHNEXT_DFLASH2_ATTN_MMA (default on): the block's attention past 512 keys on tensor core
    head64: bool = true, // TF_FLASHNEXT_DFLASH2_HEAD64 (default on): compact pred rows (skip slot 0) + 2x<=64 _8p FITQ
    banded: bool = true, // TF_FLASHNEXT_DFLASH2_BANDED (default on): per-stream 2-band plain8 drafter LM head
    // --tp 2: this rank's half of the target's vocabulary heads its drafts; each row's 16 best a half, exchanged
    world: usize = 1,
    rank: usize = 0,
    exchange: ?Exchange = null,
    xg: ?cuda.DeviceBuffer = null, // [world][rows][CW]: every rank's 16 best a row, in rank order
    cand_ranks: []i32 = &.{}, // xg on the host, merged into cand as one card's
    // device scratch (carved by dflash_load)
    x: u64 = 0,
    y: u64 = 0,
    y2: u64 = 0,
    dyn: u64 = 0,
    qkv: u64 = 0,
    q: u64 = 0,
    kb: u64 = 0,
    vb: u64 = 0,
    att: u64 = 0,
    a: u64 = 0,
    gu: u64 = 0,
    act: u64 = 0,
    g: u64 = 0,
    logits: u64 = 0,
    part: u64 = 0,
    cin: u64 = 0,
    c1: u64 = 0,
    ctx: u64 = 0,
    ckv: u64 = 0,
    taps_step: u64 = 0,
    taps_prefill: u64 = 0,
    ids: u64 = 0,
    bpos: u64 = 0,
    rings: u64 = 0,
    starts: u64 = 0,
    froms: u64 = 0,
    cpos: u64 = 0,
    crings: u64 = 0,
    gtk: u64 = 0,
    pv: u64 = 0,
    pi: u64 = 0,
    pm: u64 = 0,
    pl: u64 = 0,
    plse: u64 = 0,
    tail_lse: u64 = 0,
    sel_out: u64 = 0,
    tap_path: u64 = 0,
    pacc: u64 = 0,
    // host tables
    h_ids: [MAX_M]i32 = undefined,
    h_bpos: [MAX_M]i32 = undefined,
    h_rings: [MAX_S]u64 = undefined,
    h_starts: [MAX_S]i64 = undefined,
    h_froms: [MAX_S]i64 = undefined,
    h_cpos: []i64 = &.{},
    h_crings: []u64 = &.{},
    cand: []i32 = &.{}, // candidates [MAX_M][CW]
    gh: []f32 = &.{}, // the selector's hidden projections [MAX_M][RANK]
    h_dl: ?cuda.HostBuffer = null, // pinned download staging for cand/cand_ranks + gh (single sync on rank 0)
    h_ul: ?cuda.HostBuffer = null, // pinned upload staging for blockPass tables (ids, bpos, rings, starts, froms)
    h_ingest_ul: ?cuda.HostBuffer = null, // pinned upload staging for ingest tables (cpos, crings)
    h_fused_ul: ?cuda.HostBuffer = null, // fixed-offset pinned staging for fused graph HtoD metadata
    h_sel_dl: ?cuda.HostBuffer = null, // pinned 56 B/stream download staging for GPU df_select output
    dl_done: ?cuda.Event = null, // signaled right after downloadAsync so keepMany can overlap host select()
    block_graphs: BlockGraphCache = .{}, // DF-5: CUDA-graphed dflash_block.pass executables keyed by (S, attn_mode, dp,
    block_graphs_gen: u64 = 0, // last e.fitq.gen seen; mismatch clears stale block graphs immediately
    ingest_graphs: IngestGraphCache = .{}, // B3: CUDA-graphed dflash_block.ingestPass executables keyed by (n, kit_gen)
    ingest_graphs_gen: u64 = 0,
    fused_graphs: block.FusedGraphCache = .{}, // single-graph Ingest+Block+Head+GPU-Select+DtoH
    fused_graphs_gen: u64 = 0,
    graph_off: bool = false, // set true if CUDA graph capture fails so passes fall back cleanly to eager
    p5: ?*@import("dflash_p5.zig").State = null,
    pub const load = @import("dflash_load.zig").load;
    pub fn deinit(dr: *Drafter) void {
        dr.fused_graphs.clear();
        dr.block_graphs.clear();
        dr.ingest_graphs.clear();
        if (dr.p5) |p| p.deinit(dr.gpa);
        if (dr.kit) |kit| kit.deinit(dr.gpa);
        if (dr.codebooks) |*cb| cb.free();
        dr.scratch.free();
        dr.weights.free();
        dr.module.unload();
        dr.mm_module.unload();
        if (dr.xg) |*b| b.free();
        if (dr.h_dl) |*b| b.free();
        if (dr.h_ul) |*b| b.free();
        if (dr.h_ingest_ul) |*b| b.free();
        if (dr.h_fused_ul) |*b| b.free();
        if (dr.h_sel_dl) |*b| b.free();
        if (dr.dl_done) |*ev| ev.deinit();
        const g = dr.gpa;
        g.free(dr.pred);
        g.free(dr.succ);
        g.free(dr.h_cpos);
        g.free(dr.h_crings);
        g.free(dr.cand);
        g.free(dr.cand_ranks);
        g.free(dr.gh);
        g.destroy(dr);
    }

    /// --tp 2 (copied on both ranks): the target's head covers this rank's vocabulary rows [rank * VOCAB / world, +
    pub fn splitVocab(dr: *Drafter, world: usize, rank: usize, x: Exchange) !void {
        if (world != 2 or rank >= world) return error.BadRank;
        var xg = try cuda.DeviceBuffer.alloc(dr.d, world * MAX_M * CW * 4);
        errdefer xg.free();
        dr.cand_ranks = try dr.gpa.alloc(i32, world * MAX_M * CW);
        dr.xg = xg;
        dr.world = world;
        dr.rank = rank;
        dr.exchange = x;
    }

    /// Where a prompt chunk's taps go (rows from 0).
    pub fn promptTaps(dr: *const Drafter) taps_mod.Taps {
        return .{ .config = dr.config, .f = dr.k.tap, .out = dr.taps_prefill };
    }

    /// Where the next verify pass's taps go: this round's next free rows.
    pub fn stepTaps(dr: *const Drafter) taps_mod.Taps {
        return .{ .config = dr.config, .f = dr.k.tap, .out = dr.taps_step + dr.cursor * dr.config.tapBytes() };
    }

    /// A new verify round: its windows' taps start at taps_step's first row, the last round's rows retired.
    pub fn beginRound(dr: *Drafter) void {
        dr.rounds += 1;
        dr.cursor = 0;
    }

    /// A verify wrote `rows` tap rows at the cursor for `slot`'s positions pos0..: they stay until the next round.
    pub fn noteVerify(dr: *Drafter, slot: *Slot, rows: usize, pos0: usize) !void {
        if (dr.cursor + rows > STEP_ROWS) return error.DrafterRoundTooWide;
        slot.v_step = dr.rounds;
        slot.v_row0 = dr.cursor;
        slot.v_rows = rows;
        slot.v_pos0 = @intCast(pos0);
        dr.cursor += rows;
    }

    /// Whether the next verify's `rows` taps fit this round's rows.
    pub fn fits(dr: *const Drafter, rows: usize) bool {
        return dr.cursor + rows <= STEP_ROWS;
    }

    /// A fresh sequence on `slot` whose rows are tapped from position `from` (0, or a kept prompt state's).
    pub fn restart(_: *Drafter, slot: *Slot, from: usize) void {
        slot.from = @intCast(from);
        slot.v_rows = 0;
        slot.mid_vocab_hits = 0;
    }

    /// A prompt chunk on `slot` (rows start.. of a `len`-id prompt, taps in taps_prefill): those in the last window.
    pub fn prompt(dr: *Drafter, stream: cuda.Stream, slot: *Slot, start: usize, rows: usize, len: usize) !void {
        return dr.promptAt(stream, slot, 0, start, rows, len);
    }

    /// `prompt` for a chunk whose taps start at row `row0` of taps_prefill (several streams' chunks in one pass).
    pub fn promptAt(dr: *Drafter, stream: cuda.Stream, slot: *Slot, row0: usize, start: usize, rows: usize, len: usize) !void {
        const run = (try promptRun(dr.config.tapBytes(), slot.ring.ptr, dr.taps_prefill + row0 * dr.config.tapBytes(), start, rows, len, dr.tap_rows)) orelse return;
        try dr.ingest(stream, &.{run});
    }

    /// The runs' rows through fc, the hidden norm and each layer's k, v into their rings.
    pub fn ingest(dr: *Drafter, stream: cuda.Stream, runs: []const Run) !void {
        var n: usize = 0;
        for (runs) |r| n += r.n;
        if (n == 0) return;
        if (n > MAX_CTX) return error.DrafterContextTooWide;
        var any_path = false;
        for (runs) |r| if (r.path) |pt| if (!@import("cuda_tree.zig").isPrefixPath(pt)) {
            any_path = true;
            break;
        };
        if (overlapOptOn() and runs.len <= MAX_S and !any_path) {
            var spans: [MAX_S]CopySpan = undefined;
            for (coalesceRuns(dr.config.tapBytes(), runs, &spans)) |sp| {
                try block.copy(stream, dr.cin + sp.dst_row * dr.config.tapBytes(), sp.taps, sp.n * dr.config.tapBytes());
            }
            const half_bytes = MAX_CTX * 8;
            if (dr.h_ingest_ul == null) dr.h_ingest_ul = try cuda.HostBuffer.alloc(dr.d, half_bytes * 2);
            const ul = dr.h_ingest_ul.?.bytes;
            const p_cpos: [*]i64 = @ptrCast(@alignCast(ul.ptr));
            const p_crings: [*]u64 = @ptrCast(@alignCast(ul.ptr + half_bytes));
            var row: usize = 0;
            for (runs) |r| {
                for (0..r.n) |j| {
                    p_cpos[row + j] = r.pos0 + @as(i64, @intCast(j));
                    p_crings[row + j] = r.ring;
                }
                row += r.n;
            }
            try block.upload(stream, dr.cpos, ul[0 .. n * 8]);
            try block.upload(stream, dr.crings, ul[half_bytes..][0 .. n * 8]);
            try block.ingestPassCached(dr, stream, n);
            return;
        }
        var row: usize = 0;
        const tb = dr.config.tapBytes();
        for (runs) |r| {
            if (r.path) |pt| {
                for (pt[0..r.n], 0..) |src_r, j| {
                    try block.copy(stream, dr.cin + (row + j) * tb, r.taps + @as(usize, src_r) * tb, tb);
                }
            } else {
                try block.copy(stream, dr.cin + row * tb, r.taps, r.n * tb);
            }
            for (0..r.n) |j| {
                dr.h_cpos[row + j] = r.pos0 + @as(i64, @intCast(j));
                dr.h_crings[row + j] = r.ring;
            }
            row += r.n;
        }
        try block.upload(stream, dr.cpos, std.mem.sliceAsBytes(dr.h_cpos[0..n]));
        try block.upload(stream, dr.crings, std.mem.sliceAsBytes(dr.h_crings[0..n]));
        try block.ingestPass(dr, stream, n);
    }

    /// In-flight DFlash2 block pass queued up through downloadAsync + dl_done event (before host select).
    pub const PendingDraft = struct {
        active: []const Req = &.{},
        M: usize = 0,
        p_rows: usize = BLOCK - 1,
        cbytes: usize = 0,
        gbytes: usize = 0,
        gpu_selected: bool = false,
        banded_mask: u64 = 0,
        tree_nodes: usize = 0,
    };

    fn cpuSelectForced() bool {
        const raw = std.c.getenv("TF_DFLASH2_CPU_SELECT") orelse return false;
        return std.mem.eql(u8, std.mem.span(raw), "1");
    }

    /// Kept rows into each context, then one block pass for the proposing streams (up to MAX_S): up to 7 drafts.
    pub fn draft(dr: *Drafter, comptime Tri: type, e: anytype, tri: Tri, reqs: []const Req) !void {
        var chosen: [MAX_S]Req = undefined;
        const pending = try dr.draftBegin(Tri, e, tri, reqs, &chosen);
        try dr.draftFinish(pending);
    }

    /// Queue ingest + blockPass + async downloads + dl_done event without blocking the host stream.
    /// On TP=1 with device-resident codebooks, fuses HtoD + Ingest + Block + Head + Top16-LSE + df_select + 56 B DtoH into ONE graph.
    pub fn draftBegin(dr: *Drafter, comptime Tri: type, e: anytype, tri: Tri, reqs: []const Req, chosen: *[MAX_S]Req) !PendingDraft {
        if (reqs.len == 0) return .{};
        if (reqs.len > MAX_S) return error.TooManyStreams;
        const stream = e.stream.*;
        var runs: [MAX_S]Run = undefined;
        const sorted = sort(dr.config.tapBytes(), dr.rounds, dr.taps_step, reqs, &runs, chosen, &dr.lost);
        const active = sorted.active;
        var n_ingest: usize = 0;
        for (sorted.runs) |r| n_ingest += r.n;
        if (active.len > 0 and dr.world == 1 and dr.pred_dev != 0 and dr.succ_dev != 0 and n_ingest <= 64 and !cpuSelectForced()) {
            const S = active.len;
            const tree_mod = @import("cuda_tree.zig");
            const tree_nodes: usize = if (S == 1 and active[0].tree_out != null) active[0].tree_nodes else 0;
            const tree_branch: usize = if (tree_nodes > 0) active[0].tree_branch else 4;
            var p_rows: usize = 1;
            for (active, 0..) |q, i| {
                noteMidVocab(&q.slot.mid_vocab_hits, q.anchor);
                dr.stage(i, q.slot.ring.ptr, q.pos, q.slot.from, q.anchor);
                const d_req: usize = if (q.depth == 0 or q.depth > BLOCK - 1) BLOCK - 1 else q.depth;
                if (d_req > p_rows) p_rows = d_req;
            }
            const M = S * (if (dr.head64) p_rows else BLOCK);
            const banded_mask = block.bandedMask(dr, e, M, active);
            var any_nonprefix_path = false;
            for (sorted.runs) |r| if (r.path) |pt| if (!tree_mod.isPrefixPath(pt)) {
                any_nonprefix_path = true;
                break;
            };
            const gather_taps = any_nonprefix_path and sorted.runs.len == 1 and n_ingest > 0 and n_ingest <= tree_mod.max_rows;
            const tap_row0: u32 = if (gather_taps) @intCast(sorted.runs[0].row0) else 0;
            var spans: [MAX_S]CopySpan = undefined;
            const coalesced = if (n_ingest > 0 and !any_nonprefix_path) coalesceRuns(dr.config.tapBytes(), sorted.runs, &spans) else spans[0..0];
            const direct_taps = n_ingest == 0 or (!any_nonprefix_path and coalesced.len == 1 and coalesced[0].taps == dr.taps_step);
            if (n_ingest > 0 and !direct_taps and !gather_taps) {
                if (any_nonprefix_path) {
                    const tb = dr.config.tapBytes();
                    var dst_row: usize = 0;
                    for (sorted.runs) |r| {
                        if (r.path) |pt| {
                            for (pt[0..r.n], 0..) |src_r, j| {
                                try block.copy(stream, dr.cin + (dst_row + j) * tb, r.taps + @as(usize, src_r) * tb, tb);
                            }
                        } else {
                            try block.copy(stream, dr.cin + dst_row * tb, r.taps, r.n * tb);
                        }
                        dst_row += r.n;
                    }
                } else {
                    for (coalesced) |sp| {
                        try block.copy(stream, dr.cin + sp.dst_row * dr.config.tapBytes(), sp.taps, sp.n * dr.config.tapBytes());
                    }
                }
            }
            if (dr.h_fused_ul == null) dr.h_fused_ul = try cuda.HostBuffer.alloc(dr.d, block.fused_ul_bytes);
            if (dr.h_sel_dl == null) dr.h_sel_dl = try cuda.HostBuffer.alloc(dr.d, MAX_S * (BLOCK - 1) * 8);
            const ul = dr.h_fused_ul.?.bytes;
            if (n_ingest > 0) {
                const p_cpos: [*]i64 = @ptrCast(@alignCast(ul.ptr + block.fused_off_cpos));
                const p_crings: [*]u64 = @ptrCast(@alignCast(ul.ptr + block.fused_off_crings));
                var row: usize = 0;
                for (sorted.runs) |r| {
                    for (0..r.n) |j| {
                        p_cpos[row + j] = r.pos0 + @as(i64, @intCast(j));
                        p_crings[row + j] = r.ring;
                    }
                    row += r.n;
                }
                if (gather_taps) {
                    const p_path: [*]i32 = @ptrCast(@alignCast(ul.ptr + block.fused_off_tap_path));
                    const pt = sorted.runs[0].path.?;
                    for (0..n_ingest) |j| p_path[j] = @intCast(pt[j]);
                }
            }
            const my_m = S * BLOCK;
            @memcpy(ul[block.fused_off_ids..][0 .. my_m * 4], std.mem.sliceAsBytes(dr.h_ids[0..my_m]));
            @memcpy(ul[block.fused_off_bpos..][0 .. my_m * 4], std.mem.sliceAsBytes(dr.h_bpos[0..my_m]));
            @memcpy(ul[block.fused_off_rings..][0 .. S * 8], std.mem.sliceAsBytes(dr.h_rings[0..S]));
            @memcpy(ul[block.fused_off_starts..][0 .. S * 8], std.mem.sliceAsBytes(dr.h_starts[0..S]));
            @memcpy(ul[block.fused_off_froms..][0 .. S * 8], std.mem.sliceAsBytes(dr.h_froms[0..S]));
            try block.fusedDraftPass(dr, Tri, e, tri, S, p_rows, n_ingest, direct_taps, banded_mask, .{
                .tree_nodes = @intCast(tree_nodes),
                .tree_branch = @intCast(tree_branch),
                .gather_taps = gather_taps,
                .tap_row0 = tap_row0,
            });
            if (dr.dl_done == null) dr.dl_done = try cuda.Event.init(dr.d, false);
            try dr.dl_done.?.record(stream);
            return .{ .active = active, .M = M, .p_rows = p_rows, .gpu_selected = true, .banded_mask = banded_mask, .tree_nodes = tree_nodes };
        }
        try dr.ingest(stream, sorted.runs);
        if (active.len == 0) return .{};
        const S = active.len;
        var p_rows: usize = 1;
        for (active, 0..) |q, i| {
            noteMidVocab(&q.slot.mid_vocab_hits, q.anchor);
            dr.stage(i, q.slot.ring.ptr, q.pos, q.slot.from, q.anchor);
            const d_req: usize = if (q.depth == 0 or q.depth > BLOCK - 1) BLOCK - 1 else q.depth;
            if (d_req > p_rows) p_rows = d_req;
        }
        const M = S * (if (dr.head64) p_rows else BLOCK);
        const banded_mask = block.bandedMask(dr, e, M, active);
        try dr.blockPass(Tri, e, tri, S, p_rows, banded_mask);
        const single_cand = dr.world == 1;
        const cbytes = (if (single_cand) M * CW else dr.world * M * CW) * 4;
        const gbytes = M * RANK * 4;
        const need_dl = cbytes + gbytes;
        if (dr.h_dl == null or dr.h_dl.?.bytes.len < need_dl) {
            if (dr.h_dl) |*b| b.free();
            dr.h_dl = null;
            const cap_dl = @max(need_dl, dr.world * MAX_M * CW * 4 + MAX_M * RANK * 4);
            dr.h_dl = try cuda.HostBuffer.alloc(dr.d, cap_dl);
        }
        const dl = dr.h_dl.?.bytes;
        try block.downloadAsync(stream, dl[0..cbytes], if (single_cand) dr.gtk else dr.xg.?.ptr);
        try block.downloadAsync(stream, dl[cbytes..][0..gbytes], dr.g);
        if (dr.dl_done == null) dr.dl_done = try cuda.Event.init(dr.d, false);
        try dr.dl_done.?.record(stream);
        return .{ .active = active, .M = M, .p_rows = p_rows, .cbytes = cbytes, .gbytes = gbytes, .banded_mask = banded_mask };
    }

    /// Wait only for `dl_done` (allowing later GPU work like keepMany to overlap), then read GPU-selected picks or run host select.
    pub fn draftFinish(dr: *Drafter, p: PendingDraft) !void {
        if (p.active.len == 0) return;
        try dr.dl_done.?.synchronize();
        if (p.gpu_selected) {
            if (p.tree_nodes > 0) {
                const NodeOut = @import("cuda_tree.zig").NodeOut;
                const nodes: [*]const NodeOut = @ptrCast(@alignCast(dr.h_sel_dl.?.bytes.ptr));
                const dst = p.active[0].tree_out.?;
                for (0..p.tree_nodes) |i| dst[i] = nodes[i];
            } else {
                const SelPair = extern struct { id: u32, prob: f32 };
                const pairs: [*]const SelPair = @ptrCast(@alignCast(dr.h_sel_dl.?.bytes.ptr));
                for (p.active, 0..) |q, i| {
                    const base = i * p.p_rows;
                    for (0..p.p_rows) |d| {
                        q.out[d] = pairs[base + d].id;
                        q.probs[d] = @as(f64, pairs[base + d].prob);
                    }
                }
            }
        } else {
            if (dr.world > 1) try dr.exchange.?.check(dr.exchange.?.ctx);
            const dl = dr.h_dl.?.bytes;
            const dl_i32: [*]const i32 = @ptrCast(@alignCast(dl.ptr));
            const cand_view: []const i32 = if (dr.world == 1)
                dl_i32[0 .. p.M * CW]
            else blk: {
                ranks.merge(dr.world, p.M, dl_i32[0 .. dr.world * p.M * CW], dr.cand);
                break :blk dr.cand[0 .. p.M * CW];
            };
            const dl_f32: [*]const f32 = @ptrCast(@alignCast(dl.ptr + p.cbytes));
            select.selectBatch(dr, cand_view, dl_f32[0 .. p.M * RANK], p.active, p.p_rows, p.banded_mask);
        }
        if (dr.log > dr.calls) for (p.active, 0..) |q, i| std.log.info(
            "dflash2 round {d}: pos {d} kept {d} anchor {d} banded {d} drafts {any} probs {any}",
            .{ dr.calls, q.pos, q.n, q.anchor, @intFromBool((p.banded_mask & (@as(u64, 1) << @intCast(i))) != 0), q.out[0..p.p_rows], q.probs[0..p.p_rows] },
        );
        if (dr.calls % 1024 == 1023) std.log.info("dflash2: {d} block passes, {d} contexts restarted", .{ dr.calls + 1, dr.lost });
        dr.calls += 1;
    }

    /// Block row `i`'s stream: its ring, its anchor at `pos`, its context from `from`.
    fn stage(dr: *Drafter, i: usize, ring: u64, pos: i64, from: i64, anchor: u32) void {
        dr.h_rings[i] = ring;
        dr.h_starts[i] = pos;
        dr.h_froms[i] = from;
        for (0..BLOCK) |t| {
            dr.h_ids[i * BLOCK + t] = @intCast(if (t == 0) anchor else MASK);
            dr.h_bpos[i * BLOCK + t] = @intCast(pos + @as(i64, @intCast(t)));
        }
    }

    /// The staged rows' tables onto the device (via pinned staging), then the block pass for `S` streams.
    fn blockPass(dr: *Drafter, comptime Tri: type, e: anytype, tri: Tri, S: usize, p_rows: usize, banded_mask: u64) !void {
        const stream = e.stream.*;
        const sp = splitStreams(dr.world, dr.rank, S, !dr.tip and e.model().head.fitq != null);
        const my_s = sp.count;
        const my_m = my_s * BLOCK;
        const off_m = sp.off * BLOCK;
        const ul_cap = MAX_M * 4 + MAX_M * 4 + MAX_S * 8 * 3;
        if (dr.h_ul == null) dr.h_ul = try cuda.HostBuffer.alloc(dr.d, ul_cap);
        const ul = dr.h_ul.?.bytes;
        const b_ids = my_m * 4;
        const b_bpos = my_m * 4;
        const b_s = my_s * 8;
        const o1 = b_ids;
        const o2 = o1 + b_bpos;
        const o3 = o2 + b_s;
        const o4 = o3 + b_s;
        @memcpy(ul[0..b_ids], std.mem.sliceAsBytes(dr.h_ids[off_m..][0..my_m]));
        @memcpy(ul[o1..][0..b_bpos], std.mem.sliceAsBytes(dr.h_bpos[off_m..][0..my_m]));
        @memcpy(ul[o2..][0..b_s], std.mem.sliceAsBytes(dr.h_rings[sp.off..][0..my_s]));
        @memcpy(ul[o3..][0..b_s], std.mem.sliceAsBytes(dr.h_starts[sp.off..][0..my_s]));
        @memcpy(ul[o4..][0..b_s], std.mem.sliceAsBytes(dr.h_froms[sp.off..][0..my_s]));
        try block.upload(stream, dr.ids, ul[0..b_ids]);
        try block.upload(stream, dr.bpos, ul[o1..][0..b_bpos]);
        try block.upload(stream, dr.rings, ul[o2..][0..b_s]);
        try block.upload(stream, dr.starts, ul[o3..][0..b_s]);
        try block.upload(stream, dr.froms, ul[o4..][0..b_s]);
        try block.pass(dr, Tri, e, tri, S, p_rows, sp, banded_mask);
    }

    /// --tp 2, rank 1: rank 0's drafter call from its lanes (dflash_frame), `slots[w]` lane w's ring.
    pub fn replay(dr: *Drafter, comptime Tri: type, e: anytype, tri: Tri, lanes: []const frame.Lane, slots: []const *Slot) !void {
        if (lanes.len != slots.len) return error.BadDrafterLane;
        if (lanes.len > MAX_S) return error.TooManyStreams;
        var runs: [MAX_S]Run = undefined;
        const got = replayRuns(dr.config.tapBytes(), dr.taps_step, lanes, slots, &runs);
        try dr.ingest(e.stream.*, got);
        var S: usize = 0;
        var p_rows: usize = 1;
        for (lanes, slots) |l, s| if (l.flags & frame.propose != 0) {
            dr.stage(S, s.ring.ptr, l.pos, l.from, l.anchor);
            const d_req = frame.laneDepth(l.flags);
            if (d_req > p_rows) p_rows = d_req;
            S += 1;
        };
        if (S == 0) return;
        try dr.blockPass(Tri, e, tri, S, p_rows, 0);
        dr.calls += 1;
    }
};

/// Rank 1's context runs for rank 0's lanes, each ring's start set as rank 0 left it: a lane's kept rows at its taps
pub fn replayRuns(tap_bytes: usize, taps_step: u64, lanes: []const frame.Lane, slots: []const *Slot, runs: *[MAX_S]Run) []const Run {
    var n: usize = 0;
    for (lanes, slots) |l, s| {
        s.from = l.from;
        if (l.kept == 0) continue;
        runs[n] = .{ .ring = s.ring.ptr, .taps = taps_step + @as(u64, l.taps_row) * tap_bytes, .n = l.kept, .pos0 = l.pos - l.kept };
        n += 1;
    }
    return runs[0..n];
}

/// Prompt context retained in the window; cap is the prompt tap buffer's rows.
pub fn promptRun(tap_bytes: usize, ring: u64, taps: u64, start: usize, rows: usize, len: usize, cap: usize) !?Run {
    if (start > len or rows > len - start) return error.BadPromptContext;
    if (rows > cap) return error.DrafterContextTooWide;
    const keep_from = len -| @as(usize, @intCast(WIN));
    if (start + rows <= keep_from) return null;
    const lo = keep_from -| start;
    return .{ .ring = ring, .taps = taps + lo * tap_bytes, .n = rows - lo, .pos0 = @intCast(start + lo) };
}

test {
    _ = @import("dflash_test.zig");
    _ = @import("dflash_block.zig");
    _ = @import("dflash_select.zig");
    _ = @import("dflash_policy.zig");
    _ = @import("cuda_lanes_dflash.zig");
}
