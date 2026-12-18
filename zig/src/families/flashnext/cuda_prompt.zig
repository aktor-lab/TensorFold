//! The loaded engine and one stream's caches: prompts and windows on the batched pass, decode rounds over streams.
const std = @import("std");
const cuda = @import("cuda");
const embed = @import("cuda_embed.zig");
const ple = @import("cuda_ple.zig");
const weights = @import("cuda_prompt_wt.zig");
const load = @import("cuda_prompt_load.zig");
pub const batch = @import("cuda_batch.zig");
const fb = @import("cuda_fn_back.zig");
const pocket = @import("cuda_pocket.zig");
const chunks = @import("cuda_chunk.zig");
const fitq_proj = @import("cuda_fitq_proj.zig");
const kits = @import("cuda_engine_kits.zig");
const ahead = @import("cuda_load_ahead.zig");
const layers_n = weights.layers_n;
const linear_n = weights.linear_n;
const attn_n = weights.attn_n;
const dims = weights.dims;
const streams = weights.streams;
const wide = weights.wide;
const vocab = weights.vocab;
const experts_n = weights.experts_n;
const moe_w = weights.moe_w;
const proj_n = weights.proj_n;
const out_k = weights.out_k;
const ple_layer = weights.ple_layer;
const inj_stride = weights.inj_stride;
const wts_stride = weights.wts_stride;
const ple_tail_n = weights.ple_tail_n;
const Store = weights.Store;
const Face = weights.Face;
const Q4 = weights.Q4;
const HcW = weights.HcW;
const promote = weights.promote;
const asF32 = weights.asF32;
const uploadQ4 = weights.uploadQ4;
const loadHc = weights.loadHc;
const Layer = load.Layer;
pub fn argmax(raw: []const u8) u32 {
    var best = promote(std.mem.readInt(u16, raw[0..2], .little));
    var at: usize = 0;
    var i: usize = 1;
    while (i < vocab) : (i += 1) {
        const v = promote(std.mem.readInt(u16, raw[2 * i ..][0..2], .little));
        if (v > best) {
            best = v;
            at = i;
        }
    }
    return @intCast(at);
}
/// `n` zeroed buffers, the fill on the compute stream: a legacy-stream memset returns before it lands.
pub fn zeros(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: cuda.Stream, n: usize, len: usize) ![]cuda.DeviceBuffer {
    const Zeroed = struct {
        driver: *cuda.Driver,
        stream: cuda.Stream,
        len: usize,
        pub fn drain(z: @This()) void {
            cuda.completion.drain(z.driver, z.stream, "Flash Next sequence fills did not drain before rollback");
        }
        fn make(z: @This()) !cuda.DeviceBuffer {
            return cuda.DeviceBuffer.alloc(z.driver, z.len);
        }
        fn fill(z: @This(), b: *cuda.DeviceBuffer) !void {
            try b.fill8(0, z.stream.handle);
        }
    };
    return made(cuda.DeviceBuffer, gpa, n, Zeroed{ .driver = driver, .stream = stream, .len = len });
}
/// `n` buffers from `src.make`, each through `src.fill`; on a failure every buffer made so far is freed, the last too.
pub fn made(comptime B: type, gpa: std.mem.Allocator, n: usize, src: anytype) ![]B {
    const out = try gpa.alloc(B, n);
    var held: usize = 0;
    errdefer {
        if (@hasDecl(@TypeOf(src), "drain")) src.drain();
        for (out[0..held]) |*b| b.free();
        gpa.free(out);
    }
    while (held < n) {
        out[held] = try src.make();
        held += 1; // counted before its fill, so a failed fill frees it with the rest
        try src.fill(&out[held - 1]);
    }
    return out;
}
pub const vocabulary: usize = vocab;
/// Prompt plus reply tokens a sequence can hold: the model's window.
pub const max_tokens: usize = weights.window;
/// A stream's device bytes at a rank's heads (cuda_seq_bytes.zig), with kv8's attention rows when --kv-cache fp8.
const sizes = @import("cuda_seq_bytes.zig");
pub const pooledBytes = sizes.pooledBytes;
const Heads = @import("cuda_heads.zig").Heads;
/// --kv-cache fp8: attention caches hold kv8 rows, not bf16; set once by the family's open before anything is sized.
pub var kv8: bool = false;
/// One position's keys (or values) in one attention layer: bf16, or kv8's int8 codes and an fp16 scale a 32.
pub fn kvRowBytes() usize {
    const kv = weights.kv_heads * weights.head_dim;
    return if (kv8) kv + kv / 32 * 2 else kv * 2;
}
/// kv8-aware sizes and the fresh-cache builder (cuda_seq_parts.zig).
const seq_parts = @import("cuda_seq_parts.zig");
pub const kvBytes = seq_parts.kvBytes;
pub const seqBytes = seq_parts.seqBytes;
pub const seqBytesPaged = seq_parts.seqBytesPaged;
pub const freshSeq = seq_parts.freshSeq;
const round_graph = @import("cuda_round_graph.zig");
const lockstep = @import("cuda_lockstep.zig");
const window_graph = @import("cuda_window_graph.zig");
const round_argmax = @import("cuda_round_argmax.zig");
const ple_device = @import("cuda_ple_device.zig");
const pages = @import("cuda_pages.zig");
/// One loaded checkpoint: the embedding table, every layer, the mixer and head, and the batched pass's scratch.
pub const Engine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    driver: *cuda.Driver,
    stream: *cuda.Stream,
    store: Store,
    model_dir: []u8,
    table: embed.Table,
    mixer: HcW,
    head_q: Q4,
    eos: i64,
    layers: [layers_n]Layer,
    n_layers: usize,
    batch_k: batch.Kernels,
    /// The n-gram table, open for the engine's life (the batched pass gathers its rows from it).
    ngram: ple.Ngram,
    /// The n-gram table mapped for the card (TF_FLASHNEXT_DEVICE_NGRAM; at two ranks each process maps the host's one
    ngram_dev: ?ple_device.Table = null,
    /// The pass's scratch, grown to the widest chunk run.
    batch_s: ?batch.Scratch = null,
    /// Block scores for the sparse rows of an attention block, grown to the longest sequence's need.
    scores: ?cuda.DeviceBuffer = null,
    /// Rows a batched chunk takes at most: TF_FLASHNEXT_CHUNK_SOLO if set, else TF_FLASHNEXT_CHUNK (cuda_chunk.zig).
    chunk: usize,
    /// Rows a lane's prompt pass takes while another stream decodes: TF_FLASHNEXT_CHUNK.
    busy_chunk: usize = batch.default_chunk,
    /// The heads every model layer holds on this rank, which each stream's caches take (the MTP head's are full).
    heads: Heads = .full,
    round_graph: round_graph.Cache = .{},
    graphs: @import("cuda_window_graph.zig").Graphs = .{}, // drafted windows, draft-head pieces, rollbacks on one GPU
    image_factory: ?*@import("cuda_images.zig").Vision = null,
    collective: ?*@import("cuda_collective.zig").Collective = null,
    /// Two cards split by heads (FITQ files, --tp 2): this rank's exchanges (cuda_tp2.zig), owned here; null otherwise.
    tp2: ?*@import("cuda_tp2.zig").Tp2 = null,
    /// Two cards' second prompt scratch and the halves' exchange stream (cuda_tp2_halves.zig), made with the first
    halves: ?batch.Scratch = null,
    halves_side: ?@import("cuda_tp2.zig").Side = null,
    /// At two ranks: the session's graph lockstep (rank 0 decides each graph action, rank 1 applies it; cuda_lockstep).
    lockstep: ?*@import("cuda_lockstep.zig").Lockstep = null,
    /// Each layer's Living Weights pocket, from a taught folder's shards or the learner: every pass adds it.
    pockets: pocket.Pockets = .{},
    /// During a round of taught and untaught streams: its rows' pocket scales (0 on an untaught row); 0: none.
    taught_rows: u64 = 0,
    /// The routing and shared widths config.json selects (cuda_widths.zig); the scratch is sized and laid out by them.
    widths: @import("cuda_widths.zig").Widths = @import("cuda_widths.zig").default,
    /// A FITQ folder's kernels, uploads and the pass's planned tables (null: affine, ModelOpt or BF16 weights).
    fitq: ?*fitq_proj.Kit = null,
    /// True when Phase 1 sm_120 FITQ GPU<->CPU expert offload is active (disables trunk CUDA graphs; 0% overhead when false).
    fitq_offload: bool = false,
    /// A FITQ engine's loaded MTP head (set by mtp.Head before the first reserve), planned beside the trunk's calls.
    mtp_plan: ?@import("cuda_fitq_pass.zig").Head = null,
    /// TF_FLASHNEXT_DEVICE_ARGMAX, read at load: a round asked for ids takes them from the card (cuda_round_argmax.zig)
    device_argmax: bool = false,
    /// fn_round_argmax and its ids' buffers, loaded with the first round that asks for ids.
    round_ids: ?round_argmax.Ids = null,
    /// Staged rollback running asynchronously on `batch_s.side.stream`; joined before any next stream pass.
    rollback_pending: bool = false,
    /// Optional default-off per-window stage profiler (null when `TF_DFLY2_STAGE_PROF_PATH` is unset).
    stage_prof: ?*@import("dfly2_stage_prof.zig").Profiler = null,
    /// Exact execution mode & reason of the most recent verify / decode round pass.
    last_verify_exec: @import("dfly2_stage_prof.zig").VerifyExec = .{},
    /// Monotonic zero-sync verify graph proof counters (active in both timers-off and events modes).
    verify_proof: @import("dfly2_stage_prof.zig").VerifyGraphProof = .{},
    pub fn init(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, stream: *cuda.Stream, model_dir: []const u8) !*Engine {
        return initRank(gpa, io, driver, stream, model_dir, 1, 0);
    }
    pub fn initRank(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, stream: *cuda.Stream, model_dir: []const u8, world: usize, rank: usize) !*Engine {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        if ((world != 1 and world != 2) or rank >= world) return error.BadRank;
        // refused before anything loads: a bad TF_FLASHNEXT_CHUNK leaves no module or buffer behind
        const busy = try chunkRows();
        const chunk = try chunks.soloRows(busy, false);
        const fuse_split_n = @import("fused_split.zig").columns(try @import("fused_split.zig").on());
        if (fuse_split_n != 0) std.log.info("flashnext: TF_FLASHNEXT_FUSED_SPLIT=1: split-K lane calls of {d} columns or more run on the fused form", .{fuse_split_n});
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        e.gpa = gpa;
        e.io = io;
        e.driver = driver;
        e.stream = stream;
        e.n_layers = 0;
        e.collective = null;
        e.tp2 = null;
        e.halves = null;
        e.halves_side = null;
        e.lockstep = null;
        e.image_factory = null;
        e.round_graph = .{};
        e.graphs = .{};
        e.mtp_plan = null;
        e.device_argmax = round_argmax.on();
        e.round_ids = null;
        e.rollback_pending = false;
        e.stage_prof = null;
        e.last_verify_exec = .{};
        e.verify_proof = .{};
        e.fitq_offload = false;
        e.ngram_dev = null;
        errdefer for (e.layers[0..e.n_layers]) |*l| l.free(gpa);
        e.model_dir = try gpa.dupe(u8, model_dir);
        errdefer gpa.free(e.model_dir);
        e.store = try Store.open(gpa, io, e.model_dir);
        errdefer e.store.deinit();
        e.widths = try @import("cuda_config.zig").widthsIn(gpa, io, e.model_dir);
        e.store.qwen4_config = e.widths.top_k == @import("cuda_widths.zig").qwen4_moe.top_k;
        if (e.store.target()) |identity| if (identity.modelType()) |tag| {
            if (e.store.qwen4_config != std.mem.eql(u8, tag, "qwen4_moe")) return error.UnsupportedCheckpoint;
        };
        var steps = ahead.Steps.begin(gpa, io, &e.store); // layer records read ahead of the loader; each stage's second
        defer steps.abort();
        e.store.keep_cache = try ahead.Steps.keep(driver); // the file stays in the page cache (TF_FLASHNEXT_LOAD_CACHE)
        try e.store.detectNorms();
        // a FITQ folder: its kits, the n-gram table mapped now and warmed while the layers load (each rank its share)
        const early = try kits.open(e, world);
        steps.stage("kits (kernels, n-gram table mapped)");
        errdefer if (early) e.ngram.deinit();
        errdefer kits.free(e);
        const up = if (e.fitq) |k| &k.up else null;
        const qwen = e.store.isQwen4Moe();
        const hidden: usize = if (qwen) @import("fitq_roles.zig").qwen4_moe.hidden else dims;
        const layer_count: usize = if (qwen) 40 else layers_n;
        e.table = try embed.Table.load(driver, &e.store, vocab, hidden);
        errdefer e.table.deinit();
        e.eos = try ple.eosOf(gpa, io, e.model_dir);
        const fl = @import("cuda_fitq_load.zig");
        e.mixer = if (up) |u| try fl.hc(gpa, driver, u, &e.store, fl.final_mixer, false) else try loadHc(gpa, driver, &e.store, fl.final_mixer, false);
        errdefer e.mixer.free();
        e.head_q = try @import("cuda_head.zig").load(gpa, driver, &e.store, world, rank, up);
        errdefer e.head_q.free();
        steps.prologueDone();
        var pack_mod = try cuda.Module.load(driver, cuda.kernels.experts_pack);
        defer pack_mod.unload();
        const pack_fn = try pack_mod.function(weights.pack_symbol);
        e.pockets = .{};
        errdefer e.pockets.deinit();
        const rows = try gpa.alloc(f32, 3 * fb.max_pocket * dims);
        defer gpa.free(rows);
        var learned: usize = 0;
        for (0..layer_count) |i| {
            const cap = fb.max_pocket * dims;
            var pk: load.Pocket = .{ .gate = rows[0..cap], .up = rows[cap..][0..cap], .down = rows[2 * cap ..][0..cap] };
            e.layers[i] = try load.loadLayerRank(gpa, driver, stream, &e.store, pack_fn, i, world, rank, &pk, e.fitq);
            e.n_layers += 1;
            if (e.layers[i].native_experts) |ne| if (ne.shared_width != e.widths.shared) {
                std.log.err("flashnext: layer {d}'s shared expert has {d} rows; config.json's shared_expert_intermediate_size is {d}", .{ i, ne.shared_width, e.widths.shared });
                return error.UnexpectedTensor;
            };
            steps.layerDone(i);
            std.log.info("flashnext: rank {d}/{d} loaded layer {d}/{d}", .{ rank + 1, world, i + 1, layers_n });
            if (pk.n == 0) continue;
            const used = pocket.usedOf(pk.up, pk.n);
            try e.pockets.set(driver, stream, i, pk.gate[0 .. pk.n * dims], pk.up[0 .. pk.n * dims], pk.down[0 .. pk.n * dims], used);
            learned += used;
        }
        e.heads = e.layers[0].heads;
        for (e.layers[0..e.n_layers]) |*l| if (!l.heads.eql(e.heads)) return error.UnexpectedTensor;
        if (learned > 0) std.log.info("flashnext: the folder's Living Weights pockets hold {d} learned neurons beside the shared experts", .{learned});
        if (e.fitq) |k| {
            try ahead.finishUploads(k, io); // the layers' queued transfers and repacks done (a failure shows here)
            if (k.experts.offload_pool) |p| p.finishLoad();
        }
        steps.end();
        const cached = ahead.resident(gpa, &e.store);
        e.store.loaded(); // every layer is on the device: no pinned staging, borrowed plane or open shard while serving
        if (e.fitq) |k| k.up.dropStage();
        ahead.logResident(gpa, &e.store, cached);
        if (!early) e.ngram = try ple.Ngram.init(gpa, io, e.model_dir);
        errdefer if (!early) e.ngram.deinit();
        try e.ngram.settle();
        if (ple_device.on()) {
            ple_device.holdNote(world, &e.ngram);
            e.ngram_dev = try ple_device.Table.open(driver, io, &e.ngram);
        }
        errdefer if (e.ngram_dev) |*x| x.deinit();
        steps.stage("n-gram table settled, card mapping");
        e.batch_k = try batch.Kernels.loadForHeads(driver, e.heads);
        errdefer e.batch_k.deinit();
        if (@import("cuda_tfq3.zig").isTfq3(gpa, io, e.model_dir)) try e.batch_k.loadTfq3(driver);
        e.batch_k.native_lane.fuse_split_n = fuse_split_n;
        e.batch_k.fitq = e.fitq;
        e.batch_s = null;
        e.scores = null;
        e.chunk = chunk;
        e.busy_chunk = busy;
        return e;
    }

    pub fn deinit(e: *Engine) void {
        e.round_graph.clear();
        if (e.halves_side) |*x| {
            cuda.completion.drain(e.driver, x.stream, "Flash Next prompt halves' exchanges did not drain before release");
            x.deinit();
            e.halves_side = null;
        }
        if (e.tp2) |t| {
            cuda.completion.drain(e.driver, e.stream.*, "Flash Next two-card work did not drain before the exchange closed");
            t.destroy(e.gpa);
            e.tp2 = null;
        }
        e.graphs.clear(e.gpa);
        e.pockets.deinit();
        if (e.batch_s) |*bs| {
            if (e.rollback_pending) if (bs.side) |sd| cuda.completion.drain(e.driver, sd.stream, "Flash Next rollback did not drain before release");
            bs.free(e.gpa);
        }
        if (e.halves) |*hs| hs.free(e.gpa);
        if (e.scores) |*b| b.free();
        if (e.round_ids) |*x| x.deinit();
        e.batch_k.deinit();
        if (e.ngram_dev) |*x| x.deinit(); // unmapped before the table it maps
        e.ngram.deinit();
        if (e.fitq) |k| if (k.experts.offload_pool) |p| p.flushTelemetryAndSave();
        for (e.layers[0..e.n_layers]) |*l| l.free(e.gpa);
        e.head_q.free();
        e.mixer.free();
        e.table.deinit();
        e.store.deinit();
        kits.free(e);
        e.gpa.free(e.model_dir);
        e.gpa.destroy(e);
    }

    /// Layer `layer`'s pocket for every pass: gate rows, up rows and outputs fp32 [n, dims], the first `used` live.
    pub fn setPocket(e: *Engine, layer: usize, gate: []const f32, up: []const f32, down: []const f32, used: usize) !void {
        try e.pockets.set(e.driver, e.stream, layer, gate, up, down, used);
    }

    /// Layer `layer`'s pocket into gate, up and down ([n, dims] each); the neurons in use (0: none).
    pub fn pocketRead(e: *Engine, layer: usize, gate: []f32, up: []f32, down: []f32) !usize {
        return e.pockets.read(e.stream, layer, gate, up, down);
    }

    /// Layer `layer`'s pocket as the kernels take it, or null with no neuron in use.
    pub fn pocketOf(e: *const Engine, layer: usize) ?fb.Ops.Pocket {
        return e.pockets.of(layer, if (e.batch_s) |bs| bs.pocket_act else 0);
    }

    /// The pocket's kernels on the engine's stream (loaded with the first pocket).
    pub fn pocketOps(e: *const Engine) ?fb.Ops {
        return if (e.pockets.k) |*k| .{ .k = k, .s = e.stream.* } else null;
    }

    /// Every pass's adds to the MoE outputs: each taught layer's pocket behind its shared gate.
    fn servePocket(ctx: *anyopaque, layer: usize, x: u64, ids: u64, wts: u64, out: u64, rows: usize) anyerror!void {
        const e: *Engine = @ptrCast(@alignCast(ctx));
        var pk = e.pocketOf(layer) orelse return;
        pk.scale = e.taught_rows;
        try e.pocketOps().?.pocketRows(pk, .{ .x = x, .ids = ids, .wts = wts }, out, true, rows, dims, e.widths.top_k);
    }

    /// The resident weights a pass reads, with the taught layers' pockets.
    pub fn model(e: *Engine) batch.Model {
        const m = e.pockets.mask();
        return .{ .hidden = e.table.dims, .table = e.table.view(), .collective = e.collective, .tp2 = e.tp2, .layers = e.layers[0..e.n_layers], .mixer = e.mixer, .head = e.head_q, .ngram = &e.ngram, .ngram_dev = if (e.ngram_dev) |*x| x else null, .pocket = if (m != 0) .{ .ctx = e, .add = servePocket, .layers = m } else null };
    }

    /// The weights a pass of streams that read the model as shipped reads (untaught): the pockets left out.
    pub fn shipped(e: *Engine) batch.Model {
        var m = e.model();
        m.pocket = null;
        return m;
    }

    /// A fresh cache. `cap` is how many tokens it can hold, prompt plus generated.
    pub fn newSeq(e: *Engine, cap: usize) !Seq {
        if (cap == 0 or cap > max_tokens) return error.UnexpectedTensor;
        const test_pages = try pages.pageTest();
        return e.newSeqOn(cap, if (test_pages > 0) try pages.testPages(e.gpa, e.driver, e.stream.*, cap, test_pages) else null);
    }

    /// A fresh cache whose attention caches are `given` pages (owned by the cache from here), else contiguous.
    pub fn newSeqOn(e: *Engine, cap: usize, given: ?pages.Paged) !Seq {
        // with graph reuse a step key holds every buffer, not the sequence: a new sequence keeps the held step graphs
        if (!window_graph.reuseSetting()) e.round_graph.clear();
        return seq_parts.seqOn(e.gpa, e.driver, e.stream.*, e.eos, cap, given, e.heads);
    }

    /// A pool lane's cache made fresh for its next stream: zero states and tail, nothing fed, `cap` rows.
    pub fn clearSeq(e: *Engine, s: *Seq, cap: usize) !void {
        try e.joinRollback();
        if (!window_graph.reuseSetting()) e.round_graph.clear();
        for (s.conv) |b| try b.fill8(0, e.stream.handle);
        for (s.state) |b| try b.fill8(0, e.stream.handle);
        try s.tail.fill8(0, e.stream.handle);
        s.history = .{ e.eos, e.eos };
        s.fed = 0;
        s.cap = cap;
        s.untaught = false;
    }

    /// Graphs at all here: on one GPU, or at two ranks when the step's exchanges are graph nodes (never over NCCL).
    /// Under FITQ expert offload, graphs are enabled when Phase 2 device-side LRU (`fn_fitq_dplan`) is active.
    pub fn graphable(e: *const Engine) bool {
        if (e.fitq_offload) {
            const k = e.fitq orelse return false;
            const pool = k.experts.offload_pool orelse return false;
            if (!pool.dplanActive()) return false;
        }
        return !e.ranked() or e.capturable();
    }

    /// True when a `rows`-token pass is safe to capture in a CUDA graph under FITQ expert offload
    /// (returns `true` immediately when offload is OFF -> 0% overhead).
    pub fn offloadCanGraph(e: *const Engine, rows: usize) bool {
        if (!e.fitq_offload) return true;
        const k = e.fitq orelse return false;
        const pool = k.experts.offload_pool orelse return false;
        return pool.canDplan(rows, k.experts.slots);
    }

    /// True when #1446 offload draft rate guard is active (always false when offload is OFF -> 0% overhead).
    pub fn offloadRateGuardEnabled(e: *const Engine) bool {
        if (!e.fitq_offload) return false;
        const k = e.fitq orelse return false;
        const pool = k.experts.offload_pool orelse return false;
        return pool.cfg.rate_guard_enabled;
    }

    /// The ranks' frame out before this pass's first launch (rank 0; a no-op elsewhere and once sent): rank 1's
    pub fn lockGo(e: *Engine) !void {
        if (e.lockstep) |l| try l.go();
    }

    /// Step graphs on undrafted rounds (cuda_round_graph.zig): no pockets; at two ranks only over a capturable exchange
    pub fn roundGraphs(e: *const Engine) bool {
        if (e.fitq_offload) {
            const k = e.fitq orelse return false;
            const pool = k.experts.offload_pool orelse return false;
            if (!pool.dplanActive()) return false;
        }
        return e.pockets.mask() == 0 and (e.layers[0].dense_cut == null or e.capturable()) and round_graph.on(if (e.ranked()) 2 else 1, e.capturable());
    }

    /// A rank of two: NCCL's (ModelOpt) or the two-card split's (FITQ); its step graphs follow round_graph.on(2).
    pub fn ranked(e: *const Engine) bool {
        return e.collective != null or e.tp2 != null;
    }

    /// The step's exchanges are graph nodes on this rank's stream: the two-card split's mailbox calls are; NCCL's
    pub fn capturable(e: *const Engine) bool {
        return e.tp2 != null and e.collective == null;
    }

    /// A step key's pass-wide words: the scratch's rows, the block scores and the scores' rows.
    pub fn keyPass(e: *Engine, s: *const batch.Scratch, scores: u64, out: u64) !void {
        try e.round_graph.word(s.ids);
        try e.round_graph.word(s.cap);
        try e.round_graph.word(scores);
        try e.round_graph.word(out);
    }

    /// Run `ids` on from `seq.fed` and leave the next token's scores in `seq.logits`.
    pub fn predict(e: *Engine, comptime Tri: type, tri: Tri, seq: *Seq, ids: []const u32) !void {
        return e.forward(Tri, tri, seq, ids, .{});
    }

    /// Orders `e.stream` after any async staged rollback on `batch_s.side.stream`.
    pub fn joinRollback(e: *Engine) !void {
        if (!e.rollback_pending) return;
        e.rollback_pending = false;
        if (e.batch_s) |*bs| if (bs.side) |sd| try e.stream.wait(sd.join);
    }
    pub fn complete(e: *Engine) !void {
        try e.joinRollback();
        if (e.collective) |c| return c.finish(e.stream.*);
        if (e.stage_prof) |sp| {
            const t0 = @import("cuda_fitq_pipe.zig").nowNs();
            try e.stream.synchronize();
            const dt = @import("cuda_fitq_pipe.zig").nowNs() -| t0;
            if (sp.currentSlice().len > 0) sp.recordHostOnly(.host_sync, sp.currentSlice(), dt, true);
        } else {
            try e.stream.synchronize();
        }
        if (e.tp2) |t| try t.check();
    }

    /// Block scores for a `cap`-token sequence's chunks of up to `rows` rows, reallocated only to grow.
    pub fn reserveScores(e: *Engine, cap: usize, rows: usize) !u64 {
        const need = batch.scoreBytes(cap, rows);
        if (e.scores) |*b| {
            if (b.len >= need) return b.ptr;
            try e.outsideCapture();
            try e.complete();
            e.round_graph.clear();
            e.graphs.clear(e.gpa);
            b.free();
            e.scores = null;
        }
        e.scores = try cuda.DeviceBuffer.alloc(e.driver, need);
        return e.scores.?.ptr;
    }

    /// A graph's buffers are made before its capture, never inside one (a realloc would leave held graphs on freed
    fn outsideCapture(e: *Engine) !void {
        if (try cuda.graph.captureStatus(e.stream.*) != .none) return error.AllocInsideCapture;
    }

    /// The pass's rows as admitted: the scratch's own capacity, so a caller can price its requests without growing it.
    pub fn admittedRows(e: *Engine) usize {
        return if (e.batch_s) |*bs| bs.cap else 0;
    }

    /// The pass's scratch, its block scores and the FITQ kits' row buffers released: a load's trial of a wider pass
    pub fn dropScratch(e: *Engine) !void {
        try e.complete();
        e.round_graph.clear();
        e.graphs.clear(e.gpa);
        if (e.batch_s) |*bs| bs.free(e.gpa);
        e.batch_s = null;
        if (e.scores) |*b| b.free();
        e.scores = null;
        if (e.fitq) |k| k.release(e.gpa);
    }

    /// Scratch for chunks of `rows` rows, reallocated only to grow.
    pub fn reserve(e: *Engine, rows: usize) !*batch.Scratch {
        if (e.batch_s) |*bs| {
            if (bs.cap >= rows) return bs;
            try e.outsideCapture();
            try e.complete();
            e.round_graph.clear();
            e.graphs.clear(e.gpa);
            bs.free(e.gpa);
            e.batch_s = null;
        }
        // head_local: the draft head's lanes on one GPU, a pass's rows split; native_part only where the lane reduces
        const parts = @import("cuda_batch_state.zig");
        const z: parts.Sizes = .{ .hidden = e.table.dims, .head_rows = if (e.collective != null) @max(rows, parts.head_rows_one) else parts.head_rows_one, .lane_reduce = !e.batch_k.native_lane.clusters, .slots = e.widths.slots(), .shared = e.widths.shared };
        var s = try batch.Scratch.alloc(e.gpa, e.driver, e.stream.*, rows, z);
        errdefer s.free(e.gpa);
        // FITQ segment tables name the scratch's rows: once a scratch, never inside a graph
        try kits.prepare(e, &s);
        e.batch_s = s;
        return &e.batch_s.?;
    }

    /// Two cards' prompt halves (cuda_tp2_halves.zig): the pass scratch and a second one, each of `rows` rows at
    pub fn reserveHalves(e: *Engine, rows: usize) ![2]*batch.Scratch {
        const a = try e.reserve(rows);
        if (e.halves) |*b| if (b.cap >= rows) return .{ a, b };
        try e.complete();
        e.round_graph.clear();
        e.graphs.clear(e.gpa);
        if (e.halves) |*b| b.free(e.gpa);
        e.halves = null;
        const parts = @import("cuda_batch_state.zig");
        const z: parts.Sizes = .{ .hidden = e.table.dims, .head_rows = parts.head_rows_one, .lane_reduce = !e.batch_k.native_lane.clusters };
        e.halves = try batch.Scratch.alloc(e.gpa, e.driver, e.stream.*, rows, z);
        kits.prepare(e, a) catch |err| {
            e.halves.?.free(e.gpa);
            e.halves = null;
            return err;
        };
        std.log.info("flashnext TP2: prompt chunks run as two halves of up to {d} rows, exchanges overlapped", .{rows});
        return .{ a, &e.halves.? };
    }

    /// The halves' exchange stream and events, made once.
    pub fn halvesSide(e: *Engine) !*@import("cuda_tp2.zig").Side {
        if (e.halves_side == null) e.halves_side = try @import("cuda_tp2.zig").Side.init(e.driver);
        return &e.halves_side.?;
    }

    /// A FITQ engine's MTP head planned beside the trunk (a scratch made before it is planned again); others: no-op.
    pub fn planHead(e: *Engine, head: @import("cuda_fitq_pass.zig").Head) !void {
        if (e.fitq == null) return;
        e.mtp_plan = head;
        errdefer e.mtp_plan = null;
        const s = if (e.batch_s) |*bs| bs else return;
        try e.complete();
        e.round_graph.clear();
        e.graphs.clear(e.gpa);
        try kits.prepare(e, s);
    }

    /// The batched pass over `ids` from `seq.fed` in chunks of at most `chunk` rows; a window's hooks take one chunk.
    pub fn forward(e: *Engine, comptime Tri: type, tri: Tri, seq: *Seq, ids: []const u32, hooks: batch.Hooks) !void {
        try e.joinRollback();
        if (ids.len == 0 or seq.fed + ids.len > seq.cap) return error.UnexpectedTensor;
        if ((hooks.keep != null or hooks.logits == .all) and ids.len > e.chunk) return error.UnexpectedTensor;
        const halves = @import("cuda_tp2_halves.zig");
        if (halves.fits(e, seq, ids.len, hooks)) return halves.forward(e, Tri, tri, seq, ids, hooks);
        const s = try e.reserve(@min(ids.len, e.chunk));
        const scores = try e.reserveScores(seq.cap, s.cap);
        var p: batch.Pass(Tri) = .{
            .gpa = e.gpa,
            .io = e.io,
            .stream = e.stream.*,
            .tri = tri,
            .k = &e.batch_k,
            .s = s,
            .m = if (seq.untaught) e.shipped() else e.model(),
            .seq = seq.view(scores),
            .hooks = hooks,
        };
        if (try @import("cuda_prompt_windows.zig").forwardGraph(e, Tri, &p, seq, ids, hooks)) return;
        if (hooks.tail) |t| try t.first(e.stream.*);
        try e.lockGo();
        var at: usize = 0;
        while (at < ids.len) {
            const n = @min(s.cap, ids.len - at);
            const last = at + n == ids.len;
            e.ngram.warmAhead(ids, at + n, @min(ids.len, at + n + s.cap));
            p.hooks.logits = if (last) hooks.logits else .none;
            p.hooks.streams = if (hooks.streams != 0) hooks.streams + at * wide * 2 else 0;
            try p.chunk(ids[at..][0..n], seq.fed + at, if (last and hooks.logits != .none and hooks.host_logits) seq.logits else null);
            at += n;
        }
        if (hooks.tail) |t| try t.last(e.stream.*, s.ple_nrow);
        if (hooks.logits == .none) try e.complete();
        seq.fed += ids.len;
    }
    /// A stream's window in a shared pass and the pass over several (cuda_prompt_windows.zig).
    pub const Window = @import("cuda_prompt_windows.zig").Window;
    pub const windows = @import("cuda_prompt_windows.zig").windows;
    pub const windowsPick = @import("cuda_prompt_windows.zig").windowsPick;
    pub const windowsHead = @import("cuda_prompt_windows.zig").windowsHead;
    /// Several streams' prompt chunks in one shared pass (cuda_prompt_share.zig).
    pub const PromptPart = @import("cuda_prompt_share.zig").Part;
    pub const sharedPrompt = @import("cuda_prompt_share.zig").run;

    /// One decode round: each of `seqs` takes its token of `ids` in one batched pass; scores as if alone.
    const round_mod = @import("cuda_prompt_round.zig");
    pub fn round(e: *Engine, comptime Tri: type, tri: Tri, seqs: []const *Seq, ids: []const u32, out: u64, picks: ?[]u32, need: []const bool, pick: bool) !bool { return round_mod.round(e, Tri, tri, seqs, ids, out, picks, need, pick); }
    pub fn picksOnly(e: *const Engine, picks: ?[]u32, need: []const bool) bool { return round_mod.picksOnly(e, picks, need); }
    pub fn canVerifyPick(e: *const Engine) bool { return round_mod.canVerifyPick(e); }
    pub fn canVerifyTopk(e: *const Engine) bool { return round_mod.canVerifyTopk(e); }
    pub fn pickPairs(e: *Engine, n: usize) !u64 { return round_mod.pickPairs(e, n); }
    pub fn topkBuf(e: *Engine, n: usize, k: usize) !u64 { return round_mod.topkBuf(e, n, k); }
    pub fn gotTopk(e: *const Engine, n: usize, k: usize) []const u8 { return round_mod.gotTopk(e, n, k); }
};

/// One stream's caches. `fed` tokens have already gone through the model.
pub const Seq = @import("cuda_prompt_seq.zig").Seq;
pub const parseChunk = chunks.parseChunk;
pub const chunkRows = chunks.chunkRows;
test {
    _ = @import("cuda_prompt_index_test.zig");
    _ = @import("cuda_prompt_seq.zig");
    _ = @import("cuda_prompt_load.zig");
    _ = @import("cuda_prompt_windows.zig");
    _ = @import("cuda_prompt_share.zig");
    _ = @import("cuda_prompt_wt.zig");
    _ = @import("cuda_round_graph.zig");
}
