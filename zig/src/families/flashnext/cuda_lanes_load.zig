//! Family startup kept separate from the request lifecycle.
const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const ranks = @import("cuda_rank_engine.zig");
const config = @import("cuda_config.zig");
const Glue = @import("cuda_glue.zig").Glue;
const images = @import("cuda_images.zig");
const auto_window = @import("cuda_auto_window.zig");
pub fn open(comptime F: type, gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, captured: ?[]const u8, asked: F.Options) !F.Loaded {
    var o = asked; // `o.context` becomes the sized window when `auto_streams` asks for one (below)
    try @import("env_validate.zig").startup();
    if (o.vision) |v| try @import("qwen_vision").media.checkLimits(v);
    // --vision on a checkpoint without a tower refuses by name (core's gate) before a stream or a weight loads
    if (o.vision != null) {
        const has_cfg = try @import("qwen_vision").Settings.read(gpa, io, dir) != null;
        const has_weights = has_cfg and (!try @import("core").fitq.present(io, dir) or try @import("cuda_fitq_bytes.zig").hasVision(gpa, io, dir));
        _ = try @import("engine_api").visionGate(true, has_weights);
    }
    var load_cache = @import("core").checkpoint.cache.Load.begin(io, o.tp > 1);
    defer load_cache.deinit();
    const Cuda = F.Cuda;
    const round_streams = 64;

    if (o.context > prompt.max_tokens) return error.ContextOverWindow;
    if (o.segments != 1) return error.UnsupportedOption;
    if (o.tp != 1 and o.tp != 2) return error.FlashNextRanksOverTwo;
    if (o.rank >= o.tp) return error.BadRank;
    // refused before the stream, the glue or a captured set loads: the largest pass, wider at TP1 (up to 8192, fitted
    // to card room) or TP2 (4096) without --slide
    const busy_asked = @import("sys").environment.rawText("TF_FLASHNEXT_CHUNK") != null;
    const multi_solo = o.tp == 1 and !o.slide and !o.one_stream and o.room != null;
    const chunk = try @import("cuda_chunk.zig").soloRowsFor(try prompt.chunkRows(), (o.one_stream and o.tp == 1) or multi_solo, o.tp == 2 and !o.slide);
    _ = try @import("cuda_modelopt_threads.zig").configured(); // TF_FLASHNEXT_LOAD_THREADS, refused before any load
    const checked = try config.read(gpa, io, dir);
    const mode = checked.mode;
    if (captured != null and !@import("cuda_widths.zig").capturedServes(checked.widths)) {
        std.log.err("flashnext: config.json's num_experts_per_tok is {d}; a captured kernel set routes top-10 only", .{checked.widths.top_k});
        return error.FlashNextWidthsOnCapturedGlue;
    }
    const qwen = checked.widths.top_k == @import("cuda_widths.zig").qwen4_moe.top_k;
    if (qwen and o.tp != 1) return error.UnsupportedQuantization;
    try config.serves(mode, o.tp);
    if (o.tp != 1 and mode == .affine) return error.FlashNextRanksNeedModelopt;
    if (o.tp != 1 and captured != null) return error.FlashNextRanksOnCapturedGlue;
    if (o.slide and (mode != .affine or o.tp != 1)) return error.UnsupportedLearningFormat;
    if (o.slide and captured != null) return error.TrainingOnCapturedGlue;
    const page_tokens = try @import("cuda_kv_lanes.zig").paging();
    if (page_tokens > 0 and (o.tp != 1 or o.slide or captured != null)) return error.FlashNextPagesUnsupported;
    // Detect DFly2-QSA early and fail closed on any unsupported mode or FITQ opt-in mismatch before target weights load.
    const is_dfly2 = if (o.drafter) |ddir| (try @import("dfly2_qsa_config.zig").detectKind(gpa, io, ddir)) == .dfly2_qsa else false;
    var is_dfly2_fitq = false;
    if (is_dfly2) {
        if (!qwen or o.tp != 1 or page_tokens > 0 or try @import("cuda_pages.zig").pageTest() > 0 or o.slide or o.vision != null or captured != null or !o.drafts) {
            std.log.err("dfly2-qsa: unsupported mode (requires qwen4_moe, tp=1, whole KV windows, native glue, no --slide, no --vision, drafts enabled)", .{});
            return error.DFly2QSAUnsupportedMode;
        }
        const fitq_mode = try @import("dfly2_qsa_config.zig").fitqMode();
        const ckpt_kind = try @import("dfly2_qsa_load.zig").resolveCheckpointKind(io, o.drafter.?, fitq_mode);
        is_dfly2_fitq = ckpt_kind == .fitq;
        if (is_dfly2_fitq and mode != .fitq) {
            std.log.err("dfly2-qsa: FITQ drafter at {s} requires a FITQ target checkpoint for SPEC §4.2.4 pairing", .{o.drafter.?});
            return error.DFly2QSAFitqTargetRequired;
        }
    }
    // --kv-cache fp8: kv8 rows on whole windows, our glue, one rank; the process's cache format from here on
    if (o.kv8 and (page_tokens > 0 or try @import("cuda_pages.zig").pageTest() > 0 or o.tp != 1 or o.slide or captured != null)) return error.FlashNextKv8Unsupported;
    prompt.kv8 = o.kv8;
    // pending DeltaNet rows run on one GPU only: TF_FLASHNEXT_KEEP_LATE=1 with tensor parallel is refused
    const Draft = @import("cuda_mtp_draft.zig").Draft;
    const late_fits = o.tp == 1 and !qwen;
    if (Draft.lateWanted() == true and !late_fits) return error.FlashNextKeepLateUnsupported;
    Draft.late_on = (Draft.lateWanted() orelse true) and late_fits;
    const driver: *cuda.Driver = @constCast(ctx.d);
    // a lone stream's copies of its own context past the shipped window: one slot of a wide sm_120 card (per-lane) or GB10 (shared Wide)
    const cap_sm: u32 = @intCast(try ctx.capability());
    const sm_count: u32 = @intCast(try ctx.attribute(.multiprocessor_count));
    const wide_eligible = !o.slide and captured == null and page_tokens == 0 and o.drafts and !is_dfly2 and @import("cuda_lanes_dflash.zig").suffixEnabled();
    const wide_sm120 = wide_eligible and mtp.wideCopies(qwen, o.tp, o.requested_lanes, o.drafter != null, cap_sm, sm_count);
    const wide_shared = wide_eligible and !wide_sm120 and mtp.wideCopiesShared(qwen, o.tp, o.drafter != null, cap_sm);
    const suffix_rows = @import("cuda_lanes_dflash.zig").suffixRows();
    mtp.widen(if (wide_sm120) suffix_rows else mtp.base_rows);
    mtp.lone_rows = if (wide_shared) suffix_rows else mtp.base_rows;
    const own = try gpa.create(Cuda);
    errdefer gpa.destroy(own);
    own.* = .{ .gpa = gpa, .context = o.context, .engine = undefined, .glue = undefined, .stream = undefined, .logits = undefined, .device = ctx.device, .io = io, .cuda_ctx = ctx };
    // fixed-size lane buffers reused across streams (cuda_lane_parts.zig; TF_FLASHNEXT_LANE_PARTS=0: allocate each)
    own.parts.on = try @import("sys").environment.read(bool, "TF_FLASHNEXT_LANE_PARTS", true);
    own.stream = try cuda.Stream.init(driver, true);
    errdefer own.stream.deinit();
    own.glue = try Glue.load(driver);
    own.glue.kv8 = o.kv8;
    errdefer own.glue.deinit();
    // a captured set replaces our glue, for comparison, when it holds every entry point this engine launches
    if (captured) |kernels| own.set = try F.comparison(gpa, io, driver, ctx, kernels, o.drafts);
    errdefer if (own.set) |*x| x.deinit();
    if (o.tp == 2) {
        var id = try ranks.identity(gpa, io, dir, o.context, chunk);
        id.mtp = @intFromBool(o.drafts);
        id.auto_streams = o.auto_streams;
        if (o.vision) |v| {
            try @import("qwen_vision").media.checkLimits(v);
            id.image_tokens = v.image_tokens;
            id.max_images = v.max_images;
        }
        // NCCL for ModelOpt ranks only: a FITQ file's two-card split exchanges over the engine's mailbox (cuda_tp2)
        own.ranks = try ranks.Session.init(gpa, io, o.master orelse "127.0.0.1", o.master_port, o.rank, id, ranks.linkWait(), mode != .fitq);
    }
    errdefer if (own.ranks) |r| {
        r.poison();
        r.deinit();
    };
    own.engine = try prompt.Engine.initRank(gpa, io, driver, &own.stream, dir, o.tp, o.rank);
    errdefer own.engine.deinit();
    own.engine.chunk = chunk;
    if (own.ranks) |r| {
        r.engine = own.engine;
        r.parts.on = own.parts.on;
        if ((own.engine.fitq != null) != (r.collective == null)) return error.FlashNextRanksNeedModelopt;
        if (r.collective) |*c| own.engine.collective = c else {
            // a FITQ file split by heads: the direct-write mailbox's exchanges inside the step, no NCCL there
            const xchg = @import("cuda_tp2_xchg.zig");
            const x = try xchg.open(gpa, driver, r.link, o.rank, .{});
            own.engine.tp2 = @import("cuda_tp2.zig").Tp2.create(gpa, driver, x, o.rank) catch |err| {
                xchg.close(gpa, x);
                return err;
            };
        }
        // rank 0 decides every graph action of the passes with exchanges in them, rank 1 applies them (cuda_lockstep)
        own.engine.lockstep = &r.lock;
        if (r.collective != null) try r.afterLoad(io, ctx, own.stream);
        if (own.engine.tp2 == null and @import("cuda_round_graph.zig").asked() == true) std.log.info("flashnext: TF_FLASHNEXT_DECODE_GRAPH=1 at --tp 2 over NCCL: no graphs (NCCL polls the host), every pass eager", .{});
    }
    const e = own.engine;
    if (o.vision) |limits| {
        if (own.set != null) return error.VisionCapturedSetUnsupported;
        own.vision = try images.Vision.load(gpa, io, driver, own.stream, dir, limits, o.rank, e.heads.hidden(), if (o.kv8) own.glue.f.prep8_media else own.glue.f.prep_media, own.glue.f.pool_media, own.glue.f.prep_media_paged, own.glue.f.pool_media_paged);
        own.engine.image_factory = own.vision;
    }
    errdefer if (own.vision) |v| v.deinit();
    // the MTP head unless --no-drafts, before the first reserve: a FITQ engine plans the head's calls with the trunk's;
    if (o.drafts and (o.tp == 1 or o.rank == 0)) {
        const need_mtp = o.drafter == null;
        if (need_mtp and own.engine.fitq != null and !own.engine.store.has(@import("cuda_fitq_load.zig").mtp_root ++ ".pre_fc_norm_embedding.weight")) {
            std.log.info("flashnext: FITQ checkpoint omits MTP weights; disabling built-in MTP drafting (pass --drafter to speculate)", .{});
        } else {
            own.head = try mtp.Head.init(gpa, driver, &own.stream, own.engine, need_mtp);
        }
        const drafts = try @import("sys").environment.read(usize, "TF_FLASHNEXT_DRAFTS", mtp.default_depth);
        own.depth = @max(1, @min(mtp.max_chain, drafts));
        const greedy = try @import("sys").environment.read(usize, "TF_FLASHNEXT_DRAFTS_GREEDY", mtp.default_depth_greedy);
        own.depth_greedy = @max(1, @min(mtp.max_chain, greedy));
        own.confidence = try @import("sys").environment.read(f64, "TF_FLASHNEXT_CONFIDENCE", mtp.default_confidence);
    }
    errdefer if (own.head) |h| h.deinit();
    const window = @min(o.context + mtp.max_rows, prompt.max_tokens);
    // wider prompt pass (TF_FLASHNEXT_CHUNK_SOLO): its scratch under a cap leaving room for admitted streams
    if (o.room != null and o.tp == 1 and !o.slide and e.chunk > e.busy_chunk) {
        const room = o.room.?;
        const fit = @import("cuda_solo_fit.zig");
        const start = e.chunk;
        const left = room.read(room.ctx) orelse return error.FlashNextRoomUnread;
        const used = cuda.usage(false);
        const pt = try @import("cuda_pages.zig").pageTest();
        const ring_b: u64 = if (is_dfly2) @import("dfly2_qsa_capture.zig").slot_bytes else if (o.drafter != null) @import("dflash.zig").ring_bytes else 0;
        const one_seq: u64 = try prompt.seqBytesPaged(window, pt, e.heads) + ring_b + visionBytes(o, e.heads.hidden());
        const fit_seq: u64 = if (o.one_stream) one_seq else blk: {
            const fit_plan: auto_window.Plan = .{
                .heads = e.heads,
                .page_test = pt,
                .head = if (own.head) |h| h.ids.len else null,
                .dflash = o.drafter != null and !is_dfly2,
                .dfly2 = is_dfly2,
                .tp2_head = false,
                .chunk = e.busy_chunk,
                .image_fixed = if (o.vision) |v| @as(usize, v.image_tokens) * e.heads.hidden() * 2 else 0,
                .image_per_row = if (o.vision != null) 16 else 0,
            };
            const streams_n: u64 = @max(1, @as(u64, o.requested_lanes));
            const draft_one: u64 = if (own.head) |h| (if (o.drafter != null) mtp.Draft.windowBytes(h.ids.len, e.heads) else 0) else 0;
            const multi_seq: u64 = streams_n * @as(u64, fit_plan.bytes(o.context)) -| draft_one + (256 << 20);
            break :blk @max(one_seq, multi_seq);
        };
        const after: fit.After = .{
            .seq = fit_seq,
            .window = window,
            .heads = e.heads,
            .draft_n = if (own.head) |h| h.ids.len else null,
            .dflash = o.drafter != null and !is_dfly2,
            .dfly2 = is_dfly2,
            .dfly2_fitq = is_dfly2_fitq,
            .logits = logitsBytes(round_streams),
        };
        const got = try fit.fit(fit.Trial{ .e = e, .window = window, .context = o.context }, fit.Limits{}, start, e.busy_chunk, used.device + used.host, left, after, @import("cuda_chunk.zig").soloAsked());
        e.chunk = got.rows;
        if (!busy_asked and multi_solo and e.chunk > e.busy_chunk) e.busy_chunk = @min(e.chunk, 4096);
        if (got.shrunk) std.log.info("flashnext: prompt passes of {d} rows, not {d}: the wider pass's scratch and stream caches exceed the {d:.2} GiB left on the card", .{ got.rows, start, @as(f64, @floatFromInt(left)) / (1 << 30) });
    }
    if (o.room != null and o.tp == 2 and !o.slide and e.chunk > e.busy_chunk) {
        const room = o.room.?;
        var left = room.read(room.ctx) orelse return error.FlashNextRoomUnread;
        if (own.ranks) |r| left = try r.room(left);
        const start = e.chunk;
        const got = @import("cuda_chunk.zig").tp2SoloFits(left, start, e.busy_chunk, @import("cuda_chunk.zig").soloAsked());
        if (got != start) {
            e.chunk = got;
            std.log.info("flashnext: two-card solo prompt passes kept at {d} rows, not {d}: {d:.2} GiB left on the tighter card is below the 8.00 GiB solo floor", .{ got, start, @as(f64, @floatFromInt(left)) / (1 << 30) });
        }
    }
    if (e.chunk != e.busy_chunk or e.chunk != prompt.batch.default_chunk) std.log.info("flashnext: prompt passes of {d} rows, {d} while another stream decodes", .{ e.chunk, e.busy_chunk });
    // --drafter: DFly2-QSA (BF16 default or opt-in FITQ via TF_DFLY2_FITQ=1, zero-KV) or legacy DFlash2.
    if (o.drafter) |ddir| {
        if (is_dfly2) {
            if (own.head == null) return error.DrafterNeedsDrafts;
            const target_fk: ?*const cuda.fitq.Kernels = if (own.engine.fitq) |fk| &fk.k else null;
            const dr = try @import("dfly2_qsa.zig").Drafter.load(gpa, io, driver, ctx, own.stream, ddir, o.kv8, own.engine.store.target(), target_fk);
            errdefer dr.deinit();
            own.dfly2 = dr;
            own.depth = @min(own.depth, @import("dfly2_qsa.zig").NUM_PROPOSALS);
            own.depth_greedy = @min(own.depth_greedy, @import("dfly2_qsa.zig").NUM_PROPOSALS);
        } else {
            const follower = o.tp == 2 and o.rank == 1;
            if (own.head == null and !follower) return error.DrafterNeedsDrafts;
            if (o.tp != 1 and own.engine.tp2 == null) return error.FlashNextDrafterOneRank;
            if (page_tokens > 0) return error.FlashNextPagesUnsupported; // pool lanes keep the MTP head's cache on pages
            // a model.fitq drafter loads only against the FITQ target it was written for (SPEC §4.2.4: weights_sha256)
            const dr = try @import("dflash.zig").Drafter.load(gpa, io, driver, ctx, own.stream, ddir, own.engine.chunk, own.engine.store.target(), &own.engine.store, o.rank);
            errdefer dr.deinit();
            // each rank's half of the target's vocabulary heads the drafts; their 16 best a row cross over the mailbox
            if (own.engine.tp2) |t| try dr.splitVocab(2, o.rank, drafterExchange(t));
            own.dflash = dr;
            own.depth = @min(own.depth, @import("dflash.zig").BLOCK - 1);
            own.depth_greedy = @min(own.depth_greedy, @import("dflash.zig").BLOCK - 1);
        }
    }
    errdefer if (own.dflash) |dr| dr.deinit();
    errdefer if (own.dfly2) |dr| dr.deinit();
    if (own.engine.fitq) |k| {
        if (k.experts.offload_pool) |pool| {
            pool.applyDrafterGate(own.dflash != null or own.dfly2 != null or own.head != null);
        }
    }
    // the pass's scratch for a full chunk, once for the engine (every prompt, window, round and head pass)
    const reserve_rows = @max(@min(o.context, own.engine.chunk), if (o.slide) @as(usize, @import("cuda_train.zig").pack_rows) else 0);
    _ = try own.engine.reserve(reserve_rows);
    if (own.engine.tp2 != null and @import("cuda_tp2_halves.zig").on(own.engine) and @import("dflash.zig").overlapOptOn()) {
        _ = try own.engine.reserveHalves(@min(@min(o.context, own.engine.chunk), 3072));
    }
    if (!e.store.keep_cache) @import("cuda_prompt_wt.zig").dropPageCache(gpa, io, dir, e.ngram.files.items); // else the draf
    // and an attention block's block scores at the window (64 MiB at 262,144 tokens)
    _ = try own.engine.reserveScores(window, @min(o.context, own.engine.chunk));
    // a shared round's or a shared verify's scores: up to a drafting round's rows (facts' batch_rows)
    own.logits = try cuda.DeviceBuffer.alloc(driver, logitsBytes(round_streams));
    errdefer own.logits.free();
    own.lanes = .empty;
    own.next = 0;
    if (o.slide) own.lay = try @import("cuda_slide.zig").layoutOf(gpa, io, dir);
    const page_test = try @import("cuda_pages.zig").pageTest();
    const plan: auto_window.Plan = .{
        .heads = own.engine.heads,
        .page_test = page_test,
        .head = if (own.head) |h| h.ids.len else null,
        .dflash = own.dflash != null,
        .dfly2 = own.dfly2 != null,
        .tp2_head = o.drafts and o.tp == 2,
        .chunk = own.engine.chunk,
        .image_fixed = if (o.vision) |v| @as(usize, v.image_tokens) * own.engine.heads.hidden() * 2 else 0,
        .image_per_row = if (o.vision != null) 16 else 0,
    };
    // contiguous caches without --slide (one rank or two, with or without --vision): each request reserves its own rows
    const per_request: ?@import("core").kv_pool.PerRequest = if (page_tokens == 0 and page_test == 0 and !o.slide) auto_window.perRequest(plan) else null;
    // no --context (cuda.zig asks `auto_streams`: --parallel N, or 1): the window is the longest the room holds, up to
    var fitted: ?usize = null;
    if (o.auto_streams > 0 and page_tokens == 0 and page_test == 0 and !o.slide) {
        const room = o.room orelse return error.FlashNextRoomUnread;
        var left = room.read(room.ctx) orelse return error.FlashNextRoomUnread;
        if (own.ranks) |r| left = try r.room(left);
        const streams: usize = if (per_request != null) 1 else o.auto_streams;
        const w = auto_window.fit(plan, streams, left, o.context) orelse auto_window.step;
        const gib = @as(f64, @floatFromInt(left)) / (1 << 30);
        if (per_request != null) {
            std.log.info("flashnext: no --context: a window of {d} tokens (the model's is {d}); each request reserves its own rows from the {d:.2} GiB left", .{ w, o.context, gib });
        } else std.log.info("flashnext: --parallel {d} with no --context: a window of {d} tokens a stream ({d} in all), of {d:.2} GiB left (the model's window is {d})", .{ o.auto_streams, w, w * o.auto_streams, gib, o.context });
        fitted = w;
        o.context = w;
        own.context = w;
    }
    const own_seq_bytes = try prompt.seqBytesPaged(@min(o.context + mtp.max_rows, prompt.max_tokens), page_test, own.engine.heads);
    const stream_bytes = plan.bytes(o.context);
    if (page_tokens > 0) {
        // the lane's head runs at the engine's chunk: its cache on the stream's pages, its buffers in the run
        own.kv.head = if (own.head) |h| .{ .draft_n = h.ids.len, .rows = own.engine.chunk } else null;
        const head_bytes = if (own.head) |h| mtp.Draft.bytes(window, h.ids.len, own.engine.chunk, own.engine.heads) else 0;
        own.kv.layout = @import("cuda_kv_lanes.zig").layout(o.context, page_tokens, own.kv.head, stream_bytes - own_seq_bytes - head_bytes);
    }
    if (own.ranks) |r| try load_cache.finishAfter(.{ r, std.math.maxInt(u64) }, ranks.Session.room) else load_cache.finish();
    // the weights are in: the n-gram table into the page cache behind them, so the first prompt finds its rows in RAM
    own.engine.ngram.warm();
    var facts = own.facts();
    if (own.dfly2 != null) {
        facts.draft_kv = .{ .bytes = 0, .dtype = .bf16, .scope = .stream_limit };
    } else if (own.head != null) {
        facts.draft_kv = .{ .bytes = 2 * @import("cuda_seq_bytes.zig").kvBytes(window, .full), .dtype = .bf16, .scope = .stream_limit };
    }
    if (@import("dfly2_stage_prof.zig").profPath()) |prof_path| {
        const dk: []const u8 = if (own.dfly2 != null) "DFly2-QSA" else if (own.dflash != null) "DFlash2" else if (own.head != null) "MTP" else "plain";
        const wp: []const u8 = if (own.dfly2) |dr| dr.weightPathName() else "none";
        const lc: []const u8 = if (own.dfly2) |dr| dr.linearCodeName() else "none";
        const ld: []const u8 = if (own.dfly2) |dr| dr.linearDispatchName() else "none";
        const gqa_path: []const u8 = if (own.dfly2) |dr| dr.gqaKernelPath() else "none";
        const sp = try @import("dfly2_stage_prof.zig").Profiler.initWithOpts(
            gpa,
            io,
            driver,
            prof_path,
            dk,
            wp,
            lc,
            ld,
            gqa_path,
            o.kv8,
            .{
                .verify_graph_opt_in = if (own.dfly2) |dr| dr.verify_graph_opt_in else false,
                .head_prof_on = if (own.dfly2) |dr| dr.head_prof_on else false,
            },
        );
        own.stage_prof = sp;
        own.engine.stage_prof = sp;
    }
    errdefer if (own.stage_prof) |sp| {
        own.engine.stage_prof = null;
        own.stage_prof = null;
        sp.deinit();
    };
    return .{
        .layout = own.kv.layout,
        .draft_kind = if (own.dfly2 != null) "DFly2-QSA" else if (own.dflash != null) "DFlash2" else null,
        .window = fitted,
        // one card, or the two-card split (both ranks keep their half-head states the same way: Session.saveHere)
        .host_snaps = (o.tp == 1 or (o.tp == 2 and own.engine.tp2 != null)) and page_tokens == 0,
        .snaps_host_first = o.tp == 2 and own.engine.tp2 != null,
        .vision = own.vision,
        .backend = own.backend(),
        .facts = facts,
        .rows = if (own.head != null) @intCast(@min(mtp.window(), mtp.max_rows)) else 2,
        .prompt_rows = @intCast(own.engine.chunk),
        .stream_bytes = stream_bytes,
        .per_request = per_request,
        .ctx = own,
        .deinit = F.release,
        .learns = if (o.slide) own else null,
        .learn_bytes = if (o.slide) @import("cuda_train.zig").memory() else 0,
        .target = own,
        .own_glue = own.set == null,
        .follow = if (o.rank != 0) F.follow else null,
    };
}

/// A shared round's or a shared verify's scores: up to a drafting round's rows (facts' batch_rows).
fn logitsBytes(round_streams: usize) usize {
    return @max(round_streams, mtp.round_rows) * prompt.vocabulary * 2;
}

/// A stream's image rows with --vision (its media state), else none.
fn visionBytes(o: anytype, hidden: usize) usize {
    const v = o.vision orelse return 0;
    return @as(usize, v.image_tokens) * hidden * 2 + 16 * o.context;
}

/// A captured set must provide every launch before it can replace the owned glue.
pub fn comparison(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, ctx: *const cuda.Context, dir: []const u8, drafts: bool, entries: []const []const u8, head_entries: []const []const u8) !?cuda.aot.Set {
    var set = try cuda.aot.Set.load(gpa, io, driver, ctx.device, dir);
    const holds = for (entries) |name| {
        if (!set.has(name)) break false;
    } else for (head_entries) |name| {
        if (drafts and !set.has(name)) break false;
    } else true;
    if (holds) return set;
    set.deinit();
    std.log.info("flashnext: the captured set at {s} lacks Flash Next's kernels; its own glue runs", .{dir});
    return null;
}

/// DFlash2's byte gather over the two-card split's mailbox (a graph node on the pass stream; `check` after a sync).
fn drafterExchange(t: *@import("cuda_tp2.zig").Tp2) @import("dflash.zig").Exchange {
    const M = @TypeOf(t.x.*);
    const X = struct {
        fn gather(ctx: *anyopaque, mine: u64, all: u64, n: usize, stream: cuda.abi.Stream) anyerror!void {
            const m: *M = @ptrCast(@alignCast(ctx));
            return m.allGatherBytes(mine, all, n, stream);
        }
        fn check(ctx: *anyopaque) anyerror!void {
            const m: *M = @ptrCast(@alignCast(ctx));
            return m.check();
        }
    };
    return .{ .ctx = t.x, .gather = X.gather, .check = X.check };
}
