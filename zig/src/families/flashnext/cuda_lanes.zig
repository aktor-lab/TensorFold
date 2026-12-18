//! Flash Next's lane backend on the native CUDA server: chunked prompts, MTP draft windows, and shared rounds.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const prompt = @import("cuda_prompt.zig");
const weights = @import("cuda_prompt_wt.zig");
const mtp = @import("cuda_mtp.zig");
const mtp_ops = @import("cuda_mtp_ops.zig");
const lanes_draft = @import("cuda_lanes_draft.zig");
const lanes_dflash = @import("cuda_lanes_dflash.zig");
const lanes_dfly2 = @import("cuda_lanes_dfly2.zig");
const stage_prof = @import("dfly2_stage_prof.zig");
const snap = @import("cuda_snap.zig");
const ranks = @import("cuda_rank_engine.zig");
const Glue = @import("cuda_glue.zig").Glue;
const living = @import("living");
const slide_mod = @import("cuda_slide.zig");
const train = @import("cuda_train.zig");
const bytes = @import("cuda_lanes_bytes.zig");
const kvl = @import("cuda_kv_lanes.zig");
const draws = @import("cuda_lanes_draws.zig");
const fast = @import("cuda_window_fast.zig");
const be = lanes.backend;
const ring = 1024;
const round_streams = 64; // Streams a round takes at most (a round with more live streams takes them in turns).
/// The Triton entry points the pass launches and the head's two more: a captured set replaces our glue with all.
pub const captured_entries = [_][]const u8{ "_embed", "_hc_writeback", "_qmm_hcdown", "_hc_reduce_act", "_qmm_upmix", "_ple_gate", "_ple_conv", "_attn_prep", "_attn_gate", "_pool", "_scores", "_chunks", "_merge", "_router", "_topk_rows" };
pub const captured_head_entries = [_][]const u8{ "_rmsnorm", "_add_streams" };
/// `Tri` launches our glue, or a captured set's. `open` loads the checkpoint and serves greedy or keyed draws.
pub fn Namespace(comptime Tri: type) type {
    return NamespaceFor(Tri, false);
}

pub fn NamespaceFor(comptime Tri: type, comptime qwen: bool) type {
    return struct {
        pub const model_type = if (qwen) "qwen4_moe" else "qwen4_exp";
        pub const formats: []const []const u8 = if (qwen) &.{"fitq"} else &.{ "mlx-q4g32", "modelopt-mixed", "tfq3" };
        // the model's window: past 2,048 keys the block indexer picks each row's 512 best blocks of 4 (cuda_batch.zig)
        pub const default_context: i64 = @intCast(prompt.max_tokens);
        // a prompt runs on the batched pass in chunks of this many rows, one a prefill_step: no staggered segments
        pub const max_segments: u32 = 1;
        pub const prompt_rows: u32 = @intCast(prompt.batch.default_chunk);
        /// The prompt cache's copies of a stream's state (cuda_snap.zig), called with `Loaded.target`.
        pub const snap_bytes = snaps.bytes;
        pub const snap_repeat_min: u32 = 16;
        pub const snap_intermediate = snap.ladder;
        pub const snap_save = snaps.save;
        pub const snap_restore = snaps.restore;
        pub const snap_drop = snaps.drop;
        /// Host-placed states' pinned buffers: reused when dropped, one pinned ahead, inside the budget (cuda_host_snap
        pub const snap_charged = snaps.charged;
        pub const snap_spare = snaps.spare;
        pub const snap_trim = snaps.trim;
        pub const snap_reuses = snaps.reuses;
        /// Where kept states go (native cuda_kv_pool.zig): pinned host memory if the card lacks room, else the device.
        pub const snap_place = snaps.place;
        pub const snap_window_bytes = snaps.windowBytes;
        /// A finished reply's state kept for the next turn (cuda_lanes_end.zig): decoded rows give the prompt pass's bi
        pub const snap_reply_end = true;
        pub const kept_view = @import("cuda_disk.zig").View(@This()); // their disk image (native/cuda_kept.zig)
        /// TF_FLASHNEXT_KV_PAGES: the pool's lanes, the pages of a request's rows and a drafted window (kvl).
        pub const windowRows = kvl.windowRows;
        pub fn attach(p: *anyopaque, streams: u32, count: usize) !void {
            const own = of(p);
            own.kv.pool = try kvl.Pool.initOn(own.gpa, own.engine, own.kv.layout.?, own.context, own.kv.head, streams, count, own.device, own.io);
            own.kv.paged_only = kvl.pagedOnly() and streams > 0;
        }
        pub fn fits(p: *anyopaque, rows: u32, max_tokens: u32) bool {
            of(p).settleParked(); // a parked lane's pages are free again before the pool is asked
            return of(p).kv.fits(rows, max_tokens);
        }
        pub fn ledgerPool(p: *anyopaque) ?*@import("core").kv_pool.Pool { // what the host's ledger counts (#1943)
            return if (of(p).kv.pool) |x| &x.pool else null;
        }
        /// The pass ignores its cuts, so states keep at any token; the MTP head reads one token on (lookahead 1).
        pub const cache_rules = struct {
            pub const lookahead: u32 = 1;
            pub const planned = false;
            pub const min_gap: u32 = 256;
            pub const min_prompt: u32 = 512;
        };
        pub const warm_quiet: u64 = 150 * std.time.ns_per_ms; // warm turns: a reply's background pass waits for quiet
        /// The room the CUDA memory budget grants beyond what the process holds now (native/cuda.zig's probe).
        pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };
        /// kv8: --kv-cache fp8, the attention caches as kv8 rows (int8 codes, an fp16 scale a 32; flashnext_attn.cu).
        pub const Options = struct { vision: ?@import("cuda_images.zig").Limits = null, context: usize, drafts: bool, segments: usize = 1, slide: bool = false, tp: usize = 1, rank: usize = 0, master: ?[]const u8 = null, master_port: u16 = 29551, one_stream: bool = false, requested_lanes: u32 = 1, kv8: bool = false, drafter: ?[]const u8 = null, room: ?Room = null, auto_streams: u32 = 0 };
        pub const takes_drafter = true; // --drafter: a DFlash2 draft model (dflash.zig) in place of the head's chains
        /// --kv-cache unasked: 8-bit caches where they run, bf16 elsewhere (native/cuda.zig asks before the load).
        pub const kv8Unasked = kvl.kv8Unasked;
        /// Living Weights' learner (--slide): lessons put neurons in each layer's pocket beside its shared expert.
        pub const slide = slide_mod.Slide(Tri);
        /// The first file a lesson would rewrite through a link, or null: a teaching copy may hard-link the others.
        pub const linked = slide_mod.linked;
        /// What a learner over the loaded engine `p` learns into; `dir` must outlive it.
        pub fn learnModel(p: *anyopaque, dir: []const u8) slide.Model {
            const own: *Cuda = @ptrCast(@alignCast(p));
            return .{ .e = own.engine, .tri = own.tri(), .dir = dir, .lay = own.lay };
        }
        /// One stream's prompt-and-reply driver, as native/cuda.zig types it; this family has none.
        pub const LoneRun = *const fn (ctx: *anyopaque, s: *lanes.Stream, hooks: *anyopaque, committed: *const fn (*anyopaque) void, yield: *const fn (*anyopaque) bool, resumed: bool) anyerror!bool;
        pub const Loaded = struct {
            vision: ?*@import("cuda_images.zig").Vision = null,
            backend: be.Backend,
            facts: lanes.Model,
            rows: u32,
            prompt_rows: u32,
            /// Device bytes each admitted stream allocates: its caches (and with the head, its cache and window).
            stream_bytes: usize,
            /// The host ledger's price of a request when each stream's cache is sized to its request (one rank,
            per_request: ?@import("core").kv_pool.PerRequest = null,
            /// Every stream allocates its own sequence; none rides on the engine's.
            free_streams: u32 = 0,
            ctx: *anyopaque,
            deinit: *const fn (*anyopaque) void,
            lone: ?LoneRun = null,
            learns: ?*anyopaque = null,
            learn_bytes: usize = 0,
            /// What the prompt cache's copies are taken from: the backend itself (snap_* look up the owner stream).
            target: *anyopaque,
            /// Whether our own glue runs (no captured set given, or one without this family's entry points).
            own_glue: bool = true,
            follow: ?*const fn (*anyopaque) anyerror!void = null,
            /// TF_FLASHNEXT_KV_PAGES: the streams beside the first take pages of one pool (null: their own caches).
            layout: ?@import("core").kv_pool.Layout = null,
            /// Kept states may go to pinned host memory (snap_place): one rank on whole windows only.
            host_snaps: bool = false,
            /// With host_snaps: the states go to the host whether or not the cache would fit on the card (the two-card
            snaps_host_first: bool = false,
            draft_kind: ?[]const u8 = null, // "DFlash2" with --drafter (the server's status names it)
            /// The window the load sized for `auto_streams` streams (null: `Options.context` stands).
            window: ?usize = null,
        };
        /// Device bytes of the checkpoint: the n-gram tables stay mapped, the MTP head counts; 0 if unread.
        pub fn deviceWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) u64 {
            return bytes.deviceWeightBytes(gpa, io, dir);
        }
        pub fn placementWeightBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, world: usize, rank: usize, drafts: bool) !u64 {
            return bytes.placementWeightBytes(gpa, io, dir, world, rank, drafts);
        }
        pub const worlds = bytes.worlds; // refused by name before admission and open, which take no others
        pub fn visionBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, rank: u32, world: u32) !u64 {
            return bytes.visionBytes(a, io, dir, rank, world);
        }

        pub fn healthy(ptr: *anyopaque) bool {
            if (of(ptr).ranks) |r| return r.healthy();
            return true;
        }

        pub fn benchmark(ptr: *anyopaque) struct { ranks: ?u32, group: ?[]const u8 } {
            const r = of(ptr).ranks;
            return .{ .ranks = if (r != null) 2 else 1, .group = if (r) |s| s.benchmark_group else null };
        }

        pub fn rankRoom(ptr: *anyopaque, local: u64) !u64 {
            if (of(ptr).ranks) |r| return r.room(local);
            return local;
        }

        /// A request this engine refuses, in words; with no engine (cuda.zig's open), a load it refuses.
        pub fn explain(ctx: ?*anyopaque, err: anyerror) ?[]const u8 {
            const words = @import("cuda_lanes_explain.zig");
            return if (ctx == null) words.open(err) else words.explain(err);
        }
        pub const explains_open = true;

        /// A stream's caches; with the head, its cache, a window's buffers and the drafts it holds for the next round.
        const Lane = struct {
            seq: prompt.Seq,
            draft: ?mtp.Draft = null,
            chain: mtp.Chain = .{},
            /// The prompt's next row while its pass runs a chunk a call; null once the prompt is in.
            filled: ?usize = 0,
            /// Where its caches came from: the pool's lanes, or its own (the one a pool leaves beside it).
            from: kvl.From = .none,
            /// Its sequence's, KV cache's, and draft's pooled blocks (Parts), given back when it drops.
            part_seq: ?cuda.DeviceBuffer = null,
            part_kv: ?cuda.DeviceBuffer = null,
            part_draft: ?cuda.DeviceBuffer = null,
            /// Kept states its current prompt chunk fills on the way, until the cache takes them
            prepared: [prompt.batch.max_marks]?*snap.Snap = .{ null, null },
            slot: ?@import("dflash.zig").Slot = null, // DFlash2's ring and last verify rows (--drafter)
            /// DFly2-QSA zero-KV per-stream anchor state (last committed hidden + 5x2051 QSA indices).
            dfly2_slot: ?@import("dfly2_qsa_capture.zig").Slot = null,
            dfly2_v_row0: usize = 0,
            dfly2_v_rows: usize = 0,
            dfly2_v_cap: usize = 0,
            dfly2_v_fed0: usize = 0,
            dfly2_last_clipped: bool = false,
            dfly2_step_index: u32 = 0,
            dfly2_last_exported_fed: usize = 0,
            dfly2_last_sampled: [mtp.wide_rows]u32 = undefined,
            /// Realized accepted drafts per round EMA for adaptive MoE draft width (bit-exact speculative control).
            acc_ema: f32 = 3.0,
            /// Realized DFlash2 proposed chain length EMA for suffix-vs-DFlash2 arbitration.
            df_proposed_ema: f32 = 5.0,
            /// Per-stream empirical tok/ms draft rate guard (#1446; inactive when offload is OFF -> 0% overhead).
            rate_guard: lanes.rate_guard.RateGuard = .{},
            /// Draft count proposed on this stream's previous round (0 = plain, used by rate_guard).
            last_drafted_k: usize = 0,
            /// Monotonic timestamp (ns) of this stream's previous draft() call for end-to-end round timing.
            last_round_ns: u64 = 0,
            /// Strictly per-request in-RAM suffix matcher (null when TF_DFLASH2_SUFFIX=0, freed on dropLane).
            suffix: ?@import("drafts.zig").SuffixIndex = null,
            suffix_policy: @import("drafts.zig").SuffixPolicy = .{},
            suffix_tokens: [mtp.wide_rows - 1]u32 = undefined,
            suffix_n: usize = 0,
            suffix_q: f64 = 0.0,
            suffix_last_match: usize = 0,
            suffix_last_proposed: usize = 0,
            suffix_req_rounds: u64 = 0,
            suffix_req_hits: u64 = 0,
            suffix_req_proposed: u64 = 0,
            suffix_req_accepted: u64 = 0,
            suffix_req_max_proposed: usize = 0,
            /// Back-pointer for default-off per-window stage profiler release flushing (null when off).
            prof_stream: ?*lanes.Stream = null,
        };

        const Parts = @import("cuda_lane_parts.zig").Parts;
        const seq_parts = @import("cuda_seq_parts.zig");
        const Ops = mtp.Ops(Tri);
        const snaps = @import("cuda_lanes_snap.zig").Snaps(Cuda);

        pub const Cuda = struct {
            gpa: std.mem.Allocator,
            context: usize,
            engine: *prompt.Engine,
            device: ?cuda.abi.Device = null, // the load context's: the page pool's arena maps from pieces on it
            io: ?std.Io = null, // the load's: the arena's thread maps pieces ahead with it
            vision: ?*@import("cuda_images.zig").Vision = null,
            ranks: ?*ranks.Session = null,
            head: ?*mtp.Head = null,
            dflash: ?*@import("dflash.zig").Drafter = null, // --drafter's: it drafts, the head's draws still verify
            dfly2: ?*@import("dfly2_qsa.zig").Drafter = null, // --drafter (DFly2-QSA): zero-KV upper-5 QSA drafter
            depth: usize = mtp.default_depth,
            depth_greedy: usize = mtp.default_depth_greedy,
            confidence: f64 = mtp.default_confidence,
            /// A captured Triton set (TENSORFOLD_CUDA_KERNELS) for comparison, else null: our own glue.
            set: ?cuda.aot.Set = null,
            glue: Glue,
            stream: cuda.Stream,
            lanes: std.AutoHashMapUnmanaged(*lanes.Stream, Lane) = .empty,
            parts: Parts = .{},
            /// A round's scores, every row [round_streams, vocab] bf16.
            logits: cuda.DeviceBuffer,
            /// A lone stream's wide-window buffers on shared-wide loads (GB10), made at the first copy that asks for them (cuda_lanes_dflash.zig).
            wide: ?mtp.Wide = null,
            wide_refused: bool = false,
            drawn: [ring]u32 = undefined,
            next: u64 = 0,
            /// --slide: the pocket's layout, from config.json at load.
            lay: living.Layout = undefined,
            kv: kvl.State = .{},
            /// Kept prompt states in pinned host memory (snap_place found no room on the card), else on the device.
            snap_host: bool = false,
            /// With snap_host: dropped states' pinned buffers for reuse, and one pinned ahead (cuda_host_snaps.zig).
            host_pool: ?@import("cuda_host_snaps.zig").Pool = null,
            /// The context a thread pinning ahead binds before it pins.
            cuda_ctx: ?*const cuda.Context = null,
            /// A reply end's copy was queued on `stream` and not waited for (cuda_lanes_snap.save): its lane parks.
            reply_copy: bool = false,
            /// The lane of a finished reply whose kept state is still copying out of it: freed by settleParked.
            parked: ?Lane = null,
            /// Strictly default-off per-window stage profiler (null when `TF_DFLY2_STAGE_PROF_PATH` is unset).
            stage_prof: ?*stage_prof.Profiler = null,

            pub fn tri(self: *Cuda) Tri {
                return .{ .set = if (self.set) |*x| x else null, .own = &self.glue, .s = self.stream };
            }

            pub fn ops(self: *Cuda) Ops {
                const shared_rows = if (self.dflash) |dr|
                    @min(self.logits.len / (prompt.vocabulary * 2), @import("dflash.zig").STEP_ROWS - dr.cursor)
                else if (self.dfly2) |dr|
                    @min(self.logits.len / (prompt.vocabulary * 2), dr.verify_cap)
                else
                    0;
                return .{ .e = self.engine, .tri = self.tri(), .h = self.head.?, .taps = if (self.dflash) |dr| dr.stepTaps() else null, .shared_rows = shared_rows, .wide_scores = if (self.logits.len >= mtp.wide_rows * prompt.vocabulary * 2) self.logits.ptr else 0, .wide = if (self.wide) |*w| w else null, .main = if (self.ranks != null) .{
                    .ptr = self,
                    .forward = mainForward,
                    .verify = mainVerify,
                    .rollback = mainRollback,
                } else null };
            }

            fn mainForward(ptr: *anyopaque, q: *prompt.Seq, ids: []const u32, hooks: prompt.batch.Hooks) anyerror!void {
                const self = of(ptr);
                return self.ranks.?.forward(Tri, self.tri(), q, ids, hooks, 0);
            }

            fn mainVerify(ptr: *anyopaque, q: *prompt.Seq, d: *mtp.Draft, ids: []const u32) anyerror!void {
                const self = of(ptr);
                // with DFlash2 its taps at the drafter's cursor, on rank 1 at the same row
                const dr = self.dflash orelse return self.ranks.?.verify(Tri, self.tri(), q, d, ids, .{});
                const row = [_]u32{@intCast(dr.cursor)};
                return self.ranks.?.verify(Tri, self.tri(), q, d, ids, .{ .rows = &row, .taps = dr.stepTaps() });
            }

            fn mainRollback(ptr: *anyopaque, q: *prompt.Seq, d: *mtp.Draft, keep: usize) anyerror!void {
                const self = of(ptr);
                return self.ranks.?.keep(Tri, self.tri(), q, d, keep);
            }

            pub fn backend(self: *Cuda) be.Backend {
                const scoring_table: be.Backend.VTable = .{
                    .prefill = prefillFn,
                    .prefill_step = prefillStepFn,
                    .prefill_steps = @import("cuda_lanes_share.zig").Steps(Cuda, Tri).call,
                    .cancel_prefill = cancelPrefillFn,
                    .first = firstFn,
                    .queue = queueFn,
                    .read = readFn,
                    .verify = verifyFn,
                    .keep = keepFn,
                    .draft = draftFn,
                    .release = releaseFn,
                    .tree = treeFn,
                    .probabilities = probabilitiesFn,
                    .score = @import("cuda_score.zig").Hook(Cuda, Tri).call,
                    .first_masked = firstMaskedFn,
                };
                // two ranks take prompt chunks one stream at a time unless overlap optimization enables paired/shared
                const ranked_table = comptime blk: {
                    var t = @import("cuda_score.zig").withoutScore(scoring_table);
                    t.prefill_steps = null;
                    break :blk t;
                };
                const ranked_opt_table = comptime @import("cuda_score.zig").withoutScore(scoring_table);
                const vt = if (self.ranks == null) &scoring_table else if (@import("dflash.zig").overlapOptOn()) &ranked_opt_table else &ranked_table;
                return .{
                    .ptr = self,
                    .warm_images = false,
                    .chunk_invariant = true,
                    .proposal_head = if (self.head) |h| &h.service else null,
                    .commit_observer = if (self.stage_prof) |sp| sp.commitObserver() else null,
                    // DFlash2 only exports speculative rows from keepFn. A full solo
                    // acceptance otherwise skips keepFn, leaving a gap in the capture.
                    .keep_full_lone = self.ranks == null and self.dflash != null and @import("dfly2_qsa_config.zig").committedLogitsPath() != null,
                    .first_before_draft = mtp.firstEarly(),
                    .vtable = vt,
                };
            }

            /// With the head: chains of up to 16 rows cut by its confidence, copies of up to the served window.
            pub fn facts(self: *const Cuda) lanes.Model {
                const drafting = self.head != null;
                return .{
                    .exact_width = if (drafting) @intCast(@min(mtp.window(), mtp.max_rows)) else 2,
                    .first_copy_rows = if (drafting) mtp.max_chain + 1 else 0,
                    .gpu_tokens = false,
                    .mtp = drafting,
                    .speculate = drafting,
                    .speculate_early = false,
                    .drafts = if (drafting) @intCast(@max(self.depth, self.depth_greedy)) else 0,
                    .draft_probabilities = drafting,
                    .streams_exact = true,
                    .hidden_rows = true,
                    .batch_rows = if (drafting) mtp.round_rows else round_streams,
                    .max_streams = round_streams,
                    // a shared round's streams draft in one head pass a step (lanes_draft.batched)
                    .draft_streams = drafting and lanes_draft.batchHeads(),
                };
            }

            fn take(self: *Cuda, token: u32) u64 {
                const h = self.next;
                self.drawn[h % ring] = token;
                self.next += 1;
                return h;
            }

            pub fn value(self: *const Cuda, feed: be.Feed) u32 {
                return switch (feed) {
                    .handle => |h| self.drawn[h % ring],
                    .value => |v| v,
                };
            }

            /// The token after seq.logits' row at `position`, within `mask` if any: the draw serial decoding makes.
            fn tokenAt(self: *Cuda, seq: *prompt.Seq, s: *lanes.Stream, position: u64, mask: []const u32) !u32 {
                return draws.one(self.gpa, .{ .logits = seq.logits, .sampling = s.sampling, .position = position, .mask = mask });
            }

            pub fn lane(self: *Cuda, s: *lanes.Stream) !*Lane {
                return self.lanes.getPtr(s) orelse return error.UnknownStream;
            }

            /// A parked lane dropped once its reply end's copy is done (the stream waited for first).
            pub fn settleParked(self: *Cuda) void {
                var l = self.parked orelse return;
                self.parked = null;
                dropLane(self, &l); // drains the stream first: the queued copy lands before any buffer goes back
            }

            /// The stream's caches, from the kept state the cache names on a restore; its prompt pass starts there.
            pub fn open(self: *Cuda, s: *lanes.Stream) !*Lane {
                const ids = s.prompt();
                if (ids.len == 0 or ids.len + s.max_new > self.context) return error.PromptTooLong;
                self.settleParked(); // its buffers back to the parts and pool before this lane takes any
                const gop = try self.lanes.getOrPut(self.gpa, s);
                if (gop.found_existing) dropLane(self, gop.value_ptr);
                const drafting = self.head != null and s.drafts;
                // without the head's drafts, one row a stream a round: only a drafted window can rewind its states
                if (!drafting) {
                    s.drafts = false;
                    s.proposer = null;
                } else if (self.dfly2 != null) {
                    // DFly2-QSA runs purely neural B8 drafting with suffix drafting disabled (parity invariant).
                    s.proposer = null;
                } else if (self.dflash != null and lanes_dflash.suffixEnabled()) {
                    // Hybrid in-session suffix arbitration runs inside cuda_lanes_dflash.draft() so it skips the
                    // DFlash2 GPU block pass while keeping DFlash2's context ring in sync; suppress redundant
                    // core/lanes SuffixLookup on this lane. Flag OFF leaves s.proposer completely untouched.
                    s.proposer = null;
                }
                // a window's rows past the reply's last token (its drafts) still need cache slots
                const cap = @min(ids.len + s.max_new + (if (drafting) mtp.bufferRows() else 0), prompt.max_tokens);
                const from = self.kv.choose();
                // a contiguous lane's fixed-size and KV blocks from the parts kept from an earlier stream (1-card or TP
                var part_seq: ?cuda.DeviceBuffer = null;
                var part_kv: ?cuda.DeviceBuffer = null;
                if (self.parts.on and from != .pool) {
                    if (self.parts.takeSeq(self.engine.driver, seq_parts.seqPartsBytes(self.engine.heads))) |bs| {
                        if (self.parts.takeKv(self.engine.driver, seq_parts.kvBlockBytes(cap, self.engine.heads))) |bk| {
                            part_seq = bs;
                            part_kv = bk;
                        } else |_| {
                            self.parts.giveSeq(self.gpa, bs);
                        }
                    } else |_| {}
                }
                gop.value_ptr.* = .{ .seq = (if (self.ranks) |r|
                    (if (part_seq != null and part_kv != null) r.createIn(cap, part_seq.?, part_kv.?) else r.create(cap))
                else if (from == .pool)
                    self.kv.pool.?.open(cap)
                else if (part_seq != null and part_kv != null)
                    seq_parts.newSeqBlocks(self.engine, cap, part_seq.?, part_kv.?)
                else
                    self.engine.newSeq(cap)) catch |err| {
                    if (part_seq) |b| self.parts.giveSeq(self.gpa, b);
                    if (part_kv) |b| self.parts.giveKv(self.gpa, b);
                    self.lanes.removeByPtr(gop.key_ptr);
                    return err;
                }, .from = from, .part_seq = part_seq, .part_kv = part_kv };
                self.kv.opened(from);
                const l = gop.value_ptr;
                l.seq.untaught = s.untaught;
                errdefer {
                    dropLane(self, l);
                    self.lanes.removeByPtr(gop.key_ptr);
                }
                if (drafting and from != .pool and l.part_seq != null) {
                    l.part_draft = try self.parts.takeDraft(self.engine.driver, mtp.Draft.partsBytes(self.head.?.ids.len, lanes_dflash.draftRows(self), self.engine.heads));
                    l.draft = try mtp.Draft.initParts(self.gpa, self.engine.driver, self.stream, cap, self.head.?.ids.len, lanes_dflash.draftRows(self), self.engine.heads, l.part_draft.?, self.dflash == null and self.dfly2 == null);
                } else if (drafting) l.draft = if (from == .pool) try self.kv.pool.?.draft(&l.seq, cap) else if (self.dflash != null or self.dfly2 != null) try mtp.Draft.initWindows(self.gpa, self.engine.driver, self.stream, cap, self.head.?.ids.len, self.engine.heads) else try mtp.Draft.init(self.gpa, self.engine.driver, self.stream, cap, self.head.?.ids.len, self.engine.chunk, self.engine.heads);
                if (l.draft) |*d| d.label = s.id;
                if (self.dflash != null) try lanes_dflash.openSlot(self, l);
                if (self.dfly2 != null) try lanes_dfly2.openSlot(self, l);
                if (self.stage_prof) |sp| {
                    sp.onOpen(s);
                    l.prof_stream = s;
                }
                s.cached = 0;
                // one rank restores first so a kept state's images skip the tower; ranks send every image's rows unfed
                if (self.ranks == null) {
                    try snaps.resumeKept(self, s, l, ids.len);
                    if (l.filled) |at| if (at > 0) {
                        if (l.slot) |*sl| self.dflash.?.restart(sl, at);
                        lanes_dfly2.invalidateSlot(l);
                    };
                }
                if (s.images.len != 0) {
                    const v = self.vision orelse return error.VisionNotEnabled;
                    l.seq.media = try v.state(ids, s.images, if (self.ranks == null) l.filled.? else 0);
                    if (self.ranks) |r| try r.setMedia(&l.seq);
                }
                if (l.draft) |*d| d.media = if (l.seq.media) |*m| m.view() else null;
                if (self.ranks != null) {
                    try snaps.resumeKept(self, s, l, ids.len);
                    if (l.filled) |at| if (at > 0) if (l.slot) |*sl| self.dflash.?.restart(sl, at);
                }
                return l;
            }
            /// One prompt chunk, rows picked as it starts, cut at a mark it cannot keep on the way; true once the last.
            pub fn step(self: *Cuda, s: *lanes.Stream, l: *Lane, max_rows: u32) !bool {
                const ids = s.prompt();
                const at = l.filled orelse return true;
                if (s.isCancelled()) {
                    s.keepInterruptedPrefill(@intCast(at));
                    return error.Cancelled;
                }
                const rows = capped(@import("cuda_chunk.zig").passRows(&self.lanes, s, if (s.yield_check == null) self.engine.chunk else self.engine.busy_chunk, self.engine.busy_chunk), max_rows);
                var marks: [prompt.batch.max_marks]prompt.batch.Mark = .{ .{}, .{} };
                defer snaps.dropPrepared(self, l);
                const cut = snaps.cut(self, s, l, ids, at, @min(ids.len, at + rows), &marks);
                const last = cut.stop == ids.len;
                self.engine.ngram.warmAhead(ids, cut.stop, @min(ids.len, cut.stop + rows));
                if (l.draft) |*d| {
                    if (self.dfly2 != null) {
                        try lanes_dfly2.prefillChunk(self, l, d, ids, at, cut.stop, marks);
                    } else {
                        try lanes_dflash.prefillChunk(self, l, d, ids, at, cut.stop, marks);
                    }
                } else if (self.ranks) |r| {
                    try r.forward(Tri, self.tri(), &l.seq, ids[at..cut.stop], .{ .logits = if (last) .last else .none, .prompt = true }, 0);
                } else try self.engine.forward(Tri, self.tri(), &l.seq, ids[at..cut.stop], .{ .logits = if (last) .last else .none, .prompt = true, .marks = marks });
                l.filled = if (last) null else cut.stop;
                if (cut.kept > 0) try snaps.handOver(self, s, l, marks[0..cut.kept]);
                if (!last and std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(cut.stop)) != null) if (s.reuse.hook) |k| k.at(k.ptr, s, @intCast(cut.stop));
                return last;
            }
        };
        pub fn open(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, captured: ?[]const u8, o: Options) !Loaded {
            return @import("cuda_lanes_load.zig").open(@This(), gpa, io, ctx, dir, captured, o);
        }

        /// The captured set at `dir` when it holds every entry point (the head's too when drafting), else null.
        pub fn comparison(gpa: std.mem.Allocator, io: std.Io, driver: *cuda.Driver, ctx: *const cuda.Context, dir: []const u8, drafts: bool) !?cuda.aot.Set {
            return @import("cuda_lanes_load.zig").comparison(gpa, io, driver, ctx, dir, drafts, &captured_entries, &captured_head_entries);
        }

        pub fn follow(ptr: *anyopaque) anyerror!void {
            const self = of(ptr);
            const r = self.ranks.?;
            // --drafter at --tp 2: rank 1's drafter follows rank 0's calls (a ring a sequence) for the whole loop
            if (self.dflash) |dr| {
                var f: @import("dflash_ranks.zig").Follower(Tri) = .{ .gpa = self.gpa, .dr = dr, .e = self.engine, .tri = self.tri(), .parts = &r.parts };
                defer f.deinit();
                r.drafter_hook = f.hook();
                defer r.drafter_hook = null;
                return r.follow(Tri, self.tri(), self.logits.ptr);
            }
            return r.follow(Tri, self.tri(), self.logits.ptr);
        }

        pub fn release(p: *anyopaque) void {
            const own: *Cuda = @ptrCast(@alignCast(p));
            @import("cuda_lanes_share.zig").report();
            cuda.completion.drain(own.engine.driver, own.stream, "flashnext: release did not drain");
            own.settleParked();
            var it = own.lanes.valueIterator();
            while (it.next()) |l| dropLane(own, l);
            own.lanes.deinit(own.gpa);
            if (own.stage_prof) |sp| {
                own.engine.stage_prof = null;
                own.stage_prof = null;
                sp.deinit();
            }
            own.parts.deinit(own.gpa);
            own.engine.round_graph.clear();
            // Clear every cached CUDA graph before freeing logits/drafter buffers or unloading drafter modules.
            own.engine.graphs.clear(own.gpa);
            own.logits.free();
            if (own.wide) |*w| w.deinit();
            if (own.head) |h| h.deinit();
            if (own.dflash) |dr| dr.deinit();
            if (own.dfly2) |dr| {
                dr.setVerifyProof(own.engine.verify_proof);
                dr.deinit();
            }
            if (own.vision) |v| v.deinit();
            if (own.ranks) |r| r.deinit();
            if (own.kv.pool) |kp| kp.deinit();
            if (own.host_pool) |*hp| hp.deinit();
            own.engine.deinit();
            if (own.set) |*x| x.deinit();
            own.glue.deinit();
            own.stream.deinit();
            own.gpa.destroy(own);
        }

        fn dropLane(self: *Cuda, l: *Lane) void {
            self.engine.joinRollback() catch {};
            cuda.completion.drain(self.engine.driver, self.stream, "flashnext: a failed or closed lane did not drain");
            if (self.stage_prof) |sp| {
                if (l.prof_stream) |ps| {
                    sp.onRelease(ps);
                    l.prof_stream = null;
                }
            }
            snaps.dropPrepared(self, l);
            if (l.draft) |*d| d.deinit();
            lanes_dflash.dropSlot(self, l);
            lanes_dfly2.dropSlot(self, l);
            if (self.ranks) |r| r.drop(&l.seq) else if (!self.kv.close(l.from, &l.seq)) l.seq.deinit(self.gpa);
            // the blocks after both: a state / spare swap may have left views of each in the other
            if (l.part_draft) |b| self.parts.giveDraft(self.gpa, b);
            if (l.part_seq) |b| self.parts.giveSeq(self.gpa, b);
            if (l.part_kv) |b| self.parts.giveKv(self.gpa, b);
            l.part_draft = null;
            l.part_seq = null;
            l.part_kv = null;
        }

        fn of(ptr: *anyopaque) *Cuda {
            return @ptrCast(@alignCast(ptr));
        }

        fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
            const self = of(ptr);
            const l = try self.open(s);
            while (!s.yields()) if (try self.step(s, l, 0)) return; // a warm pass steps aside between chunks
            s.keepInterruptedPrefill(@intCast(l.filled.?)); // the cache keeps what it filled
            return error.Yielded;
        }

        /// One chunk of the stream's prompt between the other streams' rounds; the first call opens its caches.
        fn prefillStepFn(ptr: *anyopaque, s: *lanes.Stream, max_rows: u32) anyerror!bool {
            const self = of(ptr);
            if (self.lanes.getPtr(s) == null and self.kv.waits(s.prompt().len + s.max_new, self.lanes.count())) return false;
            const l = if (self.lanes.getPtr(s)) |x| (if (x.filled != null) x else try self.open(s)) else try self.open(s);
            @import("cuda_lanes_share.zig").counts.alone += 1;
            return self.step(s, l, max_rows);
        }

        /// A pass's rows under the host's cap (--decode-share's chunk hint; 0: none).
        fn capped(rows: usize, max_rows: u32) usize {
            return if (max_rows == 0) rows else @max(1, @min(rows, max_rows));
        }

        fn cancelPrefillFn(ptr: *anyopaque, s: *lanes.Stream) !void {
            if (of(ptr).lanes.getPtr(s)) |l| if (l.filled) |at| s.keepInterruptedPrefill(@intCast(at));
        }

        fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
            const self = of(ptr);
            const l = try self.lane(s);
            if (l.filled != null or position != l.seq.fed) return error.PositionMismatch;
            const tok = try self.tokenAt(&l.seq, s, position, &.{});
            try lanes_dfly2.exportFirstCommittedLogits(self, s, l, position, tok);
            return self.take(tok);
        }

        /// The first token drawn among `mask`'s allowed tokens (structured output), from the prompt's last row.
        fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, mask: []const u32) anyerror!u64 {
            const self = of(ptr);
            const l = try self.lane(s);
            if (l.filled != null or position != l.seq.fed) return error.PositionMismatch;
            const tok = try self.tokenAt(&l.seq, s, position, mask);
            try lanes_dfly2.exportFirstCommittedLogits(self, s, l, position, tok);
            return self.take(tok);
        }

        fn queueFn(_: *anyopaque, _: *lanes.Stream, _: be.Feed, _: u64) anyerror!u64 {
            return error.NotPipelined;
        }

        fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
            const self = of(ptr);
            if (handle >= self.next or self.next - handle > ring) return error.NoSuchToken;
            return self.drawn[handle % ring];
        }

        /// A drafting stream's window in one batched pass; streams without drafts share rounds, each row its own bits.
        const draft_hooks = @import("cuda_lanes_hooks.zig").Hooks(Tri, Cuda, dropLane);
        const verifyFn = draft_hooks.verifyFn;
        const keepFn = draft_hooks.keepFn;
        const draftFn = draft_hooks.draftFn;
        const treeFn = draft_hooks.treeFn;
        const probabilitiesFn = draft_hooks.probabilitiesFn;
        const releaseFn = draft_hooks.releaseFn;
        test {
            _ = @import("cuda_lane_parts.zig");
            _ = @import("cuda_images_test.zig").Cases(Cuda, Cuda.open, dropLane);
            _ = @import("cuda_lanes_restore_test.zig").Cases(Cuda, Cuda.open, snaps.restore, dropLane);
            _ = @import("cuda_lanes_admission_test.zig").Cases(Cuda, Cuda.open, dropLane);
            _ = @import("cuda_score.zig").CapabilityCases(Cuda);
            _ = @import("cuda_lanes_vision_test.zig").Cases(@This());
            _ = @import("cuda_lanes_open_test.zig").Cases(open);
            _ = @import("cuda_solo_fit.zig");
            _ = @import("cuda_auto_window.zig");
            _ = @import("cuda_tree.zig");
            _ = @import("dfly2_qsa_config.zig");
            _ = @import("dfly2_qsa_capture.zig");
            _ = @import("dfly2_qsa_load.zig");
            _ = @import("dfly2_qsa_fitq_read.zig");
            _ = @import("dfly2_qsa_fitq.zig");
        }
    };
}
