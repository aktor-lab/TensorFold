//! Strictly default-off per-window CUDA event & monotonic host stage profiler for DFly2-QSA and plain baselines.
//! Activated ONLY when `TF_DFLY2_STAGE_PROF_PATH` is set (non-empty). Zero allocations, zero CUDA events,
//! zero host timers, and zero behavior change when unset.
//!
//! Fidelity guarantees:
//! - Preallocated `CUevent` pool created once at load and destroyed at release (zero mid-run event creation).
//! - Zero per-window `cuEventSynchronize` / `cuStreamSynchronize` / `cuCtxSynchronize`: deferred `cuEventElapsedTime`
//!   readback runs ONLY on stream release / engine release after TensorFold's natural stream drain.
//! - Capture safety: checks `cuStreamIsCapturing` before every `cuEventRecord`; skips recording and marks
//!   `skipped_capture` if a stream is capturing a CUDA graph.
//! - Explicit status reporting: never fabricates or silently zeros `gpu_ms` on skipped, nested/overlapped,
//!   host-only, pool-exhausted, not-ready, or CUDA-error stages.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const be = lanes.backend;
const pipe_time = @import("cuda_fitq_pipe.zig");
const cap = @import("dfly2_qsa_capture.zig");

pub const schema_version = "dfly2-qsa-stage-prof-v1";
pub const default_max_pairs: usize = 4096;
pub const min_max_pairs: usize = 64;
pub const max_max_pairs: usize = 16384;
pub const max_batch_streams: usize = 64;

pub const VerifyExecMode = enum {
    not_run,
    graph_replay,
    graph_capture,
    graph_update,
    eager,
    fallback,
};

pub const VerifyExec = struct {
    mode: VerifyExecMode = .not_run,
    reason: []const u8 = "not_run",
};

/// Monotonic zero-GPU-sync host proof counters for verify graph execution (active in both
/// uninstrumented `timers-off` runs and `events` runs).
pub const VerifyGraphProof = struct {
    total: u64 = 0,
    dfly2_total: u64 = 0,
    dfly2_window_total: u64 = 0,
    dfly2_shared_total: u64 = 0,
    graph_captures: u64 = 0,
    graph_replays: u64 = 0,
    graph_updates: u64 = 0,
    eagers_first_sighting: u64 = 0,
    eagers_bypassed: u64 = 0,
    fallbacks: u64 = 0,
    last_mode: VerifyExecMode = .not_run,
    last_reason: []const u8 = "not_run",

    pub fn observe(p: *VerifyGraphProof, exec: VerifyExec, is_dfly2: bool, is_shared: bool) void {
        p.total += 1;
        if (is_dfly2) {
            p.dfly2_total += 1;
            if (is_shared) {
                p.dfly2_shared_total += 1;
            } else {
                p.dfly2_window_total += 1;
            }
        }
        switch (exec.mode) {
            .graph_capture => p.graph_captures += 1,
            .graph_replay => p.graph_replays += 1,
            .graph_update => p.graph_updates += 1,
            .eager => {
                if (std.mem.eql(u8, exec.reason, "graph_first_sighting_eager") or
                    std.mem.eql(u8, exec.reason, "graph_cache_cleared_eager"))
                {
                    p.eagers_first_sighting += 1;
                } else {
                    p.eagers_bypassed += 1;
                }
            },
            .fallback => p.fallbacks += 1,
            .not_run => {},
        }
        p.last_mode = exec.mode;
        p.last_reason = exec.reason;
    }
};

/// Opt-in sub-stage breakdown inside DFly2-QSA `draft_heads` (active ONLY when `TF_DFLY2_HEAD_PROF=1`
/// alongside `TF_DFLY2_STAGE_PROF_PATH`). Resolves and recycles event pairs right after `draftBatch`'s
/// existing natural `st.synchronize()` (zero extra syncs, <= 91 event pairs peak per round).
pub const HeadSubStage = enum(usize) {
    hc_embed_norm = 0,
    hc_concat_copy = 1,
    hc_guq_produce = 2,
    hc_guq_gemv = 3,
    hc_swiglu_qnorm = 4,
    hc_down_produce = 5,
    hc_down_gemv = 6,
    hc_gqa = 7,
    hc_o_produce = 8,
    hc_o_gemv = 9,
    hc_add3_conf = 10,
    hc_lm_head = 11,
    hc_argmax = 12,
};

pub const num_head_sub_stages = @typeInfo(HeadSubStage).@"enum".field_names.len;

pub const HeadSubAccum = struct {
    calls: u32 = 0,
    gpu_ok_calls: u32 = 0,
    gpu_ms_sum: f64 = 0.0,
    host_ns_sum: u64 = 0,
    skipped_capture: u32 = 0,
    pool_exhausted: u32 = 0,
    unavailable_not_ready: u32 = 0,
    event_errors: u32 = 0,
    last_cuda_err: i32 = 0,
};

pub const HeadSubSpan = struct {
    sub: HeadSubStage,
    stream: cuda.Stream,
    pair_idx: ?u32 = null,
    status: StageStatus = .skipped_not_run,
    cuda_err: i32 = 0,
    start_ns: u64 = 0,
};

const PendingHeadEvent = struct {
    sub: HeadSubStage,
    pair_idx: u32,
};

pub const StageId = enum(usize) {
    verify = 0,
    verify_draws = 1,
    accept_rollback = 2,
    qsa_prep = 3,
    copies_h2d = 4,
    draft_trunk = 5,
    draft_heads = 6,
    copies_d2h = 7,
    host_sync = 8,
};

pub const num_stages = @typeInfo(StageId).@"enum".field_names.len;

pub const StageStatus = enum {
    skipped_not_run,
    ok,
    host_only,
    skipped_capture,
    pool_exhausted,
    unavailable_not_ready,
    event_error,
    incomplete,
};

pub const StreamKind = enum {
    none,
    main,
    side_rollback,
    host,
};

pub const RollbackKind = enum {
    not_run,
    gpu_replay,
    settle_noop,
    idempotent_noop,
};

/// Returns the configured JSONL output path if `TF_DFLY2_STAGE_PROF_PATH` is set and non-empty, else null.
pub fn profPath() ?[]const u8 {
    const raw = std.c.getenv("TF_DFLY2_STAGE_PROF_PATH") orelse return null;
    const s = std.mem.span(raw);
    if (s.len == 0) return null;
    return s;
}

pub fn enabled() bool {
    return profPath() != null;
}

pub fn configuredMaxPairs() usize {
    const raw = std.c.getenv("TF_DFLY2_STAGE_PROF_MAX_PAIRS") orelse return default_max_pairs;
    const s = std.mem.span(raw);
    if (s.len == 0) return default_max_pairs;
    const parsed = std.fmt.parseInt(usize, s, 10) catch return default_max_pairs;
    return std.math.clamp(parsed, min_max_pairs, max_max_pairs);
}

const EventPair = struct {
    start: cuda.abi.Event = null,
    end: cuda.abi.Event = null,
    refcount: u32 = 0,
    resolved: bool = false,
    gpu_ms: ?f64 = null,
    status: StageStatus = .skipped_not_run,
    cuda_err: i32 = 0,
};

const EventPairPool = struct {
    driver: *const cuda.Driver,
    pairs: []EventPair,
    free_stack: []u32,
    free_len: usize,
    peak_in_use: usize = 0,
    exhausted_count: u64 = 0,

    fn init(gpa: std.mem.Allocator, driver: *const cuda.Driver, count: usize) !EventPairPool {
        const pairs = try gpa.alloc(EventPair, count);
        errdefer gpa.free(pairs);
        const free_stack = try gpa.alloc(u32, count);
        errdefer gpa.free(free_stack);
        var created: usize = 0;
        errdefer {
            for (pairs[0..created]) |p| {
                if (p.end != null) _ = driver.api.cuEventDestroy_v2(p.end);
                if (p.start != null) _ = driver.api.cuEventDestroy_v2(p.start);
            }
        }
        for (pairs, 0..) |*p, i| {
            p.* = .{};
            try driver.check(driver.api.cuEventCreate(&p.start, 0), "cuEventCreate");
            const rc = driver.api.cuEventCreate(&p.end, 0);
            if (rc != cuda.abi.success) {
                _ = driver.api.cuEventDestroy_v2(p.start);
                p.start = null;
                try driver.check(rc, "cuEventCreate");
            }
            created = i + 1;
            free_stack[count - 1 - i] = @intCast(i);
        }
        return .{
            .driver = driver,
            .pairs = pairs,
            .free_stack = free_stack,
            .free_len = count,
        };
    }

    fn deinit(pool: *EventPairPool, gpa: std.mem.Allocator) void {
        for (pool.pairs) |p| {
            if (p.end != null) _ = pool.driver.api.cuEventDestroy_v2(p.end);
            if (p.start != null) _ = pool.driver.api.cuEventDestroy_v2(p.start);
        }
        gpa.free(pool.free_stack);
        gpa.free(pool.pairs);
    }

    fn acquire(pool: *EventPairPool) ?u32 {
        if (pool.free_len == 0) {
            pool.exhausted_count += 1;
            return null;
        }
        pool.free_len -= 1;
        const idx = pool.free_stack[pool.free_len];
        const in_use = pool.pairs.len - pool.free_len;
        if (in_use > pool.peak_in_use) pool.peak_in_use = in_use;
        const p = &pool.pairs[idx];
        p.refcount = 1;
        p.resolved = false;
        p.gpu_ms = null;
        p.status = .incomplete;
        p.cuda_err = 0;
        return idx;
    }

    fn retain(pool: *EventPairPool, idx: u32) void {
        pool.pairs[idx].refcount += 1;
    }

    /// Deferred non-blocking readback. NEVER calls `cuEventSynchronize` or `cuStreamSynchronize`.
    fn resolveNoSync(pool: *EventPairPool, idx: u32) void {
        const p = &pool.pairs[idx];
        if (p.resolved) return;
        p.resolved = true;
        const api = &pool.driver.api;
        const qrc = api.cuEventQuery(p.end);
        if (qrc == cuda.abi.error_not_ready) {
            p.status = .unavailable_not_ready;
            p.gpu_ms = null;
            p.cuda_err = 0;
            return;
        }
        if (qrc != cuda.abi.success) {
            p.status = .event_error;
            p.gpu_ms = null;
            p.cuda_err = qrc;
            return;
        }
        var ms: f32 = 0.0;
        const erc = api.cuEventElapsedTime(&ms, p.start, p.end);
        if (erc != cuda.abi.success or !std.math.isFinite(ms) or ms < 0.0 or ms > 1e12) {
            p.status = .event_error;
            p.gpu_ms = null;
            p.cuda_err = if (erc != cuda.abi.success) erc else -1;
            return;
        }
        p.status = .ok;
        p.gpu_ms = @floatCast(ms);
        p.cuda_err = 0;
    }

    fn releaseRef(pool: *EventPairPool, idx: u32) void {
        const p = &pool.pairs[idx];
        std.debug.assert(p.refcount > 0);
        p.refcount -= 1;
        if (p.refcount == 0) {
            pool.free_stack[pool.free_len] = idx;
            pool.free_len += 1;
        }
    }
};

pub const StageRec = struct {
    status: StageStatus = .skipped_not_run,
    stream_kind: StreamKind = .none,
    overlap_nested: bool = false,
    shared_batch: bool = false,
    shared_batch_size: u32 = 0,
    invocations: u32 = 0,
    host_ns: u64 = 0,
    gpu_ms: ?f64 = null,
    pair_idx: ?u32 = null,
    cuda_err: i32 = 0,
};

pub const WindowRec = struct {
    window_index: u64 = 0,
    turn_id: u64 = 0,
    commit_seen: bool = false,
    commit_kind: ?be.CommitKind = null,
    participants: u32 = 1,
    start_index: u64 = 0,
    emitted: u32 = 0,
    verify_rows: u32 = 0,
    offered: u32 = 0,
    accepted_raw: u32 = 0,
    truncated: bool = false,
    keep_expected: bool = false,
    keep_called: bool = false,
    rollback_kind: RollbackKind = .not_run,
    verify_exec: VerifyExec = .{},
    verify_batch_streams: u32 = 0,
    verify_batch_rows: u32 = 0,
    graph_tail_best_queued: bool = false,
    mask_embed_init_ran: bool = false,
    copy_h2d_bytes: u64 = 0,
    copy_d2h_bytes: u64 = 0,
    start_ns: u64 = 0,
    end_ns: u64 = 0,
    loop_gap_ns: u64 = 0,
    has_prev_window: bool = false,
    stages: [num_stages]StageRec = @splat(.{}),
    head_sub: [num_head_sub_stages]HeadSubAccum = @splat(.{}),
};

const StreamLog = struct {
    request_id: []u8,
    request_id_hash: u64,
    next_window_index: u64 = 0,
    last_window_end_ns: u64 = 0,
    active_window: ?usize = null,
    windows: std.ArrayList(WindowRec) = .empty,

    fn deinit(sl: *StreamLog, gpa: std.mem.Allocator) void {
        gpa.free(sl.request_id);
        sl.windows.deinit(gpa);
    }
};

pub const GpuSpan = struct {
    stage: StageId,
    stream: cuda.Stream,
    stream_kind: StreamKind,
    pair_idx: ?u32 = null,
    status: StageStatus = .skipped_not_run,
    overlap_nested: bool = false,
    cuda_err: i32 = 0,
    start_ns: u64 = 0,
    active_depth_pushed: bool = false,
};

pub const Profiler = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    driver: *const cuda.Driver,
    path: []u8,
    run_id: []u8,
    draft_kind: []const u8,
    weight_path: []const u8,
    linear_code: []const u8,
    linear_dispatch: []const u8,
    gqa_kernel_path: []const u8,
    kv8: bool,
    verify_graph_opt_in: bool = false,
    head_prof_on: bool = false,
    pool: EventPairPool,
    pending_head_events: std.ArrayList(PendingHeadEvent) = .empty,
    streams: std.AutoHashMapUnmanaged(*lanes.Stream, StreamLog) = .empty,
    /// Temporary pointers to the streams participating in the current `verify`/`draft`/`keep` call
    /// so lower-level Engine/Drafter helpers (`draftBatch`, `replayManyStaged`, `draws`) can attach
    /// GPU/host stage timings without widening every internal signature.
    current_streams: [max_batch_streams]*lanes.Stream = undefined,
    current_count: usize = 0,
    active_gpu_depth: u32 = 0,
    header_written: bool = false,
    io_errors: u64 = 0,

    pub const InitOpts = struct {
        verify_graph_opt_in: bool = false,
        head_prof_on: bool = false,
    };

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        driver: *const cuda.Driver,
        path: []const u8,
        draft_kind: []const u8,
        weight_path: []const u8,
        linear_code: []const u8,
        linear_dispatch: []const u8,
        gqa_kernel_path: []const u8,
        kv8: bool,
    ) !*Profiler {
        return initWithOpts(gpa, io, driver, path, draft_kind, weight_path, linear_code, linear_dispatch, gqa_kernel_path, kv8, .{});
    }

    pub fn initWithOpts(
        gpa: std.mem.Allocator,
        io: std.Io,
        driver: *const cuda.Driver,
        path: []const u8,
        draft_kind: []const u8,
        weight_path: []const u8,
        linear_code: []const u8,
        linear_dispatch: []const u8,
        gqa_kernel_path: []const u8,
        kv8: bool,
        opts: InitOpts,
    ) !*Profiler {
        const p = try gpa.create(Profiler);
        errdefer gpa.destroy(p);
        const owned_path = try gpa.dupe(u8, path);
        errdefer gpa.free(owned_path);
        const owned_run_id = if (std.c.getenv("TF_DFLY2_STAGE_PROF_RUN_ID")) |raw| blk: {
            const s = std.mem.span(raw);
            break :blk if (s.len > 0) try gpa.dupe(u8, s) else try std.fmt.allocPrint(gpa, "run-{d}", .{pipe_time.wallMs()});
        } else try std.fmt.allocPrint(gpa, "run-{d}", .{pipe_time.wallMs()});
        errdefer gpa.free(owned_run_id);
        const pool = try EventPairPool.init(gpa, driver, configuredMaxPairs());
        p.* = .{
            .gpa = gpa,
            .io = io,
            .driver = driver,
            .path = owned_path,
            .run_id = owned_run_id,
            .draft_kind = draft_kind,
            .weight_path = weight_path,
            .linear_code = linear_code,
            .linear_dispatch = linear_dispatch,
            .gqa_kernel_path = gqa_kernel_path,
            .kv8 = kv8,
            .verify_graph_opt_in = opts.verify_graph_opt_in,
            .head_prof_on = opts.head_prof_on,
            .pool = pool,
        };
        p.writeHeader();
        return p;
    }

    pub fn deinit(p: *Profiler) void {
        for (p.pending_head_events.items) |ev| p.pool.releaseRef(ev.pair_idx);
        p.pending_head_events.deinit(p.gpa);
        var it = p.streams.iterator();
        while (it.next()) |entry| {
            p.flushAndReleaseStreamLog(entry.value_ptr);
            entry.value_ptr.deinit(p.gpa);
        }
        p.streams.deinit(p.gpa);
        p.pool.deinit(p.gpa);
        p.gpa.free(p.run_id);
        p.gpa.free(p.path);
        p.gpa.destroy(p);
    }

    pub fn commitObserver(p: *Profiler) be.CommitObserver {
        return .{ .ptr = p, .on_commit = onCommitFn };
    }

    fn onCommitFn(ptr: *anyopaque, ev: be.CommitEvent) void {
        const p: *Profiler = @ptrCast(@alignCast(ptr));
        p.onCommit(ev);
    }

    pub fn setCurrentStreams(p: *Profiler, ss: []const *lanes.Stream) void {
        const n = @min(ss.len, max_batch_streams);
        for (ss[0..n], 0..) |s, i| p.current_streams[i] = s;
        p.current_count = n;
    }

    pub fn clearCurrentStreams(p: *Profiler) void {
        p.current_count = 0;
    }

    pub fn currentSlice(p: *const Profiler) []const *lanes.Stream {
        return p.current_streams[0..p.current_count];
    }

    pub fn onOpen(p: *Profiler, s: *lanes.Stream) void {
        const gop = p.streams.getOrPut(p.gpa, s) catch return;
        if (gop.found_existing) {
            p.flushAndReleaseStreamLog(gop.value_ptr);
            gop.value_ptr.deinit(p.gpa);
        }
        const id_copy = p.gpa.dupe(u8, s.id) catch return;
        gop.value_ptr.* = .{
            .request_id = id_copy,
            .request_id_hash = cap.streamIdHash(id_copy),
        };
    }

    /// Called ONLY after TensorFold has naturally drained the stream (`joinRollback` + `completion.drain`).
    pub fn onRelease(p: *Profiler, s: *lanes.Stream) void {
        if (p.streams.fetchRemove(s)) |kv| {
            var sl = kv.value;
            p.flushAndReleaseStreamLog(&sl);
            sl.deinit(p.gpa);
        }
    }

    fn getOrCreateStreamLog(p: *Profiler, s: *lanes.Stream) ?*StreamLog {
        if (p.streams.getPtr(s)) |sl| return sl;
        p.onOpen(s);
        return p.streams.getPtr(s);
    }

    fn ensureWindow(p: *Profiler, s: *lanes.Stream, force_new_if_committed: bool) ?*WindowRec {
        const sl = p.getOrCreateStreamLog(s) orelse return null;
        if (sl.active_window) |idx| {
            const w = &sl.windows.items[idx];
            if (!force_new_if_committed or !w.commit_seen) return w;
            if (w.end_ns == 0) w.end_ns = pipe_time.nowNs();
            sl.last_window_end_ns = w.end_ns;
            sl.active_window = null;
        }
        const now = pipe_time.nowNs();
        const has_prev = sl.last_window_end_ns > 0;
        const gap = if (has_prev and now >= sl.last_window_end_ns) now - sl.last_window_end_ns else 0;
        const idx = sl.windows.items.len;
        sl.windows.append(p.gpa, .{
            .window_index = sl.next_window_index,
            .start_ns = now,
            .end_ns = now,
            .loop_gap_ns = gap,
            .has_prev_window = has_prev,
        }) catch return null;
        sl.next_window_index += 1;
        sl.active_window = idx;
        return &sl.windows.items[idx];
    }

    pub fn beginVerifyWindow(p: *Profiler, s: *lanes.Stream, rows: usize, batch_streams: usize, batch_rows: usize) void {
        const w = p.ensureWindow(s, true) orelse return;
        w.verify_rows = @intCast(rows);
        w.verify_batch_streams = @intCast(batch_streams);
        w.verify_batch_rows = @intCast(batch_rows);
    }

    pub fn noteVerifyExec(p: *Profiler, ss: []const *lanes.Stream, exec: VerifyExec, best_queued: bool) void {
        for (ss) |s| {
            const w = p.ensureWindow(s, false) orelse continue;
            w.verify_exec = exec;
            if (best_queued) w.graph_tail_best_queued = true;
            w.end_ns = pipe_time.nowNs();
        }
    }

    pub fn onCommit(p: *Profiler, ev: be.CommitEvent) void {
        const w = p.ensureWindow(ev.stream, true) orelse return;
        w.commit_seen = true;
        w.commit_kind = ev.kind;
        w.turn_id = ev.turn_id;
        w.participants = ev.participants;
        w.start_index = ev.start_index;
        w.emitted = ev.emitted;
        if (ev.verify_rows > 0) w.verify_rows = ev.verify_rows;
        w.offered = ev.offered;
        w.accepted_raw = ev.accepted_raw;
        w.truncated = ev.truncated;
        w.keep_expected = ev.keep_expected;
        const now = pipe_time.nowNs();
        w.end_ns = now;
        if (p.streams.getPtr(ev.stream)) |sl| sl.last_window_end_ns = now;
    }

    pub fn noteKeepCalled(p: *Profiler, s: *lanes.Stream) void {
        const w = p.ensureWindow(s, false) orelse return;
        w.keep_called = true;
        const now = pipe_time.nowNs();
        w.end_ns = now;
        if (p.streams.getPtr(s)) |sl| sl.last_window_end_ns = now;
    }

    pub fn noteRollbackKind(p: *Profiler, ss: []const *lanes.Stream, kind: RollbackKind) void {
        for (ss) |s| {
            const w = p.ensureWindow(s, false) orelse continue;
            // Never overwrite an actual gpu_replay with a subsequent idempotent no-op.
            if (w.rollback_kind != .gpu_replay) w.rollback_kind = kind;
            const now = pipe_time.nowNs();
            w.end_ns = now;
            if (p.streams.getPtr(s)) |sl| sl.last_window_end_ns = now;
        }
    }

    pub fn noteMaskEmbedInit(p: *Profiler, ss: []const *lanes.Stream) void {
        for (ss) |s| {
            const w = p.ensureWindow(s, false) orelse continue;
            w.mask_embed_init_ran = true;
        }
    }

    pub fn noteCopyBytes(p: *Profiler, ss: []const *lanes.Stream, is_d2h: bool, bytes: u64) void {
        for (ss) |s| {
            const w = p.ensureWindow(s, false) orelse continue;
            if (is_d2h) w.copy_d2h_bytes += bytes else w.copy_h2d_bytes += bytes;
        }
    }

    pub fn touchWindowEnd(p: *Profiler, ss: []const *lanes.Stream) void {
        const now = pipe_time.nowNs();
        for (ss) |s| {
            if (p.streams.getPtr(s)) |sl| {
                if (sl.active_window) |idx| sl.windows.items[idx].end_ns = now;
                sl.last_window_end_ns = now;
            }
        }
    }

    /// Begin a GPU-timed stage on `stream` with capture safety (`cuStreamIsCapturing`).
    pub fn beginGpu(p: *Profiler, stage: StageId, stream: cuda.Stream, stream_kind: StreamKind) GpuSpan {
        const t0 = pipe_time.nowNs();
        const nested = (p.active_gpu_depth > 0) or (stream_kind == .side_rollback);
        var span: GpuSpan = .{
            .stage = stage,
            .stream = stream,
            .stream_kind = stream_kind,
            .overlap_nested = nested,
            .start_ns = t0,
        };
        const api = &p.driver.api;
        var cap_status: cuda.abi.CaptureStatus = .none;
        const qrc = api.cuStreamIsCapturing(stream.handle, &cap_status);
        if (qrc != cuda.abi.success) {
            span.status = .event_error;
            span.cuda_err = qrc;
            return span;
        }
        if (cap_status != .none) {
            span.status = .skipped_capture;
            return span;
        }
        const pair_idx = p.pool.acquire() orelse {
            span.status = .pool_exhausted;
            return span;
        };
        const rrc = api.cuEventRecord(p.pool.pairs[pair_idx].start, stream.handle);
        if (rrc != cuda.abi.success) {
            p.pool.releaseRef(pair_idx);
            span.status = .event_error;
            span.cuda_err = rrc;
            return span;
        }
        span.pair_idx = pair_idx;
        span.status = .incomplete;
        p.active_gpu_depth += 1;
        span.active_depth_pushed = true;
        return span;
    }

    /// End a GPU-timed stage and attach its single preallocated event pair to `ss` (refcounted for shared batches).
    pub fn endGpu(p: *Profiler, span: *GpuSpan, ss: []const *lanes.Stream) void {
        const t1 = pipe_time.nowNs();
        const host_ns = t1 -| span.start_ns;
        if (span.active_depth_pushed) {
            p.active_gpu_depth -|= 1;
            span.active_depth_pushed = false;
        }
        var final_status = span.status;
        var final_err = span.cuda_err;
        var pair_opt = span.pair_idx;
        span.pair_idx = null;

        if (pair_opt) |idx| {
            const api = &p.driver.api;
            var cap_status: cuda.abi.CaptureStatus = .none;
            const qrc = api.cuStreamIsCapturing(span.stream.handle, &cap_status);
            if (qrc != cuda.abi.success) {
                p.pool.releaseRef(idx);
                pair_opt = null;
                final_status = .event_error;
                final_err = qrc;
            } else if (cap_status != .none) {
                p.pool.releaseRef(idx);
                pair_opt = null;
                final_status = .skipped_capture;
            } else {
                const rrc = api.cuEventRecord(p.pool.pairs[idx].end, span.stream.handle);
                if (rrc != cuda.abi.success) {
                    p.pool.releaseRef(idx);
                    pair_opt = null;
                    final_status = .event_error;
                    final_err = rrc;
                } else {
                    final_status = .ok; // provisional until deferred cuEventElapsedTime readback
                }
            }
        }

        if (ss.len == 0) {
            if (pair_opt) |idx| p.pool.releaseRef(idx);
            return;
        }

        var attached: usize = 0;
        const shared = ss.len > 1;
        const batch_sz: u32 = @intCast(ss.len);
        for (ss) |s| {
            const w = p.ensureWindow(s, false) orelse continue;
            const st = &w.stages[@backingInt(span.stage)];
            const already = st.invocations > 0;
            st.invocations += 1;
            st.host_ns += host_ns;
            if (already or span.overlap_nested) st.overlap_nested = true;
            if (shared) st.shared_batch = true;
            if (batch_sz > st.shared_batch_size) st.shared_batch_size = batch_sz;
            if (st.stream_kind == .none or span.stream_kind == .side_rollback) st.stream_kind = span.stream_kind;
            if (!already) {
                st.status = final_status;
                st.cuda_err = final_err;
                if (pair_opt) |idx| {
                    if (attached > 0) p.pool.retain(idx);
                    st.pair_idx = idx;
                    attached += 1;
                }
            }
            w.end_ns = t1;
            if (p.streams.getPtr(s)) |sl| sl.last_window_end_ns = t1;
        }
        if (pair_opt) |idx| {
            if (attached == 0) p.pool.releaseRef(idx);
        }
    }

    /// Begin an opt-in `draft_heads` sub-stage GPU span (does NOT perturb `active_gpu_depth`).
    pub fn beginHeadSubGpu(p: *Profiler, sub: HeadSubStage, stream: cuda.Stream) HeadSubSpan {
        const t0 = pipe_time.nowNs();
        var span: HeadSubSpan = .{
            .sub = sub,
            .stream = stream,
            .start_ns = t0,
        };
        if (!p.head_prof_on) return span;
        const api = &p.driver.api;
        var cap_status: cuda.abi.CaptureStatus = .none;
        const qrc = api.cuStreamIsCapturing(stream.handle, &cap_status);
        if (qrc != cuda.abi.success) {
            span.status = .event_error;
            span.cuda_err = qrc;
            return span;
        }
        if (cap_status != .none) {
            span.status = .skipped_capture;
            return span;
        }
        const pair_idx = p.pool.acquire() orelse {
            span.status = .pool_exhausted;
            return span;
        };
        const rrc = api.cuEventRecord(p.pool.pairs[pair_idx].start, stream.handle);
        if (rrc != cuda.abi.success) {
            p.pool.releaseRef(pair_idx);
            span.status = .event_error;
            span.cuda_err = rrc;
            return span;
        }
        span.pair_idx = pair_idx;
        span.status = .incomplete;
        return span;
    }

    /// End an opt-in `draft_heads` sub-stage GPU span; records host time immediately and queues
    /// the event pair for immediate non-sync readback after `draftBatch`'s natural `st.synchronize()`.
    pub fn endHeadSubGpu(p: *Profiler, span: *HeadSubSpan, ss: []const *lanes.Stream) void {
        if (!p.head_prof_on) return;
        const t1 = pipe_time.nowNs();
        const host_ns = t1 -| span.start_ns;
        var final_status = span.status;
        var final_err = span.cuda_err;
        var pair_opt = span.pair_idx;
        span.pair_idx = null;

        if (pair_opt) |idx| {
            const api = &p.driver.api;
            var cap_status: cuda.abi.CaptureStatus = .none;
            const qrc = api.cuStreamIsCapturing(span.stream.handle, &cap_status);
            if (qrc != cuda.abi.success) {
                p.pool.releaseRef(idx);
                pair_opt = null;
                final_status = .event_error;
                final_err = qrc;
            } else if (cap_status != .none) {
                p.pool.releaseRef(idx);
                pair_opt = null;
                final_status = .skipped_capture;
            } else {
                const rrc = api.cuEventRecord(p.pool.pairs[idx].end, span.stream.handle);
                if (rrc != cuda.abi.success) {
                    p.pool.releaseRef(idx);
                    pair_opt = null;
                    final_status = .event_error;
                    final_err = rrc;
                } else {
                    final_status = .ok;
                }
            }
        }

        const si = @intFromEnum(span.sub);
        if (pair_opt) |idx| {
            if (ss.len > 0) {
                p.pending_head_events.append(p.gpa, .{ .sub = span.sub, .pair_idx = idx }) catch {
                    p.pool.releaseRef(idx);
                    pair_opt = null;
                    final_status = .pool_exhausted;
                };
            } else {
                p.pool.releaseRef(idx);
                pair_opt = null;
            }
        }

        for (ss) |s| {
            const w = p.ensureWindow(s, false) orelse continue;
            const acc = &w.head_sub[si];
            acc.calls += 1;
            acc.host_ns_sum += host_ns;
            if (pair_opt == null) {
                switch (final_status) {
                    .skipped_capture => acc.skipped_capture += 1,
                    .pool_exhausted => acc.pool_exhausted += 1,
                    .unavailable_not_ready => acc.unavailable_not_ready += 1,
                    .event_error => {
                        acc.event_errors += 1;
                        acc.last_cuda_err = final_err;
                    },
                    else => {},
                }
            }
        }
    }

    /// Resolve and immediately return all pending `draft_heads` sub-stage event pairs to the pool
    /// right after `draftBatch`'s existing natural `st.synchronize()`. Never calls `cuEventSynchronize`.
    pub fn resolvePendingHeadSubStages(p: *Profiler, ss: []const *lanes.Stream) void {
        if (p.pending_head_events.items.len == 0) return;
        for (p.pending_head_events.items) |ev| {
            p.pool.resolveNoSync(ev.pair_idx);
            const pr = p.pool.pairs[ev.pair_idx];
            const si = @intFromEnum(ev.sub);
            for (ss) |s| {
                const w = p.ensureWindow(s, false) orelse continue;
                const acc = &w.head_sub[si];
                switch (pr.status) {
                    .ok => {
                        if (pr.gpu_ms) |ms| {
                            acc.gpu_ok_calls += 1;
                            acc.gpu_ms_sum += ms;
                        }
                    },
                    .unavailable_not_ready => acc.unavailable_not_ready += 1,
                    .skipped_capture => acc.skipped_capture += 1,
                    .pool_exhausted => acc.pool_exhausted += 1,
                    .event_error => {
                        acc.event_errors += 1;
                        acc.last_cuda_err = pr.cuda_err;
                    },
                    else => {},
                }
            }
            p.pool.releaseRef(ev.pair_idx);
        }
        p.pending_head_events.clearRetainingCapacity();
    }

    /// Record a host-only monotonic timing span (e.g., `host_sync` or synchronous `copies_d2h`).
    pub fn recordHostOnly(p: *Profiler, stage: StageId, ss: []const *lanes.Stream, host_ns: u64, nested: bool) void {
        const now = pipe_time.nowNs();
        const shared = ss.len > 1;
        const batch_sz: u32 = @intCast(ss.len);
        for (ss) |s| {
            const w = p.ensureWindow(s, false) orelse continue;
            const st = &w.stages[@backingInt(stage)];
            const already = st.invocations > 0;
            st.invocations += 1;
            st.host_ns += host_ns;
            st.stream_kind = .host;
            if (st.status == .skipped_not_run) st.status = .host_only;
            if (nested or p.active_gpu_depth > 0 or already) st.overlap_nested = true;
            if (shared) st.shared_batch = true;
            if (batch_sz > st.shared_batch_size) st.shared_batch_size = batch_sz;
            w.end_ns = now;
            if (p.streams.getPtr(s)) |sl| sl.last_window_end_ns = now;
        }
    }

    fn flushAndReleaseStreamLog(p: *Profiler, sl: *StreamLog) void {
        var total_emitted: u64 = 0;
        var total_offered: u64 = 0;
        var total_accepted_raw: u64 = 0;
        var total_wall_ns: u64 = 0;
        var total_gap_ns: u64 = 0;
        var stage_gpu_sum: [num_stages]f64 = @splat(0.0);
        var stage_gpu_ok: [num_stages]u64 = @splat(0);
        var stage_host_sum: [num_stages]u64 = @splat(0);
        var head_sub_sum: [num_head_sub_stages]HeadSubAccum = @splat(.{});

        for (sl.windows.items) |*w| {
            for (&w.stages, 0..) |*st, si| {
                if (st.pair_idx) |idx| {
                    p.pool.resolveNoSync(idx);
                    const pr = p.pool.pairs[idx];
                    st.status = pr.status;
                    st.gpu_ms = pr.gpu_ms;
                    st.cuda_err = pr.cuda_err;
                    p.pool.releaseRef(idx);
                    st.pair_idx = null;
                }
                if (st.status == .ok) {
                    if (st.gpu_ms) |ms| {
                        stage_gpu_sum[si] += ms;
                        stage_gpu_ok[si] += 1;
                    }
                }
                stage_host_sum[si] += st.host_ns;
            }
            if (p.head_prof_on) {
                for (w.head_sub, 0..) |hs, hi| {
                    head_sub_sum[hi].calls += hs.calls;
                    head_sub_sum[hi].gpu_ok_calls += hs.gpu_ok_calls;
                    head_sub_sum[hi].gpu_ms_sum += hs.gpu_ms_sum;
                    head_sub_sum[hi].host_ns_sum += hs.host_ns_sum;
                    head_sub_sum[hi].skipped_capture += hs.skipped_capture;
                    head_sub_sum[hi].pool_exhausted += hs.pool_exhausted;
                    head_sub_sum[hi].unavailable_not_ready += hs.unavailable_not_ready;
                    head_sub_sum[hi].event_errors += hs.event_errors;
                    if (hs.last_cuda_err != 0) head_sub_sum[hi].last_cuda_err = hs.last_cuda_err;
                }
            }
            total_emitted += w.emitted;
            total_offered += w.offered;
            total_accepted_raw += w.accepted_raw;
            total_wall_ns += w.end_ns -| w.start_ns;
            total_gap_ns += w.loop_gap_ns;
            p.writeWindowLine(sl, w);
        }
        p.writeSummaryLine(sl, total_emitted, total_offered, total_accepted_raw, total_wall_ns, total_gap_ns, &stage_gpu_sum, &stage_gpu_ok, &stage_host_sum, &head_sub_sum);
    }

    fn appendLine(p: *Profiler, line: []const u8) void {
        var f = std.Io.Dir.cwd().createFile(p.io, p.path, .{ .truncate = false }) catch {
            p.io_errors += 1;
            return;
        };
        defer f.close(p.io);
        const end = f.length(p.io) catch {
            p.io_errors += 1;
            return;
        };
        f.writePositionalAll(p.io, line, end) catch {
            p.io_errors += 1;
            return;
        };
    }

    fn writeHeader(p: *Profiler) void {
        if (p.header_written) return;
        p.header_written = true;
        var buf: [1024]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        w.print("{{\"record_type\":\"run_header\",\"schema\":\"{s}\",\"run_id\":", .{schema_version}) catch return;
        writeJsonEscaped(&w, p.run_id) catch return;
        w.print(
            ",\"draft_kind\":\"{s}\",\"weight_path\":\"{s}\",\"linear_code\":\"{s}\",\"linear_dispatch\":\"{s}\",\"gqa_kernel_path\":\"{s}\",\"kv8\":{s},\"verify_graph_opt_in\":{s},\"head_prof_on\":{s},\"pool_pairs\":{d},\"keep_full_lone\":false,\"deferred_readback\":true,\"wall_ms\":{d}}}\n",
            .{
                p.draft_kind,
                p.weight_path,
                p.linear_code,
                p.linear_dispatch,
                p.gqa_kernel_path,
                if (p.kv8) "true" else "false",
                if (p.verify_graph_opt_in) "true" else "false",
                if (p.head_prof_on) "true" else "false",
                p.pool.pairs.len,
                pipe_time.wallMs(),
            },
        ) catch return;
        p.appendLine(w.buffered());
    }

    fn writeWindowLine(p: *Profiler, sl: *const StreamLog, rec: *const WindowRec) void {
        var buf: [8192]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        const ck_str: []const u8 = if (rec.commit_kind) |k| @tagName(k) else "uncommitted";
        const wall_ns = rec.end_ns -| rec.start_ns;
        w.print("{{\"record_type\":\"window\",\"schema\":\"{s}\",\"run_id\":", .{schema_version}) catch return;
        writeJsonEscaped(&w, p.run_id) catch return;
        w.print(",\"request_id\":", .{}) catch return;
        writeJsonEscaped(&w, sl.request_id) catch return;
        w.print(
            ",\"request_id_hash\":{d},\"window_index\":{d},\"turn_id\":{d},\"commit_kind\":\"{s}\",\"participants\":{d},\"start_index\":{d},\"emitted\":{d},\"verify_rows\":{d},\"offered\":{d},\"accepted_raw\":{d},\"truncated\":{s},\"keep_expected\":{s},\"keep_called\":{s},\"rollback_kind\":\"{s}\",\"verify_exec_mode\":\"{s}\",\"verify_exec_reason\":\"{s}\",\"verify_batch_streams\":{d},\"verify_batch_rows\":{d},\"graph_tail_best_queued\":{s},\"mask_embed_init_ran\":{s},\"copy_h2d_bytes\":{d},\"copy_d2h_bytes\":{d},\"window_host_wall_ns\":{d},\"loop_gap_ns\":{d},\"has_prev_window\":{s},\"stages\":{{",
            .{
                sl.request_id_hash,
                rec.window_index,
                rec.turn_id,
                ck_str,
                rec.participants,
                rec.start_index,
                rec.emitted,
                rec.verify_rows,
                rec.offered,
                rec.accepted_raw,
                if (rec.truncated) "true" else "false",
                if (rec.keep_expected) "true" else "false",
                if (rec.keep_called) "true" else "false",
                @tagName(rec.rollback_kind),
                @tagName(rec.verify_exec.mode),
                rec.verify_exec.reason,
                rec.verify_batch_streams,
                rec.verify_batch_rows,
                if (rec.graph_tail_best_queued) "true" else "false",
                if (rec.mask_embed_init_ran) "true" else "false",
                rec.copy_h2d_bytes,
                rec.copy_d2h_bytes,
                wall_ns,
                rec.loop_gap_ns,
                if (rec.has_prev_window) "true" else "false",
            },
        ) catch return;

        inline for (@typeInfo(StageId).@"enum".field_names, 0..) |stage_name, si| {
            if (si > 0) w.writeByte(',') catch return;
            const st = rec.stages[si];
            w.print("\"{s}\":{{\"status\":\"{s}\",\"gpu_ms\":", .{ stage_name, @tagName(st.status) }) catch return;
            if (st.gpu_ms) |ms| {
                w.print("{d:.6}", .{ms}) catch return;
            } else {
                w.writeAll("null") catch return;
            }
            w.print(
                ",\"host_ns\":{d},\"stream_kind\":\"{s}\",\"overlap_nested\":{s},\"shared_batch\":{s},\"shared_batch_size\":{d},\"invocations\":{d},\"cuda_err\":{d}}}",
                .{
                    st.host_ns,
                    @tagName(st.stream_kind),
                    if (st.overlap_nested) "true" else "false",
                    if (st.shared_batch) "true" else "false",
                    st.shared_batch_size,
                    st.invocations,
                    st.cuda_err,
                },
            ) catch return;
        }
        if (p.head_prof_on) {
            w.writeAll("},\"head_breakdown\":{") catch return;
            writeHeadBreakdown(&w, &rec.head_sub) catch return;
        }
        w.writeAll("}}\n") catch return;
        p.appendLine(w.buffered());
    }

    fn writeHeadBreakdown(w: *std.Io.Writer, subs: *const [num_head_sub_stages]HeadSubAccum) !void {
        inline for (@typeInfo(HeadSubStage).@"enum".field_names, 0..) |sub_name, hi| {
            if (hi > 0) try w.writeByte(',');
            const hs = subs[hi];
            try w.print(
                "\"{s}\":{{\"calls\":{d},\"gpu_ok_calls\":{d},\"gpu_ms_sum\":{d:.6},\"host_ns_sum\":{d},\"skipped_capture\":{d},\"pool_exhausted\":{d},\"unavailable_not_ready\":{d},\"event_errors\":{d},\"last_cuda_err\":{d}}}",
                .{
                    sub_name,
                    hs.calls,
                    hs.gpu_ok_calls,
                    hs.gpu_ms_sum,
                    hs.host_ns_sum,
                    hs.skipped_capture,
                    hs.pool_exhausted,
                    hs.unavailable_not_ready,
                    hs.event_errors,
                    hs.last_cuda_err,
                },
            );
        }
    }

    fn writeSummaryLine(
        p: *Profiler,
        sl: *const StreamLog,
        total_emitted: u64,
        total_offered: u64,
        total_accepted_raw: u64,
        total_wall_ns: u64,
        total_gap_ns: u64,
        stage_gpu_sum: *const [num_stages]f64,
        stage_gpu_ok: *const [num_stages]u64,
        stage_host_sum: *const [num_stages]u64,
        head_sub_sum: *const [num_head_sub_stages]HeadSubAccum,
    ) void {
        var buf: [6144]u8 = undefined;
        var w = std.Io.Writer.fixed(&buf);
        w.print("{{\"record_type\":\"stream_summary\",\"schema\":\"{s}\",\"run_id\":", .{schema_version}) catch return;
        writeJsonEscaped(&w, p.run_id) catch return;
        w.print(",\"request_id\":", .{}) catch return;
        writeJsonEscaped(&w, sl.request_id) catch return;
        w.print(
            ",\"request_id_hash\":{d},\"windows\":{d},\"total_emitted\":{d},\"total_offered\":{d},\"total_accepted_raw\":{d},\"total_window_wall_ns\":{d},\"total_loop_gap_ns\":{d},\"pool_peak_in_use\":{d},\"pool_exhausted_count\":{d},\"stage_totals\":{{",
            .{
                sl.request_id_hash,
                sl.windows.items.len,
                total_emitted,
                total_offered,
                total_accepted_raw,
                total_wall_ns,
                total_gap_ns,
                p.pool.peak_in_use,
                p.pool.exhausted_count,
            },
        ) catch return;
        inline for (@typeInfo(StageId).@"enum".field_names, 0..) |stage_name, si| {
            if (si > 0) w.writeByte(',') catch return;
            w.print(
                "\"{s}\":{{\"gpu_ms_sum\":{d:.6},\"gpu_ok_windows\":{d},\"host_ns_sum\":{d}}}",
                .{ stage_name, stage_gpu_sum[si], stage_gpu_ok[si], stage_host_sum[si] },
            ) catch return;
        }
        if (p.head_prof_on) {
            w.writeAll("},\"head_breakdown_totals\":{") catch return;
            writeHeadBreakdown(&w, head_sub_sum) catch return;
        }
        w.writeAll("}}\n") catch return;
        p.appendLine(w.buffered());
    }
};

fn writeJsonEscaped(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |ch| switch (ch) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        else => if (ch < 0x20) try w.print("\\u{x:0>4}", .{ch}) else try w.writeByte(ch),
    };
    try w.writeByte('"');
}
