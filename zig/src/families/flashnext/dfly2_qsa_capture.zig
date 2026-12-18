//! Per-stream zero-KV DFly2-QSA state, target QSA index/hidden capture hooks, acceptance stats,
//! and opt-in aligned committed-prefix full target logit capture for exact KL=0.0 parity tests.
const std = @import("std");
const cuda = @import("cuda");
const cfg_mod = @import("dfly2_qsa_config.zig");

pub const num_layers: usize = 5;
pub const hidden_size: usize = 2048;
pub const block_size: usize = 8;
pub const num_proposals: usize = block_size - 1;
pub const max_selected: usize = cfg_mod.max_selected; // 2051
pub const max_extra_high_ids: usize = 64;
/// Key Qwen4 special tokens (`<|endoftext|>`, `<|im_end|>`, `<tool_call>`, `</tool_call>`,
/// `<tool_response>`, `</tool_response>`, `<think>`, `</think>`) sitting above the 98,304 L2 screen cutoff.
pub const qwen4_special_high_ids = [_]u32{ 248044, 248046, 248058, 248059, 248066, 248067, 248068, 248069 };

/// Persistent per-stream DFly2-QSA device memory: 1 final hidden row + 5 x 2051 int32 QSA indices + 5 counts.
/// ZERO persistent drafter KV cache (45,116 B aligned to 48 KiB vs 40 MiB DFlash2 ring).
pub const slot_hidden_bytes: usize = hidden_size * 2; // 4,096 B (bf16)
pub const slot_indices_bytes: usize = num_layers * max_selected * 4; // 41,020 B (int32)
pub const slot_counts_bytes: usize = num_layers * 4; // 20 B (int32)
pub const slot_bytes: usize = std.mem.alignForward(usize, slot_hidden_bytes, 256) +
    std.mem.alignForward(usize, slot_indices_bytes, 256) +
    std.mem.alignForward(usize, slot_counts_bytes, 256);

/// Per-stream zero-KV DFly2-QSA state anchored strictly on the last committed target row.
pub const Slot = struct {
    buf: cuda.DeviceBuffer,
    /// Position of the committed anchor source row (`committed_len - 1`); null when invalidated (e.g. prefix restore).
    source_pos: ?usize = null,
    /// True once both `prev_hidden` and all 5 upper QSA index lists hold committed state for `source_pos`.
    valid: bool = false,
    /// Per-stream acceptance/clip counters exposed for harness verification.
    stats: AcceptStats = .{},
    /// Saturation-aware online EMA of committed tokens/round (`tau_ema`) for regime-gated adaptive clipping.
    tau_ema: f32 = 3.2,
    ema_rounds: u32 = 0,
    /// Per-stream unique high-ID tokens (`>= screen_rows`, seeded with Qwen4 special tokens) for exact
    /// W4A16 rescoring in `df2q_int4_screen_final` while keeping the 2-bit screen 100% L2-resident.
    extra_high_ids: [max_extra_high_ids]u32 = @splat(0),
    extra_high_n: u32 = 0,

    pub fn init(driver: *const cuda.Driver) !Slot {
        var s: Slot = .{ .buf = try cuda.DeviceBuffer.alloc(driver, slot_bytes) };
        s.resetHighIds();
        return s;
    }

    pub fn deinit(s: *Slot) void {
        s.buf.free();
        s.valid = false;
        s.source_pos = null;
        s.tau_ema = 3.2;
        s.ema_rounds = 0;
        s.extra_high_n = 0;
    }

    /// Invalidate on stream reset or prefix-cache restore; forces a clean 1-row target step before drafting resumes.
    pub fn invalidate(s: *Slot) void {
        s.valid = false;
        s.source_pos = null;
        s.tau_ema = 3.2;
        s.ema_rounds = 0;
        s.resetHighIds();
    }

    pub fn resetHighIds(s: *Slot) void {
        @memset(&s.extra_high_ids, 0);
        s.extra_high_n = 0;
        for (qwen4_special_high_ids) |tok| {
            s.extra_high_ids[s.extra_high_n] = tok;
            s.extra_high_n += 1;
        }
    }

    /// Record unique tokens with `screen_rows <= id < vocab` seen in this stream's prompt or outputs
    /// (up to `max_extra_high_ids`) so `df2q_int4_screen_final` rescores them exactly without L2 eviction.
    pub fn recordHighIds(s: *Slot, ids: []const u32, screen_rows: usize, vocab: usize) void {
        if (screen_rows >= vocab) return;
        const lo: u32 = @intCast(screen_rows);
        const hi: u32 = @intCast(vocab);
        for (ids) |id| {
            if (id < lo or id >= hi) continue;
            if (s.extra_high_n >= max_extra_high_ids) return;
            var dup = false;
            for (s.extra_high_ids[0..s.extra_high_n]) |ex| {
                if (ex == id) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                s.extra_high_ids[s.extra_high_n] = id;
                s.extra_high_n += 1;
            }
        }
    }

    /// Update per-slot online `tau_ema` from a verified round (`offered` drafts, `kept = 1 + accepted` committed rows).
    /// Applies saturation nudge (+1 up to 8) when every proposed draft was accepted under a clipped window so
    /// recovering high-tau spans immediately escape tight clipping without feedback starvation.
    pub fn observeTau(s: *Slot, offered: usize, kept: usize) void {
        if (offered == 0 and kept <= 1) return;
        const base_obs: f32 = @floatFromInt(kept);
        const obs: f32 = if (kept >= offered + 1 and offered < num_proposals)
            @min(@as(f32, 8.0), base_obs + 1.0)
        else
            base_obs;
        const alpha: f32 = if (s.ema_rounds < 4) 0.30 else 0.25;
        s.tau_ema = s.tau_ema * (1.0 - alpha) + obs * alpha;
        s.ema_rounds +|= 1;
    }

    pub fn hiddenPtr(s: *const Slot) u64 {
        return s.buf.ptr;
    }

    pub fn indicesPtr(s: *const Slot) u64 {
        return s.buf.ptr + @as(u64, std.mem.alignForward(usize, slot_hidden_bytes, 256));
    }

    pub fn layerIndicesPtr(s: *const Slot, li: usize) u64 {
        std.debug.assert(li < num_layers);
        return s.indicesPtr() + @as(u64, li * max_selected * 4);
    }

    pub fn countsPtr(s: *const Slot) u64 {
        return s.indicesPtr() + @as(u64, std.mem.alignForward(usize, slot_indices_bytes, 256));
    }
};

/// Hook attached to `batch.Hooks.dfly2` during target prefill (final chunk) or verify passes.
/// Strictly read-only with respect to target KV caches; captures ONLY selected QSA indices for `ai = 5..9`
/// and post-final-mixer `s.mixed` hidden rows (`h_{a-1}`).
pub const CaptureHook = struct {
    /// Legacy host-pos device kernel `df2q_capture_qsa_indices` (used when `graph_opt_in == false` or prefill/shared).
    capture_fn: cuda.Function,
    /// CUDA-graph-safe device-pos kernel `df2q_capture_qsa_indices_devpos` (reads `*pos_dev` staged outside graph).
    capture_devpos_fn: ?cuda.Function = null,
    /// CUDA-graph-safe shared-lanes kernel `df2q_capture_qsa_indices_lanes` (reads device-staged `li`).
    capture_lanes_fn: ?cuda.Function = null,
    /// Destination `[5][row_cap][2051]` int32 for upper-five QSA layers `23/27/31/35/39` (`ai = 5..9`).
    topk_out: u64,
    /// Destination `[5][row_cap]` int32 valid index counts.
    counts_out: u64,
    /// Destination `[row_cap][2048]` bf16 for post-final-mixer `s.mixed`.
    hidden_out: u64,
    /// Maximum rows storable in `topk_out` / `hidden_out`.
    row_cap: usize,
    /// True on final prefill chunk: capture ONLY the last prompt row (index `n - 1`) into slot row `0`.
    last_only: bool = false,
    /// True ONLY when `TF_DFLY2_VERIFY_GRAPH=1` is opted in on a single-stream verify window.
    graph_opt_in: bool = false,

    pub fn topkLayerPtr(h: CaptureHook, li: usize) u64 {
        std.debug.assert(li < num_layers);
        return h.topk_out + @as(u64, li * h.row_cap * max_selected * 4);
    }

    pub fn countsLayerPtr(h: CaptureHook, li: usize) u64 {
        std.debug.assert(li < num_layers);
        return h.counts_out + @as(u64, li * h.row_cap * 4);
    }

    /// Capture one QSA attention layer (`ai` in `0..10`) during `attnRows` (single stream or prompt chunk).
    /// No-op for layers `< 23` (`ai < 5`).
    /// When `graph_opt_in` is true, launches the device-position kernel `capture_devpos_fn` reading `pos_dev`
    /// (failing closed if `last_only`, `pos_dev == 0`, or `capture_devpos_fn == null`) so captured graphs never
    /// bake a stale host `pos0`. When `graph_opt_in` is false (default), preserves the exact legacy launch.
    pub fn onQsaRows(
        h: CaptureHook,
        stream: cuda.Stream,
        ai: usize,
        qids: u64,
        qnk: u64,
        qspr: u64,
        pos_dev: u64,
        pos0: usize,
        row_offset: usize,
        tile_rows: usize,
        total_pass_rows: usize,
    ) !void {
        if (ai < 5 or ai >= 10) return;
        const li = ai - 5;
        if (h.graph_opt_in) {
            if (h.last_only or pos_dev == 0 or h.capture_devpos_fn == null) {
                return error.DFly2QSAGraphCaptureUnsafe;
            }
            if (row_offset + tile_rows > h.row_cap) return error.DFly2QSACaptureOverflow;
            try launchCaptureDevPos(h, stream, li, qids, qnk, qspr, pos_dev, 0, tile_rows, row_offset);
            return;
        }
        if (h.last_only) {
            // Only capture the tile containing the final prompt row `total_pass_rows - 1`.
            const target_row = total_pass_rows - 1;
            if (target_row < row_offset or target_row >= row_offset + tile_rows) return;
            const local_r = target_row - row_offset;
            const end_pos = pos0 + target_row + 1;
            try launchCapture(h, stream, li, qids, qnk, qspr, local_r, 1, 0, end_pos);
            return;
        }
        if (row_offset + tile_rows > h.row_cap) return error.DFly2QSACaptureOverflow;
        try launchCapture(h, stream, li, qids, qnk, qspr, 0, tile_rows, row_offset, pos0 + row_offset + 1);
    }

    /// Capture one QSA attention layer (`ai` in `0..10`) during batched `batch_lanes.attn` (`c > 1` verify).
    pub fn onQsaLanes(
        h: CaptureHook,
        stream: cuda.Stream,
        ai: usize,
        qids: u64,
        qnk: u64,
        qspr: u64,
        lane_rows: []const usize,
        lane_pos0: []const usize,
    ) !void {
        if (ai < 5 or ai >= 10) return;
        const li = ai - 5;
        var row0: usize = 0;
        for (lane_rows, lane_pos0) |nr, p0| {
            if (row0 + nr > h.row_cap) return error.DFly2QSACaptureOverflow;
            try launchCapture(h, stream, li, qids, qnk, qspr, row0, nr, row0, p0 + 1);
            row0 += nr;
        }
    }

    /// CUDA-graph-safe single-launch shared-lanes capture reading device-staged `lanes_ints` (`li_dev`).
    pub fn onQsaLanesDev(
        h: CaptureHook,
        stream: cuda.Stream,
        ai: usize,
        qids: u64,
        qnk: u64,
        qspr: u64,
        li_dev: u64,
        nrows: usize,
        lanes_n: usize,
    ) !void {
        if (ai < 5 or ai >= 10) return;
        if (nrows == 0) return;
        if (nrows > h.row_cap) return error.DFly2QSACaptureOverflow;
        const lanes_fn = h.capture_lanes_fn orelse return error.DFly2QSAGraphCaptureUnsafe;
        const li = ai - 5;
        var args: cuda.Args = .{};
        args.add(qids);
        args.add(qnk);
        args.add(qspr);
        args.add(li_dev);
        args.add(h.topkLayerPtr(li));
        args.add(h.countsLayerPtr(li));
        args.add(@as(c_int, @intCast(nrows)));
        args.add(@as(c_int, @intCast(@import("cuda_prompt_wt.zig").index_idw)));
        args.add(@as(c_int, @intCast(max_selected)));
        args.add(@as(c_int, @intCast(lanes_n)));
        try cuda.launch.launch(
            lanes_fn,
            .{ .grid = .{ .x = @intCast(nrows) }, .block = .{ .x = 256 } },
            stream,
            &args,
        );
    }

    fn launchCapture(
        h: CaptureHook,
        stream: cuda.Stream,
        li: usize,
        qids: u64,
        qnk: u64,
        qspr: u64,
        src_row0: usize,
        nrows: usize,
        dst_row0: usize,
        first_end_pos: usize,
    ) !void {
        if (nrows == 0) return;
        var args: cuda.Args = .{};
        args.add(qids);
        args.add(qnk);
        args.add(qspr);
        args.add(h.topkLayerPtr(li));
        args.add(h.countsLayerPtr(li));
        args.add(@as(c_int, @intCast(src_row0)));
        args.add(@as(c_int, @intCast(nrows)));
        args.add(@as(c_int, @intCast(dst_row0)));
        args.add(@as(c_int, @intCast(first_end_pos)));
        args.add(@as(c_int, @intCast(@import("cuda_prompt_wt.zig").index_idw)));
        args.add(@as(c_int, @intCast(max_selected)));
        // 1 CTA per row, 256 threads copy/expand up to 2051 int32 indices with strict < end_pos clamp.
        try cuda.launch.launch(
            h.capture_fn,
            .{ .grid = .{ .x = @intCast(nrows) }, .block = .{ .x = 256 } },
            stream,
            &args,
        );
    }

    fn launchCaptureDevPos(
        h: CaptureHook,
        stream: cuda.Stream,
        li: usize,
        qids: u64,
        qnk: u64,
        qspr: u64,
        pos_dev: u64,
        src_row0: usize,
        nrows: usize,
        dst_row0: usize,
    ) !void {
        if (nrows == 0) return;
        const devpos_fn = h.capture_devpos_fn orelse return error.DFly2QSAGraphCaptureUnsafe;
        var args: cuda.Args = .{};
        args.add(qids);
        args.add(qnk);
        args.add(qspr);
        args.add(pos_dev);
        args.add(h.topkLayerPtr(li));
        args.add(h.countsLayerPtr(li));
        args.add(@as(c_int, @intCast(src_row0)));
        args.add(@as(c_int, @intCast(nrows)));
        args.add(@as(c_int, @intCast(dst_row0)));
        args.add(@as(c_int, @intCast(@import("cuda_prompt_wt.zig").index_idw)));
        args.add(@as(c_int, @intCast(max_selected)));
        try cuda.launch.launch(
            devpos_fn,
            .{ .grid = .{ .x = @intCast(nrows) }, .block = .{ .x = 256 } },
            stream,
            &args,
        );
    }
};

/// Realized acceptance & D0c clip telemetry for DFly2-QSA verification harnesses.
pub const AcceptStats = struct {
    rounds: u64 = 0,
    proposed: u64 = 0,
    accepted: u64 = 0,
    clipped_rounds: u64 = 0,
    /// Per-slot survival counts `slot_hits[k]` = rounds where at least `k + 1` draft tokens were accepted.
    slot_hits: [num_proposals]u64 = @splat(0),
    /// Per-slot proposed counts `slot_proposed[k]` = rounds where slot `k` was proposed.
    slot_proposed: [num_proposals]u64 = @splat(0),

    pub fn observe(st: *AcceptStats, proposed_k: usize, accepted_k: usize, clipped: bool) void {
        st.rounds += 1;
        const prop = @min(proposed_k, num_proposals);
        const acc = @min(accepted_k, prop);
        st.proposed += prop;
        st.accepted += acc;
        if (clipped) st.clipped_rounds += 1;
        for (0..prop) |k| st.slot_proposed[k] += 1;
        for (0..acc) |k| st.slot_hits[k] += 1;
    }

    /// Mean committed tokens per verification round (`1 + accepted / rounds`).
    pub fn tau(st: AcceptStats) f64 {
        if (st.rounds == 0) return 0.0;
        return 1.0 + @as(f64, @floatFromInt(st.accepted)) / @as(f64, @floatFromInt(st.rounds));
    }

    /// Empirical prefix survival rate `S_{k+1}` at 0-based proposal slot `k`.
    pub fn slotSurvival(st: AcceptStats, k: usize) f64 {
        if (k >= num_proposals or st.rounds == 0) return 0.0;
        return @as(f64, @floatFromInt(st.slot_hits[k])) / @as(f64, @floatFromInt(st.rounds));
    }
};

/// Return the per-stream index for the matching acceptance log record.
pub fn recordVerifiedRound(slot: *AcceptStats, total: *AcceptStats, proposed: usize, accepted: usize, clipped: bool) ?u64 {
    // A first-slot clip still verifies the anchor. An empty cache-priming pass has no draft batch.
    if (proposed == 0 and !clipped) return null;
    const index = slot.rounds;
    slot.observe(proposed, accepted, clipped);
    total.observe(proposed, accepted, clipped);
    return index;
}

/// Pure-CPU reference implementation of DFly2-QSA index sanitization & rejection commit semantics.
/// Mirrors `df2q_capture_qsa_indices` / `df2q_commit_qsa_indices` for host unit tests:
/// - Dense (`sparse == false`): emits `[0 .. end_pos)` (clamped to `max_selected`), padded with `-1`.
/// - Sparse (`sparse == true`): copies `[0 .. nk)` from `src_ids`, rejecting any `< 0` or `>= committed_len`.
pub fn sanitizeCommittedIndices(
    sparse: bool,
    src_ids: []const i32,
    nk: usize,
    committed_len: usize,
    out: *[max_selected]i32,
) usize {
    @memset(out, -1);
    if (committed_len == 0) return 0;
    const limit: i32 = @intCast(@min(committed_len, @as(usize, std.math.maxInt(i32))));
    if (!sparse) {
        const n = @min(committed_len, max_selected);
        for (0..n) |i| out[i] = @intCast(i);
        return n;
    }
    const take = @min(@min(nk, src_ids.len), max_selected);
    var count: usize = 0;
    for (src_ids[0..take]) |idx| {
        if (idx >= 0 and idx < limit) {
            out[count] = idx;
            count += 1;
        }
    }
    return count;
}

pub const D0cDecision = struct { count: usize, clipped: bool };

/// Pure-CPU D0c dynamic tail clipping decision over per-slot marginal match probabilities `probs[0..7]`.
/// When `threshold == null` (default OFF), always emits all `max_k` proposals (`7` for B8).
/// When enabled, stops before the first slot with `p < threshold` (non-finite probabilities stop immediately).
pub fn decideD0cProposals(probs: []const f32, max_k: usize, threshold: ?f32) D0cDecision {
    return decideD0cProposalsCum(probs, max_k, threshold, null);
}

/// Extended D0c clipping supporting flat `threshold`, positive `cum_clip` (`cum_j >= c`), and negative
/// expected-rate optimal stopping `cum_clip = -rc` (`cum_j >= rc * exp_prev / (1 + rc * j)`).
pub fn decideD0cProposalsCum(probs: []const f32, max_k: usize, threshold: ?f32, cum_clip: ?f32) D0cDecision {
    return decideD0cProposalsCorr(probs, max_k, threshold, cum_clip, 0.0);
}

/// Correlated-survival expected-rate stopping (`surv_alpha >= 0`):
///   S_0 = p_0;  for j >= 1: p_cond_j = p_j + surv_alpha * (1 - p_j) * p_{j-1};  S_j = S_{j-1} * p_cond_j.
/// Mirrors `df2q_hc_add3_conf_cond` bit-for-bit on device.
pub fn decideD0cProposalsCorr(probs: []const f32, max_k: usize, threshold: ?f32, cum_clip: ?f32, surv_alpha: f32) D0cDecision {
    const cap = @min(max_k, probs.len);
    if (threshold == null and cum_clip == null) return .{ .count = cap, .clipped = false };
    const th: f32 = threshold orelse 0.0;
    const cc: f32 = cum_clip orelse 0.0;
    const alpha: f32 = if (std.math.isFinite(surv_alpha) and surv_alpha > 0.0) surv_alpha else 0.0;
    var s_acc: f32 = 1.0;
    var p_prev: f32 = 0.0;
    var exp_prev: f32 = 1.0;
    var k: usize = 0;
    while (k < cap) : (k += 1) {
        const p = probs[k];
        if (!std.math.isFinite(p) or p < th) {
            return .{ .count = k, .clipped = true };
        }
        const cum: f32 = if (k == 0) p else blk: {
            const p_cond = p + alpha * (1.0 - p) * p_prev;
            break :blk s_acc * p_cond;
        };
        var cum_ok = true;
        if (cc > 0.0) {
            cum_ok = (cum >= cc);
        } else if (cc < 0.0) {
            const rc = -cc;
            const thresh = rc * exp_prev / (1.0 + rc * @as(f32, @floatFromInt(k)));
            cum_ok = (cum >= thresh);
        }
        if (!cum_ok) {
            return .{ .count = k, .clipped = true };
        }
        s_acc = cum;
        p_prev = p;
        exp_prev += s_acc;
    }
    return .{ .count = cap, .clipped = false };
}

/// Deterministic 64-bit hash of a TensorFold `lanes.Stream.id` string for fixed-width binary trace headers.
pub fn streamIdHash(id: []const u8) u64 {
    return std.hash.Wyhash.hash(0, id);
}

pub fn draftKindForModeTag(mode_tag: u32) []const u8 {
    return switch (mode_tag) {
        0 => "plain",
        1 => "MTP",
        2 => "DFlash2",
        3 => "DFly2-QSA",
        else => "unknown",
    };
}

fn writeJsonEscaped(w: anytype, text: []const u8) !void {
    try w.writeAll("\"");
    for (text) |c| switch (c) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        else => if (c < 0x20) try w.print("\\u{x:0>4}", .{c}) else try w.writeAll(&.{c}),
    };
    try w.writeAll("\"");
}

/// Append one stream-identity correlation line to `<logits_path>.streams.jsonl` (only when `step_index == 0`
/// and `TF_DFLY2_COMMITTED_LOGITS_PATH` is set) so concurrent c4/c8 traces bind `stream_id` hash <-> exact
/// HTTP request ID (`s.id`, e.g. `chatcmpl-...`) and `draft_kind` without changing public API responses.
pub fn appendStreamBinding(
    gpa: std.mem.Allocator,
    io: std.Io,
    logits_path: []const u8,
    stream_label: []const u8,
    mode_tag: u32,
) !void {
    const sidecar = try std.fmt.allocPrint(gpa, "{s}.streams.jsonl", .{logits_path});
    defer gpa.free(sidecar);
    var buf: [512]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try w.print(
        "{{\"record_type\":\"stream_binding\",\"stream_id_hash\":{d},\"stream_label\":",
        .{streamIdHash(stream_label)},
    );
    try writeJsonEscaped(&w, stream_label);
    try w.print(
        ",\"draft_kind\":\"{s}\",\"mode_tag\":{d}}}\n",
        .{ draftKindForModeTag(mode_tag), mode_tag },
    );
    const line = w.buffered();
    var f = try std.Io.Dir.cwd().createFile(io, sidecar, .{ .truncate = false });
    defer f.close(io);
    const end = try f.length(io);
    try f.writePositionalAll(io, line, end);
}

/// Aligned committed-prefix full target logit record header for exact `KL=0.0` parity tests.
/// Matches `dfly2-qsa-trace/v1` parity step fields (`stream_id`, `step_index`, `position`,
/// `committed_prefix_len`, `token_id`, `vocab_size=248320`, native BF16 exact full-vocab logits).
/// Written only when `TF_DFLY2_COMMITTED_LOGITS_PATH` is explicitly set (zero overhead when unset).
pub const CommittedLogitHeader = extern struct {
    magic: [8]u8 = "TFD2LOG2".*,
    vocab_size: u32 = 248320,
    dtype_bf16: u32 = 1,
    stream_id: u64, // TensorFold stream identifier (`s.id`)
    position: u64, // committed target position (0-based token position whose next-token logits follow)
    committed_prefix_len: u64, // exact committed prefix length (`== position`)
    step_index: u32, // 0-based decode step index for this stream
    token_id: u32, // chosen token at `position`
    mode_tag: u32, // 0=plain, 1=mtp, 2=dflash2, 3=dfly2_qsa
    flags: u32 = 0, // bit 0: fallback_to_plain
};

/// Append one committed row's full BF16 target logits (`vocab * 2` bytes) to `path` for offline KL=0.0 comparison.
pub fn appendCommittedLogits(
    io: std.Io,
    path: []const u8,
    stream_id: u64,
    step_index: u32,
    position: u64,
    committed_prefix_len: u64,
    token_id: u32,
    mode_tag: u32,
    fallback_to_plain: bool,
    bf16_logits: []const u8,
) !void {
    const vocab_bytes: usize = 248320 * 2;
    if (bf16_logits.len != vocab_bytes) return error.UnexpectedLogitsLength;
    var f = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = false });
    defer f.close(io);
    const end = try f.length(io);
    const hdr: CommittedLogitHeader = .{
        .stream_id = stream_id,
        .position = position,
        .committed_prefix_len = committed_prefix_len,
        .step_index = step_index,
        .token_id = token_id,
        .mode_tag = mode_tag,
        .flags = if (fallback_to_plain) 1 else 0,
    };
    try f.writePositionalAll(io, std.mem.asBytes(&hdr), end);
    try f.writePositionalAll(io, bf16_logits, end + @sizeOf(CommittedLogitHeader));
}

/// Append one `dfly2-qsa-trace/v1` `acceptance_round` JSONL line (only when `TF_DFLY2_ACCEPT_LOG_PATH` is set).
/// Includes `stream_id_hash`, `stream_label` (exact TensorFold `s.id` e.g. `chatcmpl-...`), and `draft_kind`
/// for unambiguous multi-request c4/c8 correlation while preserving public HTTP API defaults unchanged.
pub fn appendAcceptRound(
    io: std.Io,
    path: []const u8,
    stream_label: []const u8,
    draft_kind: []const u8,
    round_index: u64,
    proposed_tokens: usize,
    accepted_tokens: usize,
    slot_probs: []const f32,
    conf_clip_applied: bool,
    fallback_to_plain: bool,
) !void {
    const prop = @min(proposed_tokens, num_proposals);
    const survived_drafts = if (accepted_tokens > 0) @min(accepted_tokens - 1, prop) else 0;
    var buf: [1024]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    try w.print(
        "{{\"record_type\":\"acceptance_round\",\"stream_id_hash\":{d},\"stream_label\":",
        .{streamIdHash(stream_label)},
    );
    try writeJsonEscaped(&w, stream_label);
    try w.print(
        ",\"draft_kind\":\"{s}\",\"round_index\":{d},\"proposed_tokens\":{d},\"accepted_tokens\":{d},\"slot_survived\":[",
        .{ draft_kind, round_index, prop, accepted_tokens },
    );
    for (0..prop) |k| {
        if (k > 0) try w.writeAll(",");
        try w.writeAll(if (k < survived_drafts) "true" else "false");
    }
    try w.writeAll("],\"slot_probs\":[");
    for (0..prop) |k| {
        if (k > 0) try w.writeAll(",");
        const p: f32 = if (k < slot_probs.len and std.math.isFinite(slot_probs[k])) slot_probs[k] else 1.0;
        try w.print("{d:.6}", .{p});
    }
    try w.print(
        "],\"conf_clip_applied\":{},\"fallback_to_plain\":{}}}\n",
        .{ conf_clip_applied, fallback_to_plain },
    );
    const line = w.buffered();
    var f = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = false });
    defer f.close(io);
    const end = try f.length(io);
    try f.writePositionalAll(io, line, end);
}

test "dfly2_qsa_capture: zero persistent drafter KV slot fits under 48 KiB" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 4096), slot_hidden_bytes);
    try t.expectEqual(@as(usize, 41020), slot_indices_bytes);
    try t.expect(slot_bytes <= 48 * 1024);
    try t.expectEqual(@as(usize, 56), @sizeOf(CommittedLogitHeader));
}

test "dfly2_qsa_capture: dense and sparse index sanitization prevents future-token leakage on rejection" {
    const t = std.testing;
    var out: [max_selected]i32 = undefined;
    // Dense regime: committed_len = 128 -> exact 0..127, rest -1.
    const dn = sanitizeCommittedIndices(false, &.{}, 0, 128, &out);
    try t.expectEqual(@as(usize, 128), dn);
    try t.expectEqual(@as(i32, 0), out[0]);
    try t.expectEqual(@as(i32, 127), out[127]);
    try t.expectEqual(@as(i32, -1), out[128]);

    // Sparse regime with a rejected future index (>= committed_len=5000) and negative padding:
    // only committed positions < 5000 survive.
    const raw = [_]i32{ 12, 4999, 5000, 5003, -1, 1024 };
    const sn = sanitizeCommittedIndices(true, &raw, raw.len, 5000, &out);
    try t.expectEqual(@as(usize, 3), sn);
    try t.expectEqualSlices(i32, &.{ 12, 4999, 1024 }, out[0..3]);
    try t.expectEqual(@as(i32, -1), out[3]);
}

test "dfly2_qsa_capture: D0c clipping is disabled by default and clips monotonically when opted in" {
    const t = std.testing;
    const probs = [_]f32{ 0.91, 0.78, 0.55, 0.25, 0.40, 0.15, 0.10 };
    // Disabled: full 7 proposals (B8).
    const off = decideD0cProposals(&probs, 7, null);
    try t.expectEqual(@as(usize, 7), off.count);
    try t.expect(!off.clipped);
    // Threshold 0.30 stops before slot 3 (0.25 < 0.30) -> 3 proposals.
    const at30 = decideD0cProposals(&probs, 7, 0.30);
    try t.expectEqual(@as(usize, 3), at30.count);
    try t.expect(at30.clipped);
    // Non-finite probability stops immediately (fail-closed).
    const bad = [_]f32{ 0.80, std.math.nan(f32), 0.90 };
    const nan_res = decideD0cProposals(&bad, 3, 0.20);
    try t.expectEqual(@as(usize, 1), nan_res.count);
    try t.expect(nan_res.clipped);
    // Cumulative positive threshold 0.40: cum = [0.91, 0.7098, 0.39039 < 0.40] -> 2 proposals.
    const cum40 = decideD0cProposalsCum(&probs, 7, null, 0.40);
    try t.expectEqual(@as(usize, 2), cum40.count);
    try t.expect(cum40.clipped);
    // Expected-rate negative rc=-0.12:
    // k=0: cum=0.91 >= 0.12*1/1=0.12 (keep, exp=1.91)
    // k=1: cum=0.7098 >= 0.12*1.91/1.12=0.2046 (keep, exp=2.6198)
    // k=2: cum=0.39039 >= 0.12*2.6198/1.24=0.2535 (keep, exp=3.0102)
    // k=3: cum=0.0976 < 0.12*3.0102/1.36=0.2656 (stop!) -> 3 proposals.
    const er12 = decideD0cProposalsCum(&probs, 7, null, -0.12);
    try t.expectEqual(@as(usize, 3), er12.count);
    try t.expect(er12.clipped);
}

test "dfly2_qsa_capture: acceptance stats track tau and per-slot survival S_1..S_7" {
    const t = std.testing;
    var st: AcceptStats = .{};
    st.observe(7, 3, false);
    st.observe(7, 5, false);
    st.observe(4, 4, true);
    try t.expectEqual(@as(u64, 3), st.rounds);
    try t.expectEqual(@as(u64, 18), st.proposed);
    try t.expectEqual(@as(u64, 12), st.accepted);
    try t.expectEqual(@as(u64, 1), st.clipped_rounds);
    try t.expectApproxEqAbs(@as(f64, 5.0), st.tau(), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 1.0), st.slotSurvival(0), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 1.0), st.slotSurvival(2), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 2.0 / 3.0), st.slotSurvival(3), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 1.0 / 3.0), st.slotSurvival(4), 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0.0), st.slotSurvival(5), 1e-9);
}

test "dfly2_qsa_capture: stream identity hash and mode_tag draft_kind mapping are deterministic" {
    const t = std.testing;
    const h0 = streamIdHash("chatcmpl-req-0");
    const h1 = streamIdHash("chatcmpl-req-1");
    try t.expectEqual(h0, streamIdHash("chatcmpl-req-0"));
    try t.expect(h0 != h1);
    try t.expectEqualStrings("plain", draftKindForModeTag(0));
    try t.expectEqualStrings("MTP", draftKindForModeTag(1));
    try t.expectEqualStrings("DFlash2", draftKindForModeTag(2));
    try t.expectEqualStrings("DFly2-QSA", draftKindForModeTag(3));
    try t.expectEqualStrings("unknown", draftKindForModeTag(99));
}

/// Check every source before writing a partial capture. A branch may skip
/// siblings, so path length alone does not bound the largest row index.
pub fn validateCommittedPath(path: []const u32, rows: usize, sampled: usize) !void {
    if (path.len == 0 or path[0] != 0) return error.PositionMismatch;
    for (path, 0..) |row, i| {
        if (row >= rows or row >= sampled or (i > 0 and row <= path[i - 1])) return error.PositionMismatch;
    }
}
