//! Flash-Next batch pass keep hooks, rollback marks and host-to-device upload staging.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const gdn = @import("cuda_gdn.zig");
const layers_n = wt.layers_n;
const linear_n = wt.linear_n;
const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;
const Heads = @import("cuda_heads.zig").Heads;
const Logits = @import("cuda_batch_state.zig").Logits;

pub const HcKeep = struct { h: u64 = 0, normed: u64 = 0, v: u64 = 0, up: u64 = 0, inject: u64 = 0 };

/// A layer's kept tensors, row strides their own widths; 0 leaves one out.
pub const LayerKeep = struct {
    /// DeltaNet: projection rows [rows, proj] and the conv history before the chunk.
    proj: u64 = 0,
    hist: u64 = 0,
    /// The chain's end state goes here, the sequence's own left as before the chunk; 0: in place.
    state_out: u64 = 0,
    /// This layer's pending-row log and its control word (fn_late in flashnext_batch.cu); 0: none.
    log: u64 = 0,
    log_ctl: u64 = 0,
    attn_hc: HcKeep = .{},
    mlp_hc: HcKeep = .{},
    /// The mixer's and the MoE's branches [rows, dims] bf16 as the write-backs add them (the MoE's with its pocket).
    mix_branch: u64 = 0,
    moe_branch: u64 = 0,
    /// The MoE layer (fn_back's MoeKept): its input [rows, dims] bf16, experts and weights [rows, 11].
    moe_x: u64 = 0,
    moe_ids: u64 = 0,
    moe_wts: u64 = 0,
    /// Attention (fn_back's AttnKept): q|gate, k and v projections, and o_proj's input, bf16.
    pq: u64 = 0,
    pk: u64 = 0,
    pv: u64 = 0,
    gated: u64 = 0,
};

/// What a pass keeps: a drafted window's rollback (cuda_mtp.zig), or a training pass's tensors with the final mixer's.
pub const Keep = struct {
    layers: [layers_n]LayerKeep = @splat(.{}),
    mixer: HcKeep = .{},
    /// Optional PLE rollback destinations (pre-window tail and window ple_nrow); 0: saved by caller.
    ple_tail: u64 = 0,
    ple_nrow: u64 = 0,
};

/// A sequence of a training pass (Pass.spans): its first row and its rows.
pub const Span = struct { at: usize, rows: usize };

/// Adds to a layer's fp32 MoE output `out` [rows, dims] (the slots' sum) before its rounding, from its input and slots.
pub const MoeAdd = struct {
    ctx: *anyopaque,
    add: *const fn (ctx: *anyopaque, layer: usize, x: u64, ids: u64, wts: u64, out: u64, rows: usize) anyerror!void,
    /// A bit a layer it adds to; the others write back as without it.
    layers: u64 = std.math.maxInt(u64),

    pub fn at(m: MoeAdd, layer: usize) bool {
        return m.layers >> @intCast(layer) & 1 != 0;
    }
};

comptime {
    std.debug.assert(layers_n <= 64); // MoeAdd.layers holds a bit a layer
}

/// A caller's view into the pass. Without any, the pass is the server's prompt pass.
pub const Hooks = struct {
    logits: Logits = .last,
    /// Device [rows, vocab] bf16 for `.all` (else the pass's own buffer for the last row).
    logits_out: u64 = 0,
    keep: ?*Keep = null,
    /// Device [rows, wide] bf16: every row's streams after the last MoE write-back (the MTP head's input); 0: none.
    streams: u64 = 0,
    /// DFlash2's taps (dflash_taps.zig): every row's mean of the streams after each tapped layer; null: none.
    taps: ?@import("dflash_taps.zig").Taps = null,
    /// DFly2-QSA read-only upper-five QSA index + final hidden capture hook; null when DFly2-QSA is inactive.
    dfly2: ?@import("dfly2_qsa_capture.zig").CaptureHook = null,
    /// A training pass's adds to each layer's MoE output, in place of the model's own (Model.pocket).
    moe_add: ?MoeAdd = null,
    /// The rows are prompt tokens (a fill), not a decode or verify window.
    prompt: bool = false,
    /// The last row's scores also in seq.logits (a sync, a vocab-row copy); drafted windows' draws read device rows.
    host_logits: bool = true,
    /// Two cards (Model.tp2), `.all` rows: device cuda_tp2.Pair [rows] that take each row's greedy pick over the whole
    head_pick: u64 = 0,
    /// Two cards (Model.tp2), `.all` rows: device `[2][slab]` top-k buffer when `head_topk_k > 0` (`1..=256`).
    head_topk_buf: u64 = 0,
    head_topk_k: u16 = 0,
    /// Two cards, a prompt forward: whether its chunks run as halves (cuda_tp2_halves.zig), as the leader decided
    halves: ?bool = null,
    /// Prompt cache marks inside this pass (TF_FLASHNEXT_KEEP_INPASS): each one's states go to its kept state's buffer.
    marks: [max_marks]Mark = .{ .{}, .{} },
    /// TF_FLASHNEXT_GRAPH_TAIL: a lone verify's copies and row best around the pass, in its graph when it has one.
    tail: ?*const @import("cuda_graph_tail.zig").Tail = null,
    /// TP2 halves sparse chunk: use `pos0`-invariant QSA score grid (`nb`) so graphs replay across chunk positions.
    sparse_pos_inv: bool = false,
    /// Tree verification row-indexed parents (`parents[0] == -1`, `0 <= parents[r] < r`); null for linear chain.
    tree_parents: ?[]const i32 = null,
};

/// Rows a layer's pending-row log holds.
pub const late_rows: usize = 48;

/// The pending count past which a drafted window's DeltaNet chain stores its state in place (TF_FLASHNEXT_LATE_STORE,
pub fn lateStore() usize {
    // the startup check refused every malformed value already, so a plain default stands here
    const v = @import("sys").environment.read(usize, "TF_FLASHNEXT_LATE_STORE", 0) catch 0;
    return @min(v, late_rows);
}

/// One log row of a layer: k [nk, dk], v [nv, dv], decay and beta [nv, 2], fp32.
pub const late_row_bytes: usize = (gdn.nk * gdn.dk + gdn.nv * gdn.dv + gdn.nv * 2) * 4;

/// A rolled-back lane's windows for fn_late_roll (fn_roll::Job, by value): its conv windows and the n-gram tail.
pub const RollJob = extern struct { win: u64 = 0, hist: u64 = 0, rows: u64 = 0, stride: c_longlong = 0, taps: c_int = 0, c: c_int = 0 };
pub const roll_jobs_max = 40;
pub const RollJobs = extern struct { j: [roll_jobs_max]RollJob = @splat(.{}), n: c_int = 0 };

comptime {
    std.debug.assert(@sizeOf(RollJob) == 40 and @sizeOf(RollJobs) == 1608);
}

/// A prompt cache mark inside a pass: the stream's position `at` and the kept state's device buffer (base 0: none).
pub const Mark = struct { at: usize = 0, base: u64 = 0 };
pub const max_marks = 2;

/// TF_FLASHNEXT_VERIFY_HOST_LOGITS=1: drafted windows also copy their last row's scores to the host, as before.
pub fn verifyHostLogits() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_VERIFY_HOST_LOGITS", false) catch false;
}

/// The kernels the pass launches besides the captured Triton ones, loaded once.
pub const Kernels = @import("cuda_batch_kernels.zig").Kernels;

/// The compute stream as a pass's pinned staging uses it: copies from it, an event behind them, and a drain.
pub const Uploads = struct {
    stream: cuda.Stream,
    event: cuda.Event,

    pub fn copy(u: Uploads, dst: u64, bytes: []const u8) !void {
        try cuda.copy_source.enqueue(u.stream.d, dst, bytes, u.stream);
    }
    pub fn record(u: Uploads) !void {
        try u.event.record(u.stream);
    }
    pub fn wait(u: Uploads) !void {
        try u.event.synchronize();
    }
    pub fn drain(u: Uploads) !void {
        try u.stream.synchronize();
    }
};

/// Pinned bytes' uploads and the fence that says when the bytes may change (`Q`: `Uploads`, or a test's stand-in).
pub fn Staging(comptime Q: type) type {
    return struct {
        const Self = @This();
        q: Q,
        /// An upload was queued after the event's last record (a copy or the record failed): only a drain covers it.
        open: bool = false,

        /// Queues a copy from the staged bytes; until `fence` records behind it, `ready` drains the stream.
        pub fn upload(g: *Self, dst: u64, bytes: []const u8) !void {
            g.open = true;
            try g.q.copy(dst, bytes);
        }

        /// Records the event behind every upload queued so far.
        pub fn fence(g: *Self) !void {
            try g.q.record();
            g.open = false;
        }

        /// Returns once no queued upload reads the staged bytes: the event's wait, or a drain if one came after it.
        pub fn ready(g: *Self) !void {
            if (!g.open) return g.q.wait();
            try g.q.drain();
            g.open = false;
        }
    };
}

