//! The batched pass's kernels, scratch, a sequence's view, and the hooks a verify window or the MTP head passes.

const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const ple = @import("cuda_ple.zig");
const wt = @import("cuda_prompt_wt.zig");
const gather_lanes = @import("cuda_ple_gather_lanes.zig");
const tk = @import("cuda_tile_kernels.zig");
const load = @import("cuda_prompt_load.zig");
const shared = @import("cuda_batch_side.zig");
const layers_n = wt.layers_n;
const linear_n = wt.linear_n;
const dims = wt.dims;
const streams = wt.streams;
const wide = wt.wide;
const low = wt.low;
const eps = wt.eps;
const vocab = wt.vocab;
const experts_n = wt.experts_n;
const slots = wt.slots;
const moe_w = wt.moe_w;
const tile = wt.tile;
const q_heads = wt.q_heads;
const kv_heads = wt.kv_heads;
const head_dim = wt.head_dim;
const index_heads = wt.index_heads;
const index_dim = wt.index_dim;
const half = wt.half;
const proj_n = wt.proj_n;
const out_k = wt.out_k;
const nch = wt.nch;
const ple_layer = wt.ple_layer;
const ple_tail_n = wt.ple_tail_n;
const state_n = wt.state_n;
const hc_sk = wt.hc_sk;
const out_sk = wt.out_sk;
const Q4 = wt.Q4;
const HcW = wt.HcW;
const Layer = load.Layer;

/// Normed-stream partial sums a row: D / 256 blocks of each stream.
pub const pss_n = (dims / 256) * streams;
/// The widest projection row: the DeltaNet's q|k|v|z|b|a (attention's q|k|v|indexer is 13952).
pub const proj_row = @max(gdn.proj_width, proj_n);
/// Attention rows a _chunks launch takes (its scratch: rows x nch x heads x dim fp32).
pub const att_rows: usize = 256;
/// Neurons a pocket's activations take a row (fn_back's max_pocket).
pub const pocket_stride: usize = 128;
/// Prompt rows one fused attention launch takes (their selections staged att_rows at a time).
pub const fused_rows: usize = 1024;
/// Lanes one attention launch takes at once (fn_lanes MAX); the table: [lane][4] cache addresses, ints, row lanes.
pub const attn_lanes: usize = 64;
pub const lanes_ptrs: usize = (wt.layers_n / 4) * attn_lanes * 4 * 8;
pub const lanes_bytes: usize = lanes_ptrs + (4 * attn_lanes + att_rows) * 4;
/// Staged device table for shared-graph DeltaNet + PLE lanes: linear_n * sizeof(GdnLanesP=4616) + sizeof(PleLanes=2064).
pub const gdn_lanes_bytes: usize = linear_n * 4616 + 2064;
/// Rows a pass holds at most unless asked for more.
pub const default_chunk: usize = 1536;
/// The most rows TF_FLASHNEXT_CHUNK may ask for (the largest measured pass; its scratch is about 13 GiB more).
pub const max_chunk: usize = 16384;
/// Pending count past which a chain stores its state in place (contract tests).
pub const late_store: usize = 12;
const ratio = wt.index_ratio;
const top = wt.index_top;
const idw = wt.index_idw;
pub const cubin_qmm: [:0]const u8 = "_ZN6tf_qmm10qmm_kernelILi32ELi16ELi64ELi1ELi4ELi4ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKfPKjS3_S3_PvPfiiiiiii";
pub const qmm_smem: u32 = 9472;
/// fn_gdn_chain_tpr's block: a contiguous range of a layer's (or a rank's) nv x dv state rows (its last argument), four
pub const chain_tpr_max_rows: u32 = 128;
pub const chain_tpr_smem: u32 = 2 * 16 * ((4 * 128 + chain_tpr_max_rows) * 4 + 16);
/// The rows of fn_gdn_chain_tpr's range over `nv` value heads on `sms` SMs: one range an SM (a multiple of 4 rows,
pub fn chainTprRows(nv: u32, sms: u32) u32 {
    const per = (nv * @as(u32, gdn.dv) + sms - 1) / sms;
    return @min(chain_tpr_max_rows, @max(4, (per + 3) / 4 * 4));
}
/// fn_gdn_chain_tpr's launch over `nv` value heads in ranges of `rows` (chainTprRows) state rows.
pub fn chainTpr(nv: u32, rows: u32) cuda.launch.Config {
    return .{ .grid = .{ .x = (nv * @as(u32, gdn.dv) + rows - 1) / rows }, .block = .{ .x = (4 * rows + 31) / 32 * 32 }, .shared = chain_tpr_smem };
}
/// Whether a prompt pass of `rows` rows over heads h takes fn_gdn_chain_tpr_short (16-byte state stores, the same bits)
pub const chain_tpr_short_below: usize = 1536;
pub fn chainTprShort(h: anytype, rows: usize) bool {
    return rows < chain_tpr_short_below or !h.eql(.full);
}
/// 48-SM adapted key-head-aligned fn_gdn_chain_tpr_short_kh48 for Qwen4-35B-A3B (NK=16, NV=32):
/// 48 CTAs (16 key heads x 3 splits = 88+80+88 rows/head), 352 threads, STEPS=32 double-buffered (89,088 B <= 99 KiB).
pub const chain_tpr_kh48_smem: u32 = 2 * 32 * (2 * 128 * 4 + 88 * 4 + 16);
pub fn chainTprKh48(h: anytype, sms: u32) bool {
    return sms == 48 and h.eql(.qwen4_moe);
}
pub fn chainTprKh48Config() cuda.launch.Config {
    return .{ .grid = .{ .x = 48 }, .block = .{ .x = 352 }, .shared = chain_tpr_kh48_smem };
}
/// Qwen4-35B-A3B (NK=16, NV=32) BF16-intermediate exact (KL=0) GDN prefill chain configs:
/// - sms == 48 (GB10 sm_121): 48 CTAs, 352 threads, MAX_ROWS=88, 89,088 B SMEM (<= 99 KiB).
/// - sms >= 64 (sm_120 PRO 4500 / 5090 / PRO 6000): 16*cpk CTAs (1 wave), MAX_ROWS=64, 82,944 B SMEM (<= 99 KiB).
pub const chain_tpr_kh48_bf16_smem: u32 = 2 * 32 * (2 * 128 * 4 + 88 * 2 + 16) + 2 * 32 * 88 * 2;
pub const chain_tpr_kh_bf16_smem: u32 = 2 * 32 * (2 * 128 * 4 + 64 * 2 + 16) + 2 * 32 * 64 * 2;
pub fn chainTprKhBf16(h: anytype, sms: u32) bool {
    return h.eql(.qwen4_moe) and (sms == 48 or sms >= 64);
}
pub fn chainTprKh48Bf16Config() cuda.launch.Config {
    return .{ .grid = .{ .x = 48 }, .block = .{ .x = 352 }, .shared = chain_tpr_kh48_bf16_smem };
}
pub fn chainTprKhBf16Cpk(sms: u32) u32 {
    return @min(@as(u32, 32), @max(@as(u32, 4), sms / 16));
}
pub fn chainTprKhBf16Config(sms: u32) cuda.launch.Config {
    const cpk = chainTprKhBf16Cpk(sms);
    const max_u = (32 + cpk - 1) / cpk;
    const max_rows = max_u * 8;
    return .{ .grid = .{ .x = 16 * cpk }, .block = .{ .x = max_rows * 4 }, .shared = chain_tpr_kh_bf16_smem };
}
/// On by default (DECISIONS 26 Nov, 423-item quality gate + 164/164 MODE=self): a prompt pass of 64 rows or more
pub fn chunkOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_GDN_CHUNK", true) catch true;
}
/// TF_FLASHNEXT_GDN_CHUNK_PLANT=1: fn_gdn_chain_chunk rounds the carried state to bf16 after every chunk (the gate's pl
pub fn chunkPlant() bool {
    return false;
}
/// fn_gdn_chain_chunk's shared memory (gdn_chunk::SMEM) and block: 8 warps full (48 CTAs), 4 warps x 2 splits on _h8.
pub const chain_chunk_smem: u32 = 100096;
pub const chain_chunk_h8_smem: u32 = 91904;
pub const chain_chunk_threads: u32 = 256;
/// 2-stage GDN chunk kernel dynamic SMEM sizes and workspace layout (8 key heads, 24 value heads).
pub const gdn_b3_gram_smem: u32 = 58624;
pub const gdn_b3_v4_smem: u32 = 67840;
pub const gdn_b3_kh_smem: u32 = 92928;
pub const GdnChunkScratch = extern struct {
    kh: u64,
    kl: u64,
    qh: u64,
    ql: u64,
    mh: u64,
    ml: u64,
    th: u64,
    tl: u64,
    vec: u64,
};
pub fn gdnChunkScratchBytes(rows: usize) usize {
    const nch_ = cdiv(rows, 32);
    const kq = nch_ * 8 * 32 * gdn.dk * 2;
    const mt = nch_ * 24 * 32 * 32 * 2;
    const vec = nch_ * 24 * 3 * 32 * 4;
    return 4 * kq + 4 * mt + vec;
}
pub fn makeGdnChunkScratch(base: u64, rows: usize) GdnChunkScratch {
    const nch_ = cdiv(rows, 32);
    const kq: u64 = @intCast(nch_ * 8 * 32 * gdn.dk * 2);
    const mt: u64 = @intCast(nch_ * 24 * 32 * 32 * 2);
    return .{
        .kh = base,
        .kl = base + kq,
        .qh = base + 2 * kq,
        .ql = base + 3 * kq,
        .mh = base + 4 * kq,
        .ml = base + 4 * kq + mt,
        .th = base + 4 * kq + 2 * mt,
        .tl = base + 4 * kq + 3 * mt,
        .vec = base + 4 * kq + 4 * mt,
    };
}
/// Whether a prompt pass's chain of `rows` rows over heads `h` (the whole layer's, or a rank's half: nv 24) takes
pub fn chainChunk(h: anytype, rows: usize) bool {
    if (@import("cuda_seq_bytes.zig").gdnStateDtype() != .fp32) return false;
    return rows >= 64 and (h.eql(.full) or h.eql(.half)) and chunkOn();
}
/// fn_gdn_fused's shared memory (its SMEM): two chain stages of whole heads' rows, two readout batches, the conv rows
pub const gdn_fused_smem: u32 = 2 * 16 * (3 * 128 * 4 + 16) + 2 * 16 * 128 * 4 + 16 * 2 * 128 * 4 + 16 * 4;
/// fn_gdn_fused's block: 256 chain threads and 128 producer threads.
pub const gdn_fused_threads: u32 = 384;
/// Pairs an expert item takes: the core rows kernel's tile.
const rows_tile: usize = cuda.experts.RowsExperts.tile;
const plan_small: usize = cuda.grouped.small;

fn cint(v: usize) c_int {
    return @intCast(v);
}

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

/// Which rows get the head: the last (a prompt), every row (a verify window or a round), or none; `lasts`: the last row
pub const Logits = enum { last, all, none, lasts };

/// A read-out's kept tensors (fn_back's HcKept): h and normed [rows, wide], v fp32 [rows, low (+ 4)], up, inject.
const sizes = @import("cuda_scratch_sizes.zig");
const keep_mod = @import("cuda_batch_state_keep.zig");
pub const HcKeep = keep_mod.HcKeep;
pub const LayerKeep = keep_mod.LayerKeep;
pub const Keep = keep_mod.Keep;
pub const Span = keep_mod.Span;
pub const MoeAdd = keep_mod.MoeAdd;
pub const Hooks = keep_mod.Hooks;
pub const lateStore = keep_mod.lateStore;
pub const Mark = keep_mod.Mark;
pub const verifyHostLogits = keep_mod.verifyHostLogits;
pub const Uploads = keep_mod.Uploads;
pub const Staging = keep_mod.Staging;
pub const late_rows = keep_mod.late_rows;
pub const late_row_bytes = keep_mod.late_row_bytes;
pub const RollJob = keep_mod.RollJob;
pub const roll_jobs_max = keep_mod.roll_jobs_max;
pub const RollJobs = keep_mod.RollJobs;
pub const max_marks = keep_mod.max_marks;
pub const Kernels = keep_mod.Kernels;

pub const head_rows_one = sizes.head_rows_one;
pub const Sizes = sizes.Sizes;
const hcPartRows = sizes.hcPartRows;
const partRows = sizes.partRows;

/// Device scratch for chunks of up to `cap` rows.
pub const Scratch = struct {
    hidden: usize = wt.dims,
    cap: usize,
    /// A row's expert slots: the checkpoint's top-k and the shared one.
    slots: usize = slots,
    /// The shared expert's stream (cuda_batch_side.zig); null: it runs after the routed experts on the pass's stream.
    side: ?shared.Side = null,
    bufs: std.ArrayList(cuda.DeviceBuffer) = .empty,
    ids: u64 = 0,
    pos: u64 = 0,
    h: u64 = 0,
    pss: u64 = 0,
    norm: u64 = 0,
    rinv: u64 = 0,
    dn: u64 = 0,
    hc_part: u64 = 0,
    hc_up: u64 = 0,
    native_part: u64 = 0,
    act: u64 = 0,
    xs_act: u64 = 0,
    inj: u64 = 0,
    mixed: u64 = 0,
    xsm: u64 = 0,
    proj: u64 = 0,
    part: u64 = 0,
    rank_input: u64 = 0,
    rank_gather: u64 = 0,
    rank_output: u64 = 0,
    rank_result: u64 = 0,
    /// part's second cap-stride slice is zeros (native lanes write only the first): a writeback adds it once.
    part_zero: bool = false,
    gout: u64 = 0,
    gxs: u64 = 0,
    ys: u64 = 0,
    gq: u64 = 0,
    gk: u64 = 0,
    gv: u64 = 0,
    ggb: u64 = 0,
    /// 2-stage GDN chunk workspace (Kh/Kl/Qh/Ql/Mh/Ml/Th/Tl/Vec) for `cap >= 64`.
    gdn_ws: u64 = 0,
    q: u64 = 0,
    iq: u64 = 0,
    po: u64 = 0,
    pm: u64 = 0,
    pl: u64 = 0,
    /// An attention block's rows' key lists, key counts and sparse flags (attention.AttnScratch ids/nk/sparse).
    qids: u64 = 0,
    qnk: u64 = 0,
    qspr: u64 = 0,
    /// A shared round's lane table (lanes_bytes) for its one-launch attention.
    lanes_tab: u64 = 0,
    /// A shared round's device-staged DeltaNet + PLE lane tables (gdn_lanes_bytes) for reusable verify graphs.
    gdn_lanes_tab: u64 = 0,
    /// Tree verification descriptor (FnTree::Desc) and winning-path descriptor (FnTree::KeepPath) for c=1 tree verify.
    tree_desc: u64 = 0,
    tree_keep: u64 = 0,
    ao: u64 = 0,
    gated: u64 = 0,
    gxs_attn: u64 = 0,
    router_l: u64 = 0,
    router_arrive: u64 = 0, // tf_route_fused_decode arrival counters (zero at rest)
    hc_bf16_cnt: u64 = 0, // fn_hc_bf16_* zero-spin self-resetting arrival counters (zero at rest)
    picks: u64 = 0,
    picks_ep: u64 = 0, // the rank's own experts' picks (cuda_moe_native.zig) at --tp
    wts: u64 = 0,
    members: u64 = 0,
    items: u64 = 0,
    counts: u64 = 0,
    rank: u64 = 0,
    hist: u64 = 0,
    moe_act: u64 = 0,
    shared_gate: u64 = 0,
    shared_up: u64 = 0,
    shared_act: u64 = 0,
    shared_out: u64 = 0,
    y: u64 = 0,
    branch: u64 = 0,
    /// A layer's MoE output in fp32 [cap + 1, dims] when something adds to it, and the pocket's activations [cap, 128].
    moe_f32: u64 = 0,
    pocket_act: u64 = 0,
    ple_emb: u64 = 0,
    ple_xs: u64 = 0,
    /// Each row's n-gram history ids [cap, ple.max_n] i32 (the rows built on the card: cuda_ple_device.zig).
    ple_hist: u64 = 0,
    ple_keys: u64 = 0,
    ple_vals: u64 = 0,
    ple_part: u64 = 0,
    ple_gated: u64 = 0,
    ple_pss: u64 = 0,
    ple_nrow: u64 = 0,
    logits: u64 = 0,
    /// A split head's local columns before the gather, or the grouped draft head's scores: head_rows * vocab bytes.
    head_local: u64 = 0,
    head_rows: usize = 0,
    /// hc_part's bytes (hcPartRows): a read-out that would write more refuses (Pass.readoutKeep / readoutNative).
    hc_part_bytes: usize = 0,
    inv: u64 = 0,
    dummy: u64 = 0,
    /// Pinned host copies of what a pass uploads (ids, positions, n-gram rows and sums), owned until the copies land.
    host: ?cuda.HostBuffer = null,
    /// The uploads from `host` and the event recorded after a pass's last one: the next pass waits before writing it.
    staging: ?Staging(Uploads) = null,

    fn add(s: *Scratch, gpa: std.mem.Allocator, d: *const cuda.Driver, len: usize) !u64 {
        var b = try cuda.DeviceBuffer.alloc(d, @max(len, 256));
        errdefer b.free();
        try s.bufs.append(gpa, b);
        return b.ptr;
    }

    /// Byte offsets of the staged ids, positions, n-gram rows and their sums, attention lane table, n-gram histories,
    fn hostAt(cap: usize) [10]usize {
        const tree_mod = @import("cuda_tree.zig");
        const pos = std.mem.alignForward(usize, cap * 4, 16);
        const emb = pos + (cap + 1) * 16;
        const xs = emb + cap * dims * 2;
        const tab = std.mem.alignForward(usize, xs + cap * (dims / 32) * 4, 16);
        const hist = std.mem.alignForward(usize, tab + lanes_bytes, 16);
        const gdn_tab = std.mem.alignForward(usize, hist + cap * ple.max_n * 4, 16);
        const tree_d = std.mem.alignForward(usize, gdn_tab + gdn_lanes_bytes, 16);
        const tree_k = std.mem.alignForward(usize, tree_d + @sizeOf(tree_mod.Desc), 16);
        return .{ 0, pos, emb, xs, tab, hist, gdn_tab, tree_d, tree_k, tree_k + @sizeOf(tree_mod.KeepPath) };
    }

    /// Waits until the last pass's uploads have read `host` (they are queued behind its kernels), so it may change.
    pub fn ready(s: *Scratch) !void {
        if (s.staging) |*g| try g.ready();
    }

    /// A queued copy from `host` to the device, which must stay unchanged until it lands.
    pub fn upload(s: *Scratch, dst: u64, src: []const u8) !void {
        try s.staging.?.upload(dst, src);
    }

    /// Marks `host` read once the stream reaches here: every upload queued before this point has copied its bytes.
    pub fn uploaded(s: *Scratch) !void {
        if (s.staging) |*g| try g.fence();
    }

    /// The staged ids [n], positions [n] (in 16-byte rows), n-gram rows [n, dims] and their 32-group sums.
    pub fn hostIds(s: *const Scratch, n: usize) []i32 {
        return @alignCast(std.mem.bytesAsSlice(i32, s.host.?.bytes[hostAt(s.cap)[0]..][0 .. n * 4]));
    }
    pub fn hostPos(s: *const Scratch, n: usize) []i32 {
        return @alignCast(std.mem.bytesAsSlice(i32, s.host.?.bytes[hostAt(s.cap)[1]..][0 .. n * 4]));
    }
    /// The staged lane table (lanes_bytes).
    pub fn hostLanes(s: *const Scratch) []u8 {
        return s.host.?.bytes[hostAt(s.cap)[4]..][0..lanes_bytes];
    }
    pub fn hostEmb(s: *const Scratch, n: usize) []u16 {
        return @alignCast(std.mem.bytesAsSlice(u16, s.host.?.bytes[hostAt(s.cap)[2]..][0 .. n * s.hidden * 2]));
    }
    pub fn hostXs(s: *const Scratch, n: usize) []f32 {
        return @alignCast(std.mem.bytesAsSlice(f32, s.host.?.bytes[hostAt(s.cap)[3]..][0 .. n * (s.hidden / 32) * 4]));
    }
    /// The staged n-gram history ids, `len` of them (rows x the hash's n - 1).
    pub fn hostHist(s: *const Scratch, len: usize) []i32 {
        return @alignCast(std.mem.bytesAsSlice(i32, s.host.?.bytes[hostAt(s.cap)[5]..][0 .. len * 4]));
    }
    /// The staged DeltaNet + PLE lane table (gdn_lanes_bytes).
    pub fn hostGdnLanes(s: *const Scratch) []u8 {
        return s.host.?.bytes[hostAt(s.cap)[6]..][0..gdn_lanes_bytes];
    }
    /// The staged tree verification descriptor (FnTree::Desc).
    pub fn hostTree(s: *const Scratch) []u8 {
        const sz = @sizeOf(@import("cuda_tree.zig").Desc);
        return s.host.?.bytes[hostAt(s.cap)[7]..][0..sz];
    }
    /// The staged winning-path compaction descriptor (FnTree::KeepPath).
    pub fn hostTreeKeep(s: *const Scratch) []u8 {
        const sz = @sizeOf(@import("cuda_tree.zig").KeepPath);
        return s.host.?.bytes[hostAt(s.cap)[8]..][0..sz];
    }

    /// Bytes `alloc(cap)` takes on the device.
    pub fn bytes(cap: usize, z: Sizes) usize {
        const head_rows = z.head_rows;
        const pairs = cap * z.slots;
        const nblk = cdiv(pairs, plan_small);
        const items = cdiv(pairs, tile) + experts_n + 1;
        var n: usize = 0;
        n += cap * 4 + (cap + 1) * 16;
        n += cap * streams * 4 + cap * wide * 2 * 2 + cap * pss_n * 4 + cap * (low + 4) * 2 + hcPartRows(cap) * (low + 4) * 4;
        n += cap * wide * 2 + (if (z.lane_reduce) 8 * cap * dims * 4 else 0);
        n += cap * low * 2 + cap * (low / 32) * 4 + cap * streams * 2 + cap * dims * 2 + cap * (dims / 32) * 4;
        n += cap * proj_row * 2 + partRows(cap) * dims * 4 + cap * gdn.value_dim * (2 + 4 + 4) + cap * (gdn.value_dim / 32) * 4;
        n += cap * (2 * gdn.nk * gdn.dk + 2 * gdn.nv) * 4;
        if (cap >= 64) n += gdnChunkScratchBytes(cap);
        n += cap * q_heads * head_dim * 2 + cap * index_heads * index_dim * 2;
        n += att_rows * nch * q_heads * (head_dim + 2) * 4 + cap * out_k * 2 * 2 + cap * (out_k / 32) * 4;
        n += fused_rows * (idw + 2) * 4 + lanes_bytes + gdn_lanes_bytes + @sizeOf(@import("cuda_tree.zig").Desc) + @sizeOf(@import("cuda_tree.zig").KeepPath);
        n += cap * (experts_n + 1) * 4 + pairs * 4 * 2 + pairs * 4 + items * 3 * 4 + 8 + pairs * 4 + nblk * (experts_n + 1) * 4 + pairs * 4;
        n += @import("cuda_glue_bf16.zig").cnt_bytes;
        n += cap * z.shared * 6 + cap * dims * 4;
        n += pairs * moe_w * 2 + (pairs + z.slots) * dims * 4 + cap * dims * 2;
        n += cap * dims * 2 + cap * (dims / 32) * 4 + cap * wide * 2 + cap * dims * 2 + 4 * cap * dims * 4;
        n += cap * wide * 2 * 2 + cap * streams * 4 + vocab * 2 + head_rows * vocab + half * 4 + 4096 + cap * ple.max_n * 4;
        n += (cap + 1) * dims * 4 + cap * pocket_stride * 4;
        n += cap * out_k * 4 + cap * dims * 6;
        return n;
    }

    pub fn alloc(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, cap: usize, z: Sizes) !Scratch {
        const head_rows = z.head_rows;
        var s: Scratch = .{ .cap = cap, .head_rows = head_rows, .slots = z.slots, .hidden = z.hidden };
        errdefer {
            cuda.completion.drain(d, stream, "Flash Next scratch work did not drain before rollback");
            s.free(gpa);
        }
        const pairs = cap * z.slots;
        const nblk = cdiv(pairs, plan_small);
        const items = cdiv(pairs, tile) + experts_n + 1;
        s.ids = try s.add(gpa, d, cap * 4);
        // a position every 16 bytes: one a block of att_rows rows, or one a row of a decode round
        s.pos = try s.add(gpa, d, (cap + 1) * 16);
        s.h = try s.add(gpa, d, cap * wide * 2);
        s.pss = try s.add(gpa, d, cap * pss_n * 4);
        s.norm = try s.add(gpa, d, cap * wide * 2);
        s.rinv = try s.add(gpa, d, cap * streams * 4);
        s.dn = try s.add(gpa, d, cap * (low + 4) * 2);
        s.hc_part_bytes = hcPartRows(cap) * (low + 4) * 4;
        s.hc_part = try s.add(gpa, d, s.hc_part_bytes);
        s.hc_up = try s.add(gpa, d, cap * wide * 2);
        if (z.lane_reduce) s.native_part = try s.add(gpa, d, 8 * cap * dims * 4);
        s.act = try s.add(gpa, d, cap * low * 2);
        s.xs_act = try s.add(gpa, d, cap * (low / 32) * 4);
        s.inj = try s.add(gpa, d, cap * streams * 2);
        s.mixed = try s.add(gpa, d, cap * dims * 2);
        s.xsm = try s.add(gpa, d, cap * (dims / 32) * 4);
        s.proj = try s.add(gpa, d, cap * proj_row * 2);
        s.rank_input = try s.add(gpa, d, cap * out_k * 2);
        s.rank_gather = try s.add(gpa, d, cap * out_k * 2);
        s.rank_output = try s.add(gpa, d, cap * dims * 2);
        s.rank_result = try s.add(gpa, d, cap * dims * 4);
        s.part = try s.add(gpa, d, partRows(cap) * dims * 4);
        try s.bufs.items[s.bufs.items.len - 1].fill8(0, stream.handle);
        s.part_zero = true;
        s.gout = try s.add(gpa, d, cap * gdn.value_dim * 2);
        s.gxs = try s.add(gpa, d, cap * (gdn.value_dim / 32) * 4);
        s.ys = try s.add(gpa, d, cap * gdn.value_dim * 4);
        s.gq = try s.add(gpa, d, cap * gdn.nk * gdn.dk * 4);
        s.gk = try s.add(gpa, d, cap * gdn.nk * gdn.dk * 4);
        s.gv = try s.add(gpa, d, cap * gdn.value_dim * 4);
        s.ggb = try s.add(gpa, d, cap * gdn.nv * 2 * 4);
        if (cap >= 64) s.gdn_ws = try s.add(gpa, d, gdnChunkScratchBytes(cap));
        s.q = try s.add(gpa, d, cap * q_heads * head_dim * 2);
        s.iq = try s.add(gpa, d, cap * index_heads * index_dim * 2);
        s.po = try s.add(gpa, d, att_rows * nch * q_heads * head_dim * 4);
        s.pm = try s.add(gpa, d, att_rows * nch * q_heads * 4);
        s.pl = try s.add(gpa, d, att_rows * nch * q_heads * 4);
        s.qids = try s.add(gpa, d, fused_rows * idw * 4);
        s.qnk = try s.add(gpa, d, fused_rows * 4);
        s.qspr = try s.add(gpa, d, fused_rows * 4);
        s.lanes_tab = try s.add(gpa, d, lanes_bytes);
        s.gdn_lanes_tab = try s.add(gpa, d, gdn_lanes_bytes);
        s.tree_desc = try s.add(gpa, d, @sizeOf(@import("cuda_tree.zig").Desc));
        s.tree_keep = try s.add(gpa, d, @sizeOf(@import("cuda_tree.zig").KeepPath));
        s.ao = try s.add(gpa, d, cap * out_k * 2);
        s.gated = try s.add(gpa, d, cap * out_k * 2);
        s.gxs_attn = try s.add(gpa, d, cap * (out_k / 32) * 4);
        s.router_l = try s.add(gpa, d, cap * (experts_n + 1) * 4);
        s.router_arrive = try s.add(gpa, d, cuda.route_rows.arrive_bytes);
        try s.bufs.items[s.bufs.items.len - 1].fill8(0, stream.handle);
        s.hc_bf16_cnt = try s.add(gpa, d, @import("cuda_glue_bf16.zig").cnt_bytes);
        try s.bufs.items[s.bufs.items.len - 1].fill8(0, stream.handle);
        s.picks = try s.add(gpa, d, pairs * 4);
        s.picks_ep = try s.add(gpa, d, pairs * 4);
        s.wts = try s.add(gpa, d, pairs * 4);
        s.members = try s.add(gpa, d, pairs * 4);
        s.items = try s.add(gpa, d, items * 3 * 4);
        s.counts = try s.add(gpa, d, 8);
        s.rank = try s.add(gpa, d, pairs * 4);
        s.hist = try s.add(gpa, d, nblk * (experts_n + 1) * 4);
        s.shared_gate = try s.add(gpa, d, cap * z.shared * 2);
        s.shared_up = try s.add(gpa, d, cap * z.shared * 2);
        s.shared_act = try s.add(gpa, d, cap * z.shared * 2);
        s.shared_out = try s.add(gpa, d, cap * dims * 4);
        s.moe_act = try s.add(gpa, d, pairs * moe_w * 2);
        s.y = try s.add(gpa, d, (pairs + z.slots) * dims * 4); // a spare row: the exchange's odd-row pad
        s.branch = try s.add(gpa, d, cap * dims * 2);
        s.moe_f32 = try s.add(gpa, d, (cap + 1) * dims * 4);
        s.pocket_act = try s.add(gpa, d, cap * pocket_stride * 4);
        s.ple_emb = try s.add(gpa, d, cap * dims * 2);
        s.ple_xs = try s.add(gpa, d, cap * (dims / 32) * 4);
        s.ple_hist = try s.add(gpa, d, cap * ple.max_n * 4);
        s.ple_keys = try s.add(gpa, d, cap * wide * 2);
        s.ple_vals = try s.add(gpa, d, cap * dims * 2);
        s.ple_part = try s.add(gpa, d, 4 * cap * dims * 4);
        s.ple_gated = try s.add(gpa, d, cap * wide * 2);
        s.ple_pss = try s.add(gpa, d, cap * streams * 4);
        s.ple_nrow = try s.add(gpa, d, cap * wide * 2);
        s.logits = try s.add(gpa, d, vocab * 2);
        s.head_local = try s.add(gpa, d, head_rows * vocab);
        var inv: [half]f32 = undefined;
        for (&inv, 0..) |*o, i| o.* = @floatCast(std.math.pow(f64, 10_000_000.0, -@as(f64, @floatFromInt(i)) / @as(f64, half)));
        s.inv = try s.add(gpa, d, half * 4);
        try s.bufs.items[s.bufs.items.len - 1].uploadAsync(0, std.mem.sliceAsBytes(&inv), stream.handle);
        s.dummy = try s.add(gpa, d, 4096);
        try s.bufs.items[s.bufs.items.len - 1].fill8(0, stream.handle);
        try stream.synchronize();
        s.host = try cuda.HostBuffer.alloc(d, hostAt(cap)[9]);
        s.staging = .{ .q = .{ .stream = stream, .event = try cuda.Event.init(d, false) } };
        if (shared.on()) s.side = try shared.Side.init(d); // last: a refused allocation above never makes a stream
        return s;
    }

    pub fn free(s: *Scratch, gpa: std.mem.Allocator) void {
        if (s.staging) |*g| {
            // no queued upload may still read `host`; a wait that fails has lost the context, and its copies with it
            g.ready() catch {};
            g.q.event.deinit();
        }
        if (s.host) |*h| h.free();
        if (s.side) |*x| x.deinit();
        for (s.bufs.items) |*b| b.free();
        s.bufs.deinit(gpa);
        s.* = undefined;
    }
};

/// A sequence's state the pass reads and leaves as the row-by-row path would.
pub const SeqState = struct {
    /// The sequence's generation (Seq.gen), for graph keys; 0 for the draft head's own views.
    gen: u64 = 0,
    media: ?@import("cuda_media.zig").View = null,
    conv: []cuda.DeviceBuffer,
    state: []cuda.DeviceBuffer,
    kc: []cuda.DeviceBuffer,
    vc: []cuda.DeviceBuffer,
    ikc: []cuda.DeviceBuffer,
    /// Each attention layer's pooled indexer keys [cap / 4, 128] bf16.
    pooled: []cuda.DeviceBuffer,
    tail: cuda.DeviceBuffer,
    history: *[2]i64,
    /// Tokens the caches hold.
    cap: usize,
    /// Block scores for an attention block's rows [min(rows, att_rows), scoreStride(cap)] fp32 (the engine's).
    scores: u64,
    /// The attention caches' pages (pt 0: kc, vc, ikc and pooled are contiguous rows).
    pg: @import("cuda_glue.zig").Pg = .{},
};

pub const scoreStride = sizes.scoreStride;
pub const scoreBytes = sizes.scoreBytes;

/// One stream's rows in a shared pass from `pos` on its own caches, and its window's rollback, hidden rows and scores.
pub const Lane = struct { seq: SeqState, pos: usize, rows: usize = 1, keep: ?*const Keep = null, streams: u64 = 0, logits: u64 = 0, last: bool = false };

/// The engine's resident weights the pass reads.
pub const Model = struct {
    hidden: usize = wt.dims,
    collective: ?*@import("cuda_collective.zig").Collective = null,
    /// Two cards split by heads (FITQ files): the exchanges each layer and the head make (null: one card, or NCCL).
    tp2: ?*@import("cuda_tp2.zig").Tp2 = null,
    /// The token table as the card holds it (cuda_embed.Rows; zero: a pass that never looks a token up).
    table: @import("cuda_embed.zig").Rows = .{},
    layers: []const Layer,
    mixer: HcW,
    head: Q4,
    ngram: *const ple.Ngram,
    /// The n-gram table mapped for the card (TF_FLASHNEXT_DEVICE_NGRAM): a pass builds its rows there; null: the host
    ngram_dev: ?*const @import("cuda_ple_device.zig").Table = null,
    /// The engine's own adds to the MoE outputs: a taught folder's pockets (null: none).
    pocket: ?MoeAdd = null,
};

/// The rows' n-gram embeddings, gathered on a host thread while the GPU embeds and runs layer 0.
pub const Gather = struct {
    ngram: *const ple.Ngram,
    history: []i64,
    ids: []const u32,
    emb: []u16,
    xs: []f32,
    failed: ?anyerror = null,
    ns: i96 = 0,
    io: std.Io,
    /// A round's rows, each gathered after its own stream's history (empty: every row after `history`).
    lanes: []const Lane = &.{},
    tree_parents: ?[]const i32 = null,

    pub fn main(g: *Gather) void {
        const t0 = std.Io.Clock.awake.now(g.io).toNanoseconds();
        defer g.ns = std.Io.Clock.awake.now(g.io).toNanoseconds() - t0;
        if (g.lanes.len == 0) {
            if (g.tree_parents) |parents| {
                g.ngram.rowsTree(g.history, g.ids, parents, g.emb, g.xs) catch |err| {
                    g.failed = err;
                };
            } else {
                g.ngram.rows(g.history, g.ids, g.emb, g.xs) catch |err| {
                    g.failed = err;
                };
            }
            return;
        }
        if (gather_lanes.early(g)) return;
        const width = g.ngram.width();
        var row0: usize = 0;
        for (g.lanes) |l| {
            g.ngram.rows(l.seq.history[0..], g.ids[row0..][0..l.rows], g.emb[row0 * width ..][0 .. l.rows * width], g.xs[row0 * (width / 32) ..][0 .. l.rows * (width / 32)]) catch |err| {
                g.failed = err;
                return;
            };
            row0 += l.rows;
        }
    }
};

test {
    _ = @import("cuda_batch_state_test.zig");
    _ = @import("cuda_nvfp4_tile.zig");
}

pub const Pg = @import("cuda_glue.zig").Pg;
