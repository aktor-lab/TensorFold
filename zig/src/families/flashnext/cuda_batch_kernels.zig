//! Flash Next CUDA module ownership and optional expert staging are kept together.
const std = @import("std");
const cuda = @import("cuda");
const tk = @import("cuda_tile_kernels.zig");
const state = @import("cuda_batch_state.zig");
const cubin_qmm = state.cubin_qmm;
const qmm_smem = state.qmm_smem;
const chain_tpr_smem = state.chain_tpr_smem;
const chain_chunk_smem = state.chain_chunk_smem;
const gdn_fused_smem = state.gdn_fused_smem;
const Heads = @import("cuda_heads.zig").Heads;
const GdnStateDtype = @import("cuda_seq_bytes.zig").GdnStateDtype;

/// The DeltaNet kernels of one head geometry: the full heads', or their `_h8` twins' (8 key and 24 value heads).
pub const Gdn = struct {
    front: cuda.Function,
    chain: cuda.Function,
    chain_to: cuda.Function,
    chain_tpr: cuda.Function,
    /// fn_gdn_chain_tpr with 16-byte state stores (its bits), where cuda_batch_state.chainTprShort says
    chain_tpr_short: cuda.Function,
    /// The chunked tensor-core chain (TF_FLASHNEXT_GDN_CHUNK; whole heads and a rank's half): not today's bits.
    chain_chunk: cuda.Function,
    /// front + chain + gated norm in one kernel a value head (prompt passes of 64 rows or more).
    fused: cuda.Function,
    norm: cuda.Function,
    /// A shared pass's lanes in one launch a DeltaNet step (TF_FLASHNEXT_GDN_LANES).
    lanes_keep: cuda.Function,
    lanes_front: cuda.Function,
    lanes_chain: cuda.Function,
    lanes_shift: cuda.Function,
    /// Device-staged pointer-indirected lane steps for reusable shared verify and rollback graphs.
    lanes_keep_p: cuda.Function,
    lanes_front_p: cuda.Function,
    lanes_chain_p: cuda.Function,
    lanes_shift_p: cuda.Function,
    lanes_roll_p: cuda.Function,
    /// Fused gated norm + conv shift + rollback keeps over all lanes (by value and pointer-indirected).
    lanes_norm: cuda.Function,
    lanes_norm_p: cuda.Function,

    /// The entry point of `field` for the full heads (suffix "") or a twin set (suffix "_h8").
    pub fn symbol(comptime field: []const u8, comptime suffix: [:0]const u8) [:0]const u8 {
        const names = .{ .front = "fn_gdn_front", .chain = "fn_gdn_rows", .chain_to = "fn_gdn_rows_to", .chain_tpr = "fn_gdn_chain_tpr", .chain_tpr_short = "fn_gdn_chain_tpr_short", .chain_chunk = "fn_gdn_chain_chunk", .fused = "fn_gdn_fused", .norm = "fn_gdn_norm", .lanes_keep = "fn_gdn_lanes_keep", .lanes_front = "fn_gdn_lanes_front", .lanes_chain = "fn_gdn_lanes_chain", .lanes_shift = "fn_gdn_lanes_shift", .lanes_keep_p = "fn_gdn_lanes_keep_p", .lanes_front_p = "fn_gdn_lanes_front_p", .lanes_chain_p = "fn_gdn_lanes_chain_p", .lanes_shift_p = "fn_gdn_lanes_shift_p", .lanes_roll_p = "fn_gdn_lanes_roll_p", .lanes_norm = "fn_gdn_lanes_norm", .lanes_norm_p = "fn_gdn_lanes_norm_p" };
        return @field(names, field) ++ suffix;
    }

    pub fn symbolFp16s(comptime field: []const u8, comptime suffix: [:0]const u8) [:0]const u8 {
        const names = .{ .front = "fn_gdn_front", .chain = "fn_gdn_rows_fp16s", .chain_to = "fn_gdn_rows_to_fp16s", .chain_tpr = "fn_gdn_chain_tpr_fp16s", .chain_tpr_short = "fn_gdn_chain_tpr_short_fp16s", .chain_chunk = "fn_gdn_chain_chunk", .fused = "fn_gdn_fused", .norm = "fn_gdn_norm", .lanes_keep = "fn_gdn_lanes_keep", .lanes_front = "fn_gdn_lanes_front", .lanes_chain = "fn_gdn_lanes_chain_fp16s", .lanes_shift = "fn_gdn_lanes_shift", .lanes_keep_p = "fn_gdn_lanes_keep_p", .lanes_front_p = "fn_gdn_lanes_front_p", .lanes_chain_p = "fn_gdn_lanes_chain_p_fp16s", .lanes_shift_p = "fn_gdn_lanes_shift_p", .lanes_roll_p = "fn_gdn_lanes_roll_p", .lanes_norm = "fn_gdn_lanes_norm", .lanes_norm_p = "fn_gdn_lanes_norm_p" };
        return @field(names, field) ++ suffix;
    }

    pub fn symbolFp8s(comptime field: []const u8, comptime suffix: [:0]const u8) [:0]const u8 {
        const names = .{ .front = "fn_gdn_front", .chain = "fn_gdn_rows_fp8s", .chain_to = "fn_gdn_rows_to_fp8s", .chain_tpr = "fn_gdn_chain_tpr_fp8s", .chain_tpr_short = "fn_gdn_chain_tpr_short_fp8s", .chain_chunk = "fn_gdn_chain_chunk", .fused = "fn_gdn_fused", .norm = "fn_gdn_norm", .lanes_keep = "fn_gdn_lanes_keep", .lanes_front = "fn_gdn_lanes_front", .lanes_chain = "fn_gdn_lanes_chain_fp8s", .lanes_shift = "fn_gdn_lanes_shift", .lanes_keep_p = "fn_gdn_lanes_keep_p", .lanes_front_p = "fn_gdn_lanes_front_p", .lanes_chain_p = "fn_gdn_lanes_chain_p_fp8s", .lanes_shift_p = "fn_gdn_lanes_shift_p", .lanes_roll_p = "fn_gdn_lanes_roll_p", .lanes_norm = "fn_gdn_lanes_norm", .lanes_norm_p = "fn_gdn_lanes_norm_p" };
        return @field(names, field) ++ suffix;
    }

    fn load(m: cuda.Module, comptime suffix: [:0]const u8, dtype: GdnStateDtype) !Gdn {
        var g: Gdn = undefined;
        inline for (@typeInfo(Gdn).@"struct".field_names) |name| {
            const sym = switch (dtype) {
                .fp32 => symbol(name, suffix),
                .fp16_scaled => symbolFp16s(name, suffix),
                .fp8_scaled => symbolFp8s(name, suffix),
            };
            @field(g, name) = try m.function(sym);
        }
        try g.chain_tpr.allowDynamicShared(chain_tpr_smem);
        try g.chain_tpr_short.allowDynamicShared(chain_tpr_smem);
        try g.chain_chunk.allowDynamicShared(chain_chunk_smem);
        try g.fused.allowDynamicShared(gdn_fused_smem);
        return g;
    }
};

/// Qwen4-35B-A3B (NK=16, NV=32) BF16-intermediate exact (KL=0) GDN prefill pipeline (sm_121 48-SM + sm_120 >=64-SM).
pub const GdnQ4Bf16 = struct {
    front_bf16v: cuda.Function,
    chain_kh48_bf16: cuda.Function,
    chain_kh_bf16: cuda.Function,
    norm_bf16: cuda.Function,

    fn load(m: cuda.Module) !GdnQ4Bf16 {
        const g: GdnQ4Bf16 = .{
            .front_bf16v = try m.function("fn_gdn_front_q4_bf16v"),
            .chain_kh48_bf16 = try m.function("fn_gdn_chain_tpr_short_kh48_bf16"),
            .chain_kh_bf16 = try m.function("fn_gdn_chain_tpr_short_kh_bf16"),
            .norm_bf16 = try m.function("fn_gdn_norm_q4_bf16"),
        };
        try g.chain_kh48_bf16.allowDynamicShared(state.chain_tpr_kh48_bf16_smem);
        try g.chain_kh48_bf16.setAttribute(.preferred_shared_memory_carveout, 100);
        try g.chain_kh_bf16.allowDynamicShared(state.chain_tpr_kh_bf16_smem);
        try g.chain_kh_bf16.setAttribute(.preferred_shared_memory_carveout, 100);
        return g;
    }
};

/// Optimized TP2 (`_h8`) DeltaNet kernels (`flashnext_gdn_opt_*.cuh`).
pub const GdnB3 = struct {
    front_h8: cuda.Function,
    norm_h8: cuda.Function,
    chunk_gram_h8: cuda.Function,
    chunk_scan_v4: cuda.Function,
    chunk_scan_kh_k2: cuda.Function,

    fn load(m: cuda.Module) !GdnB3 {
        const g: GdnB3 = .{
            .front_h8 = try m.function("fn_gdn_front_h8_opt"),
            .norm_h8 = try m.function("fn_gdn_norm_h8_opt"),
            .chunk_gram_h8 = try m.function("fn_gdn_chunk_gram_h8"),
            .chunk_scan_v4 = try m.function("fn_gdn_chunk_scan_v4_2w"),
            .chunk_scan_kh_k2 = try m.function("fn_gdn_chunk_scan_khead_v8_k2"),
        };
        try g.chunk_gram_h8.allowDynamicShared(state.gdn_b3_gram_smem);
        try g.chunk_gram_h8.setAttribute(.preferred_shared_memory_carveout, 100);
        try g.chunk_scan_v4.allowDynamicShared(state.gdn_b3_v4_smem);
        try g.chunk_scan_v4.setAttribute(.preferred_shared_memory_carveout, 100);
        try g.chunk_scan_kh_k2.allowDynamicShared(state.gdn_b3_kh_smem);
        try g.chunk_scan_kh_k2.setAttribute(.preferred_shared_memory_carveout, 100);
        return g;
    }
};

/// The prompt pass's kernel forms, each switch read once at load: the pass and the disk key read these.
pub const Forms = struct {
    gdn_fused: bool = true, // TF_FLASHNEXT_GDN_FUSED
    gdn_chain_tpr: bool = false, // TF_FLASHNEXT_GDN_CHAIN_TPR
    hc_fuse: bool = true, // TF_FLASHNEXT_HC_FUSE
    in_pass: bool = true, // TF_FLASHNEXT_KEEP_INPASS
    readout_rows: usize = 64, // TF_FLASHNEXT_READOUT_ROWS (maxInt: never)
    fact_rows: usize = 64, // TF_FLASHNEXT_FACT_ROWS (maxInt: never)
    readout_fused: bool = true, // TF_FLASHNEXT_READOUT_FUSED
    gdn_state_dtype: GdnStateDtype = .fp32, // TF_FLASHNEXT_GDN_STATE_DTYPE
    gdn_state_fp32_mask: u64 = 0, // TF_FLASHNEXT_GDN_STATE_FP32_MASK

    pub fn resolve() Forms {
        const seq_bytes = @import("cuda_seq_bytes.zig");
        const dtype = seq_bytes.gdnStateDtype();
        return .{
            .gdn_fused = dtype == .fp32 and @import("cuda_gdn_fused.zig").on(),
            .gdn_chain_tpr = @import("cuda_gdn.zig").chainTpr(),
            .hc_fuse = @import("cuda_batch_hc.zig").on(),
            .in_pass = @import("cuda_lanes_snap.zig").keepInPass(),
            .readout_rows = @import("cuda_chunk.zig").readoutTileRows(),
            .fact_rows = @import("cuda_nvfp4_tile.zig").factRows(),
            .readout_fused = @import("readout_fused.zig").on(),
            .gdn_state_dtype = dtype,
            .gdn_state_fp32_mask = seq_bytes.gdnStateFp32Mask(),
        };
    }
};

fn currentSmCount(d: *const cuda.Driver) !c_int {
    var device: cuda.abi.Device = 0;
    try d.check(d.api.cuCtxGetDevice(&device), "cuCtxGetDevice");
    var sms: c_int = 0;
    try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, device), "cuDeviceGetAttribute");
    return sms;
}

pub const Kernels = struct {
    full_heads: Heads = .full,
    forms: Forms = .{},
    qmm: cuda.Module,
    experts: cuda.Module,
    rows: cuda.Module,
    batch: cuda.Module,
    /// The core's expert plan and its rows kernels.
    router: cuda.grouped.Router,
    moe: cuda.experts.RowsExperts,
    lane: cuda.Function,
    /// The prompt tiles that keep #952's bits (cuda_tile_kernels.zig).
    tiles: tk.TileKernels,
    /// qmmf's lane, BF16 projections from qmmf.prompt_rows rows on its 128-row tile (TF_FLASHNEXT_PROMPT_BF16=0: off).
    native_lane: cuda.qmmf.Lane,
    nvfp4: cuda.experts.Nvfp4Experts,
    /// Block-FP8 routed experts (the MTP head of NVIDIA's NVFP4 checkpoint; cuda_moe_native.zig).
    fp8: cuda.experts.Fp8Experts,
    /// TFQ3 routed experts (3/4/5-bit 2D-FWHT) when serving a TFQ3 checkpoint.
    tfq3: ?cuda.tfq3.Kernels = null,
    expert_tile: ?cuda.experts_tile.Tile = null,
    /// The DeltaNet kernels for the whole layer's heads and for a rank's half under the head split (gdnSet).
    gdn: Gdn,
    gdn_h8: Gdn,
    /// Optional exact-fp32 fallback kernels when TF_FLASHNEXT_GDN_STATE_FP32_MASK is non-zero.
    gdn_fp32: ?Gdn = null,
    gdn_fp32_h8: ?Gdn = null,
    /// Optimized TP2 (`_h8`) GDN front, norm, and 2-stage chunked scan kernels.
    gdn_b3: GdnB3 = undefined,
    /// Qwen4-35B-A3B BF16-intermediate exact GDN prefill pipeline (loaded when full_heads == .qwen4_moe).
    gdn_q4_bf16: ?GdnQ4Bf16 = null,
    /// The device's SMs: fn_gdn_chain_tpr's ranges, one an SM (cuda_batch_state.chainTpr).
    sms: u32,
    /// 48-SM adapted key-head-aligned fn_gdn_chain_tpr_short_kh48 (Qwen4-35B-A3B on GB10 sm_121a).
    chain_tpr_kh48: ?cuda.Function = null,
    chain_tpr_kh48_fp32: ?cuda.Function = null,
    /// TF_FLASHNEXT_KEEP_LATE (whole heads only): the front into a stream's pending-row log, the chain with them.
    front_log: cuda.Function,
    chain_late: cuda.Function,
    chain_late_fp32: ?cuda.Function = null,
    /// A shared pass's gated norm carrying every lane's window step and keep (TF_FLASHNEXT_GDN_NORM_SHIFT, whole heads;
    lanes_norm: cuda.Function,
    /// A lone pass's gated norm carrying its window step and keep copies (TF_FLASHNEXT_GDN_NORM_SHIFT, whole heads).
    norm_shift: cuda.Function,
    /// A rolled-back lane's conv windows and n-gram tail in one launch (pending rows).
    late_roll: cuda.Function,
    sum: cuda.Function,
    moe_sum: cuda.Function,
    moe_sum_masked: cuda.Function,
    copy_cols: cuda.Function,
    ep_picks: cuda.Function,
    /// A rank's picks of every second expert (FITQ at two cards: even ids on rank 0, odd on rank 1).
    ep_picks_strided: cuda.Function,
    shift: cuda.Function,
    /// Each sparse row's top blocks (attention._select / _select_tiles), native.
    select: cuda.Function,
    select_fast: cuda.Function,
    select_lanes: cuda.Function,
    /// Layer 2's n-gram rows from each row's token and history on the card (cuda_ple_device.zig).
    ngram_rows: cuda.Function,
    /// Batched PLE conv and tail shift over device-staged lanes for reusable shared verify graphs.
    ple_conv_lanes: cuda.Function,
    ple_shift_lanes: cuda.Function,
    /// Tree verification and winning-path rollback kernels (c=1 sm_120 resident-expert).
    gdn_front_tree: cuda.Function,
    gdn_rows_tree: cuda.Function,
    gdn_front_path: cuda.Function,
    gdn_rows_path: cuda.Function,
    late_roll_path: cuda.Function,
    select_tree: cuda.Function,
    /// A FITQ folder's kernels, uploads and planned tables (owned by the engine); null: no FITQ projection.
    fitq: ?*@import("cuda_fitq_proj.zig").Kit = null,

    pub fn load(d: *const cuda.Driver) !Kernels {
        return loadForHeads(d, .full);
    }

    pub fn loadForHeads(d: *const cuda.Driver, heads: Heads) !Kernels {
        const qwen = heads.eql(.qwen4_moe);
        if (!qwen and !heads.eql(.full) and !heads.eql(.half)) return error.RowShape;
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        const tile_index = @import("sys").environment.read(usize, "TF_FLASHNEXT_PROMPT_EXPERT_TILE", 0) catch return error.BadPromptExpertTile;
        const tile_mode: cuda.experts_tile.Mode = @fromBackingInt(@intCast(tile_index));
        var k: Kernels = undefined;
        k.forms = Forms.resolve();
        k.full_heads = if (qwen) .qwen4_moe else .full;
        k.tfq3 = null;
        k.expert_tile = null;
        k.fitq = null;
        k.qmm = try cuda.Module.load(d, cuda.kernels.qmm);
        errdefer k.qmm.unload();
        k.experts = try cuda.Module.load(d, cuda.kernels.experts);
        errdefer k.experts.unload();
        k.rows = try cuda.Module.load(d, cuda.kernels.experts_rows);
        errdefer k.rows.unload();
        k.batch = try cuda.Module.load(d, if (qwen) cuda.kernels.qwen4_moe_batch else cuda.kernels.flashnext_batch);
        errdefer k.batch.unload();
        k.lane = try k.qmm.function(cubin_qmm);
        try k.lane.allowDynamicShared(qmm_smem);
        k.tiles = try tk.TileKernels.load(d);
        errdefer k.tiles.unload();
        k.router = try cuda.grouped.Router.resolve(k.experts);
        k.moe = try cuda.experts.RowsExperts.resolve(k.rows);
        k.native_lane = try cuda.qmmf.Lane.load(d, (try d.currentCapability()) / 10); // the current device: its tiles
        errdefer k.native_lane.unload();
        const bf16 = try @import("sys").environment.read(bool, "TF_FLASHNEXT_PROMPT_BF16", true);
        if (bf16) try k.native_lane.loadPrompt(d); // the shapes qmmf-prompt-bench times
        const sms = try currentSmCount(d);
        k.nvfp4 = try cuda.experts.Nvfp4Experts.load(d, @intCast(sms));
        errdefer k.nvfp4.unload();
        k.fp8 = try cuda.experts.Fp8Experts.load(d, @intCast(sms));
        errdefer k.fp8.unload();
        if (tile_mode != .off) k.expert_tile = try cuda.experts_tile.Tile.load(d, @intCast(sms), tile_mode);
        errdefer if (k.expert_tile) |*tile| tile.unload();
        k.sum = try k.batch.function("fn_sum_slices");
        k.moe_sum = try k.batch.function("fn_moe_sum");
        k.moe_sum_masked = try k.batch.function("fn_moe_sum_masked");
        k.copy_cols = try k.batch.function("fn_copy_cols");
        k.ep_picks = try k.batch.function("fn_ep_picks");
        k.ep_picks_strided = try k.batch.function("fn_ep_picks_strided");
        k.shift = try k.batch.function("fn_shift_window");
        k.select = try k.batch.function("fn_qsa_select");
        k.select_fast = try k.batch.function("fn_qsa_select_fast");
        k.select_lanes = try k.batch.function("fn_qsa_select_lanes");
        k.ngram_rows = try k.batch.function("fn_ngram_rows");
        k.ple_conv_lanes = try k.batch.function("fn_ple_conv_lanes");
        k.ple_shift_lanes = try k.batch.function("fn_ple_shift_lanes");
        k.gdn_front_tree = try k.batch.function("fn_gdn_front_tree");
        k.gdn_rows_tree = try k.batch.function("fn_gdn_rows_tree");
        k.gdn_front_path = try k.batch.function("fn_gdn_front_path");
        k.gdn_rows_path = try k.batch.function("fn_gdn_rows_path");
        k.late_roll_path = try k.batch.function("fn_late_roll_path");
        k.select_tree = try k.batch.function("fn_qsa_select_tree");
        const gdn_dtype = k.forms.gdn_state_dtype;
        const fp32_mask = k.forms.gdn_state_fp32_mask;
        switch (gdn_dtype) {
            .fp32 => {},
            .fp16_scaled => std.log.info("flash next: GDN recurrent state stored as per-head-row E8M0-scaled FP16 (TF_FLASHNEXT_GDN_STATE_DTYPE=fp16_scaled, fp32_mask={d})", .{fp32_mask}),
            .fp8_scaled => std.log.info("flash next: GDN recurrent state stored as per-32-element FP32-scaled FP8-E4M3 (TF_FLASHNEXT_GDN_STATE_DTYPE=fp8_scaled, fp32_mask={d})", .{fp32_mask}),
        }
        k.gdn = try Gdn.load(k.batch, "", gdn_dtype);
        k.gdn_h8 = try Gdn.load(k.batch, "_h8", gdn_dtype);
        k.gdn_fp32 = null;
        k.gdn_fp32_h8 = null;
        k.gdn_b3 = try GdnB3.load(k.batch);
        k.gdn_q4_bf16 = if (qwen) try GdnQ4Bf16.load(k.batch) else null;
        k.sms = @intCast(sms);
        k.chain_tpr_kh48 = if (qwen) try loadKh48(k.batch, gdn_dtype) else null;
        k.chain_tpr_kh48_fp32 = null;
        k.front_log = try k.batch.function("fn_gdn_front_log");
        k.chain_late = try loadChainLate(k.batch, gdn_dtype);
        k.chain_late_fp32 = null;
        if (fp32_mask != 0 and gdn_dtype != .fp32) {
            k.gdn_fp32 = try Gdn.load(k.batch, "", .fp32);
            k.gdn_fp32_h8 = try Gdn.load(k.batch, "_h8", .fp32);
            if (qwen) k.chain_tpr_kh48_fp32 = try loadKh48(k.batch, .fp32);
            k.chain_late_fp32 = try loadChainLate(k.batch, .fp32);
        }
        k.lanes_norm = try k.batch.function("fn_gdn_lanes_norm");
        k.norm_shift = try k.batch.function("fn_gdn_norm_shift");
        k.late_roll = try k.batch.function("fn_late_roll");
        return k;
    }

    /// A native projection over m rows on the lane (its 128-row tile for BF16 from qmmf.prompt_rows rows).
    pub fn nativeMatmul(k: *const Kernels, s: cuda.Stream, x: u64, ldx: usize, m: usize, w: cuda.qmmf.Weight, y: u64, part: u64, out: cuda.qmmf.Out) !void {
        return k.native_lane.matmulOut(s, x, ldx, m, w, y, out, part);
    }

    /// TF_FLASHNEXT_PROFILE=1: each chunk's wall time (synchronized) and its host n-gram gather on stderr.
    pub fn profile() bool {
        // the startup check refused every malformed value already, so a plain default stands here
        return @import("sys").environment.read(bool, "TF_FLASHNEXT_PROFILE", false) catch false;
    }

    fn loadKh48(m: cuda.Module, dtype: GdnStateDtype) !cuda.Function {
        const kh48_sym: [:0]const u8 = switch (dtype) {
            .fp32 => "fn_gdn_chain_tpr_short_kh48",
            .fp16_scaled => "fn_gdn_chain_tpr_short_kh48_fp16s",
            .fp8_scaled => "fn_gdn_chain_tpr_short_kh48_fp8s",
        };
        const f_kh48 = try m.function(kh48_sym);
        try f_kh48.allowDynamicShared(state.chain_tpr_kh48_smem);
        return f_kh48;
    }

    fn loadChainLate(m: cuda.Module, dtype: GdnStateDtype) !cuda.Function {
        return try m.function(switch (dtype) {
            .fp32 => "fn_gdn_rows_late",
            .fp16_scaled => "fn_gdn_rows_late_fp16s",
            .fp8_scaled => "fn_gdn_rows_late_fp8s",
        });
    }

    /// Effective GDN recurrent state storage format for linear layer `li`.
    pub fn gdnLayerDtype(k: *const Kernels, li: usize) GdnStateDtype {
        const base = k.forms.gdn_state_dtype;
        if (base == .fp32) return .fp32;
        if (li < 64 and ((k.forms.gdn_state_fp32_mask >> @intCast(li)) & 1) != 0) return .fp32;
        return base;
    }

    /// The DeltaNet kernels for a layer's heads `h`: the full set, or the `_h8` twins for half; any other is refused.
    pub fn gdnSet(k: *const Kernels, h: Heads) error{RowShape}!*const Gdn {
        if (h.eql(k.full_heads)) return &k.gdn;
        if (k.full_heads.eql(.full) and h.eql(.half)) return &k.gdn_h8;
        return error.RowShape;
    }

    /// The DeltaNet kernels for linear layer `li` at heads `h` (honoring TF_FLASHNEXT_GDN_STATE_FP32_MASK).
    pub fn gdnSetLayer(k: *const Kernels, h: Heads, li: usize) error{RowShape}!*const Gdn {
        if (k.gdnLayerDtype(li) == k.forms.gdn_state_dtype) return k.gdnSet(h);
        if (h.eql(k.full_heads)) return if (k.gdn_fp32) |*g| g else &k.gdn;
        if (k.full_heads.eql(.full) and h.eql(.half)) return if (k.gdn_fp32_h8) |*g| g else &k.gdn_h8;
        return error.RowShape;
    }

    /// Key-head-aligned 48-SM prefill scan kernel for linear layer `li`.
    pub fn chainTprKh48Layer(k: *const Kernels, li: usize) ?cuda.Function {
        if (k.gdnLayerDtype(li) == k.forms.gdn_state_dtype) return k.chain_tpr_kh48;
        return k.chain_tpr_kh48_fp32 orelse k.chain_tpr_kh48;
    }

    /// Pending-row late chain kernel for linear layer `li`.
    pub fn chainLateLayer(k: *const Kernels, li: usize) cuda.Function {
        if (k.gdnLayerDtype(li) == k.forms.gdn_state_dtype) return k.chain_late;
        return k.chain_late_fp32 orelse k.chain_late;
    }

    pub fn loadTfq3(k: *Kernels, d: *const cuda.Driver) !void {
        if (k.tfq3 != null) return;
        var tk_mod = try cuda.tfq3.Kernels.load(d);
        errdefer tk_mod.unload();
        try tk_mod.reserve(512 * 2560, 0, 64 * 10 * 640);
        k.tfq3 = tk_mod;
    }

    /// nativeMatmul(.f32) leaving the K slices in `part` for a reduce_kernel-order consumer, or 1 with the rows in y.
    pub fn nativeSlices(k: *const Kernels, s: cuda.Stream, x: u64, ldx: usize, m: usize, w: cuda.qmmf.Weight, y: u64, part: u64) !usize {
        return try k.native_lane.matmulSlices(s, x, ldx, m, w, y, part);
    }

    pub fn deinit(k: *Kernels) void {
        if (k.tfq3) |*t| t.unload();
        if (k.expert_tile) |*tile| tile.unload();
        k.fp8.unload();
        k.nvfp4.unload();
        k.native_lane.unload();
        k.batch.unload();
        k.rows.unload();
        k.experts.unload();
        k.tiles.unload();
        k.qmm.unload();
    }
};

test "a split layer's DeltaNet launches, the rollback replay's front and chain and the lanes' steps too, take the _h8 twins; a whole one today's" {
    const want = [_][:0]const u8{ "fn_gdn_front_h8", "fn_gdn_rows_h8", "fn_gdn_rows_to_h8", "fn_gdn_chain_tpr_h8", "fn_gdn_chain_tpr_short_h8", "fn_gdn_chain_chunk_h8", "fn_gdn_fused_h8", "fn_gdn_norm_h8", "fn_gdn_lanes_keep_h8", "fn_gdn_lanes_front_h8", "fn_gdn_lanes_chain_h8", "fn_gdn_lanes_shift_h8", "fn_gdn_lanes_keep_p_h8", "fn_gdn_lanes_front_p_h8", "fn_gdn_lanes_chain_p_h8", "fn_gdn_lanes_shift_p_h8", "fn_gdn_lanes_roll_p_h8", "fn_gdn_lanes_norm_h8", "fn_gdn_lanes_norm_p_h8" };
    const names = @typeInfo(Gdn).@"struct".field_names;
    inline for (names, want) |field, name| {
        try std.testing.expectEqualStrings(name, Gdn.symbol(field, "_h8"));
        try std.testing.expectEqualStrings(name[0 .. name.len - 3], Gdn.symbol(field, ""));
    }
    var driver: cuda.Driver = undefined;
    var k: Kernels = undefined;
    k.full_heads = .full;
    inline for (names, 0..) |field, i| {
        @field(k.gdn, field) = .{ .d = &driver, .handle = @ptrFromInt(0x100 + i) };
        @field(k.gdn_h8, field) = .{ .d = &driver, .handle = @ptrFromInt(0x200 + i) };
    }
    const half = try k.gdnSet(.half);
    const full = try k.gdnSet(.full);
    try std.testing.expectEqual(k.gdn_h8.front.handle, half.front.handle);
    try std.testing.expectEqual(k.gdn_h8.chain.handle, half.chain.handle);
    try std.testing.expectEqual(k.gdn.front.handle, full.front.handle);
    try std.testing.expectEqual(k.gdn.chain.handle, full.chain.handle);
    inline for (names) |field| try std.testing.expect(@field(half, field).handle != @field(full, field).handle);
    try std.testing.expectError(error.RowShape, k.gdnSet(.{ .nk = 4, .nv = 12, .q = 6, .kv = 1 }));
}

var caps_attribute_device: ?cuda.abi.Device = null;
var caps_ordinal_zero_queries: usize = 0;

fn capsCurrentDevice(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
    out.* = 7;
    return 0;
}

fn capsOrdinalDevice(out: *cuda.abi.Device, ordinal: c_int) callconv(.c) cuda.abi.Result {
    std.debug.assert(ordinal == 0);
    caps_ordinal_zero_queries += 1;
    out.* = 0;
    return 0;
}

fn capsAttribute(out: *c_int, attribute: cuda.abi.DeviceAttribute, device: cuda.abi.Device) callconv(.c) cuda.abi.Result {
    std.debug.assert(attribute == .multiprocessor_count);
    caps_attribute_device = device;
    out.* = switch (device) {
        0 => 11,
        7 => 73,
        else => 0,
    };
    return 0;
}

test "Flash Next expert caps: SM count follows the current context" {
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuCtxGetDevice = capsCurrentDevice;
    d.api.cuDeviceGet = capsOrdinalDevice;
    d.api.cuDeviceGetAttribute = capsAttribute;
    caps_attribute_device = null;
    caps_ordinal_zero_queries = 0;
    const sms = try currentSmCount(&d);
    try std.testing.expectEqual(@as(c_int, 73), sms);
    try std.testing.expectEqual(@as(cuda.abi.Device, 7), caps_attribute_device.?);
    try std.testing.expectEqual(@as(usize, 0), caps_ordinal_zero_queries);
}
