//! Phase 1 sm_120 GPU<->CPU FITQ expert offload: pinned host-RAM backing, per-layer VRAM LRU + non-evicting
//! fetch_scratch, Basalt-style expert-profile warm-pinning, dedicated dma_stream + CUDA event sync, and telemetry.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const sys = @import("sys");
const fm = @import("cuda_fitq_matrix.zig");
const pipe_mod = @import("cuda_fitq_pipe.zig");
const fitq_experts = @import("cuda_fitq_experts.zig");

const moe = cuda.fitq.moe;
const fq = cuda.fitq;

pub const Error = error{
    FitqOffloadUnsupportedGpu,
    FitqOffloadUnsupportedTp,
    FitqOffloadBadProfile,
};

pub const max_experts = 512;
pub const max_dplan_misses = 128;
pub const default_scratch_slots: u32 = 8;
pub const max_scratch_slots: u32 = 32;
pub const default_admit_uses: u32 = 2;
pub const min_cache_slots: u32 = 16;
pub const line_align: usize = 512;

/// Device-side layout descriptor matching `FitqDplanLayout` in `zig/kernels/cuda/fitq_dplan.cu`.
pub const DeviceLayout = extern struct {
    gu_w_off: u32,
    gu_srow_off: u32,
    gu_osign_off: u32,
    gu_osign_len: u32,
    dn_w_off: u32,
    dn_srow_off: u32,
    dn_osign_off: u32,
    dn_osign_len: u32,
    copy_bytes: u32,
    pad: u32 = 0,

    pub fn fromHost(lo: ExpertLayout) DeviceLayout {
        return .{
            .gu_w_off = lo.gu_w_off,
            .gu_srow_off = lo.gu_srow_off,
            .gu_osign_off = lo.gu_osign_off,
            .gu_osign_len = lo.gu_osign_len,
            .dn_w_off = lo.dn_w_off,
            .dn_srow_off = lo.dn_srow_off,
            .dn_osign_off = lo.dn_osign_off,
            .dn_osign_len = lo.dn_osign_len,
            .copy_bytes = lo.copy_bytes,
        };
    }
};

/// Device-side planned miss entry matching `FitqDplanMiss` in `zig/kernels/cuda/fitq_dplan.cu`.
pub const DeviceMiss = extern struct {
    expert: u16 = 0,
    slot: u16 = 0,
};

/// Device-side per-layer LRU + warm-pin + scratch + active_lines state matching `FitqDplanState` in `fitq_dplan.cu`.
pub const DevicePlanState = extern struct {
    count: u32 = 0,
    cache_slots: u32 = 0,
    active_lines: u32 = 0,
    pinned_slots: u32 = 0,
    scratch_slots: u32 = 0,
    admit_uses: u32 = 0,
    miss_count: u32 = 0,
    pad0: u32 = 0,
    tick: u64 = 0,
    calls: u64 = 0,
    hits: u64 = 0,
    misses_total: u64 = 0,
    scratch_misses: u64 = 0,
    evictions: u64 = 0,
    dma_bytes: u64 = 0,
    slot_of: [max_experts]i32 = @splat(-1),
    expert_in_slot: [max_experts]i32 = @splat(-1),
    lru_stamp: [max_experts]u64 = @splat(0),
    hit_count: [max_experts]u32 = @splat(0),
    misses: [max_dplan_misses]DeviceMiss = @splat(.{}),

    pub fn fromHost(st: *const CacheState) DevicePlanState {
        var d: DevicePlanState = .{
            .count = st.count,
            .cache_slots = st.cache_slots,
            .active_lines = st.cache_slots,
            .pinned_slots = st.pinned_slots,
            .scratch_slots = st.scratch_slots,
            .admit_uses = st.admit_uses,
            .miss_count = 0,
            .tick = st.tick,
            .calls = st.calls,
            .hits = st.hits,
            .misses_total = st.misses,
            .scratch_misses = st.scratch_misses,
            .evictions = st.evictions,
            .dma_bytes = st.dma_bytes,
        };
        d.slot_of = st.slot_of;
        d.expert_in_slot = st.expert_in_slot;
        d.lru_stamp = st.lru_stamp;
        d.hit_count = st.hit_count;
        return d;
    }

    pub fn copyToHost(d: *const DevicePlanState, st: *CacheState) void {
        st.tick = d.tick;
        st.calls = d.calls;
        st.hits = d.hits;
        st.misses = d.misses_total;
        st.scratch_misses = d.scratch_misses;
        st.evictions = d.evictions;
        st.dma_bytes = d.dma_bytes;
        st.slot_of = d.slot_of;
        st.expert_in_slot = d.expert_in_slot;
        st.lru_stamp = d.lru_stamp;
        st.hit_count = d.hit_count;
    }
};

comptime {
    std.debug.assert(@sizeOf(DeviceLayout) == 40);
    std.debug.assert(@sizeOf(DeviceMiss) == 4);
    std.debug.assert(@offsetOf(DevicePlanState, "tick") == 32);
    std.debug.assert(@offsetOf(DevicePlanState, "slot_of") == 88);
    std.debug.assert(@offsetOf(DevicePlanState, "expert_in_slot") == 88 + max_experts * 4);
    std.debug.assert(@offsetOf(DevicePlanState, "lru_stamp") == 88 + max_experts * 8);
    std.debug.assert(@offsetOf(DevicePlanState, "hit_count") == 88 + max_experts * 16);
    std.debug.assert(@offsetOf(DevicePlanState, "misses") == 88 + max_experts * 20);
}

/// Parsed `TF_FITQ_EXPERT_LINES` setting: `fit` (auto-size to VRAM) or explicit resident line count per layer.
pub const LinesSetting = union(enum) {
    fit,
    fixed: u32,
};

/// Runtime offload configuration parsed from environment variables.
pub const Config = struct {
    enabled: bool = false,
    dplan_enabled: bool = false,
    dplan_explicit: bool = false,
    rate_guard_enabled: bool = false,
    rate_guard_explicit: bool = false,
    lines: LinesSetting = .fit,
    pin_override: ?u32 = null,
    scratch_slots: u32 = default_scratch_slots,
    admit_uses: u32 = default_admit_uses,
    profile_path: ?[]const u8 = null,
    profile_save_path: ?[]const u8 = null,
    log_per_layer: bool = false,
};

/// True when `TF_FITQ_EXPERT_OFFLOAD=1` is set in the environment.
pub fn enabled() bool {
    return sys.environment.read(bool, "TF_FITQ_EXPERT_OFFLOAD", false) catch false;
}

/// Parse `TF_FITQ_EXPERT_LINES`: null / blank / "fit" -> `.fit`, positive integer -> `.{ .fixed = n }`.
pub fn parseLines(raw: ?[]const u8) !LinesSetting {
    const s = std.mem.trim(u8, raw orelse return .fit, " \t\r\n");
    if (s.len == 0 or std.ascii.eqlIgnoreCase(s, "fit")) return .fit;
    const n = std.fmt.parseInt(u32, s, 10) catch return error.InvalidEnvironment;
    if (n == 0) return error.InvalidEnvironment;
    return .{ .fixed = n };
}

/// Read full Phase 1 offload configuration from environment variables.
pub fn readConfig() !Config {
    const on = try sys.environment.read(bool, "TF_FITQ_EXPERT_OFFLOAD", false);
    if (!on) return .{};
    const lines = try parseLines(sys.environment.rawText("TF_FITQ_EXPERT_LINES"));
    const pin_raw = sys.environment.rawText("TF_FITQ_EXPERT_PIN");
    const pin_override: ?u32 = if (pin_raw) |raw| blk: {
        const t = std.mem.trim(u8, raw, " \t\r\n");
        if (t.len == 0) break :blk null;
        break :blk std.fmt.parseInt(u32, t, 10) catch return error.InvalidEnvironment;
    } else null;
    const scratch_raw = try sys.environment.read(u32, "TF_FITQ_EXPERT_SCRATCH", default_scratch_slots);
    const scratch = std.math.clamp(scratch_raw, 1, max_scratch_slots);
    const dplan_explicit = trimNonEmpty(sys.environment.rawText("TF_FITQ_EXPERT_DPLAN")) != null;
    const dplan_on = try sys.environment.read(bool, "TF_FITQ_EXPERT_DPLAN", false);
    const rate_guard_explicit = trimNonEmpty(sys.environment.rawText("TF_FITQ_OFFLOAD_RATE_GUARD")) != null;
    const rate_guard_on = try sys.environment.read(bool, "TF_FITQ_OFFLOAD_RATE_GUARD", false);
    const log_layers = try sys.environment.read(bool, "TF_FITQ_EXPERT_LOG", false);
    const prof = trimNonEmpty(sys.environment.rawText("TF_FITQ_EXPERT_PROFILE"));
    const prof_save = trimNonEmpty(sys.environment.rawText("TF_FITQ_EXPERT_PROFILE_SAVE"));
    return .{
        .enabled = true,
        .dplan_enabled = dplan_on,
        .dplan_explicit = dplan_explicit,
        .rate_guard_enabled = rate_guard_on,
        .rate_guard_explicit = rate_guard_explicit,
        .lines = lines,
        .pin_override = pin_override,
        .scratch_slots = scratch,
        .admit_uses = default_admit_uses,
        .profile_path = prof,
        .profile_save_path = prof_save,
        .log_per_layer = log_layers,
    };
}

fn trimNonEmpty(raw: ?[]const u8) ?[]const u8 {
    const s = std.mem.trim(u8, raw orelse return null, " \t\r\n");
    return if (s.len == 0) null else s;
}

/// Strict `sm_120`-only gate: refuses `sm_121` (GB10 unified memory) and all non-`sm_120` or integrated GPUs.
pub fn checkGpu(sm: u32, integrated: bool) Error!void {
    if (sm == 121) {
        if (!builtin.is_test) std.log.err("fitq-offload: sm_120-only gate refused sm_121 (GB10 unified memory must never offload experts to host RAM)", .{});
        return error.FitqOffloadUnsupportedGpu;
    }
    if (sm != 120 or integrated) {
        if (!builtin.is_test) std.log.err("fitq-offload: sm_120-only gate refused GPU sm_{d} (integrated={any}); FITQ expert offload requires discrete sm_120 Blackwell", .{ sm, integrated });
        return error.FitqOffloadUnsupportedGpu;
    }
}

/// Query the current CUDA context's device and enforce the `sm_120`-only gate.
pub fn checkDevice(d: *const cuda.Driver) !void {
    var dev: cuda.abi.Device = 0;
    try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
    var major: c_int = 0;
    var minor: c_int = 0;
    var integrated: c_int = 0;
    try d.check(d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev), "cuDeviceGetAttribute(major)");
    try d.check(d.api.cuDeviceGetAttribute(&minor, .compute_capability_minor, dev), "cuDeviceGetAttribute(minor)");
    try d.check(d.api.cuDeviceGetAttribute(&integrated, .integrated, dev), "cuDeviceGetAttribute(integrated)");
    const sm: u32 = @intCast(major * 10 + minor);
    try checkGpu(sm, integrated != 0);
}

/// Relative byte layout of one expert packed contiguously inside a uniform 512B-aligned line:
/// `[ gate_up.w (512B) | gate_up.srow (16B) | gate_up.osign (16B) | down.w (512B) | down.srow (16B) | down.osign (16B) ]`.
pub const ExpertLayout = struct {
    gu_w_off: u32,
    gu_w_len: u32,
    gu_srow_off: u32,
    gu_srow_len: u32,
    gu_osign_off: u32,
    gu_osign_len: u32,
    dn_w_off: u32,
    dn_w_len: u32,
    dn_srow_off: u32,
    dn_srow_len: u32,
    dn_osign_off: u32,
    dn_osign_len: u32,
    /// Actual bytes transferred on a PCIe miss (<= line_bytes; saves 15-30% on mixed-code layers).
    copy_bytes: u32,

    pub fn compute(gu_w: usize, gu_srow: usize, gu_osign: usize, dn_w: usize, dn_srow: usize, dn_osign: usize) ExpertLayout {
        var pos: usize = 0;
        const gu_w_off = pos;
        pos = std.mem.alignForward(usize, pos + gu_w, 16);
        const gu_srow_off = pos;
        pos = std.mem.alignForward(usize, pos + gu_srow, 16);
        const gu_osign_off = pos;
        pos = std.mem.alignForward(usize, pos + gu_osign, line_align);
        const dn_w_off = pos;
        pos = std.mem.alignForward(usize, pos + dn_w, 16);
        const dn_srow_off = pos;
        pos = std.mem.alignForward(usize, pos + dn_srow, 16);
        const dn_osign_off = pos;
        pos = std.mem.alignForward(usize, pos + dn_osign, 16);
        return .{
            .gu_w_off = @intCast(gu_w_off),
            .gu_w_len = @intCast(gu_w),
            .gu_srow_off = @intCast(gu_srow_off),
            .gu_srow_len = @intCast(gu_srow),
            .gu_osign_off = @intCast(gu_osign_off),
            .gu_osign_len = @intCast(gu_osign),
            .dn_w_off = @intCast(dn_w_off),
            .dn_w_len = @intCast(dn_w),
            .dn_srow_off = @intCast(dn_srow_off),
            .dn_srow_len = @intCast(dn_srow),
            .dn_osign_off = @intCast(dn_osign_off),
            .dn_osign_len = @intCast(dn_osign),
            .copy_bytes = @intCast(pos),
        };
    }

    pub fn uniformLineBytes(layouts: []const ExpertLayout) usize {
        var max_b: usize = 0;
        for (layouts) |lo| max_b = @max(max_b, lo.copy_bytes);
        return std.mem.alignForward(usize, @max(max_b, line_align), line_align);
    }
};

/// Basalt-compatible `(layer, expert)` warm-pinning profile (`qwen4exp-40x256.prof` binary or text fallback).
pub const Profile = struct {
    pub const Pair = struct { layer: u16, expert: u16 };
    n_layers: u32,
    n_experts: u32,
    ranked: []Pair,

    pub fn deinit(self: *Profile, gpa: std.mem.Allocator) void {
        gpa.free(self.ranked);
        self.* = undefined;
    }

    /// Parse Basalt binary `.prof` (header `uint32[5] = {version, n_layers, n_experts, slots, n_ranked}` followed by
    /// `n_ranked` `uint16[2]` `(layer, expert)` pairs), or a plain-text fallback of `layer expert` lines.
    pub fn parseBytes(gpa: std.mem.Allocator, raw: []const u8, expect_layers: u32, expect_experts: u32) !Profile {
        if (raw.len >= 20) {
            const ver = std.mem.readInt(u32, raw[0..4], .little);
            const nl = std.mem.readInt(u32, raw[4..8], .little);
            const ne = std.mem.readInt(u32, raw[8..12], .little);
            const want = std.mem.readInt(u32, raw[12..16], .little);
            const n_ranked = std.mem.readInt(u32, raw[16..20], .little);
            if (ver >= 1 and ver <= 16 and nl == expect_layers and ne == expect_experts and n_ranked <= want) {
                const need = 20 + @as(usize, n_ranked) * 4;
                if (raw.len >= need) {
                    const out = try gpa.alloc(Pair, n_ranked);
                    errdefer gpa.free(out);
                    for (0..n_ranked) |i| {
                        const off = 20 + i * 4;
                        const l = std.mem.readInt(u16, raw[off..][0..2], .little);
                        const e = std.mem.readInt(u16, raw[off + 2 ..][0..2], .little);
                        if (l >= nl or e >= ne) return error.FitqOffloadBadProfile;
                        out[i] = .{ .layer = l, .expert = e };
                    }
                    return .{ .n_layers = nl, .n_experts = ne, .ranked = out };
                }
            }
        }
        // Text fallback: lines of "<layer> <expert>" (skipping '#' comments and blank lines).
        var list: std.ArrayList(Pair) = .empty;
        errdefer list.deinit(gpa);
        var lines = std.mem.splitScalar(u8, raw, '\n');
        while (lines.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (trimmed.len == 0 or trimmed[0] == '#') continue;
            var tok = std.mem.tokenizeAny(u8, trimmed, " \t,:");
            const l_s = tok.next() orelse return error.FitqOffloadBadProfile;
            const e_s = tok.next() orelse return error.FitqOffloadBadProfile;
            const l = std.fmt.parseInt(u16, l_s, 10) catch return error.FitqOffloadBadProfile;
            const e = std.fmt.parseInt(u16, e_s, 10) catch return error.FitqOffloadBadProfile;
            if (l >= expect_layers or e >= expect_experts) return error.FitqOffloadBadProfile;
            try list.append(gpa, .{ .layer = l, .expert = e });
        }
        if (list.items.len == 0) return error.FitqOffloadBadProfile;
        return .{ .n_layers = expect_layers, .n_experts = expect_experts, .ranked = try list.toOwnedSlice(gpa) };
    }

    /// Encode into Basalt binary `.prof` format (version 1).
    pub fn encodeBytes(gpa: std.mem.Allocator, n_layers: u32, n_experts: u32, pairs: []const Pair) ![]u8 {
        const slots: u32 = n_layers * n_experts;
        const n_ranked: u32 = @intCast(@min(pairs.len, slots));
        const buf = try gpa.alloc(u8, 20 + @as(usize, n_ranked) * 4);
        std.mem.writeInt(u32, buf[0..4], 1, .little);
        std.mem.writeInt(u32, buf[4..8], n_layers, .little);
        std.mem.writeInt(u32, buf[8..12], n_experts, .little);
        std.mem.writeInt(u32, buf[12..16], slots, .little);
        std.mem.writeInt(u32, buf[16..20], n_ranked, .little);
        for (pairs[0..n_ranked], 0..) |p, i| {
            const off = 20 + i * 4;
            std.mem.writeInt(u16, buf[off..][0..2], p.layer, .little);
            std.mem.writeInt(u16, buf[off + 2 ..][0..2], p.expert, .little);
        }
        return buf;
    }

    /// Extract this layer's expert warm-order (ranked experts first, then remaining experts in ascending ID order).
    pub fn layerOrder(self: ?*const Profile, layer: u32, count: usize, out: []u16) void {
        std.debug.assert(out.len == count);
        var seen: [max_experts]bool = @splat(false);
        var n: usize = 0;
        if (self) |p| {
            for (p.ranked) |pair| {
                if (pair.layer == layer and pair.expert < count and !seen[pair.expert]) {
                    seen[pair.expert] = true;
                    out[n] = pair.expert;
                    n += 1;
                }
            }
        }
        for (0..count) |e| {
            if (!seen[e]) {
                out[n] = @intCast(e);
                n += 1;
            }
        }
    }
};

/// Pure host-side per-layer LRU + warm-pinning + non-evicting `fetch_scratch` state (unit-testable without a GPU).
pub const CacheState = struct {
    count: u32,
    cache_slots: u32,
    pinned_slots: u32,
    scratch_slots: u32,
    admit_uses: u32,
    tick: u64 = 0,
    slot_of: [max_experts]i32 = @splat(-1),
    expert_in_slot: [max_experts]i32 = @splat(-1),
    lru_stamp: [max_experts]u64 = @splat(0),
    hit_count: [max_experts]u32 = @splat(0),
    // Telemetry counters
    calls: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    scratch_misses: u64 = 0,
    evictions: u64 = 0,
    wave_calls: u64 = 0,
    dma_bytes: u64 = 0,
    dma_ns: u64 = 0,

    pub const Placement = struct {
        expert: u16,
        slot: u16,
    };

    pub fn init(count: u32, cache_slots: u32, pinned_slots: u32, scratch_slots: u32, admit_uses: u32) CacheState {
        const cs = @min(cache_slots, count);
        const ps = @min(pinned_slots, cs);
        return .{
            .count = count,
            .cache_slots = cs,
            .pinned_slots = ps,
            .scratch_slots = @min(scratch_slots, max_scratch_slots),
            .admit_uses = @max(1, admit_uses),
        };
    }

    /// Seed slots `0..cache_slots-1` from warm ordering `order[0..count]`.
    pub fn seedWarm(st: *CacheState, order: []const u16) void {
        st.tick = 1;
        for (0..st.cache_slots) |s| {
            const e = order[s];
            st.slot_of[e] = @intCast(s);
            st.expert_in_slot[s] = e;
            st.lru_stamp[s] = st.tick;
        }
    }

    /// Resolve a batch of unique routed experts `needed` fitting within `cache_slots + scratch_slots`.
    /// Appends required `(expert, slot)` DMAs into `dmas_out` and returns the slice of DMAs to issue.
    pub fn planBatch(st: *CacheState, needed: []const u16, dmas_out: []Placement) []Placement {
        st.calls += 1;
        var active: [max_experts]bool = @splat(false);
        for (needed) |e| active[e] = true;

        var n_dma: usize = 0;
        var scratch_used: u32 = 0;

        for (needed) |e| {
            st.hit_count[e] +|= 1;
            const cur = st.slot_of[e];
            if (cur >= 0) {
                st.hits += 1;
                st.tick += 1;
                st.lru_stamp[@intCast(cur)] = st.tick;
                continue;
            }
            st.misses += 1;
            const cold = st.hit_count[e] < st.admit_uses;
            if (cold and scratch_used < st.scratch_slots) {
                const s: u16 = @intCast(st.cache_slots + scratch_used);
                scratch_used += 1;
                st.scratch_misses += 1;
                dmas_out[n_dma] = .{ .expert = e, .slot = s };
                n_dma += 1;
                continue;
            }
            // Admit into an unpinned LRU victim slot that is not active in this call.
            if (st.findVictim(&active)) |victim| {
                const old = st.expert_in_slot[victim];
                if (old >= 0) {
                    st.slot_of[@intCast(old)] = -1;
                    st.evictions += 1;
                }
                st.slot_of[e] = @intCast(victim);
                st.expert_in_slot[victim] = e;
                st.tick += 1;
                st.lru_stamp[victim] = st.tick;
                dmas_out[n_dma] = .{ .expert = e, .slot = @intCast(victim) };
                n_dma += 1;
            } else {
                // Fallback: all unpinned slots are active in this call; use a fetch_scratch slot.
                std.debug.assert(scratch_used < st.scratch_slots);
                const s: u16 = @intCast(st.cache_slots + scratch_used);
                scratch_used += 1;
                st.scratch_misses += 1;
                dmas_out[n_dma] = .{ .expert = e, .slot = s };
                n_dma += 1;
            }
        }
        return dmas_out[0..n_dma];
    }

    fn findVictim(st: *const CacheState, active: *const [max_experts]bool) ?usize {
        var best: ?usize = null;
        var best_stamp: u64 = std.math.maxInt(u64);
        var s: usize = st.pinned_slots;
        while (s < st.cache_slots) : (s += 1) {
            const occ = st.expert_in_slot[s];
            if (occ >= 0 and active[@intCast(occ)]) continue;
            if (occ < 0) return s;
            if (st.lru_stamp[s] < best_stamp) {
                best_stamp = st.lru_stamp[s];
                best = s;
            }
        }
        return best;
    }
};

/// Estimate `L_active` per layer for `TF_FITQ_EXPERT_LINES=fit` from current GPU free/total VRAM.
pub fn fitCacheSlots(free_bytes: usize, total_bytes: usize, n_layers: usize, line_bytes: usize, count: u32, scratch_slots: u32) u32 {
    if (n_layers == 0 or line_bytes == 0) return @min(count, min_cache_slots);
    // Reserve ~6.0 GiB for dense/attn/GDN/head/DFlash2/workspace + KV headroom (2 GiB on <=16 GB, 3.5 GiB on <=24 GB, 6 GiB on 32 GB+).
    const gib: usize = 1 << 30;
    const kv_reserve: usize = if (total_bytes <= 17 * gib)
        2 * gib
    else if (total_bytes <= 25 * gib)
        3584 << 20
    else
        6 * gib;
    const dense_est: usize = 6 * gib;
    const budget_from_total = total_bytes -| (dense_est + kv_reserve);
    const budget_from_free = free_bytes -| kv_reserve;
    const budget = @min(budget_from_total, budget_from_free);
    const total_slots_per_layer = budget / (n_layers * line_bytes);
    const cache_s = total_slots_per_layer -| scratch_slots;
    return @intCast(std.math.clamp(cache_s, min_cache_slots, count));
}

/// Shared offload resources across all layers of one FITQ engine: dedicated `dma_stream`, events, staging buffers, profile.
pub const Pool = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    io: std.Io,
    cfg: Config,
    n_layers: u32,
    n_experts: u32,
    dma_stream: cuda.Stream,
    dma_done: cuda.Event,
    picks_ready: cuda.Event,
    repack_dev: ?cuda.DeviceBuffer = null,
    picks_host: ?cuda.HostBuffer = null,
    picks_wave_host: ?cuda.HostBuffer = null,
    picks_wave_dev: ?cuda.DeviceBuffer = null,
    profile: ?Profile = null,
    resolved_cache_slots: ?u32 = null,
    resolved_pinned_slots: ?u32 = null,
    dplan_mod: ?cuda.Module = null,
    dplan_fn: ?cuda.Function = null,
    dcopy_fn: ?cuda.Function = null,
    flushed: bool = false,
    layers: std.ArrayList(*Layer) = .empty,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, io: std.Io, cfg: Config, n_layers: u32, n_experts: u32) !*Pool {
        try checkDevice(d);
        const p = try gpa.create(Pool);
        errdefer gpa.destroy(p);
        var dma_stream = try cuda.Stream.init(d, true);
        errdefer dma_stream.deinit();
        var dma_done = try cuda.Event.init(d, false);
        errdefer dma_done.deinit();
        var picks_ready = try cuda.Event.init(d, false);
        errdefer picks_ready.deinit();

        var dplan_mod: ?cuda.Module = null;
        var dplan_fn: ?cuda.Function = null;
        var dcopy_fn: ?cuda.Function = null;
        errdefer if (dplan_mod) |*m| m.unload();
        if (cfg.dplan_enabled and cuda.kernels.fitq_dplan.len > 0) {
            var m = try cuda.Module.load(d, cuda.kernels.fitq_dplan);
            errdefer m.unload();
            dplan_fn = try m.function("fn_fitq_dplan");
            dcopy_fn = try m.function("fn_fitq_dcopy");
            dplan_mod = m;
        }

        var profile: ?Profile = null;
        errdefer if (profile) |*pr| pr.deinit(gpa);
        if (cfg.profile_path) |path| {
            const raw = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(16 << 20)) catch |err| {
                std.log.err("fitq-offload: failed to read --expert-profile '{s}': {t}", .{ path, err });
                return error.FitqOffloadBadProfile;
            };
            defer gpa.free(raw);
            profile = try Profile.parseBytes(gpa, raw, n_layers, n_experts);
            std.log.info("fitq-offload: loaded expert profile '{s}' ({d} ranked pairs for {d}x{d})", .{ path, profile.?.ranked.len, n_layers, n_experts });
        }

        p.* = .{
            .gpa = gpa,
            .d = d,
            .io = io,
            .cfg = cfg,
            .n_layers = n_layers,
            .n_experts = n_experts,
            .dma_stream = dma_stream,
            .dma_done = dma_done,
            .picks_ready = picks_ready,
            .profile = profile,
            .dplan_mod = dplan_mod,
            .dplan_fn = dplan_fn,
            .dcopy_fn = dcopy_fn,
        };
        return p;
    }

    /// True when Phase 2 device-side LRU (`fn_fitq_dplan` + `fn_fitq_dcopy`) is active and guaranteed
    /// to fit all unique experts for `rows` tokens without overflowing unpinned+scratch or `max_dplan_misses`.
    pub fn canDplan(p: *const Pool, rows: usize, slots: usize) bool {
        if (!p.cfg.dplan_enabled or p.dplan_fn == null or p.dcopy_fn == null) return false;
        const cs = p.resolved_cache_slots orelse return false;
        const ps = p.resolved_pinned_slots orelse return false;
        const topk: usize = if (slots > 1) slots - 1 else slots;
        return canDplanCounts(rows, topk, p.n_experts, cs, ps, p.cfg.scratch_slots);
    }

    pub fn dplanActive(p: *const Pool) bool {
        return p.cfg.dplan_enabled and p.dplan_fn != null and p.dcopy_fn != null;
    }

    /// Gate Phase 2 dplan and rate_guard to plain-only by default when DFlash2/drafting is active,
    /// preserving exact Phase 1 behavior for default DFlash2 offload presets unless explicitly opted in.
    pub fn applyDrafterGate(p: *Pool, drafting_active: bool) void {
        applyDrafterGateConfig(&p.cfg, drafting_active);
    }

    /// Free load-time temporary repack buffer after all layers finish loading.
    pub fn finishLoad(p: *Pool) void {
        if (p.repack_dev) |*b| {
            b.free();
            p.repack_dev = null;
        }
    }

    /// Log telemetry summary and optionally save learned Basalt profile before layers are freed. Idempotent.
    pub fn flushTelemetryAndSave(p: *Pool) void {
        if (p.flushed) return;
        p.flushed = true;
        for (p.layers.items) |l| {
            if (p.dplanActive() and l.dplan_state_dev != null) l.syncTelemetryFromDevice();
        }
        p.logTelemetry();
        if (p.cfg.profile_save_path) |save_path| {
            p.saveProfile(save_path) catch |err| {
                std.log.warn("fitq-offload: failed to save expert profile '{s}': {t}", .{ save_path, err });
            };
        }
        p.layers.clearRetainingCapacity();
    }

    pub fn deinit(p: *Pool) void {
        p.flushTelemetryAndSave();
        p.finishLoad();
        if (p.dplan_mod) |*m| {
            m.unload();
            p.dplan_mod = null;
        }
        p.dplan_fn = null;
        p.dcopy_fn = null;
        if (p.picks_host) |*b| b.free();
        if (p.picks_wave_host) |*b| b.free();
        if (p.picks_wave_dev) |*b| b.free();
        p.picks_ready.deinit();
        p.dma_done.deinit();
        p.dma_stream.deinit();
        if (p.profile) |*pr| pr.deinit(p.gpa);
        p.layers.deinit(p.gpa);
        p.gpa.destroy(p);
    }

    fn ensurePicks(p: *Pool, pairs: usize) ![]i32 {
        const need = @max(pairs, 64) * @sizeOf(i32);
        if (p.picks_host == null or p.picks_host.?.bytes.len < need) {
            if (p.picks_host) |*old| old.free();
            p.picks_host = try cuda.HostBuffer.alloc(p.d, std.mem.alignForward(usize, need, 4096));
        }
        const raw = p.picks_host.?.bytes[0 .. pairs * @sizeOf(i32)];
        return @alignCast(std.mem.bytesAsSlice(i32, raw));
    }

    fn ensureWavePicks(p: *Pool, pairs: usize) !struct { host: []i32, dev: u64 } {
        const need = @max(pairs, 64) * @sizeOf(i32);
        const alloc_bytes = std.mem.alignForward(usize, need, 4096);
        if (p.picks_wave_host == null or p.picks_wave_host.?.bytes.len < need) {
            if (p.picks_wave_host) |*old| old.free();
            p.picks_wave_host = try cuda.HostBuffer.alloc(p.d, alloc_bytes);
        }
        if (p.picks_wave_dev == null or p.picks_wave_dev.?.len < need) {
            if (p.picks_wave_dev) |*old| old.free();
            p.picks_wave_dev = try cuda.DeviceBuffer.alloc(p.d, alloc_bytes);
        }
        const raw = p.picks_wave_host.?.bytes[0 .. pairs * @sizeOf(i32)];
        return .{ .host = @alignCast(std.mem.bytesAsSlice(i32, raw)), .dev = p.picks_wave_dev.?.ptr };
    }

    fn logTelemetry(p: *const Pool) void {
        if (p.layers.items.len == 0) return;
        var total_calls: u64 = 0;
        var total_hits: u64 = 0;
        var total_misses: u64 = 0;
        var total_scratch: u64 = 0;
        var total_evictions: u64 = 0;
        var total_waves: u64 = 0;
        var total_dma_bytes: u64 = 0;
        var total_dma_ns: u64 = 0;
        for (p.layers.items) |l| {
            const st = &l.state;
            total_calls += st.calls;
            total_hits += st.hits;
            total_misses += st.misses;
            total_scratch += st.scratch_misses;
            total_evictions += st.evictions;
            total_waves += st.wave_calls;
            total_dma_bytes += st.dma_bytes;
            total_dma_ns += st.dma_ns;
            if (p.cfg.log_per_layer and st.calls > 0) {
                const tot = st.hits + st.misses;
                const hr: f64 = if (tot > 0) @as(f64, @floatFromInt(st.hits)) * 100.0 / @as(f64, @floatFromInt(tot)) else 100.0;
                const dma_ms: f64 = @as(f64, @floatFromInt(st.dma_ns)) / 1e6;
                std.log.info("fitq-offload L{d}: calls={d} hits={d} misses={d} ({d:.1}% hit) scratch={d} evict={d} dma={d:.1}MiB dma_ms={d:.2}", .{
                    l.layer_idx, st.calls, st.hits, st.misses, hr, st.scratch_misses, st.evictions,
                    @as(f64, @floatFromInt(st.dma_bytes)) / (1024.0 * 1024.0), dma_ms,
                });
            }
        }
        const tot = total_hits + total_misses;
        const hr: f64 = if (tot > 0) @as(f64, @floatFromInt(total_hits)) * 100.0 / @as(f64, @floatFromInt(tot)) else 100.0;
        const dma_gib: f64 = @as(f64, @floatFromInt(total_dma_bytes)) / (1024.0 * 1024.0 * 1024.0);
        const dma_ms: f64 = @as(f64, @floatFromInt(total_dma_ns)) / 1e6;
        const l0 = p.layers.items[0];
        std.log.info("fitq-offload summary: layers={d} cache={d}/{d} pin={d} scratch={d} calls={d} hits={d} misses={d} hit_rate={d:.2}% scratch_misses={d} evictions={d} wave_calls={d} dma={d:.3}GiB dma_ms={d:.2}", .{
            p.layers.items.len, l0.state.cache_slots, l0.state.count, l0.state.pinned_slots, l0.state.scratch_slots,
            total_calls, total_hits, total_misses, hr, total_scratch, total_evictions, total_waves, dma_gib, dma_ms,
        });
    }

    fn saveProfile(p: *const Pool, path: []const u8) !void {
        const Item = struct { layer: u16, expert: u16, heat: u32, resident: bool };
        const total = @as(usize, p.n_layers) * @as(usize, p.n_experts);
        const items = try p.gpa.alloc(Item, total);
        defer p.gpa.free(items);
        var idx: usize = 0;
        for (p.layers.items) |l| {
            for (0..l.state.count) |e| {
                if (idx >= total) break;
                items[idx] = .{
                    .layer = @intCast(l.layer_idx),
                    .expert = @intCast(e),
                    .heat = l.state.hit_count[e],
                    .resident = l.state.slot_of[e] >= 0,
                };
                idx += 1;
            }
        }
        std.mem.sort(Item, items[0..idx], {}, struct {
            fn lessThan(_: void, a: Item, b: Item) bool {
                if (a.heat != b.heat) return a.heat > b.heat;
                if (a.resident != b.resident) return a.resident;
                if (a.layer != b.layer) return a.layer < b.layer;
                return a.expert < b.expert;
            }
        }.lessThan);
        const pairs = try p.gpa.alloc(Profile.Pair, idx);
        defer p.gpa.free(pairs);
        for (items[0..idx], pairs) |it, *pr| pr.* = .{ .layer = it.layer, .expert = it.expert };
        const bytes = try Profile.encodeBytes(p.gpa, p.n_layers, p.n_experts, pairs);
        defer p.gpa.free(bytes);
        var file = try std.Io.Dir.cwd().createFile(p.io, path, .{ .truncate = true });
        defer file.close(p.io);
        try file.writeStreamingAll(p.io, bytes);
        std.log.info("fitq-offload: saved expert profile '{s}' ({d} pairs)", .{ path, pairs.len });
    }
};

/// Pure host-testable check for whether `fn_fitq_dplan` can plan all unique experts of `rows` tokens
/// without overflowing `max_dplan_misses` or `(cache_slots - pinned_slots) + scratch_slots`.
/// Apply the plain-only default gate to a Config when DFlash2/drafting is active.
pub fn applyDrafterGateConfig(cfg: *Config, drafting_active: bool) void {
    if (!drafting_active) return;
    if (!cfg.dplan_explicit) cfg.dplan_enabled = false;
    if (!cfg.rate_guard_explicit) cfg.rate_guard_enabled = false;
}

pub fn canDplanCounts(rows: usize, topk: usize, count: u32, cache_slots: u32, pinned_slots: u32, scratch_slots: u32) bool {
    if (rows == 0 or topk == 0) return false;
    const max_unique = @min(@as(usize, count), rows * topk);
    if (max_unique > max_dplan_misses) return false;
    const avail: usize = @as(usize, cache_slots -| pinned_slots) + @as(usize, scratch_slots);
    return max_unique <= avail;
}

/// Per-layer offload state: pinned host bank, VRAM cache + scratch buffer, pinned `moe.W` host mirror, LRU state,
/// and Phase 2 device-side LRU state (`dplan_state_dev`, `dplan_layouts_dev`, `host_bank_dev`).
pub const Layer = struct {
    gpa: std.mem.Allocator,
    pool: *Pool,
    layer_idx: u32,
    count: u32,
    line_bytes: usize,
    layouts: []ExpertLayout,
    host_bank: cuda.HostBuffer,
    host_bank_dev: u64 = 0,
    cache_buf: cuda.DeviceBuffer,
    ws_host: cuda.HostBuffer,
    dplan_state_dev: ?cuda.DeviceBuffer = null,
    dplan_layouts_dev: ?cuda.DeviceBuffer = null,
    device_dirty: bool = false,
    compute_done: cuda.Event,
    has_compute_done: bool = false,
    state: CacheState,

    pub fn deinit(o: *Layer) void {
        if (o.dplan_state_dev) |*b| b.free();
        if (o.dplan_layouts_dev) |*b| b.free();
        o.compute_done.deinit();
        o.ws_host.free();
        o.cache_buf.free();
        o.host_bank.free();
        o.gpa.free(o.layouts);
        o.gpa.destroy(o);
    }

    fn syncToDevice(o: *Layer, s: cuda.Stream) !void {
        const dev = o.dplan_state_dev orelse return;
        const host_st = DevicePlanState.fromHost(&o.state);
        try o.pool.d.check(o.pool.d.api.cuMemcpyHtoDAsync_v2(dev.ptr, std.mem.asBytes(&host_st).ptr, @sizeOf(DevicePlanState), s.handle), "cuMemcpyHtoDAsync(dplan.state)");
        try s.synchronize();
        o.device_dirty = false;
    }

    fn syncFromDevice(o: *Layer, s: cuda.Stream) !void {
        const dev = o.dplan_state_dev orelse return;
        try s.synchronize();
        var host_st: DevicePlanState = undefined;
        try o.pool.d.check(o.pool.d.api.cuMemcpyDtoH_v2(std.mem.asBytes(&host_st).ptr, dev.ptr, @sizeOf(DevicePlanState)), "cuMemcpyDtoH(dplan.state)");
        host_st.copyToHost(&o.state);
        // Rebuild host `ws_host` mirror for every resident expert so subsequent host-planned waves have exact pointers.
        for (0..o.count) |e| {
            const slot = o.state.slot_of[e];
            if (slot >= 0) o.bindSlot(e, @intCast(slot));
        }
        o.device_dirty = false;
    }

    fn syncTelemetryFromDevice(o: *Layer) void {
        const dev = o.dplan_state_dev orelse return;
        var host_st: DevicePlanState = undefined;
        o.pool.d.check(o.pool.d.api.cuMemcpyDtoH_v2(std.mem.asBytes(&host_st).ptr, dev.ptr, @sizeOf(DevicePlanState)), "cuMemcpyDtoH(dplan.telemetry)") catch return;
        host_st.copyToHost(&o.state);
        o.device_dirty = false;
    }

    fn wsSlice(o: *Layer) []moe.W {
        return @alignCast(std.mem.bytesAsSlice(moe.W, o.ws_host.bytes[0 .. 2 * @as(usize, o.count) * @sizeOf(moe.W)]));
    }

    /// Update host `moe.W` pointers for expert `e` to point at VRAM `slot`.
    fn bindSlot(o: *Layer, e: usize, slot: usize) void {
        const ws = o.wsSlice();
        const lo = o.layouts[e];
        const va = o.cache_buf.ptr + slot * o.line_bytes;
        ws[e].w = va + lo.gu_w_off;
        ws[e].srow = va + lo.gu_srow_off;
        ws[e].osign = if (lo.gu_osign_len > 0) va + lo.gu_osign_off else 0;
        const dn = @as(usize, o.count) + e;
        ws[dn].w = va + lo.dn_w_off;
        ws[dn].srow = va + lo.dn_srow_off;
        ws[dn].osign = if (lo.dn_osign_len > 0) va + lo.dn_osign_off else 0;
    }

    /// Issue async HtoD DMA of expert `e` into VRAM `slot` on `pool.dma_stream` and update `ws_host[e]`.
    fn queueDma(o: *Layer, e: usize, slot: usize) !void {
        const lo = o.layouts[e];
        const dst = o.cache_buf.ptr + slot * o.line_bytes;
        const src = o.host_bank.bytes.ptr + e * o.line_bytes;
        try o.pool.d.check(o.pool.d.api.cuMemcpyHtoDAsync_v2(dst, src, lo.copy_bytes, o.pool.dma_stream.handle), "cuMemcpyHtoDAsync(expert)");
        o.bindSlot(e, slot);
        o.state.dma_bytes += lo.copy_bytes;
    }

    /// Execute one routed-expert layer invocation: Phase 2 device-side LRU (`fn_fitq_dplan` + `fn_fitq_dcopy`)
    /// when `canDplan(n, slots)` holds (0 host sync, 100% CUDA-graph capturable), or Phase 1 host-planned /
    /// wave-streaming fallback for large prefill chunks or when `TF_FITQ_EXPERT_DPLAN=0`.
    pub fn runWith(o: *Layer, s: cuda.Stream, router: cuda.grouped.Router, l: *const fitq_experts.Layer, x: u64, n: usize, picks: u64, plan: cuda.grouped.Plan, y: u64, xin_ready: bool, y_bf16: bool) !void {
        const p = o.pool;
        const lay = l.owned.layer;
        const pairs = n * l.kit.slots;

        // Phase 2 in-graph fast path: fn_fitq_dplan (1 warp) + fn_fitq_dcopy (64 CTAs, early-exit on hits) + execDirect.
        if (p.canDplan(n, l.kit.slots) and o.dplan_state_dev != null and o.dplan_layouts_dev != null and o.host_bank_dev != 0) {
            const st_dev = o.dplan_state_dev.?.ptr;
            const lo_dev = o.dplan_layouts_dev.?.ptr;
            var dplan_args: cuda.launch.Args = .{};
            dplan_args.add(st_dev);
            dplan_args.add(lo_dev);
            dplan_args.add(lay.gu.w);
            dplan_args.add(lay.dn.w);
            dplan_args.add(o.cache_buf.ptr);
            dplan_args.add(picks);
            dplan_args.add(@as(i32, @intCast(pairs)));
            dplan_args.add(@as(i32, @intCast(o.count)));
            dplan_args.add(@as(u64, o.line_bytes));
            try cuda.launch.launch(p.dplan_fn.?, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &dplan_args);

            var dcopy_args: cuda.launch.Args = .{};
            dcopy_args.add(st_dev);
            dcopy_args.add(lo_dev);
            dcopy_args.add(o.host_bank_dev);
            dcopy_args.add(o.cache_buf.ptr);
            dcopy_args.add(@as(u64, o.line_bytes));
            try cuda.launch.launch(p.dcopy_fn.?, .{ .grid = .{ .x = 128, .y = 1, .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &dcopy_args);

            try execDirect(s, router, l, x, n, picks, plan, y, xin_ready, y_bf16);
            o.device_dirty = true;
            return;
        }

        // Eager / wave-streaming fallback: always sync device-side LRU state back to host first,
        // because CUDA graph replays mutate `dplan_state_dev` on the GPU without invoking `runWith` on CPU.
        if (p.dplanActive() and o.dplan_state_dev != null) try o.syncFromDevice(s);
        const picks_host = try p.ensurePicks(pairs);

        // 1. Copy routed expert picks to pinned host buffer and synchronize.
        try p.d.check(p.d.api.cuMemcpyDtoHAsync_v2(picks_host.ptr, picks, pairs * @sizeOf(i32), s.handle), "cuMemcpyDtoHAsync(picks)");
        try p.picks_ready.record(s);
        try p.picks_ready.synchronize();

        // 2. Deduplicate routed expert IDs (0 <= e < count).
        var seen: [max_experts]bool = @splat(false);
        var needed_buf: [max_experts]u16 = undefined;
        var num_needed: usize = 0;
        const count_i: i32 = @intCast(o.count);
        for (picks_host) |raw_e| {
            if (raw_e < 0 or raw_e >= count_i) continue;
            const e: usize = @intCast(raw_e);
            if (!seen[e]) {
                seen[e] = true;
                needed_buf[num_needed] = @intCast(e);
                num_needed += 1;
            }
        }
        const needed = needed_buf[0..num_needed];
        if (num_needed == 0) {
            return execDirect(s, router, l, x, n, picks, plan, y, xin_ready, y_bf16);
        }

        // 3. Fast path: all misses in this call fit in (evictable unpinned cache slots + scratch_slots).
        var misses_in_call: usize = 0;
        for (needed) |e| {
            if (o.state.slot_of[e] < 0) misses_in_call += 1;
        }
        var evictable_in_call: usize = 0;
        var slot_i: usize = o.state.pinned_slots;
        while (slot_i < o.state.cache_slots) : (slot_i += 1) {
            const occ = o.state.expert_in_slot[slot_i];
            if (occ < 0 or !seen[@intCast(occ)]) evictable_in_call += 1;
        }
        if (misses_in_call <= evictable_in_call + o.state.scratch_slots) {
            var dma_buf: [max_experts]CacheState.Placement = undefined;
            const dmas = o.state.planBatch(needed, &dma_buf);
            if (dmas.len > 0) {
                const t0 = pipe_mod.nowNs();
                if (o.has_compute_done) try p.dma_stream.wait(o.compute_done);
                for (dmas) |mv| try o.queueDma(mv.expert, mv.slot);
                const w_bytes = 2 * @as(usize, o.count) * @sizeOf(moe.W);
                try p.d.check(p.d.api.cuMemcpyHtoDAsync_v2(l.owned.buf.ptr, o.ws_host.bytes.ptr, w_bytes, p.dma_stream.handle), "cuMemcpyHtoDAsync(moe.W)");
                try p.dma_done.record(p.dma_stream);
                try s.wait(p.dma_done);
                o.state.dma_ns += pipe_mod.nowNs() - t0;
            }
            try execDirect(s, router, l, x, n, picks, plan, y, xin_ready, y_bf16);
            try o.compute_done.record(s);
            o.has_compute_done = true;
            if (p.dplanActive() and o.dplan_state_dev != null) try o.syncToDevice(s);
            return;
        }

        // 4. Wave-streaming path (e.g. large prefill chunk hitting > cache_slots + scratch_slots experts):
        //    Wave 0 runs all currently resident experts (0 DMA); subsequent waves stream missing experts
        //    through unpinned + scratch slots while keeping pinned warm experts intact.
        o.state.calls += 1;
        o.state.wave_calls += 1;
        const wave_picks = try p.ensureWavePicks(pairs);
        var resident_mask: [max_experts]bool = @splat(false);
        var miss_buf: [max_experts]u16 = undefined;
        var num_miss: usize = 0;
        var has_resident = false;
        for (needed) |e| {
            o.state.hit_count[e] +|= 1;
            const cur = o.state.slot_of[e];
            if (cur >= 0) {
                o.state.hits += 1;
                o.state.tick += 1;
                o.state.lru_stamp[@intCast(cur)] = o.state.tick;
                resident_mask[e] = true;
                has_resident = true;
            } else {
                o.state.misses += 1;
                miss_buf[num_miss] = e;
                num_miss += 1;
            }
        }

        var wave_idx: usize = 0;
        if (has_resident) {
            maskPicks(picks_host, wave_picks.host, &resident_mask, count_i);
            try p.d.check(p.d.api.cuMemcpyHtoDAsync_v2(wave_picks.dev, wave_picks.host.ptr, pairs * @sizeOf(i32), s.handle), "cuMemcpyHtoDAsync(wave0)");
            try execDirect(s, router, l, x, n, wave_picks.dev, plan, y, xin_ready, y_bf16);
            try o.compute_done.record(s);
            o.has_compute_done = true;
            if (num_miss > 0) try s.synchronize();
            wave_idx += 1;
        }

        const unpinned = o.state.cache_slots - o.state.pinned_slots;
        const wave_cap: usize = @max(1, @as(usize, unpinned) + @as(usize, o.state.scratch_slots));
        var offset: usize = 0;
        while (offset < num_miss) {
            const end = @min(offset + wave_cap, num_miss);
            const chunk = miss_buf[offset..end];
            var wave_mask: [max_experts]bool = @splat(false);
            const t0 = pipe_mod.nowNs();
            if (o.has_compute_done) try p.dma_stream.wait(o.compute_done);

            for (chunk, 0..) |e, j| {
                wave_mask[e] = true;
                const slot: usize = if (j < o.state.scratch_slots)
                    o.state.cache_slots + j
                else blk: {
                    const u_idx = j - o.state.scratch_slots;
                    const s_idx = o.state.pinned_slots + u_idx;
                    const old = o.state.expert_in_slot[s_idx];
                    if (old >= 0) {
                        o.state.slot_of[@intCast(old)] = -1;
                        o.state.evictions += 1;
                    }
                    o.state.slot_of[e] = @intCast(s_idx);
                    o.state.expert_in_slot[s_idx] = e;
                    o.state.tick += 1;
                    o.state.lru_stamp[s_idx] = o.state.tick;
                    break :blk s_idx;
                };
                try o.queueDma(e, slot);
            }
            const w_bytes = 2 * @as(usize, o.count) * @sizeOf(moe.W);
            try p.d.check(p.d.api.cuMemcpyHtoDAsync_v2(l.owned.buf.ptr, o.ws_host.bytes.ptr, w_bytes, p.dma_stream.handle), "cuMemcpyHtoDAsync(wave.W)");
            try p.dma_done.record(p.dma_stream);
            try s.wait(p.dma_done);
            o.state.dma_ns += pipe_mod.nowNs() - t0;

            maskPicks(picks_host, wave_picks.host, &wave_mask, count_i);
            try p.d.check(p.d.api.cuMemcpyHtoDAsync_v2(wave_picks.dev, wave_picks.host.ptr, pairs * @sizeOf(i32), s.handle), "cuMemcpyHtoDAsync(wave.picks)");
            try execDirect(s, router, l, x, n, wave_picks.dev, plan, y, (wave_idx == 0) and xin_ready, y_bf16);
            try o.compute_done.record(s);
            o.has_compute_done = true;
            // Synchronize before mutating `wave_picks.host` for the next wave.
            if (end < num_miss) try s.synchronize();
            wave_idx += 1;
            offset = end;
        }
        if (p.dplanActive() and o.dplan_state_dev != null) try o.syncToDevice(s);
    }
};

fn maskPicks(src: []const i32, dst: []i32, mask: *const [max_experts]bool, skip_id: i32) void {
    for (src, dst) |v, *d| {
        if (v >= 0 and v < skip_id and mask[@intCast(v)]) {
            d.* = v;
        } else {
            d.* = skip_id;
        }
    }
}

fn execDirect(s: cuda.Stream, router: cuda.grouped.Router, l: *const fitq_experts.Layer, x: u64, n: usize, picks: u64, plan: cuda.grouped.Plan, y: u64, xin_ready: bool, y_bf16: bool) !void {
    const lay = l.owned.layer;
    const t = moe.capTileForSmem(moe.tileFor(lay, n, l.kit.slots), l.kit.fq.smem_optin);
    if (!moe.plansItself(lay, n, l.kit.slots)) try router.route(s, picks, n * l.kit.slots, lay.experts + 1, t, plan);
    var c: moe.Call = .{ .x = x, .ldx = lay.dims, .rows = @intCast(n), .topk = l.kit.slots - 1, .picks = picks, .plan = plan, .y = y, .ldy = lay.dims };
    c.xin_ready = xin_ready;
    c.y_bf16 = y_bf16;
    try l.kit.experts.run(l.kit.fq, s, lay, if (l.kit.work) |*w| w else return error.FitqExpertsUnprepared, c);
}

fn expertName(buf: []u8, prefix: []const u8, e: usize, part: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}.experts.{d}.{s}", .{ prefix, e, part });
}

/// Load one FITQ routed-expert layer into pinned host RAM + per-layer VRAM LRU cache + Basalt warm-pinning.
pub fn loadLayer(
    gpa: std.mem.Allocator,
    u: *fm.Uploads,
    kit: *const fitq_experts.Kit,
    pool: *Pool,
    store: anytype,
    prefix: []const u8,
    layer_idx: u32,
    count: usize,
    width: usize,
    dims: usize,
    own: fitq_experts.Owned,
) !fitq_experts.Layer {
    if (own.stride != 1 or own.count != count or count > max_experts) return error.FitqOffloadUnsupportedTp;
    try fitq_experts.admit(store, prefix, count, width, dims);

    // 1. Compute contiguous per-expert layouts and uniform 512B-aligned line_bytes.
    const layouts = try gpa.alloc(ExpertLayout, count);
    errdefer gpa.free(layouts);
    var buf: [256]u8 = undefined;
    for (0..count) |e| {
        const gu_a = try fm.admit(store, try expertName(&buf, prefix, e, "gate_up"), 2 * width, dims);
        const dn_a = try fm.admit(store, try expertName(&buf, prefix, e, "down"), dims, width);
        const gu_w = try fq.layout(gu_a.code, @intCast(2 * width), @intCast(dims));
        const dn_w = try fq.layout(dn_a.code, @intCast(dims), @intCast(width));
        layouts[e] = ExpertLayout.compute(gu_w, gu_a.r.parts.s_row.len, gu_a.r.parts.out_signs.len, dn_w, dn_a.r.parts.s_row.len, dn_a.r.parts.out_signs.len);
    }
    const line_bytes = ExpertLayout.uniformLineBytes(layouts);

    // 2. Allocate pinned host-RAM backing for all experts in this layer (device-mapped for Phase 2 fn_fitq_dcopy).
    const use_dplan = pool.dplanActive();
    var host_bank = if (use_dplan)
        try cuda.HostBuffer.allocMapped(u.d, count * line_bytes)
    else
        try cuda.HostBuffer.alloc(u.d, count * line_bytes);
    errdefer host_bank.free();
    const host_bank_dev: u64 = if (use_dplan) try host_bank.device() else 0;

    // 3. Repack each expert on GPU (reusing one ~2.5 MiB buffer) and stream DtoH into `host_bank`.
    const ms = try gpa.alloc(fq.Matrix, 2 * count);
    defer gpa.free(ms);
    const signs = try gpa.alloc(u64, 2 * count);
    defer gpa.free(signs);
    for (0..count) |e| {
        const lo = layouts[e];
        const base = host_bank.bytes[e * line_bytes ..];
        const gu = try fm.uploadToPinned(
            u,
            store,
            try expertName(&buf, prefix, e, "gate_up"),
            2 * width,
            dims,
            &pool.repack_dev,
            base[lo.gu_w_off..][0..lo.gu_w_len],
            base[lo.gu_srow_off..][0..lo.gu_srow_len],
            base[lo.gu_osign_off..][0..lo.gu_osign_len],
        );
        const dn = try fm.uploadToPinned(
            u,
            store,
            try expertName(&buf, prefix, e, "down"),
            dims,
            width,
            &pool.repack_dev,
            base[lo.dn_w_off..][0..lo.dn_w_len],
            base[lo.dn_srow_off..][0..lo.dn_srow_len],
            base[lo.dn_osign_off..][0..lo.dn_osign_len],
        );
        ms[e] = gu.m;
        signs[e] = gu.isign;
        ms[count + e] = dn.m;
        signs[count + e] = dn.isign;
    }
    try u.stream.synchronize();

    // 4. Resolve per-layer VRAM cache capacity (consistent across all layers of the model).
    const cache_slots: u32 = if (pool.resolved_cache_slots) |cs| cs else blk: {
        const cs: u32 = switch (pool.cfg.lines) {
            .fixed => |n| @min(n, @as(u32, @intCast(count))),
            .fit => inner: {
                var free_b: usize = 0;
                var total_b: usize = 0;
                try u.d.check(u.d.api.cuMemGetInfo_v2(&free_b, &total_b), "cuMemGetInfo");
                break :inner fitCacheSlots(free_b, total_b, pool.n_layers, line_bytes, @intCast(count), pool.cfg.scratch_slots);
            },
        };
        pool.resolved_cache_slots = cs;
        const pin_n = @min(pool.cfg.pin_override orelse @min(cs / 2, 32), cs);
        pool.resolved_pinned_slots = pin_n;
        std.log.info("fitq-offload: sm_120 active (lines={d}/{d} pin={d} scratch={d} line_bytes={d}KiB dplan={s} rate_guard={s})", .{
            cs,
            count,
            pin_n,
            pool.cfg.scratch_slots,
            line_bytes / 1024,
            if (use_dplan) "on" else "off",
            if (pool.cfg.rate_guard_enabled) "on" else "off",
        });
        break :blk cs;
    };
    const scratch_slots = pool.cfg.scratch_slots;
    const pinned_slots: u32 = @min(pool.cfg.pin_override orelse @min(cache_slots / 2, 32), cache_slots);
    if (pool.resolved_pinned_slots == null) pool.resolved_pinned_slots = pinned_slots;

    // 5. Allocate per-layer VRAM cache + fetch_scratch buffer.
    var cache_buf = try cuda.DeviceBuffer.alloc(u.d, (@as(usize, cache_slots) + @as(usize, scratch_slots)) * line_bytes);
    errdefer cache_buf.free();

    // Point initial `ms` at slot 0 so `moe.Owned.init` validates every descriptor cleanly (including `osign != 0` when `rot_out > 1`).
    for (0..count) |e| {
        const lo = layouts[e];
        ms[e].w = cache_buf.ptr + lo.gu_w_off;
        ms[e].srow = cache_buf.ptr + lo.gu_srow_off;
        ms[e].osign = if (lo.gu_osign_len > 0) cache_buf.ptr + lo.gu_osign_off else 0;
        ms[count + e].w = cache_buf.ptr + lo.dn_w_off;
        ms[count + e].srow = cache_buf.ptr + lo.dn_srow_off;
        ms[count + e].osign = if (lo.dn_osign_len > 0) cache_buf.ptr + lo.dn_osign_off else 0;
    }

    var owned = try moe.Owned.init(u.d, u.stream, gpa, ms[0..count], signs[0..count], ms[count..], signs[count..]);
    errdefer owned.free();
    owned.layer.ranks = 1;

    // 6. Allocate pinned host mirror of `moe.W[2 * count]` and populate base `(g, c, bo)` fields.
    var ws_host = try cuda.HostBuffer.alloc(u.d, 2 * count * @sizeOf(moe.W));
    errdefer ws_host.free();
    const ws_slice: []moe.W = @alignCast(std.mem.bytesAsSlice(moe.W, ws_host.bytes[0 .. 2 * count * @sizeOf(moe.W)]));
    for (0..count) |e| {
        ws_slice[e] = try moe.weight(ms[e]);
        ws_slice[count + e] = try moe.weight(ms[count + e]);
    }

    var compute_done = try cuda.Event.init(u.d, false);
    errdefer compute_done.deinit();

    var dplan_state_dev: ?cuda.DeviceBuffer = null;
    var dplan_layouts_dev: ?cuda.DeviceBuffer = null;
    errdefer if (dplan_state_dev) |*b| b.free();
    errdefer if (dplan_layouts_dev) |*b| b.free();
    if (use_dplan) {
        dplan_state_dev = try cuda.DeviceBuffer.alloc(u.d, @sizeOf(DevicePlanState));
        dplan_layouts_dev = try cuda.DeviceBuffer.alloc(u.d, count * @sizeOf(DeviceLayout));
    }

    const offload_layer = try gpa.create(Layer);
    errdefer gpa.destroy(offload_layer);
    offload_layer.* = .{
        .gpa = gpa,
        .pool = pool,
        .layer_idx = layer_idx,
        .count = @intCast(count),
        .line_bytes = line_bytes,
        .layouts = layouts,
        .host_bank = host_bank,
        .host_bank_dev = host_bank_dev,
        .cache_buf = cache_buf,
        .ws_host = ws_host,
        .dplan_state_dev = dplan_state_dev,
        .dplan_layouts_dev = dplan_layouts_dev,
        .compute_done = compute_done,
        .state = CacheState.init(@intCast(count), cache_slots, pinned_slots, scratch_slots, pool.cfg.admit_uses),
    };

    // 7. Basalt-style warm-pinning: pre-load top `cache_slots` experts into VRAM slots 0..cache_slots-1.
    var order_buf: [max_experts]u16 = undefined;
    const order = order_buf[0..count];
    Profile.layerOrder(if (pool.profile) |*pr| pr else null, layer_idx, count, order);
    offload_layer.state.seedWarm(order);
    for (0..cache_slots) |s_idx| {
        const e = order[s_idx];
        const lo = layouts[e];
        const dst = cache_buf.ptr + s_idx * line_bytes;
        const src = host_bank.bytes.ptr + @as(usize, e) * line_bytes;
        try u.d.check(u.d.api.cuMemcpyHtoDAsync_v2(dst, src, lo.copy_bytes, u.stream.handle), "cuMemcpyHtoDAsync(warm)");
        offload_layer.bindSlot(e, s_idx);
    }
    try u.d.check(u.d.api.cuMemcpyHtoDAsync_v2(owned.buf.ptr, ws_host.bytes.ptr, 2 * count * @sizeOf(moe.W), u.stream.handle), "cuMemcpyHtoDAsync(warm.W)");
    if (use_dplan) {
        const dev_layouts = try gpa.alloc(DeviceLayout, count);
        defer gpa.free(dev_layouts);
        for (layouts, dev_layouts) |lo, *dl| dl.* = DeviceLayout.fromHost(lo);
        try u.d.check(u.d.api.cuMemcpyHtoDAsync_v2(dplan_layouts_dev.?.ptr, std.mem.sliceAsBytes(dev_layouts).ptr, count * @sizeOf(DeviceLayout), u.stream.handle), "cuMemcpyHtoDAsync(dplan.layouts)");
        const init_st = DevicePlanState.fromHost(&offload_layer.state);
        try u.d.check(u.d.api.cuMemcpyHtoDAsync_v2(dplan_state_dev.?.ptr, std.mem.asBytes(&init_st).ptr, @sizeOf(DevicePlanState), u.stream.handle), "cuMemcpyHtoDAsync(dplan.state)");
    }
    try u.stream.synchronize();

    try pool.layers.append(gpa, offload_layer);
    return .{ .owned = owned, .kit = kit, .offload = offload_layer };
}

test "fitq offload: sm_120-only gate accepts discrete sm_120 and refuses sm_121 GB10 and non-sm_120 GPUs" {
    const t = std.testing;
    try checkGpu(120, false);
    try t.expectError(error.FitqOffloadUnsupportedGpu, checkGpu(121, true));
    try t.expectError(error.FitqOffloadUnsupportedGpu, checkGpu(121, false));
    try t.expectError(error.FitqOffloadUnsupportedGpu, checkGpu(120, true));
    try t.expectError(error.FitqOffloadUnsupportedGpu, checkGpu(89, false));
    try t.expectError(error.FitqOffloadUnsupportedGpu, checkGpu(90, false));
    try t.expectError(error.FitqOffloadUnsupportedGpu, checkGpu(100, false));
}

test "fitq offload: parseLines handles fit, positive counts, and rejects invalid values" {
    const t = std.testing;
    try t.expectEqual(LinesSetting.fit, try parseLines(null));
    try t.expectEqual(LinesSetting.fit, try parseLines(""));
    try t.expectEqual(LinesSetting.fit, try parseLines("fit"));
    try t.expectEqual(LinesSetting.fit, try parseLines(" FIT "));
    try t.expectEqual(LinesSetting{ .fixed = 112 }, try parseLines("112"));
    try t.expectError(error.InvalidEnvironment, parseLines("0"));
    try t.expectError(error.InvalidEnvironment, parseLines("-5"));
    try t.expectError(error.InvalidEnvironment, parseLines("auto"));
}

test "fitq offload: ExpertLayout packs gate_up+down contiguously with 512B line alignment and mixed copy_bytes" {
    const t = std.testing;
    const t4 = ExpertLayout.compute(1_048_576, 2048, 128, 524_288, 4096, 256);
    const t6 = ExpertLayout.compute(1_572_864, 2048, 128, 786_432, 4096, 256);
    try t.expectEqual(@as(u32, 0), t4.gu_w_off);
    try t.expectEqual(@as(u32, 0), t4.dn_w_off % line_align);
    try t.expect(t4.copy_bytes < t6.copy_bytes);
    const line_b = ExpertLayout.uniformLineBytes(&.{ t4, t6 });
    try t.expectEqual(@as(usize, 0), line_b % line_align);
    try t.expect(line_b >= t6.copy_bytes);
    try t.expect(t4.copy_bytes < line_b);
}

test "fitq offload: Basalt binary profile round-trip and text fallback" {
    const t = std.testing;
    const a = t.allocator;
    const pairs = [_]Profile.Pair{
        .{ .layer = 0, .expert = 42 },
        .{ .layer = 0, .expert = 7 },
        .{ .layer = 1, .expert = 99 },
    };
    const encoded = try Profile.encodeBytes(a, 4, 128, &pairs);
    defer a.free(encoded);
    var parsed = try Profile.parseBytes(a, encoded, 4, 128);
    defer parsed.deinit(a);
    try t.expectEqual(@as(usize, 3), parsed.ranked.len);
    try t.expectEqual(@as(u16, 42), parsed.ranked[0].expert);
    try t.expectEqual(@as(u16, 7), parsed.ranked[1].expert);
    try t.expectEqual(@as(u16, 99), parsed.ranked[2].expert);

    var order: [128]u16 = undefined;
    Profile.layerOrder(&parsed, 0, 128, &order);
    try t.expectEqual(@as(u16, 42), order[0]);
    try t.expectEqual(@as(u16, 7), order[1]);
    try t.expectEqual(@as(u16, 0), order[2]);

    // Text fallback
    var txt = try Profile.parseBytes(a, "# comment\n0 15\n0 3\n", 4, 128);
    defer txt.deinit(a);
    try t.expectEqual(@as(usize, 2), txt.ranked.len);
    try t.expectEqual(@as(u16, 15), txt.ranked[0].expert);
    try t.expectEqual(@as(u16, 3), txt.ranked[1].expert);
}

test "fitq offload: LRU respects warm pins, uses non-evicting fetch_scratch on cold misses, and admits on reuse" {
    const t = std.testing;
    var st = CacheState.init(16, 4, 2, 2, 2);
    var order: [16]u16 = undefined;
    for (0..16) |i| order[i] = @intCast(i);
    st.seedWarm(&order); // slots 0,1 pinned (experts 0,1); slots 2,3 unpinned (experts 2,3)

    var dmas: [16]CacheState.Placement = undefined;
    // Hit on warm experts 0 and 2 -> 0 DMAs
    const d0 = st.planBatch(&.{ 0, 2 }, &dmas);
    try t.expectEqual(@as(usize, 0), d0.len);
    try t.expectEqual(@as(u64, 2), st.hits);

    // Cold miss on expert 10 (hit_count=1 < admit_uses=2) -> goes to fetch_scratch slot 4, NO eviction!
    const d1 = st.planBatch(&.{ 0, 10 }, &dmas);
    try t.expectEqual(@as(usize, 1), d1.len);
    try t.expectEqual(@as(u16, 4), d1[0].slot);
    try t.expectEqual(@as(u64, 0), st.evictions);
    try t.expectEqual(@as(i32, -1), st.slot_of[10]);
    try t.expectEqual(@as(i32, 3), st.slot_of[3]); // slot 3 untouched

    // Second use of expert 10 (hit_count=2 >= admit_uses=2) -> admits into LRU victim slot 3 (since slot 2 was touched more recently than slot 3; slots 0,1 are pinned!)
    const d2 = st.planBatch(&.{10}, &dmas);
    try t.expectEqual(@as(usize, 1), d2.len);
    try t.expectEqual(@as(u16, 3), d2[0].slot);
    try t.expectEqual(@as(u64, 1), st.evictions);
    try t.expectEqual(@as(i32, 3), st.slot_of[10]);
    try t.expectEqual(@as(i32, -1), st.slot_of[3]);
    // Pinned experts 0 and 1 remain in slots 0 and 1
    try t.expectEqual(@as(i32, 0), st.slot_of[0]);
    try t.expectEqual(@as(i32, 1), st.slot_of[1]);
}

test "fitq offload: Phase 2 DevicePlanState round-trip and canDplanCounts bounds" {
    const t = std.testing;
    // 112 lines, 32 pin, 8 scratch -> 88 available slots -> supports 1..8 rows (8..64 experts) cleanly, rejects 512-token prefill
    try t.expect(canDplanCounts(1, 8, 256, 112, 32, 8));
    try t.expect(canDplanCounts(8, 8, 256, 112, 32, 8));
    try t.expect(!canDplanCounts(16, 8, 256, 112, 32, 8)); // 128 > 88
    try t.expect(!canDplanCounts(512, 8, 256, 112, 32, 8)); // 256 > max_dplan_misses (128)
    try t.expect(!canDplanCounts(0, 8, 256, 112, 32, 8));

    var st = CacheState.init(16, 6, 2, 4, 2);
    var order: [16]u16 = undefined;
    for (0..16) |i| order[i] = @intCast(i);
    st.seedWarm(&order);
    st.calls = 12;
    st.hits = 90;
    st.misses = 6;
    st.dma_bytes = 123456;

    var dev = DevicePlanState.fromHost(&st);
    try t.expectEqual(@as(u32, 6), dev.active_lines);
    try t.expectEqual(@as(u32, 2), dev.pinned_slots);
    try t.expectEqual(@as(i32, 3), dev.slot_of[3]);
    dev.hits = 100;
    dev.evictions = 2;
    dev.copyToHost(&st);
    try t.expectEqual(@as(u64, 100), st.hits);
    try t.expectEqual(@as(u64, 2), st.evictions);
}

test "fitq offload: Phase 2 plain-only drafter gate defaults OFF under drafting unless explicit" {
    const t = std.testing;
    // Plain mode: both stay ON by default.
    var plain: Config = .{ .enabled = true, .dplan_enabled = true, .dplan_explicit = false, .rate_guard_enabled = true, .rate_guard_explicit = false };
    applyDrafterGateConfig(&plain, false);
    try t.expect(plain.dplan_enabled);
    try t.expect(plain.rate_guard_enabled);

    // Drafting mode without explicit opt-in: both gated OFF (preserves Phase 1 DFlash2 offload).
    var drafted: Config = .{ .enabled = true, .dplan_enabled = true, .dplan_explicit = false, .rate_guard_enabled = true, .rate_guard_explicit = false };
    applyDrafterGateConfig(&drafted, true);
    try t.expect(!drafted.dplan_enabled);
    try t.expect(!drafted.rate_guard_enabled);

    // Drafting mode with explicit env opt-in: respected.
    var explicit_on: Config = .{ .enabled = true, .dplan_enabled = true, .dplan_explicit = true, .rate_guard_enabled = true, .rate_guard_explicit = true };
    applyDrafterGateConfig(&explicit_on, true);
    try t.expect(explicit_on.dplan_enabled);
    try t.expect(explicit_on.rate_guard_enabled);
}
