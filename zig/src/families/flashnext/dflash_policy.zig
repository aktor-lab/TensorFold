//! Online empirical draft-window policy for DFlash2 (exact KL=0: chooses only draft count 0..7).
//!
//! Learns per-window-size round wall time `cost_ms(t) = scale * base[t]` per concurrency regime
//! (`c=1`, `c=2..4`, `c>=5`) and 9-bin empirical acceptance rates `chance_rate(p)` from realized
//! verify outcomes, maximizing expected committed tokens per millisecond `E[tokens](t) / cost_ms(t)`.
//! Adapts automatically to GPU bandwidth (GB10 sm_121 vs PRO 4500 / RTX 5090 / PRO 6000 sm_120),
//! quant bit-width, and context length without hand-tuned fixed windows.
const std = @import("std");

pub const max_t: usize = 8; // 1 anchor + up to 7 drafts (df.BLOCK)
pub const chance_bins: usize = 9;
pub const num_buckets: usize = 3; // 0: c=1, 1: c=2..4, 2: c>=5

const scale_alpha: f64 = 0.20;
const cost_alpha: f64 = 0.10;
const base_prior: f64 = 3.0;
const stale_rounds: u64 = 64;
const probe_count: f64 = 3.0;
const probe_chance: f64 = 0.85;

const chance_edges = [chance_bins - 1]f64{ 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995 };
const chance_decay: f64 = 0.98;
const chance_prior_n: f64 = 10.0;

pub const Mode = enum {
    empirical,
    rowcost,
    legacy,
};

pub fn bucketFor(streams: usize) usize {
    if (streams <= 1) return 0;
    if (streams <= 4) return 1;
    return 2;
}

/// SM-aware initial per-row marginal cost prior (used before >=2 sizes are empirically measured,
/// and for static `rowcost` mode).
pub fn smInitRowCost(sm_major: u32, sm_minor: u32, sms: u32, bucket: usize) f64 {
    // GB10 sm_121 (48 SMs, 245 GB/s LPDDR5X): each extra verify row activates ~6-7 MoE experts (~8-11% step cost).
    if ((sm_major == 12 and sm_minor == 1) or (sms > 0 and sms <= 64)) {
        return switch (bucket) {
            0 => 0.080,
            1 => 0.095,
            else => 0.110,
        };
    }
    // Mid-SM sm_120 (e.g. RTX PRO 4500, 82 SMs, 896 GB/s GDDR7).
    if (sms > 0 and sms <= 112) {
        return switch (bucket) {
            0 => 0.045,
            1 => 0.070,
            else => 0.095,
        };
    }
    // High-SM sm_120 (RTX 5090, 170 SMs, 1792 GB/s GDDR7).
    // Empirically calibrated on RTX 5090 FITQ 4.00 bpw: real marginal verify row cost is ~8.4-9.0%/row at c=1,
    // ~12.8%/row at c=4, and ~17.8%/row at c=8 (256-expert top-8 MoE activation growth per extra verify row).
    if (sms <= 176) {
        return switch (bucket) {
            0 => 0.090,
            1 => 0.128,
            else => 0.178,
        };
    }
    // Ultra-high-SM sm_120 (RTX PRO 6000, 188 SMs, 600 W stock): lower c=1 marginal row cost protects
    // high-acceptance code chains while still pruning low-probability prose tails.
    return switch (bucket) {
        0 => 0.055,
        1 => 0.096,
        else => 0.151,
    };
}

/// Static SM-aware row_cost for `rowcost` mode (smooth monotonic linear scaling with batch_lanes).
pub fn smRowCostFor(sm_major: u32, sm_minor: u32, sms: u32, batch_lanes: usize) f64 {
    const extra: f64 = @floatFromInt(if (batch_lanes > 1) batch_lanes - 1 else 0);
    if (sm_major == 12 and sm_minor == 1) {
        // GB10 sm_121 (48 SMs, 246 GB/s LPDDR5X): preserve c=1 0.035 default_row_cost for
        // c0f8922cb tree-verify, and apply calibrated monotonic row_cost for c>=2 (c=4: 0.188, c=8: 0.332).
        if (batch_lanes <= 1) return 0.035;
        return 0.080 * (1.0 + 0.45 * extra);
    }
    if (sms > 0 and sms <= 64) {
        return 0.080 * (1.0 + 0.06 * extra);
    }
    if (sms > 0 and sms <= 112) {
        return 0.045 * (1.0 + 0.18 * extra);
    }
    if (sm_major == 12 and sm_minor == 0 and sms > 176) {
        return 0.055 * (1.0 + 0.25 * extra);
    }
    return 0.090 * (1.0 + 0.14 * extra);
}

/// Default policy mode per SM family (overridable via TF_DFLASH2_POLICY):
/// - High-SM sm_120 (RTX 5090 170-SM / PRO 6000 188-SM, sms > 112) uses monotonic calibrated `rowcost`
///   (avoids mixed-context non-monotonicity traps on fast 5-9 ms rounds).
/// - Lower-SM sm_120 (e.g. 82-SM RTX PRO 4500), sm_121 (48-SM GB10), and others stay on `.legacy`.
pub fn smDefaultPolicyMode(sm_major: u32, sm_minor: u32, sms: u32) Mode {
    if (sm_major == 12 and sm_minor == 0 and sms > 112) return .rowcost;
    if (sm_major == 12 and sm_minor == 1) return .rowcost;
    return .legacy;
}

/// Default skip-ingest setting per SM family (overridable via TF_DFLASH2_SKIP_INGEST):
/// Enabled only on high-SM sm_120 (RTX 5090 170-SM / PRO 6000 188-SM, sms > 112);
/// <=112-SM sm_120 (e.g. 82-SM RTX PRO 4500) and sm_121 (48-SM GB10) keep `false`.
pub fn smDefaultSkipIngest(sm_major: u32, sm_minor: u32, sms: u32) bool {
    return (sm_major == 12 and sm_minor == 0 and sms > 112) or (sm_major == 12 and sm_minor == 1);
}

/// Default plain_streams crossover per SM family (when TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS is unset):
/// High-SM sm_120 (RTX 5090 / PRO 6000, >112 SMs) retains +6.5..+9.8% speculative advantage through c=8 at 4K-8K,
/// so plain-mode + skip-ingest crossover moves to c>=9; other GPUs keep `fallback` (5).
pub fn smDefaultPlainStreams(sm_major: u32, sm_minor: u32, sms: u32, fallback: usize) usize {
    if (sm_major == 12 and sm_minor == 0 and sms > 112) return 9;
    if (sm_major == 12 and sm_minor == 1) return 9;
    return fallback;
}

/// Default minimum mean accepted-drafts EMA (`acc_ema`) to stay in speculative mode at high concurrency
/// (`c >= 5`, `mean_ctx >= plain_context`, `c < plain_streams`). Below this threshold the batch switches
/// to fast `skip_ingest` plain decode (with periodic probing) so low-acceptance prose never regresses vs plain.
/// Enabled on 188-SM RTX PRO 6000 (`sms > 176`) where fast stock-clock plain decode raises break-even acceptance;
/// disabled (`0.0`) on RTX 5090 (`170` SMs), PRO 4500 (`82` SMs), and GB10 `sm_121`.
pub fn smDefaultPlainAccMin(sm_major: u32, sm_minor: u32, sms: u32) f64 {
    if (sm_major == 12 and sm_minor == 0 and sms > 176) return 0.75;
    if (sm_major == 12 and sm_minor == 1) return 1.25;
    return 0.0;
}

pub const TimingTable = struct {
    init_rc: f64 = 0.035,
    scale: f64 = 0.0,
    base_v: [max_t + 1]f64 = @splat(0.0),
    base_n: [max_t + 1]f64 = @splat(0.0),
    seen: [max_t + 1]u64 = @splat(0),
    round: u64 = 0,

    pub fn priorShape(self: *const TimingTable, t: usize) f64 {
        const k: f64 = @floatFromInt(if (t > 1) t - 1 else 0);
        return 1.0 + @max(0.0, self.init_rc) * k;
    }

    pub fn recent(self: *const TimingTable, t: usize) bool {
        return self.base_n[t] > 0.0 and self.round - self.seen[t] <= stale_rounds;
    }

    pub fn unmeasured(self: *const TimingTable, t: usize) bool {
        return self.base_n[t] < base_prior + probe_count or !self.recent(t);
    }

    fn baseFrom(self: *const TimingTable, t: usize, lately: bool) f64 {
        var lo: usize = 0;
        var hi: usize = 0;
        var below: usize = 0;
        for (1..max_t + 1) |u| {
            if (u == t or self.base_n[u] <= 0.0 or (lately and !self.recent(u))) continue;
            if (u < t) {
                below = lo;
                lo = u;
            } else if (hi == 0) {
                hi = u;
            }
        }
        if (lo > 0 and hi > 0) {
            const num: f64 = @floatFromInt(t - lo);
            const den: f64 = @floatFromInt(hi - lo);
            return self.base_v[lo] + (self.base_v[hi] - self.base_v[lo]) * num / den;
        }
        if (lo > 0 and below > 0) {
            const slope = @max(0.0, (self.base_v[lo] - self.base_v[below]) / @as(f64, @floatFromInt(lo - below)));
            return self.base_v[lo] + slope * @as(f64, @floatFromInt(t - lo));
        }
        if (lo > 0) return self.base_v[lo] * self.priorShape(t) / self.priorShape(lo);
        if (hi > 0) return self.base_v[hi] * self.priorShape(t) / self.priorShape(hi);
        return -1.0;
    }

    pub fn base(self: *const TimingTable, t: usize) f64 {
        if (self.recent(t)) return self.base_v[t];
        const b_recent = self.baseFrom(t, true);
        if (b_recent > 0.0) return b_recent;
        const b_any = self.baseFrom(t, false);
        if (b_any > 0.0) return b_any;
        return self.priorShape(t);
    }

    pub fn costMs(self: *const TimingTable, t_in: usize) f64 {
        const t = std.math.clamp(t_in, 1, max_t);
        const sc = if (self.scale > 0.0) self.scale else 1.0;
        var b = self.base(1);
        for (2..t + 1) |u| {
            b = @max(b, self.base(u));
        }
        return @max(1e-6, sc * b);
    }

    pub fn observe(self: *TimingTable, t_in: usize, round_ms: f64) void {
        if (!std.math.isFinite(round_ms) or round_ms <= 0.05 or round_ms >= 2000.0) return;
        const t = std.math.clamp(t_in, 1, max_t);
        // Reject one-off CUDA graph-capture / host-pause latency spikes (>3.5x expected cost)
        // after initial scale bootstrap so they cannot poison per-window-size cost_ms(t).
        if (self.round >= 4 and self.scale > 0.0 and round_ms > 3.5 * self.costMs(t)) return;
        self.round += 1;
        if (self.scale <= 0.0) {
            self.scale = round_ms / self.priorShape(t);
        }
        if (!self.recent(t)) {
            self.base_v[t] = self.base(t);
            self.base_n[t] = base_prior;
        }
        const cur_base = @max(1e-6, self.base_v[t]);
        self.scale += scale_alpha * (round_ms / cur_base - self.scale);
        if (self.scale <= 1e-6) self.scale = 1e-6;
        const w = @max(cost_alpha, 1.0 / (self.base_n[t] + 1.0));
        self.base_v[t] = (1.0 - w) * self.base_v[t] + w * (round_ms / self.scale);
        self.base_n[t] += 1.0;
        self.seen[t] = self.round;
    }
};

pub const DraftPolicy = struct {
    tables: [num_buckets]TimingTable = .{ .{}, .{}, .{} },
    c_ok: [chance_bins]f64 = @splat(0.0),
    c_n: [chance_bins]f64 = @splat(0.0),
    timed: bool = true,
    total_obs: u64 = 0,

    pub fn init(sm_major: u32, sm_minor: u32, sms: u32) DraftPolicy {
        var p: DraftPolicy = .{};
        for (0..num_buckets) |b| {
            p.tables[b].init_rc = smInitRowCost(sm_major, sm_minor, sms, b);
        }
        return p;
    }

    pub fn chanceBin(chance: f64) usize {
        var b: usize = 0;
        while (b < chance_bins - 1 and chance >= chance_edges[b]) : (b += 1) {}
        return b;
    }

    pub fn chanceRate(self: *const DraftPolicy, chance: f64) f64 {
        const c = if (std.math.isFinite(chance)) std.math.clamp(chance, 0.0, 1.0) else 0.0;
        const b = chanceBin(c);
        return (self.c_ok[b] + chance_prior_n * c) / (self.c_n[b] + chance_prior_n);
    }

    pub fn costMs(self: *const DraftPolicy, streams: usize, t: usize) f64 {
        return self.tables[bucketFor(streams)].costMs(t);
    }

    /// Observe realized acceptance prefix for a verified draft chain (`probs[0..k]`).
    /// Drafts `0..accepted-1` were accepted given their prefix; draft `accepted` (if `< probs.len`) failed;
    /// later drafts were never tested.
    pub fn observeChances(self: *DraftPolicy, probs: []const f64, accepted: usize) void {
        const tested = @min(probs.len, accepted + 1);
        for (0..tested) |i| {
            const c = if (std.math.isFinite(probs[i])) std.math.clamp(probs[i], 0.0, 1.0) else 0.0;
            const b = chanceBin(c);
            self.c_ok[b] = chance_decay * self.c_ok[b] + (if (i < accepted) @as(f64, 1.0) else @as(f64, 0.0));
            self.c_n[b] = chance_decay * self.c_n[b] + 1.0;
        }
    }

    /// Observe measured end-to-end round wall time (verify + draw + rollback + ingest + draft) in ms.
    pub fn observeTime(self: *DraftPolicy, streams: usize, t_rows: usize, round_ms: f64) void {
        self.total_obs += 1;
        if (!self.timed) return;
        const b = bucketFor(streams);
        self.tables[b].observe(t_rows, round_ms);
    }

    /// Choose draft count `k in 0..probs.len` (`t = k + 1` verify rows) maximizing calibrated
    /// expected committed tokens per ms `E[tokens](t) / cost_ms(t)`, with probing of unmeasured
    /// `best_t + 1` when joint acceptance probability is >= `probe_chance`.
    pub fn chooseDrafts(self: *const DraftPolicy, streams: usize, probs: []const f64) usize {
        if (probs.len == 0) return 0;
        const tbl = &self.tables[bucketFor(streams)];
        const most = @min(probs.len + 1, max_t);
        var e: f64 = 1.0;
        var all: f64 = 1.0;
        var best_rate: f64 = 1.0 / tbl.costMs(1);
        var best_t: usize = 1;
        for (2..most + 1) |t| {
            all *= self.chanceRate(probs[t - 2]);
            e += all;
            const r = e / tbl.costMs(t);
            if (r > best_rate) {
                best_rate = r;
                best_t = t;
            }
        }
        if (best_t < most and tbl.unmeasured(best_t + 1)) {
            var joint: f64 = 1.0;
            for (0..best_t) |i| joint *= self.chanceRate(probs[i]);
            if (joint >= probe_chance) best_t += 1;
        }
        return best_t - 1;
    }

    pub fn logSummary(self: *const DraftPolicy, streams: usize) void {
        const b = bucketFor(streams);
        const tbl = &self.tables[b];
        std.log.info(
            "dflash2 policy[b={d} r={d}]: cost_ms=[{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2}] q=[{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2}]",
            .{
                b,
                tbl.round,
                tbl.costMs(1),
                tbl.costMs(2),
                tbl.costMs(3),
                tbl.costMs(4),
                tbl.costMs(5),
                tbl.costMs(6),
                tbl.costMs(7),
                tbl.costMs(8),
                self.chanceRate(0.15),
                self.chanceRate(0.40),
                self.chanceRate(0.60),
                self.chanceRate(0.75),
                self.chanceRate(0.85),
                self.chanceRate(0.925),
                self.chanceRate(0.965),
                self.chanceRate(0.987),
                self.chanceRate(0.998),
            },
        );
    }
};

test "DraftPolicy learns steep GB10 row cost and prunes marginal prose tails" {
    var p = DraftPolicy.init(12, 1, 48);
    // Simulate GB10 timing: 20 ms base + 2.2 ms per extra verify row (~0.11/row).
    for (0..10) |_| {
        p.observeTime(1, 2, 22.2);
        p.observeTime(1, 4, 26.6);
        p.observeTime(1, 6, 31.0);
        p.observeTime(1, 8, 35.4);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 22.2), p.costMs(1, 2), 0.5);
    try std.testing.expectApproxEqAbs(@as(f64, 35.4), p.costMs(1, 8), 0.5);
    // Medium prose probs should stop earlier on steep GB10 cost than on flat sm_120 cost.
    const prose = [_]f64{ 0.65, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30 };
    const k_gb10 = p.chooseDrafts(1, &prose);
    try std.testing.expect(k_gb10 <= 3);
    // High-confidence code probs should still take full window 7.
    const code = [_]f64{ 0.96, 0.95, 0.94, 0.93, 0.92, 0.91, 0.90 };
    try std.testing.expectEqual(@as(usize, 7), p.chooseDrafts(1, &code));
}

test "DraftPolicy calibrates overconfident stated chances downward" {
    var p = DraftPolicy.init(12, 1, 48);
    const overconf = [_]f64{ 0.85, 0.85, 0.85, 0.85, 0.85, 0.85, 0.85 };
    const before = p.chanceRate(0.85);
    try std.testing.expectApproxEqAbs(@as(f64, 0.85), before, 1e-6);
    // Repeatedly reject at index 0 -> empirical acceptance in [0.8, 0.9) bin drops below prior.
    for (0..30) |_| p.observeChances(&overconf, 0);
    const after = p.chanceRate(0.85);
    try std.testing.expect(after < 0.40);
    try std.testing.expect(p.chooseDrafts(1, &overconf) < 4);
}

test "DraftPolicy probes unmeasured window size on high joint confidence" {
    var p = DraftPolicy.init(12, 1, 48);
    // Make t=2 cheap and t=3 unmeasured with steep prior.
    p.tables[0].init_rc = 0.25;
    for (0..5) |_| p.observeTime(1, 2, 20.0);
    const hi = [_]f64{ 0.95, 0.95, 0.95 };
    const k = p.chooseDrafts(1, &hi);
    try std.testing.expect(k >= 2);
}

test "DraftPolicy keeps independent timing buckets for c=1 vs c=4 vs c=8" {
    var p = DraftPolicy.init(12, 1, 48);
    for (0..6) |_| {
        p.observeTime(1, 4, 26.0);
        p.observeTime(4, 4, 48.0);
        p.observeTime(8, 4, 65.0);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 26.0), p.costMs(1, 4), 1.0);
    try std.testing.expectApproxEqAbs(@as(f64, 48.0), p.costMs(4, 4), 1.0);
    try std.testing.expectApproxEqAbs(@as(f64, 65.0), p.costMs(8, 4), 1.0);
}

test "High-SM sm_120 row_cost, plain_streams crossover, and costMs monotonicity" {
    try std.testing.expectApproxEqAbs(@as(f64, 0.090), smRowCostFor(12, 0, 170, 1), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1278), smRowCostFor(12, 0, 170, 4), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1782), smRowCostFor(12, 0, 170, 8), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f64, 0.055), smRowCostFor(12, 0, 188, 1), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.09625), smRowCostFor(12, 0, 188, 4), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f64, 0.15125), smRowCostFor(12, 0, 188, 8), 1e-5);
    try std.testing.expectEqual(Mode.rowcost, smDefaultPolicyMode(12, 0, 170));
    try std.testing.expectEqual(Mode.rowcost, smDefaultPolicyMode(12, 0, 188));
    try std.testing.expectEqual(Mode.legacy, smDefaultPolicyMode(12, 0, 82));
    try std.testing.expectEqual(Mode.rowcost, smDefaultPolicyMode(12, 1, 48));
    try std.testing.expectEqual(true, smDefaultSkipIngest(12, 0, 170));
    try std.testing.expectEqual(true, smDefaultSkipIngest(12, 0, 188));
    try std.testing.expectEqual(false, smDefaultSkipIngest(12, 0, 82));
    try std.testing.expectEqual(true, smDefaultSkipIngest(12, 1, 48));
    try std.testing.expectEqual(@as(usize, 9), smDefaultPlainStreams(12, 0, 170, 5));
    try std.testing.expectEqual(@as(usize, 9), smDefaultPlainStreams(12, 0, 188, 5));
    try std.testing.expectEqual(@as(usize, 5), smDefaultPlainStreams(12, 0, 82, 5));
    try std.testing.expectEqual(@as(usize, 9), smDefaultPlainStreams(12, 1, 48, 5));
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), smDefaultPlainAccMin(12, 0, 170), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), smDefaultPlainAccMin(12, 0, 188), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), smDefaultPlainAccMin(12, 0, 82), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1.25), smDefaultPlainAccMin(12, 1, 48), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.035), smRowCostFor(12, 1, 48, 1), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.188), smRowCostFor(12, 1, 48, 4), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.332), smRowCostFor(12, 1, 48, 8), 1e-6);
    var p = DraftPolicy.init(12, 0, 170);
    for (0..8) |_| {
        p.observeTime(1, 3, 6.5);
        p.observeTime(1, 4, 6.0); // simulated mixed-context dip
    }
    try std.testing.expect(p.costMs(1, 4) >= p.costMs(1, 3));
}
