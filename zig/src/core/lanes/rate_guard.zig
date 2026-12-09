//! Per-stream empirical tok/ms draft rate guard (#1446): throttles speculative drafting when PCIe miss
//! latency under expert offload makes drafted verify rounds slower than plain 1-token decode, and
//! re-probes periodically to recover when acceptance improves. Completely inactive (0% overhead) when disabled.
const std = @import("std");

pub const RateGuard = struct {
    /// Only active when explicitly enabled (e.g., sm_120 FITQ expert offload ON).
    enabled: bool = false,
    /// EMA smoothing factor for observed tok/ms rates.
    alpha: f64 = 0.25,
    /// Minimum drafted observations before comparing against plain throughput.
    min_draft_obs: u32 = 4,
    /// Throttle drafting when `draft_rate < plain_rate * throttle_margin`.
    throttle_margin: f64 = 0.98,
    /// Clear backoff when `draft_rate >= plain_rate * resume_margin`.
    resume_margin: f64 = 1.05,
    /// Tighten max draft length to `tight_cap` when `draft_rate < plain_rate * tight_margin`.
    tight_margin: f64 = 1.10,
    tight_cap: usize = 3,
    /// Initial and maximum plain-decode cooldown length after a throttle trigger.
    init_cooldown: u32 = 8,
    max_cooldown: u32 = 32,
    /// Refresh plain baseline every N rounds so `plain_rate` tracks cache-warmth shifts.
    plain_probe_interval: u32 = 40,

    /// Only probe plain baseline when committed tokens/round EMA is below this threshold
    /// (streams already committing >= 2.8 tok/round clearly beat plain and avoid wasted plain probes).
    probe_commit_threshold: f64 = 2.8,

    plain_rate: f64 = 0.0,
    draft_rate: f64 = 0.0,
    commit_ema: f64 = 3.0,
    plain_obs: u32 = 0,
    draft_obs: u32 = 0,
    cooldown_left: u32 = 0,
    probe_left: u32 = 0,
    current_cooldown: u32 = 8,
    since_plain_probe: u32 = 0,
    throttled_rounds: u64 = 0,
    plain_probes: u64 = 0,

    pub fn enable(self: *RateGuard) void {
        if (!self.enabled) {
            self.enabled = true;
            self.current_cooldown = self.init_cooldown;
        }
    }

    pub fn reset(self: *RateGuard) void {
        const was_enabled = self.enabled;
        self.* = .{};
        if (was_enabled) self.enable();
    }

    /// Observe one completed round's committed tokens, proposed draft count (0 = plain), and wall time in ms.
    pub fn observe(self: *RateGuard, committed_tokens: usize, drafted_count: usize, round_ms: f64) void {
        if (!self.enabled) return;
        if (committed_tokens == 0 or !std.math.isFinite(round_ms) or round_ms <= 0.05 or round_ms >= 5000.0) return;
        const rate = @as(f64, @floatFromInt(committed_tokens)) / round_ms;
        if (drafted_count == 0) {
            if (self.plain_obs == 0) {
                self.plain_rate = rate;
            } else {
                self.plain_rate = (1.0 - self.alpha) * self.plain_rate + self.alpha * rate;
            }
            self.plain_obs +|= 1;
            self.since_plain_probe = 0;
        } else {
            const c_f: f64 = @floatFromInt(committed_tokens);
            if (self.draft_obs == 0) {
                self.draft_rate = rate;
                self.commit_ema = c_f;
            } else {
                self.draft_rate = (1.0 - self.alpha) * self.draft_rate + self.alpha * rate;
                self.commit_ema = (1.0 - self.alpha) * self.commit_ema + self.alpha * c_f;
            }
            self.draft_obs +|= 1;
            self.since_plain_probe +|= 1;
            if (self.plain_obs > 0 and self.draft_rate >= self.plain_rate * self.resume_margin) {
                self.current_cooldown = self.init_cooldown;
            }
        }
    }

    /// Return the maximum draft count allowed for the next round (0 = force plain decode).
    pub fn maxDraftCap(self: *RateGuard, base_k: usize) usize {
        if (!self.enabled or base_k == 0) return base_k;

        // If currently in plain cooldown, stay plain until cooldown expires (then grant 2 draft re-probe rounds).
        if (self.cooldown_left > 0) {
            self.cooldown_left -= 1;
            if (self.cooldown_left == 0) self.probe_left = 2;
            self.throttled_rounds += 1;
            return 0;
        }

        // Re-probe drafting after cooldown so recovery can observe improved acceptance before re-evaluating.
        if (self.probe_left > 0) {
            self.probe_left -= 1;
            return base_k;
        }

        // Take a single plain baseline probe only when acceptance is marginal (commit_ema < threshold),
        // avoiding wasted plain rounds on high-acceptance code/structured streams.
        if (self.commit_ema < self.probe_commit_threshold and
            ((self.plain_obs == 0 and self.draft_obs >= self.min_draft_obs) or
                (self.plain_obs > 0 and self.since_plain_probe >= self.plain_probe_interval)))
        {
            self.plain_probes += 1;
            self.since_plain_probe = 0;
            return 0;
        }

        // Compare empirical drafted tok/ms vs plain tok/ms once both have been observed.
        if (self.plain_obs > 0 and self.draft_obs >= self.min_draft_obs) {
            if (self.draft_rate < self.plain_rate * self.throttle_margin) {
                self.cooldown_left = if (self.current_cooldown > 0) self.current_cooldown - 1 else 0;
                if (self.cooldown_left == 0) self.probe_left = 2;
                self.current_cooldown = @min(self.current_cooldown * 2, self.max_cooldown);
                self.throttled_rounds += 1;
                return 0;
            }
            if (self.draft_rate < self.plain_rate * self.tight_margin) {
                return @min(base_k, self.tight_cap);
            }
        }
        return base_k;
    }
};

test "rate_guard: disabled guard is a no-op" {
    const t = std.testing;
    var g: RateGuard = .{};
    g.observe(1, 7, 100.0);
    try t.expectEqual(@as(usize, 7), g.maxDraftCap(7));
    try t.expectEqual(@as(u32, 0), g.draft_obs);
}

test "rate_guard: throttles PCIe-bound drafting when drafted tok/ms loses to plain and recovers on code" {
    const t = std.testing;
    var g: RateGuard = .{};
    g.enable();

    // 4 initial drafted rounds at 75 tok/s (1.5 tok / 20 ms)
    for (0..4) |_| {
        try t.expectEqual(@as(usize, 7), g.maxDraftCap(7));
        g.observe(2, 7, 26.67); // ~0.075 tok/ms
    }
    // Next round triggers a plain baseline probe (cap=0)
    try t.expectEqual(@as(usize, 0), g.maxDraftCap(7));
    g.observe(1, 0, 10.0); // plain = 0.100 tok/ms (100 tok/s > 75 tok/s)

    // Draft rate (0.075) < plain * 0.98 (0.098) -> throttled for init_cooldown (8) rounds!
    for (0..8) |_| {
        try t.expectEqual(@as(usize, 0), g.maxDraftCap(7));
        g.observe(1, 0, 10.0);
    }
    try t.expectEqual(@as(u64, 8), g.throttled_rounds);

    // Cooldown expired -> re-probe drafting! Prompt switched to high-acceptance code (6 tok / 20 ms = 0.300 tok/ms).
    for (0..6) |_| {
        const cap = g.maxDraftCap(7);
        if (cap > 0) g.observe(6, cap, 20.0) else g.observe(1, 0, 10.0);
    }
    // Draft rate recovered well above plain -> full base_k restored and backoff reset!
    try t.expectEqual(@as(usize, 7), g.maxDraftCap(7));
    try t.expectEqual(g.init_cooldown, g.current_cooldown);
}

test "rate_guard: high-acceptance drafting stays unthrottled at full depth" {
    const t = std.testing;
    var g: RateGuard = .{};
    g.enable();

    for (0..4) |_| {
        try t.expectEqual(@as(usize, 7), g.maxDraftCap(7));
        g.observe(5, 7, 25.0); // 0.200 tok/ms (200 tok/s)
    }
    // High-acceptance (5 tok/round >= 2.8 threshold) -> skips unnecessary plain probes and stays at full depth 7!
    for (0..10) |_| {
        try t.expectEqual(@as(usize, 7), g.maxDraftCap(7));
        g.observe(5, 7, 25.0);
    }
    try t.expectEqual(@as(u64, 0), g.throttled_rounds);
    try t.expectEqual(@as(u64, 0), g.plain_probes);
}
