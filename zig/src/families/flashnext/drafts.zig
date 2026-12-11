//! The decode's draft widths: the depth rule over recent landing, and copy drafts from the token history.
const std = @import("std");

/// Round width from recent landing: 3 (prose), 6 while drafts land (code), the widest while nearly all land.
pub const DepthRule = struct {
    rate: f64 = 0.6, // moving average of the head's drafts landed over drafts offered
    depth: usize = 3,
    pair: bool = false, // speed-up mode: even windows only (an odd window's last row costs a Mac a whole expert row)

    pub fn pick(self: *const DepthRule) usize {
        return self.depth;
    }

    /// A head round's drafts and how many landed: 3, 6 or 8 on one Mac, 3 or 7 on the pair.
    pub fn update(self: *DepthRule, depth: usize, landed: usize) void {
        self.rate = 0.7 * self.rate + 0.3 * @as(f64, @floatFromInt(landed)) / @as(f64, @floatFromInt(depth));
        if (self.pair) {
            if (self.depth == 3 and self.rate > 0.95) self.depth = 7 else if (self.depth == 7 and self.rate < 0.8) self.depth = 3;
            return;
        }
        if (self.depth == 3 and self.rate > 0.8) {
            self.depth = 6;
        } else if (self.depth == 6 and self.rate > 0.74) {
            self.depth = 8;
        } else if (self.depth == 8 and self.rate < 0.62) {
            self.depth = 6;
        } else if (self.depth == 6 and self.rate < 0.65) self.depth = 3;
    }
};

test "the pair's depth rule keeps every window even" {
    var pair: DepthRule = .{ .pair = true };
    for (0..20) |_| pair.update(pair.pick(), pair.pick());
    try std.testing.expectEqual(@as(usize, 7), pair.pick());
    for (0..20) |_| pair.update(pair.pick(), 1);
    try std.testing.expectEqual(@as(usize, 3), pair.pick());
    var one: DepthRule = .{};
    for (0..20) |_| one.update(one.pick(), one.pick());
    try std.testing.expectEqual(@as(usize, 8), one.pick());
}

/// Copies into `out` what followed the latest earlier match of `hist`'s longest repeated suffix (`min`..8), or 0.
pub fn copyDrafts(hist: []const u32, min: usize, out: []u32) usize {
    const n = hist.len;
    if (n < min + 1) return 0;
    var len: usize = @min(8, n - 1);
    while (len >= min) : (len -= 1) {
        const suffix = hist[n - len ..];
        var end: usize = n - 1;
        while (end >= len) : (end -= 1) {
            if (std.mem.eql(u32, hist[end - len .. end], suffix)) {
                const k = @min(out.len, n - end);
                @memcpy(out[0..k], hist[end .. end + k]);
                return k;
            }
        }
    }
    return 0;
}

/// Per-request in-RAM O(1) dual-hash-table suffix matcher (trigram + LONG_ORDER-gram, zero disk/cross-request state).
/// Modeled on Basalt's SuffixDrafter: lives strictly on one active Lane, seeded only from that request's tokens, and
/// freed when the Lane closes.
pub const SuffixIndex = struct {
    pub const WAYS: usize = 16;
    pub const LONG_ORDER: usize = 8;
    pub const FIRST_CAP: usize = 1 << 11;
    pub const DEFAULT_MIN_MATCH: usize = 6;
    pub const DEFAULT_MAX_MATCH: usize = 128;
    pub const DEFAULT_CAPACITY_TOKENS: usize = 1 << 18;
    const LONG_BIT: u32 = 1 << 31;

    pub const Proposal = struct {
        count: usize = 0,
        match_len: usize = 0,
    };

    const Slot = struct {
        key: u64 = 0, // hash | 1 (0 = empty)
        pos: [WAYS]u32 = @splat(0), // end positions, most recent first
        n: u8 = 0,
    };

    min_match: usize = DEFAULT_MIN_MATCH,
    max_match: usize = DEFAULT_MAX_MATCH,
    hist: std.ArrayList(u32) = .empty,
    table: []Slot = &.{},
    long: []Slot = &.{},
    dirty: std.ArrayList(u32) = .empty,
    mask: usize = 0,
    max_cap: usize = 1,
    used: [2]usize = .{ 0, 0 },
    last_match: usize = 0,

    pub fn init(gpa: std.mem.Allocator, min_match: usize, max_match: usize, capacity_tokens: usize) !SuffixIndex {
        const min_m = @max(3, min_match);
        const max_m = @max(min_m, max_match);
        var max_cap: usize = 1;
        const target = @max(FIRST_CAP, capacity_tokens *| 2);
        while (max_cap < target and max_cap < (1 << 22)) max_cap <<= 1;
        const cap = @min(max_cap, FIRST_CAP);
        const table = try gpa.alloc(Slot, cap);
        errdefer gpa.free(table);
        @memset(table, .{});
        const long = try gpa.alloc(Slot, cap);
        errdefer gpa.free(long);
        @memset(long, .{});
        return .{
            .min_match = min_m,
            .max_match = max_m,
            .table = table,
            .long = long,
            .mask = cap - 1,
            .max_cap = max_cap,
        };
    }

    pub fn deinit(self: *SuffixIndex, gpa: std.mem.Allocator) void {
        self.hist.deinit(gpa);
        if (self.table.len > 0) gpa.free(self.table);
        if (self.long.len > 0) gpa.free(self.long);
        self.dirty.deinit(gpa);
        self.* = .{};
    }

    pub fn size(self: *const SuffixIndex) usize {
        return self.hist.items.len;
    }

    pub fn reset(self: *SuffixIndex) void {
        self.hist.clearRetainingCapacity();
        for (self.dirty.items) |d| {
            const idx: usize = @intCast(d & ~LONG_BIT);
            if ((d & LONG_BIT) != 0) {
                self.long[idx] = .{};
            } else {
                self.table[idx] = .{};
            }
        }
        self.dirty.clearRetainingCapacity();
        self.used = .{ 0, 0 };
        self.last_match = 0;
    }

    /// Synchronize history to `tokens`: appends incrementally if existing history is a prefix, else resets cleanly.
    pub fn sync(self: *SuffixIndex, gpa: std.mem.Allocator, tokens: []const u32) !void {
        self.last_match = 0;
        const h = self.hist.items.len;
        if (h <= tokens.len and (h == 0 or std.mem.eql(u32, self.hist.items, tokens[0..h]))) {
            if (tokens.len > h) try self.append(gpa, tokens[h..]);
            return;
        }
        self.reset();
        if (tokens.len > 0) try self.append(gpa, tokens);
    }

    pub fn appendOne(self: *SuffixIndex, gpa: std.mem.Allocator, token: u32) !void {
        try self.append(gpa, &.{token});
    }

    pub fn append(self: *SuffixIndex, gpa: std.mem.Allocator, tokens: []const u32) !void {
        if (tokens.len == 0) return;
        try self.hist.ensureUnusedCapacity(gpa, tokens.len);
        for (tokens) |tok| {
            self.hist.appendAssumeCapacity(tok);
            const end = self.hist.items.len - 1;
            if (end < 2) continue;
            if (@max(self.used[0], self.used[1]) * 2 >= self.mask + 1) try self.grow(gpa);
            if (try self.findSlot(gpa, false, keyAt(self.hist.items, end), true)) |s| pushSlot(s, end);
            if (end >= LONG_ORDER - 1) {
                if (try self.findSlot(gpa, true, longKeyAt(self.hist.items, end), true)) |s| pushSlot(s, end);
            }
        }
    }

    /// Propose up to `out.len` continuation tokens from the longest earlier occurrence of the current suffix.
    pub fn propose(self: *SuffixIndex, out: []u32) Proposal {
        self.last_match = 0;
        const n = self.hist.items.len;
        if (n < 4 or out.len == 0 or self.table.len == 0) return .{};
        const cur = n - 1;
        const slots = [2]?*const Slot{
            if (n >= LONG_ORDER) self.findSlotRo(self.long, longKeyAt(self.hist.items, cur)) else null,
            self.findSlotRo(self.table, keyAt(self.hist.items, cur)),
        };
        var best_end: usize = 0;
        var best_len: usize = 0;
        for (slots) |maybe_s| {
            const s = maybe_s orelse continue;
            for (0..s.n) |w| {
                const p: usize = @intCast(s.pos[w]);
                if (p >= cur) continue;
                var len: usize = 0;
                while (len < self.max_match and len <= p and self.hist.items[p - len] == self.hist.items[cur - len]) : (len += 1) {}
                if (len > best_len) {
                    best_len = len;
                    best_end = p;
                }
            }
        }
        if (best_len < self.min_match) return .{};
        self.last_match = best_len;
        const avail = cur - best_end;
        const k = @min(out.len, avail);
        @memcpy(out[0..k], self.hist.items[best_end + 1 .. best_end + 1 + k]);
        return .{ .count = k, .match_len = best_len };
    }

    fn mix(x_in: u64) u64 {
        var x = x_in;
        x ^= x >> 33;
        x *%= 0xff51afd7ed558ccd;
        x ^= x >> 33;
        x *%= 0xc4ceb9fe1a85ec53;
        return x ^ (x >> 33);
    }

    fn keyAt(hist: []const u32, end: usize) u64 {
        const a: u64 = hist[end - 2];
        const b: u64 = hist[end - 1];
        const c: u64 = hist[end];
        return mix((a *% 0x9E3779B97F4A7C15) ^ mix(b +% 0x632BE59BD9B4E019) ^ (c << 1)) | 1;
    }

    fn longKeyAt(hist: []const u32, end: usize) u64 {
        var h: u64 = 0x9E3779B97F4A7C15;
        inline for (0..LONG_ORDER) |i| {
            h = mix(h ^ @as(u64, hist[end - i])) +% @as(u64, i);
        }
        return h | 1;
    }

    fn pushSlot(s: *Slot, end: usize) void {
        var w: usize = WAYS - 1;
        while (w > 0) : (w -= 1) s.pos[w] = s.pos[w - 1];
        s.pos[0] = @intCast(end);
        if (s.n < WAYS) s.n += 1;
    }

    fn findSlotRo(self: *const SuffixIndex, tbl: []const Slot, key: u64) ?*const Slot {
        var i: usize = @intCast(key & self.mask);
        var probes: usize = 0;
        while (probes <= self.mask) : (probes += 1) {
            const s = &tbl[i];
            if (s.key == key) return s;
            if (s.key == 0) return null;
            i = (i + 1) & self.mask;
        }
        return null;
    }

    fn findSlot(self: *SuffixIndex, gpa: std.mem.Allocator, is_long: bool, key: u64, insert: bool) !?*Slot {
        const tbl = if (is_long) self.long else self.table;
        var i: usize = @intCast(key & self.mask);
        var probes: usize = 0;
        while (probes <= self.mask) : (probes += 1) {
            const s = &tbl[i];
            if (s.key == key) return s;
            if (s.key == 0) {
                if (!insert) return null;
                s.key = key;
                try self.dirty.append(gpa, @as(u32, @intCast(i)) | (if (is_long) LONG_BIT else 0));
                self.used[@intFromBool(is_long)] += 1;
                return s;
            }
            i = (i + 1) & self.mask;
        }
        return null;
    }

    fn grow(self: *SuffixIndex, gpa: std.mem.Allocator) !void {
        const cap = @min(self.max_cap, (self.mask + 1) * 2);
        if (cap == self.mask + 1) return;
        const new_table = try gpa.alloc(Slot, cap);
        errdefer gpa.free(new_table);
        @memset(new_table, .{});
        const new_long = try gpa.alloc(Slot, cap);
        errdefer gpa.free(new_long);
        @memset(new_long, .{});

        const old_table = self.table;
        const old_long = self.long;
        var old_dirty = self.dirty;
        self.table = new_table;
        self.long = new_long;
        self.mask = cap - 1;
        self.dirty = .empty;
        self.used = .{ 0, 0 };
        defer {
            gpa.free(old_table);
            gpa.free(old_long);
            old_dirty.deinit(gpa);
        }
        try self.dirty.ensureTotalCapacity(gpa, old_dirty.items.len);
        for (old_dirty.items) |d| {
            const is_long = (d & LONG_BIT) != 0;
            const idx: usize = @intCast(d & ~LONG_BIT);
            const src = if (is_long) old_long[idx] else old_table[idx];
            if (try self.findSlot(gpa, is_long, src.key, true)) |dst| dst.* = src;
        }
    }
};

/// Empirical bucketed suffix-vs-DFlash2 arbitration policy (strictly per-request, modeled on Basalt DraftPolicy).
pub const SuffixPolicy = struct {
    pub const BUCKETS: usize = 5;
    const PRIOR_Q = [BUCKETS]f64{ 0.72, 0.88, 0.95, 0.97, 0.985 };
    const PRIOR_N: f64 = 4.0;
    const DECAY: f64 = 0.97;
    const MARGIN: f64 = 0.03;
    pub const BASE_DRAFT_COST_RATIO: f64 = 0.18;

    ok: [BUCKETS]f64 = @splat(0.0),
    bad: [BUCKETS]f64 = @splat(0.0),
    /// Consecutive confirmed full 31+ token suffix copy rounds; reset on miss or non-suffix round.
    full_copy_streak: u8 = 0,

    pub fn bucket(match_len: usize) usize {
        if (match_len < 6) return 0;
        if (match_len < 12) return 1;
        if (match_len < 24) return 2;
        if (match_len < 48) return 3;
        return 4;
    }

    pub fn lookupRate(self: *const SuffixPolicy, match_len: usize) f64 {
        const b = bucket(match_len);
        return (self.ok[b] + PRIOR_N * PRIOR_Q[b]) / (self.ok[b] + self.bad[b] + PRIOR_N);
    }

    /// Update geometric survival estimate for the match-length bucket after verifying a suffix window.
    pub fn observe(self: *SuffixPolicy, match_len: usize, proposed: usize, accepted: usize) void {
        if (proposed == 0) return;
        const b = bucket(match_len);
        const acc_clamped = @min(accepted, proposed);
        self.ok[b] = DECAY * self.ok[b] + @as(f64, @floatFromInt(acc_clamped));
        self.bad[b] = DECAY * self.bad[b] + (if (acc_clamped < proposed) @as(f64, 1.0) else @as(f64, 0.0));
        if (proposed >= 31 and acc_clamped >= 31) {
            self.full_copy_streak = @min(self.full_copy_streak +| 1, 8);
        } else if (acc_clamped < proposed) {
            self.full_copy_streak = 0;
        }
    }

    pub fn resetWideStreak(self: *SuffixPolicy) void {
        self.full_copy_streak = 0;
    }

    /// Choose suffix draft count `k in 0..avail_k` if expected suffix `E[tok]/verify_cost` beats DFlash2's
    /// `E_df/(verify_cost + draft_cost)` by `MARGIN`, else 0 (fall back to DFlash2).
    pub const GB10_DRAFT_COST_RATIO: f64 = 0.09;

    pub fn chooseSuffixLen(
        self: *const SuffixPolicy,
        match_len: usize,
        avail_k: usize,
        row_cost: f64,
        df_acc_ema: f32,
        df_proposed_ema: f32,
        batch_lanes: usize,
    ) usize {
        return self.chooseSuffixLenFor(match_len, avail_k, row_cost, df_acc_ema, df_proposed_ema, batch_lanes, BASE_DRAFT_COST_RATIO, false);
    }

    /// SM-calibrated suffix horizon & arbitration: supports GB10 draft_cost_ratio (0.09 vs sm_120 0.18)
    /// and graph-friendly buckets above 7 drafts ({11, 15, 23, 31}) to avoid CUDA graph churn.
    pub fn chooseSuffixLenFor(
        self: *const SuffixPolicy,
        match_len: usize,
        avail_k: usize,
        row_cost: f64,
        df_acc_ema: f32,
        df_proposed_ema: f32,
        batch_lanes: usize,
        base_draft_ratio: f64,
        bucket_above_7: bool,
    ) usize {
        if (avail_k < 2) return 0;
        const rc = @max(0.0, row_cost);
        const q = self.lookupRate(match_len);
        var best_k: usize = 0;
        var best_rate: f64 = 0.0;
        var expected: f64 = 1.0;
        var qi: f64 = 1.0;
        for (1..avail_k + 1) |k| {
            qi *= q;
            expected += qi;
            // Evaluate graph-friendly buckets to avoid verify CUDA-graph capture churn.
            if (bucket_above_7) {
                if (k > 7 and k != 11 and k != 15 and k != 23 and k != 31 and k != avail_k) continue;
            } else {
                if (k > 15 and k != 23 and k != 31 and k != avail_k) continue;
            }
            const rate = expected / (1.0 + rc * @as(f64, @floatFromInt(k)));
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        const df_k: f64 = std.math.clamp(@as(f64, df_proposed_ema), 1.0, 7.0);
        const df_acc: f64 = @max(0.0, @as(f64, df_acc_ema));
        const lanes_f: f64 = @floatFromInt(@max(1, batch_lanes));
        const draft_ratio = @max(0.0, base_draft_ratio) / @sqrt(lanes_f);
        const df_rate = (1.0 + df_acc) / (1.0 + rc * df_k + draft_ratio);
        if (best_k >= 2 and best_rate > df_rate * (1.0 + MARGIN)) return best_k;
        return 0;
    }

    /// A lone wide card's copy of `k` drafts run on past 31, to at most four times the tokens that matched already: the
    /// fixed width (few verify graphs) of the best expected tokens per verify time at `row_cost`. A shorter copy stays.
    pub fn widenCopy(self: *const SuffixPolicy, k: usize, match_len: usize, avail: usize, row_cost: f64) usize {
        // Require at least one confirmed full-31 copy round before widening past 31 to avoid
        // cold wide-graph capture and verify overshoot on short thinking-on prompt quotes.
        if (k != 31 or self.full_copy_streak == 0) return k;
        const q = self.lookupRate(match_len);
        const limit = 4.0 * @as(f64, @floatFromInt(match_len));
        var best_k = k;
        var best_rate: f64 = 0.0;
        for ([_]usize{ 31, 63, 127 }) |w| {
            const wf: f64 = @floatFromInt(w);
            if (w > avail or (w > 31 and wf > limit)) break;
            const expected = if (q < 1.0) (1.0 - std.math.pow(f64, q, wf + 1.0)) / (1.0 - q) else wf + 1.0;
            const rate = expected / (1.0 + row_cost * wf);
            if (rate > best_rate) {
                best_rate = rate;
                best_k = w;
            }
        }
        return best_k;
    }
};

test "SuffixIndex: dual-table O(1) match prefers longest match and preserves long matches under trigram crowding" {
    const gpa = std.testing.allocator;
    var idx = try SuffixIndex.init(gpa, 4, 32, 4096);
    defer idx.deinit(gpa);

    var hist: std.ArrayList(u32) = .empty;
    defer hist.deinit(gpa);
    // An early 8-token sequence followed by unique continuation 901..905.
    const anchor_seq = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    try hist.appendSlice(gpa, &anchor_seq);
    try hist.appendSlice(gpa, &.{ 901, 902, 903, 904, 905 });
    // Crowd the trailing trigram (15, 16, 17) WAYS + 4 times with different prefixes and continuations.
    for (0..SuffixIndex.WAYS + 4) |i| {
        try hist.appendSlice(gpa, &.{ @intCast(500 + i), 15, 16, 17, @intCast(700 + i) });
    }
    // End with the full 8-token sequence: trigram table evicted the original, long table must still find it!
    try hist.appendSlice(gpa, &anchor_seq);
    try idx.sync(gpa, hist.items);

    var out: [8]u32 = undefined;
    const p = idx.propose(&out);
    try std.testing.expectEqual(@as(usize, 8), p.match_len);
    try std.testing.expectEqual(@as(usize, 8), p.count);
    try std.testing.expectEqualSlices(u32, &.{ 901, 902, 903, 904, 905 }, out[0..5]);
}

test "SuffixIndex: per-request reset and deinit guarantee zero cross-request leakage" {
    const gpa = std.testing.allocator;
    var idx = try SuffixIndex.init(gpa, 4, 32, 4096);
    defer idx.deinit(gpa);

    const req1 = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4 };
    try idx.sync(gpa, &req1);
    var out: [8]u32 = undefined;
    const p1 = idx.propose(&out);
    try std.testing.expectEqual(@as(usize, 4), p1.match_len);
    try std.testing.expectEqualSlices(u32, &.{ 5, 6, 7, 8 }, out[0..4]);

    // A fresh request with only the suffix prefix (no in-request repetition) must see ZERO hits after reset.
    idx.reset();
    try idx.sync(gpa, &.{ 1, 2, 3, 4 });
    const p2 = idx.propose(&out);
    try std.testing.expectEqual(@as(usize, 0), p2.count);
    try std.testing.expectEqual(@as(usize, 0), p2.match_len);
}

test "SuffixPolicy: strong matches beat DFlash2, repeated misses adapt bucket down to DFlash2 fallback" {
    var pol: SuffixPolicy = .{};
    // Strong 12-token match with 12 available tokens beats DFlash2 (acc_ema=3.0) and uses full continuation.
    const k_strong = pol.chooseSuffixLen(12, 12, 0.035, 3.0, 6.0, 1);
    try std.testing.expect(k_strong >= 10);

    // Long 24-token verbatim match with 31 available tokens expands to full 31-token verify window (32 rows).
    try std.testing.expectEqual(@as(usize, 31), pol.chooseSuffixLen(24, 31, 0.035, 3.0, 6.0, 1));

    // Short 4-token match under high DFlash2 acceptance (5.5) falls back to DFlash2.
    try std.testing.expectEqual(@as(usize, 0), pol.chooseSuffixLen(4, 6, 0.035, 5.5, 7.0, 1));

    // Repeated 0-accept observations in bucket 0 drive lookupRate down and disable bucket 0 fallback.
    for (0..6) |_| pol.observe(4, 4, 0);
    try std.testing.expect(pol.lookupRate(4) < 0.45);
    try std.testing.expectEqual(@as(usize, 0), pol.chooseSuffixLen(4, 8, 0.035, 2.0, 5.0, 1));
}

test "SuffixPolicy: a copy granted in full runs on only past a long match, and a shorter grant stays" {
    var pol: SuffixPolicy = .{};
    // Unconfirmed first copy (e.g. short prompt quote during thinking) stays at 31.
    try std.testing.expectEqual(@as(usize, 31), pol.widenCopy(31, 128, 400, 0.024));
    for (0..40) |_| pol.observe(128, 31, 31);
    try std.testing.expectEqual(@as(usize, 127), pol.widenCopy(31, 128, 400, 0.024));
    try std.testing.expectEqual(@as(usize, 63), pol.widenCopy(31, 128, 90, 0.024));
    try std.testing.expectEqual(@as(usize, 31), pol.widenCopy(31, 8, 400, 0.024));
    try std.testing.expectEqual(@as(usize, 12), pol.widenCopy(12, 128, 400, 0.024));
    // Returning to non-suffix decoding resets the confirmed copy streak.
    pol.resetWideStreak();
    try std.testing.expectEqual(@as(usize, 31), pol.widenCopy(31, 128, 400, 0.024));
    pol.observe(128, 31, 31);
    try std.testing.expectEqual(@as(usize, 127), pol.widenCopy(31, 128, 400, 0.024));
    for (0..40) |_| pol.observe(128, 31, 2);
    try std.testing.expectEqual(@as(usize, 31), pol.widenCopy(31, 128, 400, 0.024));
}

test "SuffixIndex: 128-token horizon and 16-way slots disambiguate repeated structured blocks" {
    const gpa = std.testing.allocator;
    var idx = try SuffixIndex.init(gpa, SuffixIndex.DEFAULT_MIN_MATCH, SuffixIndex.DEFAULT_MAX_MATCH, 8192);
    defer idx.deinit(gpa);

    var hist: std.ArrayList(u32) = .empty;
    defer hist.deinit(gpa);
    // 10 repeated blocks: unique id token + 48 identical boilerplate tokens + unique next-block marker.
    for (0..10) |b| {
        try hist.append(gpa, @intCast(1000 + b));
        for (0..48) |t| try hist.append(gpa, @intCast(2000 + t));
        try hist.append(gpa, @intCast(3000 + b));
    }
    // Query with block 1's unique id + the 48 identical boilerplate tokens: must match block 1 (not block 9!).
    try hist.append(gpa, 1001);
    for (0..48) |t| try hist.append(gpa, @intCast(2000 + t));
    try idx.sync(gpa, hist.items);

    var out: [4]u32 = undefined;
    const prop = idx.propose(&out);
    try std.testing.expectEqual(@as(usize, 49), prop.match_len);
    try std.testing.expectEqual(@as(u32, 3001), out[0]);

    // 5-token coincidental match is rejected under DEFAULT_MIN_MATCH = 6.
    idx.reset();
    try idx.sync(gpa, &.{ 10, 11, 12, 13, 14, 99, 10, 11, 12, 13, 14 });
    const short_prop = idx.propose(&out);
    try std.testing.expectEqual(@as(usize, 0), short_prop.count);
}

test {
    _ = @import("drafts_cost.zig");
}
