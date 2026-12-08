//! DFlash2's path selector: each draft among its row's 16 likeliest, scored by the previous draft's codebook row.
const std = @import("std");
const df = @import("dflash.zig");
const CW = df.CW;
const RANK = df.RANK;
const TOPK = df.TOPK;

fn bf(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

/// Stream `i`'s `p_rows` drafts: each row's best of 16 by logit plus codebook score, and that pick's chance.
pub fn select(dr: *const df.Drafter, i: usize, q: df.Req, p_rows: usize) void {
    selectSlice(dr, dr.cand, dr.gh, i, q, p_rows, false, false);
}

/// Bit-exact selector reading `cand` and `gh` slices directly (optional software prefetch of `dr.succ` rows).
pub fn selectSlice(dr: *const df.Drafter, cand: []const i32, gh: []const f32, i: usize, q: df.Req, p_rows: usize, prefetch: bool, banded: bool) void {
    selectSliceLse(dr, cand, gh, null, i, q, p_rows, prefetch, banded);
}

/// Host reference matching GPU `df_select`: when `tail_lse` is provided (`[M * 2]f32` of `(m_all, l_tail)`),
/// calibrates top-16 softmax against the exact non-top-16 vocabulary tail mass.
pub fn selectSliceLse(dr: *const df.Drafter, cand: []const i32, gh: []const f32, tail_lse: ?[]const f32, i: usize, q: df.Req, p_rows: usize, prefetch: bool, banded: bool) void {
    var prev: usize = q.anchor;
    const stride = if (dr.head64) p_rows else df.BLOCK;
    for (1..p_rows + 1) |t| {
        const r = if (dr.head64) i * stride + (t - 1) else i * stride + t;
        const blk = cand[r * CW ..][0..CW];
        const g = gh[r * RANK ..][0..RANK];
        const P = dr.pred[prev * RANK ..][0..RANK];
        if (prefetch) {
            // Issue parallel DRAM prefetches across all 16 candidate rows while computing pg = P * g.
            for (0..TOPK) |m| {
                const raw_id: usize = @intCast(blk[m]);
                const gid = if (banded and raw_id >= df.BAND0_N) raw_id + df.BAND_SHIFT else raw_id;
                const row_ptr = dr.succ.ptr + gid * RANK;
                @prefetch(row_ptr, .{ .rw = .read, .locality = 1, .cache = .data });
                @prefetch(row_ptr + 64, .{ .rw = .read, .locality = 1, .cache = .data });
                @prefetch(row_ptr + 128, .{ .rw = .read, .locality = 1, .cache = .data });
                @prefetch(row_ptr + 192, .{ .rw = .read, .locality = 1, .cache = .data });
            }
        }
        var pg: [RANK]f32 = undefined;
        for (&pg, P, g) |*o, p, x| o.* = bf(p) * x;
        var sc: [TOPK]f32 = undefined;
        var best: usize = 0;
        for (0..TOPK) |m| {
            const raw_id: usize = @intCast(blk[m]);
            const gid = if (banded and raw_id >= df.BAND0_N) raw_id + df.BAND_SHIFT else raw_id;
            const Sc = dr.succ[gid * RANK ..][0..RANK];
            var dot: f32 = 0;
            for (pg, Sc) |a, b| dot += a * bf(b);
            sc[m] = @as(f32, @bitCast(blk[TOPK + m])) + dot;
            if (sc[m] > sc[best]) best = m;
        }
        const top_s: f64 = @as(f64, sc[best]) / dr.temp;
        var m_ref: f64 = top_s;
        var tail_term: f64 = 0;
        if (tail_lse) |tl| if (dr.temp == 1.0) {
            const m_t: f64 = tl[2 * r];
            const l_t: f64 = tl[2 * r + 1];
            if (std.math.isFinite(m_t) and l_t > 0) {
                m_ref = @max(top_s, m_t);
                tail_term = l_t * @exp(m_t - m_ref);
            }
        };
        var z: f64 = 0;
        for (sc) |x| z += @exp(@as(f64, x) / dr.temp - m_ref);
        const best_raw: usize = @intCast(blk[best]);
        const best_id = if (banded and best_raw >= df.BAND0_N) best_raw + df.BAND_SHIFT else best_raw;
        q.out[t - 1] = @intCast(best_id);
        const denom = z + tail_term;
        q.probs[t - 1] = if (denom > 0) @exp(top_s - m_ref) / denom else 0;
        prev = best_id;
    }
}

const max_workers = 3;

const SelectPool = struct {
    const Job = struct {
        dr: *const df.Drafter = undefined,
        cand: []const i32 = &.{},
        gh: []const f32 = &.{},
        active: []const df.Req = &.{},
        p_rows: usize = 0,
        per: usize = 0,
        n_workers: usize = 1,
        banded_mask: u64 = 0,
    };

    var init_once = std.atomic.Value(u8).init(0); // 0=uninit, 1=initing, 2=ready, 3=failed
    var epoch = std.atomic.Value(u32).init(0);
    var done = std.atomic.Value(u32).init(0);
    var job: Job = .{};

    fn futexWait(addr: *const u32, expected: u32) void {
        if (comptime @import("builtin").os.tag == .linux) {
            _ = std.os.linux.futex_4arg(addr, .{ .cmd = .WAIT, .private = true }, expected, null);
        } else {
            std.Thread.yield() catch {};
        }
    }

    fn futexWake(addr: *const u32, n: u32) void {
        if (comptime @import("builtin").os.tag == .linux) {
            _ = std.os.linux.futex_3arg(addr, .{ .cmd = .WAKE, .private = true }, n);
        }
    }

    fn workerLoop(wid: usize) void {
        var seen: u32 = 0;
        while (true) {
            var cur = epoch.load(.acquire);
            var spins: u32 = 0;
            while (cur == seen) {
                spins += 1;
                if (spins < 4000) {
                    std.atomic.spinLoopHint();
                } else {
                    futexWait(&epoch.raw, seen);
                    spins = 0;
                }
                cur = epoch.load(.acquire);
            }
            seen = cur;
            if (wid < job.n_workers) {
                const lo = wid * job.per;
                const hi = @min(job.active.len, lo + job.per);
                if (lo < hi) {
                    for (lo..hi) |idx| selectSlice(job.dr, job.cand, job.gh, idx, job.active[idx], job.p_rows, true, (job.banded_mask & (@as(u64, 1) << @intCast(idx))) != 0);
                }
            }
            _ = done.fetchAdd(1, .release);
        }
    }

    fn ensure() bool {
        const s = init_once.load(.acquire);
        if (s == 2) return true;
        if (s == 3) return false;
        if (init_once.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
            for (0..max_workers) |w| {
                const t = std.Thread.spawn(.{}, workerLoop, .{w + 1}) catch {
                    init_once.store(3, .release);
                    return false;
                };
                t.detach();
            }
            init_once.store(2, .release);
            return true;
        }
        while (init_once.load(.acquire) == 1) std.atomic.spinLoopHint();
        return init_once.load(.acquire) == 2;
    }

    fn run(dr: *const df.Drafter, cand: []const i32, gh: []const f32, active: []const df.Req, p_rows: usize, n_workers: usize, banded_mask: u64) bool {
        if (!ensure()) return false;
        const per = (active.len + n_workers - 1) / n_workers;
        job = .{ .dr = dr, .cand = cand, .gh = gh, .active = active, .p_rows = p_rows, .per = per, .n_workers = n_workers, .banded_mask = banded_mask };
        done.store(0, .release);
        _ = epoch.fetchAdd(1, .acq_rel);
        futexWake(&epoch.raw, max_workers);
        const hi0 = @min(active.len, per);
        for (0..hi0) |idx| selectSlice(dr, cand, gh, idx, active[idx], p_rows, true, (banded_mask & (@as(u64, 1) << @intCast(idx))) != 0);
        while (done.load(.acquire) < max_workers) std.atomic.spinLoopHint();
        return true;
    }
};

/// Bit-exact prefetched + multi-threaded batch selection across `active` streams (up to 4 threads for S >= 4).
pub fn selectBatch(dr: *const df.Drafter, cand: []const i32, gh: []const f32, active: []const df.Req, p_rows: usize, banded_mask: u64) void {
    const n = active.len;
    if (n < 4) {
        for (active, 0..) |q, i| selectSlice(dr, cand, gh, i, q, p_rows, true, (banded_mask & (@as(u64, 1) << @intCast(i))) != 0);
        return;
    }
    const n_workers: usize = @min(@as(usize, 4), n / 2);
    if (SelectPool.run(dr, cand, gh, active, p_rows, n_workers, banded_mask)) return;
    const Worker = struct {
        fn run(dr_: *const df.Drafter, cand_: []const i32, gh_: []const f32, act: []const df.Req, pr: usize, lo: usize, hi: usize, bm: u64) void {
            for (lo..hi) |idx| selectSlice(dr_, cand_, gh_, idx, act[idx], pr, true, (bm & (@as(u64, 1) << @intCast(idx))) != 0);
        }
    };
    const per = (n + n_workers - 1) / n_workers;
    var threads: [3]?std.Thread = @splat(null);
    for (1..n_workers) |w| {
        const lo = w * per;
        const hi = @min(n, lo + per);
        if (lo >= hi) continue;
        threads[w - 1] = std.Thread.spawn(.{}, Worker.run, .{ dr, cand, gh, active, p_rows, lo, hi, banded_mask }) catch null;
        if (threads[w - 1] == null) Worker.run(dr, cand, gh, active, p_rows, lo, hi, banded_mask);
    }
    Worker.run(dr, cand, gh, active, p_rows, 0, @min(n, per), banded_mask);
    for (threads) |mt| if (mt) |t| t.join();
}

test "selectSliceLse calibrates top-16 probability against full-vocab tail_lse without altering chosen token" {
    const alloc = std.testing.allocator;
    const vocab_sub = 32;
    const pred = try alloc.alloc(u16, vocab_sub * RANK);
    defer alloc.free(pred);
    const succ = try alloc.alloc(u16, vocab_sub * RANK);
    defer alloc.free(succ);
    @memset(pred, 0);
    @memset(succ, 0);
    const cand = try alloc.alloc(i32, CW);
    defer alloc.free(cand);
    const gh = try alloc.alloc(f32, RANK);
    defer alloc.free(gh);
    @memset(gh, 0);
    for (0..TOPK) |m| {
        cand[m] = @intCast(m);
        cand[TOPK + m] = @bitCast(@as(f32, if (m == 0) 2.0 else 0.0));
    }
    var dr: df.Drafter = undefined;
    dr.pred = pred;
    dr.succ = succ;
    dr.temp = 1.0;
    dr.head64 = true;
    var slot: df.Slot = undefined;
    var out_no_lse: [df.BLOCK - 1]u32 = undefined;
    var prob_no_lse: [df.BLOCK - 1]f64 = undefined;
    var out_lse: [df.BLOCK - 1]u32 = undefined;
    var prob_lse: [df.BLOCK - 1]f64 = undefined;
    const q0: df.Req = .{ .slot = &slot, .pos = 1, .n = 0, .anchor = 0, .out = &out_no_lse, .probs = &prob_no_lse };
    const q1: df.Req = .{ .slot = &slot, .pos = 1, .n = 0, .anchor = 0, .out = &out_lse, .probs = &prob_lse };
    selectSliceLse(&dr, cand, gh, null, 0, q0, 1, false, false);
    // Large residual vocab mass (m_t = 2.0, l_t = 10.0) should substantially reduce calibrated confidence.
    const tl = [_]f32{ 2.0, 10.0 };
    selectSliceLse(&dr, cand, gh, &tl, 0, q1, 1, false, false);
    try std.testing.expectEqual(out_no_lse[0], out_lse[0]);
    try std.testing.expect(prob_lse[0] < prob_no_lse[0] * 0.5);
    const expected_z = 1.0 + 15.0 * @exp(-2.0) + 10.0;
    try std.testing.expectApproxEqAbs(1.0 / expected_z, prob_lse[0], 1e-6);
}
