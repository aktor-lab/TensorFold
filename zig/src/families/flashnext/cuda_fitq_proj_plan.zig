//! Flash-Next FITQ projection split planning, call span grouping and matmul dispatch helpers.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const fm = @import("cuda_fitq_matrix.zig");
const fp = @import("cuda_fitq_proj.zig");
const fq = cuda.fitq;
const Q4 = wt.Q4;
const Kernels = @import("cuda_batch_kernels.zig").Kernels;
const most = fp.most;
const Call = fp.Call;
const Kit = fp.Kit;
const head_block = fp.head_block;
const ybf_width = fp.ybf_width;
const tail_bytes = fp.tail_bytes;
const vocab = wt.vocab;
const ops = @import("cuda_batch_ops.zig");

pub fn wideSplitOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return true;
}

/// On by default: a decode launch of fewer 128-row blocks than SMs runs the narrow driver (fitq_narrow.cuh, its own
pub fn narrowOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return true;
}

/// The narrow driver's segment for a plain8 launch's 5-16 rows, or null where it is the 1-4-row one.
pub fn narrowRows(seg: fq.Seg, code: fq.Code, sms: u32) ?fq.Seg {
    if (code != .plain8) return null;
    const kt: u32 = @intCast(seg.kt);
    const nb: u32 = @intCast(@divExact(seg.n128, 128));
    const whole = @max(1, kt / fq.host.narrow_cta_kts);
    var s = seg;
    _ = fq.host.planNarrowSplits((&s)[0..1], fq.host.narrowSplitsUpTo(kt, nb, sms, code, @min(whole, fq.host.narrowSplitsMost(kt, nb, sms))));
    return if (s.nks == seg.nks and s.kts == seg.kts) null else s;
}

/// The fewest decode rows a narrow launch of `code` takes the narrow driver at (fq.narrowFrom).
pub fn narrowFromOf(code: fq.Code, seg: fq.Seg) ?u32 {
    _ = seg;
    return fq.narrowFrom(code);
}

const narrow: u32 = 24;

/// The blocks of a launch's planned segments when it takes the wide / one-wave splits, else 0.
fn narrowBlocks(segs: []const fq.Seg, code: fq.Code) u32 {
    _ = code;
    if (segs.len != 1) return 0;
    var nb: u32 = 0;
    for (segs) |s| nb += @intCast(@divExact(s.n128, 128));
    return if (nb > narrow) 0 else nb;
}

/// A narrow launch's one-wave split for the `ntx` decode instance: min(grid / nb, kt / floor); 0 unless above the plan.
pub fn waveSplit(k: *const fq.Kernels, segs: []const fq.Seg, code: fq.Code, ntx: u32) u32 {
    const nb = narrowBlocks(segs, code);
    if (nb == 0) return 0;
    const sh = k.splitShape(code, ntx);
    const f = @min(sh.slots / nb, @as(u32, @intCast(segs[0].kt)) / sh.min_kts);
    return if (f > @as(u32, @intCast(segs[0].nks))) f else 0;
}

/// fitq_plan.plan's `force` for a launch's segments: 0 (its own split) unless wideSplitOn and a narrow launch.
pub fn wideSplit(segs: []const fq.Seg, code: fq.Code, sms: u32) u32 {
    if (!wideSplitOn()) return 0;
    const nb = narrowBlocks(segs, code);
    if (nb == 0) return 0;
    return (2 * sms + nb - 1) / nb;
}

/// Value-sum u4v path (mma_u4) for 1..8 rows; off on wide sm_120 (sms >= 160) and GB10 sm_121 (native u8 IMMA).
pub fn useU4v(code: fq.Code, rows: u32, sm: u32, sms: u32) bool {
    if (sm == 121 or sms >= 160) return false;
    return ((code == .t4 or code == .t3p5) and rows <= 8) or (code.fq10() and rows <= 4);
}

/// Compact decode-once (predec1w + pre1c_w3) for non-plain8 prefill on 99 KiB wide Blackwell (sms >= 160 only).
pub fn compactOnceFits(code: fq.Code, blocks: u32, rows: u32, sms: u32) bool {
    return sms >= 160 and code != .plain8 and rows >= 384 and blocks >= 8;
}

/// The kit's rows: bf16 rows for `proj_cap` rows at 0, the exact tail's for `cap` rows, then the head's block.
pub const RowsLayout = struct { tail: usize, head: usize, head_rows: usize, bytes: usize };

pub fn rowsLayout(cap: usize, proj_cap: usize) RowsLayout {
    const head_rows = @min(cap, head_block);
    const tail = aligned(proj_cap * ybf_width * 2);
    const head = tail + aligned(cap * tail_bytes);
    return .{ .tail = tail, .head = head, .head_rows = head_rows, .bytes = head + aligned(head_rows * vocab * 2) };
}

/// The projection rows a pass of `cap` rows runs at most: four times the pass's rows when an MTP head drafts.
pub fn projRows(cap: usize, drafting: bool) usize {
    return if (drafting) wt.streams * cap else cap;
}

/// Members [at, end) of a call's order in one launch; `produce`: its input group's producer runs first.
pub const Span = struct { at: usize, end: usize, produce: bool };

/// The call's members ordered by input group (K, signs, block) then code, cut into launches; returns the count.
pub fn spans(c: Call, order: *[most]usize, out: *[most]Span) usize {
    for (order[0..c.n], 0..) |*o, i| o.* = i;
    std.mem.sort(usize, order[0..c.n], c, lessMember);
    var count: usize = 0;
    var at: usize = 0;
    while (at < c.n) : (count += 1) {
        const f = c.ms[order[at]];
        var end = at + 1;
        while (end < c.n and sameLaunch(f, c.ms[order[end]])) end += 1;
        out[count] = .{ .at = at, .end = end, .produce = at == 0 or !sameInput(f, c.ms[order[at - 1]]) };
        at = end;
    }
    return count;
}

pub fn aligned(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

fn sameInput(a: fm.Fq, b: fm.Fq) bool {
    return a.m.k == b.m.k and a.isign == b.isign and a.m.rot_in == b.m.rot_in;
}

fn sameLaunch(a: fm.Fq, b: fm.Fq) bool {
    return sameInput(a, b) and a.m.code == b.m.code;
}

fn lessMember(c: Call, i: usize, j: usize) bool {
    const a = c.ms[i];
    const b = c.ms[j];
    if (a.m.k != b.m.k) return a.m.k < b.m.k;
    if (a.isign != b.isign) return a.isign < b.isign;
    if (a.m.rot_in != b.m.rot_in) return a.m.rot_in < b.m.rot_in;
    if (a.m.code != b.m.code) return @backingInt(a.m.code) < @backingInt(b.m.code);
    return i < j;
}

/// tiles.matmul's FITQ arm: sk 1 into `out` (bf16 rows), else into `part` as one fp32 slice (the K slices' form).
pub fn matmul(k: *const Kernels, s: cuda.Stream, x: u64, w: Q4, out: u64, part: u64, native_part: u64, m: usize, sk: usize) !usize {
    const kit = k.fitq orelse return error.UnsupportedQuantization;
    const f = w.fitq.?;
    const y = if (sk == 1) out else kit.ybf;
    const tail = f.tail orelse {
        try kit.run(s, try kit.table(f.first(), y), x, m);
        if (sk == 1) return 1;
        try kit.widen(s, kit.ybf, part, m * w.n);
        return 1;
    };
    // in_proj_b|a: the native lane's bf16 rows in their columns of the stitched rows, apart from the FITQ members'
    const at = y + @as(u64, f.tail_col) * 2;
    if (kit.side) |sd| {
        try sd.fork.record(s);
        try sd.stream.wait(sd.fork);
        try exactTail(k, kit, sd.stream, x, w, tail, at, native_part, m);
        try sd.join.record(sd.stream);
        try kit.run(s, try kit.table(f.first(), y), x, m);
        try s.wait(sd.join);
    } else {
        try kit.run(s, try kit.table(f.first(), y), x, m);
        try exactTail(k, kit, s, x, w, tail, at, native_part, m);
    }
    if (sk == 1) return 1;
    try kit.widen(s, kit.ybf, part, m * w.n);
    return 1;
}

/// The exact tail's rows into column `at` of the stitched rows: written there by the slices' reduce when the lane's
fn exactTail(k: *const Kernels, kit: *const Kit, s: cuda.Stream, x: u64, w: Q4, tw: anytype, at: u64, native_part: u64, m: usize) !void {
    if (try k.native_lane.matmulCols(s, x, w.k, m, tw, at, w.n, native_part)) return;
    try k.nativeMatmul(s, x, w.k, m, tw, kit.tail, native_part, .bf16);
    try ops.copyCols(k, s, kit.tail, tw.n, at, w.n, tw.n, m);
}

test {
    _ = @import("cuda_fitq_proj_test.zig");
}
