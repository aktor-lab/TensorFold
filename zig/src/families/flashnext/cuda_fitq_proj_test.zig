//! FITQ calls cut into launches without a card: one producer an input group, one launch a code within it.
const std = @import("std");
const cuda = @import("cuda");
const fp = @import("cuda_fitq_proj.zig");
const fm = @import("cuda_fitq_matrix.zig");

const t = std.testing;

fn member(code: cuda.fitq.Code, n: u32, k: u32, rot_in: u32, isign: u64, w: u64) fm.Fq {
    return .{ .m = .{ .code = code, .w = w, .n = n, .k = k, .srow = 0, .rot_in = rot_in, .unit = 1 }, .isign = isign };
}

fn callOf(ms: []const fm.Fq) fp.Call {
    var c: fp.Call = .{};
    for (ms) |m| {
        c.ms[c.n] = m;
        c.outs[c.n] = 0x1000 * (c.n + 1);
        c.ldo[c.n] = m.m.n;
        c.n += 1;
    }
    return c;
}

test "FITQ calls: q, k, v and the indexer reading one input group are one producer and one launch" {
    const c = callOf(&.{ member(.t3, 12288, 2560, 512, 64, 1), member(.t3, 512, 2560, 512, 64, 2), member(.t3, 512, 2560, 512, 64, 3), member(.t3, 640, 2560, 512, 64, 4) });
    var order: [fp.most]usize = undefined;
    var sp: [fp.most]fp.Span = undefined;
    try t.expectEqual(@as(usize, 1), fp.spans(c, &order, &sp));
    try t.expectEqual(fp.Span{ .at = 0, .end = 4, .produce = true }, sp[0]);
    try t.expectEqualSlices(usize, &.{ 0, 1, 2, 3 }, order[0..4]);
}

test "FITQ calls: another code is another launch on the same rows, other signs another producer" {
    const c = callOf(&.{ member(.t4, 12288, 2560, 512, 64, 1), member(.t3, 512, 2560, 512, 128, 2), member(.t3, 512, 2560, 512, 64, 3), member(.plain8, 640, 2560, 512, 64, 4) });
    var order: [fp.most]usize = undefined;
    var sp: [fp.most]fp.Span = undefined;
    try t.expectEqual(@as(usize, 4), fp.spans(c, &order, &sp));
    // signs 64: t3 (3rd), t4 (1st), plain8 (4th) share one producer; signs 128 (2nd) has its own
    try t.expectEqualSlices(usize, &.{ 2, 0, 3, 1 }, order[0..4]);
    try t.expectEqualSlices(bool, &.{ true, false, false, true }, &.{ sp[0].produce, sp[1].produce, sp[2].produce, sp[3].produce });
}

test "FITQ prompt rows: decode-once from 1,024 rows, when its 256-token waves cost less than the prompt kernel's" {
    try t.expect(!fp.onceFits(128, 1023, 74)); // the linear-attention input below once_rows
    try t.expect(fp.onceFits(128, 1024, 74)); // the linear-attention input: 7 once waves against 14
    try t.expect(!fp.onceFits(20, 1024, 74)); // an out projection: 2 once waves against 3
    try t.expect(fp.onceFits(20, 1536, 70)); // an out projection at a 16 x 3k pass: 2 against 4 (measured 274 vs 364 us
    try t.expect(fp.onceFits(20, 2048, 74)); // an out projection: 3 against 5
    try t.expect(!fp.onceFits(3, 1536, 70)); // the read-out's down: 1 wave each (measured 193 vs 138 us)
    try t.expect(fp.onceFits(3, 4096, 70)); // the read-out's down: 1 against 2 (measured 198 vs 272 us)
    try t.expect(!fp.onceFits(3, 8192, 74)); // the read-out's down: 2 against 3
}

test "FITQ verify rows: one decode launch to 64 rows, 65-128 where quartersFit, else the prompt kernel" {
    for ([_]u32{ 1, 16, 17, 24, 32, 33, 40, 48, 49, 64 }) |r| try t.expect(fp.decodes(r, true, false));
    for ([_]u32{ 65, 96, 128, 136 }) |r| try t.expect(!fp.decodes(r, true, false));
    for ([_]u32{ 65, 96, 128 }) |r| try t.expect(fp.decodes(r, true, true));
    try t.expect(!fp.decodes(136, true, true));
    // TF_FLASHNEXT_FITQ_CHUNK=0: 1-16 rows as before, every count past 16 on the prompt kernel
    for ([_]u32{ 1, 16 }) |r| try t.expect(fp.decodes(r, false, false));
    for ([_]u32{ 17, 32, 33, 64, 65, 96, 128 }) |r| try t.expect(!fp.decodes(r, false, true));
}

const Code = cuda.fitq.Code;
const Rule = *const fn (Code, []const cuda.fitq.Seg, u32) bool;
/// Launch shapes (N members, K): Flash Next one card, one card of two (`2`), and launches the bars did not time.
const Shape = enum { attn_in, la_in, out, attn_in2, la_in2, out2, qkv, ple_key, ple_val, hc_up, head, glm_mla_out };
const shapes = std.enums.EnumArray(Shape, struct { ns: []const u32, k: u32 }).init(.{
    .attn_in = .{ .ns = &.{ 12288, 512, 512, 640 }, .k = 2560 },
    .la_in = .{ .ns = &.{ 10240, 6144 }, .k = 2560 },
    .out = .{ .ns = &.{2560}, .k = 6144 },
    .attn_in2 = .{ .ns = &.{ 6144, 256, 256, 320 }, .k = 2560 },
    .la_in2 = .{ .ns = &.{ 5120, 3072 }, .k = 2560 },
    .out2 = .{ .ns = &.{2560}, .k = 3072 },
    .qkv = .{ .ns = &.{ 12288, 512, 512 }, .k = 2560 },
    .ple_key = .{ .ns = &.{10240}, .k = 2560 },
    .ple_val = .{ .ns = &.{2560}, .k = 2560 },
    .hc_up = .{ .ns = &.{10240}, .k = 320 },
    .head = .{ .ns = &.{248320}, .k = 2560 },
    .glm_mla_out = .{ .ns = &.{4096}, .k = 16384 },
});
/// The cells on `_16`, named (K=2560 55..128-block in-projections and out-projection); every other on prompt.
const routed = [_]struct { code: Code, shape: Shape, to: u32 }{
    .{ .code = .t2, .shape = .attn_in, .to = 128 },     .{ .code = .t2, .shape = .la_in, .to = 128 },
    .{ .code = .t2, .shape = .attn_in2, .to = 128 },    .{ .code = .t2, .shape = .la_in2, .to = 128 },
    .{ .code = .t2, .shape = .qkv, .to = 128 },         .{ .code = .t2, .shape = .ple_key, .to = 128 },
    .{ .code = .t2, .shape = .out, .to = 128 },         .{ .code = .t2p5, .shape = .attn_in, .to = 128 },
    .{ .code = .t2p5, .shape = .la_in, .to = 128 },     .{ .code = .t2p5, .shape = .attn_in2, .to = 128 },
    .{ .code = .t2p5, .shape = .la_in2, .to = 128 },    .{ .code = .t2p5, .shape = .qkv, .to = 128 },
    .{ .code = .t2p5, .shape = .ple_key, .to = 128 },   .{ .code = .t2p5, .shape = .out, .to = 128 },
    .{ .code = .t3, .shape = .attn_in, .to = 128 },     .{ .code = .t3, .shape = .la_in, .to = 128 },
    .{ .code = .t3, .shape = .attn_in2, .to = 128 },    .{ .code = .t3, .shape = .la_in2, .to = 128 },
    .{ .code = .t3, .shape = .qkv, .to = 128 },         .{ .code = .t3, .shape = .ple_key, .to = 128 },
    .{ .code = .t3, .shape = .out, .to = 128 },         .{ .code = .plain8, .shape = .attn_in, .to = 128 },
    .{ .code = .plain8, .shape = .la_in, .to = 96 },    .{ .code = .plain8, .shape = .attn_in2, .to = 128 },
    .{ .code = .plain8, .shape = .la_in2, .to = 128 },  .{ .code = .plain8, .shape = .qkv, .to = 128 },
    .{ .code = .plain8, .shape = .ple_key, .to = 128 }, .{ .code = .plain8, .shape = .out, .to = 128 },
    .{ .code = .t3p5, .shape = .out, .to = 128 },       .{ .code = .t4, .shape = .out, .to = 128 },
    .{ .code = .t5, .shape = .out, .to = 128 },         .{ .code = .t6, .shape = .out, .to = 128 },
};
const Cell = struct { code: Code, shape: Shape, rows: u32 };

fn wanted(c: Cell) bool {
    if (c.rows <= 64 or c.rows > 128) return false;
    for (routed) |r| if (r.code == c.code and r.shape == c.shape) return c.rows <= r.to;
    return false;
}

/// The first cell where `rule` and the named cells disagree; null: none.
fn firstWrong(rule: Rule) ?Cell {
    for (std.enums.values(Code)) |code| for (std.enums.values(Shape)) |shape| {
        const sh = shapes.get(shape);
        var segs: [4]cuda.fitq.Seg = undefined;
        for (segs[0..sh.ns.len], sh.ns) |*s, n| {
            s.* = .{ .n = @intCast(n), .n128 = @intCast(cuda.fitq.host.rows128(n)), .kt = @intCast((sh.k + 63) / 64), .w = 0, .kts = 0, .nks = 0, .ntok = 0, .tok_in = 0, .xq = 0, .ldx = 0, .xamax = 0, .xsum = 0, .acc = 0, .cnt = 0, .out = 0, .ldo = 0, .srow = 0, .osign = 0, .bo = 1, .g = 0, .c = 0, .unit0 = 0, .units = 0, .b0 = 0 };
        }
        for ([_]u32{ 1, 16, 17, 64, 65, 72, 80, 96, 97, 104, 112, 128, 129, 136 }) |rows| {
            const c: Cell = .{ .code = code, .shape = shape, .rows = rows };
            if (rule(code, segs[0..sh.ns.len], rows) != wanted(c)) return c;
        }
    };
    return null;
}

/// Planted: the half-size out-projection (K 3072, untimed) on `_16`, which must stay on prompt.
fn plantedOut2(code: Code, segs: []const cuda.fitq.Seg, rows: u32) bool {
    return fp.quartersFit(code, segs, rows) or (segs.len == 1 and segs[0].kt == 48 and rows > 64 and rows <= 128);
}
/// Planted: the rule plus t6 at 96 rows, and wm3's every code past 64 rows on `_16`.
fn plantedT6(code: Code, segs: []const cuda.fitq.Seg, rows: u32) bool {
    return fp.quartersFit(code, segs, rows) or (code == .t6 and rows == 96);
}
fn plantedEvery(_: Code, _: []const cuda.fitq.Seg, rows: u32) bool {
    return rows > 64 and rows <= 128;
}

test "FITQ verify rows: 65-128 on _16 only at the named one-card cells, planted t6 at 96 rows and wm3's rule red" {
    if (firstWrong(fp.quartersFit)) |c| {
        std.debug.print("quartersFit disagrees at {t} {t} {d} rows\n", .{ c.code, c.shape, c.rows });
        return error.TestUnexpectedResult;
    }
    try t.expectEqual(@as(?Cell, .{ .code = .t6, .shape = .attn_in, .rows = 96 }), firstWrong(plantedT6));
    try t.expect(firstWrong(plantedEvery) != null);
    try t.expectEqual(@as(?Cell, .{ .code = .t2, .shape = .out2, .rows = 65 }), firstWrong(plantedOut2));
    try t.expect(!wanted(.{ .code = .t6, .shape = .attn_in, .rows = 96 }));
}

test "FITQ projections: 99 KiB consumer GPU takes chunked verify_rows decode without FitqPromptNeedsSm80" {
    const host = cuda.fitq.host;
    const smem_99k: u32 = 99 * 1024;
    const smem_163k: u32 = 163 * 1024;
    // Planted red control: 99 KiB cannot fit 144 KiB prompt_shared; sm_80 (163 KiB) fits it.
    try t.expect(!host.promptFits(smem_99k));
    try t.expect(host.promptFits(smem_163k));
    try t.expect(host.promptCompactFits(smem_99k));
    try t.expect(fp.promptCompactOn());
    // Every prefill row count above decode_rows splits cleanly into 1..verify_rows (128) chunks.
    try t.expectEqual(@as(u32, 128), cuda.fitq.verify_rows);
    for ([_]u32{ 65, 128, 129, 512, 1536, 4096 }) |rows| {
        var done: u32 = 0;
        var chunks: u32 = 0;
        while (done < rows) : (chunks += 1) {
            const take: u32 = @min(rows - done, cuda.fitq.verify_rows);
            try t.expect(take >= 1 and take <= cuda.fitq.verify_rows);
            done += take;
        }
        try t.expectEqual(rows, done);
        try t.expectEqual((rows + cuda.fitq.verify_rows - 1) / cuda.fitq.verify_rows, chunks);
    }
    // Every FITQ 1.0 code's onceReadShared fits well inside 99 KiB consumer SMEM.
    for (std.enums.values(Code)) |c| try t.expect(host.onceReadShared(c) <= smem_99k);
}

test "FITQ projections: sm_121 GB10 and wide sm_120 skip u4v while prefill compactOnceFits stays strictly sms>=160" {
    // 188-SM PRO 6000 (sm_120): native mma_u8 decode (u4v off) and compact decode-once for non-plain8 prefill.
    for ([_]Code{ .t3p5, .t4, .t5, .t6 }) |c| {
        for ([_]u32{ 1, 2, 4, 8 }) |r| try t.expect(!fp.useU4v(c, r, 120, 188));
        try t.expect(fp.compactOnceFits(c, 16, 8192, 188));
        try t.expect(fp.compactOnceFits(c, 96, 1024, 188));
        try t.expect(!fp.compactOnceFits(c, 4, 8192, 188));
        try t.expect(!fp.compactOnceFits(c, 96, 256, 188));
    }
    try t.expect(!fp.compactOnceFits(.plain8, 1940, 8192, 188));
    // 48-SM GB10 (sm_121): native mma_u8 decode unlocked across t3p5..t6 r1..8; prefill compactOnceFits stays off.
    for ([_]Code{ .t3p5, .t4, .t5, .t6 }) |c| {
        for ([_]u32{ 1, 2, 4, 8 }) |r| try t.expect(!fp.useU4v(c, r, 121, 48));
        try t.expect(!fp.compactOnceFits(c, 16, 384, 48));
        try t.expect(!fp.compactOnceFits(c, 96, 8192, 48));
    }
    try t.expect(!fp.compactOnceFits(.plain8, 96, 8192, 48));
    // Non-sm_121 GPUs below 160 SMs (Ampere/Ada/narrow sm_120): original u4v and promptCompact rules preserved.
    for ([_]struct { sm: u32, sms: u32 }{ .{ .sm = 80, .sms = 74 }, .{ .sm = 89, .sms = 128 }, .{ .sm = 120, .sms = 82 } }) |g| {
        try t.expect(fp.useU4v(.t6, 1, g.sm, g.sms));
        try t.expect(fp.useU4v(.t5, 4, g.sm, g.sms));
        try t.expect(fp.useU4v(.t4, 8, g.sm, g.sms));
        try t.expect(fp.useU4v(.t3p5, 8, g.sm, g.sms));
        try t.expect(!fp.useU4v(.t6, 5, g.sm, g.sms));
        try t.expect(!fp.useU4v(.t3, 1, g.sm, g.sms));
        try t.expect(!fp.compactOnceFits(.t6, 96, 8192, g.sms));
    }
}
