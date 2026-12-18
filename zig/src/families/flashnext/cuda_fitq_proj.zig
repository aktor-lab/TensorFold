//! FITQ projections on the batched pass: one producer an input group, one launch a code, tables planned per scratch.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const fm = @import("cuda_fitq_matrix.zig");
const projection = @import("cuda_projection.zig");
const ops = @import("cuda_batch_ops.zig");
const Kernels = @import("cuda_batch_kernels.zig").Kernels;
const fitq_experts = @import("cuda_fitq_experts.zig");
const Side = @import("cuda_batch_side.zig").Side;

/// On by default: a call's exact BF16 tail (its own columns of the rows) runs on a side stream beside the FITQ
pub fn tailSideOn() bool {
    return true;
}

/// On by default: 99 KiB Blackwell GPUs use 48 KiB promptCompact / plain8_direct_w3 instead of 128-row decodeChunked.
/// Set TF_FITQ_PROMPT_COMPACT=0 to force legacy decodeChunked for single-binary ABBA comparisons.
pub fn promptCompactOn() bool {
    const raw = std.c.getenv("TF_FITQ_PROMPT_COMPACT") orelse return true;
    return !std.mem.eql(u8, std.mem.span(raw), "0");
}

const fq = cuda.fitq;
const Q4 = wt.Q4;
const HcW = wt.HcW;
const dims = wt.dims;
const wide = wt.wide;
const vocab = wt.vocab;
const moe_w = wt.moe_w;
const gdn_ba = 2 * @import("cuda_gdn.zig").nv;

/// Members of one call at most: q / k / v / indexer of an attention layer, or the shared expert's gate and up.
pub const most = projection.Fitq.most;
/// Head rows a launch writes before they are copied to the caller's logits: one prompt tile's block.
pub const head_block: usize = 128;
/// The widest fp32 rows a call writes as bf16 first (out projections, shared down, the read-out's down).
pub const ybf_width: usize = dims;
/// The widest exact tail: in_proj_b|a, block_inject's four rows, or an attention layer's exact k / v / indexer rows.
const attn_tail = wt.proj_n - wt.q_heads * 2 * wt.head_dim;
pub const tail_bytes: usize = @max(gdn_ba * 2, attn_tail * 2);

/// A planned call: found by its first matrix and the output rows it writes (fixed scratch rows).
const Key = struct { w: u64, out: u64 };
/// One launch of a call: its segments, whether the producer runs first, and its decode launches' tables.
pub const Launch = struct {
    /// The plan's segments in device memory (the prompt kernel's table).
    segs: u64,
    nseg: u32,
    blocks: u32,
    code: fq.Code,
    k: u32,
    /// The launch's widest K (its decode-once table's chunks).
    k_most: u32 = 0,
    rot_in: u32,
    isign: u64,
    produce: bool,
    /// The decode launches' segments (Kit.tabs, `nseg` each; they travel by value): the plan's. `chunks`: rows 17-64
    tab: u32,
    chunks: bool = false,
    /// The wide split's table (wideSplit, 1-4 rows) and the one-wave splits' (waveSplit) at 5-8 rows (`mid`) and 9-16
    wide: ?u32 = null,
    mid: ?u32 = null,
    wide16: ?u32 = null,
    /// 9-16 rows on Kernels.decodeShort (Kernels.decodesShort) over decodeTab(16)'s segments.
    short16: bool = false,
    /// The narrow driver's segment (planNarrow; a one-matrix launch of fewer 128-row blocks than SMs), the host copy
    narrow: bool = false,
    narrow_seg: fq.Seg = undefined,
    narrow_from: u32 = 1,
    /// The narrow driver's segment at 5-16 rows where it differs from narrow_seg (narrowRows: plain8), else null.
    narrow_seg5: ?fq.Seg = null,
    /// Nibble-sum launches whose members carry row value sums: each segment's Matrix.vsum in launch order, decoded at
    vs: ?[most]u64 = null,

    /// The decode table for `rows` rows: a wide or one-wave split's where planned, else the plan's (same sums).
    pub fn decodeTab(l: *const Launch, rows: u32) u32 {
        const split = if (rows <= wide_rows) l.wide else if (rows <= 8) l.mid else l.wide16;
        return split orelse l.tab;
    }
};

comptime {
    std.debug.assert(most <= fq.host.seg_tab); // a launch's segments fit the decode kernels' parameter
}

/// Rows at most a launch runs as one decode launch instead of the prompt kernel (TF_FLASHNEXT_FITQ_CHUNK).
pub const chunk_rows: u32 = fq.verify_rows;
/// Rows from which a launch decodes its weights once into the kit's table (Kernels.promptOnce) instead of in every
pub const once_rows: u32 = 1024;

/// Whether a launch of `blocks` 128-row blocks takes promptOnce at `rows` rows: from once_rows, and only when its
pub fn onceFits(blocks: u32, rows: u32, sms: u32) bool {
    if (rows < once_rows) return false;
    const waves = struct {
        fn of(ctas: u64, s: u32) u64 {
            return (ctas + s - 1) / s;
        }
    }.of;
    return 3 * waves(@as(u64, blocks) * ((rows + 255) / 256), sms) < 2 * waves(@as(u64, blocks) * ((rows + 127) / 128), sms);
}

/// One decode launch at `r` rows: 1-16 always, 17-64 with `chunk`, 65-128 with `chunk` and `quarters`; else prompt.
pub fn decodes(r: u32, chunk: bool, quarters: bool) bool {
    return r <= fq.decode_rows or (chunk and (r <= 4 * fq.decode_rows or (quarters and r <= chunk_rows)));
}

/// The codes whose one-card in-projections run 65-128 rows on the four-quarters `_16` (dec-rows128 bars, 23 Nov).
const quarter_codes = [_]fq.Code{ .t2, .t2p5, .t3, .plain8 };
/// K tiles (64 wide) of the one-card in-projections (K 2560) and out-projections (K 6144, N 2560).
const in_kt: i32 = dims / 64;
const out_kt: i32 = wt.out_k / 64;
const out_n: i32 = dims;

/// A 65-128-row launch of `code` over planned `segs` on `_16`, else the prompt kernel: measured one-card widths only.
pub fn quartersFit(code: fq.Code, segs: []const fq.Seg, rows: u32) bool {
    if (rows <= 4 * fq.decode_rows or rows > chunk_rows or segs.len == 0) return false;
    // the out-projection, one 2560 x 6144 matrix: _16 23-38 % faster than prompt at 65, 96 and 128 rows, all 11 codes
    if (segs.len == 1 and segs[0].n == out_n and segs[0].kt == out_kt) return true;
    if (std.mem.indexOfScalar(fq.Code, &quarter_codes, code) == null) return false;
    var blocks: i32 = 0;
    for (segs) |s| {
        if (s.kt != segs[0].kt) return false;
        blocks += @divTrunc(s.n128, 128);
    }
    // in-projections of K 2560: one-card 109..128 blocks, or TP2 half-head 55..64 blocks under selfplanOn
    const min_blk: i32 = if (fq.moe.selfplanOn()) 55 else 109;
    if (segs[0].kt != in_kt or blocks < min_blk or blocks > 128) return false;
    // plain8's linear-attention input past 96 rows: the prompt kernel 1-6 % faster
    return code != .plain8 or blocks < 128 or rows <= 96;
}

/// A launch's decode tables: up to `most` planned segments, the kernel's parameter (Kernels.decode).
const Tab = [most]fq.Seg;

/// On by default: a launch's 17-64 verify rows run as one decode launch; TF_FLASHNEXT_FITQ_CHUNK=0 does not.
pub fn chunkOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return @import("sys").environment.read(bool, "TF_FLASHNEXT_FITQ_CHUNK", true) catch true;
}

/// Decode rows at most that take a launch's wide split.
pub const wide_rows: u32 = 4;
pub const Table = struct { l: [most]Launch = undefined, count: u8 = 0 };

/// A call the pass makes: members with their output rows (bf16, pitch ldo).
pub const Call = struct {
    ms: [most]fm.Fq = undefined,
    outs: [most]u64 = undefined,
    ldo: [most]u32 = undefined,
    n: usize = 0,
    /// Run on the shared expert's side stream (sharedSideOn): planned into the kit's own side rows and scratch (Kit.sr)
    side: bool = false,

    /// The members of `p` into `out`, each at its own columns.
    pub fn add(c: *Call, p: Q4, out: u64) !void {
        const f = p.fitq orelse return;
        for (f.ms[0..f.count], f.col[0..f.count]) |m, col| {
            if (c.n == most) return error.UnsupportedQuantization;
            c.ms[c.n] = m;
            c.outs[c.n] = out + @as(u64, col) * 2;
            c.ldo[c.n] = @intCast(p.n);
            c.n += 1;
        }
    }

    pub fn of(p: Q4, out: u64) !Call {
        var c: Call = .{};
        try c.add(p, out);
        return c;
    }
};

/// Producer rows, split-K scratch and segment tables of the planned side calls (Kit.sr): a launch on the shared expert'
pub const Region = struct {
    work: ?cuda.DeviceBuffer = null,
    x: fq.Rows = .{ .xq = 0, .ldx = 0, .amax = 0, .sum = 0 },
    rot_spread: u64 = 0,
};

/// On by default (with TF_FLASHNEXT_SHARED_SIDE): a FITQ shared expert runs on the side stream too, on rows and scratch
pub fn sharedSideOn() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return true;
}

/// The FITQ kernels, the uploads every FITQ matrix lives in, and the pass's planned tables and rows.
pub const Kit = struct {
    k: fq.Kernels,
    up: fm.Uploads,
    /// The routed experts' kernels and scratch (cuda_fitq_experts.zig), sized with the pass's rows.
    experts: fitq_experts.Kit,
    pw: cuda.Module,
    widen_fn: cuda.Function,
    map: std.AutoHashMapUnmanaged(Key, Table) = .empty,
    /// The planned launches' decode tables on the host (Launch.tab, .wide, .mid, .wide16): the decode kernels' paramete
    tabs: std.ArrayList(Tab) = .empty,
    /// Producer rows, split-K scratch and the prompt kernel's segment tables of the planned calls (plan).
    work: ?cuda.DeviceBuffer = null,
    /// The kit's own rows below, for `cap` rows (prepare).
    rows: ?cuda.DeviceBuffer = null,
    cap: usize = 0,
    x: fq.Rows = .{ .xq = 0, .ldx = 0, .amax = 0, .sum = 0 },
    /// The input groups' producers' spread scratch (fitq_plan.rot_spread_bytes inside `work`, zero between launches).
    rot_spread: u64 = 0,
    /// bf16 rows [cap][ybf_width] a call writes before they are widened into fp32 K-slice form.
    ybf: u64 = 0,
    /// The exact tail's rows [cap][tail_bytes].
    tail: u64 = 0,
    /// The head's rows [head_rows][vocab], copied on to the caller's logits.
    head: u64 = 0,
    head_rows: usize = 0,
    /// The read-out down's spread producer's scratch (cuda_glue.Glue.spread_bytes, zeroed at prepare), or null.
    spread: ?cuda.DeviceBuffer = null,
    /// The decode-once table (the largest launch's fq.host.onceBytes), when the kit's rows reach once_rows; else null.
    once: ?cuda.DeviceBuffer = null,
    /// The fused read-out's scratch (cuda_glue.readout.scratch_bytes, in the spread buffer), or 0 before prepare.
    hro: u64 = 0,
    /// The exact tails' stream beside the FITQ launches (tailSideOn), or null.
    side: ?Side = null,
    /// The shared expert's side calls' rows and scratch (Call.side), and its down's bf16 rows [cap][ybf_width] (ys; 0 w
    sr: Region = .{},
    ys_buf: ?cuda.DeviceBuffer = null,
    ys: u64 = 0,
    /// Monotonic generation bumped whenever `drop`/`prepare` reallocates `rows`/`head`/`work`/`tabs` so external CUDA
    gen: u64 = 0,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream) !*Kit {
        const kit = try gpa.create(Kit);
        errdefer gpa.destroy(kit);
        kit.* = .{ .k = try fq.Kernels.load(d), .up = undefined, .experts = undefined, .pw = undefined, .widen_fn = undefined };
        errdefer kit.k.unload();
        kit.pw = try cuda.Module.load(d, cuda.kernels.torch_pointwise);
        errdefer kit.pw.unload();
        kit.widen_fn = try kit.pw.function("tf_bf16_to_f32_kernel");
        kit.experts = try fitq_experts.Kit.init(d, &kit.k);
        errdefer kit.experts.deinit();
        if (tailSideOn()) kit.side = try Side.init(d);
        kit.up = .{ .gpa = gpa, .d = d, .stream = stream, .k = &kit.k };
        return kit;
    }

    pub fn deinit(kit: *Kit, gpa: std.mem.Allocator) void {
        kit.drop(gpa);
        kit.up.deinit();
        if (kit.side) |*x| x.deinit();
        kit.experts.deinit();
        kit.pw.unload();
        kit.k.unload();
        gpa.destroy(kit);
    }

    /// Every buffer sized by the pass's rows freed (the tables, rows, work and the experts' scratch): prepare again.
    pub fn release(kit: *Kit, gpa: std.mem.Allocator) void {
        kit.drop(gpa);
        if (kit.experts.work) |*w| w.free();
        kit.experts.work = null;
    }

    fn drop(kit: *Kit, gpa: std.mem.Allocator) void {
        kit.gen +%= 1;
        kit.map.deinit(gpa);
        kit.map = .empty;
        kit.tabs.deinit(gpa);
        kit.tabs = .empty;
        if (kit.work) |*w| w.free();
        kit.work = null;
        if (kit.sr.work) |*w| w.free();
        kit.sr = .{};
        if (kit.ys_buf) |*b| b.free();
        kit.ys_buf = null;
        kit.ys = 0;
        if (kit.rows) |*r| r.free();
        kit.rows = null;
        if (kit.spread) |*b| b.free();
        kit.spread = null;
        if (kit.once) |*b| b.free();
        kit.once = null;
        kit.hro = 0;
        kit.cap = 0;
    }

    /// The kit's rows (and experts' scratch) for passes of up to `cap` rows and projections of up to `proj_cap` rows.
    pub fn prepare(kit: *Kit, gpa: std.mem.Allocator, d: *const cuda.Driver, cap: usize, proj_cap: usize) !void {
        kit.drop(gpa);
        try kit.experts.prepare(d, cap);
        const l = rowsLayout(cap, proj_cap);
        const rows = try cuda.DeviceBuffer.alloc(d, l.bytes);
        kit.rows = rows;
        kit.ybf = rows.ptr;
        kit.tail = rows.ptr + l.tail;
        kit.head = rows.ptr + l.head;
        kit.head_rows = l.head_rows;
        kit.cap = proj_cap;
        const glue = @import("cuda_glue.zig");
        // the spread producer's scratch, then the fused read-out's (cuda_glue.readout): zero at rest, each launch leave
        var sp = try cuda.DeviceBuffer.alloc(d, aligned(glue.Glue.spread_bytes) + glue.readout.scratch_bytes);
        errdefer sp.free();
        try sp.fill8(0, null);
        kit.spread = sp;
        kit.hro = sp.ptr + aligned(glue.Glue.spread_bytes);
        if (sharedSideOn()) {
            const ys = try cuda.DeviceBuffer.alloc(d, aligned(proj_cap * ybf_width * 2));
            kit.ys_buf = ys;
            kit.ys = ys.ptr;
        }
    }

    /// bf16 values at `src` to fp32 at `dst` (exact): one K slice of the lanes' fp32 form.
    pub fn widen(kit: *const Kit, s: cuda.Stream, src: u64, dst: u64, count: usize) !void {
        var a: cuda.Args = .{};
        a.add(src);
        a.add(dst);
        a.add(@as(u64, count));
        const grid: u32 = @intCast(@max(1, @min((count + 255) / 256, 4096)));
        try cuda.launch.launch(kit.widen_fn, .{ .grid = .{ .x = grid }, .block = .{ .x = 256 } }, s, &a);
    }

    /// The table of the call whose first matrix is `w` writing `out`, or an error: only planned rows are served.
    pub fn table(kit: *const Kit, w: u64, out: u64) !Table {
        return kit.map.get(.{ .w = w, .out = out }) orelse {
            std.log.err("FITQ projection into rows the pass did not plan: only the batched pass's rows are served", .{});
            return error.UnsupportedQuantization;
        };
    }

    /// `rows` input rows at `in` (pitch k) through table t: each input group's producer, then its launches.
    pub fn run(kit: *const Kit, s: cuda.Stream, t: Table, in: u64, rows: usize) !void {
        return kit.runIn(s, t, in, rows, kit.x, kit.rot_spread);
    }

    /// run() of a Call.side table: its producers' rows and scratch are the side region's (the shared expert's own).
    pub fn runSide(kit: *const Kit, s: cuda.Stream, t: Table, in: u64, rows: usize) !void {
        return if (kit.ys != 0) kit.runIn(s, t, in, rows, kit.sr.x, kit.sr.rot_spread) else kit.run(s, t, in, rows);
    }

    fn runIn(kit: *const Kit, s: cuda.Stream, t: Table, in: u64, rows: usize, x: fq.Rows, rot_spread: u64) !void {
        if (rows == 0 or rows > kit.cap) return error.UnexpectedTensor;
        const r: u32 = @intCast(rows);
        for (t.l[0..t.count]) |l| {
            if (l.produce) try kit.k.produce(s, in, l.k, l.k, l.rot_in, l.isign, 0, 0, x, r, rot_spread);
            // the same epilogue on both paths: a row's bits do not depend on which one runs it
            try kit.exec(s, l, r);
        }
    }

    /// A one-launch table's launch when a row kernel can carry its producer (`d` values at block `rot_in`), else null.
    pub fn fedLaunch(t: Table, d: u32, rot_in: u32) ?Launch {
        if (t.count != 1 or !t.l[0].produce or t.l[0].k != d or t.l[0].rot_in != rot_in) return null;
        return t.l[0];
    }

    /// run() of a fedLaunch whose producer rows a row kernel already wrote (the kit's x): its launch alone.
    pub fn runFed(kit: *const Kit, s: cuda.Stream, l: Launch, rows: usize) !void {
        if (rows == 0 or rows > kit.cap) return error.UnexpectedTensor;
        const r: u32 = @intCast(rows);
        try kit.exec(s, l, r);
    }

    pub fn hcUpMixOn() bool {
        const raw = std.c.getenv("TF_FITQ_HC_UP_MIX") orelse return true;
        return !std.mem.eql(u8, std.mem.span(raw), "0");
    }

    /// Fused plain8 hc_up (N=8192=4*2048, K=256, bo<=128) + hc_dense_mix for rows >= 256 (exact KL=0.0).
    pub fn tryRunFedHcUpMix(kit: *const Kit, s: cuda.Stream, l: Launch, norm: u64, mixed: u64, xsm: u64, rows: usize, hc_dims: usize, hc_streams: usize) !bool {
        if (!hcUpMixOn() or !promptCompactOn() or !kit.k.promptCompactFits()) return false;
        if (hc_dims != 2048 or hc_streams != 4 or rows < 256 or rows > kit.cap) return false;
        if (l.code != .plain8 or l.nseg != 1 or l.k != 256) return false;
        const seg = kit.tabs.items[l.tab][0];
        if (seg.n != 8192 or seg.kt != 4 or seg.bo > 128 or seg.tok_in != 0) return false;
        try kit.k.promptPlain8HcUpMix(s, l.segs, norm, mixed, xsm, @intCast(rows));
        return true;
    }

    /// A launch over `r` rows with producer rows in: decode (decodes), prompt/promptOnce, or chunked decode.
    fn exec(kit: *const Kit, s: cuda.Stream, l: Launch, r: u32) !void {
        const quarters = r > 4 * fq.decode_rows and quartersFit(l.code, kit.tabs.items[l.tab][0..l.nseg], r);
        if (!decodes(r, l.chunks, quarters)) {
            if (kit.k.promptFits()) {
                const tie_once = fq.moe.selfplanOn() and r >= 1280 and l.blocks >= 16 and
                    3 * ((@as(u64, l.blocks) * ((r + 255) / 256) + kit.k.sms - 1) / kit.k.sms) <=
                    2 * ((@as(u64, l.blocks) * ((r + 127) / 128) + kit.k.sms - 1) / kit.k.sms);
                if (onceFits(l.blocks, r, kit.k.sms) or tie_once) if (kit.once) |t| return kit.k.promptOnce(s, l.code, l.segs, l.nseg, l.blocks, r, t.ptr, l.k_most);
                return kit.k.prompt(s, l.code, l.segs, l.nseg, l.blocks, r);
            }
            if (kit.k.promptCompactFits() and promptCompactOn()) {
                if (fq.p5.rf.preSkOkForSms(l.blocks, l.k_most, r, kit.k.sms)) {
                    const tp = if (kit.once) |tb| tb.ptr else 0;
                    const tl = if (kit.once) |tb| tb.len else 0;
                    if (try kit.k.p5k.rfk.launchPreSkW3(s, l.code, l.segs, l.nseg, l.blocks, r, tp, tl, l.k_most, 0)) return;
                }
                return kit.k.promptCompact(s, l.code, l.segs, l.nseg, l.blocks, r);
            }
            // Fallback for GPUs without 144 KiB opt-in shared memory: chunked decode in <= fq.verify_rows steps.
            return kit.decodeChunked(s, &l, r);
        }
        // 17-64 rows: one launch on the plan's segments, decided before any 1-16-row path of the launch's own (the
        if (r > fq.decode_rows) return kit.decodeRows(s, &l, l.tab, r, false);
        const p5_skip_narrow = fq.p5.on() and (l.code == .t5 or l.code == .t6) and r <= 8;
        if (l.narrow and !p5_skip_narrow and r >= l.narrow_from) return kit.k.decodeNarrow(s, l.code, if (r > wide_rows) l.narrow_seg5 orelse l.narrow_seg else l.narrow_seg, r);
        // Value-sum u4v path: t3p5/t4 at 1-8 rows; on >64-SM Blackwell, t5/t6 piped p_1/p3_1 is 2-3.6x faster than 4v at 1-4 rows.
        if (l.vs) |*vs| {
            const use_vsum = (l.code == .t4 or l.code == .t3p5) and r <= 8;
            if (use_vsum) return kit.k.decode4(s, l.code, kit.tabs.items[l.decodeTab(r)][0..l.nseg], r, vs[0..l.nseg]);
        }
        try kit.decodeRows(s, &l, l.decodeTab(r), r, l.short16);
    }

    /// Chunked decode over <= fq.verify_rows slices for GPUs without 144 KiB opt-in shared memory.
    fn decodeChunked(kit: *const Kit, s: cuda.Stream, l: *const Launch, r: u32) !void {
        const base = kit.tabs.items[l.tab][0..l.nseg];
        var done: u32 = 0;
        while (done < r) {
            const take: u32 = @min(r - done, fq.verify_rows);
            var segs: Tab = undefined;
            for (base, 0..) |sg, i| {
                var sub = sg;
                sub.xq = sg.xq + @as(u64, done) * @as(u64, @intCast(sg.ldx));
                sub.xamax = sg.xamax + @as(u64, done) * 4;
                sub.xsum = sg.xsum + @as(u64, done) * 4;
                sub.out = sg.out + @as(u64, done) * @as(u64, @intCast(sg.ldo)) * 2;
                segs[i] = sub;
            }
            try kit.k.decode(s, l.code, segs[0..l.nseg], take);
            done += take;
        }
    }

    /// One decode launch of `r` (1 .. 64) rows over table `tab`.
    fn decodeRows(kit: *const Kit, s: cuda.Stream, l: *const Launch, tab: u32, r: u32, short: bool) !void {
        _ = short;
        const segs = kit.tabs.items[tab][0..l.nseg];
        return kit.k.decode(s, l.code, segs, r);
    }

    /// Tables for the pass's calls (fixed by the model, the scratch and the kit's rows), made outside any graph. The si
    pub fn plan(kit: *Kit, gpa: std.mem.Allocator, d: *const cuda.Driver, calls: []const Call) !void {
        if (kit.rows == null or kit.work != null) return error.UnexpectedTensor; // prepare, then plan once
        errdefer kit.drop(gpa);
        var main: std.ArrayList(Call) = .empty;
        defer main.deinit(gpa);
        var side: std.ArrayList(Call) = .empty;
        defer side.deinit(gpa);
        for (calls) |c| try (if (c.side) &side else &main).append(gpa, c);
        var once_most: usize = 0;
        var sk_once_most: usize = 0;
        kit.work = try kit.planRegion(gpa, d, main.items, &kit.x, &kit.rot_spread, &once_most, &sk_once_most);
        if (side.items.len > 0) kit.sr.work = try kit.planRegion(gpa, d, side.items, &kit.sr.x, &kit.sr.rot_spread, &once_most, &sk_once_most);
        if (kit.k.promptFits() and kit.cap >= once_rows and once_most > 0) {
            kit.once = try cuda.DeviceBuffer.alloc(d, once_most);
        } else if (kit.k.promptCompactFits() and promptCompactOn() and kit.k.sms > 64 and sk_once_most > 0) {
            kit.once = try cuda.DeviceBuffer.alloc(d, sk_once_most);
        }
    }

    /// One region's work buffer for `calls`: producer rows (`x`), split-K sums, counters, the spread producer's slots
    fn planRegion(kit: *Kit, gpa: std.mem.Allocator, d: *const cuda.Driver, calls: []const Call, x: *fq.Rows, rot_spread: *u64, once_most: *usize, sk_once_most: *usize) !?cuda.DeviceBuffer {
        const cap = kit.cap;
        var k_most: u32 = 0;
        var acc_most: usize = 0;
        var cnt_most: usize = 0;
        var nacc_most: usize = 0;
        var seg_bytes: usize = 0;
        const narrow_on = narrowOn();
        const sms = kit.k.sms;
        for (calls) |c| {
            var acc: usize = 0;
            var cnt: usize = 0;
            var nacc: usize = 0;
            for (c.ms[0..c.n]) |m| {
                k_most = @max(k_most, m.m.k);
                acc += aligned(fq.accBytes(m.m.n));
                cnt += aligned(fq.countBytes(m.m.n));
                const nb = fq.host.rows128(m.m.n) / 128;
                if (narrow_on and kit.k.narrowFits(nb, 1) and fq.narrowFrom(m.m.code) != null) nacc += aligned(fq.narrowAccBytes(m.m.n, fq.host.narrowSplitsMost((m.m.k + 63) / 64, nb, sms)));
            }
            acc_most = @max(acc_most, acc);
            cnt_most = @max(cnt_most, cnt);
            nacc_most = @max(nacc_most, nacc);
            seg_bytes += aligned(c.n * @sizeOf(fq.Seg));
        }
        if (k_most == 0) return null;
        const rows_bytes = aligned(fq.rowsBytes(cap, k_most));
        const work = try cuda.DeviceBuffer.alloc(d, rows_bytes + acc_most + cnt_most + aligned(fq.host.rot_spread_bytes) + nacc_most + seg_bytes);
        errdefer {
            var w = work;
            w.free();
        }
        try work.fill8(0, null); // split-K sums, counters and the producers' slots start at zero; every launch leaves t
        const ldx = fq.rowPitch(k_most);
        x.* = .{ .xq = work.ptr, .ldx = ldx, .amax = work.ptr + cap * ldx, .sum = work.ptr + cap * ldx + cap * 4 };
        const acc0 = work.ptr + rows_bytes;
        const cnt0 = acc0 + acc_most;
        rot_spread.* = cnt0 + cnt_most;
        const nacc0 = rot_spread.* + aligned(fq.host.rot_spread_bytes);
        var seg_at = nacc0 + nacc_most;
        for (calls) |c| {
            if (c.n == 0) continue;
            const key: Key = .{ .w = c.ms[0].m.w, .out = c.outs[0] };
            if (kit.map.contains(key)) continue;
            const t = try kit.planCall(gpa, c, x.*, work, acc0, cnt0, nacc0, &seg_at);
            for (t.l[0..t.count]) |l| {
                const ob = fq.host.onceBytes(l.blocks, l.k_most);
                once_most.* = @max(once_most.*, ob);
                if (l.code != .plain8 and l.blocks > 0 and l.blocks <= fq.p5.rf.pre_sk_max_tiles and l.k_most >= 2048) {
                    sk_once_most.* = @max(sk_once_most.*, ob);
                }
            }
            try kit.map.put(gpa, key, t);
        }
        return work;
    }

    /// A call's segments in span order, each span one launch, its producer where a new input group starts.
    fn planCall(kit: *Kit, gpa: std.mem.Allocator, c: Call, x: fq.Rows, work: cuda.DeviceBuffer, acc0: u64, cnt0: u64, nacc0: u64, seg_at: *u64) !Table {
        var order: [most]usize = undefined;
        var sp: [most]Span = undefined;
        const count = spans(c, &order, &sp);
        var segs: [most]fq.Seg = undefined;
        var acc = acc0;
        var cnt = cnt0;
        for (order[0..c.n], segs[0..c.n]) |i, *sg| {
            const m = c.ms[i].m;
            sg.* = try fq.segment(m, x, .{ .y = c.outs[i], .ldo = c.ldo[i], .acc = acc, .cnt = cnt });
            acc += aligned(fq.accBytes(m.n));
            cnt += aligned(fq.countBytes(m.n));
        }
        var vs: [most]u64 = undefined;
        for (order[0..c.n], vs[0..c.n]) |i, *v| v.* = c.ms[i].m.vsum;
        const chunk = chunkOn();
        // the narrow driver's segments: its own splits, partials in their own slots past the 4-warp driver's scratch
        var nacc = nacc0;
        var t: Table = .{ .count = @intCast(count) };
        for (sp[0..count], t.l[0..count]) |s, *l| {
            const f = c.ms[order[s.at]];
            const own = segs[s.at..s.end];
            const p = fq.plan(own, kit.k.sms, 0);
            l.* = .{ .segs = seg_at.* + s.at * @sizeOf(fq.Seg), .nseg = @intCast(own.len), .blocks = p.blocks, .code = f.m.code, .k = f.m.k, .rot_in = f.m.rot_in, .isign = f.isign, .produce = s.produce, .tab = try kit.addTab(gpa, own) };
            for (order[s.at..s.end]) |i| l.k_most = @max(l.k_most, c.ms[i].m.k);
            if (f.m.code.hasVsum() and std.mem.indexOfScalar(u64, vs[s.at..s.end], 0) == null) {
                var lv: [most]u64 = @splat(0);
                @memcpy(lv[0..own.len], vs[s.at..s.end]);
                l.vs = lv;
            }
            l.chunks = chunk;
            if (narrowOn() and kit.k.narrowFits(p.blocks, own.len) and fq.narrowFrom(f.m.code) != null) {
                l.narrow_seg = own[0];
                _ = kit.k.planNarrow((&l.narrow_seg)[0..1], f.m.code);
                l.narrow_seg.acc = nacc;
                nacc += aligned(fq.narrowAccBytes(@intCast(l.narrow_seg.n), @intCast(l.narrow_seg.nks)));
                l.narrow_seg5 = narrowRows(l.narrow_seg, f.m.code, kit.k.sms);
                l.narrow = true;
                l.narrow_from = narrowFromOf(f.m.code, l.narrow_seg).?;
                // rows below narrow_from keep the 4-warp driver and its wide / one-wave splits
                if (l.narrow_from == 1) continue;
            }
            l.short16 = false;
            if (wideSplitOn()) for ([_]u32{ 1, 2 }) |ntx| {
                const fw = waveSplit(&kit.k, own, f.m.code, ntx);
                if (fw == 0) continue;
                var w: Tab = undefined;
                @memcpy(w[0..own.len], own);
                _ = fq.plan(w[0..own.len], kit.k.sms, fw);
                const at = try kit.addTab(gpa, w[0..own.len]);
                if (ntx == 1) l.mid = at else {
                    l.wide16 = at;
                    l.short16 = false;
                }
            };
            const force = wideSplit(own, f.m.code, kit.k.sms);
            if (force == 0) continue;
            var w: Tab = undefined;
            @memcpy(w[0..own.len], own);
            _ = fq.plan(w[0..own.len], kit.k.sms, force);
            l.wide = try kit.addTab(gpa, w[0..own.len]);
        }
        try work.upload(seg_at.* - work.ptr, std.mem.sliceAsBytes(segs[0..c.n]));
        seg_at.* += aligned(c.n * @sizeOf(fq.Seg));
        return t;
    }

    /// A decode table of `segs` (planned) on the host; returns its index in tabs.
    fn addTab(kit: *Kit, gpa: std.mem.Allocator, segs: []const fq.Seg) !u32 {
        var t: Tab = undefined;
        @memcpy(t[0..segs.len], segs);
        try kit.tabs.append(gpa, t);
        return @intCast(kit.tabs.items.len - 1);
    }
};

/// On by default: a narrow launch (narrowBlocks) splits K wider at 1-16 rows; TF_FLASHNEXT_FITQ_WIDE_SPLIT=0 does not.
const plan_mod = @import("cuda_fitq_proj_plan.zig");
pub const wideSplitOn = plan_mod.wideSplitOn;
pub const narrowOn = plan_mod.narrowOn;
pub const narrowRows = plan_mod.narrowRows;
pub const narrowFromOf = plan_mod.narrowFromOf;
pub const waveSplit = plan_mod.waveSplit;
pub const wideSplit = plan_mod.wideSplit;
pub const RowsLayout = plan_mod.RowsLayout;
pub const rowsLayout = plan_mod.rowsLayout;
pub const projRows = plan_mod.projRows;
pub const Span = plan_mod.Span;
pub const spans = plan_mod.spans;
pub const aligned = plan_mod.aligned;
pub const matmul = plan_mod.matmul;

test {
    _ = @import("cuda_fitq_proj_plan.zig");
    _ = @import("cuda_fitq_proj_test.zig");
}
