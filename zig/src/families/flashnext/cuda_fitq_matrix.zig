//! FITQ records to the A8 kernels' matrices: checked against the role's shape, repacked on the card, signs shared.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const pipe_mod = @import("cuda_fitq_pipe.zig");

const fq = cuda.fitq;
const Record = core.fitq.Record;
const cut = @import("fitq_split").cut;

/// A matrix the FITQ kernels multiply with, and the device words of its input signs (0: rot_in 1).
pub const Fq = struct { m: fq.Matrix, isign: u64 };

/// A record cleared for upload: its code and, with rot_in > 1, its input sign record.
pub const Admitted = struct { r: Record, code: fq.Code, signs: ?Record };

/// Device bytes the uploads are carved from: one allocation per chunk, not one per matrix (experts are many).
const chunk_bytes: usize = 256 << 20;

/// Names the record and what it holds; the load then fails with the returned error (tests silence the warning).
fn refuse(name: []const u8, comptime what: []const u8, args: anytype) error{UnexpectedTensor} {
    std.log.warn("FITQ record {s}: " ++ what, .{name} ++ args);
    return error.UnexpectedTensor;
}

/// `name` as an n-by-k packed or plain8 matrix the kernels take, with its `sign_in` record; refusals name it.
pub fn admit(store: anytype, name: []const u8, n: usize, k: usize) !Admitted {
    const r = try store.record(name);
    if ((r.kind != .@"packed" and r.kind != .plain8) or r.rank != 2 or r.shape[0] != n or r.shape[1] != k)
        return refuse(name, "{t} {any}, expected a packed or plain8 [{d}, {d}]", .{ r.kind, r.shape[0..r.rank], n, k });
    const code: fq.Code = switch (r.kind) {
        .plain8 => .plain8,
        else => fq.Code.parse(@tagName(r.code.?)) orelse return refuse(name, "code {s} has no kernel", .{r.code.?.name()}),
    };
    if (n > std.math.maxInt(u32) or k > std.math.maxInt(u32)) return refuse(name, "[{d}, {d}] too large", .{ n, k });
    const n32: u32 = @intCast(n);
    const k32: u32 = @intCast(k);
    _ = fq.layout(code, n32, k32) catch return refuse(name, "[{d}, {d}] is not a shape the kernels take", .{ n, k });
    const pow2 = std.math.isPowerOfTwo;
    if (!pow2(r.rot_in) or r.rot_in > fq.host.max_rot_in or k % r.rot_in != 0)
        return refuse(name, "input block {d} is not one the kernels take", .{r.rot_in});
    if (!pow2(r.rot_out) or r.rot_out > fq.host.max_rot_out or n % r.rot_out != 0)
        return refuse(name, "output block {d} is not one the kernels take", .{r.rot_out});
    const src = filePart(r);
    const osigns = if (r.rot_out > 1) (n + 31) / 32 * 4 else 0;
    if (src.len != fq.fileBytes(code, n32, k32) or r.parts.s_row.len != 2 * n or r.parts.out_signs.len != osigns)
        return refuse(name, "parts of {d}, {d} and {d} bytes do not fit [{d}, {d}]", .{ src.len, r.parts.s_row.len, r.parts.out_signs.len, n, k });
    if (r.kind == .@"packed" and !(r.unit > 0 and std.math.isFinite(r.unit))) return refuse(name, "unit {d}", .{r.unit});
    const sn = r.sign_in orelse {
        if (r.rot_in > 1) return refuse(name, "input block {d} without input signs", .{r.rot_in});
        return .{ .r = r, .code = code, .signs = null };
    };
    if (r.rot_in == 1) return refuse(name, "input signs {s} with input block 1", .{sn});
    const sr = try store.record(sn);
    if (sr.kind != .signs or sr.n != k or sr.block != r.rot_in or sr.parts.bits.len != (k + 31) / 32 * 4)
        return refuse(name, "input signs {s} ({t}, n {d}, block {d}) do not match k {d}, block {d}", .{ sn, sr.kind, sr.n, sr.block, k, r.rot_in });
    return .{ .r = r, .code = code, .signs = sr };
}

/// The record's part the repack reads: packed `streams`, or plain8 `u8`.
fn filePart(r: Record) []const u8 {
    return switch (r.kind) {
        .plain8 => r.parts.u8,
        else => r.parts.streams,
    };
}

/// The device memory of every upload, each sign vector once, and the stage a repack reads from.
pub const Uploads = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: *const fq.Kernels,
    chunks: std.ArrayList(cuda.DeviceBuffer) = .empty,
    /// Bytes taken from the last chunk.
    used: usize = 0,
    /// A new chunk's bytes (a larger upload takes a chunk of its own size): the target's matrices take the default; a
    chunk: usize = chunk_bytes,
    /// The device copy of the record being repacked (grown on demand): stream order keeps the next record's transfer
    stage: ?cuda.DeviceBuffer = null,
    /// Pinned host staging the records' bytes travel through (cuda_fitq_pipe.zig); transfers are asynchronous.
    pipe: pipe_mod.Pipe = .{},
    /// Records uploaded and the nanoseconds `upload` took in all (the load's counters).
    records: u64 = 0,
    upload_ns: u64 = 0,
    /// With TF_FLASHNEXT_LOAD_DIGEST=1: every region an upload wrote (chunk, offset, bytes), for `digest`.
    track: ?*std.ArrayList([3]usize) = null,
    /// Sign record name (owned) -> its device words: an input group's members share one vector.
    signs: std.StringHashMapUnmanaged(u64) = .empty,

    pub fn deinit(u: *Uploads) void {
        u.pipe.deinit(u.stream);
        if (u.track) |t| {
            t.deinit(u.gpa);
            u.gpa.destroy(t);
        }
        u.dropStage();
        var it = u.signs.keyIterator();
        while (it.next()) |key| u.gpa.free(key.*);
        u.signs.deinit(u.gpa);
        for (u.chunks.items) |*c| c.free();
        u.chunks.deinit(u.gpa);
    }

    /// Every queued transfer and repack finished (an asynchronous one's failure is reported here).
    pub fn flush(u: *Uploads) !void {
        try u.stream.synchronize();
    }

    /// Starts recording the regions the uploads write (before the first upload): `digest` hashes them.
    pub fn trackWrites(u: *Uploads) !void {
        const t = try u.gpa.create(std.ArrayList([3]usize));
        t.* = .empty;
        u.track = t;
    }

    /// A hash of every byte the uploads wrote, read back from the card in region order (null: not tracking). The proof
    pub fn digest(u: *Uploads, bytes_out: *usize) !?u64 {
        const t = u.track orelse return null;
        try u.flush();
        const buf = try u.gpa.alloc(u8, 16 << 20);
        defer u.gpa.free(buf);
        var h = std.hash.Wyhash.init(0);
        for (t.items) |reg| {
            var at: usize = 0;
            while (at < reg[2]) {
                const n = @min(reg[2] - at, buf.len);
                try u.chunks.items[reg[0]].download(reg[1] + at, buf[0..n]);
                h.update(buf[0..n]);
                at += n;
            }
            bytes_out.* += reg[2];
        }
        return h.final();
    }

    /// The repack stage, once every matrix is on the card.
    pub fn dropStage(u: *Uploads) void {
        if (u.stage) |*b| {
            u.stream.synchronize() catch {}; // a queued repack may still read it
            b.free();
        }
        u.stage = null;
    }

    /// Device bytes held by the uploads.
    pub fn bytes(u: *const Uploads) usize {
        var n: usize = 0;
        for (u.chunks.items) |c| n += c.len;
        return n;
    }

    fn alloc(u: *Uploads, len: usize) !u64 {
        const need = std.mem.alignForward(usize, @max(len, 1), 256);
        const last = if (u.chunks.items.len > 0) u.chunks.items[u.chunks.items.len - 1] else null;
        if (last == null or u.used + need > last.?.len) {
            var b = try cuda.DeviceBuffer.alloc(u.d, @max(u.chunk, need));
            errdefer b.free();
            try u.chunks.append(u.gpa, b);
            u.used = 0;
        }
        const c = u.chunks.items[u.chunks.items.len - 1];
        const p = c.ptr + u.used;
        if (u.track) |t| try t.append(u.gpa, .{ u.chunks.items.len - 1, u.used, len });
        u.used += need;
        return p;
    }

    fn put(u: *Uploads, data: []const u8) !u64 {
        const p = try u.alloc(data.len);
        try u.chunks.items[u.chunks.items.len - 1].upload(p - u.chunks.items[u.chunks.items.len - 1].ptr, data);
        return p;
    }

    /// `put`, queued on the upload stream through the pinned ring.
    fn putAsync(u: *Uploads, data: []const u8) !u64 {
        const p = try u.alloc(data.len);
        try u.pipe.send(u.d, u.stream, p, data);
        return p;
    }

    /// The device stage, at least `len` bytes (grown on demand once the queued repacks have finished reading it).
    fn stageOf(u: *Uploads, len: usize) !u64 {
        if (u.stage == null or u.stage.?.len < len) {
            u.dropStage();
            u.stage = try cuda.DeviceBuffer.alloc(u.d, len);
        }
        return u.stage.?.ptr;
    }

    /// The stage holding `data` by a blocking copy (the queued repacks have finished reading it first).
    fn staged(u: *Uploads, data: []const u8) !u64 {
        try u.stream.synchronize();
        const p = try u.stageOf(data.len);
        try u.stage.?.upload(0, data);
        return p;
    }

    fn signsOf(u: *Uploads, name: []const u8, sr: Record) !u64 {
        if (u.signs.get(name)) |p| return p;
        const p = try u.put(sr.parts.bits);
        const key = try u.gpa.dupe(u8, name);
        errdefer u.gpa.free(key);
        try u.signs.put(u.gpa, key, p);
        return p;
    }
};

/// Admitted record `a` as the kernels' matrix: its tiles at `w`, row scales at `srow`, output signs at `osign`.
pub fn matrix(a: Admitted, w: u64, srow: u64, osign: u64) fq.Matrix {
    const r = a.r;
    return .{
        .code = a.code,
        .w = w,
        .n = @intCast(r.shape[0]),
        .k = @intCast(r.shape[1]),
        .srow = srow,
        .osign = osign,
        .rot_in = @intCast(r.rot_in),
        .rot_out = @intCast(r.rot_out),
        .unit = if (r.kind == .@"packed") r.unit else 1,
    };
}

/// Record `name` of the role [n, k] on the card in the kernels' order, its input signs shared by name.
pub fn upload(u: *Uploads, store: anytype, name: []const u8, n: usize, k: usize) !Fq {
    const t0 = pipe_mod.nowNs();
    defer {
        u.records += 1;
        u.upload_ns += pipe_mod.nowNs() - t0;
    }
    const a = try admit(store, name, n, k);
    const r = a.r;
    const n32: u32 = @intCast(n);
    const k32: u32 = @intCast(k);
    // Only hot dense attention weights justify the extra VRAM. The q-plane is exact; its centre is not 128.
    const expand = @import("cuda_fitq_bytes.zig").attentionPlane(name, a.code.name());
    const code: fq.Code = if (expand) .plain8 else a.code;
    const w = try u.alloc(try fq.layout(code, n32, k32));
    const part = filePart(r);
    const src = try u.stageOf(if (expand) n * k else part.len);
    try u.pipe.send(u.d, u.stream, src, part);
    try u.k.repack(u.stream, a.code, src, n32, k32, w);
    if (expand) {
        try u.k.qplane(u.stream, a.code, w, n32, k32, src);
        try u.k.repack(u.stream, .plain8, src, n32, k32, w);
    }
    var m = matrix(a, w, try u.putAsync(r.parts.s_row), if (r.rot_out > 1) try u.putAsync(r.parts.out_signs) else 0);
    if (expand) {
        m.plane_centre = m.code.centre();
        m.code = .plain8;
    }
    return .{ .m = m, .isign = if (a.signs) |sr| try u.signsOf(r.sign_in.?, sr) else 0 };
}

/// Repack record `name` [n, k] on GPU into temporary reusable `repack_dev` and copy the repacked weight tiles
/// asynchronously into pinned host memory `dst_w` while copying `s_row` and `out_signs` directly to host memory.
/// Used by `cuda_fitq_offload.zig` to populate pinned host banks without allocating full expert VRAM.
pub fn uploadToPinned(u: *Uploads, store: anytype, name: []const u8, n: usize, k: usize, repack_dev: *?cuda.DeviceBuffer, dst_w: []u8, dst_srow: []u8, dst_osign: []u8) !Fq {
    const t0 = pipe_mod.nowNs();
    defer {
        u.records += 1;
        u.upload_ns += pipe_mod.nowNs() - t0;
    }
    const a = try admit(store, name, n, k);
    const r = a.r;
    const n32: u32 = @intCast(n);
    const k32: u32 = @intCast(k);
    const w_bytes = try fq.layout(a.code, n32, k32);
    if (dst_w.len != w_bytes or dst_srow.len != r.parts.s_row.len or dst_osign.len != r.parts.out_signs.len) return error.UnexpectedTensor;
    if (repack_dev.* == null or repack_dev.*.?.len < w_bytes) {
        try u.stream.synchronize();
        if (repack_dev.*) |*old| old.free();
        repack_dev.* = try cuda.DeviceBuffer.alloc(u.d, w_bytes);
    }
    const part = filePart(r);
    const src = try u.stageOf(part.len);
    try u.pipe.send(u.d, u.stream, src, part);
    try u.k.repack(u.stream, a.code, src, n32, k32, repack_dev.*.?.ptr);
    try u.d.check(u.d.api.cuMemcpyDtoHAsync_v2(dst_w.ptr, repack_dev.*.?.ptr, w_bytes, u.stream.handle), "cuMemcpyDtoHAsync");
    @memcpy(dst_srow, r.parts.s_row);
    if (r.parts.out_signs.len > 0) @memcpy(dst_osign, r.parts.out_signs);
    const m = matrix(a, 0, 0, 0);
    return .{ .m = m, .isign = if (a.signs) |sr| try u.signsOf(r.sign_in.?, sr) else 0 };
}

/// Admitted record `a` cut to its output rows `rows` (each on whole 16-row tiles and output rotation blocks; every
pub fn cutRows(arena: std.mem.Allocator, name: []const u8, a: Admitted, rows: []const [2]usize) !cut.Sliced {
    return cut.slice(arena, name, a.r, a.signs, a.code, .{ .rows = rows }) catch |err| switch (err) {
        error.FitqCut => error.UnexpectedTensor,
        else => err,
    };
}

/// Record `name` of the role [n, k] cut to output rows `rows` (a rank's share) on the card in the kernels' order, its
pub fn uploadRows(u: *Uploads, store: anytype, name: []const u8, n: usize, k: usize, rows: []const [2]usize) !Fq {
    const a = try admit(store, name, n, k);
    var arena: std.heap.ArenaAllocator = .init(u.gpa);
    defer arena.deinit();
    const s = try cutRows(arena.allocator(), name, a, rows);
    const tiles = try arena.allocator().alloc(u8, s.tiles.len());
    s.tiles.copyTo(tiles);
    const s_row = try arena.allocator().alloc(u8, s.s_row.len());
    s.s_row.copyTo(s_row);
    const w = try u.alloc(try fq.layout(a.code, s.n, s.k));
    const src = try u.staged(tiles);
    try u.k.repack(u.stream, a.code, src, s.n, s.k, w);
    try u.stream.synchronize(); // the stage is reused by the next matrix
    const m = s.matrix(w, try u.put(s_row), if (s.rot_out > 1) try u.put(s.out_signs) else 0);
    return .{ .m = m, .isign = if (a.signs) |sr| try u.signsOf(a.r.sign_in.?, sr) else 0 };
}

/// Zero-error load-time row-gather of `ids` from a `plain8` (`rot_out == 1`) matrix, reusing input signs and `rot_in`.
pub fn uploadPlain8Rows(u: *Uploads, store: anytype, name: []const u8, n: usize, k: usize, ids: []const u32) !Fq {
    if (ids.len == 0 or ids.len % 128 != 0 or ids.len > n) return error.UnexpectedTensor;
    const a = try admit(store, name, n, k);
    if (a.code != .plain8 or a.r.rot_out != 1) return refuse(name, "hot-vocab row gather requires plain8 rot_out=1", .{});
    const rows: u32 = @intCast(ids.len);
    const k32: u32 = @intCast(k);
    const u8_buf = try u.gpa.alloc(u8, ids.len * k);
    defer u.gpa.free(u8_buf);
    const s_buf = try u.gpa.alloc(u8, ids.len * 2);
    defer u.gpa.free(s_buf);
    const src_u8 = a.r.parts.u8;
    const src_s = a.r.parts.s_row;
    for (ids, 0..) |id, i| {
        if (id >= n) return error.UnexpectedTensor;
        const row: usize = id;
        @memcpy(u8_buf[i * k ..][0..k], src_u8[row * k ..][0..k]);
        @memcpy(s_buf[i * 2 ..][0..2], src_s[row * 2 ..][0..2]);
    }
    const w = try u.alloc(try fq.layout(.plain8, rows, k32));
    const src = try u.staged(u8_buf);
    try u.k.repack(u.stream, .plain8, src, rows, k32, w);
    try u.stream.synchronize();
    var m = matrix(a, w, try u.put(s_buf), 0);
    m.n = rows;
    return .{ .m = m, .isign = if (a.signs) |sr| try u.signsOf(a.r.sign_in.?, sr) else 0 };
}

/// A nibble-sum matrix's rows' value sums (fitq_u4.cuh: its 1-4-row decode), int32 [rows128(n)] on the card: the
pub fn rowSums(u: *Uploads, m: fq.Matrix) !u64 {
    const v = try u.alloc(fq.host.rows128(m.n) * 4);
    const ldx = fq.rowPitch(m.k);
    const host = try u.gpa.alloc(u8, ldx);
    defer u.gpa.free(host);
    @memset(host, 1);
    _ = try u.staged(host); // sized and holding the ones row; the segment below points at it
    const xq = u.stage.?.ptr;
    // the sums-only decode reads neither the producer's absmax / sums nor the output, scales or counters
    var seg = [1]fq.Seg{try fq.segment(m, .{ .xq = xq, .ldx = ldx, .amax = v, .sum = v }, .{ .y = v, .ldo = m.n, .acc = v, .cnt = v })};
    _ = fq.plan(&seg, u.k.sms, 1);
    try u.k.decodeSums(u.stream, m.code, &seg, 1);
    try u.stream.synchronize(); // the stage is reused by the next matrix
    return v;
}

test {
    _ = pipe_mod;
    _ = @import("cuda_fitq_matrix_test.zig");
}
