//! The FITQ upload path's host staging: a record's bytes are copied once, into a ring of pinned buffers, and sent to
const std = @import("std");
const cuda = @import("cuda");
const c = @import("sys").c;

/// Bytes a ring slot holds (a longer record goes through a slot in pieces) and slots in the ring.
pub const slot_bytes: usize = 32 << 20;
pub const slots = 4;

/// Monotonic nanoseconds (the load's stage counters).
pub fn nowNs() u64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// Wall time for the optional draft and verify logs.
pub fn wallMs() i64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK.REALTIME, &ts);
    return @as(i64, @intCast(ts.sec)) * 1000 + @divTrunc(@as(i64, @intCast(ts.nsec)), 1_000_000);
}

/// A file mapped whole, with byte zero at the start of the mapping.
pub const Source = struct { memory: []const u8, file: std.Io.File, io: std.Io };

pub const Pipe = struct {
    source: ?Source = null,
    /// Nanoseconds spent copying into the ring, and waiting for a slot's earlier transfer; bytes and pieces sent.
    copy_ns: u64 = 0,
    wait_ns: u64 = 0,
    sent: u64 = 0,
    pieces: u64 = 0,
    bufs: [slots]?cuda.HostBuffer = @splat(null),
    events: [slots]?cuda.Event = @splat(null),
    /// An event recorded after the slot's last transfer, not yet waited for.
    busy: [slots]bool = @splat(false),
    next: usize = 0,

    /// The stream drained, then the ring freed.
    pub fn deinit(p: *Pipe, stream: cuda.Stream) void {
        stream.synchronize() catch {};
        for (&p.bufs, &p.events) |*b, *e| {
            if (e.*) |*ev| ev.deinit();
            if (b.*) |*buf| buf.free();
        }
        p.* = .{};
    }

    /// `bytes` to the device address `dst`, in order on `stream`. Returns once the host's copy is made (the transfer
    pub fn send(p: *Pipe, d: *const cuda.Driver, stream: cuda.Stream, dst: u64, bytes: []const u8) !void {
        var at: usize = 0;
        while (at < bytes.len) {
            const n = @min(bytes.len - at, slot_bytes);
            const i = p.next;
            p.next = (p.next + 1) % slots;
            if (p.bufs[i] == null) {
                p.bufs[i] = try cuda.HostBuffer.alloc(d, slot_bytes);
                p.events[i] = try cuda.Event.init(d, false);
            }
            const t0 = nowNs();
            if (p.busy[i]) {
                try p.events[i].?.synchronize();
                p.busy[i] = false;
            }
            const t1 = nowNs();
            const buf = p.bufs[i].?.bytes;
            p.fill(buf[0..n], bytes[at..][0..n]);
            p.wait_ns += t1 - t0;
            p.copy_ns += nowNs() - t1;
            p.sent += n;
            p.pieces += 1;
            try d.check(d.api.cuMemcpyHtoDAsync_v2(dst + at, buf.ptr, n, stream.handle), "cuMemcpyHtoDAsync");
            try p.events[i].?.record(stream);
            p.busy[i] = true;
            at += n;
        }
    }

    /// `bytes` into `out` (the same length): by positional read when they lie in the mapped source, else a copy.
    fn fill(p: *const Pipe, out: []u8, bytes: []const u8) void {
        if (p.source) |src| {
            const lo = @intFromPtr(bytes.ptr);
            const base = @intFromPtr(src.memory.ptr);
            if (lo >= base and bytes.len <= src.memory.len and lo - base <= src.memory.len - bytes.len) {
                // Io.File handles both native Windows handles and POSIX file descriptors.
                const done = src.file.readPositionalAll(src.io, out[0..bytes.len], lo - base) catch 0;
                @memcpy(out[done..bytes.len], bytes[done..]); // on short reads or errors use the mapped bytes
                return;
            }
        }
        @memcpy(out[0..bytes.len], bytes);
    }
};

test "FITQ upload: positional reads use the file offset and fill a short tail from memory" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "source.bin", .data = "012345" });
    const file = try tmp.dir.openFile(t.io, "source.bin", .{});
    defer file.close(t.io);
    const memory = "abcdefgh";
    const p: Pipe = .{ .source = .{ .memory = memory, .file = file, .io = t.io } };
    var out: [4]u8 = undefined;
    p.fill(&out, memory[2..6]);
    try t.expectEqualStrings("2345", &out);
    p.fill(&out, memory[4..8]);
    try t.expectEqualStrings("45gh", &out);
    p.fill(&out, "else");
    try t.expectEqualStrings("else", &out);
}
