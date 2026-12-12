//! A FITQ load's records read into the page cache ahead of the layer loader, by threads of their own.
const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const linux = std.os.linux;
const store = @import("cuda_store.zig");

/// Most reader threads (TF_LOAD_PREFETCH: 0 to this).
pub const max_readers = core.checkpoint.max_readers;
/// Readers when TF_LOAD_PREFETCH is unset.
pub const default_readers = 4;
/// Layers the readers run ahead of the loader.
pub const lead = 4;
/// The bytes of one advice.
const chunk = 8 << 20;
const layer_prefix = "model.language_model.layers.";

const Span = struct { lo: u64, hi: u64, group: u32 };

/// TF_LOAD_PREFETCH as a reader count: unset `default_readers`, else 0 to `max_readers` (the option every loader reads)
pub fn readersOf(text: ?[]const u8) !usize {
    return if (text) |t| core.checkpoint_read_ahead.readerCount(t) else default_readers;
}

/// The load group of a record: 0 for everything the loader takes before its layers, layer + 1 for a layer's own
pub fn groupOf(name: []const u8) ?u32 {
    if (store.tableName(name) or std.mem.indexOf(u8, name, "visual") != null) return null;
    if (std.mem.indexOf(u8, name, "mtp") != null or std.mem.startsWith(u8, name, "MTP.")) return null;
    var digits: []const u8 = undefined;
    if (std.mem.startsWith(u8, name, layer_prefix)) {
        digits = name[layer_prefix.len..];
    } else if (name.len > 1 and name[0] == 'L' and std.ascii.isDigit(name[1])) {
        digits = name[1..];
    } else return 0;
    var n: u32 = 0;
    var any = false;
    for (digits) |c| {
        if (!std.ascii.isDigit(c)) break;
        n = std.math.mul(u32, n, 10) catch return null;
        n = std.math.add(u32, n, c - '0') catch return null;
        any = true;
    }
    return if (any) n + 1 else null;
}

pub const Ahead = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    fd: std.Io.File.Handle,
    spans: []Span,
    next: std.atomic.Value(usize) = .init(0),
    /// Groups the loader has finished: a reader takes a span of group g only while g <= consumed + lead.
    consumed: std.atomic.Value(u32) = .init(0),
    stop: std.atomic.Value(bool) = .init(false),
    advised: std.atomic.Value(u64) = .init(0),
    threads: [max_readers]?std.Thread = @splat(null),

    /// The loader has taken group `g` (0: its prologue; layer i: i + 1) and needs no more of its pages.
    pub fn done(a: *Ahead, g: u32) void {
        a.consumed.store(g, .monotonic);
    }

    /// Stops and joins the readers; the bytes they advised.
    pub fn finish(a: *Ahead) u64 {
        a.stop.store(true, .monotonic);
        for (&a.threads) |*t| if (t.*) |thread| {
            thread.join();
            t.* = null;
        };
        const n = a.advised.load(.monotonic);
        a.gpa.free(a.spans);
        a.gpa.destroy(a);
        return n;
    }
};

/// The readers over the records of the FITQ checkpoint `ck`, null when there is nothing to read ahead (no readers
pub fn start(gpa: std.mem.Allocator, io: std.Io, ck: *const core.Checkpoint, readers: usize) ?*Ahead {
    if (builtin.os.tag != .linux or readers == 0 or ck.files.items.len == 0) return null;
    const f = &ck.files.items[0];
    if (f.map.section == null) return null; // a heap copy holds its bytes already
    const spans = cut(gpa, f) catch return null;
    if (spans.len == 0) {
        gpa.free(spans);
        return null;
    }
    const a = gpa.create(Ahead) catch {
        gpa.free(spans);
        return null;
    };
    a.* = .{ .gpa = gpa, .io = io, .fd = f.file.handle, .spans = spans };
    for (a.threads[0..@min(readers, max_readers)]) |*t| t.* = std.Thread.spawn(.{}, run, .{a}) catch null;
    return a;
}

fn less(_: void, x: [3]u64, y: [3]u64) bool {
    return if (x[2] != y[2]) x[2] < y[2] else x[0] < y[0];
}

/// The file's byte ranges by load group in the loader's order, ranges that touch joined, cut into `chunk` pieces.
fn cut(gpa: std.mem.Allocator, f: *const core.safetensors.File) ![]Span {
    var ranges: std.ArrayList([3]u64) = .empty; // lo, hi, group
    defer ranges.deinit(gpa);
    var it = f.names.iterator();
    while (it.next()) |e| {
        const g = groupOf(e.key_ptr.*) orelse continue;
        if (e.value_ptr.end <= e.value_ptr.begin) continue;
        try ranges.append(gpa, .{ f.data + e.value_ptr.begin, f.data + e.value_ptr.end, g });
    }
    std.mem.sort([3]u64, ranges.items, {}, less);
    var out: std.ArrayList(Span) = .empty;
    errdefer out.deinit(gpa);
    var k: usize = 0;
    while (k < ranges.items.len) {
        var lo, var hi, const g = ranges.items[k];
        k += 1;
        while (k < ranges.items.len and ranges.items[k][2] == g and ranges.items[k][0] <= hi) : (k += 1) hi = @max(hi, ranges.items[k][1]);
        while (lo < hi) : (lo = @min(lo + chunk, hi)) try out.append(gpa, .{ .lo = lo, .hi = @min(lo + chunk, hi), .group = @intCast(g) });
    }
    return out.toOwnedSlice(gpa);
}

fn run(a: *Ahead) void {
    while (true) {
        const i = a.next.fetchAdd(1, .monotonic);
        if (i >= a.spans.len) return;
        const s = a.spans[i];
        while (s.group > a.consumed.load(.monotonic) + lead) {
            if (a.stop.load(.monotonic)) return;
            std.Io.sleep(a.io, .fromMilliseconds(2), .awake) catch {};
        }
        if (a.stop.load(.monotonic)) return;
        _ = linux.fadvise(a.fd, @intCast(s.lo), @intCast(s.hi - s.lo), linux.POSIX_FADV.WILLNEED);
        _ = a.advised.fetchAdd(s.hi - s.lo, .monotonic);
    }
}

test "groupOf: layer records by layer, the prologue first, the table, vision and MTP records never" {
    try std.testing.expectEqual(@as(?u32, 4), groupOf("model.language_model.layers.3.mlp.experts.7.gate_up.weight"));
    try std.testing.expectEqual(@as(?u32, 31), groupOf("model.language_model.layers.30.self_attn.q_proj.weight"));
    try std.testing.expectEqual(@as(?u32, 4), groupOf("L3.in.mlp.experts.7.down"));
    try std.testing.expectEqual(@as(?u32, 0), groupOf("lm_head.weight"));
    try std.testing.expectEqual(@as(?u32, 0), groupOf("HEAD.in.lm_head"));
    try std.testing.expectEqual(@as(?u32, null), groupOf("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_5.weight"));
    try std.testing.expectEqual(@as(?u32, null), groupOf("model.visual.blocks.2.attn.qkv.weight"));
    try std.testing.expectEqual(@as(?u32, null), groupOf("mtp.layers.0.mlp.experts.9.down"));
    try std.testing.expectEqual(@as(?u32, null), groupOf("MTP.in.fc_embedding"));
}

test "readersOf: unset the default, a count up to the limit, a refusal past it or for a word" {
    try std.testing.expectEqual(@as(usize, default_readers), try readersOf(null));
    try std.testing.expectEqual(@as(usize, 0), try readersOf("0"));
    try std.testing.expectEqual(@as(usize, 16), try readersOf("16"));
    try std.testing.expectError(error.BadLoadPrefetch, readersOf("17"));
    try std.testing.expectError(error.BadLoadPrefetch, readersOf("many"));
}

/// The setting for what the load leaves in the page cache: `keep` the file (the next start reads it from memory),
pub const cache_env = "TF_FLASHNEXT_LOAD_CACHE";

pub fn keepOf(text: ?[]const u8, integrated: bool) !bool {
    const t = text orelse return !integrated;
    if (std.mem.eql(u8, t, "keep")) return true;
    if (std.mem.eql(u8, t, "drop")) return false;
    if (!@import("builtin").is_test) std.log.err("flashnext: {s}={s}: not keep or drop", .{ cache_env, t });
    return error.BadLoadCache;
}

/// One load's read-ahead and its stage clock: `begin` before the first record is read, `end` when the layers are on
pub const Steps = struct {
    ahead: ?*Ahead,
    io: std.Io,
    t0: std.Io.Timestamp,
    last: std.Io.Timestamp,

    pub fn begin(gpa: std.mem.Allocator, io: std.Io, s: *const store.Store) Steps {
        const now = std.Io.Clock.awake.now(io);
        var self: Steps = .{ .ahead = null, .io = io, .t0 = now, .last = now };
        const readers = readersOf(@import("sys").environment.Process.get(.{}, "TF_LOAD_PREFETCH")) catch |err| {
            std.log.warn("flashnext: load read-ahead off: TF_LOAD_PREFETCH: {t} (expected 0 to {d})", .{ err, max_readers });
            return self;
        };
        if (s.names == .fitq) self.ahead = start(gpa, io, &s.names.fitq, readers);
        return self;
    }

    /// The seconds since the last stage (and since `begin`), logged under `what`.
    pub fn stage(s: *Steps, what: []const u8) void {
        const now = std.Io.Clock.awake.now(s.io);
        const d = @as(f64, @floatFromInt(s.last.durationTo(now).toNanoseconds())) / 1e9;
        const all = @as(f64, @floatFromInt(s.t0.durationTo(now).toNanoseconds())) / 1e9;
        std.log.info("flashnext: load: {s} {d:.1} s (load so far {d:.1} s)", .{ what, d, all });
        s.last = now;
    }

    /// Everything the loader takes before its layers is read.
    pub fn prologueDone(s: *Steps) void {
        if (s.ahead) |a| a.done(1);
        s.stage("embedding, mixer, head");
    }

    pub fn layerDone(s: *Steps, layer: usize) void {
        if (s.ahead) |a| a.done(@intCast(layer + 2));
    }

    /// Whether the load leaves the file in the page cache (see `keepOf`); the store takes it before its first layer, as
    pub fn keep(driver: *const @import("cuda").Driver) !bool {
        const integrated = @import("cuda").download_stage.integrated(driver) catch false;
        return keepOf(@import("sys").environment.Process.get(.{}, cache_env), integrated);
    }

    /// Stops the readers once the layers are on the card.
    pub fn end(s: *Steps) void {
        if (s.ahead) |a| {
            const n = a.finish();
            std.log.info("flashnext: load read-ahead: {d:.1} GiB advised", .{@as(f64, @floatFromInt(n)) / (1 << 30)});
            s.ahead = null;
        }
        s.stage("layers");
    }

    /// A failed load: the readers stopped.
    pub fn abort(s: *Steps) void {
        if (s.ahead) |a| _ = a.finish();
        s.ahead = null;
    }
};

test "keepOf: unset keeps unless the device shares memory, keep and drop force it, a word is refused" {
    try std.testing.expect(try keepOf(null, false));
    try std.testing.expect(!try keepOf(null, true));
    try std.testing.expect(try keepOf("keep", true));
    try std.testing.expect(!try keepOf("drop", false));
    try std.testing.expectError(error.BadLoadCache, keepOf("yes", false));
}

/// TF_FLASHNEXT_LOAD_DIGEST=1: the load reads back every byte its uploads wrote and logs a hash of them (a proof that t
pub const digest_env = "TF_FLASHNEXT_LOAD_DIGEST";

pub fn digestOn() !bool {
    return @import("sys").environment.read(bool, digest_env, false);
}

/// The kit's queued uploads finished (a failure shows here); with the digest on, its line.
pub fn finishUploads(k: anytype, io: std.Io) !void {
    const t0 = @import("cuda_fitq_pipe.zig").nowNs();
    try k.up.flush();
    const p = &k.up.pipe;
    const sec = struct {
        fn of(ns: u64) f64 {
            return @as(f64, @floatFromInt(ns)) / 1e9;
        }
    }.of;
    const cpu = std.Io.Clock.cpu_process.now(io).toNanoseconds();
    std.log.info("flashnext: load: {d} records, {d:.1} GiB: {d:.1} s inside upload (host copy {d:.1} s, waits for a slot {d:.1} s), the final flush {d:.1} s; process cpu {d:.1} s so far", .{
        k.up.records,                                    @as(f64, @floatFromInt(p.sent)) / (1 << 30), sec(k.up.upload_ns), sec(p.copy_ns), sec(p.wait_ns),
        sec(@import("cuda_fitq_pipe.zig").nowNs() - t0), @as(f64, @floatFromInt(cpu)) / 1e9,
    });
    var n: usize = 0;
    if (try k.up.digest(&n)) |h| std.log.info("flashnext: load digest: {x:0>16} over {d} bytes in {d} regions", .{ h, n, k.up.track.?.items.len });
}

/// Bytes of the model file in the page cache now (mincore over its mapping; null off Linux or for safetensors).
pub fn resident(gpa: std.mem.Allocator, s: *const store.Store) ?u64 {
    if (builtin.os.tag != .linux or s.names != .fitq) return null;
    const mem = s.names.fitq.files.items[0].map.memory;
    const page = std.heap.pageSize();
    const vec = gpa.alloc(u8, (mem.len + page - 1) / page) catch return null;
    defer gpa.free(vec);
    if (linux.errno(linux.mincore(@ptrCast(@constCast(mem.ptr)), mem.len, vec.ptr)) != .SUCCESS) return null;
    var n: u64 = 0;
    for (vec) |b| n += b & 1;
    return n * page;
}

/// The page-cache line of the proof: the file's resident bytes before the load's release and after it.
pub fn logResident(gpa: std.mem.Allocator, s: *const store.Store, before: ?u64) void {
    const b = before orelse return;
    const a = resident(gpa, s) orelse return;
    std.log.info("flashnext: load: model file in the page cache {d:.1} GiB before the release, {d:.1} GiB after (TF_FLASHNEXT_LOAD_CACHE)", .{ @as(f64, @floatFromInt(b)) / (1 << 30), @as(f64, @floatFromInt(a)) / (1 << 30) });
}
