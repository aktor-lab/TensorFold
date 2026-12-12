//! Host tests for FITQ n-gram table holding modes (anon, mlock, shm fallback).
const std = @import("std");
const core = @import("core");
const wt = @import("cuda_prompt_wt.zig");
const ple_shm = @import("cuda_ple_shm.zig");
const self_mod = @import("cuda_ple_fitq.zig");
const Hold = self_mod.Hold;
const Table = self_mod.Table;
const anonymous = self_mod.anonymous;
const holdOf = self_mod.holdOf;
const Record = core.fitq.Record;
const Fixture = self_mod.Fixture;
const Place = self_mod.Place;

test "FITQ n-gram table held: a record's empty parts read nothing, wherever their pointer lies; parts outside the mapping are refused" {
    const t = std.testing;
    var mem: [256]u8 = undefined;
    const memory: []const u8 = mem[64..192];
    // an int8row record's unused `data` (and an exact record's unused scale / codes): empty, its pointer outside
    try t.expectEqual(@as(u64, 0), try Table.offsetIn(memory, mem[0..0]));
    try t.expectEqual(@as(u64, 0), try Table.offsetIn(memory, mem[250..250]));
    try t.expectEqual(@as(u64, 0), try Table.offsetIn(memory, &.{}));
    try t.expectEqual(@as(u64, 16), try Table.offsetIn(memory, mem[80..96]));
    try t.expectEqual(@as(u64, 112), try Table.offsetIn(memory, mem[176..192]));
    try t.expectError(error.UnexpectedTensor, Table.offsetIn(memory, mem[32..48]));
    try t.expectError(error.UnexpectedTensor, Table.offsetIn(memory, mem[176..200]));
}

test "FITQ n-gram table held (single rank): default, anon and mlock copy complete rows into page-aligned memory" {
    const t = std.testing;
    try t.expectEqual(Hold.shm, try holdOf(null));
    try t.expectEqual(Hold.shm, try holdOf("shm"));
    try t.expectEqual(Hold.mapped, try holdOf("mapped"));
    try t.expectEqual(Hold.anon, try holdOf("anon"));
    try t.expectEqual(Hold.mlock, try holdOf("mlock"));
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const mapped = try f.open(.mapped, .{});
    defer mapped.close();
    try t.expect(mapped.held == null and mapped.shared == null);
    for ([_]Hold{ .anon, .mlock, .shm }) |hold| {
        const held = try f.open(hold, .{ .dir = f.tmp.dir.handle });
        defer held.close();
        try t.expectEqual(if (hold == .shm) Hold.anon else hold, held.hold);
        try t.expect(held.shared == null);
        try t.expect(std.mem.isAligned(@intFromPtr(held.held.?.ptr), std.heap.pageSize()));
        try t.expectEqual(mapped.warm_bytes, held.warm_bytes);
        // three parts, three pieces: copied on as many threads as the host gives (at most three)
        try t.expect(held.copy_threads >= 1 and held.copy_threads <= 3);
        if (hold == .mlock and @import("builtin").os.tag == .linux) try t.expect(held.locked);
        try f.expectSame(mapped, held, held.held.?);
    }
}

/// Whether `name` names a file in the directory `dir` (Linux).
fn present(dir: std.posix.fd_t, name: [*:0]const u8) bool {
    var st: std.os.linux.Statx = undefined;
    return std.os.linux.errno(std.os.linux.statx(dir, name, 0x100, .{ .SIZE = true }, &st)) == .SUCCESS;
}

/// Counts `tensorfold-ple-*` entries currently linked in `dir` (Linux).
fn countPleFiles(dir: std.posix.fd_t) usize {
    const linux = std.os.linux;
    const r = linux.openat(dir, ".", .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0);
    if (linux.errno(r) != .SUCCESS) return std.math.maxInt(usize);
    const list: linux.fd_t = @intCast(r);
    defer _ = linux.close(list);
    var buf: [8192]u8 align(8) = undefined;
    var count: usize = 0;
    while (true) {
        const n = linux.getdents64(list, &buf, buf.len);
        if (linux.errno(n) != .SUCCESS or n == 0) return count;
        var at: usize = 0;
        while (at < n) {
            const ent: *align(1) const linux.dirent64 = @ptrCast(&buf[at]);
            const name: [*:0]const u8 = @ptrCast(&buf[at + @offsetOf(linux.dirent64, "name")]);
            at += ent.reclen;
            if (std.mem.startsWith(u8, std.mem.span(name), ple_shm.shared_prefix)) count += 1;
        }
    }
}

/// Inode number of an open descriptor (Linux).
fn fdIno(fd: std.posix.fd_t) !u64 {
    const linux = std.os.linux;
    var st: linux.Statx = undefined;
    if (linux.errno(linux.statx(fd, "", 0x1000, .{ .INO = true }, &st)) != .SUCCESS) return error.StatFailed;
    return st.ino;
}

test "FITQ n-gram table shared (TF_FLASHNEXT_PLE_HOLD shm): one inode for two TP ranks, unlinked after both map, writableView and lockRegister still work, unheld objects swept" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const t = std.testing;
    const linux = std.os.linux;
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    var shm = t.tmpDir(.{});
    defer shm.cleanup();
    const dir = shm.dir.handle;
    const place: Place = .{ .dir = dir, .ranks = 2 };
    const name = ple_shm.nameOf(try ple_shm.digestOf(f.mem));
    const mapped = try f.open(.mapped, .{});
    defer mapped.close();
    const data_len = std.mem.alignForward(usize, mapped.heldBytes(), std.heap.pageSize());

    // another table's object no process holds (its servers died), and one a process holds (a lock on an open file)
    const stale = ple_shm.shared_prefix ++ "00000000000000aa";
    const busy = ple_shm.shared_prefix ++ "00000000000000bb";
    try shm.dir.writeFile(t.io, .{ .sub_path = stale, .data = "stale" });
    try shm.dir.writeFile(t.io, .{ .sub_path = busy, .data = "held" });
    const busy_file = try shm.dir.openFile(t.io, busy, .{});
    defer busy_file.close(t.io);
    try t.expectEqual(linux.E.SUCCESS, linux.errno(linux.flock(busy_file.handle, std.posix.LOCK.SH)));

    // two TP ranks open at once: one makes the object, the other waits, maps it without copying, and unlinks it
    var pair: [2]?*Table = .{ null, null };
    defer for (pair) |p| if (p) |x| x.close();
    for (&pair) |*p| p.* = try Table.open(t.allocator, t.io, f.view(), null, f.h.fitqWant(), .shm, place);
    for (pair) |p| try p.?.settle();
    const made = [2]bool{ pair[0].?.shared.?.made, pair[1].?.shared.?.made };
    try t.expect(made[0] != made[1]);
    const maker = pair[@intFromBool(made[1])].?;
    const user = pair[@intFromBool(made[0])].?;
    try t.expectEqual(Hold.shm, maker.hold);
    try t.expectEqual(Hold.shm, user.hold);
    try t.expect(maker.held == null and user.held == null);
    try t.expectEqual(mapped.warm_bytes, maker.warm_bytes);
    try t.expectEqual(@as(u64, 0), user.warm_bytes);
    try f.expectSame(mapped, maker, maker.shared.?.data());
    try f.expectSame(mapped, user, user.shared.?.data());
    // both ranks share the exact same inode, and the directory entry is ALREADY unlinked before close()
    try t.expectEqual(try fdIno(maker.shared.?.fd), try fdIno(user.shared.?.fd));
    try t.expect(!present(dir, &name));
    try t.expect(user.shared.?.unlinked);
    var st: linux.Statx = undefined;
    try t.expectEqual(linux.E.SUCCESS, linux.errno(linux.statx(maker.shared.?.fd, "", 0x1000, .{ .SIZE = true }, &st)));
    try t.expectEqual(@as(u64, data_len + ple_shm.trailer_bytes), st.size);
    try t.expectEqual(@as(usize, 1), maker.shared.?.swept + user.shared.?.swept);
    try t.expect(!present(dir, stale) and present(dir, busy));

    // writableView and the registration turn (lockRegister) still work on the unlinked shared inode
    const a = &pair[0].?.shared.?;
    const b = &pair[1].?.shared.?;
    const va = try a.writableView();
    defer std.posix.munmap(va);
    const vb = try b.writableView();
    defer std.posix.munmap(vb);
    try t.expectEqualSlices(u8, a.data(), va);
    try t.expectEqualSlices(u8, b.data(), vb);
    try t.expectEqual(linux.E.SUCCESS, tryTurn(b, linux.F.WRLCK));
    try t.expectEqual(linux.E.SUCCESS, tryTurn(b, linux.F.UNLCK));
    a.lockRegister();
    try t.expectEqual(linux.E.AGAIN, tryTurn(b, linux.F.WRLCK));
    a.unlockRegister();
    try t.expectEqual(linux.E.SUCCESS, tryTurn(b, linux.F.WRLCK));
    try t.expectEqual(linux.E.SUCCESS, tryTurn(b, linux.F.UNLCK));

    pair[0].?.close();
    pair[0] = null;
    try t.expect(!present(dir, &name));
    pair[1].?.close();
    pair[1] = null;
    try t.expect(!present(dir, &name));

    // a maker that died while filling (same name, zeros, no trailer, no lock): swept and made again cleanly
    const zeros = try t.allocator.alloc(u8, data_len + ple_shm.trailer_bytes);
    defer t.allocator.free(zeros);
    @memset(zeros, 0);
    try shm.dir.writeFile(t.io, .{ .sub_path = &name, .data = zeros });
    try t.expect(present(dir, &name));
    var pair2: [2]?*Table = .{ null, null };
    defer for (pair2) |p| if (p) |x| x.close();
    for (&pair2) |*p| p.* = try Table.open(t.allocator, t.io, f.view(), null, f.h.fitqWant(), .shm, place);
    for (pair2) |p| try p.?.settle();
    try t.expect(pair2[0].?.shared.?.made != pair2[1].?.shared.?.made);
    try t.expectEqual(try fdIno(pair2[0].?.shared.?.fd), try fdIno(pair2[1].?.shared.?.fd));
    try f.expectSame(mapped, pair2[0].?, pair2[0].?.shared.?.data());
    try f.expectSame(mapped, pair2[1].?, pair2[1].?.shared.?.data());
    try t.expect(!present(dir, &name));
    for (&pair2) |*p| {
        p.*.?.close();
        p.* = null;
    }

    // pre-rank-2 crash (rank 0 made it and dropped without rank 1): next start sweeps the unheld same-name file
    const solo_half = try f.open(.shm, place);
    try t.expect(solo_half.shared.?.made);
    try t.expect(present(dir, &name));
    solo_half.shared.?.drop();
    solo_half.shared = null;
    solo_half.close();
    try t.expect(present(dir, &name));
    var pair3: [2]?*Table = .{ null, null };
    defer for (pair3) |p| if (p) |x| x.close();
    for (&pair3) |*p| p.* = try Table.open(t.allocator, t.io, f.view(), null, f.h.fitqWant(), .shm, place);
    for (pair3) |p| try p.?.settle();
    try t.expect(pair3[0].?.shared.?.made != pair3[1].?.shared.?.made);
    try t.expect(!present(dir, &name));
}

/// A non-blocking OFD lock call of `kind` on the byte Shared.lockRegister locks (the trailer's first), on `s`'s descrip
fn tryTurn(s: *const ple_shm.Shared, kind: i16) std.os.linux.E {
    if (@import("builtin").os.tag != .linux) return .SUCCESS; // SharedNone: never reached (the test skips off Linux)
    const linux = std.os.linux;
    var fl = std.mem.zeroes(linux.Flock);
    fl.type = kind;
    fl.whence = linux.SEEK.SET;
    fl.start = @intCast(s.data_len);
    fl.len = 1;
    return linux.errno(linux.fcntl(s.fd, linux.F.OFD_SETLK, @intFromPtr(&fl)));
}

test "FITQ n-gram table shared: an object that cannot be made falls back to an anonymous copy" {
    const t = std.testing;
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    var shm = t.tmpDir(.{});
    defer shm.cleanup();
    const linux = std.os.linux;
    // a directory nothing can be created in, made read-only (off Linux the shared hold is refused anyway)
    const ro: std.posix.fd_t = if (@import("builtin").os.tag == .linux) blk: {
        try t.expectEqual(linux.E.SUCCESS, linux.errno(linux.mkdirat(shm.dir.handle, "ro", 0o500)));
        const r = linux.openat(shm.dir.handle, "ro", .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0);
        try t.expectEqual(linux.E.SUCCESS, linux.errno(r));
        break :blk @intCast(r);
    } else shm.dir.handle;
    defer if (@import("builtin").os.tag == .linux) {
        _ = linux.close(ro);
    };
    const mapped = try f.open(.mapped, .{});
    defer mapped.close();
    const held = try f.open(.shm, .{ .dir = ro });
    defer held.close();
    try t.expectEqual(Hold.anon, held.hold);
    try t.expect(held.shared == null);
    try t.expectEqual(mapped.warm_bytes, held.warm_bytes);
    try f.expectSame(mapped, held, held.held.?);
}

test "FITQ n-gram table, two ranks and no room for the shared object: both read the file's own mapping, no anonymous copy, rows byte for byte" {
    const t = std.testing;
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const linux = std.os.linux;
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    var shm = t.tmpDir(.{});
    defer shm.cleanup();
    try t.expectEqual(linux.E.SUCCESS, linux.errno(linux.mkdirat(shm.dir.handle, "ro", 0o500)));
    const r = linux.openat(shm.dir.handle, "ro", .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0);
    try t.expectEqual(linux.E.SUCCESS, linux.errno(r));
    const ro: std.posix.fd_t = @intCast(r);
    defer _ = linux.close(ro);
    const reference = try f.open(.mapped, .{});
    defer reference.close();
    var pair: [2]?*Table = .{ null, null };
    defer for (pair) |p| if (p) |x| x.close();
    for (&pair) |*p| p.* = try f.open(.shm, .{ .dir = ro, .ranks = 2 });
    for (pair) |p| {
        const x = p.?;
        try t.expectEqual(Hold.mapped, x.hold);
        try t.expect(x.held == null and x.shared == null);
        try f.expectRowsSame(reference, x);
    }
    // the control: one rank in the same situation keeps its private copy (the earlier behaviour), so the test above
    const one = try f.open(.shm, .{ .dir = ro, .ranks = 1 });
    defer one.close();
    try t.expectEqual(Hold.anon, one.hold);
    try t.expect(one.held != null);
}

/// This process's anonymous resident bytes (/proc/self/status RssAnon), 0 off Linux.
fn rssAnon() usize {
    if (@import("builtin").os.tag != .linux) return 0;
    var buf: [8192]u8 = undefined;
    const fd = std.os.linux.open("/proc/self/status", .{}, 0);
    if (std.os.linux.errno(fd) != .SUCCESS) return 0;
    defer _ = std.os.linux.close(@intCast(fd));
    const n = std.os.linux.read(@intCast(fd), &buf, buf.len);
    if (std.os.linux.errno(n) != .SUCCESS) return 0;
    const at = std.mem.indexOf(u8, buf[0..n], "RssAnon:") orelse return 0;
    var it = std.mem.tokenizeAny(u8, buf[at + 8 .. n], " \t\n");
    return (std.fmt.parseInt(usize, it.next() orelse return 0, 10) catch 0) * 1024;
}

test "FITQ n-gram table, a large file and two ranks without room: host anonymous memory stays far below a copy, one anonymous copy is a table" {
    const t = std.testing;
    const log_level = t.log_level;
    t.log_level = .err;
    defer t.log_level = log_level;
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    // a table of 128 MiB in a file: shard 0 int8row of rows x 64
    const rows: usize = 2 << 20;
    const d: usize = 64;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const head = 64;
    const body = a.alloc(u8, head + rows * d) catch return error.SkipZigTest;
    defer a.free(body);
    @memset(body, 0x5a);
    @memcpy(body[0..4], core.fitq.format_magic);
    std.mem.writeInt(u32, body[4..8], 1, .little);
    std.mem.writeInt(u64, body[8..16], head - 16, .little);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "big.bin", .data = body });
    const file = try tmp.dir.openFile(t.io, "big.bin", .{});
    defer file.close(t.io);
    var map = try std.Io.File.MemoryMap.create(t.io, file, .{ .len = body.len, .protection = .{ .read = true, .write = false }, .populate = false });
    defer map.destroy(t.io);
    const recs = [1]Record{.{ .name = "x", .kind = .int8row, .layer = 1, .role = "ple", .rank = 2, .shape = .{ rows, d, 1, 1, 1 }, .parts = .{ .u8 = map.memory[head..][0 .. rows * d] } }};
    var tab: Table = .{ .gpa = a, .io = t.io, .file = file, .memory = map.memory, .hold = .shm, .ranks = 2 };
    tab.recs[0] = recs[0];
    tab.shards = 1;
    // the rows' bytes a rank holds: the fallback's choice with two ranks keeps no private copy
    const before = rssAnon();
    tab.fallBack(error.PleShmUnavailable);
    const after_two = rssAnon();
    try t.expectEqual(Hold.mapped, tab.hold);
    try t.expect(tab.held == null);
    try t.expect(after_two < before + (16 << 20));
    // the control: one rank's anonymous copy of the same table is a table of anonymous memory once touched
    tab.ranks = 1;
    tab.fallBack(error.PleShmUnavailable);
    try t.expectEqual(Hold.anon, tab.hold);
    const copy = try anonymous(tab.heldBytes());
    defer std.heap.page_allocator.free(copy);
    try tab.copyHeld(copy);
    try t.expect(rssAnon() >= before + tab.heldBytes() - (16 << 20));
}

const SigkillProof = struct {
    extern "c" fn fork() c_int;
    extern "c" fn kill(c_int, c_int) c_int;

    const Ready = extern struct {
        ok: u8,
        made: u8,
        hold_tag: u8,
        _pad: u8 = 0,
        rows_checked: u32,
        ino: u64,
    };

    fn runChild(f: *Fixture, mapped: *const Table, dir: std.posix.fd_t, ranks: usize, write_fd: c_int) noreturn {
        var single: std.Io.Threaded = .init_single_threaded;
        const io = single.io();
        const tab = Table.open(std.heap.page_allocator, io, f.view(), null, f.h.fitqWant(), .shm, .{ .dir = dir, .ranks = ranks }) catch std.c._exit(10);
        tab.settle() catch std.c._exit(11);

        var r: Ready = .{ .ok = 1, .made = 0, .hold_tag = @intFromEnum(tab.hold), .rows_checked = 0, .ino = 0 };
        if (ranks >= 2) {
            const s = &(tab.shared orelse std.c._exit(12));
            r.made = @intFromBool(s.made);
            r.ino = fdIno(s.fd) catch std.c._exit(13);
            const wv = s.writableView() catch std.c._exit(14);
            std.posix.munmap(wv);
        } else {
            if (tab.shared != null or tab.held == null) std.c._exit(15);
        }

        const d = f.h.fitqWant().width;
        var width_rows: [2 * 64]u16 = undefined;
        for (0..2) |sh| for (0..f.rows[sh]) |row_idx| {
            mapped.row(sh, row_idx, width_rows[0..d]);
            tab.row(sh, row_idx, width_rows[d .. 2 * d]);
            if (!std.mem.eql(u16, width_rows[0..d], width_rows[d .. 2 * d])) std.c._exit(16);
            r.rows_checked += 1;
        };

        const bytes = std.mem.asBytes(&r);
        var sent: usize = 0;
        while (sent < bytes.len) {
            const rc = std.os.linux.write(write_fd, bytes[sent..].ptr, bytes.len - sent);
            if (std.os.linux.errno(rc) == .INTR) continue;
            if (std.os.linux.errno(rc) != .SUCCESS or rc == 0) std.c._exit(17);
            sent += rc;
        }
        _ = std.os.linux.close(write_fd);
        // Stay alive without calling tab.close() until the parent sends SIGKILL.
        while (true) {
            const ts: std.os.linux.timespec = .{ .sec = 10, .nsec = 0 };
            _ = std.os.linux.nanosleep(&ts, null);
        }
    }

    fn readReady(fd: c_int) !Ready {
        var r: Ready = undefined;
        const bytes = std.mem.asBytes(&r);
        var got: usize = 0;
        while (got < bytes.len) {
            const rc = std.os.linux.read(fd, bytes[got..].ptr, bytes.len - got);
            if (std.os.linux.errno(rc) == .INTR) continue;
            if (std.os.linux.errno(rc) != .SUCCESS or rc == 0) return error.ChildExitedEarly;
            got += rc;
        }
        return r;
    }
};

test "FITQ n-gram table shared (TP2 SIGKILL proof): two forked ranks share one inode, unlink after both map, and leave 0 files after SIGKILL" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const t = std.testing;
    const linux = std.os.linux;
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    var shm = t.tmpDir(.{});
    defer shm.cleanup();
    const dir = shm.dir.handle;
    const mapped = try f.open(.mapped, .{});
    defer mapped.close();

    var pipes: [2][2]c_int = .{ .{ -1, -1 }, .{ -1, -1 } };
    var pids: [2]c_int = .{ -1, -1 };
    var reaped: [2]bool = .{ false, false };
    defer {
        for (0..2) |i| {
            if (pipes[i][0] >= 0) _ = linux.close(pipes[i][0]);
            if (pipes[i][1] >= 0) _ = linux.close(pipes[i][1]);
            if (pids[i] > 0 and !reaped[i]) {
                _ = SigkillProof.kill(pids[i], 9);
                var st: c_int = 0;
                _ = std.c.waitpid(pids[i], &st, 0);
            }
        }
    }

    for (0..2) |i| {
        try t.expectEqual(@as(c_int, 0), std.c.pipe2(&pipes[i], .{ .CLOEXEC = true }));
        const pid = SigkillProof.fork();
        try t.expect(pid >= 0);
        if (pid == 0) {
            _ = linux.close(pipes[i][0]);
            if (i == 1 and pipes[0][0] >= 0) _ = linux.close(pipes[0][0]);
            SigkillProof.runChild(&f, mapped, dir, 2, pipes[i][1]);
        }
        pids[i] = pid;
        _ = linux.close(pipes[i][1]);
        pipes[i][1] = -1;
    }

    const r0 = try SigkillProof.readReady(pipes[0][0]);
    const r1 = try SigkillProof.readReady(pipes[1][0]);
    try t.expectEqual(@as(u8, 1), r0.ok);
    try t.expectEqual(@as(u8, 1), r1.ok);
    try t.expectEqual(@intFromEnum(Hold.shm), r0.hold_tag);
    try t.expectEqual(@intFromEnum(Hold.shm), r1.hold_tag);
    try t.expect(r0.rows_checked > 0 and r0.rows_checked == r1.rows_checked);
    try t.expect(r0.made != r1.made);
    try t.expect(r0.ino != 0 and r0.ino == r1.ino);
    // Unlinked as soon as both ranks mapped it, even while both holders are still running.
    try t.expectEqual(@as(usize, 0), countPleFiles(dir));

    for (0..2) |i| {
        try t.expectEqual(@as(c_int, 0), SigkillProof.kill(pids[i], 9));
        var st: c_int = 0;
        try t.expectEqual(pids[i], std.c.waitpid(pids[i], &st, 0));
        reaped[i] = true;
        try t.expectEqual(@as(c_int, 9), st & 0x7f);
    }
    try t.expectEqual(@as(usize, 0), countPleFiles(dir));
}

test "FITQ n-gram table single-rank (TP1 SIGKILL proof): skips /dev/shm naming, sweeps stale same-name and other files, and leaves 0 files after SIGKILL" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const t = std.testing;
    const linux = std.os.linux;
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    var shm = t.tmpDir(.{});
    defer shm.cleanup();
    const dir = shm.dir.handle;
    const mapped = try f.open(.mapped, .{});
    defer mapped.close();

    const same_name = ple_shm.nameOf(try ple_shm.digestOf(f.mem));
    const other_stale = ple_shm.shared_prefix ++ "00000000000000cc";
    try shm.dir.writeFile(t.io, .{ .sub_path = &same_name, .data = "crashed-maker" });
    try shm.dir.writeFile(t.io, .{ .sub_path = other_stale, .data = "other-crashed" });
    try t.expectEqual(@as(usize, 2), countPleFiles(dir));

    var pipe_fds: [2]c_int = .{ -1, -1 };
    var pid: c_int = -1;
    var reaped = false;
    defer {
        if (pipe_fds[0] >= 0) _ = linux.close(pipe_fds[0]);
        if (pipe_fds[1] >= 0) _ = linux.close(pipe_fds[1]);
        if (pid > 0 and !reaped) {
            _ = SigkillProof.kill(pid, 9);
            var st: c_int = 0;
            _ = std.c.waitpid(pid, &st, 0);
        }
    }

    try t.expectEqual(@as(c_int, 0), std.c.pipe2(&pipe_fds, .{ .CLOEXEC = true }));
    pid = SigkillProof.fork();
    try t.expect(pid >= 0);
    if (pid == 0) {
        _ = linux.close(pipe_fds[0]);
        SigkillProof.runChild(&f, mapped, dir, 1, pipe_fds[1]);
    }
    _ = linux.close(pipe_fds[1]);
    pipe_fds[1] = -1;

    const r = try SigkillProof.readReady(pipe_fds[0]);
    try t.expectEqual(@as(u8, 1), r.ok);
    try t.expectEqual(@intFromEnum(Hold.anon), r.hold_tag);
    try t.expect(r.rows_checked > 0);
    try t.expectEqual(@as(usize, 0), countPleFiles(dir));

    try t.expectEqual(@as(c_int, 0), SigkillProof.kill(pid, 9));
    var st: c_int = 0;
    try t.expectEqual(pid, std.c.waitpid(pid, &st, 0));
    reaped = true;
    try t.expectEqual(@as(c_int, 9), st & 0x7f);
    try t.expectEqual(@as(usize, 0), countPleFiles(dir));
}
