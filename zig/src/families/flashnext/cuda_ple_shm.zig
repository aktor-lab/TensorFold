//! The n-gram table's shared hold (`shm`): one copy a host of a table file's shard parts, mapped read-only.
const std = @import("std");
const core = @import("core");
const Table = @import("cuda_ple_fitq.zig").Table;

/// The shared objects' names: this prefix and the first 8 bytes of the table file's header digest in hex (`nameOf`).
pub const shared_prefix = "tensorfold-ple-";
const Name = [shared_prefix.len + 16:0]u8;

/// The key of the FITQ file `memory` maps: sha256 of its first 16 + H bytes (cuda_fitq_bytes.headerDigest's rule).
pub fn digestOf(memory: []const u8) ![32]u8 {
    if (memory.len < 16 or !std.mem.eql(u8, memory[0..4], core.fitq.format_magic)) return notFitq();
    const h = std.math.cast(usize, std.mem.readInt(u64, memory[8..16], .little)) orelse return notFitq();
    if (h > memory.len - 16) return notFitq();
    var out: [32]u8 = undefined;
    var s = std.crypto.hash.sha2.Sha256.init(.{});
    s.update("TensorFold FITQ header v1");
    s.update(memory[0 .. 16 + h]);
    s.final(&out);
    return out;
}

fn notFitq() error{PleShmUnavailable} {
    std.log.warn("flashnext: n-gram table shared memory: the table's mapping does not start with a FITQ header (no key)", .{});
    return error.PleShmUnavailable;
}

/// The shared object's name for a header digest.
pub fn nameOf(digest: [32]u8) Name {
    var n: Name = @splat(0);
    @memcpy(n[0..shared_prefix.len], shared_prefix);
    for (digest[0..8], 0..) |b, i| {
        n[shared_prefix.len + 2 * i] = "0123456789abcdef"[b >> 4];
        n[shared_prefix.len + 2 * i + 1] = "0123456789abcdef"[b & 15];
    }
    return n;
}

/// Last page past shard parts: `complete` marks ready; unlinked once `joined` reaches `expected_ranks` (SIGKILL-safe).
const Trailer = extern struct {
    magic: [8]u8,
    data_len: u64,
    digest: [32]u8,
    complete: u32,
    maker_pid: i32,
    joined: u32,
    expected_ranks: u32,
};
const trailer_magic = "TFPLESHM".*;
pub const trailer_bytes = 4096;

/// One host copy of table parts in /dev/shm (read-only); unlinked once all ranks map it so SIGKILL cannot leak RAM.
pub const Shared = if (@import("builtin").os.tag == .linux) SharedLinux else SharedNone;

/// Off Linux there is no /dev/shm: the shared hold is refused and the table falls back to an anonymous copy.
const SharedNone = struct {
    name: Name,
    made: bool,
    swept: usize,
    own_dir: bool,
    unlinked: bool,

    pub fn init(_: []const u8, _: usize, _: ?std.posix.fd_t, _: usize) !SharedNone {
        std.log.warn("flashnext: n-gram table shared memory: Linux only", .{});
        return error.PleShmUnavailable;
    }
    pub fn sweepDir(_: ?std.posix.fd_t) usize {
        return 0;
    }
    pub fn acquire(_: *SharedNone, _: *Table) error{PleShmUnavailable}!void {
        return error.PleShmUnavailable;
    }
    pub fn data(_: *const SharedNone) []const u8 {
        unreachable;
    }
    pub fn writableView(_: *const SharedNone) ![]align(std.heap.page_size_min) u8 {
        unreachable;
    }
    pub fn lockRegister(_: *const SharedNone) void {}
    pub fn unlockRegister(_: *const SharedNone) void {}
    pub fn close(_: *SharedNone) void {}
};

/// Only the Linux shared hold can own a writable view. Anonymous pages belong to the table.
pub fn releaseView(view: []align(std.heap.page_size_min) u8) void {
    if (@import("builtin").os.tag != .linux) unreachable;
    std.posix.munmap(view);
}

const SharedLinux = struct {
    const linux = std.os.linux;
    const LOCK = std.posix.LOCK;
    const at_symlink_nofollow: u32 = 0x100;
    const at_empty_path: u32 = 0x1000;

    /// The directory (/dev/shm unless a test gives its own) and whether this owns its descriptor.
    dir: linux.fd_t,
    own_dir: bool,
    name: Name,
    digest: [32]u8,
    /// The shard parts' bytes rounded up to a page; the trailer's page follows.
    data_len: usize,
    /// Number of participating rank processes that share this object (unlink once all have mapped it).
    ranks: usize = 1,
    fd: linux.fd_t = -1,
    region: ?[]align(std.heap.page_size_min) u8 = null,
    /// Whether this process filled it (else it found it complete).
    made: bool = false,
    /// Whether this process unlinked the directory entry after all participating ranks mapped it.
    unlinked: bool = false,
    /// Unheld objects removed at open.
    swept: usize = 0,

    pub fn init(memory: []const u8, data_len: usize, dir: ?std.posix.fd_t, ranks: usize) !SharedLinux {
        const digest = try digestOf(memory);
        const d: linux.fd_t = dir orelse try openDir();
        return .{
            .dir = d,
            .own_dir = dir == null,
            .name = nameOf(digest),
            .digest = digest,
            .data_len = data_len,
            .ranks = @max(ranks, 1),
        };
    }

    fn openDir() !linux.fd_t {
        const path = @import("sys").environment.Process.get(.{}, @import("cuda_ple_fitq.zig").shm_dir_env) orelse "/dev/shm";
        var path_z: [std.fs.max_path_bytes:0]u8 = undefined;
        if (path.len == 0 or path.len >= path_z.len) return error.PleShmUnavailable;
        @memcpy(path_z[0..path.len], path);
        path_z[path.len] = 0;
        return @intCast(try sys(linux.openat(linux.AT.FDCWD, &path_z, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0), "open the shared-object directory"));
    }

    /// Defense-in-depth sweep of unheld `tensorfold-ple-*` files in `dir` (or the configured shm directory when null).
    pub fn sweepDir(dir: ?std.posix.fd_t) usize {
        if (dir) |d| return sweepFd(d);
        const d = openDir() catch return 0;
        defer _ = linux.close(d);
        return sweepFd(d);
    }

    pub fn data(s: *const SharedLinux) []const u8 {
        return s.region.?[0..s.data_len];
    }

    /// The object's data mapped again, read-write and shared: the same pages as `data`, a mapping the driver can
    pub fn writableView(s: *const SharedLinux) ![]align(std.heap.page_size_min) u8 {
        return std.posix.mmap(null, s.data_len, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, s.fd, 0);
    }

    /// Waits until no other process registers the object's pages for its card, then holds that turn until
    pub fn lockRegister(s: *const SharedLinux) void {
        s.registerLock(linux.F.WRLCK, linux.F.OFD_SETLKW);
    }

    pub fn unlockRegister(s: *const SharedLinux) void {
        s.registerLock(linux.F.UNLCK, linux.F.OFD_SETLK);
    }

    fn registerLock(s: *const SharedLinux, kind: i16, cmd: i32) void {
        var l = std.mem.zeroes(linux.Flock);
        l.type = kind;
        l.whence = linux.SEEK.SET;
        l.start = @intCast(s.data_len);
        l.len = 1;
        while (true) switch (linux.errno(linux.fcntl(s.fd, cmd, @intFromPtr(&l)))) {
            .SUCCESS => return,
            .INTR => continue,
            else => |e| {
                std.log.warn("flashnext: n-gram table shared memory {s}: the registration lock failed ({t}); registering without it", .{ s.name[0..], e });
                return;
            },
        };
    }

    /// Sweeps, then maps the object, filling it through `t` if no process has; PleShmUnavailable when it cannot.
    pub fn acquire(s: *SharedLinux, t: *Table) !void {
        s.swept = s.sweep();
        for (0..retries) |_| {
            s.fd = @intCast(try sys(linux.openat(s.dir, &s.name, .{ .ACCMODE = .RDWR, .CREAT = true, .CLOEXEC = true, .NOFOLLOW = true }, 0o600), "open"));
            const done = s.attempt(t) catch |err| {
                s.drop();
                return err;
            };
            if (done) return;
            s.drop();
        }
        std.log.warn("flashnext: n-gram table shared memory {s}: neither complete nor makeable after {d} looks", .{ s.name[0..], retries });
        return error.PleShmUnavailable;
    }

    /// Looks before acquire gives up: each a name that moved, or a lost race to make the object (a short sleep after).
    const retries = 1000;

    /// One look at the object on `s.fd`: true once mapped (found complete or made here), false to open the name again.
    fn attempt(s: *SharedLinux, t: *Table) !bool {
        try lock(s.fd, LOCK.SH); // waits while a maker holds it exclusively
        if (!s.named()) return false;
        if (s.complete()) {
            if (!try s.map()) return false;
            return s.recordJoin();
        }
        // unfinished: only a sole holder makes it (a blocking EX would wait on makers' kept SH); a refused try drops SH
        if (!tryLock(s.fd, LOCK.EX)) {
            const ts: linux.timespec = .{ .sec = 0, .nsec = @intCast(10_000_000 + @mod(linux.gettid(), 10) * 1_000_000) };
            _ = linux.nanosleep(&ts, null);
            return false;
        }
        if (!s.named()) return false;
        if (s.complete()) {
            try s.claimComplete();
            return s.map();
        }
        try s.make(t);
        return true;
    }

    /// Maps the complete object read-only.
    fn map(s: *SharedLinux) !bool {
        s.region = std.posix.mmap(null, s.data_len + trailer_bytes, .{ .READ = true }, .{ .TYPE = .SHARED }, s.fd, 0) catch |err| {
            std.log.warn("flashnext: n-gram table shared memory {s}: mmap failed ({t})", .{ s.name[0..], err });
            return error.PleShmUnavailable;
        };
        _ = linux.madvise(s.region.?.ptr, s.region.?.len, linux.MADV.HUGEPAGE);
        s.made = false;
        return true;
    }

    fn expectedRanks(ranks: usize) u32 {
        return @intCast(@max(@as(usize, 1), @min(ranks, std.math.maxInt(u32))));
    }

    /// Fills the object held alone: emptied, reserved, parts copied, trailer written, read-only, lock shared again.
    fn make(s: *SharedLinux, t: *Table) !void {
        errdefer _ = linux.unlinkat(s.dir, &s.name, 0);
        const total = s.data_len + trailer_bytes;
        _ = try sys(linux.ftruncate(s.fd, 0), "truncate");
        const e = linux.errno(linux.fallocate(s.fd, 0, 0, @intCast(total)));
        if (e != .SUCCESS) {
            std.log.warn("flashnext: n-gram table shared memory {s}: reserving {d} bytes failed ({t}: no room in the directory's tmpfs?)", .{ s.name[0..], total, e });
            return error.PleShmUnavailable;
        }
        const region = std.posix.mmap(null, total, .{ .READ = true, .WRITE = true }, .{ .TYPE = .SHARED }, s.fd, 0) catch |err| {
            std.log.warn("flashnext: n-gram table shared memory {s}: mmap failed ({t})", .{ s.name[0..], err });
            return error.PleShmUnavailable;
        };
        s.region = region;
        _ = linux.madvise(region.ptr, region.len, linux.MADV.HUGEPAGE);
        try t.copyHeld(region[0..s.data_len]);
        const tr: *Trailer = @ptrCast(@alignCast(region.ptr + s.data_len));
        tr.* = .{
            .magic = trailer_magic,
            .data_len = s.data_len,
            .digest = s.digest,
            .complete = 0,
            .maker_pid = linux.getpid(),
            .joined = 1,
            .expected_ranks = expectedRanks(s.ranks),
        };
        @atomicStore(u32, &tr.complete, 1, .release);
        _ = try sys(linux.mprotect(region.ptr, region.len, .{ .READ = true }), "mprotect");
        if (s.ranks <= 1) _ = s.unlinkNamed();
        try lock(s.fd, LOCK.SH);
        s.made = true;
    }

    /// Sole holder (LOCK.EX) claiming an already-complete object: resets join counter for this server's ranks.
    fn claimComplete(s: *SharedLinux) !void {
        var tr: Trailer = undefined;
        if (!preadAll(s.fd, std.mem.asBytes(&tr), @intCast(s.data_len))) return error.PleShmUnavailable;
        tr.maker_pid = linux.getpid();
        tr.joined = 1;
        tr.expected_ranks = expectedRanks(s.ranks);
        if (!pwriteAll(s.fd, std.mem.asBytes(&tr), @intCast(s.data_len))) return error.PleShmUnavailable;
        if (s.ranks <= 1) _ = s.unlinkNamed();
        try lock(s.fd, LOCK.SH);
    }

    /// Record a non-maker join under OFD lock, unlinking once all ranks join; false retries if already unlinked.
    fn recordJoin(s: *SharedLinux) !bool {
        try s.joinLock(linux.F.WRLCK, linux.F.OFD_SETLKW);
        defer s.joinLock(linux.F.UNLCK, linux.F.OFD_SETLK) catch {};
        if (!s.named()) return false;
        var tr: Trailer = undefined;
        if (!preadAll(s.fd, std.mem.asBytes(&tr), @intCast(s.data_len))) return false;
        if (!std.mem.eql(u8, &tr.magic, &trailer_magic) or tr.complete != 1 or tr.data_len != s.data_len or !std.mem.eql(u8, &tr.digest, &s.digest)) return false;
        tr.joined +|= 1;
        if (!pwriteAll(s.fd, std.mem.asBytes(&tr.joined), @intCast(s.data_len + @offsetOf(Trailer, "joined")))) return error.PleShmUnavailable;
        const target = @max(tr.expected_ranks, expectedRanks(s.ranks));
        if (tr.joined >= target and s.unlinkNamed()) {
            std.log.info("flashnext: n-gram table shared memory {s}: unlinked after {d}/{d} ranks mapped (reclaimed on exit)", .{ s.name[0..], tr.joined, target });
        }
        return true;
    }

    /// Unlinks `s.name` only if it still refers to `s.fd`'s inode.
    fn unlinkNamed(s: *SharedLinux) bool {
        if (!s.named()) return false;
        if (linux.errno(linux.unlinkat(s.dir, &s.name, 0)) != .SUCCESS) return false;
        s.unlinked = true;
        return true;
    }

    /// Serializes `Trailer.joined` updates on byte `s.data_len + 1` (disjoint from `registerLock`'s byte `s.data_len`).
    fn joinLock(s: *const SharedLinux, kind: i16, cmd: i32) !void {
        var l = std.mem.zeroes(linux.Flock);
        l.type = kind;
        l.whence = linux.SEEK.SET;
        l.start = @intCast(s.data_len + 1);
        l.len = 1;
        while (true) switch (linux.errno(linux.fcntl(s.fd, cmd, @intFromPtr(&l)))) {
            .SUCCESS => return,
            .INTR => continue,
            else => |e| {
                std.log.warn("flashnext: n-gram table shared memory {s}: the join lock failed ({t})", .{ s.name[0..], e });
                return error.PleShmUnavailable;
            },
        };
    }

    fn preadAll(fd: linux.fd_t, buf: []u8, offset: i64) bool {
        var done: usize = 0;
        while (done < buf.len) {
            const rc = linux.pread(fd, buf[done..].ptr, buf.len - done, offset + @as(i64, @intCast(done)));
            switch (linux.errno(rc)) {
                .SUCCESS => {
                    if (rc == 0) return false;
                    done += rc;
                },
                .INTR => continue,
                else => return false,
            }
        }
        return true;
    }

    fn pwriteAll(fd: linux.fd_t, buf: []const u8, offset: i64) bool {
        var done: usize = 0;
        while (done < buf.len) {
            const rc = linux.pwrite(fd, buf[done..].ptr, buf.len - done, offset + @as(i64, @intCast(done)));
            switch (linux.errno(rc)) {
                .SUCCESS => {
                    if (rc == 0) return false;
                    done += rc;
                },
                .INTR => continue,
                else => return false,
            }
        }
        return true;
    }

    /// Whether the open object is complete: its full size, and a trailer of this table's length and digest.
    fn complete(s: *const SharedLinux) bool {
        var st: linux.Statx = undefined;
        if (linux.errno(linux.statx(s.fd, "", at_empty_path, .{ .SIZE = true }, &st)) != .SUCCESS or st.size != s.data_len + trailer_bytes) return false;
        var tr: Trailer = undefined;
        if (!preadAll(s.fd, std.mem.asBytes(&tr), @intCast(s.data_len))) return false;
        return std.mem.eql(u8, &tr.magic, &trailer_magic) and tr.complete == 1 and tr.data_len == s.data_len and std.mem.eql(u8, &tr.digest, &s.digest);
    }

    /// Whether the name still names the open object.
    fn named(s: *const SharedLinux) bool {
        return same(s.dir, &s.name, s.fd);
    }

    /// Unmapped and closed, the name left (a retry, or a failure before any lock was ours alone).
    pub fn drop(s: *SharedLinux) void {
        if (s.region) |r| std.posix.munmap(r);
        s.region = null;
        if (s.fd >= 0) _ = linux.close(s.fd);
        s.fd = -1;
    }

    /// Unmapped; the name taken away when no other process holds the object (the last server's exit frees it).
    pub fn close(s: *SharedLinux) void {
        if (s.region) |r| std.posix.munmap(r);
        s.region = null;
        if (s.fd >= 0 and tryLock(s.fd, LOCK.EX) and s.named() and linux.errno(linux.unlinkat(s.dir, &s.name, 0)) == .SUCCESS)
            std.log.info("flashnext: n-gram table shared memory {s}: removed (no other process holds it)", .{s.name[0..]});
        s.drop();
        if (s.own_dir) _ = linux.close(s.dir);
    }

    /// Remove every unheld object of this naming (non-blocking EX lock), including stale same-name files.
    fn sweep(s: *const SharedLinux) usize {
        return sweepFd(s.dir);
    }

    fn sweepFd(dir: linux.fd_t) usize {
        const r = linux.openat(dir, ".", .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0);
        if (linux.errno(r) != .SUCCESS) return 0;
        const list: linux.fd_t = @intCast(r);
        defer _ = linux.close(list);
        var buf: [8192]u8 align(8) = undefined;
        var removed: usize = 0;
        while (true) {
            const n = linux.getdents64(list, &buf, buf.len);
            if (linux.errno(n) != .SUCCESS or n == 0) return removed;
            var at: usize = 0;
            while (at < n) {
                const ent: *align(1) const linux.dirent64 = @ptrCast(&buf[at]);
                const name: [*:0]const u8 = @ptrCast(&buf[at + @offsetOf(linux.dirent64, "name")]);
                at += ent.reclen;
                const text = std.mem.span(name);
                if (!std.mem.startsWith(u8, text, shared_prefix)) continue;
                removed += @intFromBool(removeUnheld(dir, name));
            }
        }
    }

    fn removeUnheld(dir: linux.fd_t, name: [*:0]const u8) bool {
        const r = linux.openat(dir, name, .{ .ACCMODE = .RDONLY, .CLOEXEC = true, .NOFOLLOW = true, .NONBLOCK = true }, 0);
        if (linux.errno(r) != .SUCCESS) return false;
        const fd: linux.fd_t = @intCast(r);
        defer _ = linux.close(fd);
        if (!tryLock(fd, LOCK.EX) or !same(dir, name, fd)) return false;
        var st: linux.Statx = undefined;
        const size: u64 = if (linux.errno(linux.statx(fd, "", at_empty_path, .{ .SIZE = true }, &st)) == .SUCCESS) st.size else 0;
        if (linux.errno(linux.unlinkat(dir, name, 0)) != .SUCCESS) return false;
        std.log.info("flashnext: n-gram table shared memory: removed {s} ({d} bytes): no process held it", .{ std.mem.span(name), size });
        return true;
    }

    fn same(dir: linux.fd_t, name: [*:0]const u8, fd: linux.fd_t) bool {
        var a: linux.Statx = undefined;
        var b: linux.Statx = undefined;
        if (linux.errno(linux.statx(dir, name, at_symlink_nofollow, .{ .INO = true }, &a)) != .SUCCESS) return false;
        if (linux.errno(linux.statx(fd, "", at_empty_path, .{ .INO = true }, &b)) != .SUCCESS) return false;
        return a.ino == b.ino and a.dev_major == b.dev_major and a.dev_minor == b.dev_minor;
    }

    fn lock(fd: linux.fd_t, op: i32) !void {
        while (true) switch (linux.errno(linux.flock(fd, op))) {
            .SUCCESS => return,
            .INTR => continue,
            else => |e| {
                std.log.warn("flashnext: n-gram table shared memory: flock failed ({t})", .{e});
                return error.PleShmUnavailable;
            },
        };
    }

    fn tryLock(fd: linux.fd_t, op: i32) bool {
        return linux.errno(linux.flock(fd, op | LOCK.NB)) == .SUCCESS;
    }

    fn sys(rc: usize, what: []const u8) !usize {
        const e = linux.errno(rc);
        if (e == .SUCCESS) return rc;
        std.log.warn("flashnext: n-gram table shared memory: {s} failed ({t})", .{ what, e });
        return error.PleShmUnavailable;
    }
};
