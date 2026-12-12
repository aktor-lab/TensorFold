//! Flash-Next's two-card exchanges (TP2): fabric/tp's mailbox, opened once at load over the rank session's link.
const std = @import("std");
const cuda = @import("cuda");
const tp = @import("tp");
const wire = @import("cuda_rank_wire.zig");

pub const Mailbox = tp.mailbox.Mailbox;

pub const Options = struct {
    /// The largest launch's bytes a rank (default 20 MiB: fits a 2,048-row prompt half's 12 MiB mixer gather and
    slot_bytes: usize = 20 << 20,
    /// How long the rank link may take for each setup message.
    link_timeout_ms: u64 = 60_000,
};

/// Resolves the mailbox slot size in bytes from TF_FLASHNEXT_TP2_SLOT_MB (1..64 MiB), falling back to `default_bytes`.
pub fn slotBytes(default_bytes: usize) usize {
    const def_mb = @max(@as(usize, 1), default_bytes >> 20);
    const mb = @import("sys").environment.read(usize, "TF_FLASHNEXT_TP2_SLOT_MB", def_mb) catch def_mb;
    return mb << 20;
}

pub const image_env = "TF_TP_KERNEL_IMAGE";

/// The two processes' setup messages over the rank session's link (no other frame may be in flight): rank 0 sends
const LinkPeers = struct {
    link: wire.Link,
    rank: u32,
    timeout_ms: u64,

    fn gather(ctx: *anyopaque, mine: []const u8, out: []u8) anyerror!void {
        const lp: *const LinkPeers = @ptrCast(@alignCast(ctx));
        const n = mine.len;
        const until = wire.deadline(lp.timeout_ms);
        const peer = out[(1 - lp.rank) * n ..][0..n];
        if (lp.rank == 0) {
            try lp.link.send(mine, until);
            try lp.link.receive(peer, until);
        } else {
            try lp.link.receive(peer, until);
            try lp.link.send(mine, until);
        }
        @memcpy(out[lp.rank * n ..][0..n], mine);
    }
};

/// The mailbox of rank `rank` (0 or 1), on the current context; both ranks call it at the same point of their load.
pub fn open(gpa: std.mem.Allocator, d: *const cuda.Driver, link: wire.Link, rank: usize, opts: Options) !*Mailbox {
    // The rank link and its /dev/shm mailbox are Linux-only, even for a host-memory inbox.
    if (@import("builtin").os.tag != .linux) return error.RankPlatform;
    if (rank > 1) return error.BadRank;
    const cfg = try tp.Config.fromEnvFor(2, @intCast(rank));
    const inbox: tp.config.Inbox = if (@import("sys").environment.Process.get(.{}, "TF_TP_INBOX") == null) .auto else cfg.mailbox_inbox;
    const image = try readImage(gpa);
    defer gpa.free(image); // the module copies it at load
    var lp: LinkPeers = .{ .link = link, .rank = @intCast(rank), .timeout_ms = opts.link_timeout_ms };
    const peers: tp.mailbox.Peers = .{ .ctx = &lp, .rank = @intCast(rank), .world = 2, .gather = LinkPeers.gather };
    const m = try gpa.create(Mailbox);
    errdefer gpa.destroy(m);
    const slot = slotBytes(opts.slot_bytes);
    m.* = try Mailbox.initWith(d, peers, image, .{ .max_bytes = slot, .timeout_ns = cfg.mailbox_timeout_ns, .inbox = inbox, .ll_max_bytes = cfg.mailbox_ll_bytes, .ce_min_bytes = cfg.mailbox_ce_bytes });
    if (!m.rows) {
        std.log.err("flashnext TP2: {s} is a mailbox image without gatherRows/pick (tp_mailbox_rows_abi): rebuild it from this tree's mailbox.cu", .{image_env});
        m.deinit();
        return error.MailboxImageTooOld;
    }
    std.log.info("flashnext TP2: rank {d} of 2: exchanges through {s}-memory inboxes ({d} MiB a slot, TF_TP_INBOX={t})", .{ rank, if (m.isDirect()) "card" else "host", slot >> 20, inbox });
    return m;
}

/// The mailbox closed and freed; every stream that used it synchronised first.
pub fn close(gpa: std.mem.Allocator, m: *Mailbox) void {
    if (@import("builtin").os.tag != .linux) unreachable; // open cannot return a mailbox on this target
    m.deinit();
    gpa.destroy(m);
}

/// TF_TP_KERNEL_IMAGE's bytes (or the embedded mailbox fatbin when unset), 16-byte aligned.
fn readImage(gpa: std.mem.Allocator) ![]align(16) u8 {
    const path = @import("sys").environment.Process.get(.{}, image_env) orelse {
        const embedded = @import("tp_kernel").mailbox;
        if (embedded.len > 0) {
            const bytes = try gpa.alignedAlloc(u8, .@"16", embedded.len);
            @memcpy(bytes, embedded);
            return bytes;
        }
        std.log.err("flashnext TP2: {s} is not set and no mailbox fatbin was embedded in this build", .{image_env});
        return error.NoKernelImage;
    };
    const zpath = try std.fmt.allocPrintSentinel(gpa, "{s}", .{path}, 0);
    defer gpa.free(zpath);
    const fd = std.c.open(zpath, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
    if (fd < 0) {
        std.log.err("flashnext TP2: {s}={s} does not open", .{ image_env, path });
        return error.NoKernelImage;
    }
    defer _ = std.c.close(fd);
    const end = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end <= 0 or end > 1 << 26) return error.NoKernelImage;
    const bytes = try gpa.alignedAlloc(u8, .@"16", @intCast(end));
    errdefer gpa.free(bytes);
    var at: usize = 0;
    while (at < bytes.len) {
        const rc = std.c.pread(fd, bytes.ptr + at, bytes.len - at, @intCast(at));
        if (rc <= 0) return error.NoKernelImage;
        at += @intCast(rc);
    }
    return bytes;
}

test "TP2 exchange setup: the link's gather puts each rank's blob in rank order on both sides" {
    // two ranks over a socket pair, each gathering its own 3 bytes
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var fds: [2]std.c.fd_t = undefined;
    if (std.c.socketpair(std.posix.AF.UNIX, std.posix.SOCK.STREAM, 0, &fds) != 0) return error.SkipZigTest;
    defer for (fds) |fd| {
        _ = std.c.close(fd);
    };
    const Side = struct {
        fn run(lp: *LinkPeers, mine: []const u8, out: []u8) void {
            LinkPeers.gather(lp, mine, out) catch @panic("gather");
        }
    };
    var lp0: LinkPeers = .{ .link = .{ .fd = fds[0] }, .rank = 0, .timeout_ms = 5000 };
    var lp1: LinkPeers = .{ .link = .{ .fd = fds[1] }, .rank = 1, .timeout_ms = 5000 };
    var out0: [6]u8 = undefined;
    var out1: [6]u8 = undefined;
    const th = try std.Thread.spawn(.{}, Side.run, .{ &lp1, "def", &out1 });
    Side.run(&lp0, "abc", &out0);
    th.join();
    try std.testing.expectEqualStrings("abcdef", &out0);
    try std.testing.expectEqualStrings("abcdef", &out1);
}

test "TP2 slotBytes defaults to 20 MiB and honors TF_FLASHNEXT_TP2_SLOT_MB" {
    const env = @import("sys").env;
    try std.testing.expectEqual(@as(usize, 20 << 20), slotBytes((Options{}).slot_bytes));
    _ = env.setenv("TF_FLASHNEXT_TP2_SLOT_MB", "4", 1);
    defer _ = env.unsetenv("TF_FLASHNEXT_TP2_SLOT_MB");
    try std.testing.expectEqual(@as(usize, 4 << 20), slotBytes((Options{}).slot_bytes));
}
