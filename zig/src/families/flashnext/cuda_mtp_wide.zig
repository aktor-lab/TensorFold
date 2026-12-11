//! One load's wide-window buffers, lent to the stream that copies alone: no stream's own buffers grow for them.
const std = @import("std");
const cuda = @import("cuda");
const mtp = @import("cuda_mtp.zig");
const md = @import("cuda_mtp_draft.zig");
const wt = @import("cuda_prompt_wt.zig");
const Heads = @import("cuda_heads.zig").Heads;

pub const Wide = struct {
    streams: cuda.DeviceBuffer,
    best: cuda.DeviceBuffer,
    saved: cuda.DeviceBuffer,
    layout: md.Draft.Layout,
    /// A draft holds them, from its wide window until its next window or its release.
    lent: bool = false,

    pub fn init(d: *cuda.Driver, h: Heads, rows: usize) !Wide {
        const l: md.Draft.Layout = .ofRows(h, rows);
        var streams = try cuda.DeviceBuffer.alloc(d, rows * wt.wide * 2);
        errdefer streams.free();
        var best = try cuda.DeviceBuffer.alloc(d, md.bestBytes(rows));
        errdefer best.free();
        return .{ .streams = streams, .best = best, .saved = try cuda.DeviceBuffer.alloc(d, l.saved), .layout = l };
    }

    pub fn deinit(w: *Wide) void {
        w.streams.free();
        w.best.free();
        w.saved.free();
    }
};

/// A draft's own buffers, put by while it holds the load's wide ones.
pub const Own = struct { from: *Wide, streams: cuda.DeviceBuffer, best: cuda.DeviceBuffer, saved: cuda.DeviceBuffer, layout: md.Draft.Layout };

/// `d` (its last window closed, its rollback joined) takes the load's wide buffers.
pub fn lend(d: *mtp.Draft, w: *Wide) !void {
    if (d.own != null) return;
    if (w.lent or !w.layout.heads.eql(d.layout.heads)) return error.WindowTooWide;
    d.own = .{ .from = w, .streams = d.streams, .best = d.best, .saved = d.saved, .layout = d.layout };
    w.lent = true;
    d.streams = w.streams;
    d.best = w.best;
    d.saved = w.saved;
    d.layout = w.layout;
    d.point();
}

/// `d`'s own buffers again, the wide ones free for another stream.
pub fn giveBack(d: *mtp.Draft) void {
    const own = d.own orelse return;
    d.streams = own.streams;
    d.best = own.best;
    d.saved = own.saved;
    d.layout = own.layout;
    d.own = null;
    own.from.lent = false;
    d.point();
}
