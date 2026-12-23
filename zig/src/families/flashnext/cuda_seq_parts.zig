//! A stream's fresh caches: kv8-aware sizes, whole buffers (seqOn) or views of one reused block (cuda_lane_parts.zig).
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const prompt = @import("cuda_prompt.zig");
const Engine = prompt.Engine;
const Seq = prompt.Seq;
const linear_n = wt.linear_n;
const attn_n = wt.attn_n;
const ple_tail_n = wt.ple_tail_n;
const wide = wt.wide;
const vocab = wt.vocab;
const sizes = @import("cuda_seq_bytes.zig");
const Heads = @import("cuda_heads.zig").Heads;
const pages = @import("cuda_pages.zig");

/// One attention layer's keys (or values) for `cap` positions at heads `h`; kv8 runs at the whole layer only.
pub fn kvBytes(cap: usize, h: Heads) usize {
    return if (prompt.kv8) cap * prompt.kvRowBytes() else sizes.kvBytes(cap, h);
}

/// Device bytes `Engine.newSeq(cap)` allocates at heads `h`: sizes.seqBytes with kv8's keys and values.
pub fn seqBytes(cap: usize, h: Heads) usize {
    return sizes.seqBytes(cap, h) - 2 * h.fullLayers() * (sizes.kvBytes(cap, h) - kvBytes(cap, h));
}

/// Contiguous storage or the page diagnostic's rounded arena and table (kv8 never runs on pages).
pub fn seqBytesPaged(cap: usize, tokens: usize, h: Heads) !usize {
    if (tokens == 0 and cap > 0 and cap <= prompt.max_tokens) return seqBytes(cap, h);
    return sizes.seqBytesPaged(cap, tokens, h);
}

/// A fresh cache of `cap` tokens on `stream` at the whole layer's heads (the layer check's rig); see seqOn.
pub fn freshSeq(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: cuda.Stream, eos: i64, cap: usize, given: ?pages.Paged) !Seq {
    return seqOn(gpa, driver, stream, eos, cap, given, .full);
}

/// A fresh cache of `cap` tokens at heads `h` (zero states and tail, an n-gram window of `eos`); `given` pages owned.
pub fn seqOn(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: cuda.Stream, eos: i64, cap: usize, given: ?pages.Paged, h: Heads) !Seq {
    var paged = given;
    errdefer if (paged) |*p| p.deinit(gpa);
    if (cap == 0 or cap > prompt.max_tokens) return error.UnexpectedTensor;
    _ = try seqBytesPaged(cap, if (paged) |p| p.tokens else 0, h);
    var seq: Seq = .{
        .gen = @import("cuda_window_graph.zig").nextGen(),
        .stream = stream,
        .heads = h,
        .paged = paged,
        .conv = &.{},
        .state = &.{},
        .kc = &.{},
        .vc = &.{},
        .ikc = &.{},
        .pooled = &.{},
        .tail = .{ .d = driver, .ptr = 0, .len = 0 },
        .history = .{ eos, eos },
        .fed = 0,
        .logits = &.{},
        .cap = cap,
    };
    paged = null; // seq owns the pages from here
    // One rollback owns every published array, and drains before releasing any destination.
    errdefer seq.deinit(gpa);
    seq.logits = try gpa.alloc(u8, vocab * 2);
    seq.conv = try prompt.zeros(gpa, driver, stream, h.linearLayers(), sizes.convBytes(h));
    seq.state = try zeroStates(gpa, driver, stream, h);
    seq.kc = if (seq.paged) |*p| try p.views(gpa, driver, .key) else try prompt.zeros(gpa, driver, stream, h.fullLayers(), kvBytes(cap, h));
    seq.vc = if (seq.paged) |*p| try p.views(gpa, driver, .value) else try prompt.zeros(gpa, driver, stream, h.fullLayers(), kvBytes(cap, h));
    seq.ikc = if (seq.paged) |*p| try p.views(gpa, driver, .index) else try prompt.zeros(gpa, driver, stream, h.fullLayers(), sizes.indexBytes(cap));
    seq.pooled = if (seq.paged) |*p| try p.views(gpa, driver, .pooled) else try prompt.zeros(gpa, driver, stream, h.fullLayers(), sizes.pooledBytes(cap));
    seq.tail = try cuda.DeviceBuffer.alloc(driver, ple_tail_n * h.wide() * 2);
    try seq.tail.fill8(0, stream.handle);
    return seq;
}

/// A sequence's fixed-size buffers in one block (newSeqIn) at heads `h`: its conv windows, states and n-gram tail.
pub fn seqPartsBytes(h: Heads) usize {
    const a = std.mem.alignForward;
    return h.linearLayers() * a(usize, sizes.convBytes(h), 256) + sizes.totalStateBytesAligned(h, 256) + a(usize, ple_tail_n * h.wide() * 2, 256);
}

/// Allocates and zeroes one GDN state buffer per linear layer with its per-layer byte size.
fn zeroStates(gpa: std.mem.Allocator, driver: *const cuda.Driver, stream: cuda.Stream, h: Heads) ![]cuda.DeviceBuffer {
    const n = h.linearLayers();
    const bs = try gpa.alloc(cuda.DeviceBuffer, n);
    var made: usize = 0;
    errdefer {
        cuda.completion.drain(driver, stream, "Flash Next sequence fills did not drain before rollback");
        for (bs[0..made]) |*b| b.free();
        gpa.free(bs);
    }
    while (made < n) {
        bs[made] = try cuda.DeviceBuffer.alloc(driver, sizes.stateBytesLayer(h, made));
        made += 1; // counted before its fill, so a failed fill frees it with the rest
        try bs[made - 1].fill8(0, stream.handle);
    }
    return bs;
}

/// Borrowed views for each linear layer's GDN state, 256-byte aligned.
fn stateViewsAt(gpa: std.mem.Allocator, d: *const cuda.Driver, p: *u64, h: Heads) ![]cuda.DeviceBuffer {
    const n = h.linearLayers();
    const bs = try gpa.alloc(cuda.DeviceBuffer, n);
    for (bs, 0..) |*b, li| b.* = viewAt(d, p, sizes.stateBytesLayer(h, li));
    return bs;
}

/// A sequence's attention caches in one block (newSeqBlocks) for `cap` tokens at heads `h`: kc, vc, ikc and pooled.
pub fn kvBlockBytes(cap: usize, h: Heads) usize {
    const a = std.mem.alignForward;
    return h.fullLayers() * (2 * a(usize, kvBytes(cap, h), 256) + a(usize, sizes.indexBytes(cap), 256) + a(usize, sizes.pooledBytes(cap), 256));
}

/// `n` borrowed views of `len` bytes from `p` on, 256-byte aligned (the block stays its owner's).
fn viewsAt(gpa: std.mem.Allocator, d: *const cuda.Driver, p: *u64, n: usize, len: usize) ![]cuda.DeviceBuffer {
    const bs = try gpa.alloc(cuda.DeviceBuffer, n);
    for (bs) |*b| b.* = viewAt(d, p, len);
    return bs;
}

fn viewAt(d: *const cuda.Driver, p: *u64, len: usize) cuda.DeviceBuffer {
    const b: cuda.DeviceBuffer = .{ .d = d, .ptr = p.*, .len = len, .borrowed = true };
    p.* += std.mem.alignForward(usize, len, 256);
    return b;
}

/// A contiguous sequence whose conv windows, states and tail are views of `block` (zeroed here); its caches its own.
pub fn newSeqIn(e: *Engine, cap: usize, block: cuda.DeviceBuffer) !Seq {
    if (block.len < seqPartsBytes(e.heads)) return error.UnexpectedTensor;
    if (!@import("cuda_window_graph.zig").reuseSetting()) e.round_graph.clear();
    if (cap == 0 or cap > prompt.max_tokens) return error.UnexpectedTensor;
    _ = try seqBytesPaged(cap, 0, e.heads);
    var seq: Seq = .{
        .gen = @import("cuda_window_graph.zig").nextGen(),
        .stream = e.stream.*,
        .heads = e.heads,
        .conv = &.{},
        .state = &.{},
        .kc = &.{},
        .vc = &.{},
        .ikc = &.{},
        .pooled = &.{},
        .tail = .{ .d = e.driver, .ptr = 0, .len = 0 },
        .history = .{ e.eos, e.eos },
        .fed = 0,
        .logits = &.{},
        .cap = cap,
    };
    errdefer seq.deinit(e.gpa);
    seq.logits = try e.gpa.alloc(u8, vocab * 2);
    try e.stream.d.check(e.stream.d.api.cuMemsetD8Async(block.ptr, 0, seqPartsBytes(e.heads), e.stream.handle), "cuMemsetD8Async");
    var at = block.ptr;
    seq.conv = try viewsAt(e.gpa, e.driver, &at, e.heads.linearLayers(), sizes.convBytes(e.heads));
    seq.state = try stateViewsAt(e.gpa, e.driver, &at, e.heads);
    seq.tail = viewAt(e.driver, &at, ple_tail_n * e.heads.wide() * 2);
    seq.kc = try prompt.zeros(e.gpa, e.driver, e.stream.*, e.heads.fullLayers(), kvBytes(cap, e.heads));
    seq.vc = try prompt.zeros(e.gpa, e.driver, e.stream.*, e.heads.fullLayers(), kvBytes(cap, e.heads));
    seq.ikc = try prompt.zeros(e.gpa, e.driver, e.stream.*, e.heads.fullLayers(), sizes.indexBytes(cap));
    seq.pooled = try prompt.zeros(e.gpa, e.driver, e.stream.*, e.heads.fullLayers(), sizes.pooledBytes(cap));
    return seq;
}

/// A contiguous sequence whose fixed parts and attention caches are zeroed views of `block` and `kv_block` (zero cuMemA
pub fn newSeqBlocks(e: *Engine, cap: usize, block: cuda.DeviceBuffer, kv_block: cuda.DeviceBuffer) !Seq {
    const parts_len = seqPartsBytes(e.heads);
    const kv_len = kvBlockBytes(cap, e.heads);
    if (block.len < parts_len or kv_block.len < kv_len) return error.UnexpectedTensor;
    if (!@import("cuda_window_graph.zig").reuseSetting()) e.round_graph.clear();
    if (cap == 0 or cap > prompt.max_tokens) return error.UnexpectedTensor;
    _ = try seqBytesPaged(cap, 0, e.heads);
    var seq: Seq = .{
        .gen = @import("cuda_window_graph.zig").nextGen(),
        .stream = e.stream.*,
        .heads = e.heads,
        .conv = &.{},
        .state = &.{},
        .kc = &.{},
        .vc = &.{},
        .ikc = &.{},
        .pooled = &.{},
        .tail = .{ .d = e.driver, .ptr = 0, .len = 0 },
        .history = .{ e.eos, e.eos },
        .fed = 0,
        .logits = &.{},
        .cap = cap,
    };
    errdefer seq.deinit(e.gpa);
    seq.logits = try e.gpa.alloc(u8, vocab * 2);
    try e.stream.d.check(e.stream.d.api.cuMemsetD8Async(block.ptr, 0, parts_len, e.stream.handle), "cuMemsetD8Async");
    try e.stream.d.check(e.stream.d.api.cuMemsetD8Async(kv_block.ptr, 0, kv_len, e.stream.handle), "cuMemsetD8Async");
    var at = block.ptr;
    seq.conv = try viewsAt(e.gpa, e.driver, &at, e.heads.linearLayers(), sizes.convBytes(e.heads));
    seq.state = try stateViewsAt(e.gpa, e.driver, &at, e.heads);
    seq.tail = viewAt(e.driver, &at, ple_tail_n * e.heads.wide() * 2);
    std.debug.assert(at - block.ptr == parts_len);
    var kat = kv_block.ptr;
    seq.kc = try viewsAt(e.gpa, e.driver, &kat, e.heads.fullLayers(), kvBytes(cap, e.heads));
    seq.vc = try viewsAt(e.gpa, e.driver, &kat, e.heads.fullLayers(), kvBytes(cap, e.heads));
    seq.ikc = try viewsAt(e.gpa, e.driver, &kat, e.heads.fullLayers(), sizes.indexBytes(cap));
    seq.pooled = try viewsAt(e.gpa, e.driver, &kat, e.heads.fullLayers(), sizes.pooledBytes(cap));
    std.debug.assert(kat - kv_block.ptr == kv_len);
    return seq;
}
