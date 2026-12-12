//! CUDA graph caches and contiguous tap-copy span coalescing for Flash-Next DFlash2.
const std = @import("std");
const cuda = @import("cuda");
const df = @import("dflash.zig");

/// A coalesced contiguous device-to-device copy span from `taps` into `dr.cin + dst_row * TAP_ROW`.
pub const CopySpan = struct { dst_row: usize, taps: u64, n: usize };

/// Coalesce adjacent context runs whose source tap addresses are contiguous into minimal DtoD copy spans.
pub fn coalesceRuns(tap_bytes: usize, runs: []const df.Run, out: *[df.MAX_S]CopySpan) []const CopySpan {
    var count: usize = 0;
    var row: usize = 0;
    for (runs) |r| {
        if (r.n == 0) continue;
        if (count > 0) {
            const prev = &out[count - 1];
            if (prev.taps + prev.n * tap_bytes == r.taps) {
                prev.n += r.n;
                row += r.n;
                continue;
            }
        }
        out[count] = .{ .dst_row = row, .taps = r.taps, .n = r.n };
        count += 1;
        row += r.n;
    }
    return out[0..count];
}

/// Host values baked into a captured CUDA graph for `dflash_block.ingestPass`.
pub const IngestGraphKey = struct {
    n: u16,
    kit_gen: u64 = 0,
};

/// Fixed-capacity LRU cache of CUDA-graph executables keyed by `K`.
pub fn GraphCache(comptime K: type) type {
    return struct {
        pub const cap: usize = 64;
        const Self = @This();
        const Entry = struct { key: K, exec: cuda.graph.Exec, used: u64 };
        entries: [cap]?Entry = @splat(null),
        clock: u64 = 0,
        hits: u64 = 0,
        misses: u64 = 0,

        pub fn lookup(self: *Self, key: K) ?*const cuda.graph.Exec {
            for (&self.entries) |*slot| {
                if (slot.*) |*e| if (std.meta.eql(e.key, key)) {
                    self.clock += 1;
                    e.used = self.clock;
                    self.hits += 1;
                    return &e.exec;
                };
            }
            self.misses += 1;
            return null;
        }

        pub fn put(self: *Self, key: K, exec: cuda.graph.Exec) void {
            self.clock += 1;
            var victim: usize = 0;
            var oldest: u64 = std.math.maxInt(u64);
            for (&self.entries, 0..) |*slot, i| {
                if (slot.* == null) {
                    slot.* = .{ .key = key, .exec = exec, .used = self.clock };
                    return;
                }
                if (slot.*.?.used < oldest) {
                    oldest = slot.*.?.used;
                    victim = i;
                }
            }
            if (self.entries[victim]) |*old| old.exec.deinit();
            self.entries[victim] = .{ .key = key, .exec = exec, .used = self.clock };
        }

        pub fn clear(self: *Self) void {
            for (&self.entries) |*slot| {
                if (slot.*) |*e| e.exec.deinit();
                slot.* = null;
            }
        }
    };
}

pub const IngestGraphCache = GraphCache(IngestGraphKey);

/// Every host value `dflash_block.pass` bakes into a captured CUDA graph: stream count, attention kernel choice,
pub const BlockGraphKey = struct {
    s: u8,
    p: u8 = df.BLOCK - 1,
    attn_mode: u8,
    dp: bool,
    gather_mixed: bool,
    banded: bool = false,
    sc_h: u64,
    sc_mixed: u64,
    sc_xsm: u64,
    kit_gen: u64 = 0,
    fitq_head: u64 = 0,
};

pub const BlockGraphCache = GraphCache(BlockGraphKey);
