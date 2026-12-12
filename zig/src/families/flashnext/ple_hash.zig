//! Shared PLE n-gram hash table geometry and row-ID generator used by both CUDA and XPU backends.
const std = @import("std");

pub const ple_max_n: usize = 8;
pub const ple_max_heads: usize = 64;
pub const ple_max_shards: usize = 128;

fn splitmix64(value: u64) u64 {
    var v = value +% 0x9E3779B97F4A7C15;
    v = (v ^ (v >> 30)) *% 0xBF58476D1CE4E5B9;
    v = (v ^ (v >> 27)) *% 0x94D049BB133111EB;
    return v ^ (v >> 31);
}

fn isPrime(n: u64) bool {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    var d: u64 = 3;
    while (d <= n / d) : (d += 2) if (n % d == 0) return false;
    return true;
}

pub fn divCeilPos(a: i64, b: i64) i64 {
    return if (a <= 0) 0 else @divFloor(a - 1, b) + 1;
}

pub fn padToDivisor(total: i64, divisor: i64) !i64 {
    if (divisor <= 0) return error.UnexpectedTensor;
    return std.math.mul(i64, divCeilPos(total, divisor), divisor) catch return error.UnexpectedTensor;
}

pub const Location = struct { shard: usize, local: usize };

pub const PleHash = struct {
    n: usize,
    per: usize,
    heads: usize,
    eos: i64,
    dh: usize,
    shards: usize,
    sizes: [ple_max_heads]i64 = undefined,
    offsets: [ple_max_heads]i64 = undefined,
    mult: [ple_max_n]i64 = undefined,
    starts: [ple_max_shards + 1]i64 = undefined,

    pub fn init(args: struct {
        vocab: u64,
        ngram: usize,
        per: usize,
        base: u64,
        divisor: u64,
        shards: usize,
        seed: u64,
        eos: i64,
        ple_dim: usize,
        ple_index: usize,
    }) !PleHash {
        if (args.ngram < 2 or args.ngram > ple_max_n or args.per == 0 or args.shards == 0 or args.shards > ple_max_shards) return error.UnexpectedTensor;
        if (args.base < 2 or args.divisor == 0 or args.divisor > std.math.maxInt(i64)) return error.UnexpectedTensor;
        const heads = (args.ngram - 1) * args.per;
        if (heads > ple_max_heads or args.ple_dim == 0 or args.ple_dim % heads != 0) return error.UnexpectedTensor;
        var h = PleHash{ .n = args.ngram, .per = args.per, .heads = heads, .eos = args.eos, .dh = args.ple_dim / heads, .shards = args.shards };
        var total: i64 = 0;
        for (0..heads) |head| {
            var prime = args.base - 1;
            for (0..args.ple_index * heads + head + 1) |_| {
                prime = std.math.add(u64, prime, 1) catch return error.UnexpectedTensor;
                while (!isPrime(prime)) prime = std.math.add(u64, prime, 1) catch return error.UnexpectedTensor;
            }
            if (prime > std.math.maxInt(i64)) return error.UnexpectedTensor;
            const size: i64 = @intCast(prime);
            h.sizes[head] = size;
            h.offsets[head] = total;
            total = std.math.add(i64, total, size) catch return error.UnexpectedTensor;
        }
        const divisor: i64 = @intCast(args.divisor);
        const shard_n: i64 = @intCast(args.shards);
        const padded = try padToDivisor(total, divisor);
        const base: i64 = @divFloor(padded, shard_n);
        const extra: usize = @intCast(@mod(padded, shard_n));
        var acc: i64 = 0;
        for (0..args.shards) |i| {
            h.starts[i] = acc;
            acc += base + @as(i64, @intFromBool(i < extra));
        }
        h.starts[args.shards] = acc;
        const half: u64 = @max(1, (((1 << 63) - 1) / @max(args.vocab, 1)) / 2);
        const seed = args.seed +% 10007 *% @as(u64, @intCast(args.ple_index));
        for (0..args.ngram) |i| {
            const mixed = splitmix64(seed +% 0x9E3779B97F4A7C15 *% @as(u64, @intCast(i + 1)));
            h.mult[i] = @intCast(2 * (mixed % half) + 1);
        }
        return h;
    }

    pub fn locate(h: PleHash, row: i64) !Location {
        return locateSlice(h.starts[0 .. h.shards + 1], row);
    }
};

pub fn locateSlice(starts: []const i64, row: i64) !Location {
    if (starts.len < 2) return error.UnexpectedTensor;
    const shards = starts.len - 1;
    if (row < 0 or row >= starts[shards]) return error.UnexpectedTensor;
    var lo: usize = 0;
    var hi = shards;
    while (lo + 1 < hi) {
        const mid = (lo + hi) / 2;
        if (starts[mid] <= row) lo = mid else hi = mid;
    }
    return .{ .shard = lo, .local = @intCast(row - starts[lo]) };
}

pub fn lastIdsParts(n: usize, per: usize, heads: usize, eos: i64, sizes: []const i64, offsets: []const i64, mult: []const i64, history: []const i64, token: i64, out: []i64) !void {
    if (history.len != n - 1 or out.len != heads) return error.UnexpectedTensor;
    var seq: [ple_max_n]i64 = undefined;
    for (history, 0..) |v, i| seq[i] = v;
    seq[history.len] = token;
    const width = n;
    var eos_at: [ple_max_n]i64 = undefined;
    for (0..width) |i| eos_at[i] = if (seq[i] == eos) @intCast(i) else -1;
    var acc: [ple_max_n]i64 = undefined;
    acc[0] = eos_at[0];
    for (1..width) |i| acc[i] = @max(acc[i - 1], eos_at[i]);
    var before: [ple_max_n]i64 = undefined;
    before[0] = -1;
    for (1..width) |i| before[i] = acc[i - 1];
    var shifted: [ple_max_n]i64 = undefined;
    const pos: i64 = @intCast(width - 1);
    const in_segment = pos - (before[width - 1] + 1);
    for (0..n) |shift| {
        const source = pos - @as(i64, @intCast(shift));
        const taken = seq[@intCast(@max(source, 0))];
        const keep = in_segment >= @as(i64, @intCast(shift)) and source >= 0;
        shifted[shift] = if (keep) taken else eos;
    }
    var at: usize = 0;
    var ngram: usize = 2;
    while (ngram <= n) : (ngram += 1) {
        var mixed = shifted[0] *% mult[0];
        for (1..ngram) |p| mixed = mixed ^ (shifted[p] *% mult[p]);
        for (0..per) |_| {
            out[at] = @mod(mixed, sizes[at]) + offsets[at];
            at += 1;
        }
    }
}

pub fn pleLastIds(h: PleHash, history: []const i64, token: i64, out: []i64) !void {
    return lastIdsParts(h.n, h.per, h.heads, h.eos, h.sizes[0..h.heads], h.offsets[0..h.heads], h.mult[0..h.n], history, token, out);
}

test "ple_hash: divCeilPos and PleHash.init guard against signed i64 overflow" {
    try std.testing.expectEqual(@as(i64, 1), divCeilPos(6_150_504_432_017_866_748, 6_726_313_308_645_195_776));
    try std.testing.expectEqual(@as(i64, 2), divCeilPos(129, 128));
    try std.testing.expectEqual(@as(i64, 1), divCeilPos(128, 128));
    try std.testing.expectError(error.UnexpectedTensor, PleHash.init(.{
        .vocab = 1000,
        .ngram = 2,
        .per = 1,
        .base = 10,
        .divisor = @as(u64, std.math.maxInt(i64)) + 1,
        .shards = 1,
        .seed = 1,
        .eos = 0,
        .ple_dim = 16,
        .ple_index = 0,
    }));
    try std.testing.expectError(error.UnexpectedTensor, padToDivisor(6_726_313_308_645_195_777, 6_726_313_308_645_195_776));
    try std.testing.expectEqual(@as(i64, 6_726_313_308_645_195_776), try padToDivisor(6_150_504_432_017_866_748, 6_726_313_308_645_195_776));
}
