//! DFlash2's taps on the target's pass: after each tapped layer, every row's mean of the 4 streams into one tap slot.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");

/// The target layers DFlash2 reads (incoai/Qwen3.8-Flash-Next-DFlash2's target_layer_ids), in tap-slot order.
pub const layers = [_]usize{ 5, 15, 25, 35, 45 };

/// Bytes of one row's taps: bf16 [layers][dims].
pub const row_bytes: usize = layers.len * wt.dims * 2;

/// Layer `j`'s tap slot, or null when DFlash2 does not read layer `j`.
pub fn slot(j: usize) ?i32 {
    for (layers, 0..) |l, i| if (l == j) return @intCast(i);
    return null;
}

/// Where a pass's taps go: rows [R][5 * dims] bf16 at `out`, through flashnext_dflash's df_tap.
pub const Taps = struct {
    config: @import("dflash2_config.zig").Config = .{},
    f: cuda.Function,
    out: u64,
    skip: usize = 0,

    /// Optional override for A/B ablation (`TF_DFLASH2_TAP_MODE=mean|mixed`); default taps `mixed`
    /// (`hc_block_input`, mode 2) for causal/Qwen4-MoE drafters and `h` 4-stream mean (mode 0) for Flash-Next.
    pub fn useMixed(config: @import("dflash2_config.zig").Config) bool {
        if (std.c.getenv("TF_DFLASH2_TAP_MODE")) |raw| {
            const v = std.mem.span(raw);
            if (std.mem.eql(u8, v, "mixed")) return true;
            if (std.mem.eql(u8, v, "mean")) return false;
        }
        return config.causal;
    }

    /// After layer `j` is written back and layer `j + 1`'s HC readout has produced `mixed`:
    /// taps rows [skip..n) of `mixed` ([rows][D], mode 2) for Qwen4-MoE `hc_block_input` drafters,
    /// or `h` ([rows][4*D], mode 0) 4-stream mean for Flash-Next drafters.
    pub fn at(t: Taps, s: cuda.Stream, j: usize, h: u64, mixed: u64, n: usize) !void {
        const k: i32 = for (t.config.target_layer_ids, 0..) |layer, i| {
            if (layer == j) break @intCast(i);
        } else return;
        if (n <= t.skip) return;
        const rows = n - t.skip;
        const use_mixed = useMixed(t.config);
        var a: cuda.Args = .{};
        if (use_mixed) {
            a.add(mixed + t.skip * t.config.hidden * 2);
            a.add(t.out);
            a.add(k);
            a.add(@as(i32, 2)); // HC-readout mixed block input (stride D, df_tap's mode 2)
        } else {
            a.add(h + t.skip * wt.streams * t.config.hidden * 2);
            a.add(t.out);
            a.add(k);
            a.add(@as(i32, 0)); // the mean of the 4 streams (df_tap's mode 0)
        }
        try cuda.launch.launch(t.f, .{ .grid = .{ .x = @intCast(rows), .y = (t.config.hidden + 1023) / 1024 }, .block = .{ .x = 256 } }, s, &a);
    }
};

test "the taps are the drafter's five layers inside the trunk, and a row holds five hidden rows" {
    try std.testing.expectEqual(@as(?i32, 0), slot(5));
    try std.testing.expectEqual(@as(?i32, 4), slot(45));
    try std.testing.expectEqual(@as(?i32, null), slot(6));
    try std.testing.expect(layers[layers.len - 1] < wt.layers_n);
    try std.testing.expectEqual(@as(usize, 5 * 2560 * 2), row_bytes);
}

test "dflash_taps selects s.mixed (mode 2) for Qwen4-MoE causal drafter and s.h (mode 0) for Flash-Next" {
    const cfg = @import("dflash2_config.zig");
    const Mock = struct {
        var calls: usize = 0;
        var last_src: u64 = 0;
        var last_out: u64 = 0;
        var last_slot: i32 = -1;
        var last_mode: i32 = -1;
        fn launch(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            calls += 1;
            last_src = std.mem.bytesToValue(u64, @as([*]const u8, @ptrCast(args.?[0].?))[0..8]);
            last_out = std.mem.bytesToValue(u64, @as([*]const u8, @ptrCast(args.?[1].?))[0..8]);
            last_slot = std.mem.bytesToValue(i32, @as([*]const u8, @ptrCast(args.?[2].?))[0..4]);
            last_mode = std.mem.bytesToValue(i32, @as([*]const u8, @ptrCast(args.?[3].?))[0..4]);
            return 0;
        }
    };
    var drv: cuda.Driver = .{ .lib = undefined, .api = undefined };
    drv.api.cuLaunchKernel = Mock.launch;
    const st: cuda.Stream = .{ .d = &drv, .handle = null };
    const f: cuda.Function = .{ .d = &drv, .handle = @ptrFromInt(1) };

    const q4_taps: Taps = .{ .config = cfg.qwen4_moe, .f = f, .out = 0x50000, .skip = 1 };
    Mock.calls = 0;
    try q4_taps.at(st, 18, 0x10000, 0x20000, 4); // not a target tap layer
    try std.testing.expectEqual(@as(usize, 0), Mock.calls);
    try q4_taps.at(st, 19, 0x10000, 0x20000, 4); // target_layer_ids[0] = 19 (layer 20 HC readout)
    try std.testing.expectEqual(@as(usize, 1), Mock.calls);
    try std.testing.expectEqual(@as(u64, 0x20000 + 1 * 2048 * 2), Mock.last_src);
    try std.testing.expectEqual(@as(u64, 0x50000), Mock.last_out);
    try std.testing.expectEqual(@as(i32, 0), Mock.last_slot);
    try std.testing.expectEqual(@as(i32, 2), Mock.last_mode);
    try q4_taps.at(st, 35, 0x10000, 0x20000, 4); // target_layer_ids[4] = 35 (layer 36 HC readout)
    try std.testing.expectEqual(@as(usize, 2), Mock.calls);
    try std.testing.expectEqual(@as(i32, 4), Mock.last_slot);
    try std.testing.expectEqual(@as(i32, 2), Mock.last_mode);

    const fn_taps: Taps = .{ .config = .{}, .f = f, .out = 0x60000, .skip = 1 };
    Mock.calls = 0;
    try fn_taps.at(st, 5, 0x10000, 0x20000, 4);
    try std.testing.expectEqual(@as(usize, 1), Mock.calls);
    try std.testing.expectEqual(@as(u64, 0x10000 + 1 * 4 * 2560 * 2), Mock.last_src);
    try std.testing.expectEqual(@as(i32, 0), Mock.last_slot);
    try std.testing.expectEqual(@as(i32, 0), Mock.last_mode);
}
