//! FITQ 1.0 decode helpers: half-tile pipelined plain8 (_hp_1) and multi-sign rot_512_8.
const std = @import("std");
const Driver = @import("driver.zig").Driver;
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;
const launch = @import("launch.zig");
const host = @import("fitq_plan.zig");
const rules = @import("fitq_moe_rules.zig");
pub const rf = @import("fitq_rf.zig");

const dec_threads = 32 * host.decode_warps;

fn decShared(ntx: u32) u32 {
    return host.decode_warps * 8 * @as(u32, @min(ntx, 4)) * 128 * 4 + 16;
}

pub const Kernels = struct {
    plain8_hp_fns: [2]Function,
    plain8_hp_grid: [2]u32,
    rot_multi_512_fn: Function,
    pdl: bool,
    rfk: rf.Kernels,

    pub fn load(d: *const Driver, dec_mod: Module, pre_mod: Module, rot_mod: Module, sms: u32, smem_optin: u32, pdl: bool) !Kernels {
        var p: Kernels = undefined;
        p.pdl = pdl;
        inline for (.{ "", "_sums" }, 0..) |suffix, v| {
            const f = try dec_mod.function("tf_fitq_dec_plain8_hp_1" ++ suffix);
            p.plain8_hp_fns[v] = f;
            p.plain8_hp_grid[v] = sms * @max(try f.occupancy(dec_threads, decShared(1)), 1);
        }
        p.rot_multi_512_fn = try rot_mod.function("tf_fitq_rot_multi_512_8");
        p.rfk = try rf.Kernels.load(d, dec_mod, pre_mod, sms, smem_optin, pdl);
        return p;
    }

    pub fn unload(p: *Kernels) void {
        p.rfk.unload();
    }

    pub fn produceMulti512(p: *const Kernels, s: Stream, m: host.RotMulti256, rows: u32) !void {
        if (rows == 0 or m.n <= 0 or m.n > 4) return;
        const d: u32 = @intCast(m.d);
        if (d % 512 != 0 or m.ldi < m.d or m.ldq < @as(i32, @intCast(host.rowPitch(d)))) return error.FitqShape;
        var a: launch.Args = .{};
        a.add(m);
        const cfg: launch.Config = .{
            .grid = .{ .x = rows, .y = @intCast(m.n), .z = 1 },
            .block = .{ .x = host.rotThreads(d, 8) },
            .shared = host.rotShared(d, 512, 8),
            .pdl = p.pdl,
        };
        try launch.launch(p.rot_multi_512_fn, cfg, s, &a);
    }

    pub fn launchPlain8Hp(p: *const Kernels, s: Stream, v: usize, total_units: u32, a: *launch.Args) !void {
        const grid = @min(p.plain8_hp_grid[v], @max(total_units, 1));
        try launch.launch(p.plain8_hp_fns[v], .{ .grid = .{ .x = grid, .y = 1, .z = 1 }, .block = .{ .x = dec_threads }, .shared = decShared(1), .pdl = p.pdl }, s, a);
    }
};

pub fn on() bool {
    return rules.p5On();
}
