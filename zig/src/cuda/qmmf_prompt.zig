//! BF16 prompt tiles (128x128) for qmmf.Lane on sm_12x devices.
const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Function = @import("module.zig").Function;
const q = @import("qmmf.zig");

/// BF16 prompt tile: 128x128, eight warps, three 32 KiB stages and one barrier per stage.
pub const prompt_shared: u32 = 3 * (128 + 128) * q.group * 2 + 128;
pub const prompt_rows: usize = 512;
pub const prompt_k32_shared: u32 = 3 * (128 + 128) * 32 * 2;

pub fn promptK32Symbol(comptime out: q.Out) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN7tf_qmmf22qmmf_prompt_k32_kernelILb{d}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .{@intFromBool(out == .f32)});
}

/// The prompt tile's blocks: its K slices meet inside a block, so one block per 128 x 128 output tile.
pub fn promptBlocks(m: usize, n: usize) usize {
    return (m + 127) / 128 * ((n + 127) / 128);
}

pub fn promptSymbol(comptime out: q.Out, comptime fused: bool) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN7tf_qmmf11qmmf_kernelILi4ELi128ELi128ELi2ELi4ELi3ELb{d}ELb0ELb{d}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .{ @intFromBool(out == .f32), @intFromBool(fused) });
}

/// Only large BF16 grids use the prompt tile; the packed allocation contains complete 128-column tiles.
pub fn promptEligible(m: usize, w: q.Weight) bool {
    return m >= prompt_rows and w.mode == .bf16 and w.n >= 128 and
        (w.k >= 512 or (w.n == 10240 and w.k == 320) or (w.n == 8192 and w.k == 256)) and w.npad % 128 == 0;
}

/// The BF16 prompt tile on the current device if it is sm_12x; only families that timed their shapes call this.
pub fn loadPrompt(l: *q.Lane, d: *const Driver) !void {
    const cap = try d.currentCapability();
    if (cap / 10 != 12) return;
    var prompt: [2][2]Function = undefined;
    inline for (.{ q.Out.bf16, q.Out.f32 }, 0..) |out, oi| inline for (.{ false, true }, 0..) |fused, fi| {
        const f = try l.mod.function(promptSymbol(out, fused));
        try f.allowDynamicShared(prompt_shared);
        prompt[oi][fi] = f;
    };
    var k32: [2]Function = undefined;
    inline for (.{ q.Out.bf16, q.Out.f32 }, 0..) |out, oi| {
        const f = try l.mod.function(promptK32Symbol(out));
        try f.allowDynamicShared(prompt_k32_shared);
        k32[oi] = f;
    }
    var dev: abi.Device = 0;
    try d.check(d.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
    var sms: c_int = 0;
    try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, dev), "cuDeviceGetAttribute");
    l.prompt = prompt;
    l.prompt_k32 = k32;
    l.prompt_sms = @intCast(@max(sms, 1));
    if (cap == 120) {
        var f0sp: [2]Function = undefined;
        const f0sp_names = [2][:0]const u8{
            "tf_qmmf_sm120_prompt_128x128_s3_bulk_0sp_bf16",
            "tf_qmmf_sm120_prompt_128x128_s3_bulk_0sp_f32",
        };
        inline for (f0sp_names, 0..) |name, oi| {
            const f = try l.mod.function(name);
            try f.allowDynamicShared(prompt_shared);
            f0sp[oi] = f;
        }
        l.prompt_fused_0sp = f0sp;
        l.prompt_narrow8_wk8 = try l.mod.function("tf_qmmf_sm120_narrow8_bm16_wk8_s2_f32");
        l.prompt_narrow8_wk4 = try l.mod.function("tf_qmmf_sm120_narrow8_bm16_wk4_s3_f32");
        const sh_k32 = try l.mod.function("tf_qmmf_sm120_shared_128x128_k32_s3");
        try sh_k32.allowDynamicShared(prompt_k32_shared);
        l.shared_down_k32 = sh_k32;
    }
}
