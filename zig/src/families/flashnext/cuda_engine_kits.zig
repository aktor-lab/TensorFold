//! A FITQ folder's kits, made before its layers load and owned by the engine, with the folder's n-gram table.
const ple = @import("cuda_ple.zig");
const fitq_proj = @import("cuda_fitq_proj.zig");
const fitq_offload = @import("cuda_fitq_offload.zig");
const wt = @import("cuda_prompt_wt.zig");

/// The engine `e`'s kits (one per process: at two ranks each rank's own, the n-gram table mapped by both); true when
pub fn open(e: anytype, world: usize) !bool {
    e.fitq = null;
    e.fitq_offload = false;
    const v = e.store.fitqView() orelse return false;
    e.ngram = try ple.Ngram.initFitqRanks(e.gpa, e.io, e.model_dir, v, world);
    errdefer e.ngram.deinit();
    e.fitq = try fitq_proj.Kit.init(e.gpa, e.driver, e.stream.*);
    errdefer fitq_proj.Kit.deinit(e.fitq.?, e.gpa);
    const qwen = e.store.isQwen4Moe();
    if (qwen) {
        const experts = &e.fitq.?.experts;
        experts.slots = @intCast(@import("cuda_widths.zig").qwen4_moe.slots());
        experts.count = 256;
        experts.width = 512;
        experts.hidden = @import("fitq_roles.zig").qwen4_moe.hidden;
    }
    const offload_cfg = try fitq_offload.readConfig();
    if (offload_cfg.enabled) {
        if (world != 1) return error.FitqOffloadUnsupportedTp;
        const n_layers: u32 = if (qwen) 40 else wt.layers_n;
        e.fitq.?.experts.offload_pool = try fitq_offload.Pool.init(e.gpa, e.driver, e.io, offload_cfg, n_layers, e.fitq.?.experts.count);
        e.fitq_offload = true;
    }
    e.fitq.?.up.pipe.source = .{ .base = v.memory.ptr, .len = v.memory.len, .fd = v.file.handle };
    if (try @import("cuda_load_ahead.zig").digestOn()) try e.fitq.?.up.trackWrites();
    return true;
}

/// The kits freed (each null after).
pub fn free(e: anytype) void {
    if (e.fitq) |k| k.deinit(e.gpa);
    e.fitq = null;
}

/// A fresh scratch `s`: FITQ's planned tables (a drafting engine's MTP head among them; two cards' second prompt
pub fn prepare(e: anytype, s: anytype) !void {
    const halves = if (e.halves) |*h| (if (h != s) h else null) else null;
    if (e.fitq) |k| try @import("cuda_fitq_pass.zig").plan(k, e.gpa, e.driver, e.model(), s, halves, e.mtp_plan);
}
