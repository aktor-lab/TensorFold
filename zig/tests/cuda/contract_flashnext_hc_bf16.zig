//! Qwen4 zero-spin BF16 hyper-connection decode kernels under the contract, with planted controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const flash = @import("flashnext");
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const dims: usize = 2048;
const streams: usize = 4;
const wide: usize = dims * streams;
const low: usize = 256;
const n_down: usize = low + streams;
const nc: usize = dims / 256;
const slots: usize = 9;
const eps: f32 = 1e-6;
const most: usize = 16;
const dn8_smem: u32 = 4 * (16 * 128 + 8 * 128);
const dn16_smem: u32 = 4 * (16 * 128 + 16 * 128);
const up32_smem: u32 = 4 * (16 * 128 + 32 * 128);

pub const Kind = enum { wbn, dn8_act, dn8, dn16, up32_mix, up32 };
pub const Entry = struct { name: []const u8, kind: Kind, control: bool = false };

pub const entries = [_]Entry{
    .{ .name = "cuda flashnext fn_hc_bf16_wbn_q4 (Qwen4 writeback and RMSNorm)", .kind = .wbn },
    .{ .name = "cuda flashnext fn_hc_bf16_dn8_act_q4 (Qwen4 BF16 down and reduce_act, rows 1..2)", .kind = .dn8_act },
    .{ .name = "cuda flashnext fn_hc_bf16_dn8_q4 (Qwen4 BF16 down partials, rows 3..8)", .kind = .dn8 },
    .{ .name = "cuda flashnext fn_hc_bf16_dn16_q4 (Qwen4 BF16 down partials, rows 9..16)", .kind = .dn16 },
    .{ .name = "cuda flashnext fn_hc_bf16_up32_mix_q4 (Qwen4 BF16 up and dense_mix, rows 1..4)", .kind = .up32_mix },
    .{ .name = "cuda flashnext fn_hc_bf16_up32_q4 (Qwen4 BF16 up, rows 5..8)", .kind = .up32 },
    .{ .name = "control: fn_hc_bf16_wbn_q4 perturbing its RMSNorm square sum", .kind = .wbn, .control = true },
    .{ .name = "control: fn_hc_bf16_dn8_act_q4 biasing its first column accumulator", .kind = .dn8_act, .control = true },
    .{ .name = "control: fn_hc_bf16_dn8_q4 biasing its first column accumulator", .kind = .dn8, .control = true },
    .{ .name = "control: fn_hc_bf16_dn16_q4 biasing its first column accumulator", .kind = .dn16, .control = true },
    .{ .name = "control: fn_hc_bf16_up32_mix_q4 biasing its first column accumulator", .kind = .up32_mix, .control = true },
    .{ .name = "control: fn_hc_bf16_up32_q4 biasing its first column accumulator", .kind = .up32, .control = true },
};

const shapes_wbn = [_]c.Shape{ .{ .rows = 1, .n = dims, .k = 4 }, .{ .rows = 2, .n = dims, .k = 1 }, .{ .rows = 7, .n = dims, .k = 2 }, .{ .rows = 8, .n = dims, .k = 3 }, .{ .rows = 16, .n = dims, .k = 4 } };
const shapes_dn8_act = [_]c.Shape{ .{ .rows = 1, .n = dims, .k = 1 }, .{ .rows = 2, .n = dims, .k = 1 }, .{ .rows = 2, .n = dims, .k = 2 } };
const shapes_dn8 = [_]c.Shape{ .{ .rows = 3, .n = dims, .k = 1 }, .{ .rows = 7, .n = dims, .k = 2 }, .{ .rows = 8, .n = dims, .k = 1 } };
const shapes_dn16 = [_]c.Shape{ .{ .rows = 9, .n = dims, .k = 1 }, .{ .rows = 12, .n = dims, .k = 2 }, .{ .rows = 16, .n = dims, .k = 1 } };
const shapes_up_mix = [_]c.Shape{ .{ .rows = 1, .n = dims, .k = 1 }, .{ .rows = 2, .n = dims, .k = 1 }, .{ .rows = 4, .n = dims, .k = 1 } };
const shapes_up = [_]c.Shape{ .{ .rows = 5, .n = dims, .k = 1 }, .{ .rows = 7, .n = dims, .k = 1 }, .{ .rows = 8, .n = dims, .k = 1 } };

fn noSums(_: c.Shape) usize {
    return 0;
}

pub fn spec(e: Entry) c.Spec {
    return .{
        .name = e.name,
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .nan = .{ .stated = "every output byte equal to the replaced launches, planted non-finite rows included" },
        .replaces = switch (e.kind) {
            .wbn => "fn_hc_writeback_moe, then fn_hc_normalize",
            .dn8_act, .dn8, .dn16 => "qmmf BF16 fp32 slices, then fn_hc_reduce_act",
            .up32_mix => "qmmf BF16 up, then fn_hc_dense_mix",
            .up32 => "qmmf BF16 up",
        },
        .served = switch (e.kind) {
            .wbn => &shapes_wbn,
            .dn8_act => &shapes_dn8_act,
            .dn8 => &shapes_dn8,
            .dn16 => &shapes_dn16,
            .up32_mix => &shapes_up_mix,
            .up32 => &shapes_up,
        },
    };
}

pub const Item = struct {
    rig: rig_.Rig,
    entry: Entry,
    glue: *const flash.Glue,
    lane: *const cuda.qmmf.Lane,
    ctl: ?cuda.Function = null,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    w: cuda.qmmf.Weight = undefined,
    h: u64 = 0,
    br_in: u64 = 0,
    inj_in: u64 = 0,
    y_in: u64 = 0,
    wts_in: u64 = 0,
    scale: u64 = 0,
    norm_in: u64 = 0,
    act_in: u64 = 0,
    part: u64 = 0,
    part2: u64 = 0,
    cnt: u64 = 0,
    lens: [3]usize = @splat(0),
    outs: [3]u64 = @splat(0),
    nout: usize = 0,
    base: u64 = 0,
    seen: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *Item) void {
        self.seen.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    const vt = g.hooks(Item);

    pub fn kernel(self: *Item) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = if (self.entry.control) .shapes else null };
    }

    fn addOut(self: *Item, len: usize) !void {
        self.outs[self.nout] = try self.rig.output(len);
        self.lens[self.nout] = len;
        self.nout += 1;
    }

    pub fn prepare(self: *Item, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        self.nout = 0;
        self.cnt = 0;
        self.br_in = 0;
        self.shape = shape;
        const m = shape.rows;
        if (m == 0 or m > most or shape.n != dims) return false;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x68637134);
        const r = prng.random();
        switch (self.entry.kind) {
            .wbn => {
                const wb_mode = shape.k;
                if (wb_mode < 1 or wb_mode > 4) return false;
                const h = try a.alloc(u16, m * wide);
                defer a.free(h);
                for (h) |*x| x.* = c.toBf16(r.float(f32) * 2 - 1);
                if (fill == .nonfinite) for (0..m) |row| {
                    h[row * wide + (row % streams) * dims + 3] = switch (row % 4) {
                        0 => 0x7fc1,
                        1 => 0x7f80,
                        2 => 0xff80,
                        else => 0x8000,
                    };
                };
                const inj = try a.alloc(u16, m * streams);
                defer a.free(inj);
                for (inj) |*x| x.* = c.toBf16(r.float(f32) * 2 - 1);
                const y = try a.alloc(f32, m * slots * dims);
                defer a.free(y);
                for (y) |*x| x.* = r.float(f32) * 2 - 1;
                const wts = try a.alloc(f32, m * slots);
                defer a.free(wts);
                for (wts) |*x| x.* = r.float(f32) * 0.2;
                const scale = try a.alloc(f32, wide);
                defer a.free(scale);
                for (scale) |*x| x.* = 0.5 + r.float(f32);
                self.h = try self.rig.input(std.mem.sliceAsBytes(h));
                if (wb_mode == 1) {
                    const br = try a.alloc(u16, m * dims);
                    defer a.free(br);
                    for (br) |*x| x.* = c.toBf16(r.float(f32) * 2 - 1);
                    self.br_in = try self.rig.input(std.mem.sliceAsBytes(br));
                } else if (wb_mode == 2) {
                    const br = try a.alloc(f32, 2 * m * dims);
                    defer a.free(br);
                    for (br) |*x| x.* = r.float(f32) * 2 - 1;
                    self.br_in = try self.rig.input(std.mem.sliceAsBytes(br));
                }
                self.inj_in = try self.rig.input(std.mem.sliceAsBytes(inj));
                self.y_in = try self.rig.input(std.mem.sliceAsBytes(y));
                self.wts_in = try self.rig.input(std.mem.sliceAsBytes(wts));
                self.scale = try self.rig.input(std.mem.sliceAsBytes(scale));
                if (wb_mode != 3) try self.addOut(m * wide * 2);
                try self.addOut(m * nc * streams * 4);
                try self.addOut(m * wide * 2);
            },
            .dn8_act, .dn8, .dn16 => {
                if (shape.k != 1 and shape.k != 2) return false;
                const has_inj: usize = if (shape.k == 1) 1 else 0;
                const ndn: usize = if (has_inj != 0) n_down else low;
                const norm = try a.alloc(u16, m * wide);
                defer a.free(norm);
                for (norm) |*x| x.* = c.toBf16(r.float(f32) * 4 - 2);
                if (fill == .nonfinite) for (0..m) |row| {
                    norm[row * wide + 5] = switch (row % 4) {
                        0 => 0x7fc1,
                        1 => 0x7f80,
                        2 => 0xff80,
                        else => 0x8000,
                    };
                };
                const wt = try a.alloc(u16, ndn * wide);
                defer a.free(wt);
                for (wt) |*x| x.* = c.toBf16((r.float(f32) * 2 - 1) * 0.04);
                const packed_w = try a.alloc(u16, cuda.nvfp4.padded(ndn) * wide);
                defer a.free(packed_w);
                cuda.qmmf.packBf16(packed_w, wt, ndn, wide);
                self.norm_in = try self.rig.input(std.mem.sliceAsBytes(norm));
                self.w = cuda.modelopt.bf16Weight(try self.rig.input(std.mem.sliceAsBytes(packed_w)), ndn, wide);
                self.part = try self.rig.scratch(8 * m * ndn * 4);
                self.part2 = try self.rig.scratch(8 * m * ndn * 4);
                self.cnt = try self.rig.scratch(flash.Glue.bf16_cnt_bytes);
                try self.zeroCnt();
                try self.addOut(m * low * 2);
                try self.addOut(m * (low / 32) * 4);
                if (has_inj != 0) try self.addOut(m * streams * 2);
            },
            .up32_mix, .up32 => {
                const act = try a.alloc(u16, m * low);
                defer a.free(act);
                for (act) |*x| x.* = c.toBf16(r.float(f32) * 2 - 1);
                if (fill == .nonfinite) for (0..m) |row| {
                    act[row * low + 3] = switch (row % 4) {
                        0 => 0x7fc1,
                        1 => 0x7f80,
                        2 => 0xff80,
                        else => 0x8000,
                    };
                };
                const norm = try a.alloc(u16, m * wide);
                defer a.free(norm);
                for (norm) |*x| x.* = c.toBf16(r.float(f32) * 2 - 1);
                const wt = try a.alloc(u16, wide * low);
                defer a.free(wt);
                for (wt) |*x| x.* = c.toBf16((r.float(f32) * 2 - 1) * 0.4);
                const packed_w = try a.alloc(u16, cuda.nvfp4.padded(wide) * low);
                defer a.free(packed_w);
                cuda.qmmf.packBf16(packed_w, wt, wide, low);
                self.act_in = try self.rig.input(std.mem.sliceAsBytes(act));
                self.norm_in = try self.rig.input(std.mem.sliceAsBytes(norm));
                self.w = cuda.modelopt.bf16Weight(try self.rig.input(std.mem.sliceAsBytes(packed_w)), wide, low);
                self.cnt = try self.rig.scratch(flash.Glue.bf16_cnt_bytes);
                try self.zeroCnt();
                try self.addOut(m * wide * 2);
                if (self.entry.kind == .up32_mix) {
                    try self.addOut(m * dims * 2);
                    try self.addOut(m * (dims / 32) * 4);
                }
            },
        }
        var total: usize = 0;
        for (self.lens[0..self.nout]) |l| total += l;
        self.base = try self.rig.scratch(total);
        return true;
    }

    fn zeroCnt(self: *Item) !void {
        if (self.cnt == 0) return;
        const z: [flash.Glue.bf16_cnt_bytes]u8 = @splat(0);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.cnt, .len = z.len }).upload(0, &z);
    }

    fn ours(self: *Item, o: []const u64) !void {
        const m = self.shape.rows;
        const s = self.rig.s;
        switch (self.entry.kind) {
            .wbn => {
                const wb_mode = self.shape.k;
                const world: usize = if (wb_mode == 2) 2 else 1;
                const hout: u64 = if (wb_mode == 3) 0 else o[0];
                const pss: u64 = if (wb_mode == 3) o[0] else o[1];
                const norm: u64 = if (wb_mode == 3) o[1] else o[2];
                if (self.ctl) |f| {
                    var a: cuda.Args = .{};
                    flash.Glue.ptrs(&a, &.{ self.h, hout, pss, self.br_in, self.inj_in, self.y_in, self.wts_in, self.scale, norm });
                    a.add(@as(i64, @intCast(m * dims)));
                    a.add(eps);
                    flash.Glue.ints(&a, &.{ wb_mode, slots - 1, slots, world });
                    return flash.Glue.go(f, s, .{ m, 4, 1 }, 256, 0, &a);
                }
                return self.glue.hcBf16Wbn(s, self.h, hout, pss, self.br_in, self.inj_in, self.y_in, self.wts_in, self.scale, norm, m * dims, eps, m, wb_mode, slots - 1, slots, world, dims);
            },
            .dn8_act => {
                const has_inj: usize = if (self.shape.k == 1) 1 else 0;
                const inj: u64 = if (has_inj != 0) o[2] else 0;
                if (self.ctl) |f| {
                    var a: cuda.Args = .{};
                    flash.Glue.ptrs(&a, &.{ self.norm_in, self.w.codes, o[0], o[1], inj, self.part, self.cnt });
                    flash.Glue.ints(&a, &.{ m, has_inj });
                    return flash.Glue.go(f, s, .{ (low / 8) + has_inj, 8, 1 }, 32, dn8_smem, &a);
                }
                return self.glue.hcBf16Dn8Act(s, self.norm_in, self.w.codes, o[0], o[1], inj, self.part, self.cnt, m, has_inj, low);
            },
            .dn8 => {
                const has_inj: usize = if (self.shape.k == 1) 1 else 0;
                const ndn: usize = if (has_inj != 0) n_down else low;
                const inj: u64 = if (has_inj != 0) o[2] else o[0];
                if (self.ctl) |f| {
                    var a: cuda.Args = .{};
                    flash.Glue.ptrs(&a, &.{ self.norm_in, self.w.codes, self.part });
                    flash.Glue.ints(&a, &.{ m, has_inj });
                    try flash.Glue.go(f, s, .{ (low / 8) + has_inj, 8, 1 }, 32, dn8_smem, &a);
                } else {
                    try self.glue.hcBf16Dn8(s, self.norm_in, self.w.codes, self.part, m, has_inj, low);
                }
                return self.glue.hcReduceAct(s, self.part, o[0], o[1], inj, 8, m, streams, low, ndn, has_inj);
            },
            .dn16 => {
                const has_inj: usize = if (self.shape.k == 1) 1 else 0;
                const ndn: usize = if (has_inj != 0) n_down else low;
                const inj: u64 = if (has_inj != 0) o[2] else o[0];
                if (self.ctl) |f| {
                    var a: cuda.Args = .{};
                    flash.Glue.ptrs(&a, &.{ self.norm_in, self.w.codes, self.part });
                    flash.Glue.ints(&a, &.{ m, has_inj });
                    try flash.Glue.go(f, s, .{ (low / 16) + has_inj, 8, 1 }, 64, dn16_smem, &a);
                } else {
                    try self.glue.hcBf16Dn16(s, self.norm_in, self.w.codes, self.part, m, has_inj, low);
                }
                return self.glue.hcReduceAct(s, self.part, o[0], o[1], inj, 8, m, streams, low, ndn, has_inj);
            },
            .up32_mix => {
                if (self.ctl) |f| {
                    var a: cuda.Args = .{};
                    flash.Glue.ptrs(&a, &.{ self.act_in, self.w.codes, self.norm_in, o[0], o[1], o[2], self.cnt });
                    flash.Glue.ints(&a, &.{m});
                    return flash.Glue.go(f, s, .{ wide / 32, 1, 1 }, 128, up32_smem, &a);
                }
                return self.glue.hcBf16Up32Mix(s, self.act_in, self.w.codes, self.norm_in, o[0], o[1], o[2], self.cnt, m, dims);
            },
            .up32 => {
                if (self.ctl) |f| {
                    var a: cuda.Args = .{};
                    flash.Glue.ptrs(&a, &.{ self.act_in, self.w.codes, o[0] });
                    flash.Glue.ints(&a, &.{m});
                    return flash.Glue.go(f, s, .{ wide / 32, 1, 1 }, 128, up32_smem, &a);
                }
                return self.glue.hcBf16Up32(s, self.act_in, self.w.codes, o[0], m, dims);
            },
        }
    }

    fn theirs(self: *Item, o: []const u64) !void {
        const m = self.shape.rows;
        const s = self.rig.s;
        switch (self.entry.kind) {
            .wbn => {
                const wb_mode = self.shape.k;
                const world: usize = if (wb_mode == 2) 2 else 1;
                const ref_mode: usize = switch (wb_mode) {
                    1 => 5,
                    2 => 4,
                    3 => 0,
                    else => 2,
                };
                const hout: u64 = if (wb_mode == 3) 0 else o[0];
                const pss: u64 = if (wb_mode == 3) o[0] else o[1];
                const norm: u64 = if (wb_mode == 3) o[1] else o[2];
                try self.glue.hcWriteback(s, self.h, hout, pss, self.br_in, self.inj_in, self.y_in, self.wts_in, m * dims, m, dims, streams, ref_mode, slots - 1, slots, world);
                try self.glue.hcNormalize(s, if (wb_mode == 3) self.h else hout, pss, self.scale, norm, eps, m, dims, streams);
            },
            .dn8_act, .dn8, .dn16 => {
                const has_inj: usize = if (self.shape.k == 1) 1 else 0;
                const ndn: usize = if (has_inj != 0) n_down else low;
                const inj: u64 = if (has_inj != 0) o[2] else o[0];
                const sk = try self.lane.matmulSlices(s, self.norm_in, wide, m, self.w, self.part, self.part2);
                try self.glue.hcReduceAct(s, if (sk > 1) self.part2 else self.part, o[0], o[1], inj, sk, m, streams, low, ndn, has_inj);
            },
            .up32_mix => {
                try self.lane.matmul(s, self.act_in, low, m, self.w, o[0], 0);
                try self.glue.hcDenseMix(s, o[0], self.norm_in, o[1], o[2], m, dims, streams);
            },
            .up32 => try self.lane.matmul(s, self.act_in, low, m, self.w, o[0], 0),
        }
    }

    pub fn run(self: *Item) !void {
        try self.ours(self.outs[0..self.nout]);
        try self.rig.s.synchronize();
    }

    fn baseline(self: *Item) ![]const u8 {
        var at = self.base;
        var o: [3]u64 = undefined;
        var total: usize = 0;
        for (self.lens[0..self.nout], 0..) |l, i| {
            o[i] = at;
            at += l;
            total += l;
        }
        const ff = try self.rig.gpu.gpa.alloc(u8, total);
        defer self.rig.gpu.gpa.free(ff);
        @memset(ff, 0xff);
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.base, .len = total }).upload(0, ff);
        try self.theirs(o[0..self.nout]);
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base, total);
    }

    pub fn replaced(self: *Item) ![]const u8 {
        return self.baseline();
    }

    pub fn check(self: *Item, gate: g.Gate) !?[]const u8 {
        _ = gate;
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const want = try self.baseline();
        if (std.mem.eql(u8, self.seen.items, want)) return null;
        return try std.fmt.bufPrint(&self.msg, "bytes differ from the replaced launches' from byte {d}", .{std.mem.indexOfDiff(u8, self.seen.items, want).?});
    }

    pub fn count(self: *Item) usize {
        var total: usize = 0;
        for (self.lens[0..self.nout]) |l| total += l;
        return total;
    }

    pub fn reference(_: *Item, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};

pub const Set = struct {
    gpa: std.mem.Allocator,
    glue: flash.Glue,
    lane: cuda.qmmf.Lane,
    ctl: cuda.Module,
    items: [entries.len]Item = undefined,

    const controls = struct {
        pub const bytes align(16) = @embedFile("fatbin_contract_controls").*;
    };

    pub fn init(gpu: tc.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        var glue = try flash.Glue.load(gpu.d);
        errdefer glue.deinit();
        var lane = try cuda.qmmf.Lane.load(gpu.d, (try gpu.ctx.capability()) / 10);
        errdefer lane.unload();
        var ctl = try cuda.Module.load(gpu.d, &controls.bytes);
        errdefer ctl.unload();
        set.* = .{ .gpa = gpu.gpa, .glue = glue, .lane = lane, .ctl = ctl };
        const f_wbn = try set.ctl.function("tf_ctl_hc_bf16_wbn_q4");
        const f_dn8_act = try set.ctl.function("tf_ctl_hc_bf16_dn8_act_q4");
        const f_dn8 = try set.ctl.function("tf_ctl_hc_bf16_dn8_q4");
        const f_dn16 = try set.ctl.function("tf_ctl_hc_bf16_dn16_q4");
        const f_up_mix = try set.ctl.function("tf_ctl_hc_bf16_up32_mix_q4");
        const f_up = try set.ctl.function("tf_ctl_hc_bf16_up32_q4");
        for ([_]cuda.Function{ f_dn8_act, f_dn8, f_dn16, f_up_mix, f_up }) |f| {
            try f.setAttribute(.preferred_shared_memory_carveout, 100);
        }
        for (&set.items, entries) |*x, e| x.* = .{
            .rig = .{ .gpu = gpu, .s = s },
            .entry = e,
            .glue = &set.glue,
            .lane = &set.lane,
            .ctl = if (!e.control) null else switch (e.kind) {
                .wbn => f_wbn,
                .dn8_act => f_dn8_act,
                .dn8 => f_dn8,
                .dn16 => f_dn16,
                .up32_mix => f_up_mix,
                .up32 => f_up,
            },
        };
        for (&set.items) |*x| try list.append(a, x.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.items) |*x| x.deinit();
        set.ctl.unload();
        set.lane.unload();
        set.glue.deinit();
        set.gpa.destroy(set);
    }
};
