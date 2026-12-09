//! DFlash2's checkpoint onto the device: the config checked, linears tiled bf16 for glm_mm (model.safetensors) or each
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const mm = @import("dflash_mm.zig");
const fm = @import("cuda_fitq_matrix.zig");
const fp = @import("cuda_fitq_proj.zig");
const wt = @import("cuda_prompt_wt.zig");
const taps_mod = @import("dflash_taps.zig");
const configs = @import("dflash2_config.zig");
const df = @import("dflash.zig");
const D = df.D;
const Drafter = df.Drafter;

const Ent = struct { off: u64, n: u64 };

/// Where the drafter's tensors are read: model.safetensors (every tensor bf16) or model.fitq.
const Src = union(enum) {
    st: struct { file: std.Io.File, ents: *const std.StringHashMap(Ent) },
    fitq: *const core.fitq.File,
};

/// A model.fitq drafter's records as fm.upload reads them; a missing one is named, a skipped one (SPEC §4.3) refused.
const Records = struct {
    f: *const core.fitq.File,

    pub fn record(s: Records, name: []const u8) !core.fitq.Record {
        const r = try s.f.index.lookup(name, null) orelse {
            std.log.err("dflash2: no {s} in the drafter's FITQ file", .{name});
            return error.DrafterTensorMissing;
        };
        return r.*;
    }
};

const Loader = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    src: Src,
    buf: std.ArrayList(u8) = .empty,
    w: *cuda.DeviceBuffer,
    tmp: ?*cuda.DeviceBuffer, // bf16 only: a linear as stored, before tiling
    mk: *const mm.Kernels,
    stream: cuda.Stream,
    kit: ?*fp.Kit, // FITQ only: the uploads its matrices go to
    at: u64 = 0,
    plain8: usize = 0,
    packed_n: usize = 0,
    code_name: []const u8 = "plain8",

    fn take(l: *Loader, n: u64) !u64 {
        if (l.at + n > l.w.len) return error.DrafterLayout; // the size estimate is short: never write past it
        const p = l.at;
        l.at += std.mem.alignForward(u64, n, 256);
        return l.w.ptr + p;
    }

    /// `name`'s `want` bytes, bf16 as stored (in a FITQ file: an exact bf16 record).
    fn read(l: *Loader, name: []const u8, want: u64) ![]const u8 {
        switch (l.src) {
            .st => |s| {
                const e = s.ents.get(name) orelse {
                    std.log.err("dflash2: no {s} in the drafter's checkpoint", .{name});
                    return error.DrafterTensorMissing;
                };
                if (e.n != want) {
                    std.log.err("dflash2: {s} holds {d} bytes, not {d}", .{ name, e.n, want });
                    return error.DrafterTensorShape;
                }
                try l.buf.resize(l.gpa, e.n);
                if (try s.file.readPositionalAll(l.io, l.buf.items, e.off) != e.n) return error.BadDrafterHeader;
                return l.buf.items;
            },
            .fitq => |f| {
                const r = try (Records{ .f = f }).record(name);
                const t = r.tensor() orelse {
                    std.log.err("dflash2: {s} is {t} in the drafter's FITQ file, not exact bf16", .{ name, r.kind });
                    return error.DrafterNotBf16;
                };
                if (t.dtype != .bf16) {
                    std.log.err("dflash2: {s} is exact {t} in the drafter's FITQ file, not bf16", .{ name, t.dtype });
                    return error.DrafterNotBf16;
                }
                if (t.bytes.len != want) {
                    std.log.err("dflash2: {s} holds {d} bytes, not {d}", .{ name, t.bytes.len, want });
                    return error.DrafterTensorShape;
                }
                return t.bytes;
            },
        }
    }

    /// A small bf16 tensor as stored.
    fn raw(l: *Loader, name: []const u8, n: u64) !u64 {
        const p = try l.take(n);
        try l.w.upload(p - l.w.ptr, try l.read(name, n));
        return p;
    }

    /// `names` ([rows[i]][kk] each) stacked by rows: bf16 tiled for glm_mm, or each a FITQ matrix in the kit's uploads.
    fn linear(l: *Loader, names: []const []const u8, rows: []const usize, kk: usize) !df.Lin {
        switch (l.src) {
            .st => return .{ .bf16 = try l.tiled(names, rows, kk) },
            .fitq => |f| {
                var o: df.FitqLin = .{ .k = kk };
                for (names, rows) |name, r| {
                    var m = try fm.upload(&l.kit.?.up, Records{ .f = f }, name, r, kk);
                    switch (m.m.code) {
                        .plain8 => l.plain8 += 1,
                        .t6, .t5, .t4 => {
                            l.packed_n += 1;
                            l.code_name = m.m.code.name();
                            if (m.m.code.hasVsum()) m.m.vsum = try fm.rowSums(&l.kit.?.up, m.m);
                        },
                        else => {
                            std.log.err("dflash2: {s} is coded {s}: a drafter's linears must be plain8, t6, t5, or t4", .{ name, m.m.code.name() });
                            return error.DrafterCodeUnexpected;
                        },
                    }
                    try o.push(m);
                }
                return .{ .fitq = o };
            },
        }
    }

    fn tiled(l: *Loader, names: []const []const u8, rows: []const usize, kk: usize) !mm.Tiled {
        const tmp = l.tmp.?;
        var n: usize = 0;
        for (names, rows) |name, r| {
            try tmp.upload(n * kk * 2, try l.read(name, r * kk * 2));
            n += r;
        }
        const dst = try l.take(n * kk * 2);
        try mm.tile(l.mk, l.stream, tmp.ptr, dst, n, kk);
        try l.stream.synchronize(); // tmp is reused by the next linear
        return .{ .w = dst, .n = n, .k = kk };
    }
};

/// The drafter's tensors from `json`, a header of `data_len` data bytes: core's checks, then every tensor BF16.
fn addEntries(arena: std.mem.Allocator, json: []const u8, data_len: u64, ents: *std.StringHashMap(Ent)) !void {
    const names = try core.safetensors.parseHeader(arena, json, std.math.cast(usize, data_len) orelse return error.BadDrafterHeader);
    for (names.keys(), names.values()) |name, e| {
        if (e.dtype != .bf16) return error.DrafterNotBf16;
        try ents.put(name, .{ .off = 8 + json.len + e.begin, .n = e.end - e.begin });
    }
}

fn layerName(b: *[96]u8, li: usize, s: []const u8) ![]const u8 {
    return std.fmt.bufPrint(b, "layers.{d}.{s}", .{ li, s });
}

/// Device bytes of the drafter's weights (bf16) and scratch beside a `tap_rows`-row prompt chunk, before loading. A
pub fn deviceBytes(tap_rows: usize) u64 {
    return weightBytes(.{}) + scratchBytes(tap_rows);
}

fn weightBytes(cfg: configs.Config) u64 {
    const hidden: u64 = cfg.hidden;
    const lin_elems = (cfg.fusedWidth() + 2 * cfg.kvWidth() + cfg.queryWidth() + 3 * cfg.intermediate + 2 * cfg.convWidth()) * hidden;
    return cfg.layers * lin_elems * 2 + cfg.tapWidth() * hidden * 2 + cfg.rank * hidden * 2 + exactBytes(cfg);
}

fn exactBytes(cfg: configs.Config) u64 {
    const hidden: u64 = cfg.hidden;
    const small = 2 * hidden * 2 + 2 * cfg.head_dim * 2 + 2 * 2 * 2 * hidden * 2 + 16 * 256;
    return cfg.layers * small + 2 * hidden * 2 + 64 * 256;
}

/// Rows at most one drafter linear runs: an ingest's (a prompt chunk's rows kept in the window, or a round's verify row
pub fn fitqRows(tap_rows: usize) usize {
    return @max(df.MAX_M, @min(df.MAX_CTX, @max(tap_rows, df.STEP_ROWS)));
}

/// Whether `dir` holds a FITQ drafter (model.fitq) rather than model.safetensors; both at once is refused.
fn fitqFolder(io: std.Io, dir: []const u8) !bool {
    const coded = try core.fitq.present(io, dir);
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{});
    defer d.close(io);
    const plain = blk: {
        d.access(io, "model.safetensors", .{}) catch |err| switch (err) {
            error.FileNotFound => break :blk false,
            else => return err,
        };
        break :blk true;
    };
    if (coded and plain) {
        std.log.err("dflash2: {s} holds both model.fitq and model.safetensors", .{dir});
        return error.DrafterFolderAmbiguous;
    }
    return coded;
}

/// The drafter's model.fitq (every SPEC check), refused before any upload unless written for the served target
fn openFitq(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, target: ?core.fitq.Target) !core.fitq.File {
    const want = target orelse {
        std.log.err("dflash2: {s} is a FITQ drafter, but the served target is not a FITQ file: nothing to pair it with", .{dir});
        return error.DrafterTargetNotFitq;
    };
    var f = try core.fitq.File.open(gpa, io, dir, .{ .records = .home });
    errdefer f.close(io);
    try checkFitq(&f, dir, want);
    return f;
}

/// A FITQ drafter's meta and roles: a complete file for `target`, its layers named `layers.`, every tensor `drafter`.
fn checkFitq(f: *const core.fitq.File, dir: []const u8, target: core.fitq.Target) !void {
    if (f.partial != null) {
        std.log.err("dflash2: {s}'s model.fitq is a layer-set file (meta.partial), not a drafter", .{dir});
        return error.DrafterFitqPartial;
    }
    var why: core.fitq.Why = .{};
    core.fitq.pairDrafter(f, target, &why) catch |err| {
        std.log.err("dflash2: {s} is not the served target's drafter: {s}", .{ dir, why.text() });
        return err;
    };
    const meta = f.root.get("meta").?;
    const layers = metaText(meta, &.{ "names", "layers" }) orelse "(none)";
    if (!std.mem.eql(u8, layers, "layers.")) {
        std.log.err("dflash2: {s}'s meta.names.layers is {s}, not layers.", .{ dir, layers });
        return error.DrafterNamesUnexpected;
    }
    for (f.records()) |r| {
        if (r.kind == .signs or std.mem.eql(u8, r.role, "drafter")) continue;
        std.log.err("dflash2: {s}'s {s} has role {s}, not drafter", .{ dir, r.name, r.role });
        return error.DrafterRoleUnexpected;
    }
}

/// The string at `path` under a header node, or null.
fn metaText(node: anytype, path: []const []const u8) ?[]const u8 {
    var n = node;
    for (path) |key| n = n.get(key) orelse return null;
    return n.string();
}

fn gib(n: u64) f64 {
    return @as(f64, @floatFromInt(n)) / (1 << 30);
}

fn envBool(name: [*:0]const u8, default: bool) bool {
    const raw = std.c.getenv(name) orelse return default;
    const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (txt.len == 0) return default;
    if (std.mem.eql(u8, txt, "1") or std.ascii.eqlIgnoreCase(txt, "true") or std.ascii.eqlIgnoreCase(txt, "yes")) return true;
    if (std.mem.eql(u8, txt, "0") or std.ascii.eqlIgnoreCase(txt, "false") or std.ascii.eqlIgnoreCase(txt, "no")) return false;
    return default;
}

fn envUsize(name: [*:0]const u8, default: usize) usize {
    const raw = std.c.getenv(name) orelse return default;
    const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (txt.len == 0) return default;
    return std.fmt.parseInt(usize, txt, 10) catch default;
}

fn envF64(name: [*:0]const u8, default: f64) f64 {
    const raw = std.c.getenv(name) orelse return default;
    const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (txt.len == 0) return default;
    const v = std.fmt.parseFloat(f64, txt) catch return default;
    return if (std.math.isFinite(v) and v >= 0.0) v else default;
}

/// The drafter from `dir`: config.json beside model.safetensors (bf16) or model.fitq (FITQ, written for the served
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, ctx: *const cuda.Context, stream: cuda.Stream, dir: []const u8, tap_rows: usize, target: ?core.fitq.Target, store: ?*wt.Store, tp_rank: usize) !*Drafter {
    _ = tp_rank;
    const log_rounds = try @import("sys").environment.read(usize, "TF_FLASHNEXT_DFLASH2_LOG", 0);
    const tip = !true;
    const plain_streams = try @import("sys").environment.read(usize, "TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS", df.plain_streams);
    const plain_context = try @import("sys").environment.read(usize, "TF_FLASHNEXT_DFLASH2_PLAIN_CONTEXT", df.plain_context);
    const mma = true;
    const head64 = true;
    const banded = try @import("sys").environment.read(bool, "TF_FLASHNEXT_DFLASH2_BANDED", true);
    const qwen = if (store) |st| st.isQwen4Moe() else if (target) |t| std.mem.eql(u8, t.modelType() orelse "", "qwen4_moe") else false;
    const cfg: configs.Config = if (qwen) try readConfig(gpa, io, dir, configs.qwen4_moe) else blk: {
        try checkConfig(gpa, io, dir);
        break :blk .{};
    };
    var fitq_file: ?core.fitq.File = if (try fitqFolder(io, dir)) try openFitq(gpa, io, dir, target) else null;
    defer if (fitq_file) |*f| f.close(io);
    const coded = fitq_file != null;
    var names: std.heap.ArenaAllocator = .init(gpa);
    defer names.deinit();
    var ents = std.StringHashMap(Ent).init(gpa);
    defer ents.deinit();
    var st_file: ?std.Io.File = null;
    defer if (st_file) |f| f.close(io);
    if (!coded) {
        const path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
        defer gpa.free(path);
        st_file = try std.Io.Dir.cwd().openFile(io, path, .{});
        const file = st_file.?;
        const size = try file.length(io);
        var lenb: [8]u8 = undefined;
        if (size < 8 or try file.readPositionalAll(io, &lenb, 0) != 8) return error.BadDrafterHeader;
        const hlen = core.safetensors.headerSize(std.mem.readInt(u64, &lenb, .little), size) catch return error.BadDrafterHeader;
        if (hlen > 1 << 20) return error.BadDrafterHeader;
        const text = try names.allocator().alloc(u8, hlen);
        if (try file.readPositionalAll(io, text, 8) != hlen) return error.BadDrafterHeader;
        try addEntries(names.allocator(), text, size - 8 - hlen, &ents);
    }
    var wbuf = try cuda.DeviceBuffer.alloc(d, if (coded) exactBytes(cfg) else weightBytes(cfg));
    errdefer wbuf.free();
    var tmp: ?cuda.DeviceBuffer = if (coded) null else try cuda.DeviceBuffer.alloc(d, 2 * cfg.intermediate * cfg.hidden * 2); // the largest li
    defer if (tmp) |*t| t.free();
    var module = try cuda.Module.load(d, if (cfg.causal) cuda.kernels.qwen4_moe_dflash else cuda.kernels.flashnext_dflash);
    errdefer module.unload();
    var mm_module = try cuda.Module.load(d, cuda.kernels.glm_mm);
    errdefer mm_module.unload();
    const dr = try gpa.create(Drafter);
    errdefer gpa.destroy(dr);
    dr.* = .{ .config = cfg, .gpa = gpa, .d = d, .module = module, .mm_module = mm_module, .k = try df.Kernels.load(module), .mk = try mm.Kernels.load(mm_module, ctx), .weights = wbuf, .tap_rows = tap_rows, .tip = tip, .mma = mma and !tip, .head64 = head64 and !tip, .banded = banded and !tip };
    dr.mk.tip = tip;
    if (coded) dr.kit = try fp.Kit.init(gpa, d, stream);
    errdefer if (dr.kit) |kit| kit.deinit(gpa);
    // 4 MiB chunks: a matrix past that takes a chunk of its own size, the small ones share (the default 256 MiB left
    if (dr.kit) |kit| kit.up.chunk = 4 << 20;
    const src: Src = if (fitq_file) |*f| .{ .fitq = f } else .{ .st = .{ .file = st_file.?, .ents = &ents } };
    var l: Loader = .{ .gpa = gpa, .io = io, .src = src, .w = &wbuf, .tmp = if (tmp) |*t| t else null, .mk = &dr.mk, .stream = stream, .kit = dr.kit };
    defer l.buf.deinit(gpa);
    var nb: [4][96]u8 = undefined;
    for (&dr.layers, 0..) |*lw, i| {
        lw.in_norm = try l.raw(try layerName(&nb[0], i, "input_layernorm.weight"), cfg.hidden * 2);
        lw.post_norm = try l.raw(try layerName(&nb[0], i, "post_attention_layernorm.weight"), cfg.hidden * 2);
        lw.qn = try l.raw(try layerName(&nb[0], i, "self_attn.q_norm.weight"), 128 * 2);
        lw.kn = try l.raw(try layerName(&nb[0], i, "self_attn.k_norm.weight"), 128 * 2);
        lw.a_base = try l.raw(try layerName(&nb[0], i, "attention_conv.base_kernel"), 2 * 2 * cfg.hidden * 2);
        lw.m_base = try l.raw(try layerName(&nb[0], i, "mlp_conv.base_kernel"), 2 * 2 * cfg.hidden * 2);
        const q = try layerName(&nb[1], i, "self_attn.q_proj.weight");
        const kq = try layerName(&nb[2], i, "self_attn.k_proj.weight");
        const v = try layerName(&nb[3], i, "self_attn.v_proj.weight");
        lw.qkv = try l.linear(&.{ q, kq, v }, &.{ cfg.queryWidth(), cfg.kvWidth(), cfg.kvWidth() }, cfg.hidden);
        lw.kv = switch (lw.qkv) {
            .bf16 => try l.linear(&.{ kq, v }, &.{ cfg.kvWidth(), cfg.kvWidth() }, cfg.hidden),
            .fitq => |f| .{ .fitq = try f.from(1) }, // q | k | v's own k and v matrices
        };
        lw.o = try l.linear(&.{try layerName(&nb[1], i, "self_attn.o_proj.weight")}, &.{cfg.hidden}, cfg.queryWidth());
        lw.gu = try l.linear(&.{ try layerName(&nb[1], i, "mlp.gate_proj.weight"), try layerName(&nb[2], i, "mlp.up_proj.weight") }, &.{ cfg.intermediate, cfg.intermediate }, cfg.hidden);
        lw.down = try l.linear(&.{try layerName(&nb[1], i, "mlp.down_proj.weight")}, &.{cfg.hidden}, cfg.intermediate);
        lw.a_proj = try l.linear(&.{try layerName(&nb[1], i, "attention_conv.kernel_projection.weight")}, &.{cfg.convWidth()}, cfg.hidden);
        lw.m_proj = try l.linear(&.{try layerName(&nb[1], i, "mlp_conv.kernel_projection.weight")}, &.{cfg.convWidth()}, cfg.hidden);
    }
    dr.fc = try l.linear(&.{"fc.weight"}, &.{cfg.hidden}, 5 * cfg.hidden);
    dr.hproj = try l.linear(&.{"candidate_selector.hidden_projection.weight"}, &.{df.RANK}, cfg.hidden);
    dr.hnorm = try l.raw("hidden_norm.weight", cfg.hidden * 2);
    dr.norm = try l.raw("norm.weight", cfg.hidden * 2);
    dr.pred = try gpa.alloc(u16, df.VOCAB * df.RANK);
    errdefer gpa.free(dr.pred);
    @memcpy(std.mem.sliceAsBytes(dr.pred), try l.read("candidate_selector.predecessor_codebook", df.VOCAB * df.RANK * 2));
    dr.succ = try gpa.alloc(u16, df.VOCAB * df.RANK);
    errdefer gpa.free(dr.succ);
    @memcpy(std.mem.sliceAsBytes(dr.succ), try l.read("candidate_selector.successor_codebook", df.VOCAB * df.RANK * 2));
    // Upload selector codebooks (~242.5 MiB) to device VRAM for GPU-resident df_select inside the fused draft graph.
    // Falls back cleanly to host selectBatch on OOM (e.g. tight 16 GB cards).
    const cb_bytes: u64 = @as(u64, df.VOCAB) * df.RANK * 2;
    if (cuda.DeviceBuffer.alloc(d, 2 * cb_bytes)) |cb| {
        var cbuf = cb;
        if (cbuf.upload(0, std.mem.sliceAsBytes(dr.pred))) |_| {
            if (cbuf.upload(cb_bytes, std.mem.sliceAsBytes(dr.succ))) |_| {
                dr.codebooks = cbuf;
                dr.pred_dev = cbuf.ptr;
                dr.succ_dev = cbuf.ptr + cb_bytes;
            } else |_| cbuf.free();
        } else |_| cbuf.free();
    } else |_| {}
    errdefer if (dr.codebooks) |*cb| cb.free();
    if (dr.kit) |kit| {
        try kit.up.flush();
        kit.up.dropStage();
    }
    try carve(dr, d);
    errdefer dr.scratch.free();
    if (dr.kit) |kit| try planKit(gpa, d, dr, kit);
    dr.p5 = if (cfg.causal) null else try @import("dflash_p5.zig").State.init(gpa, d, dr);
    errdefer if (dr.p5) |p| p.deinit(gpa);
    dr.h_cpos = try gpa.alloc(i64, df.MAX_CTX);
    errdefer gpa.free(dr.h_cpos);
    dr.h_crings = try gpa.alloc(u64, df.MAX_CTX);
    errdefer gpa.free(dr.h_crings);
    dr.cand = try gpa.alloc(i32, df.MAX_M * df.CW);
    errdefer gpa.free(dr.cand);
    dr.gh = try gpa.alloc(f32, df.MAX_M * df.RANK);
    dr.log = log_rounds;
    dr.sm_major = @intCast(@max(0, ctx.attribute(.compute_capability_major) catch 0));
    dr.sm_minor = @intCast(@max(0, ctx.attribute(.compute_capability_minor) catch 0));
    dr.sms = @intCast(@max(0, ctx.attribute(.multiprocessor_count) catch 0));
    const explicit_plain_streams = if (std.c.getenv("TF_FLASHNEXT_DFLASH2_PLAIN_STREAMS")) |raw|
        std.mem.trim(u8, std.mem.span(raw), " \t\r\n").len > 0
    else
        false;
    const eff_plain_streams = if (explicit_plain_streams)
        plain_streams
    else
        df.policy_mod.smDefaultPlainStreams(dr.sm_major, dr.sm_minor, dr.sms, plain_streams);
    dr.plain = .{ .streams = eff_plain_streams, .context = plain_context };
    dr.policy = df.policy_mod.DraftPolicy.init(dr.sm_major, dr.sm_minor, dr.sms);
    dr.policy_mode = df.policy_mod.smDefaultPolicyMode(dr.sm_major, dr.sm_minor, dr.sms);
    dr.skip_ingest = envBool("TF_DFLASH2_SKIP_INGEST", df.policy_mod.smDefaultSkipIngest(dr.sm_major, dr.sm_minor, dr.sms));
    dr.plain_acc_min = envF64("TF_DFLASH2_PLAIN_ACC", df.policy_mod.smDefaultPlainAccMin(dr.sm_major, dr.sm_minor, dr.sms));
    dr.plain_probe_period = envUsize("TF_DFLASH2_PLAIN_PROBE", 32);
    dr.max_draft_c4 = envUsize("TF_DFLASH2_MAX_DRAFT_C4", 0);
    dr.policy_log = envBool("TF_DFLASH2_POLICY_LOG", false);
    if (std.c.getenv("TF_DFLASH2_POLICY")) |raw| {
        const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, txt, "rowcost")) {
            dr.policy_mode = .rowcost;
        } else if (std.mem.eql(u8, txt, "legacy")) {
            dr.policy_mode = .legacy;
        } else if (std.mem.eql(u8, txt, "empirical")) {
            dr.policy_mode = .empirical;
        }
    }
    if (std.c.getenv("TF_DFLASH2_ROW_COST")) |raw| {
        const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (txt.len > 0) {
            if (std.fmt.parseFloat(f64, txt)) |v| {
                if (std.math.isFinite(v) and v >= 0.0) dr.explicit_row_cost = v;
            } else |_| {}
        }
    }
    if (dr.explicit_row_cost == null) {
        if (std.c.getenv("TF_FLASHNEXT_CONFIDENCE")) |raw| {
            const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            if (txt.len > 0) dr.use_legacy_stop = true;
        }
    }
    std.log.info(
        "dflash2: policy={s} sm={d}.{d} sms={d} plain_streams={d} plain_ctx={d} skip_ingest={any} plain_acc={d:.2} probe={d} max_c4={d}",
        .{ @tagName(dr.policy_mode), dr.sm_major, dr.sm_minor, dr.sms, dr.plain.streams, dr.plain.context, dr.skip_ingest, dr.plain_acc_min, dr.plain_probe_period, dr.max_draft_c4 },
    );
    if (coded) {
        std.log.info("dflash2: drafter from {s} (Apache-2.0), FITQ linears ({d} plain8, {d} {s}): {d:.2} GiB of FITQ matrices and kit, {d:.2} GiB of exact tensors and {d:.2} GiB of scratch on the device", .{ dir, l.plain8, l.packed_n, l.code_name, gib(kitBytes(dr.kit.?)), gib(l.at), gib(dr.scratch.len) });
    } else std.log.info("dflash2: drafter from {s} (Apache-2.0), bf16 linears: {d:.2} GiB of weights and {d:.2} GiB of scratch on the device", .{ dir, gib(l.at), gib(dr.scratch.len) });
    return dr;
}

/// Every lin() of dflash_block with the rows it writes: hproj's fp32 (`wide`) through `ybf`, the FITQ kit's bf16 rows.
const Use = struct { df.Lin, u64 };
const use_count = df.LAYERS * 7 + 2;

fn uses(dr: *const Drafter, ybf: u64) [use_count]Use {
    var u: [use_count]Use = undefined;
    for (dr.layers, 0..) |l, i| u[i * 7 ..][0..7].* = .{
        .{ l.kv, dr.ckv }, .{ l.a_proj, dr.dyn }, .{ l.qkv, dr.qkv }, .{ l.o, dr.a }, .{ l.m_proj, dr.dyn }, .{ l.gu, dr.gu }, .{ l.down, dr.a },
    };
    u[use_count - 2] = .{ dr.fc, dr.c1 };
    u[use_count - 1] = .{ dr.hproj, ybf };
    return u;
}

/// The kit's rows for every drafter call (fitqRows), then one table a use.
fn planKit(gpa: std.mem.Allocator, d: *const cuda.Driver, dr: *const Drafter, kit: *fp.Kit) !void {
    try kit.prepare(gpa, d, 1, fitqRows(dr.tap_rows));
    var calls: [use_count]fp.Call = undefined;
    for (uses(dr, kit.ybf), &calls) |u, *c| c.* = u[0].fitq.call(u[1]);
    try kit.plan(gpa, d, &calls);
}

/// Device bytes the drafter's kit holds: its matrices' uploads, its rows, its tables' work and decode-once table.
fn kitBytes(kit: *const fp.Kit) u64 {
    var n: u64 = kit.up.bytes();
    for ([_]?cuda.DeviceBuffer{ kit.work, kit.rows, kit.spread, kit.once }) |b| {
        if (b) |x| n += x.len;
    }
    return n;
}

fn partBytes(dr: *const Drafter) u64 {
    var part: u64 = 16;
    for (uses(dr, 0)) |u| switch (u[0]) {
        .bf16 => |w| part = @max(part, mm.partBytes(w)),
        .fitq => {},
    };
    return part;
}

const chunks: u64 = (df.VOCAB + 4095) / 4096;

/// The scratch's pieces by name and bytes, `part` the linears' K-slice partials.
fn fields(cfg: configs.Config, tap_rows: u64, part: u64) [37]struct { []const u8, u64 } {
    const M: u64 = df.MAX_M;
    const C: u64 = df.MAX_CTX;
    return .{
        .{ "x", M * cfg.hidden * 2 },                   .{ "y", M * cfg.hidden * 2 },        .{ "y2", M * cfg.hidden * 2 },           .{ "dyn", M * cfg.convWidth() * 2 },
        .{ "qkv", M * cfg.fusedWidth() * 2 },           .{ "q", M * cfg.queryWidth() * 2 },  .{ "kb", M * cfg.kvWidth() * 2 },        .{ "vb", M * cfg.kvWidth() * 2 },
        .{ "att", M * cfg.queryWidth() * 2 },           .{ "a", M * cfg.hidden * 2 },        .{ "gu", M * 2 * cfg.intermediate * 2 }, .{ "act", M * cfg.intermediate * 2 },
        .{ "g", M * df.RANK * 4 },                      .{ "logits", M * df.VOCAB * 2 },     .{ "part", part },                       .{ "cin", C * cfg.tapBytes() },
        .{ "c1", C * cfg.hidden * 2 },                  .{ "ctx", C * cfg.hidden * 2 },      .{ "ckv", C * 2 * cfg.kvWidth() * 2 },   .{ "taps_step", df.STEP_ROWS * cfg.tapBytes() },
        .{ "taps_prefill", tap_rows * cfg.tapBytes() }, .{ "ids", M * 4 },                   .{ "bpos", M * 4 },                      .{ "rings", df.MAX_S * 8 },
        .{ "starts", df.MAX_S * 8 },                    .{ "froms", df.MAX_S * 8 },          .{ "cpos", C * 8 },                      .{ "crings", C * 8 },
        .{ "gtk", M * df.CW * 4 },                      .{ "pv", M * chunks * df.TOPK * 4 }, .{ "pi", M * chunks * df.TOPK * 4 },     .{ "pm", M * cfg.heads * df.CH * 4 },
        .{ "pl", M * cfg.heads * df.CH * 4 },           .{ "plse", M * chunks * 2 * 4 },     .{ "tail_lse", M * 2 * 4 },              .{ "sel_out", df.MAX_S * (df.BLOCK - 1) * 8 },
        .{ "tap_path", 32 * 4 },
    };
}

fn pacc(cfg: configs.Config) u64 {
    return @as(u64, df.MAX_M) * cfg.heads * df.CH * df.HD * 4;
}

/// Bytes of the scratch beside `tap_rows` prompt rows (the K-slice partials at their largest: fc's 8 slices of 127 rows
pub fn scratchBytes(tap_rows: usize) u64 {
    var at: u64 = 0;
    for (fields(.{}, tap_rows, 8 * 128 * D * 4)) |f| at += std.mem.alignForward(u64, f[1], 256);
    return at + pacc(.{});
}

/// The drafter's scratch, every field one carved piece of one buffer.
fn carve(dr: *Drafter, d: *const cuda.Driver) !void {
    const fs = fields(dr.config, dr.tap_rows, partBytes(dr));
    var offs: [fs.len + 1]u64 = undefined;
    var at: u64 = 0;
    for (fs, 0..) |f, i| {
        offs[i] = at;
        at += std.mem.alignForward(u64, f[1], 256);
    }
    offs[fs.len] = at;
    at += pacc(dr.config);
    dr.scratch = try cuda.DeviceBuffer.alloc(d, at);
    errdefer dr.scratch.free();
    inline for (comptime fieldNames(), 0..) |name, i| @field(dr, name) = dr.scratch.ptr + offs[i];
    dr.pacc = dr.scratch.ptr + offs[fs.len];
    try d.check(d.api.cuMemsetD8_v2(dr.scratch.ptr, 0, at), "cuMemsetD8");
}

fn fieldNames() [37][]const u8 {
    return .{ "x", "y", "y2", "dyn", "qkv", "q", "kb", "vb", "att", "a", "gu", "act", "g", "logits", "part", "cin", "c1", "ctx", "ckv", "taps_step", "taps_prefill", "ids", "bpos", "rings", "starts", "froms", "cpos", "crings", "gtk", "pv", "pi", "pm", "pl", "plse", "tail_lse", "sel_out", "tap_path" };
}

/// The drafter's config.json against the shapes this engine is built for (incoai/Qwen3.8-Flash-Next-DFlash2's).
/// The drafter's config.json against the shapes this engine is built for (incoai/Qwen3.8-Flash-Next-DFlash2's).
pub fn checkConfig(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
    defer gpa.free(text);
    const p = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer p.deinit();
    if (p.value != .object) return error.DrafterConfigUnexpected;
    const o = p.value.object;
    const dcv = o.get("dflash_config") orelse return error.NotDFlash2;
    if (dcv != .object) return error.DrafterConfigUnexpected;
    const dc = dcv.object;
    const want = [_]struct { std.json.ObjectMap, []const u8, i64 }{
        .{ o, "hidden_size", D },          .{ o, "num_hidden_layers", df.LAYERS }, .{ o, "num_attention_heads", df.QH },
        .{ o, "num_key_value_heads", 8 },  .{ o, "head_dim", df.HD },              .{ o, "intermediate_size", df.FF },
        .{ o, "vocab_size", df.VOCAB },    .{ o, "sliding_window", df.WIN },       .{ dc, "block_size", df.BLOCK },
        .{ dc, "mask_token_id", df.MASK }, .{ dc, "selector_top_k", df.TOPK },     .{ dc, "selector_rank", df.RANK },
        .{ dc, "conv_kernel_size", 2 },    .{ dc, "conv_group_size", 16 },
    };
    for (want) |w| {
        const v = w[0].get(w[1]) orelse return error.DrafterConfigUnexpected;
        if (v != .integer or v.integer != w[2]) {
            std.log.err("dflash2: config.json's {s} is not {d}", .{ w[1], w[2] });
            return error.DrafterConfigUnexpected;
        }
    }
    const taps = dc.get("target_layer_ids") orelse return error.DrafterConfigUnexpected;
    if (taps != .array or taps.array.items.len != taps_mod.layers.len) return error.DrafterConfigUnexpected;
    for (taps.array.items, taps_mod.layers) |t, l| if (t != .integer or t.integer != l) return error.DrafterConfigUnexpected;
}

fn readConfig(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, target: configs.Config) !configs.Config {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20));
    defer gpa.free(text);
    return configs.parseForTarget(gpa, text, target);
}

test "the scratch's names and sizes line up, and the published config is the one checked" {
    try std.testing.expectEqual(fieldNames().len, fields(.{}, 1, 0).len);
    for (fieldNames(), fields(.{}, 1, 0)) |n, f| try std.testing.expectEqualStrings(n, f[0]);
    try std.testing.expect(weightBytes(.{}) < 1200 << 20);
}

test "a FITQ drafter's kit takes every row count its calls run" {
    try std.testing.expectEqual(@as(usize, df.STEP_ROWS), fitqRows(512)); // a round's verify rows past a short chunk
    try std.testing.expectEqual(@as(usize, 1536), fitqRows(1536));
    try std.testing.expectEqual(@as(usize, df.MAX_CTX), fitqRows(8192)); // ingest refuses more than MAX_CTX
    try std.testing.expect(fitqRows(1) >= df.MAX_M);
    try std.testing.expect(exactBytes(.{}) < weightBytes(.{}));
}
