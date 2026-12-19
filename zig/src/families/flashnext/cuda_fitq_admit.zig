//! FITQ admission dry run (tf-fitq-admit): the engine's admission over a FITQ header or planned map, no payload read.
const std = @import("std");
const core = @import("core");
const wt = @import("cuda_prompt_wt.zig");
const fl = @import("cuda_fitq_load.zig");
const fe = @import("cuda_fitq_experts.zig");
const embed = @import("cuda_embed.zig");
const ple = @import("cuda_ple.zig");
const ple_fitq = @import("cuda_ple_fitq.zig");
const cuda_store = @import("cuda_store.zig");
const fitq_bytes = @import("cuda_fitq_bytes.zig");

pub const resolveFitqInDir = core.fitq.resolveInDir;

const Record = core.fitq.Record;
const Kind = core.fitq.Kind;

/// A dry run's records by name: the engine's store calls (record, want, refuse) over a header, parts as zero bytes.
pub const Store = struct {
    arena: std.heap.ArenaAllocator,
    index: core.fitq.Index,
    /// The zero bytes every part is a prefix of (page-allocator memory, never touched).
    zeros: []u8,
    /// The input's `meta.partial` (a layer-set file): its decoder layers, and whether it also holds the ends.
    partial: ?core.fitq.Partial,

    pub fn deinit(s: *Store) void {
        if (s.zeros.len > 0) std.heap.page_allocator.free(s.zeros);
        s.arena.deinit();
    }

    pub fn fitq(_: *const Store) bool {
        return true;
    }

    pub fn contains(s: *const Store, name: []const u8) bool {
        return s.index.find(name) != null;
    }

    pub fn fitqIndex(s: *const Store) core.fitq.Index {
        return s.index;
    }

    /// The record named `requested` or its alias, as the engine's Store resolves it (a skipped record refused by name).
    pub fn record(s: *const Store, requested: []const u8) !Record {
        var buf: [512]u8 = undefined;
        return s.index.find(try cuda_store.fitqKey(s, requested, &buf)).?.*;
    }

    pub fn want(s: *const Store, requested: []const u8, kind: Kind, shape: []const usize) !Record {
        return cuda_store.wantOf(s, requested, kind, shape);
    }

    /// The engine Store's refusal, as a warning (the dry run's log function collects it).
    pub fn refuse(_: *const Store, err: anyerror, comptime fmt: []const u8, args: anytype) anyerror {
        std.log.warn("flashnext: " ++ fmt, args);
        return err;
    }
};

/// A FITQ file's JSON header text out of its first 16 + H bytes (`prefix`: at least the first 16).
pub fn headerLength(prefix: []const u8) !u64 {
    if (prefix.len < 16 or !std.mem.eql(u8, prefix[0..4], core.fitq.format_magic)) return error.NotFitq;
    if (std.mem.readInt(u32, prefix[4..8], .little) != 1) return error.BadContainerVersion;
    return std.mem.readInt(u64, prefix[8..16], .little);
}

/// The store of `text` (a FITQ header or a JSON `tensors` map); a malformed entry is reported on `out` and refused.
pub fn parse(gpa: std.mem.Allocator, text: []const u8, out: *std.Io.Writer) !Store {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const m = try @import("fitq_map.zig").read(arena.allocator(), text, out);
    const zeros: []u8 = if (m.most > 0) try std.heap.page_allocator.alloc(u8, @intCast(m.most)) else &.{};
    for (m.records) |*r| core.fitq.bindParts(r, zeros);
    return .{ .arena = arena, .index = .{ .records = m.records, .skipped = m.skipped }, .zeros = zeros, .partial = m.partial };
}

/// The engine's warnings while a group runs: a refusal prints them (the executable's log function fills it).
pub const Capture = struct {
    buf: [4096]u8 = undefined,
    len: usize = 0,

    pub fn text(c: *const Capture) []const u8 {
        return c.buf[0..c.len];
    }
};
pub var capture: Capture = .{};

/// `std_options.logFn` of a dry-run executable: every message into `capture`, joined by "; ".
pub fn logFn(comptime _: std.log.Level, comptime _: @EnumLiteral(), comptime format: []const u8, args: anytype) void {
    const c = &capture;
    var w: std.Io.Writer = .fixed(c.buf[c.len..]);
    if (c.len > 0) w.writeAll("; ") catch {};
    w.print(format, args) catch {};
    c.len += w.end;
}

pub const cap_mod = @import("cuda_fitq_admit_cap.zig");

/// The check on a whole file's card-resident weights: the engine's budget for each serving (computed), a fixed cap, or
pub const Cap = union(enum) { computed, fixed: u64, none };

/// What a run covers: decoder layers (null: meta.partial, else all), the ends, and the config dir for the n-gram hash.
pub const Options = struct {
    layers: ?[]const usize = null,
    ends: ?bool = null,
    config_dir: ?[]const u8 = null,
    /// Also print each admitted group.
    verbose: bool = false,
    cap: Cap = .computed,
    /// The servings the computed cap checks (default: the scoring configuration, drafting off), on one card, the
    serving: []const cap_mod.Serving = &cap_mod.scoring,
    placement: cap_mod.Placement = .one,
    /// User counts (and drafting) whose longest context a stream the computed cap reports on the placement.
    fits: []const cap_mod.Fit = &.{},
    /// Prompt rows a pass (TF_FLASHNEXT_CHUNK's default): the DFlash2 drafter's prompt taps are sized by it.
    chunk: usize = @import("cuda_batch_state.zig").default_chunk,
    /// Card free VRAM after CUDA context load (default: CMP 170HX 62.70 GiB; override via --card-gib).
    card_after_load: u64 = cap_mod.default_card_after_load,
};

pub const Summary = struct {
    admitted: usize = 0,
    refused: usize = 0,
    skipped: usize = 0,
    /// The input's card-resident weight bytes, by the engine's admission sum.
    card_bytes: u64 = 0,
    over_cap: bool = false,

    pub fn ok(s: Summary) bool {
        return s.refused == 0 and !s.over_cap;
    }
};

const Run = struct {
    out: *std.Io.Writer,
    verbose: bool,
    sum: Summary = .{},

    /// One group through the engine's admission `f(args)`: admitted, or refused with the engine's warnings.
    fn group(r: *Run, comptime label: []const u8, label_args: anytype, root: []const u8, comptime f: anytype, args: anytype) !void {
        capture.len = 0;
        if (@call(.auto, f, args)) |_| {
            r.sum.admitted += 1;
            if (r.verbose) try r.out.print("admitted " ++ label ++ " {s}\n", label_args ++ .{root});
        } else |err| {
            r.sum.refused += 1;
            const why = if (capture.len > 0) capture.text() else @errorName(err);
            try r.out.print("REFUSED " ++ label ++ " {s}: {s}\n", label_args ++ .{ root, why });
        }
    }

    fn skip(r: *Run, comptime what: []const u8, args: anytype) !void {
        r.sum.skipped += 1;
        try r.out.print("SKIPPED " ++ what ++ "\n", args);
    }

    /// A decoder layer's groups (`label`: "layer N" or "mtp layer") under `root`, its experts included.
    fn layer(r: *Run, comptime profile: Profile, s: *const Store, comptime label: []const u8, label_args: anytype, root: []const u8, linear: bool, with_ple: bool) !void {
        const mapping = profile.mapping();
        var buf: [200]u8 = undefined;
        try r.group(label ++ " attn read-out", label_args, root, fl.admitGroupFor, .{ mapping, s, root, linear, with_ple, fl.LayerGroup.attn_readout, &buf });
        try r.group(label ++ " mlp read-out", label_args, root, fl.admitGroupFor, .{ mapping, s, root, linear, with_ple, fl.LayerGroup.mlp_readout, &buf });
        if (linear) {
            try r.group(label ++ " DeltaNet", label_args, root, fl.admitGroupFor, .{ mapping, s, root, linear, with_ple, fl.LayerGroup.mixer, &buf });
        } else try r.group(label ++ " attention", label_args, root, fl.admitGroupFor, .{ mapping, s, root, linear, with_ple, fl.LayerGroup.mixer, &buf });
        if (with_ple) try r.group(label ++ " n-gram key/value", label_args, root, fl.admitGroupFor, .{ mapping, s, root, linear, with_ple, fl.LayerGroup.ngram, &buf });
        try r.group(label ++ " shared expert", label_args, root, fl.admitGroupFor, .{ mapping, s, root, linear, with_ple, fl.LayerGroup.shared_expert, &buf });
        const mlp = try std.fmt.bufPrint(&buf, "{s}.mlp", .{root});
        try r.group(label ++ " routed experts", label_args, mlp, fe.admit, .{ s, mlp, profile.experts, profile.width, profile.hidden });
    }
};

fn hasPrefix(s: *const Store, prefix: []const u8) bool {
    for (s.index.records) |r| if (std.mem.startsWith(u8, r.name, prefix)) return true;
    return false;
}

fn ngramTable(s: *const Store, want: ple_fitq.Want) !void {
    var recs: [ple_fitq.max_shards]Record = undefined;
    try ple_fitq.admit(s.index, want, &recs);
}

const roles = @import("fitq_roles.zig");
const Profile = struct {
    layers: usize,
    experts: usize,
    width: usize,
    hidden: usize,
    qwen4: bool = false,

    fn mapping(comptime p: Profile) type {
        return if (p.qwen4) roles.Roles(roles.qwen4_moe) else fl.mapped;
    }
};

const flash_profile: Profile = .{ .layers = wt.layers_n, .experts = wt.experts_n, .width = wt.moe_w, .hidden = wt.dims };
const qwen_profile: Profile = .{ .layers = 40, .experts = 256, .width = 512, .hidden = roles.qwen4_moe.hidden, .qwen4 = true };

fn qwen4Config(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !bool {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24)) catch |e| switch (e) {
        error.FileNotFound => return false,
        else => return e,
    };
    defer gpa.free(raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.UnsupportedCheckpoint;
    const tag = parsed.value.object.get("model_type") orelse return false;
    if (tag != .string or !std.mem.eql(u8, tag.string, "qwen4_moe")) return false;
    const config = @import("cuda_config.zig").textOf(parsed.value.object);
    try @import("cuda_config.zig").checkQwen4(config);
    return true;
}

/// Every role group of `s` through the engine's admission, each refusal on `out` as `REFUSED <group> <root>: ...`.
pub fn run(gpa: std.mem.Allocator, io: std.Io, s: *const Store, opt: Options, out: *std.Io.Writer) !Summary {
    if (opt.config_dir) |dir| if (try qwen4Config(gpa, io, dir)) return runFor(qwen_profile, gpa, io, s, opt, out);
    return runFor(flash_profile, gpa, io, s, opt, out);
}

fn runFor(comptime profile: Profile, gpa: std.mem.Allocator, io: std.Io, s: *const Store, opt: Options, out: *std.Io.Writer) !Summary {
    const mapping = profile.mapping();
    var r: Run = .{ .out = out, .verbose = opt.verbose };
    const all = blk: {
        var a: [profile.layers]usize = undefined;
        for (&a, 0..) |*l, i| l.* = i;
        break :blk a;
    };
    const layers: []const usize = opt.layers orelse if (s.partial) |p| p.layers else &all;
    const ends = opt.ends orelse if (opt.layers != null) false else if (s.partial) |p| p.ends else true;
    var root_buf: [96]u8 = undefined;
    for (layers) |i| {
        if (i >= profile.layers) {
            if (profile.qwen4) {
                r.sum.refused += 1;
                try out.print("REFUSED layer {d}: target has {d} decoder layers\n", .{ i, profile.layers });
            } else try r.skip("layer {d}: Flash Next has {d} decoder layers", .{ i, profile.layers });
            continue;
        }
        const root = try std.fmt.bufPrint(&root_buf, "language_model.model.layers.{d}", .{i});
        try r.layer(profile, s, "layer {d}", .{i}, root, wt.linearLayer(i), i == wt.ple_layer);
        if (i != wt.ple_layer) continue;
        // the table's shards are written with the ends (a converter's layer-set file holds only its constants)
        if (!ends) {
            try r.skip("n-gram table: written with the ends (this run has none)", .{});
            continue;
        }
        const dir = opt.config_dir orelse {
            try r.skip("n-gram table: no config.json (--config DIR) for its hash", .{});
            continue;
        };
        var g = ple.Ngram.hashed(gpa, io, dir) catch |err| {
            try r.skip("n-gram table: {s}/config.json gives no n-gram hash ({s})", .{ dir, @errorName(err) });
            continue;
        };
        defer g.deinit();
        try r.group("n-gram table", .{}, "model.language_model.layers.1.ple.ple_embedding", ngramTable, .{ s, g.hash.fitqWant() });
    }
    if (ends) {
        try r.group("embedding", .{}, embed.weight_name, embed.admitFitq, .{ s, wt.vocab, profile.hidden });
        try r.group("final mixer", .{}, fl.final_mixer, fl.admitMixerFor, .{ mapping, s, fl.final_mixer, mapping.mix_down });
        try r.group("lm_head", .{}, fl.head_name, fl.admit, .{ s, "", mapping.head_role });
        if (hasPrefix(s, "mtp.") or hasPrefix(s, fl.mtp_root ++ ".")) {
            try r.group("mtp fc", .{}, fl.mtp_root, fl.admitFcFor, .{ mapping, s });
            try r.group("mtp mixer", .{}, fl.mtp_mixer, fl.admitMixerFor, .{ mapping, s, fl.mtp_mixer, mapping.mix_down });
            try r.layer(profile, s, "mtp layer", .{}, fl.mtp_layer, false, false);
        } else try r.skip("mtp head: the file holds no MTP record (served with drafts off)", .{});
    }
    var sum = r.sum;
    sum.card_bytes = try fitq_bytes.recordsBytes(s.index.records);
    const gib = @as(f64, @floatFromInt(sum.card_bytes)) / (1 << 30);
    if (s.partial != null or opt.layers != null) {
        try out.print("card-resident: {d:.2} GiB in these records only (a layer set); the cap needs the whole file or plan\n", .{gib});
    } else switch (opt.cap) {
        .fixed => |cap| {
            sum.over_cap = sum.card_bytes > cap;
            const capg = @as(f64, @floatFromInt(cap)) / (1 << 30);
            if (sum.over_cap) {
                try out.print("REFUSED card-resident: {d:.2} GiB ({d} B) > the cap {d:.2} GiB\n", .{ gib, sum.card_bytes, capg });
            } else try out.print("card-resident: {d:.2} GiB ({d} B), cap {d:.2} GiB\n", .{ gib, sum.card_bytes, capg });
        },
        .none => try out.print("card-resident: {d:.2} GiB ({d} B), no cap\n", .{ gib, sum.card_bytes }),
        .computed => if (profile.qwen4) {
            sum.refused += 1;
            try out.print("REFUSED card budget: Qwen4 MoE runtime scratch is unqualified; use --card-cap for a weight-only check\n", .{});
        } else {
            try out.print("card-resident: {d:.2} GiB ({d} B) drafting off, one card\n", .{ gib, sum.card_bytes });
            // drafting streams keep pending DeltaNet rows as the load sets it: not at --tp 2 (cuda_lanes_load)
            const Draft = @import("cuda_mtp_draft.zig").Draft;
            Draft.late_on = (Draft.lateWanted() orelse true) and opt.placement != .tp2;
            for (opt.serving) |sv| {
                var cs: [2]cap_mod.Card = undefined;
                const n = cap_mod.cardsBudget(s.index.records, sv, opt.placement, opt.chunk, opt.card_after_load, &cs);
                for (cs[0..n], 0..) |c, i| {
                    try cap_mod.print(out, sv, i, c);
                    sum.over_cap = sum.over_cap or c.over();
                }
            }
            for (opt.fits) |f| try out.print("{d} streams, drafting {s}, {s}: at most {d} tokens a stream\n", .{ f.users, @tagName(f.drafting), @tagName(opt.placement), cap_mod.maxContextBudget(s.index.records, f.users, f.drafting, opt.placement, opt.chunk, opt.card_after_load) });
        },
    }
    try out.print("{s}: {d} groups admitted, {d} refused, {d} skipped\n", .{ if (sum.ok()) "ADMITTED" else "REFUSED", sum.admitted, sum.refused, sum.skipped });
    return sum;
}

test {
    _ = @import("cuda_fitq_admit_test.zig");
    _ = cap_mod;
}
