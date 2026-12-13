//! A FITQ folder's device bytes from its header alone (the payload checks run once, when the engine opens it), on one

const std = @import("std");
const core = @import("core");
const plan = @import("cuda_shared_plan.zig");
const wt = @import("cuda_prompt_wt.zig");
const offload_mod = @import("cuda_fitq_offload.zig");

pub fn attentionPlane(name: []const u8, code: []const u8) bool {
    if (!std.mem.eql(u8, code, "t5") and !std.mem.eql(u8, code, "t6") and !std.mem.eql(u8, code, "t4")) return false;
    if (wt.hostOnly(name) or (std.mem.indexOf(u8, name, ".linear_attn.") == null and std.mem.indexOf(u8, name, ".self_attn.") == null)) return false;
    const v = std.c.getenv("TF_FITQ_ATTN_PLANE") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// The folder's FITQ header text (the caller frees it).
pub fn header(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) ![]u8 {
    const path = (try core.fitq.resolveInDir(gpa, io, dir, null)) orelse return error.FileNotFound;
    defer gpa.free(path);
    var file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var prefix: [16]u8 = undefined;
    if (try file.readPositionalAll(io, &prefix, 0) != prefix.len or !std.mem.eql(u8, prefix[0..4], core.fitq.format_magic)) return error.BadMagic;
    const h = std.math.cast(usize, std.mem.readInt(u64, prefix[8..16], .little)) orelse return error.BadHeaderLength;
    if (h > 1 << 30) return error.BadHeaderLength;
    const text = try gpa.alloc(u8, h);
    errdefer gpa.free(text);
    if (try file.readPositionalAll(io, text, 16) != h) return error.BadHeaderLength;
    return text;
}

/// Whether the folder's FITQ header bundles a vision tower (HF `model.visual.` or MLX `vision_tower.`).
pub fn hasVision(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !bool {
    const text = try header(gpa, io, dir);
    defer gpa.free(text);
    return headerHasVision(gpa, text);
}

pub fn headerHasVision(gpa: std.mem.Allocator, text: []const u8) !bool {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, std.mem.trimEnd(u8, text, " "), .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadTopLevel;
    const tensors = parsed.value.object.get("tensors") orelse return error.BadTopLevel;
    if (tensors != .object) return error.BadFieldType;
    return tensors.object.contains("model.visual.patch_embed.proj.weight") or
        tensors.object.contains("vision_tower.patch_embed.proj.weight");
}

/// Every record the engine uploads, by its parts' bytes (the int8 embedding as stored).
pub fn deviceBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !u64 {
    return rankBytes(gpa, io, dir, 1, 0);
}

/// deviceBytes of rank `rank` of `world` (1 or 2).
pub fn rankBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, world: usize, rank: usize) !u64 {
    const text = try header(gpa, io, dir);
    defer gpa.free(text);
    return headerRankBytes(gpa, text, world, rank);
}

pub fn headerBytes(gpa: std.mem.Allocator, text: []const u8) !u64 {
    return headerRankBytes(gpa, text, 1, 0);
}

/// What rank `rank` of `world` holds of a record: all of it, a `world`-th (its rows), or none (another rank's expert).
pub const Share = enum { whole, part, none };

/// The records the split cuts by output rows: in-projections and conv by heads (the shared expert's and the head are
const cut_suffixes = [_][]const u8{
    ".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight", ".linear_attn.in_proj_a.weight",
    ".linear_attn.in_proj_b.weight",   ".linear_attn.conv1d.weight",    ".linear_attn.A_log",
    ".linear_attn.dt_bias",            ".self_attn.q_proj.weight",      ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
};

/// The routed expert a record (or an expert's own input-sign record, `L3.in.mlp.experts.7.down`) belongs to, else null.
pub fn expertOf(name: []const u8) ?usize {
    const key = ".mlp.experts.";
    const at = std.mem.indexOf(u8, name, key) orelse return null;
    const rest = name[at + key.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    return std.fmt.parseInt(usize, rest[0..dot], 10) catch null;
}

/// Record `name`'s share on rank `rank` of `world` under this process's TF_FLASHNEXT_TP2_SHARED.
pub fn shareOf(name: []const u8, world: usize, rank: usize) Share {
    return shareOfMode(name, world, rank, plan.current());
}

/// shareOf under shared-expert mode `mode`: the shared expert's records by cuda_shared_plan.partOf.
pub fn shareOfMode(name: []const u8, world: usize, rank: usize, mode: plan.Mode) Share {
    if (world == 1) return .whole;
    if (expertOf(name)) |e| return if (e % world == rank) .whole else .none;
    if (std.mem.eql(u8, name, "lm_head.weight")) return .part;
    if (plan.layerOfRecord(name)) |layer| {
        const down = std.mem.indexOf(u8, name, ".down_proj.") != null;
        return switch (plan.partOf(mode, world, rank, layer)) {
            .whole => .whole,
            .none => .none,
            .cols => if (down) .part else .whole,
            .width => .part,
        };
    }
    for (cut_suffixes) |s| if (std.mem.endsWith(u8, name, s)) return .part;
    return .whole;
}

/// headerBytes of rank `rank` of `world`: its experts whole, a cut record's parts a `world`-th (every cut keeps
pub fn headerRankBytes(gpa: std.mem.Allocator, text: []const u8, world: usize, rank: usize) !u64 {
    return headerRankBytesMode(gpa, text, world, rank, plan.current());
}

/// headerRankBytes with the shared expert placed by `mode`.
pub fn headerRankBytesMode(gpa: std.mem.Allocator, text: []const u8, world: usize, rank: usize, mode: plan.Mode) !u64 {
    if (world == 0 or rank >= world) return error.BadRank;
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, std.mem.trimEnd(u8, text, " "), .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadTopLevel;
    const tensors = parsed.value.object.get("tensors") orelse return error.BadTopLevel;
    if (tensors != .object) return error.BadFieldType;
    var total: u64 = 0;
    var expert_total: u64 = 0;
    var max_expert_id: usize = 0;
    var saw_expert = false;
    var it = tensors.object.iterator();
    while (it.next()) |e| {
        if (wt.hostOnly(e.key_ptr.*)) continue;
        const share = shareOfMode(e.key_ptr.*, world, rank, mode);
        if (share == .none) continue;
        if (e.value_ptr.* != .object) return error.BadFieldType;
        const r = e.value_ptr.object;
        const parts = r.get("parts") orelse return error.BadFieldType;
        if (parts != .object) return error.BadFieldType;
        const exp_id = expertOf(e.key_ptr.*);
        const code = r.get("code") orelse std.json.Value.null;
        const expand = share == .whole and code == .string and attentionPlane(e.key_ptr.*, code.string);
        for (parts.object.keys(), parts.object.values()) |key, p| {
            if (p != .array or p.array.items.len != 2) return error.BadFieldType;
            var bytes = try count(p.array.items[1]);
            if (expand and std.mem.eql(u8, key, "streams")) {
                const shape = r.get("shape") orelse return error.BadFieldType;
                if (shape != .array or shape.array.items.len != 2) return error.BadFieldType;
                bytes = try std.math.mul(u64, try count(shape.array.items[0]), try count(shape.array.items[1]));
            }
            const add_b = if (share == .part) bytes / world else bytes;
            if (exp_id) |eid| {
                saw_expert = true;
                max_expert_id = @max(max_expert_id, eid);
                expert_total = try std.math.add(u64, expert_total, add_b);
            } else {
                total = try std.math.add(u64, total, add_b);
            }
        }
    }
    if (saw_expert and world == 1 and offload_mod.enabled()) {
        const cfg = offload_mod.readConfig() catch offload_mod.Config{};
        const n_experts: u64 = @max(1, max_expert_id + 1);
        const resident_slots: u64 = switch (cfg.lines) {
            .fixed => |n| @min(@as(u64, n) + cfg.scratch_slots, n_experts),
            .fit => @min(@as(u64, offload_mod.min_cache_slots) + cfg.scratch_slots, n_experts),
        };
        const scaled = (expert_total * resident_slots + n_experts - 1) / n_experts;
        return std.math.add(u64, total, scaled);
    }
    return std.math.add(u64, total, expert_total);
}

/// headerBytes over parsed records (a FITQ header's or a converter's plan): what the engine's admission will count.
pub fn recordsBytes(records: []const core.fitq.Record) !u64 {
    var total: u64 = 0;
    for (records) |r| {
        if (wt.hostOnly(r.name)) continue;
        const expand = r.code != null and attentionPlane(r.name, r.code.?.name());
        for (r.refs) |p| {
            const bytes = if (expand and std.mem.eql(u8, p.name, "streams")) try std.math.mul(u64, r.dim(0), r.dim(1)) else p.nbytes;
            total = try std.math.add(u64, total, bytes);
        }
    }
    return total;
}

fn count(v: std.json.Value) !u64 {
    if (v != .integer or v.integer < 0) return error.BadFieldType;
    return @intCast(v.integer);
}

test "FITQ device bytes: parts summed, the n-gram table and MTP left on the host, int8 rows at their stored bytes" {
    const text =
        \\{"format":"FITQ","meta":{},"tensors":{
        \\"model.language_model.embed_tokens.weight":{"kind":"int8row","shape":[4,8],"parts":{"scale":[0,8],"u8":[64,32]}},
        \\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"kind":"exact","shape":[9,4],"parts":{"data":[128,72]}},
        \\"model.language_model.norm.weight":{"kind":"exact","shape":[8],"parts":{"data":[256,16]}},
        \\"mtp.fc.weight":{"kind":"packed","shape":[16,16],"parts":{"streams":[320,96],"s_row":[448,32]}},
        \\"lm_head.weight":{"kind":"plain8","shape":[16,16],"parts":{"u8":[512,256],"s_row":[768,32]}}},"version":1}
    ;
    try std.testing.expectEqual(@as(u64, 8 + 32 + 16 + 256 + 32), try headerBytes(std.testing.allocator, text));
}

test "FITQ device bytes at two ranks: each rank its experts (and their own signs), half of each cut record, the rest whole" {
    const text =
        \\{"format":"FITQ","meta":{},"tensors":{
        \\"model.language_model.embed_tokens.weight":{"kind":"int8row","shape":[4,8],"parts":{"scale":[0,8],"u8":[64,32]}},
        \\"model.language_model.layers.0.mlp.experts.0.gate_up":{"kind":"packed","shape":[32,16],"parts":{"streams":[0,100],"s_row":[0,64]}},
        \\"model.language_model.layers.0.mlp.experts.1.gate_up":{"kind":"packed","shape":[32,16],"parts":{"streams":[0,60],"s_row":[0,64]}},
        \\"model.language_model.layers.0.mlp.experts.10.down":{"kind":"plain8","shape":[16,32],"parts":{"u8":[0,24],"s_row":[0,32]}},
        \\"L0.in.mlp.experts.1.down":{"kind":"signs","shape":[32],"parts":{"bits":[0,4]}},
        \\"L0.in.mlp.experts.gate_up":{"kind":"signs","shape":[16],"parts":{"bits":[0,8]}},
        \\"model.language_model.layers.0.linear_attn.in_proj_qkv.weight":{"kind":"plain8","shape":[64,16],"parts":{"u8":[0,1024],"s_row":[0,128],"out_signs":[0,8]}},
        \\"model.language_model.layers.0.linear_attn.conv1d.weight":{"kind":"exact","shape":[64,1,4],"parts":{"data":[0,512]}},
        \\"model.language_model.layers.0.linear_attn.out_proj.weight":{"kind":"plain8","shape":[16,32],"parts":{"u8":[0,512],"s_row":[0,32]}},
        \\"model.language_model.layers.3.self_attn.k_proj.weight":{"kind":"exact","shape":[2,16],"parts":{"data":[0,64]}},
        \\"model.language_model.layers.0.mlp.shared_expert.down_proj.weight":{"kind":"exact","shape":[8,4],"parts":{"data":[0,64]}},
        \\"lm_head.weight":{"kind":"plain8","shape":[16,16],"parts":{"u8":[512,256],"s_row":[768,32]}}},"version":1}
    ;
    const a = std.testing.allocator;
    const copied: u64 = 8 + 32 + 8 + 512 + 32; // embedding, the layer's gate_up signs, out_proj
    const cut: u64 = 1024 + 128 + 8 + 512 + 64 + 64 + 256 + 32; // qkv, conv, k, shared down, head
    try std.testing.expectEqual(copied + cut + 164 + 124 + 4 + 56, try headerBytes(a, text));
    // rank 0: experts 0 and 10; rank 1: expert 1 and its down signs
    try std.testing.expectEqual(copied + cut / 2 + 164 + 56, try headerRankBytesMode(a, text, 2, 0, .cols));
    try std.testing.expectEqual(copied + cut / 2 + 124 + 4, try headerRankBytesMode(a, text, 2, 1, .cols));
    // layers: layer 0's whole shared down (64) on rank 0, none on rank 1; the rest of the cut records halved
    try std.testing.expectEqual(copied + (cut - 64) / 2 + 64 + 164 + 56, try headerRankBytesMode(a, text, 2, 0, .layers));
    try std.testing.expectEqual(copied + (cut - 64) / 2 + 124 + 4, try headerRankBytesMode(a, text, 2, 1, .layers));
    try std.testing.expectError(error.BadRank, headerRankBytes(a, text, 2, 2));
    try std.testing.expectEqual(@as(?usize, 10), expertOf("model.language_model.layers.0.mlp.experts.10.down"));
    try std.testing.expectEqual(@as(?usize, 7), expertOf("L3.in.mlp.experts.7.down"));
    try std.testing.expectEqual(@as(?usize, null), expertOf("L3.in.mlp.experts.gate_up"));
    try std.testing.expectEqual(@as(?usize, null), expertOf("model.language_model.layers.0.mlp.shared_expert.down_proj.weight"));
}

fn bytesOf(share: Share) u64 {
    return switch (share) {
        .whole => 100,
        .part => 50,
        .none => 0,
    };
}

test "FITQ device bytes at two ranks: the shared expert's records follow TF_FLASHNEXT_TP2_SHARED's plan" {
    const gate = ".mlp.shared_expert.gate_proj.weight";
    const up = ".mlp.shared_expert.up_proj.weight";
    const down = ".mlp.shared_expert.down_proj.weight";
    const layers = [_][]const u8{ "model.language_model.layers.0", "model.language_model.layers.1", "model.language_model.layers.46", "model.language_model.layers.47" };
    var names: [4][3][160]u8 = undefined;
    var total_count: usize = 0;
    for (std.enums.values(plan.Mode)) |mode| {
        // per record, bytes summed over the two ranks (a record of 100 bytes): what the cards hold of it together
        var sums: [3]u64 = .{ 0, 0, 0 };
        for (layers, 0..) |l, i| for ([_][]const u8{ gate, up, down }, 0..) |suffix, j| {
            const name = try std.fmt.bufPrint(&names[i][j], "{s}{s}", .{ l, suffix });
            var both: u64 = 0;
            for (0..2) |rank| both += bytesOf(shareOfMode(name, 2, rank, mode));
            sums[j] += both;
            total_count += 1;
        };
        // gate and up: copied (200) under cols, held once (100) by every other mode; the down: once in all
        const want_gu: u64 = if (mode == .cols) 200 * layers.len else 100 * layers.len;
        try std.testing.expectEqual(want_gu, sums[0]);
        try std.testing.expectEqual(want_gu, sums[1]);
        try std.testing.expectEqual(@as(u64, 100 * layers.len), sums[2]);
    }
    try std.testing.expectEqual(@as(usize, 4 * 4 * 3), total_count); // nothing vacuous: 4 modes x 4 layers x 3 records
    // layers: parity by layer; rank0: all on rank 0; one card: whole
    try std.testing.expectEqual(Share.whole, shareOfMode(layers[0] ++ gate, 2, 0, .layers));
    try std.testing.expectEqual(Share.none, shareOfMode(layers[0] ++ gate, 2, 1, .layers));
    try std.testing.expectEqual(Share.none, shareOfMode(layers[1] ++ down, 2, 0, .layers));
    try std.testing.expectEqual(Share.whole, shareOfMode(layers[3] ++ down, 2, 1, .layers));
    try std.testing.expectEqual(Share.none, shareOfMode(layers[1] ++ up, 2, 1, .rank0));
    try std.testing.expectEqual(Share.whole, shareOfMode(layers[1] ++ up, 1, 0, .layers));
    // the router's shared gate and the other records are not the shared expert's
    try std.testing.expectEqual(Share.whole, shareOfMode("model.language_model.layers.0.mlp.shared_expert_gate.weight", 2, 1, .layers));
}

test "FITQ header vision probe distinguishes bundled vision towers from --vision omit packs" {
    const omit =
        \\{"format":"FITQ","meta":{},"tensors":{
        \\"model.language_model.norm.weight":{"kind":"exact","shape":[2048],"parts":{"data":[0,4096]}}},"version":1}
    ;
    const hf =
        \\{"format":"FITQ","meta":{},"tensors":{
        \\"model.visual.patch_embed.proj.weight":{"kind":"exact","shape":[1152,3,2,16,16],"parts":{"data":[0,3538944]}}},"version":1}
    ;
    const mlx =
        \\{"format":"FITQ","meta":{},"tensors":{
        \\"vision_tower.patch_embed.proj.weight":{"kind":"exact","shape":[1152,2,16,16,3],"parts":{"data":[0,3538944]}}},"version":1}
    ;
    try std.testing.expect(!try headerHasVision(std.testing.allocator, omit));
    try std.testing.expect(try headerHasVision(std.testing.allocator, hf));
    try std.testing.expect(try headerHasVision(std.testing.allocator, mlx));
}
