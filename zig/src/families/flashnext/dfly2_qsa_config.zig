//! Validate a DFly2-QSA drafter config against the served Qwen4-35B-A3B (`qwen4_moe`) target.
//! Opt-in BF16 path first: zero persistent drafter KV, strict fail-closed layout checks.
const std = @import("std");
const core = @import("core");
const wt = @import("cuda_prompt_wt.zig");
const roles = @import("fitq_roles.zig");
const fitq_read = @import("dfly2_qsa_fitq_read.zig");

/// Target Qwen4-35B-A3B (`qwen4_moe`) QSA layer indices (0-based out of 40 layers, interval 4).
pub const qsa_layers = [10]u32{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39 };

/// Canonical upper-five QSA target layers paired 1-to-1 with DFly2-QSA draft layers 0..4.
pub const upper_qsa = [5]u32{ 23, 27, 31, 35, 39 };

/// Corresponding 0-based attention cache indices (`ai = (layer - 3) / 4`) inside `Seq.kc`/`Seq.vc`.
pub const upper_qsa_ai = [5]usize{ 5, 6, 7, 8, 9 };

/// Maximum target QSA context indices per anchor (`indexer_budget + compress_ratio - 1 = 2048 + 3`).
pub const max_selected: usize = wt.index_top * wt.index_ratio + (wt.index_ratio - 1);

pub const DrafterKind = enum {
    dflash2,
    dfly2_qsa,
};

pub const Config = struct {
    hidden: u32 = @intCast(roles.qwen4_moe.hidden), // 2048
    intermediate: u32 = 6144,
    layers: u32 = 5,
    heads: u32 = @intCast(roles.qwen4_moe.q_heads), // 16
    kv_heads: u32 = @intCast(roles.qwen4_moe.kv_heads), // 2
    head_dim: u32 = @intCast(roles.qwen4_moe.head_dim), // 256
    vocab: u32 = @intCast(roles.qwen4_moe.vocab), // 248320
    block_size: u32 = 8,
    mask_token_id: u32 = 248077,
    qsa_layers: [5]u32 = upper_qsa,
    rms_norm_eps: f32 = 1e-6,
    partial_rotary_factor: f32 = 0.25,
    rope_theta: f32 = 10_000_000.0,
    mrope_interleaved: bool = true,
    mrope_section: [3]u32 = .{ 11, 11, 10 },
    causal_draft_attention: bool = false,
    use_output_gate: bool = true,
    enable_mtp_fusion: bool = true,
    enable_hidden_correction: bool = true,
    hidden_correction_intermediate_size: u32 = 2048,
    enable_attentive_correction: bool = true,
    enable_confidence_head: bool = true,

    pub fn numProposals(c: Config) usize {
        return @as(usize, c.block_size) - 1;
    }

    pub fn queryWidth(c: Config) usize {
        return @as(usize, c.heads) * c.head_dim;
    }

    pub fn qProjWidth(c: Config) usize {
        return c.queryWidth() * (if (c.use_output_gate) @as(usize, 2) else 1);
    }

    pub fn kvWidth(c: Config) usize {
        return @as(usize, c.kv_heads) * c.head_dim;
    }

    pub fn fusedQkvWidth(c: Config) usize {
        return c.qProjWidth() + 2 * c.kvWidth();
    }

    pub fn rotaryHalf(c: Config) usize {
        const rot_dim: usize = @intFromFloat(@round(@as(f64, @floatFromInt(c.head_dim)) * c.partial_rotary_factor));
        return rot_dim / 2;
    }

    /// Map draft layer `li` (0..4) to target QSA cache index `ai` (5..9).
    pub fn targetAttnIndex(c: Config, li: usize) usize {
        std.debug.assert(li < c.qsa_layers.len);
        return (c.qsa_layers[li] - 3) / 4;
    }
};

pub const Refusal = error{
    DFly2QSASchema,
    DFly2QSAShape,
    DFly2QSABadLayerMap,
    DFly2QSAAttention,
    DFly2QSACorrection,
    DFly2QSAClipThreshold,
    DFly2QSAFitqOptIn,
    DFly2QSAVerifyGraphOptIn,
    DFly2QSAHeadProfOptIn,
    DFly2QSAHcGuqFusedOptIn,
    DFly2QSAAdaptiveOptIn,
    DFly2QSADraftGraphOptIn,
};

fn asObject(v: ?std.json.Value) Refusal!std.json.ObjectMap {
    const x = v orelse return error.DFly2QSASchema;
    return if (x == .object) x.object else error.DFly2QSASchema;
}

fn readU32(o: std.json.ObjectMap, name: []const u8) Refusal!u32 {
    const v = o.get(name) orelse return error.DFly2QSASchema;
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return error.DFly2QSASchema;
    return @intCast(v.integer);
}

fn readBool(o: std.json.ObjectMap, name: []const u8) Refusal!bool {
    const v = o.get(name) orelse return error.DFly2QSASchema;
    return if (v == .bool) v.bool else error.DFly2QSASchema;
}

fn readF64(o: std.json.ObjectMap, name: []const u8) Refusal!f64 {
    const v = o.get(name) orelse return error.DFly2QSASchema;
    return switch (v) {
        .integer => |n| @floatFromInt(n),
        .float => |n| n,
        else => error.DFly2QSASchema,
    };
}

fn approxEq(a: f64, b: f64, rel: f64) bool {
    return std.math.isFinite(a) and @abs(a - b) <= rel * @max(1.0, @abs(b));
}

/// Detect whether `dir/config.json` names a `DFly2QSADraftModel` or a legacy `DFlash2DraftModel`.
/// Any unrecognized architecture defaults to `.dflash2` so legacy validation produces its own refusal.
pub fn detectKindFromJson(gpa: std.mem.Allocator, raw: []const u8) !DrafterKind {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, raw, .{}) catch return .dflash2;
    defer parsed.deinit();
    if (parsed.value != .object) return .dflash2;
    const o = parsed.value.object;
    if (o.get("dfly2_qsa_config") != null) return .dfly2_qsa;
    if (o.get("architectures")) |arch| {
        if (arch == .array and arch.array.items.len == 1 and arch.array.items[0] == .string) {
            if (std.mem.eql(u8, arch.array.items[0].string, "DFly2QSADraftModel")) return .dfly2_qsa;
        }
    }
    if (o.get("model_type")) |mt| {
        if (mt == .string and std.mem.eql(u8, mt.string, "dfly2_qsa")) return .dfly2_qsa;
    }
    return .dflash2;
}

fn isDirPath(io: std.Io, path: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, path, .{}) catch return false;
    d.close(io);
    return true;
}

/// Read `dir/config.json` and/or FITQ 1.0 header metadata (`meta.drafter.schema` / `meta.drafter.source.config`)
/// to classify the drafter family without loading weights.
/// Supports both folder checkpoints with `config.json` and FITQ drafter converter outputs (`drafter.fitq`
/// folders without `config.json` or direct `.fitq` file paths). Fails closed on corrupt `.fitq` headers.
pub fn detectKind(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !DrafterKind {
    const is_dir = isDirPath(io, dir);
    var cfg_kind: DrafterKind = .dflash2;
    if (is_dir) {
        const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(path);
        if (std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(256 << 10))) |raw| {
            defer gpa.free(raw);
            cfg_kind = try detectKindFromJson(gpa, raw);
            if (cfg_kind == .dfly2_qsa) return .dfly2_qsa;
        } else |_| {}
    }

    const is_fitq_file = !is_dir and std.mem.endsWith(u8, dir, core.fitq.file_extension);
    const has_fitq = if (is_fitq_file) true else if (is_dir) try core.fitq.present(io, dir) else false;
    if (has_fitq) {
        var why: core.fitq.Why = .{};
        var hdr = core.fitq.Header.read(gpa, io, dir, &why) catch |err| {
            std.log.err("dfly2-qsa: failed to read FITQ header at {s}: {s}", .{ dir, why.text() });
            return err;
        };
        defer hdr.deinit();
        if (fitq_read.isDfly2QsaFitqMeta(hdr.head.meta)) return .dfly2_qsa;
    }
    return cfg_kind;
}

/// Load and strictly validate `Config` for a resolved DFly2-QSA checkpoint path.
/// - BF16 (`is_fitq == false`): requires and validates `dir/config.json`.
/// - FITQ (`is_fitq == true`): validates `meta.drafter.source.config` embedded by the FITQ drafter converter
///   and ALSO validates `dir/config.json` when present on disk; fails closed if neither carries a valid config.
pub fn loadConfigForCheckpoint(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, is_fitq: bool) !Config {
    if (!is_fitq) {
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        const cfg_raw = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(256 << 10)) catch
            return error.DFly2QSASchema;
        defer gpa.free(cfg_raw);
        return parse(gpa, cfg_raw);
    }

    var why: core.fitq.Why = .{};
    var hdr = core.fitq.Header.read(gpa, io, dir, &why) catch |err| {
        std.log.err("dfly2-qsa: failed to read FITQ header at {s}: {s}", .{ dir, why.text() });
        return err;
    };
    defer hdr.deinit();
    const embedded = fitq_read.embeddedConfigSlice(hdr.head.meta, hdr.head.text);

    if (isDirPath(io, dir)) {
        const cfg_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(cfg_path);
        if (std.Io.Dir.cwd().readFileAlloc(io, cfg_path, gpa, .limited(256 << 10))) |disk_raw| {
            defer gpa.free(disk_raw);
            const disk_cfg = try parse(gpa, disk_raw);
            if (embedded) |emb_raw| {
                _ = try parse(gpa, emb_raw);
            }
            return disk_cfg;
        } else |_| {}
    }

    const emb_raw = embedded orelse {
        std.log.err("dfly2-qsa: FITQ drafter at {s} has neither config.json nor non-empty meta.drafter.source.config", .{dir});
        return error.DFly2QSASchema;
    };
    return parse(gpa, emb_raw);
}

/// Parse and strictly validate a DFly2-QSA `config.json` against the supported Qwen4-35B-A3B layout.
/// Accepts top-level fields or a nested `dfly2_qsa_config` sub-object mirroring `DFly2QSAConfig`.
pub fn parse(gpa: std.mem.Allocator, raw: []const u8) !Config {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
    defer parsed.deinit();
    const root = try asObject(parsed.value);

    const arch = root.get("architectures") orelse return error.DFly2QSASchema;
    if (arch != .array or arch.array.items.len != 1 or arch.array.items[0] != .string or
        !std.mem.eql(u8, arch.array.items[0].string, "DFly2QSADraftModel"))
        return error.DFly2QSASchema;

    const cfg_obj = if (root.get("dfly2_qsa_config")) |sub| try asObject(sub) else root;
    const want: Config = .{};

    // Core geometry (fail closed on any mismatch).
    if (try readU32(cfg_obj, "hidden_size") != want.hidden) return error.DFly2QSAShape;
    if (try readU32(cfg_obj, "intermediate_size") != want.intermediate) return error.DFly2QSAShape;
    if (try readU32(cfg_obj, "num_hidden_layers") != want.layers) return error.DFly2QSAShape;
    if (try readU32(cfg_obj, "num_attention_heads") != want.heads) return error.DFly2QSAShape;
    if (try readU32(cfg_obj, "num_key_value_heads") != want.kv_heads) return error.DFly2QSAShape;
    if (try readU32(cfg_obj, "head_dim") != want.head_dim) return error.DFly2QSAShape;
    if (try readU32(cfg_obj, "vocab_size") != want.vocab) return error.DFly2QSAShape;
    if (try readU32(cfg_obj, "block_size") != want.block_size) return error.DFly2QSAShape;
    if (try readU32(cfg_obj, "mask_token_id") != want.mask_token_id) return error.DFly2QSAShape;

    // Layer mapping: strictly UPPER_QSA = (23, 27, 31, 35, 39) in ascending order.
    const ql = cfg_obj.get("qsa_layers") orelse return error.DFly2QSABadLayerMap;
    if (ql != .array or ql.array.items.len != want.qsa_layers.len) return error.DFly2QSABadLayerMap;
    for (ql.array.items, want.qsa_layers) |item, expected_layer| {
        if (item != .integer or item.integer != expected_layer) return error.DFly2QSABadLayerMap;
    }

    // Attention & RoPE invariants.
    if (!approxEq(try readF64(cfg_obj, "rms_norm_eps"), want.rms_norm_eps, 1e-4)) return error.DFly2QSAAttention;
    if (!approxEq(try readF64(cfg_obj, "partial_rotary_factor"), want.partial_rotary_factor, 1e-6)) return error.DFly2QSAAttention;
    if (!approxEq(try readF64(cfg_obj, "rope_theta"), want.rope_theta, 1e-6)) return error.DFly2QSAAttention;
    if (try readBool(cfg_obj, "causal_draft_attention") != want.causal_draft_attention) return error.DFly2QSAAttention;
    if (try readBool(cfg_obj, "use_output_gate") != want.use_output_gate) return error.DFly2QSAAttention;
    if (cfg_obj.get("mrope_interleaved")) |mi| {
        if (mi != .bool or mi.bool != want.mrope_interleaved) return error.DFly2QSAAttention;
    }
    if (cfg_obj.get("mrope_section")) |ms| {
        if (ms != .array or ms.array.items.len != 3) return error.DFly2QSAAttention;
        for (ms.array.items, want.mrope_section) |item, expected_sec| {
            if (item != .integer or item.integer != expected_sec) return error.DFly2QSAAttention;
        }
    }

    // Fusion, HiddenStatesCorrectionQSA, and D0c ConfidenceHead invariants.
    if (try readBool(cfg_obj, "enable_mtp_fusion") != want.enable_mtp_fusion) return error.DFly2QSACorrection;
    if (try readBool(cfg_obj, "enable_hidden_correction") != want.enable_hidden_correction) return error.DFly2QSACorrection;
    if (try readBool(cfg_obj, "enable_attentive_correction") != want.enable_attentive_correction) return error.DFly2QSACorrection;
    if (try readBool(cfg_obj, "enable_confidence_head") != want.enable_confidence_head) return error.DFly2QSACorrection;
    if (cfg_obj.get("hidden_correction_intermediate_size")) |hci| {
        if (hci != .null) {
            if (hci != .integer or hci.integer != want.hidden_correction_intermediate_size) return error.DFly2QSACorrection;
        }
    }

    return want;
}

/// Optional D0c dynamic tail clipping threshold (`TF_DFLY2_CONF_CLIP`).
/// Strictly disabled (null) by default; accepts empty/"0"/"off"/"false" as disabled, or float in (0, 1).
pub fn parseClipThreshold(raw: ?[]const u8) Refusal!?f32 {
    const text = raw orelse return null;
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0 or std.ascii.eqlIgnoreCase(trimmed, "off") or std.ascii.eqlIgnoreCase(trimmed, "false")) return null;
    const v = std.fmt.parseFloat(f64, trimmed) catch return error.DFly2QSAClipThreshold;
    if (!std.math.isFinite(v) or v < 0.0 or v >= 1.0) return error.DFly2QSAClipThreshold;
    if (v == 0.0) return null;
    return @floatCast(v);
}

pub fn clipThresholdFromEnv() Refusal!?f32 {
    const raw = std.c.getenv("TF_DFLY2_CONF_CLIP") orelse return null;
    return parseClipThreshold(std.mem.span(raw));
}

/// Optional cumulative / expected-rate tail clipping (`TF_DFLY2_CUM_CLIP`).
/// Disabled (null) by default. Positive `c in (0, 1)`: stop when `cum_j < c`.
/// Negative `-rc in (-1, 0)`: expected-rate optimal stopping `cum_j >= rc * exp_prev / (1 + rc * j)`.
pub fn parseCumClip(raw: ?[]const u8) Refusal!?f32 {
    const text = raw orelse return null;
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0 or std.ascii.eqlIgnoreCase(trimmed, "off") or std.ascii.eqlIgnoreCase(trimmed, "false")) return null;
    const v = std.fmt.parseFloat(f64, trimmed) catch return error.DFly2QSAClipThreshold;
    if (!std.math.isFinite(v) or v <= -1.0 or v >= 1.0) return error.DFly2QSAClipThreshold;
    if (v == 0.0) return null;
    return @floatCast(v);
}

pub fn cumClipFromEnv() Refusal!?f32 {
    const raw = std.c.getenv("TF_DFLY2_CUM_CLIP") orelse return null;
    return parseCumClip(std.mem.span(raw));
}

/// Optional Markov correlated-survival lift `alpha` in `[0, 1]` (`TF_DFLY2_SURV_ALPHA`).
/// `p_cond_j = p_j + alpha * (1 - p_j) * p_{j-1}` for `j >= 1`.
pub fn parseSurvAlpha(raw: ?[]const u8) Refusal!?f32 {
    const text = raw orelse return null;
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0 or std.ascii.eqlIgnoreCase(trimmed, "off") or std.ascii.eqlIgnoreCase(trimmed, "false")) return null;
    const v = std.fmt.parseFloat(f64, trimmed) catch return error.DFly2QSAClipThreshold;
    if (!std.math.isFinite(v) or v < 0.0 or v > 1.0) return error.DFly2QSAClipThreshold;
    return @floatCast(v);
}

pub fn survAlphaFromEnv() Refusal!?f32 {
    const raw = std.c.getenv("TF_DFLY2_SURV_ALPHA") orelse return null;
    return parseSurvAlpha(std.mem.span(raw));
}

/// FITQ 1.0 DFly2-QSA checkpoint mode (`TF_DFLY2_FITQ`, default AUTO: loads `.fitq` when present,
/// BF16 `.safetensors` otherwise; explicit `1`/`on`/`true` requires FITQ, `0`/`off`/`false` requires BF16).
pub fn parseFitqMode(raw: ?[]const u8) Refusal!?bool {
    const text = raw orelse return null;
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0 or std.ascii.eqlIgnoreCase(trimmed, "auto")) return null;
    if (std.mem.eql(u8, trimmed, "0") or
        std.ascii.eqlIgnoreCase(trimmed, "off") or
        std.ascii.eqlIgnoreCase(trimmed, "false"))
        return false;
    if (std.mem.eql(u8, trimmed, "1") or
        std.ascii.eqlIgnoreCase(trimmed, "on") or
        std.ascii.eqlIgnoreCase(trimmed, "true"))
        return true;
    return error.DFly2QSAFitqOptIn;
}

pub fn fitqMode() Refusal!?bool {
    const raw = std.c.getenv("TF_DFLY2_FITQ") orelse return null;
    return parseFitqMode(std.mem.span(raw));
}

fn parseBoolDefault(raw: ?[]const u8, default_val: bool, comptime err: Refusal) Refusal!bool {
    const text = raw orelse return default_val;
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0) return default_val;
    if (std.mem.eql(u8, trimmed, "0") or
        std.ascii.eqlIgnoreCase(trimmed, "off") or
        std.ascii.eqlIgnoreCase(trimmed, "false"))
        return false;
    if (std.mem.eql(u8, trimmed, "1") or
        std.ascii.eqlIgnoreCase(trimmed, "on") or
        std.ascii.eqlIgnoreCase(trimmed, "true"))
        return true;
    return err;
}

pub fn parseFitqOptIn(raw: ?[]const u8) Refusal!bool {
    return parseBoolDefault(raw, true, error.DFly2QSAFitqOptIn);
}

pub fn fitqEnabled() Refusal!bool {
    const raw = std.c.getenv("TF_DFLY2_FITQ") orelse return true;
    return parseFitqOptIn(std.mem.span(raw));
}

/// Optional per-request DFly2-QSA acceptance/clip telemetry log (`TF_DFLY2_LOG=1`, default OFF).
pub fn logEnabled() bool {
    const raw = std.c.getenv("TF_DFLY2_LOG") orelse return false;
    const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return std.mem.eql(u8, txt, "1") or std.ascii.eqlIgnoreCase(txt, "true");
}

/// Optional path for dumping full BF16 target logits on aligned committed prefix rows (`TF_DFLY2_COMMITTED_LOGITS_PATH`).
/// Strictly OFF (null) by default; used for exact KL=0.0 parity checks against plain decode.
pub fn committedLogitsPath() ?[]const u8 {
    const raw = std.c.getenv("TF_DFLY2_COMMITTED_LOGITS_PATH") orelse return null;
    const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return if (txt.len == 0) null else txt;
}

/// Optional path for appending per-round `acceptance_round` JSONL records (`TF_DFLY2_ACCEPT_LOG_PATH`, default OFF).
/// Aligns with `dfly2-qsa-trace/v1` acceptance contract (`proposed_tokens`, `accepted_tokens`, `slot_survived`).
pub fn acceptLogPath() ?[]const u8 {
    const raw = std.c.getenv("TF_DFLY2_ACCEPT_LOG_PATH") orelse return null;
    const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    return if (txt.len == 0) null else txt;
}

/// Split-K warp-cooperative / MMA GQA path (`TF_DFLY2_GQA_SPLIT`, default ON; set `0`/`off`/`false` to disable).
pub fn gqaSplitEnabled() bool {
    const raw = std.c.getenv("TF_DFLY2_GQA_SPLIT") orelse return true;
    const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
    if (txt.len == 0) return true;
    return !(std.mem.eql(u8, txt, "0") or std.ascii.eqlIgnoreCase(txt, "off") or std.ascii.eqlIgnoreCase(txt, "false"));
}

/// DFly2-QSA warm-verify CUDA graph replay (`TF_DFLY2_VERIFY_GRAPH`, default ON; set `0`/`off`/`false` to disable).
/// Refuses unrecognized values fail-closed.
pub fn parseVerifyGraphOptIn(raw: ?[]const u8) Refusal!bool {
    return parseBoolDefault(raw, true, error.DFly2QSAVerifyGraphOptIn);
}

pub fn verifyGraphEnabled() Refusal!bool {
    const raw = std.c.getenv("TF_DFLY2_VERIFY_GRAPH") orelse return true;
    return parseVerifyGraphOptIn(std.mem.span(raw));
}

/// Explicit opt-in gate for per-sub-stage `draft_heads` GPU+host breakdown instrumentation
/// (`TF_DFLY2_HEAD_PROF=1`, strictly OFF by default; requires `TF_DFLY2_STAGE_PROF_PATH` for output).
pub fn parseHeadProfOptIn(raw: ?[]const u8) Refusal!bool {
    return parseBoolDefault(raw, false, error.DFly2QSAHeadProfOptIn);
}

pub fn headProfEnabled() Refusal!bool {
    const raw = std.c.getenv("TF_DFLY2_HEAD_PROF") orelse return false;
    return parseHeadProfOptIn(std.mem.span(raw));
}

/// Exact fused FITQ `t6` hidden-correction `guq` split-input rotation + 3-segment multi-output GEMV dispatch
/// (`TF_DFLY2_HC_GUQ_FUSED`, default ON; set `0`/`off`/`false` to disable). Refuses unrecognized tokens fail-closed.
pub fn parseHcGuqFusedOptIn(raw: ?[]const u8) Refusal!bool {
    return parseBoolDefault(raw, true, error.DFly2QSAHcGuqFusedOptIn);
}

pub fn hcGuqFusedEnabled() Refusal!bool {
    const raw = std.c.getenv("TF_DFLY2_HC_GUQ_FUSED") orelse return true;
    return parseHcGuqFusedOptIn(std.mem.span(raw));
}

/// Regime-gated adaptive policy (`TF_DFLY2_ADAPTIVE`, default ON; set `0`/`off`/`false` to disable).
pub fn parseAdaptiveOptIn(raw: ?[]const u8) Refusal!bool {
    return parseBoolDefault(raw, true, error.DFly2QSAAdaptiveOptIn);
}

pub fn adaptiveEnabled() Refusal!bool {
    const raw = std.c.getenv("TF_DFLY2_ADAPTIVE") orelse return true;
    return parseAdaptiveOptIn(std.mem.span(raw));
}

/// DFly2-QSA draft CUDA graph (`TF_DFLY2_DRAFT_GRAPH`, default AUTO/ON when FITQ + int4_head present; `0`/`off` disables).
pub fn parseDraftGraphOptIn(raw: ?[]const u8) Refusal!?bool {
    const text = raw orelse return null;
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0 or std.ascii.eqlIgnoreCase(trimmed, "auto")) return null;
    if (std.mem.eql(u8, trimmed, "0") or std.ascii.eqlIgnoreCase(trimmed, "off") or std.ascii.eqlIgnoreCase(trimmed, "false")) return false;
    if (std.mem.eql(u8, trimmed, "1") or std.ascii.eqlIgnoreCase(trimmed, "on") or std.ascii.eqlIgnoreCase(trimmed, "true")) return true;
    return error.DFly2QSADraftGraphOptIn;
}

pub fn draftGraphMode() Refusal!?bool {
    const raw = std.c.getenv("TF_DFLY2_DRAFT_GRAPH") orelse return null;
    return parseDraftGraphOptIn(std.mem.span(raw));
}

/// Regime-gated adaptive policy (Concurrency x Context x Online tau_ema).
/// Drives per-round expected-rate `cum_clip` (-rc) and `max_k` via device `DraftMeta` with zero
/// CUDA graph recapture thrash and zero host sync. All thresholds are env-overridable for ablation.
pub const AdaptiveDecision = struct {
    cum_clip: f32,
    max_k: usize,
    surv_alpha: f32,
};

pub const RegimePolicy = struct {
    rc_c1_lo: f32 = 0.078,
    rc_c1_hi: f32 = 0.025,
    ctx_boost: f32 = 0.030,
    rc_c4_lo: f32 = 0.095,
    rc_c4_hi: f32 = 0.045,
    k_c4: usize = 4,
    rc_c8_lo: f32 = 0.085,
    rc_c8_hi: f32 = 0.040,
    k_c8: usize = 4,
    rc_c16_lo: f32 = 0.120,
    rc_c16_hi: f32 = 0.065,
    k_c16: usize = 4,
    k_c1_lo: usize = 7,
    k_c1_hi: usize = 7,
    surv_alpha_c1: f32 = 0.40,
    surv_alpha_batch: f32 = 0.15,

    fn envF32(name: [*:0]const u8, def: f32) f32 {
        const raw = std.c.getenv(name) orelse return def;
        const v = std.fmt.parseFloat(f32, std.mem.trim(u8, std.mem.span(raw), " \t\r\n")) catch return def;
        return if (std.math.isFinite(v) and v >= 0.0 and v <= 1.0) v else def;
    }

    fn envK(name: [*:0]const u8, def: usize) usize {
        const raw = std.c.getenv(name) orelse return def;
        const v = std.fmt.parseInt(usize, std.mem.trim(u8, std.mem.span(raw), " \t\r\n"), 10) catch return def;
        return @max(@as(usize, 1), @min(v, 7));
    }

    /// SM-aware defaults: wide-SM GPUs (`sms == 0` or `sms > 96`, e.g. PRO 6000 / 5090) keep
    /// wide-SM concurrency caps (`k_c8=4, k_c16=4`); narrow/mid-SM GPUs (`0 < sms <= 96`, e.g.
    /// 82-SM PRO 4500 / GB10) cap `k_c8=3, k_c16=3` to cut target MoE verify cost at high concurrency.
    pub fn defaultsForSms(sms: u32) RegimePolicy {
        if (sms > 0 and sms <= 96) {
            return .{
                .k_c8 = 3,
                .k_c16 = 3,
            };
        }
        return .{};
    }

    pub fn fromEnvForSms(sms: u32) RegimePolicy {
        const d = defaultsForSms(sms);
        const global_alpha = envF32("TF_DFLY2_SURV_ALPHA", -1.0);
        const def_c1_a = if (global_alpha >= 0.0) global_alpha else d.surv_alpha_c1;
        const def_b_a = if (global_alpha >= 0.0) global_alpha else d.surv_alpha_batch;
        return .{
            .rc_c1_lo = envF32("TF_DFLY2_ADAPT_RC_C1_LO", d.rc_c1_lo),
            .rc_c1_hi = envF32("TF_DFLY2_ADAPT_RC_C1_HI", d.rc_c1_hi),
            .ctx_boost = envF32("TF_DFLY2_ADAPT_CTX_BOOST", d.ctx_boost),
            .rc_c4_lo = envF32("TF_DFLY2_ADAPT_RC_C4_LO", d.rc_c4_lo),
            .rc_c4_hi = envF32("TF_DFLY2_ADAPT_RC_C4_HI", d.rc_c4_hi),
            .k_c4 = envK("TF_DFLY2_ADAPT_K_C4", d.k_c4),
            .rc_c8_lo = envF32("TF_DFLY2_ADAPT_RC_C8_LO", d.rc_c8_lo),
            .rc_c8_hi = envF32("TF_DFLY2_ADAPT_RC_C8_HI", d.rc_c8_hi),
            .k_c8 = envK("TF_DFLY2_ADAPT_K_C8", d.k_c8),
            .rc_c16_lo = envF32("TF_DFLY2_ADAPT_RC_C16_LO", d.rc_c16_lo),
            .rc_c16_hi = envF32("TF_DFLY2_ADAPT_RC_C16_HI", d.rc_c16_hi),
            .k_c16 = envK("TF_DFLY2_ADAPT_K_C16", d.k_c16),
            .k_c1_lo = envK("TF_DFLY2_ADAPT_K_C1_LO", d.k_c1_lo),
            .k_c1_hi = envK("TF_DFLY2_ADAPT_K_C1_HI", d.k_c1_hi),
            .surv_alpha_c1 = envF32("TF_DFLY2_ADAPT_SURV_ALPHA", def_c1_a),
            .surv_alpha_batch = envF32("TF_DFLY2_ADAPT_SURV_ALPHA_BATCH", def_b_a),
        };
    }

    pub fn fromEnv() RegimePolicy {
        return fromEnvForSms(0);
    }

    /// Concurrency-only graph capture depth for `B > 1` so each batch size captures exactly once.
    pub fn batchCapK(p: RegimePolicy, B: usize) usize {
        if (B <= 1) return p.k_c1_hi;
        if (B <= 4) return p.k_c4;
        if (B <= 8) return p.k_c8;
        return p.k_c16;
    }

    /// Compute expected-rate `cum_clip` (`-rc`), proposal depth `max_k`, and Markov correlated-survival
    /// lift `surv_alpha` from `(B, pos, tau_ema)`.
    pub fn decide(p: RegimePolicy, B: usize, pos: usize, tau_ema: f32) AdaptiveDecision {
        const tau_clamped: f32 = if (std.math.isFinite(tau_ema)) tau_ema else 3.2;
        const t: f32 = @max(@as(f32, 0.0), @min(@as(f32, 1.0), (tau_clamped - 2.2) / 2.2));
        if (B <= 1) {
            var rc = p.rc_c1_lo + t * (p.rc_c1_hi - p.rc_c1_lo);
            if (pos >= 16384 and tau_clamped < 2.65) rc += p.ctx_boost;
            const k: usize = if (tau_clamped >= 3.2) p.k_c1_hi else if (tau_clamped >= 2.4) @min(p.k_c1_hi, @max(p.k_c1_lo, 6)) else p.k_c1_lo;
            return .{ .cum_clip = -rc, .max_k = k, .surv_alpha = p.surv_alpha_c1 };
        }
        if (B <= 4) {
            const rc = p.rc_c4_lo + t * (p.rc_c4_hi - p.rc_c4_lo);
            return .{ .cum_clip = -rc, .max_k = p.k_c4, .surv_alpha = p.surv_alpha_batch };
        }
        if (B <= 8) {
            const rc = p.rc_c8_lo + t * (p.rc_c8_hi - p.rc_c8_lo);
            return .{ .cum_clip = -rc, .max_k = p.k_c8, .surv_alpha = p.surv_alpha_batch };
        }
        const rc = p.rc_c16_lo + t * (p.rc_c16_hi - p.rc_c16_lo);
        return .{ .cum_clip = -rc, .max_k = p.k_c16, .surv_alpha = p.surv_alpha_batch };
    }
};

/// Canonical JSON matching `adapters/dfly2_qsa_model.py:DFly2QSAConfig` for test fixtures & validation.
pub const canonical_config_json =
    \\{
    \\  "architectures": ["DFly2QSADraftModel"],
    \\  "model_type": "dfly2_qsa",
    \\  "hidden_size": 2048,
    \\  "intermediate_size": 6144,
    \\  "num_hidden_layers": 5,
    \\  "num_attention_heads": 16,
    \\  "num_key_value_heads": 2,
    \\  "head_dim": 256,
    \\  "vocab_size": 248320,
    \\  "block_size": 8,
    \\  "mask_token_id": 248077,
    \\  "qsa_layers": [23, 27, 31, 35, 39],
    \\  "rms_norm_eps": 1e-6,
    \\  "partial_rotary_factor": 0.25,
    \\  "rope_theta": 10000000.0,
    \\  "mrope_interleaved": true,
    \\  "mrope_section": [11, 11, 10],
    \\  "causal_draft_attention": false,
    \\  "use_output_gate": true,
    \\  "enable_mtp_fusion": true,
    \\  "enable_hidden_correction": true,
    \\  "hidden_correction_intermediate_size": 2048,
    \\  "enable_attentive_correction": true,
    \\  "enable_confidence_head": true
    \\}
;

test "dfly2_qsa_config: canonical Qwen4-35B-A3B UPPER_QSA config parses cleanly and maps ai=5..9" {
    const t = std.testing;
    try t.expectEqual(DrafterKind.dfly2_qsa, try detectKindFromJson(t.allocator, canonical_config_json));
    const cfg = try parse(t.allocator, canonical_config_json);
    try t.expectEqual(@as(usize, 7), cfg.numProposals());
    try t.expectEqual(@as(usize, 8192), cfg.qProjWidth());
    try t.expectEqual(@as(usize, 512), cfg.kvWidth());
    try t.expectEqual(@as(usize, 9216), cfg.fusedQkvWidth());
    try t.expectEqual(@as(usize, 32), cfg.rotaryHalf());
    for (0..5) |li| try t.expectEqual(upper_qsa_ai[li], cfg.targetAttnIndex(li));
    try t.expectEqual(@as(usize, 2051), max_selected);
}

test "dfly2_qsa_config: legacy DFlash2 config stays classified as dflash2" {
    const t = std.testing;
    const legacy = "{\"architectures\":[\"DFlash2DraftModel\"],\"model_type\":\"qwen3\",\"dflash_config\":{\"block_size\":8}}";
    try t.expectEqual(DrafterKind.dflash2, try detectKindFromJson(t.allocator, legacy));
}

test "dfly2_qsa_config: unsupported layer map, block size, causal trunk, and missing HC fail closed" {
    const t = std.testing;
    const Cases = [_]struct { needle: []const u8, repl: []const u8, err: Refusal }{
        .{ .needle = "[23, 27, 31, 35, 39]", .repl = "[7, 15, 23, 31, 39]", .err = error.DFly2QSABadLayerMap },
        .{ .needle = "[23, 27, 31, 35, 39]", .repl = "[19, 23, 27, 31, 35]", .err = error.DFly2QSABadLayerMap },
        .{ .needle = "\"block_size\": 8", .repl = "\"block_size\": 16", .err = error.DFly2QSAShape },
        .{ .needle = "\"hidden_size\": 2048", .repl = "\"hidden_size\": 2560", .err = error.DFly2QSAShape },
        .{ .needle = "\"causal_draft_attention\": false", .repl = "\"causal_draft_attention\": true", .err = error.DFly2QSAAttention },
        .{ .needle = "\"use_output_gate\": true", .repl = "\"use_output_gate\": false", .err = error.DFly2QSAAttention },
        .{ .needle = "\"enable_attentive_correction\": true", .repl = "\"enable_attentive_correction\": false", .err = error.DFly2QSACorrection },
        .{ .needle = "\"enable_hidden_correction\": true", .repl = "\"enable_hidden_correction\": false", .err = error.DFly2QSACorrection },
    };
    for (Cases) |c| {
        const mutated = try std.mem.replaceOwned(u8, t.allocator, canonical_config_json, c.needle, c.repl);
        defer t.allocator.free(mutated);
        try t.expectError(c.err, parse(t.allocator, mutated));
    }
}

test "dfly2_qsa_config: optional D0c clip threshold defaults off and refuses out-of-range values" {
    const t = std.testing;
    try t.expectEqual(@as(?f32, null), try parseClipThreshold(null));
    try t.expectEqual(@as(?f32, null), try parseClipThreshold(""));
    try t.expectEqual(@as(?f32, null), try parseClipThreshold("0"));
    try t.expectEqual(@as(?f32, null), try parseClipThreshold("off"));
    try t.expectApproxEqAbs(@as(f32, 0.30), (try parseClipThreshold("0.30")).?, 1e-6);
    for ([_][]const u8{ "-0.1", "1.0", "1.5", "nan", "inf", "abc" }) |bad| {
        try t.expectError(error.DFly2QSAClipThreshold, parseClipThreshold(bad));
    }
}

test "dfly2_qsa_config: TF_DFLY2_CUM_CLIP accepts positive cum and negative expected-rate rc, refuses out-of-range" {
    const t = std.testing;
    try t.expectEqual(@as(?f32, null), try parseCumClip(null));
    try t.expectEqual(@as(?f32, null), try parseCumClip(""));
    try t.expectEqual(@as(?f32, null), try parseCumClip("0"));
    try t.expectEqual(@as(?f32, null), try parseCumClip("off"));
    try t.expectApproxEqAbs(@as(f32, 0.25), (try parseCumClip("0.25")).?, 1e-6);
    try t.expectApproxEqAbs(@as(f32, -0.12), (try parseCumClip("-0.12")).?, 1e-6);
    for ([_][]const u8{ "-1.0", "-1.5", "1.0", "1.5", "nan", "inf", "abc" }) |bad| {
        try t.expectError(error.DFly2QSAClipThreshold, parseCumClip(bad));
    }
}

test "dfly2_qsa_config: TF_DFLY2_FITQ defaults auto and refuses invalid tokens fail-closed" {
    const t = std.testing;
    try t.expectEqual(@as(?bool, null), try parseFitqMode(null));
    try t.expectEqual(@as(?bool, null), try parseFitqMode(""));
    try t.expectEqual(@as(?bool, null), try parseFitqMode("auto"));
    try t.expectEqual(@as(?bool, false), try parseFitqMode("0"));
    try t.expectEqual(@as(?bool, false), try parseFitqMode("off"));
    try t.expectEqual(@as(?bool, false), try parseFitqMode("false"));
    try t.expectEqual(@as(?bool, true), try parseFitqMode("1"));
    try t.expectEqual(@as(?bool, true), try parseFitqMode("on"));
    try t.expectEqual(@as(?bool, true), try parseFitqMode("true"));
    for ([_][]const u8{ "2", "yes", "plain8", "t6" }) |bad| {
        try t.expectError(error.DFly2QSAFitqOptIn, parseFitqMode(bad));
    }
}

test "dfly2_qsa_config: RegimePolicy adapts cum_clip, max_k, and surv_alpha across concurrency, context, tau_ema, and sm_count" {
    const t = std.testing;
    const p: RegimePolicy = .{};
    // Low-tau short c=1 (e.g. 8K code): calibrated correlated survival allows k=7 without truncating coherent tails
    const lo = p.decide(1, 8192, 1.8);
    try t.expectApproxEqAbs(@as(f32, -0.078), lo.cum_clip, 1e-6);
    try t.expectEqual(@as(usize, 7), lo.max_k);
    try t.expectApproxEqAbs(@as(f32, 0.40), lo.surv_alpha, 1e-6);
    // Low-tau long context c=1 (e.g. 128K prose): ctx_boost applied
    const long_lo = p.decide(1, 131072, 2.2);
    try t.expectApproxEqAbs(@as(f32, -0.108), long_lo.cum_clip, 1e-6);
    // High-tau retrieval c=1 (e.g. 14K/29K code retrieval): loose clip, full k=7 (no ctx_boost)
    const ret_hi = p.decide(1, 29000, 4.8);
    try t.expectApproxEqAbs(@as(f32, -0.025), ret_hi.cum_clip, 1e-6);
    try t.expectEqual(@as(usize, 7), ret_hi.max_k);
    // Wide-SM (> 96 SMs) vs narrow-SM (<= 96 SMs) concurrency buckets
    const p_wide = RegimePolicy.defaultsForSms(188);
    const p_mid = RegimePolicy.defaultsForSms(82);
    try t.expectEqual(@as(usize, 4), p_wide.batchCapK(4));
    try t.expectEqual(@as(usize, 4), p_wide.batchCapK(8));
    try t.expectEqual(@as(usize, 4), p_wide.batchCapK(16));
    const c16 = p_wide.decide(16, 8192, 2.0);
    try t.expectApproxEqAbs(@as(f32, -0.120), c16.cum_clip, 1e-6);
    try t.expectEqual(@as(usize, 4), c16.max_k);
    try t.expectApproxEqAbs(@as(f32, 0.15), c16.surv_alpha, 1e-6);
    try t.expectEqual(@as(usize, 4), p_mid.batchCapK(4));
    try t.expectEqual(@as(usize, 3), p_mid.batchCapK(8));
    try t.expectEqual(@as(usize, 3), p_mid.batchCapK(16));
    const c8_mid = p_mid.decide(8, 8192, 2.0);
    try t.expectApproxEqAbs(@as(f32, -0.085), c8_mid.cum_clip, 1e-6);
    try t.expectEqual(@as(usize, 3), c8_mid.max_k);
    try t.expectApproxEqAbs(@as(f32, 0.15), c8_mid.surv_alpha, 1e-6);
}
