//! Strict environment rules for FITQ runtime controls and deterministic fast-math opt-outs.
const std = @import("std");
const env = @import("environment.zig");

pub const rules = [_]env.Rule{
    .{ .name = "TF_FITQ_LLAMA_FUSE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 disables fused norm/SwiGLU FITQ producers in Llama/Nanbeige)" },
    .{ .name = "TF_INKLING2_DECODE_GRAPH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 disables CUDA step graphs in Inkling-2-Mini)" },
    .{ .name = "TF_INKLING2_PROMPT_ROWS", .scope = .cuda, .kind = .u32, .only = &.{ 512, 1024, 2048 }, .forms = "512, 1024 or 2048 (default auto: 512 on <= 32 GiB GPUs, 2048 above 32 GiB)" },
    .{ .name = "TF_DENSE_DECODE_GRAPH", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 disables CUDA step graphs in cuda_dense)" },
    .{ .name = "TF_DENSE_FAST_ATTN", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 uses legacy 8-segment chunk/merge decode attention in cuda_dense)" },
    .{ .name = "TF_FLASHNEXT_QSA_TC", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 uses scalar bit-exact QSA indexer scores instead of BF16 tensor cores)" },
    .{ .name = "TF_FLASHNEXT_GDN_KHEAD", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 uses strict bit-exact v4_2w GDN chunk scan instead of shared-K-head khead_v8_k2)" },
    .{ .name = "TF_FLASHNEXT_FUSED8_PIPE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 falls back to base fn_attn_fused8 instead of exact G<=8 pipe)" },
    .{ .name = "TF_FLASHNEXT_FUSED8_DENSE", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 disables exact G<=8 2-row packed dense prompt attention)" },
    .{ .name = "TF_DFLASH2_SUFFIX", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 enables per-request in-RAM hybrid suffix-draft fallback alongside DFlash2 for real serving)" },
    .{ .name = "TF_DFLASH2_SUFFIX_LOG", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 logs per-request DFlash2 suffix hit/propose/lost telemetry on lane close)" },
    .{ .name = "TF_INKLING_PROMPT_FAST", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; 0 uses standard exp2f 32-key prompt attention instead of 64-key fast-ex2 prompt attention)" },
    .{ .name = "TF_FITQ_EXPERT_OFFLOAD", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 enables sm_120 GPU<->CPU FITQ expert offload)" },
    .{ .name = "TF_FITQ_EXPERT_LINES", .scope = .cuda, .kind = .path, .forms = "fit or a positive whole resident expert line count per layer (default fit)" },
    .{ .name = "TF_FITQ_EXPERT_PROFILE", .scope = .cuda, .kind = .path, .forms = "path to a Basalt-compatible (layer, expert) warm-pinning profile without control characters" },
    .{ .name = "TF_FITQ_EXPERT_PROFILE_SAVE", .scope = .cuda, .kind = .path, .forms = "output path to save the learned Basalt-compatible expert profile on close" },
    .{ .name = "TF_FITQ_EXPERT_PIN", .scope = .cuda, .kind = .u32, .forms = "pinned warm-expert slots per layer (default min(lines/2, 32))" },
    .{ .name = "TF_FITQ_EXPERT_SCRATCH", .scope = .cuda, .kind = .u32, .min = 1, .max = 32, .forms = "non-evicting fetch_scratch slots per layer from 1 to 32 (default 8)" },
    .{ .name = "TF_FITQ_EXPERT_DPLAN", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1 for plain offload, 0 when DFlash2/drafting is active unless explicitly set; 1 enables Phase 2 device-side LRU fn_fitq_dplan + intact CUDA graphs)" },
    .{ .name = "TF_FITQ_OFFLOAD_RATE_GUARD", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0 when DFlash2/drafting is active unless explicitly set; 1 enables #1446 per-stream tok/ms draft rate guard)" },
    .{ .name = "TF_FITQ_EXPERT_LOG", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 logs per-layer FITQ expert offload hit/miss/DMA-ms breakdown on close)" },
    .{ .name = "TF_DFLY2_CONF_CLIP", .scope = .cuda, .kind = .path, .forms = "off/0 (default) or confidence clip threshold in (0, 1) for optional DFly2-QSA D0c dynamic tail clipping" },
    .{ .name = "TF_DFLY2_LOG", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 logs per-request DFly2-QSA tau, S1..S7 survival and clip counts on lane close)" },
    .{ .name = "TF_DFLY2_COMMITTED_LOGITS_PATH", .scope = .cuda, .kind = .path, .forms = "optional output path for TFD2LOG2 full-vocab BF16 committed-prefix target logits (KL=0.0 parity tests)" },
    .{ .name = "TF_DFLY2_ACCEPT_LOG_PATH", .scope = .cuda, .kind = .path, .forms = "optional output path for dfly2-qsa-trace/v1 acceptance_round JSONL telemetry" },
};

pub const Case = @import("environment_valid_cases.zig").Case;
pub const valid = [_]Case{
    .{ .name = "TENSORFOLD_PREFILL_TOGETHER", .raw = " 1\t", .n = 1 },
    .{ .name = "TENSORFOLD_FITQ_CHECK_THREADS", .raw = "8", .n = 8 },
    .{ .name = "TENSORFOLD_FITQ_RECHECK", .raw = "1", .n = 1 },
    .{ .name = "TF_TP_INBOX", .raw = "auto", .n = 2 },
    .{ .name = "TF_FITQ_LLAMA_FUSE", .raw = "0", .n = 0 },
    .{ .name = "TF_FITQ_LLAMA_FUSE", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_DECODE_GRAPH", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING2_DECODE_GRAPH", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING2_PROMPT_ROWS", .raw = "512", .n = 512 },
    .{ .name = "TF_INKLING2_PROMPT_ROWS", .raw = "1024", .n = 1024 },
    .{ .name = "TF_INKLING2_PROMPT_ROWS", .raw = "2048", .n = 2048 },
    .{ .name = "TF_DENSE_DECODE_GRAPH", .raw = "0", .n = 0 },
    .{ .name = "TF_DENSE_DECODE_GRAPH", .raw = "1", .n = 1 },
    .{ .name = "TF_DENSE_FAST_ATTN", .raw = "0", .n = 0 },
    .{ .name = "TF_DENSE_FAST_ATTN", .raw = "1", .n = 1 },
    .{ .name = "TF_FLASHNEXT_QSA_TC", .raw = "0", .n = 0 },
    .{ .name = "TF_FLASHNEXT_QSA_TC", .raw = "1", .n = 1 },
    .{ .name = "TF_FLASHNEXT_GDN_KHEAD", .raw = "0", .n = 0 },
    .{ .name = "TF_FLASHNEXT_GDN_KHEAD", .raw = "1", .n = 1 },
    .{ .name = "TF_FLASHNEXT_FUSED8_PIPE", .raw = "0", .n = 0 },
    .{ .name = "TF_FLASHNEXT_FUSED8_PIPE", .raw = "1", .n = 1 },
    .{ .name = "TF_FLASHNEXT_FUSED8_DENSE", .raw = "0", .n = 0 },
    .{ .name = "TF_FLASHNEXT_FUSED8_DENSE", .raw = "1", .n = 1 },
    .{ .name = "TF_DFLASH2_SUFFIX", .raw = "0", .n = 0 },
    .{ .name = "TF_DFLASH2_SUFFIX", .raw = "1", .n = 1 },
    .{ .name = "TF_DFLASH2_SUFFIX_LOG", .raw = "0", .n = 0 },
    .{ .name = "TF_DFLASH2_SUFFIX_LOG", .raw = "1", .n = 1 },
    .{ .name = "TF_INKLING_PROMPT_FAST", .raw = "0", .n = 0 },
    .{ .name = "TF_INKLING_PROMPT_FAST", .raw = "1", .n = 1 },
    .{ .name = "TF_FITQ_EXPERT_OFFLOAD", .raw = "0", .n = 0 },
    .{ .name = "TF_FITQ_EXPERT_OFFLOAD", .raw = "1", .n = 1 },
    .{ .name = "TF_FITQ_EXPERT_LINES", .raw = "fit", .n = 0 },
    .{ .name = "TF_FITQ_EXPERT_LINES", .raw = "112", .n = 0 },
    .{ .name = "TF_FITQ_EXPERT_PROFILE", .raw = "/fixture/qwen4exp-40x256.prof", .n = 0 },
    .{ .name = "TF_FITQ_EXPERT_PROFILE_SAVE", .raw = "/fixture/learned.prof", .n = 0 },
    .{ .name = "TF_FITQ_EXPERT_PIN", .raw = "32", .n = 32 },
    .{ .name = "TF_FITQ_EXPERT_SCRATCH", .raw = "8", .n = 8 },
    .{ .name = "TF_FITQ_EXPERT_DPLAN", .raw = "0", .n = 0 },
    .{ .name = "TF_FITQ_EXPERT_DPLAN", .raw = "1", .n = 1 },
    .{ .name = "TF_FITQ_OFFLOAD_RATE_GUARD", .raw = "0", .n = 0 },
    .{ .name = "TF_FITQ_OFFLOAD_RATE_GUARD", .raw = "1", .n = 1 },
    .{ .name = "TF_FITQ_EXPERT_LOG", .raw = "0", .n = 0 },
    .{ .name = "TF_FITQ_EXPERT_LOG", .raw = "1", .n = 1 },
    .{ .name = "TF_DFLY2_CONF_CLIP", .raw = "0.30", .n = 0 },
    .{ .name = "TF_DFLY2_LOG", .raw = "0", .n = 0 },
    .{ .name = "TF_DFLY2_LOG", .raw = "1", .n = 1 },
    .{ .name = "TF_DFLY2_COMMITTED_LOGITS_PATH", .raw = "/fixture/committed_logits.bin", .n = 0 },
    .{ .name = "TF_DFLY2_ACCEPT_LOG_PATH", .raw = "/fixture/accept_rounds.jsonl", .n = 0 },
};

test "environment_fitq: all switches accept valid values and refuse invalid text" {
    const t = std.testing;
    for (rules) |r| {
        if (r.kind == .flag) {
            try t.expectEqual(@as(?u64, 0), try env.parse(r.name, "0"));
            try t.expectEqual(@as(?u64, 1), try env.parse(r.name, "1"));
            for ([_]?[]const u8{ null, "", " ", "\t" }) |raw| try t.expectEqual(@as(?u64, null), try env.parse(r.name, raw));
            for ([_][]const u8{ "2", "yes", "true", "00", "-1" }) |bad| try t.expectError(error.InvalidEnvironment, env.parse(r.name, bad));
        } else if (r.kind == .u32 and r.only.len > 0) {
            for (r.only) |v| {
                var buf: [32]u8 = undefined;
                const text = try std.fmt.bufPrint(&buf, "{d}", .{v});
                try t.expectEqual(@as(?u64, v), try env.parse(r.name, text));
            }
            for ([_]?[]const u8{ null, "", " ", "\t" }) |raw| try t.expectEqual(@as(?u64, null), try env.parse(r.name, raw));
            for ([_][]const u8{ "0", "256", "4096", "abc" }) |bad| try t.expectError(error.InvalidEnvironment, env.parse(r.name, bad));
        }
    }
}
