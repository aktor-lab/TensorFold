//! The Flash Next CUDA engine's refusals in words.

/// A load this engine refuses before it serves, in words (cuda.zig asks with no engine: `explains_open`).
pub fn open(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.FlashNextRanksOverTwo => "Flash Next on CUDA runs on one GPU or at --tp 2 (two ranks): serve with --tp 1 or --tp 2",
        error.FlashNextRanksNeedModelopt => "--tp 2 splits Flash Next's ModelOpt checkpoints and FITQ folders only; serve this MLX checkpoint on one GPU, without --tp",
        error.FlashNextRanksOnCapturedGlue => "--tp 2 runs Flash Next's own glue, not a captured set: set TENSORFOLD_CUDA_KERNELS=native, or serve on one GPU",
        error.BadFlashNextKvPages, error.BadFlashNextPageTest, error.FlashNextPagesUnsupported, error.UnsupportedCheckpoint => explain(err),
        error.UnsupportedLearningFormat, error.TrainingOnCapturedGlue => explain(err),
        error.VisionWithoutTower => @import("engine_api").visionWords("this Flash Next checkpoint", err),
        error.NoVisionTower, error.BadVisionWidth, error.UnsupportedQwenVision => explain(err),
        error.FlashNextKv8Unsupported => "--kv-cache fp8 (Flash Next's 8-bit caches) runs on one GPU on our own glue, with whole windows and no --slide: leave out --tp, TF_FLASHNEXT_KV_PAGES, TF_FLASHNEXT_PAGE_TEST, TENSORFOLD_CUDA_KERNELS and --slide, or serve without --kv-cache fp8",
        error.FlashNextSoloChunkOverRoom => "TF_FLASHNEXT_CHUNK_SOLO's prompt pass does not fit the card beside one stream at this --context: lower it, or unset it for the widest pass that fits",
        error.FlashNextPassOverRoom => "the prompt pass's scratch at TF_FLASHNEXT_CHUNK's rows does not fit the card after the weights: lower --context or TF_FLASHNEXT_CHUNK, or free device memory",
        error.FlashNextRoomUnread => "the CUDA memory budget could not be read after the weights loaded; the log names the cause",
        error.FitqOffloadUnsupportedGpu => "TF_FITQ_EXPERT_OFFLOAD=1 enforces the sm_120-only gate: sm_121 (GB10 unified memory) and non-sm_120 GPUs are refused; unset TF_FITQ_EXPERT_OFFLOAD",
        error.FitqOffloadUnsupportedTp => "TF_FITQ_EXPERT_OFFLOAD=1 runs on a single sm_120 GPU (--tp 1); unset TF_FITQ_EXPERT_OFFLOAD for --tp 2",
        error.FitqOffloadBadProfile => "TF_FITQ_EXPERT_PROFILE could not be parsed as a valid Basalt (layer, expert) profile for this model",
        error.DFly2QSAUnsupportedMode => "DFly2-QSA runs on single-GPU (--tp 1) Qwen4-35B-A3B (`qwen4_moe`) with native glue, whole KV windows (no TF_FLASHNEXT_KV_PAGES), no --slide, no --vision, and drafts enabled",
        error.DFly2QSASchema => "DFly2-QSA config.json is missing required fields or does not declare architectures=[\"DFly2QSADraftModel\"]",
        error.DFly2QSAShape => "DFly2-QSA config.json shape mismatches Qwen4-35B-A3B (requires hidden=2048, inter=6144, layers=5, 16Q/2KV, head_dim=256, vocab=248320, block_size=8, mask_token_id=248077)",
        error.DFly2QSABadLayerMap => "DFly2-QSA requires canonical upper-five target QSA layer mapping qsa_layers=[23, 27, 31, 35, 39]",
        error.DFly2QSAAttention => "DFly2-QSA requires bidirectional trunk (causal_draft_attention=false), use_output_gate=true, partial_rotary_factor=0.25, rope_theta=1e7, rms_norm_eps=1e-6",
        error.DFly2QSACorrection => "DFly2-QSA requires enable_mtp_fusion=true, enable_hidden_correction=true (inter=2048), enable_attentive_correction=true, enable_confidence_head=true",
        error.DFly2QSAClipThreshold => "TF_DFLY2_CONF_CLIP must be off/0 (default) or a finite probability strictly in (0, 1)",
        error.DFly2QSAFitqNotYetSupported => "DFly2-QSA BF16-first path refuses .fitq drafter files until FITQ drafter loader support lands; pass the BF16 safetensors directory",
        error.DFly2QSAAmbiguousCheckpoint => "DFly2-QSA drafter folder holds both model.safetensors and drafter_best.safetensors; keep only one",
        error.DFly2QSAMissingWeights => "DFly2-QSA drafter folder is missing model.safetensors / drafter_best.safetensors",
        error.DFly2QSABadHeader, error.DFly2QSATensorCount, error.DFly2QSANotBf16, error.DFly2QSAMissingTensor, error.DFly2QSABadTensorShape, error.DFly2QSANonFiniteWeight => "DFly2-QSA BF16 checkpoint failed strict 73-tensor manifest validation; check the error log for the offending tensor",
        error.DFly2QSAKernelsUnavailable => "DFly2-QSA CUDA kernels (qwen4_moe_dfly2 / glm_mm) are not embedded in this build",
        else => null,
    };
}

/// A request or load this engine refuses, in words; null: none of its own.
pub fn explain(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.PromptTooLong => "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens",
        error.OutOfDeviceMemory => "the GPU had no memory left for this request's caches: retry once another request ends",
        error.BadFlashNextKvPages, error.BadFlashNextPageTest => "TF_FLASHNEXT_KV_PAGES and _PAGE_TEST take positions a page, a multiple of 4",
        error.FlashNextPagesUnsupported => "TF_FLASHNEXT_KV_PAGES needs one rank, our own glue and no --slide: unset it",
        error.UnsupportedCheckpoint => "the checkpoint differs from the supported Flash Next CUDA layout; the log names its config field",
        error.BadDenseSplit => "TF_FLASHNEXT_SPLIT_DENSE takes 1 (split the BF16 dense projections at --tp 2, the default) or 0",
        error.RankDisconnected, error.RankTimeout, error.RemoteRank, error.BadRankFrame => "a tensor-parallel rank failed; restart both ranks from the same checkpoint before retrying",
        error.DFly2QSATreesUnsupported => "DFly2-QSA runs linear B8 chains only; speculative trees are refused",
        error.DFly2QSACaptureOverflow, error.DFly2QSABatchOverflow, error.DFly2QSASlotInvalid => "DFly2-QSA internal capture or batch invariant failed",
        else => @import("cuda_images.zig").Vision.explain(err),
        error.PocketOfAnotherSize => "a lesson's pocket is wider than the layer's loaded one: restart the server on the folder",
        error.UnsupportedLearningFormat => "--slide requires the affine 4-bit group-32 single-rank Flash Next checkpoint",
        error.TrainingOnCapturedGlue => "--slide trains on Flash Next's own glue: serve it without TENSORFOLD_CUDA_KERNELS",
    };
}

test "--tp refusals at load are worded, and a request's words stay out of a load's" {
    const t = @import("std").testing;
    for ([_]anyerror{ error.FlashNextRanksOverTwo, error.FlashNextRanksNeedModelopt, error.FlashNextRanksOnCapturedGlue }) |e|
        try t.expect(open(e) != null);
    try t.expectEqualStrings(explain(error.UnsupportedLearningFormat).?, open(error.UnsupportedLearningFormat).?);
    // generic errors other load paths raise at one GPU too, and a request's out-of-memory, keep cuda.zig's own words
    for ([_]anyerror{ error.UnsupportedQuantization, error.BadRank, error.OutOfDeviceMemory, error.PromptTooLong }) |e|
        try t.expect(open(e) == null);
}
