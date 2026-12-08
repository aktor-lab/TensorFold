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
