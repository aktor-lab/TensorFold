//! --vision at Flash Next's CUDA open: refused by name by core's gate before the loader touches the driver.
const std = @import("std");
const cuda = @import("cuda");

pub fn Cases(comptime F: type) type {
    return struct {
        test "--vision on a checkpoint without a vision tower is refused by name before a stream, a module or a buffer" {
            const a = std.testing.allocator;
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3_5_moe\"}" });
            const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
            defer a.free(dir);
            // every driver entry point undefined: the refusal must come before the first call
            var driver: cuda.Driver = undefined;
            const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
            const o: F.Options = .{ .vision = .{ .image_tokens = 4096, .max_images = 4 }, .context = 4096, .drafts = true };
            try std.testing.expectError(error.VisionWithoutTower, F.open(a, std.testing.io, &ctx, dir, null, o));
            const words = @import("cuda_lanes_explain.zig").open(error.VisionWithoutTower).?;
            try std.testing.expectEqualStrings("--vision given but this Flash Next checkpoint has no vision tower", words);
            try std.testing.expectEqual(@as(u64, 0), try @import("cuda_lanes_bytes.zig").visionBytes(a, std.testing.io, dir, 0, 1));
        }
        test "--vision on a FITQ pack built with --vision omit is refused by name before any driver call" {
            const a = std.testing.allocator;
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            const cfg =
                \\{"model_type":"qwen4_moe","image_token_id":248056,"video_token_id":248057,"vision_start_token_id":248053,"vision_end_token_id":248054,
                \\"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10]}},
                \\"vision_config":{"depth":27,"hidden_act":"gelu_pytorch_tanh","hidden_size":1152,"in_channels":3,"intermediate_size":4304,"num_heads":16,"num_position_embeddings":2304,"out_hidden_size":2048,"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2}}
            ;
            try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = cfg });
            const hdr = "{\"format\":\"FITQ\",\"meta\":{},\"tensors\":{\"model.language_model.norm.weight\":{\"kind\":\"exact\",\"shape\":[2048],\"parts\":{\"data\":[0,4096]}}},\"version\":1}";
            var fitq_buf: [16 + hdr.len]u8 = undefined;
            @memcpy(fitq_buf[0..4], "FITQ");
            std.mem.writeInt(u32, fitq_buf[4..8], 1, .little);
            std.mem.writeInt(u64, fitq_buf[8..16], hdr.len, .little);
            @memcpy(fitq_buf[16..], hdr);
            try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.fitq", .data = &fitq_buf });
            const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
            defer a.free(dir);
            var driver: cuda.Driver = undefined;
            const ctx: cuda.Context = .{ .d = &driver, .device = 0, .handle = null };
            const o: F.Options = .{ .vision = .{ .image_tokens = 4096, .max_images = 4 }, .context = 4096, .drafts = true };
            try std.testing.expectError(error.VisionWithoutTower, F.open(a, std.testing.io, &ctx, dir, null, o));
            try std.testing.expectEqual(@as(u64, 0), try @import("cuda_lanes_bytes.zig").visionBytes(a, std.testing.io, dir, 0, 1));
        }
        test "Vision.load validates tower out_hidden against the engine hidden width (2048 vs 2560)" {
            const a = std.testing.allocator;
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            const cfg =
                \\{"model_type":"qwen4_moe","image_token_id":248056,"video_token_id":248057,"vision_start_token_id":248053,"vision_end_token_id":248054,
                \\"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10]}},
                \\"vision_config":{"depth":27,"hidden_act":"gelu_pytorch_tanh","hidden_size":1152,"in_channels":3,"intermediate_size":4304,"num_heads":16,"num_position_embeddings":2304,"out_hidden_size":2048,"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2}}
            ;
            try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = cfg });
            const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
            defer a.free(dir);
            var driver: cuda.Driver = undefined;
            const stream: cuda.Stream = .{ .d = &driver, .handle = null };
            const f: cuda.Function = .{ .d = &driver, .handle = null };
            const Vision = @import("cuda_images.zig").Vision;
            // Mismatched hidden width (2560 vs 2048) fails closed with BadVisionWidth before any driver call.
            try std.testing.expectError(error.BadVisionWidth, Vision.load(a, std.testing.io, &driver, stream, dir, .{}, 0, 2560, f, f, f, f));
            try std.testing.expectEqualStrings("unsupported Flash Next Qwen-VL tower configuration", @import("cuda_lanes_explain.zig").open(error.BadVisionWidth).?);
        }
    };
}
