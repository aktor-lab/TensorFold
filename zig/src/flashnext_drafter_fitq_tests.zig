//! Test root of the host-side FITQ drafter readers (zig build test-drafter-fitq): every OS, no GPU.
// `core` is this module itself (zig/build/drafter_fitq.zig)
pub const fitq = @import("core/fitq.zig");
pub const safetensors = @import("core/safetensors.zig");
const read = @import("families/flashnext/dflash2_fitq_read.zig");
const dfly2_read = @import("families/flashnext/dfly2_qsa_fitq_read.zig");

test {
    _ = read;
    _ = dfly2_read;
}
