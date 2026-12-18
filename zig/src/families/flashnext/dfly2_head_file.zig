//! Bounded, authenticated read for the optional draft vocabulary head.
const std = @import("std");

pub fn read(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, size: usize, expected: [32]u8) ![]u8 {
    // The limit is exclusive. Allow the EOF check after the last expected byte.
    const bytes = dir.readFileAlloc(io, path, gpa, .limited(size + 1)) catch |err| switch (err) {
        error.StreamTooLong => return error.InvalidDraftHeadSize,
        else => return err,
    };
    errdefer gpa.free(bytes);
    if (bytes.len != size) return error.InvalidDraftHeadSize;
    var actual: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &actual, .{});
    if (!std.mem.eql(u8, &expected, &actual)) return error.InvalidDraftHeadHash;
    return bytes;
}

test "W4A16 draft head accepts only the pinned length and digest" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var expected: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("abcd", &expected, .{});
    try tmp.dir.writeFile(t.io, .{ .sub_path = "head", .data = "abcd" });
    const bytes = try read(t.allocator, t.io, tmp.dir, "head", 4, expected);
    defer t.allocator.free(bytes);
    try t.expectEqualStrings("abcd", bytes);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "head", .data = "abce" });
    try t.expectError(error.InvalidDraftHeadHash, read(t.allocator, t.io, tmp.dir, "head", 4, expected));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "head", .data = "abc" });
    try t.expectError(error.InvalidDraftHeadSize, read(t.allocator, t.io, tmp.dir, "head", 4, expected));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "head", .data = "abcde" });
    try t.expectError(error.InvalidDraftHeadSize, read(t.allocator, t.io, tmp.dir, "head", 4, expected));
}

/// A strictly increasing map preserves the original vocabulary tie break in packed argmax.
pub fn validateMap(bytes: []const u8, rows: usize, vocab: usize) !void {
    if (bytes.len != rows * 4 or rows == 0) return error.InvalidDraftMap;
    var prev: u32 = 0;
    for (0..rows) |i| {
        const id = std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
        if (id >= vocab or (i != 0 and id <= prev)) return error.InvalidDraftMap;
        prev = id;
    }
}

test "draft map rejects duplicates, unsorted, truncated and out-of-vocabulary IDs" {
    const t = std.testing;
    var data = [_]u8{ 0, 0, 0, 0, 1, 1, 0, 0 };
    try validateMap(&data, 2, 258);
    try t.expectError(error.InvalidDraftMap, validateMap(&data, 2, 257));
    try t.expectError(error.InvalidDraftMap, validateMap(data[0..7], 2, 258));
    data[1] = 1;
    data[0] = 1;
    try t.expectError(error.InvalidDraftMap, validateMap(&data, 2, 260));
    data[0] = 2;
    try t.expectError(error.InvalidDraftMap, validateMap(&data, 2, 260));
}
