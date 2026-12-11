//! Flash Next c=1 confidence-pruned tree verification descriptors, Strahler DFS planner, and sm_120 hardware gate.
const std = @import("std");
const cuda = @import("cuda");

pub const max_rows: usize = 32;
pub const max_slots: usize = 4;
pub const max_attn_layers: usize = 16;
pub const max_tree_nodes: usize = 15; // 1 anchor + 15 tree nodes = 16 rows (Blackwell M=16 MMA tile)
pub const default_auto_tree_nodes: usize = 7; // 1 anchor + 7 tree nodes = 8 rows (stays inside fast rows<=8 FITQ p4_mid/t=0 kernels)
pub const default_tree_row_cost: f64 = 0.055;

/// A lone stream's row cost: an RTX 5090 (sm_120, 170 SMs) verifies 4 to 8 rows in nearly one time, so its trees keep more.
pub fn loneTreeRowCost(sm_major: u32, sm_minor: u32, sms: u32, streams: usize) f64 {
    if (streams == 1 and sm_major == 12 and sm_minor == 0 and sms > 112 and sms <= 176) return 0.025;
    return default_tree_row_cost;
}
pub const default_tree_branch: usize = 4;

/// Matches `fn_tree::Desc` in `flashnext_tree.cuh`.
pub const Desc = extern struct {
    rows: i32 = 0,
    pos0: i32 = 0,
    max_depth: i32 = 0,
    max_slots: i32 = 0,
    parent: [max_rows]i32 = @splat(-1),
    depth: [max_rows]i32 = @splat(0),
    dfs_order: [max_rows]i32 = @splat(0),
    dfs_save: [max_rows]i32 = @splat(-1),
    dfs_load: [max_rows]i32 = @splat(-1),
    anc: [max_rows][max_rows]u8 = @splat(@splat(0)),
};

/// Matches `fn_tree::KeepPath` in `flashnext_tree.cuh`.
pub const KeepPath = extern struct {
    kept: i32 = 0,
    pos0: i32 = 0,
    pad0: i32 = 0,
    pad1: i32 = 0,
    path: [max_rows]i32 = @splat(0),
};

/// Matches `fn_tree::AttnKeep` in `flashnext_tree.cuh`.
pub const AttnKeep = extern struct {
    kc: [max_attn_layers]u64 = @splat(0),
    vc: [max_attn_layers]u64 = @splat(0),
    ikc: [max_attn_layers]u64 = @splat(0),
    pooled: [max_attn_layers]u64 = @splat(0),
    ik_scale: [max_attn_layers]u64 = @splat(0),
    n_layers: i32 = 0,
    kv_heads: i32 = 0,
    kv8: i32 = 0,
    pad: i32 = 0,
};

/// Matches `df_tree::NodeOut` in `glm_dflash_tree.cuh`.
pub const NodeOut = extern struct {
    token: u32 = 0,
    parent: i32 = -1,
    joint_prob: f32 = 0,
    own_prob: f32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Desc) == 1680);
    std.debug.assert(@sizeOf(KeepPath) == 144);
    std.debug.assert(@sizeOf(AttnKeep) == 656);
    std.debug.assert(@sizeOf(NodeOut) == 16);
}

/// Build device-ready tree descriptor with Strahler heavy-child-last DFS schedule (guaranteed <= 4 SMEM slots for <= 32 rows).
pub fn buildDesc(parents: []const i32, pos0: usize) !Desc {
    const n = parents.len;
    if (n == 0 or n > max_rows) return error.WindowTooWide;
    if (parents[0] != -1) return error.InvalidTree;

    var d: Desc = .{
        .rows = @intCast(n),
        .pos0 = @intCast(pos0),
    };

    var children: [max_rows][max_rows]u8 = @splat(@splat(0));
    var n_children: [max_rows]u8 = @splat(0);

    for (0..n) |r| {
        const p = parents[r];
        d.parent[r] = p;
        if (r == 0) {
            d.depth[0] = 0;
            d.anc[0][0] = 0;
        } else {
            if (p < 0 or p >= @as(i32, @intCast(r))) return error.InvalidTree;
            const pu: usize = @intCast(p);
            const dep = d.depth[pu] + 1;
            if (dep >= @as(i32, @intCast(max_rows))) return error.InvalidTree;
            d.depth[r] = dep;
            if (dep > d.max_depth) d.max_depth = dep;
            const du: usize = @intCast(dep);
            @memcpy(d.anc[r][0..du], d.anc[pu][0..du]);
            d.anc[r][du] = @intCast(r);
            children[pu][n_children[pu]] = @intCast(r);
            n_children[pu] += 1;
        }
    }

    // Bottom-up Strahler slot requirement (visiting smallest-need children first, largest-need child last).
    var need: [max_rows]u8 = @splat(0);
    var ri: usize = n;
    while (ri > 0) {
        ri -= 1;
        const k = n_children[ri];
        if (k == 0) {
            need[ri] = 0;
            continue;
        }
        // Insertion sort children[ri][0..k] ascending by need[c] (tie-break by node id).
        for (1..k) |i| {
            const key = children[ri][i];
            var j = i;
            while (j > 0 and (need[children[ri][j - 1]] > need[key] or
                (need[children[ri][j - 1]] == need[key] and children[ri][j - 1] > key))) : (j -= 1)
            {
                children[ri][j] = children[ri][j - 1];
            }
            children[ri][j] = key;
        }
        if (k == 1) {
            need[ri] = need[children[ri][0]];
        } else {
            var best: u8 = need[children[ri][k - 1]];
            for (0..k - 1) |i| {
                const v = need[children[ri][i]] + 1;
                if (v > best) best = v;
            }
            need[ri] = best;
        }
    }

    if (need[0] > max_slots) return error.TreeTooWide;

    // Emit DFS visit order, save slots, and load slots.
    const State = struct {
        d: *Desc,
        children: *const [max_rows][max_rows]u8,
        n_children: *const [max_rows]u8,
        step: usize = 0,
        used_mask: u8 = 0,
        peak_slots: u8 = 0,

        fn visit(st: *@This(), u: usize, load_slot: i32, free_after_load: bool) !void {
            const s_idx = st.step;
            st.step += 1;
            st.d.dfs_order[s_idx] = @intCast(u);
            st.d.dfs_load[s_idx] = load_slot;
            if (free_after_load and load_slot >= 0) {
                // Slot is loaded before any save in this step or subtree, so it is immediately free for reuse.
                st.used_mask &= ~(@as(u8, 1) << @intCast(load_slot));
            }
            const k = st.n_children[u];
            if (k == 0) {
                st.d.dfs_save[s_idx] = -1;
                return;
            }
            if (k == 1) {
                st.d.dfs_save[s_idx] = -1;
                try st.visit(st.children[u][0], -1, false);
                return;
            }
            const free_bits = ~st.used_mask;
            const slot: u8 = @ctz(free_bits);
            if (slot >= max_slots) return error.TreeTooWide;
            st.used_mask |= (@as(u8, 1) << @intCast(slot));
            if (slot + 1 > st.peak_slots) st.peak_slots = slot + 1;
            st.d.dfs_save[s_idx] = @intCast(slot);

            // First child directly continues from u's state still in registers (load_slot = -1).
            try st.visit(st.children[u][0], -1, false);
            // Middle children restore u's state from `slot` and keep `slot` reserved.
            for (1..k - 1) |ci| {
                try st.visit(st.children[u][ci], @intCast(slot), false);
            }
            // Last (heaviest) child restores u's state from `slot` and immediately frees `slot`.
            try st.visit(st.children[u][k - 1], @intCast(slot), true);
        }
    };

    var st: State = .{ .d = &d, .children = &children, .n_children = &n_children };
    try st.visit(0, -1, false);
    if (st.step != n) return error.InvalidTree;
    d.max_slots = @intCast(st.peak_slots);
    return d;
}

/// Build device-ready winning-path descriptor for `keepTree`.
pub fn buildKeepPath(path: []const u32, pos0: usize, max_row: usize) !KeepPath {
    if (path.len == 0 or path.len > max_rows or path[0] != 0) return error.CannotRewind;
    var kp: KeepPath = .{
        .kept = @intCast(path.len),
        .pos0 = @intCast(pos0),
    };
    var prev: u32 = 0;
    for (path, 0..) |r, i| {
        if (r >= max_row or r >= max_rows) return error.CannotRewind;
        if (i > 0 and r <= prev) return error.CannotRewind;
        kp.path[i] = @intCast(r);
        prev = r;
    }
    return kp;
}

/// True when `path` is a contiguous linear prefix `0, 1, ..., path.len - 1`.
pub fn isPrefixPath(path: []const u32) bool {
    for (path, 0..) |r, i| if (r != i) return false;
    return true;
}

/// Populate per-row n-gram 2-token history along each row's ancestor chain (does NOT mutate `history`).
pub fn histRowsTree(history: []const i64, tokens: []const u32, parents: []const i32, out: []i32) !void {
    const hn = history.len;
    if (hn != 2 or tokens.len != parents.len or out.len != tokens.len * hn) return error.UnexpectedTensor;
    const h0 = std.math.cast(i32, history[0]) orelse return error.UnexpectedTensor;
    const h1 = std.math.cast(i32, history[1]) orelse return error.UnexpectedTensor;
    for (0..tokens.len) |r| {
        const p = parents[r];
        if (p < 0) {
            out[r * 2 + 0] = h0;
            out[r * 2 + 1] = h1;
        } else {
            const pu: usize = @intCast(p);
            const gp = parents[pu];
            out[r * 2 + 0] = if (gp < 0) h1 else std.math.cast(i32, tokens[@intCast(gp)]) orelse return error.UnexpectedTensor;
            out[r * 2 + 1] = std.math.cast(i32, tokens[pu]) orelse return error.UnexpectedTensor;
        }
    }
}

/// Choose how many best-first tree nodes `k in 0..max_nodes` to verify (`T = k + 1 <= 16` rows)
/// maximizing `(1 + sum_{i=0}^{k-1} joint_probs[i]) / (1 + row_cost * k)`.
pub fn chooseTreeCount(joint_probs: []const f64, row_cost: f64, max_nodes: usize) usize {
    const limit = @min(joint_probs.len, max_nodes);
    if (limit == 0) return 0;
    const rc = @max(0.0, row_cost);
    var best_k: usize = 0;
    var best_rate: f64 = 1.0;
    var expected: f64 = 1.0;
    for (joint_probs[0..limit], 1..) |jp, k| {
        const clamped = if (std.math.isFinite(jp)) std.math.clamp(jp, 0.0, 1.0) else 0.0;
        if (clamped <= 0.0) break;
        expected += clamped;
        const rate = expected / (1.0 + rc * @as(f64, @floatFromInt(k)));
        if (rate >= best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

/// Hardware gate: Blackwell sm_120 (sms>=80) and GB10 sm_121 (sms>=48) resident-expert FITQ, TP=1.
/// Override via `TF_DFLASH2_TREE_NODES=0..15`.
pub fn autoTreeNodes(driver: *const cuda.Driver, sms: u32, is_fitq: bool, is_ranked: bool) usize {
    if (std.c.getenv("TF_DFLASH2_TREE_NODES")) |raw| {
        const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (txt.len > 0) {
            if (std.fmt.parseInt(usize, txt, 10)) |v| {
                return @min(v, max_tree_nodes);
            } else |_| {}
        }
    }
    if (is_ranked or !is_fitq) return 0;
    const cap = driver.currentCapability() catch return 0;
    // cap == major * 10 + minor; sm_120 is 120 (>=80 SMs), sm_121 GB10 is 121 (>=48 SMs).
    if ((cap == 120 and sms >= 80) or (cap == 121 and sms >= 48)) return default_auto_tree_nodes;
    return 0;
}

/// Bucket pruned tree node count up to fixed CUDA-graph-friendly sizes ({3, 5, 7, 11, 15} -> rows in {4, 6, 8, 12, 16})
/// to eliminate cold graph-capture thrashing while filling free tile slots with real tree candidates.
/// Toggle via `TF_DFLASH2_TREE_BUCKET=0` (default enabled).
pub fn treeBucketOn() bool {
    if (std.c.getenv("TF_DFLASH2_TREE_BUCKET")) |raw| {
        const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (std.mem.eql(u8, txt, "0") or std.ascii.eqlIgnoreCase(txt, "false") or std.ascii.eqlIgnoreCase(txt, "off")) return false;
    }
    return true;
}

pub fn bucketTreeNodes(raw: usize, avail: usize) usize {
    const n = @min(raw, avail);
    if (n == 0) return 0;
    const buckets = [_]usize{ 3, 5, 7, 11, 15 };
    for (buckets) |b| {
        if (n <= b) return @min(b, avail);
    }
    return @min(avail, max_tree_nodes);
}

/// Marginal per-row verify cost for tree expected-throughput pruning (`TF_DFLASH2_TREE_ROW_COST`).
pub fn treeRowCost(default: f64) f64 {
    if (std.c.getenv("TF_DFLASH2_TREE_ROW_COST")) |raw| {
        const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (txt.len > 0) {
            if (std.fmt.parseFloat(f64, txt)) |v| {
                if (std.math.isFinite(v) and v >= 0.0) return v;
            } else |_| {}
        }
    }
    return default;
}

/// Branching factor per expanded node in `df_select_tree` (`TF_DFLASH2_TREE_BRANCH`, 2..8, default 4).
pub fn treeBranch() usize {
    if (std.c.getenv("TF_DFLASH2_TREE_BRANCH")) |raw| {
        const txt = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (txt.len > 0) {
            if (std.fmt.parseInt(usize, txt, 10)) |v| {
                return std.math.clamp(v, 2, 8);
            } else |_| {}
        }
    }
    return default_tree_branch;
}

fn verifyDfsExact(parents: []const i32) !void {
    const d = try buildDesc(parents, 100);
    const n = parents.len;
    try std.testing.expect(d.max_slots <= max_slots);

    // Simulate a non-commutative state transition S_next = S * 131 + (r + 1) along DFS schedule.
    var slots: [max_slots]u64 = @splat(0);
    var got: [max_rows]u64 = @splat(0);
    var seen: [max_rows]bool = @splat(false);
    var state: u64 = 0x123456789abcdef0;
    for (0..n) |step| {
        const ld = d.dfs_load[step];
        if (ld >= 0) state = slots[@intCast(ld)];
        const r: usize = @intCast(d.dfs_order[step]);
        try std.testing.expect(!seen[r]);
        seen[r] = true;
        state = state *% 131 +% @as(u64, @intCast(r + 1));
        got[r] = state;
        const sv = d.dfs_save[step];
        if (sv >= 0) slots[@intCast(sv)] = state;
    }

    // Compare against direct root-to-node replay along ancestor chain for every node.
    for (0..n) |r| {
        try std.testing.expect(seen[r]);
        var want: u64 = 0x123456789abcdef0;
        const dep: usize = @intCast(d.depth[r]);
        for (0..dep + 1) |k| {
            const anc_r: u64 = d.anc[r][k];
            want = want *% 131 +% (anc_r + 1);
        }
        try std.testing.expectEqual(want, got[r]);
    }
}

test "Strahler DFS planner: exact state equivalence and <= 4 slots on chains, stars, complete binary trees (15 & 31), and random 32-node trees" {
    // 1. Chain of 16 nodes (0 slots needed)
    var chain: [16]i32 = undefined;
    for (0..16) |i| chain[i] = @as(i32, @intCast(i)) - 1;
    const dc = try buildDesc(&chain, 0);
    try std.testing.expectEqual(@as(i32, 0), dc.max_slots);
    try verifyDfsExact(&chain);

    // 2. Star of 16 nodes (1 slot needed)
    var star: [16]i32 = @splat(0);
    star[0] = -1;
    const ds = try buildDesc(&star, 0);
    try std.testing.expectEqual(@as(i32, 1), ds.max_slots);
    try verifyDfsExact(&star);

    // 3. Complete binary tree of 15 nodes (3 slots) and 31 nodes (4 slots)
    var bin31: [31]i32 = undefined;
    bin31[0] = -1;
    for (1..31) |i| bin31[i] = @intCast((i - 1) / 2);
    const db15 = try buildDesc(bin31[0..15], 0);
    try std.testing.expect(db15.max_slots <= 3);
    try verifyDfsExact(bin31[0..15]);
    const db31 = try buildDesc(&bin31, 0);
    try std.testing.expect(db31.max_slots <= 4);
    try verifyDfsExact(&bin31);

    // 4. Deterministic pseudo-random trees up to 32 nodes
    var prng = std.Random.DefaultPrng.init(0x5eed661);
    const rnd = prng.random();
    for (0..64) |_| {
        const m = rnd.intRangeAtMost(usize, 2, 32);
        var p: [32]i32 = undefined;
        p[0] = -1;
        for (1..m) |i| p[i] = @intCast(rnd.intRangeLessThan(usize, 0, i));
        try verifyDfsExact(p[0..m]);
    }
}

test "histRowsTree builds exact ancestor 2-token history without mutating input history" {
    var history = [2]i64{ 10, 20 };
    const tokens = [_]u32{ 100, 101, 102, 103, 104 };
    const parents = [_]i32{ -1, 0, 0, 1, 2 };
    var out: [10]i32 = undefined;
    try histRowsTree(&history, &tokens, &parents, &out);
    try std.testing.expectEqual([2]i64{ 10, 20 }, history);
    try std.testing.expectEqualSlices(i32, &.{ 10, 20, 20, 100, 20, 100, 100, 101, 100, 102 }, &out);
}

test "chooseTreeCount prunes low-probability leaves while retaining high-EV branches" {
    const prose_tree = [_]f64{ 0.55, 0.28, 0.22, 0.16, 0.12, 0.09, 0.07, 0.05, 0.04, 0.03, 0.02, 0.01 };
    const k = chooseTreeCount(&prose_tree, 0.025, 15);
    try std.testing.expect(k >= 6 and k <= 10);
    const high_conf = [_]f64{ 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.15, 0.12, 0.10, 0.08, 0.02 };
    try std.testing.expect(chooseTreeCount(&high_conf, 0.025, 15) >= 7);
    const low = [_]f64{ 0.01, 0.005, 0.002 };
    try std.testing.expectEqual(@as(usize, 0), chooseTreeCount(&low, 0.025, 15));
}
