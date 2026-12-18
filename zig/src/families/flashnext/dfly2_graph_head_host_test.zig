//! CPU-only automated host tests for DFly2-QSA opt-in warm-verify CUDA graph replay,
//! fail-closed blockers, key invalidation, uninstrumented proof counters, FITQ t6 head
//! dispatch structure, and opt-in `draft_heads` sub-stage profiling.
//! Equal credit: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai).
const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");
const abi = cuda.abi;
const lanes = @import("lanes");
const cfg_mod = @import("dfly2_qsa_config.zig");
const cap_mod = @import("dfly2_qsa_capture.zig");
const sp_mod = @import("dfly2_stage_prof.zig");
const wg = @import("cuda_window_graph.zig");
const parts = @import("cuda_batch_state.zig");
const wt = @import("cuda_prompt_wt.zig");
const fd = cuda.fitq.dense;
const fq_plan = cuda.fitq.host;

test {
    _ = @import("dfly2_head_file.zig");
}

// ---------------- Fake CUDA driver for pure-CPU launch/graph/event verification ----------------

const FakeDriver = struct {
    var launch_count: usize = 0;
    var last_fn: abi.Function = null;
    var last_grid_x: u32 = 0;
    var last_pos_dev_arg: u64 = 0;
    var last_first_end_pos_arg: c_int = -1;
    var capturing: bool = false;
    var event_next: usize = 1;
    var event_created: usize = 0;
    var event_destroyed: usize = 0;
    var event_recorded: usize = 0;
    var query_rc: abi.Result = abi.success;
    var elapsed_rc: abi.Result = abi.success;
    var elapsed_ms: f32 = 0.25;

    fn reset() void {
        launch_count = 0;
        last_fn = null;
        last_grid_x = 0;
        last_pos_dev_arg = 0;
        last_first_end_pos_arg = -1;
        capturing = false;
        event_next = 1;
        event_created = 0;
        event_destroyed = 0;
        event_recorded = 0;
        query_rc = abi.success;
        elapsed_rc = abi.success;
        elapsed_ms = 0.25;
    }

    fn make() cuda.Driver {
        var d: cuda.Driver = undefined;
        d.api.cuLaunchKernel = launchKernel;
        d.api.cuStreamIsCapturing = streamIsCapturing;
        d.api.cuEventCreate = eventCreate;
        d.api.cuEventDestroy_v2 = eventDestroy;
        d.api.cuEventRecord = eventRecord;
        d.api.cuEventQuery = eventQuery;
        d.api.cuEventElapsedTime = eventElapsedTime;
        return d;
    }

    fn launchKernel(
        f: abi.Function,
        gx: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: abi.Stream,
        params: ?[*]?*anyopaque,
        _: ?[*]?*anyopaque,
    ) callconv(.c) abi.Result {
        launch_count += 1;
        last_fn = f;
        last_grid_x = gx;
        if (params) |ps| {
            // In `df2q_capture_qsa_indices_devpos`: arg[3] is `u64 pos_dev`.
            // In legacy `df2q_capture_qsa_indices`: arg[8] is `c_int first_end_pos`.
            if (ps[3]) |p3| last_pos_dev_arg = @as(*const u64, @ptrCast(@alignCast(p3))).*;
            if (ps[8]) |p8| last_first_end_pos_arg = @as(*const c_int, @ptrCast(@alignCast(p8))).*;
        }
        return abi.success;
    }

    fn streamIsCapturing(_: abi.Stream, st: *abi.CaptureStatus) callconv(.c) abi.Result {
        st.* = if (capturing) .active else .none;
        return abi.success;
    }

    fn eventCreate(ev: *abi.Event, _: u32) callconv(.c) abi.Result {
        ev.* = @ptrFromInt(event_next);
        event_next += 1;
        event_created += 1;
        return abi.success;
    }

    fn eventDestroy(_: abi.Event) callconv(.c) abi.Result {
        event_destroyed += 1;
        return abi.success;
    }

    fn eventRecord(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
        event_recorded += 1;
        return abi.success;
    }

    fn eventQuery(_: abi.Event) callconv(.c) abi.Result {
        return query_rc;
    }

    fn eventElapsedTime(ms: *f32, _: abi.Event, _: abi.Event) callconv(.c) abi.Result {
        ms.* = elapsed_ms;
        return elapsed_rc;
    }
};

test "dfly2_t6_graph: config TF_DFLY2_VERIFY_GRAPH defaults on, TF_DFLY2_HEAD_PROF defaults off, both fail closed on invalid text" {
    try t.expect(try cfg_mod.parseVerifyGraphOptIn(null));
    try t.expect(try cfg_mod.parseVerifyGraphOptIn(""));
    try t.expect(!try cfg_mod.parseVerifyGraphOptIn("0"));
    try t.expect(!try cfg_mod.parseVerifyGraphOptIn("off"));
    try t.expect(!try cfg_mod.parseVerifyGraphOptIn("FALSE"));
    try t.expect(try cfg_mod.parseVerifyGraphOptIn("1"));
    try t.expect(try cfg_mod.parseVerifyGraphOptIn(" true "));
    try t.expect(try cfg_mod.parseVerifyGraphOptIn("ON"));
    try t.expectError(error.DFly2QSAVerifyGraphOptIn, cfg_mod.parseVerifyGraphOptIn("2"));
    try t.expectError(error.DFly2QSAVerifyGraphOptIn, cfg_mod.parseVerifyGraphOptIn("yes"));

    try t.expect(!try cfg_mod.parseHeadProfOptIn(null));
    try t.expect(!try cfg_mod.parseHeadProfOptIn("0"));
    try t.expect(try cfg_mod.parseHeadProfOptIn("1"));
    try t.expectError(error.DFly2QSAHeadProfOptIn, cfg_mod.parseHeadProfOptIn("auto"));

    try t.expect(try cfg_mod.parseAdaptiveOptIn(null));
    try t.expect(!try cfg_mod.parseAdaptiveOptIn("0"));
    try t.expect(try cfg_mod.parseAdaptiveOptIn("1"));
    try t.expectError(error.DFly2QSAAdaptiveOptIn, cfg_mod.parseAdaptiveOptIn("maybe"));
}

test "dfly2_t6_graph: window graph gate fail-closed blockers and eligible single-stream warm verify" {
    var d = FakeDriver.make();
    const legacy_fn: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(0x101) };
    const devpos_fn: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(0x202) };
    const null_fn: cuda.Function = .{ .d = &d, .handle = null };

    // No DFly2 hook: not blocked by DFly2 gate.
    try t.expectEqual(@as(?[]const u8, null), wg.dfly2WindowGraphBlockReason(.{ .logits = .all }, 8, parts.att_rows));

    // Default-off preserves historical bypass reason.
    const default_hook: cap_mod.CaptureHook = .{
        .capture_fn = legacy_fn,
        .capture_devpos_fn = devpos_fn,
        .topk_out = 0x1000,
        .counts_out = 0x2000,
        .hidden_out = 0x3000,
        .row_cap = 8,
        .last_only = false,
        .graph_opt_in = false,
    };
    try t.expectEqualStrings("dfly2_capture_hook_bypasses_window_graph", wg.dfly2WindowGraphBlockReason(.{ .logits = .all, .dfly2 = default_hook }, 8, parts.att_rows).?);

    // Opt-in with every safety invariant satisfied -> eligible (null blocker).
    var opt_hook = default_hook;
    opt_hook.graph_opt_in = true;
    try t.expectEqual(@as(?[]const u8, null), wg.dfly2WindowGraphBlockReason(.{ .logits = .all, .dfly2 = opt_hook }, 8, parts.att_rows));

    // Fail-closed checks: last_only, missing/null devpos fn, null buffer, row_cap overflow, multi-tile, tree.
    var bad = opt_hook;
    bad.last_only = true;
    try t.expectEqualStrings("dfly2_graph_blocked_last_only_prefill", wg.dfly2WindowGraphBlockReason(.{ .logits = .all, .dfly2 = bad }, 8, parts.att_rows).?);

    bad = opt_hook;
    bad.capture_devpos_fn = null;
    try t.expectEqualStrings("dfly2_graph_blocked_missing_devpos_kernel", wg.dfly2WindowGraphBlockReason(.{ .logits = .all, .dfly2 = bad }, 8, parts.att_rows).?);

    bad = opt_hook;
    bad.capture_devpos_fn = null_fn;
    try t.expectEqualStrings("dfly2_graph_blocked_missing_devpos_kernel", wg.dfly2WindowGraphBlockReason(.{ .logits = .all, .dfly2 = bad }, 8, parts.att_rows).?);

    bad = opt_hook;
    bad.hidden_out = 0;
    try t.expectEqualStrings("dfly2_graph_blocked_null_capture_buffer", wg.dfly2WindowGraphBlockReason(.{ .logits = .all, .dfly2 = bad }, 8, parts.att_rows).?);

    try t.expectEqualStrings("dfly2_graph_blocked_row_cap_exceeded", wg.dfly2WindowGraphBlockReason(.{ .logits = .all, .dfly2 = opt_hook }, 9, parts.att_rows).?);
    try t.expectEqualStrings("dfly2_graph_blocked_row_cap_exceeded", wg.dfly2WindowGraphBlockReason(.{ .logits = .all, .dfly2 = opt_hook }, 0, parts.att_rows).?);

    var big_hook = opt_hook;
    big_hook.row_cap = parts.att_rows + 16;
    try t.expectEqualStrings("dfly2_graph_blocked_multi_tile", wg.dfly2WindowGraphBlockReason(.{ .logits = .all, .dfly2 = big_hook }, parts.att_rows + 1, parts.att_rows).?);

    const tree_p = [_]i32{ -1, 0, 1 };
    try t.expectEqualStrings("dfly2_graph_blocked_tree_unsupported", wg.dfly2WindowGraphBlockReason(.{ .logits = .all, .dfly2 = opt_hook, .tree_parents = &tree_p }, 3, parts.att_rows).?);
}

test "dfly2_t6_graph: CaptureHook.onQsaRows routes graph_opt_in to device-pos kernel and fails closed on unsafe args" {
    FakeDriver.reset();
    var d = FakeDriver.make();
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    const legacy_fn: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(0x101) };
    const devpos_fn: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(0x202) };

    // Lower QSA layers (ai < 5) are strict no-ops.
    var hook: cap_mod.CaptureHook = .{
        .capture_fn = legacy_fn,
        .capture_devpos_fn = devpos_fn,
        .topk_out = 0x10000,
        .counts_out = 0x20000,
        .hidden_out = 0x30000,
        .row_cap = 8,
        .last_only = false,
        .graph_opt_in = false,
    };
    try hook.onQsaRows(stream, 4, 0xA000, 0xB000, 0xC000, 0xD000, 8192, 0, 8, 8);
    try t.expectEqual(@as(usize, 0), FakeDriver.launch_count);

    // Baseline (graph_opt_in = false): launches legacy capture_fn with host first_end_pos = pos0 + 1.
    try hook.onQsaRows(stream, 5, 0xA000, 0xB000, 0xC000, 0xD000, 8192, 0, 8, 8);
    try t.expectEqual(@as(usize, 1), FakeDriver.launch_count);
    try t.expectEqual(legacy_fn.handle, FakeDriver.last_fn);
    try t.expectEqual(@as(u32, 8), FakeDriver.last_grid_x);
    try t.expectEqual(@as(c_int, 8193), FakeDriver.last_first_end_pos_arg);

    // Opt-in (graph_opt_in = true): launches capture_devpos_fn with device pos_dev (invariant across pos0).
    hook.graph_opt_in = true;
    try hook.onQsaRows(stream, 9, 0xA000, 0xB000, 0xC000, 0xD1234, 8192, 0, 8, 8);
    try t.expectEqual(@as(usize, 2), FakeDriver.launch_count);
    try t.expectEqual(devpos_fn.handle, FakeDriver.last_fn);
    try t.expectEqual(@as(u64, 0xD1234), FakeDriver.last_pos_dev_arg);
    try hook.onQsaRows(stream, 9, 0xA000, 0xB000, 0xC000, 0xD1234, 8250, 0, 8, 8);
    try t.expectEqual(@as(u64, 0xD1234), FakeDriver.last_pos_dev_arg);

    // Fail-closed: pos_dev == 0, last_only == true, or capture_devpos_fn == null.
    try t.expectError(error.DFly2QSAGraphCaptureUnsafe, hook.onQsaRows(stream, 5, 0xA000, 0xB000, 0xC000, 0, 8192, 0, 8, 8));
    hook.last_only = true;
    try t.expectError(error.DFly2QSAGraphCaptureUnsafe, hook.onQsaRows(stream, 5, 0xA000, 0xB000, 0xC000, 0xD1234, 8192, 0, 8, 8));
    hook.last_only = false;
    hook.capture_devpos_fn = null;
    try t.expectError(error.DFly2QSAGraphCaptureUnsafe, hook.onQsaRows(stream, 5, 0xA000, 0xB000, 0xC000, 0xD1234, 8192, 0, 8, 8));
}

const MockBuf = struct { ptr: u64 };
const MockSeq = struct {
    gen: u64,
    cap: usize = 8320,
    conv: [wt.linear_n]MockBuf = @splat(.{ .ptr = 0 }),
    state: [wt.linear_n]MockBuf = @splat(.{ .ptr = 0 }),
    kc: [wt.attn_n]MockBuf = @splat(.{ .ptr = 0 }),
    vc: [wt.attn_n]MockBuf = @splat(.{ .ptr = 0 }),
    ikc: [wt.attn_n]MockBuf = @splat(.{ .ptr = 0 }),
    pooled: [wt.attn_n]MockBuf = @splat(.{ .ptr = 0 }),
    tail: MockBuf = .{ .ptr = 0 },
    pg: @import("cuda_glue.zig").Pg = .{},

    fn at(gen: u64, base: u64) MockSeq {
        var q: MockSeq = .{ .gen = gen };
        var a = base;
        inline for (.{ "conv", "state", "kc", "vc", "ikc", "pooled" }) |f| {
            for (&@field(q, f)) |*b| {
                b.ptr = a;
                a += 0x10000;
            }
        }
        q.tail.ptr = a;
        return q;
    }
};

test "dfly2_t6_graph: window graph keys replay identically at 8K and invalidate on pointer/buffer/rollback swaps" {
    var d = FakeDriver.make();
    const legacy_fn: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(0x101) };
    const devpos_fn: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(0x202) };
    const devpos_fn2: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(0x303) };

    const seq = MockSeq.at(1, 0x1000_0000);
    var s: parts.Scratch = undefined;
    s.h = 0x3000;
    s.pos = 0x3400;
    s.cap = 64;

    const hook: cap_mod.CaptureHook = .{
        .capture_fn = legacy_fn,
        .capture_devpos_fn = devpos_fn,
        .topk_out = 0x80000,
        .counts_out = 0x90000,
        .hidden_out = 0xA0000,
        .row_cap = 8,
        .last_only = false,
        .graph_opt_in = true,
    };
    const base_hooks: parts.Hooks = .{ .logits = .all, .logits_out = 0x6000, .dfly2 = hook, .host_logits = false };

    // Warm 8K sparse verify rounds (8192 -> 8195 -> 8200 -> 8240): same score_grid & chunks => EXACT same key => graph replay!
    const k8192 = wg.Key.init(seq, 8192, 8, &s, 0x5000, 0x4000, base_hooks);
    const k8195 = wg.Key.init(seq, 8195, 8, &s, 0x5000, 0x4000, base_hooks);
    const k8240 = wg.Key.init(seq, 8240, 8, &s, 0x5000, 0x4000, base_hooks);
    try t.expectEqual(k8192, k8195);
    try t.expectEqual(k8192, k8240);

    // Different slot from plain/no-dfly2 and from graph_opt_in=false.
    const k_plain = wg.Key.init(seq, 8192, 8, &s, 0x5000, 0x4000, .{ .logits = .all, .logits_out = 0x6000, .host_logits = false });
    try t.expect(!std.meta.eql(wg.slotOf(k8192), wg.slotOf(k_plain)));
    var hook_off = hook;
    hook_off.graph_opt_in = false;
    const k_off = wg.Key.init(seq, 8192, 8, &s, 0x5000, 0x4000, .{ .logits = .all, .logits_out = 0x6000, .dfly2 = hook_off, .host_logits = false });
    try t.expect(!std.meta.eql(wg.slotOf(k8192), wg.slotOf(k_off)));

    // Any capture buffer, s.pos, row_cap, or kernel handle change produces a distinct key (zero stale pointers).
    var h_topk = hook;
    h_topk.topk_out += 0x100;
    try t.expect(!std.meta.eql(k8192, wg.Key.init(seq, 8192, 8, &s, 0x5000, 0x4000, .{ .logits = .all, .logits_out = 0x6000, .dfly2 = h_topk, .host_logits = false })));

    var h_hidden = hook;
    h_hidden.hidden_out += 0x100;
    try t.expect(!std.meta.eql(k8192, wg.Key.init(seq, 8192, 8, &s, 0x5000, 0x4000, .{ .logits = .all, .logits_out = 0x6000, .dfly2 = h_hidden, .host_logits = false })));

    var h_fn = hook;
    h_fn.capture_devpos_fn = devpos_fn2;
    try t.expect(!std.meta.eql(k8192, wg.Key.init(seq, 8192, 8, &s, 0x5000, 0x4000, .{ .logits = .all, .logits_out = 0x6000, .dfly2 = h_fn, .host_logits = false })));

    var s_moved = s;
    s_moved.pos += 0x100;
    try t.expect(!std.meta.eql(k8192, wg.Key.init(seq, 8192, 8, &s_moved, 0x5000, 0x4000, base_hooks)));

    // Rollback state swap produces distinct key on same slot (multi-way cache supports alternating rollback buffers).
    var seq_swapped = seq;
    seq_swapped.state[0].ptr += 0x2000;
    const k_swap = wg.Key.init(seq_swapped, 8195, 8, &s, 0x5000, 0x4000, base_hooks);
    try t.expect(!std.meta.eql(k8192, k_swap));
    try t.expectEqual(wg.slotOf(k8192), wg.slotOf(k_swap));
}

const FakeGraph = struct {
    var capturing: bool = false;
    var records: usize = 0;
    var instantiates: usize = 0;
    var updates: usize = 0;
    var launches: usize = 0;
    var eager_runs: usize = 0;
    var destroyed: usize = 0;

    fn reset() void {
        capturing = false;
        records = 0;
        instantiates = 0;
        updates = 0;
        launches = 0;
        eager_runs = 0;
        destroyed = 0;
    }

    fn install(d: *cuda.Driver) void {
        d.api.cuStreamBeginCapture_v2 = begin;
        d.api.cuStreamEndCapture = end;
        d.api.cuStreamIsCapturing = status;
        d.api.cuGraphInstantiateWithFlags = instantiate;
        d.api.cuGraphExecUpdate_v2 = update;
        d.api.cuGraphDestroy = graphDestroy;
        d.api.cuGraphUpload = upload;
        d.api.cuGraphLaunch = launch;
        d.api.cuGraphExecDestroy = execDestroy;
    }

    fn begin(_: abi.Stream, _: abi.CaptureMode) callconv(.c) abi.Result {
        capturing = true;
        return abi.success;
    }
    fn end(_: abi.Stream, out_graph: *abi.Graph) callconv(.c) abi.Result {
        capturing = false;
        records += 1;
        out_graph.* = @ptrFromInt(1);
        return abi.success;
    }
    fn status(_: abi.Stream, st: *abi.CaptureStatus) callconv(.c) abi.Result {
        st.* = if (capturing) .active else .none;
        return abi.success;
    }
    fn instantiate(e: *abi.GraphExec, _: abi.Graph, _: u64) callconv(.c) abi.Result {
        instantiates += 1;
        e.* = @ptrFromInt(instantiates);
        return abi.success;
    }
    fn update(_: abi.GraphExec, _: abi.Graph, info: *abi.ExecUpdateResultInfo) callconv(.c) abi.Result {
        updates += 1;
        info.result = .success;
        return abi.success;
    }
    fn graphDestroy(_: abi.Graph) callconv(.c) abi.Result {
        return abi.success;
    }
    fn upload(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
        return abi.success;
    }
    fn launch(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
        launches += 1;
        return abi.success;
    }
    fn execDestroy(_: abi.GraphExec) callconv(.c) abi.Result {
        destroyed += 1;
        return abi.success;
    }

    const DummyPass = struct {
        pub fn run(_: @This()) !void {
            if (!FakeGraph.capturing) FakeGraph.eager_runs += 1;
        }
    };
};

test "dfly2_t6_graph: window graph cache warm 8K replay, rollback 2-way hit, stale ptr update, clean teardown" {
    FakeGraph.reset();
    var d = FakeDriver.make();
    FakeGraph.install(&d);
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    const legacy_fn: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(0x101) };
    const devpos_fn: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(0x202) };

    const seq_a = MockSeq.at(1, 0x1000_0000);
    var seq_b = seq_a;
    seq_b.state[0].ptr += 0x4000; // swapped rollback buffer set

    var s: parts.Scratch = undefined;
    s.h = 0x3000;
    s.pos = 0x3400;
    s.cap = 64;

    var hook: cap_mod.CaptureHook = .{
        .capture_fn = legacy_fn,
        .capture_devpos_fn = devpos_fn,
        .topk_out = 0x80000,
        .counts_out = 0x90000,
        .hidden_out = 0xA0000,
        .row_cap = 8,
        .last_only = false,
        .graph_opt_in = true,
    };
    const hooks_a: parts.Hooks = .{ .logits = .all, .logits_out = 0x6000, .dfly2 = hook, .host_logits = false };

    var cache: wg.Cache(wg.Key) = .{ .reuse = true, .ways = 4 };
    var proof: sp_mod.VerifyGraphProof = .{};

    // Round 1 (pos 8192): first sighting eager.
    try cache.run(t.allocator, stream, wg.Key.init(seq_a, 8192, 8, &s, 0x5000, 0x4000, hooks_a), FakeGraph.DummyPass{});
    proof.observe(cache.last_exec, true, false);
    try t.expectEqual(sp_mod.VerifyExecMode.eager, cache.last_exec.mode);

    // Round 2 (pos 8195): graph capture + launch.
    try cache.run(t.allocator, stream, wg.Key.init(seq_a, 8195, 8, &s, 0x5000, 0x4000, hooks_a), FakeGraph.DummyPass{});
    proof.observe(cache.last_exec, true, false);
    try t.expectEqual(sp_mod.VerifyExecMode.graph_capture, cache.last_exec.mode);

    // Rounds 3 & 4 (pos 8198, 8201): warm graph replay!
    try cache.run(t.allocator, stream, wg.Key.init(seq_a, 8198, 8, &s, 0x5000, 0x4000, hooks_a), FakeGraph.DummyPass{});
    proof.observe(cache.last_exec, true, false);
    try t.expectEqual(sp_mod.VerifyExecMode.graph_replay, cache.last_exec.mode);

    try cache.run(t.allocator, stream, wg.Key.init(seq_a, 8201, 8, &s, 0x5000, 0x4000, hooks_a), FakeGraph.DummyPass{});
    proof.observe(cache.last_exec, true, false);
    try t.expectEqual(sp_mod.VerifyExecMode.graph_replay, cache.last_exec.mode);

    // Rollback swap to seq_b (updates), return to seq_a (captures 2nd way), then BOTH replay!
    try cache.run(t.allocator, stream, wg.Key.init(seq_b, 8204, 8, &s, 0x5000, 0x4000, hooks_a), FakeGraph.DummyPass{});
    proof.observe(cache.last_exec, true, false);
    try t.expectEqual(sp_mod.VerifyExecMode.graph_update, cache.last_exec.mode);

    try cache.run(t.allocator, stream, wg.Key.init(seq_a, 8207, 8, &s, 0x5000, 0x4000, hooks_a), FakeGraph.DummyPass{});
    proof.observe(cache.last_exec, true, false);
    try t.expectEqual(sp_mod.VerifyExecMode.graph_capture, cache.last_exec.mode);

    try cache.run(t.allocator, stream, wg.Key.init(seq_b, 8210, 8, &s, 0x5000, 0x4000, hooks_a), FakeGraph.DummyPass{});
    proof.observe(cache.last_exec, true, false);
    try t.expectEqual(sp_mod.VerifyExecMode.graph_replay, cache.last_exec.mode);

    // Moved DFly2 capture pointer MUST NOT replay stale graph (forces update).
    hook.hidden_out += 0x1000;
    const hooks_moved: parts.Hooks = .{ .logits = .all, .logits_out = 0x6000, .dfly2 = hook, .host_logits = false };
    try cache.run(t.allocator, stream, wg.Key.init(seq_b, 8213, 8, &s, 0x5000, 0x4000, hooks_moved), FakeGraph.DummyPass{});
    proof.observe(cache.last_exec, true, false);
    try t.expectEqual(sp_mod.VerifyExecMode.graph_update, cache.last_exec.mode);

    try t.expectEqual(@as(u64, 8), proof.dfly2_window_total);
    try t.expectEqual(@as(u64, 1), proof.eagers_first_sighting);
    try t.expectEqual(@as(u64, 2), proof.graph_captures);
    try t.expectEqual(@as(u64, 3), proof.graph_replays);
    try t.expectEqual(@as(u64, 2), proof.graph_updates);

    // Teardown clears and destroys every held GraphExec cleanly.
    const held_before = cache.held;
    try t.expectEqual(@as(usize, 2), held_before);
    cache.clear(t.allocator);
    try t.expectEqual(@as(usize, 0), cache.held);
    try t.expectEqual(held_before, FakeGraph.destroyed);
}

test "dfly2_t6_graph: VerifyGraphProof monotonic uninstrumented accounting across all modes" {
    var vp: sp_mod.VerifyGraphProof = .{};
    vp.observe(.{ .mode = .eager, .reason = "dfly2_capture_hook_bypasses_window_graph" }, true, false);
    vp.observe(.{ .mode = .eager, .reason = "graph_first_sighting_eager" }, true, false);
    vp.observe(.{ .mode = .graph_capture, .reason = "graph_captured_and_launched" }, true, false);
    vp.observe(.{ .mode = .graph_replay, .reason = "graph_cache_hit_replay" }, true, false);
    vp.observe(.{ .mode = .graph_replay, .reason = "graph_cache_hit_replay" }, true, false);
    vp.observe(.{ .mode = .graph_update, .reason = "graph_key_changed_update" }, true, false);
    vp.observe(.{ .mode = .fallback, .reason = "graph_capture_failed_fallback_eager" }, true, false);
    vp.observe(.{ .mode = .eager, .reason = "dfly2_shared_graph_blocked_per_lane_capture" }, true, true);

    try t.expectEqual(@as(u64, 8), vp.total);
    try t.expectEqual(@as(u64, 8), vp.dfly2_total);
    try t.expectEqual(@as(u64, 7), vp.dfly2_window_total);
    try t.expectEqual(@as(u64, 1), vp.dfly2_shared_total);
    try t.expectEqual(@as(u64, 1), vp.eagers_first_sighting);
    try t.expectEqual(@as(u64, 2), vp.eagers_bypassed);
    try t.expectEqual(@as(u64, 1), vp.graph_captures);
    try t.expectEqual(@as(u64, 2), vp.graph_replays);
    try t.expectEqual(@as(u64, 1), vp.graph_updates);
    try t.expectEqual(@as(u64, 1), vp.fallbacks);
    try t.expectEqual(sp_mod.VerifyExecMode.eager, vp.last_mode);
    try t.expectEqualStrings("dfly2_shared_graph_blocked_per_lane_capture", vp.last_reason);
}

test "dfly2_t6_graph: fitq_dense t6 hc.guq 3 distinct sign_in vectors split into 3 produces/launches and q_in bypasses wideSplit" {
    // Exact geometry of fitq-6bpw/drafter.fitq hidden_correction.{gate_proj, up_proj, attention.q_in}:
    // all 3 have code=t6, K=4096, rot_in=4096, and 3 DISTINCT sign_in addresses.
    const gate: fd.Mat = .{ .m = .{ .code = .t6, .w = 0x10000, .n = 2048, .k = 4096, .srow = 0x100, .rot_in = 4096, .unit = 1.0, .vsum = 0x1000 }, .isign = 0x100 };
    const up: fd.Mat = .{ .m = .{ .code = .t6, .w = 0x20000, .n = 2048, .k = 4096, .srow = 0x200, .rot_in = 4096, .unit = 1.0, .vsum = 0x2000 }, .isign = 0x200 };
    const qin: fd.Mat = .{ .m = .{ .code = .t6, .w = 0x30000, .n = 4096, .k = 4096, .srow = 0x300, .rot_in = 4096, .unit = 1.0, .vsum = 0x3000 }, .isign = 0x300 };

    var guq_call: fd.Call = .{ .max_rows = 16 };
    try guq_call.add(gate, 0x100000, 8192);
    try guq_call.add(up, 0x100000 + 2048 * 2, 8192);
    try guq_call.add(qin, 0x100000 + 4096 * 2, 8192);

    var order: [fd.most]usize = undefined;
    var sp_arr: [fd.most]fd.Span = undefined;
    const n_launches = fd.spans(guq_call, &order, &sp_arr);
    // Proves zero coalescing: 3 separate launches, ALL 3 running produce (tf_fitq_rot_4096_32 at grid=1 for rows=1).
    try t.expectEqual(@as(usize, 3), n_launches);
    for (sp_arr[0..3]) |sp| {
        try t.expect(sp.produce);
        try t.expectEqual(@as(usize, 1), sp.end - sp.at);
    }

    // Proves rotSpread is null for rot_in=4096, d=4096, rows=1 and rotValues=32 (128 threads, 1 CTA).
    try t.expectEqual(@as(?u32, null), fq_plan.rotSpread(4096, 4096, 1));
    try t.expectEqual(@as(u32, 32), try fq_plan.rotValues(4096, 4096));
    try t.expectEqual(@as(u32, 128), fq_plan.rotThreads(4096, 32));

    // Proves wideSplit applies to gate/up (nb=16 <= 24) but returns 0 for q_in (nb=32 > 24), leaving 64 units on 188 SMs.
    const x: fq_plan.Rows = .{ .xq = 0x4000, .ldx = 4096, .amax = 0x5000, .sum = 0x5040 };
    const o_gate: fq_plan.Out = .{ .y = 0x100000, .ldo = 8192, .acc = 0x6000, .cnt = 0x7000 };
    const o_qin: fq_plan.Out = .{ .y = 0x100000 + 4096 * 2, .ldo = 8192, .acc = 0x6000, .cnt = 0x7000 };
    var seg_gate = [1]fq_plan.Seg{try fq_plan.segment(gate.m, x, o_gate)};
    var seg_qin = [1]fq_plan.Seg{try fq_plan.segment(qin.m, x, o_qin)};
    _ = fq_plan.plan(&seg_gate, 188, 0);
    _ = fq_plan.plan(&seg_qin, 188, 0);
    try t.expectEqual(@as(u32, 24), fd.wideSplit(&seg_gate, 188));
    try t.expectEqual(@as(u32, 0), fd.wideSplit(&seg_qin, 188));
    try t.expectEqual(@as(i32, 64), seg_qin[0].units);

    // Proves Kit.summarizeTable reports the exact r=1 dispatch signature of t6 hc.guq.
    var seg_gate_wide = seg_gate;
    _ = fq_plan.plan(&seg_gate_wide, 188, 24);
    try t.expectEqual(@as(i32, 256), seg_gate_wide[0].units);
    var kit: fd.Kit = .{ .gpa = t.allocator, .d = undefined, .cap = 16 };
    defer kit.deinit();
    var tab_wide: [fq_plan.seg_tab]fq_plan.Seg = undefined;
    tab_wide[0] = seg_gate_wide[0];
    var tab_qin: [fq_plan.seg_tab]fq_plan.Seg = undefined;
    tab_qin[0] = seg_qin[0];
    try kit.tabs.append(t.allocator, tab_wide);
    try kit.tabs.append(t.allocator, tab_qin);
    var tbl: fd.Table = .{ .count = 3, .call = guq_call };
    tbl.l[0] = .{ .segs_dev = 0, .nseg = 1, .blocks = 16, .code = .t6, .k = 4096, .k_most = 4096, .rot_in = 4096, .isign = 0x100, .produce = true, .tab = 0, .wide = 0, .vs = .{ 0x1000, 0, 0, 0, 0 } };
    tbl.l[1] = .{ .segs_dev = 0, .nseg = 1, .blocks = 16, .code = .t6, .k = 4096, .k_most = 4096, .rot_in = 4096, .isign = 0x200, .produce = true, .tab = 0, .wide = 0, .vs = .{ 0x2000, 0, 0, 0, 0 } };
    tbl.l[2] = .{ .segs_dev = 0, .nseg = 1, .blocks = 32, .code = .t6, .k = 4096, .k_most = 4096, .rot_in = 4096, .isign = 0x300, .produce = true, .tab = 1, .wide = null, .vs = .{ 0x3000, 0, 0, 0, 0 } };
    const sum = kit.summarizeTable(&tbl);
    try t.expectEqual(@as(u8, 3), sum.launches);
    try t.expectEqual(@as(u8, 3), sum.produces);
    try t.expectEqual(@as(u8, 3), sum.rot4096_produces);
    try t.expectEqual(@as(u8, 0), sum.rot2048_produces);
    try t.expectEqual(@as(u8, 2), sum.wide_launches);
    try t.expectEqual(@as(u8, 3), sum.u4v_launches);
    try t.expectEqual(@as(u32, 64), sum.min_units_r1);
    try t.expectEqual(@as(u32, 256), sum.max_units_r1);
}

test "dfly2_t6_graph: stage_prof head_prof_on=false preserves v1 output; head_prof_on=true resolves and recycles sub-stage events" {
    FakeDriver.reset();
    var d = FakeDriver.make();
    const st: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };

    var threaded: std.Io.Threaded = .init(t.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    // 1. Default-off (head_prof_on = false): no "head_breakdown" field emitted.
    const path_off = try std.fs.path.join(t.allocator, &.{ ".zig-cache", "tmp", &tmp.sub_path, "stages_off.jsonl" });
    defer t.allocator.free(path_off);
    {
        const prof = try sp_mod.Profiler.initWithOpts(t.allocator, io, &d, path_off, "DFly2-QSA", "fitq", "t6", "cuda_fitq_dense_kit", "split_k", true, .{
            .verify_graph_opt_in = true,
            .head_prof_on = false,
        });
        defer prof.deinit();
        var s_obj: lanes.Stream = undefined;
        s_obj.id = "req-off";
        prof.onOpen(&s_obj);
        prof.beginVerifyWindow(&s_obj, 8, 1, 8);
        var sub = prof.beginHeadSubGpu(.hc_guq_produce, st);
        prof.endHeadSubGpu(&sub, &.{&s_obj});
        prof.resolvePendingHeadSubStages(&.{&s_obj});
        prof.onRelease(&s_obj);
    }
    const raw_off = try std.Io.Dir.cwd().readFileAlloc(io, path_off, t.allocator, .limited(1 << 20));
    defer t.allocator.free(raw_off);
    try t.expect(std.mem.indexOf(u8, raw_off, "\"verify_graph_opt_in\":true") != null);
    try t.expect(std.mem.indexOf(u8, raw_off, "\"head_prof_on\":false") != null);
    try t.expect(std.mem.indexOf(u8, raw_off, "\"head_breakdown\"") == null);
    try t.expectEqual(@as(usize, 0), FakeDriver.event_recorded);

    // 2. Opt-in (head_prof_on = true): records 7 steps of sub-stages, resolves & recycles pool, handles not_ready fail-closed.
    FakeDriver.reset();
    FakeDriver.elapsed_ms = 0.125;
    const path_on = try std.fs.path.join(t.allocator, &.{ ".zig-cache", "tmp", &tmp.sub_path, "stages_on.jsonl" });
    defer t.allocator.free(path_on);
    {
        const prof = try sp_mod.Profiler.initWithOpts(t.allocator, io, &d, path_on, "DFly2-QSA", "fitq", "t6", "cuda_fitq_dense_kit", "split_k", true, .{
            .verify_graph_opt_in = true,
            .head_prof_on = true,
        });
        defer prof.deinit();
        var s_obj: lanes.Stream = undefined;
        s_obj.id = "req-on";
        prof.onOpen(&s_obj);
        prof.beginVerifyWindow(&s_obj, 8, 1, 8);
        for (0..7) |_| {
            // Simulate 3 produces + 3 gemvs per step for hc.guq plus 1 lm_head.
            for (0..3) |_| {
                var sp_p = prof.beginHeadSubGpu(.hc_guq_produce, st);
                prof.endHeadSubGpu(&sp_p, &.{&s_obj});
                var sp_g = prof.beginHeadSubGpu(.hc_guq_gemv, st);
                prof.endHeadSubGpu(&sp_g, &.{&s_obj});
            }
            var sp_lm = prof.beginHeadSubGpu(.hc_lm_head, st);
            prof.endHeadSubGpu(&sp_lm, &.{&s_obj});
        }
        try t.expectEqual(@as(usize, 49), prof.pending_head_events.items.len);
        prof.resolvePendingHeadSubStages(&.{&s_obj});
        try t.expectEqual(@as(usize, 0), prof.pending_head_events.items.len);
        // Pool pairs were returned immediately after natural sync!
        try t.expectEqual(prof.pool.pairs.len, prof.pool.free_len);

        // Fail-closed test: not_ready does NOT fabricate gpu_ms and increments unavailable_not_ready.
        FakeDriver.query_rc = abi.error_not_ready;
        var sp_nr = prof.beginHeadSubGpu(.hc_concat_copy, st);
        prof.endHeadSubGpu(&sp_nr, &.{&s_obj});
        prof.resolvePendingHeadSubStages(&.{&s_obj});
        try t.expectEqual(prof.pool.pairs.len, prof.pool.free_len);

        // Capture safety: active capture marks skipped_capture without recording events.
        FakeDriver.query_rc = abi.success;
        FakeDriver.capturing = true;
        var sp_cap = prof.beginHeadSubGpu(.hc_o_produce, st);
        prof.endHeadSubGpu(&sp_cap, &.{&s_obj});
        FakeDriver.capturing = false;
        prof.onRelease(&s_obj);
    }
    const raw_on = try std.Io.Dir.cwd().readFileAlloc(io, path_on, t.allocator, .limited(1 << 20));
    defer t.allocator.free(raw_on);
    try t.expect(std.mem.indexOf(u8, raw_on, "\"head_prof_on\":true") != null);
    try t.expect(std.mem.indexOf(u8, raw_on, "\"head_breakdown\":{") != null);
    try t.expect(std.mem.indexOf(u8, raw_on, "\"head_breakdown_totals\":{") != null);
    // 21 calls * 0.125 ms = 2.625000 ms for hc_guq_produce and hc_guq_gemv
    try t.expect(std.mem.indexOf(u8, raw_on, "\"hc_guq_produce\":{\"calls\":21,\"gpu_ok_calls\":21,\"gpu_ms_sum\":2.625000") != null);
    try t.expect(std.mem.indexOf(u8, raw_on, "\"hc_guq_gemv\":{\"calls\":21,\"gpu_ok_calls\":21,\"gpu_ms_sum\":2.625000") != null);
    // 7 calls * 0.125 ms = 0.875000 ms for hc_lm_head
    try t.expect(std.mem.indexOf(u8, raw_on, "\"hc_lm_head\":{\"calls\":7,\"gpu_ok_calls\":7,\"gpu_ms_sum\":0.875000") != null);
    // Fail-closed not_ready: calls=1, gpu_ok_calls=0, gpu_ms_sum=0.000000, unavailable_not_ready=1
    try t.expect(std.mem.indexOf(u8, raw_on, "\"hc_concat_copy\":{\"calls\":1,\"gpu_ok_calls\":0,\"gpu_ms_sum\":0.000000") != null);
    try t.expect(std.mem.indexOf(u8, raw_on, "\"unavailable_not_ready\":1") != null);
    // Capture-skipped: calls=1, gpu_ok_calls=0, skipped_capture=1
    try t.expect(std.mem.indexOf(u8, raw_on, "\"hc_o_produce\":{\"calls\":1,\"gpu_ok_calls\":0,\"gpu_ms_sum\":0.000000") != null);
    try t.expect(std.mem.indexOf(u8, raw_on, "\"skipped_capture\":1") != null);
    // Zero leaked CUDA events on deinit.
    try t.expectEqual(FakeDriver.event_created, FakeDriver.event_destroyed);
}

test "dfly2_t6_graph: early D0c matches posthoc count for every cutoff and capacity" {
    const threshold: f32 = 0.3;
    for ([_]f32{ 0.299, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        for (0..8) |stop| {
            var probs: [7]f32 = @splat(threshold);
            if (stop < probs.len) probs[stop] = bad;
            for (0..8) |limit| {
                const expected = cap_mod.decideD0cProposals(&probs, limit, threshold);
                var projected: usize = 0;
                var loaded: [7]f32 = @splat(1);
                for (0..limit) |slot| {
                    loaded[slot] = probs[slot];
                    if (cap_mod.decideD0cProposals(loaded[slot..][0..1], 1, threshold).clipped) break;
                    projected += 1;
                }
                const actual = cap_mod.decideD0cProposals(&loaded, limit, threshold);
                try t.expectEqual(@min(stop, limit), projected);
                try t.expectEqual(expected.count, projected);
                try t.expectEqual(expected.count, actual.count);
                try t.expectEqual(expected.clipped, actual.clipped);
            }
        }
    }
}

test "dfly2_t6_graph: committed logit sources support full chains and non-prefix branches" {
    try cap_mod.validateCommittedPath(&.{ 0, 1, 2 }, 3, 3);
    try cap_mod.validateCommittedPath(&.{ 0, 2, 5 }, 6, 6);
    try t.expectError(error.PositionMismatch, cap_mod.validateCommittedPath(&.{ 0, 2, 5 }, 5, 6));
    try t.expectError(error.PositionMismatch, cap_mod.validateCommittedPath(&.{ 0, 2, 5 }, 6, 5));
    try t.expectError(error.PositionMismatch, cap_mod.validateCommittedPath(&.{ 0, 2, 2 }, 3, 3));
    try t.expectError(error.PositionMismatch, cap_mod.validateCommittedPath(&.{1}, 3, 3));
    try t.expectError(error.PositionMismatch, cap_mod.validateCommittedPath(&.{}, 3, 3));
}

test "dfly2_t6_graph: first-slot clip commits one target token and keeps acceptance indices contiguous" {
    var slot: cap_mod.AcceptStats = .{};
    var total: cap_mod.AcceptStats = .{};
    // Empty cache priming has no real draft batch.
    try t.expectEqual(@as(?u64, null), cap_mod.recordVerifiedRound(&slot, &total, 0, 0, false));
    const first = cap_mod.decideD0cProposals(&.{0.1}, 1, 0.20);
    try t.expect(first.clipped and first.count == 0);
    try t.expectEqual(@as(?u64, 0), cap_mod.recordVerifiedRound(&slot, &total, first.count, 0, first.clipped));
    try t.expectEqual(@as(f64, 1.0), slot.tau());
    try t.expectEqual(@as(?u64, 1), cap_mod.recordVerifiedRound(&slot, &total, 3, 2, true));
    try t.expectEqual(@as(?u64, 2), cap_mod.recordVerifiedRound(&slot, &total, 7, 1, false));
    try t.expectEqualDeep(slot, total);
    try t.expectEqual(@as(u64, 3), slot.rounds);
    try t.expectEqual(@as(u64, 2), slot.clipped_rounds);
    try t.expectEqual(@as(u64, 10), slot.proposed);
    try t.expectEqual(@as(u64, 3), slot.accepted);
    try t.expectEqual(@as(u64, 2), slot.slot_proposed[0]);
    try t.expectEqual(@as(f64, 2.0), slot.tau());
}

test "dfly2_t6_graph: dfly2SharedGraphBlockReason fails closed and cross-arch splits wave-align GB10/PRO4500/PRO6000" {
    const dfly2_qsa = @import("dfly2_qsa.zig");
    var d = FakeDriver.make();
    const valid_fn: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(0x1000) };
    const null_fn: cuda.Function = .{ .d = &d, .handle = null };
    const base: cap_mod.CaptureHook = .{
        .capture_fn = valid_fn,
        .capture_lanes_fn = valid_fn,
        .topk_out = 0x10000,
        .counts_out = 0x20000,
        .hidden_out = 0x30000,
        .row_cap = 128,
        .last_only = false,
        .graph_opt_in = true,
    };
    try t.expectEqual(@as(?[]const u8, null), wg.dfly2SharedGraphBlockReason(null, 32, parts.att_rows));
    try t.expectEqual(@as(?[]const u8, null), wg.dfly2SharedGraphBlockReason(base, 32, parts.att_rows));
    var bad = base;
    bad.graph_opt_in = false;
    try t.expectEqualStrings("dfly2_capture_hook_bypasses_shared_graph", wg.dfly2SharedGraphBlockReason(bad, 32, parts.att_rows).?);
    bad = base;
    bad.last_only = true;
    try t.expectEqualStrings("dfly2_shared_graph_blocked_last_only", wg.dfly2SharedGraphBlockReason(bad, 32, parts.att_rows).?);
    bad = base;
    bad.capture_lanes_fn = null_fn;
    try t.expectEqualStrings("dfly2_shared_graph_blocked_missing_lanes_kernel", wg.dfly2SharedGraphBlockReason(bad, 32, parts.att_rows).?);
    bad = base;
    bad.hidden_out = 0;
    try t.expectEqualStrings("dfly2_shared_graph_blocked_null_capture_buffer", wg.dfly2SharedGraphBlockReason(bad, 32, parts.att_rows).?);
    try t.expectEqualStrings("dfly2_shared_graph_blocked_row_cap_exceeded", wg.dfly2SharedGraphBlockReason(base, 129, parts.att_rows).?);
    var big = base;
    big.row_cap = parts.att_rows + 16;
    try t.expectEqualStrings("dfly2_shared_graph_blocked_multi_tile", wg.dfly2SharedGraphBlockReason(big, parts.att_rows + 1, parts.att_rows).?);

    // Cross-arch split wave alignment across GB10 (48 SMs), PRO 4500 (80 SMs), and PRO 6000 (188 SMs).
    try t.expectEqual(@as(usize, 24), dfly2_qsa.splitCountForSms(1, 8, 48, true));
    try t.expectEqual(@as(usize, 12), dfly2_qsa.splitCountForSms(4, 8, 48, true));
    try t.expectEqual(@as(usize, 6), dfly2_qsa.splitCountForSms(8, 8, 48, true));
    try t.expectEqual(@as(usize, 3), dfly2_qsa.splitCountForSms(16, 8, 48, true));
    try t.expectEqual(@as(usize, 64), dfly2_qsa.splitCountForSms(1, 8, 80, true));
    try t.expectEqual(@as(usize, 20), dfly2_qsa.splitCountForSms(4, 8, 80, true));
    try t.expectEqual(@as(usize, 10), dfly2_qsa.splitCountForSms(8, 8, 80, true));
    try t.expectEqual(@as(usize, 5), dfly2_qsa.splitCountForSms(16, 8, 80, true));
    try t.expectEqual(@as(usize, 40), dfly2_qsa.splitCountForSms(4, 1, 80, true));
    try t.expectEqual(@as(usize, 20), dfly2_qsa.splitCountForSms(8, 1, 80, true));
    try t.expectEqual(@as(usize, 10), dfly2_qsa.splitCountForSms(16, 1, 80, true));
    try t.expectEqual(@as(usize, 48), dfly2_qsa.splitCountForSms(1, 8, 188, true));
    try t.expectEqual(@as(usize, 23), dfly2_qsa.splitCountForSms(4, 8, 188, true));
    try t.expectEqual(@as(usize, 11), dfly2_qsa.splitCountForSms(8, 8, 188, true));
    try t.expectEqual(@as(usize, 11), dfly2_qsa.splitCountForSms(16, 8, 188, true));
    try t.expectEqual(@as(usize, 94), dfly2_qsa.splitCountForSms(1, 1, 188, true));
    try t.expect(!dfly2_qsa.s1AsyncDefaultForSms(48, true));
    try t.expect(!dfly2_qsa.s1AsyncDefaultForSms(80, true));
    try t.expect(!dfly2_qsa.hcForkDefaultForSms(82));
    try t.expect(dfly2_qsa.hcForkDefaultForSms(188));
    try t.expect(dfly2_qsa.hcForkDefaultForSms(0));
    try t.expect(!dfly2_qsa.s1AsyncDefaultForSms(188, true));
    try t.expect(dfly2_qsa.s1AsyncDefaultForSms(188, false));
    for ([_]u32{ 0, 48, 80, 128, 188 }) |sm| {
        for ([_]usize{ 1, 2, 4, 8, 16 }) |b| {
            for ([_]usize{ 1, 8 }) |sq| {
                const sp = dfly2_qsa.splitCountForSms(b, sq, sm, true);
                try t.expect(sp >= 1);
                try t.expect(b * sq * sp <= dfly2_qsa.SPLIT_MAX_SLOTS);
            }
        }
    }
}

test "dfly2_t6_graph: zero-flag defaults, RegimePolicy decisions, and saturation-aware Slot.observeTau" {
    // All verified fast-path flags default ON (or auto for FITQ/draft graph) and remain overridable.
    try t.expectEqual(@as(?bool, null), try cfg_mod.parseFitqMode(null));
    try t.expectEqual(@as(?bool, true), try cfg_mod.parseFitqMode("1"));
    try t.expectEqual(@as(?bool, false), try cfg_mod.parseFitqMode("0"));
    try t.expect(try cfg_mod.parseHcGuqFusedOptIn(null));
    try t.expect(!try cfg_mod.parseHcGuqFusedOptIn("0"));
    try t.expect(try cfg_mod.parseAdaptiveOptIn(null));
    try t.expect(!try cfg_mod.parseAdaptiveOptIn("0"));
    try t.expectEqual(@as(?bool, null), try cfg_mod.parseDraftGraphOptIn(null));
    try t.expectEqual(@as(?bool, false), try cfg_mod.parseDraftGraphOptIn("0"));

    const pol: cfg_mod.RegimePolicy = .{};
    // Concurrency-only capture cap guarantees single graph capture per batch size.
    try t.expectEqual(@as(usize, 7), pol.batchCapK(1));
    try t.expectEqual(@as(usize, 4), pol.batchCapK(4));
    try t.expectEqual(@as(usize, 4), pol.batchCapK(8));
    try t.expectEqual(@as(usize, 4), pol.batchCapK(16));

    // Calibrated correlated survival opens low-tau c=1 to k=7 while keeping high-tau looser and long-ctx tighter.
    const d_low = pol.decide(1, 8192, 1.8);
    const d_long_low = pol.decide(1, 32768, 1.8);
    const d_hi = pol.decide(1, 8192, 4.4);
    try t.expectEqual(@as(usize, 7), d_low.max_k);
    try t.expectEqual(@as(usize, 7), d_hi.max_k);
    try t.expectApproxEqAbs(@as(f32, 0.40), d_low.surv_alpha, 1e-6);
    try t.expect(d_hi.cum_clip > d_low.cum_clip); // less negative => looser clip at high tau
    try t.expect(d_long_low.cum_clip < d_low.cum_clip); // more negative => tighter clip at long ctx + low tau

    // Correlated Markov survival lifts coherent-tail stopping vs naive independent product.
    const probs = [_]f32{ 0.80, 0.60, 0.50, 0.42, 0.35, 0.30, 0.28 };
    const indep_dec = cap_mod.decideD0cProposalsCorr(&probs, 7, null, -0.078, 0.0);
    const corr_dec = cap_mod.decideD0cProposalsCorr(&probs, 7, null, -0.078, 0.40);
    try t.expect(corr_dec.count > indep_dec.count);

    // High concurrency c=8 / c=16 clamp depth without triggering recapture; SM-aware defaults cap mid-SM GPUs.
    const d_c8 = pol.decide(8, 8192, 2.5);
    const d_c16 = pol.decide(16, 8192, 2.5);
    try t.expectEqual(@as(usize, 4), d_c8.max_k);
    try t.expectEqual(@as(usize, 4), d_c16.max_k);
    try t.expectApproxEqAbs(@as(f32, 0.15), d_c16.surv_alpha, 1e-6);
    const pol_mid = cfg_mod.RegimePolicy.defaultsForSms(82);
    const pol_wide = cfg_mod.RegimePolicy.defaultsForSms(188);
    try t.expectEqual(@as(usize, 4), pol_mid.batchCapK(4));
    try t.expectEqual(@as(usize, 3), pol_mid.batchCapK(8));
    try t.expectEqual(@as(usize, 3), pol_mid.batchCapK(16));
    try t.expectEqual(@as(usize, 4), pol_wide.batchCapK(8));
    try t.expectEqual(@as(usize, 4), pol_wide.batchCapK(16));

    // Online saturation-aware Slot.observeTau and per-stream high-ID exact-rescore tracking.
    var slot: cap_mod.Slot = .{ .buf = undefined };
    slot.resetHighIds();
    try t.expectEqual(@as(u32, @intCast(cap_mod.qwen4_special_high_ids.len)), slot.extra_high_n);
    slot.recordHighIds(&.{ 42, 98303, 159029, 248069, 159029, 220497, 248320 }, 98304, 248320);
    try t.expectEqual(@as(u32, @intCast(cap_mod.qwen4_special_high_ids.len + 2)), slot.extra_high_n);
    try t.expectEqual(@as(u32, 159029), slot.extra_high_ids[cap_mod.qwen4_special_high_ids.len]);
    try t.expectEqual(@as(u32, 220497), slot.extra_high_ids[cap_mod.qwen4_special_high_ids.len + 1]);
    try t.expectApproxEqAbs(@as(f32, 3.2), slot.tau_ema, 1e-5);
    slot.observeTau(5, 2); // offered=5, kept=2 (1 accepted) pulls EMA down
    try t.expect(slot.tau_ema < 3.2);
    const after_low = slot.tau_ema;
    slot.observeTau(5, 6); // offered=5, kept=6 (saturated!) pushes EMA upward with +1 bonus
    try t.expect(slot.tau_ema > after_low);
    slot.invalidate();
    try t.expectEqual(@as(u32, @intCast(cap_mod.qwen4_special_high_ids.len)), slot.extra_high_n);
    try t.expectApproxEqAbs(@as(f32, 3.2), slot.tau_ema, 1e-5);
}
