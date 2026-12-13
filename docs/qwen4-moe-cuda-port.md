# Qwen4-35B-A3B FITQ on the Flash Next CUDA backend: load findings and port checklist

Collaborators: Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai`, `@niklaslenz_ai`), equal co-authors.

Measured on `spark2` (NVIDIA GB10, `sm_121`, 121 GiB unified memory) against `a755bf839`
(`Run Qwen4 MoE FITQ and causal DFlash2 on the FlashNext CUDA backend`), 2026-12-04, Item #43.

## Status

| Gate | Result |
|---|---|
| `tf-cuda-test fitq-contract` | PASS: 62/62 kernels through gates 1-4, 19/19 planted controls red |
| `tf-cuda-test qwen4`, `route-rows`, `experts-rows`, `act-rows`, `block`, `absorb-batch` | PASS |
| `tf-fitq-admit` on the real 4.00 bpw `model.fitq` (33,166 records) | REFUSED: 129 groups admitted, 84 refused (rot_in 8192, below) |
| `tf-fitq-admit` on the rot_in-4096 re-encode (`weights_sha256 670a2ce5...`) | ADMITTED: 212/212 groups, 17.05 GiB card-resident |
| `tensorfold-native serve` on the re-encode, `a755bf839` | REFUSED: `UnexpectedTensor` in `Store.detectNorms` |
| `tensorfold-native serve` on the re-encode, this branch | SERVES: loaded in 50.5 s, 18.69 GiB, 8 streams at 16K (fp8 KV); greedy code/prose/JSON coherent |

Item #15 admission only covered a 1,066-record synthetic header (`admission/layers.json`), so neither refusal was
visible before a real checkpoint existed.

## Finding 1: HC read-outs with rot_in 8192

`fitq quantize` follows FORMAT.md section 7.2's converter rule (`rot_in` = largest power of two dividing K). Every
hyper-connection read-out `*.input_mix_weight_down.weight` has K = 4 streams x 2048 = 8192, so 83 records
(80 decoder `plain8`, 3 MTP `t4`) carry `rot_in` 8192. The original CUDA kernels stopped at 4096, so the
checkpoint above could not load without re-encoding. The format allows engines to refuse larger blocks.

The standalone CUDA producer now handles one full `rot_in = K = 8192` block without re-encoding. The original
`--rot-in-max 4096` workaround remains compatible. Two independent 4096-point rotations are not equivalent to one
8192-point rotation: the latter needs a final butterfly between the two halves.

Two CUDA switches are off by default. `TF_FITQ_HC8192=1` folds the full rotation into the single-row plain8 HC
read-out when the PDL path and inject tail are eligible. Other shapes keep the separate producer.
`TF_FITQ_ATTN_PLANE=1` expands whole T4/T5/T6 attention matrices to byte codes on upload, preserving their
centres and scales. This trades device memory for less work per token; it does not change the file or expand experts.

## Finding 2: `Store.detectNorms` used Flash Next's layer count and HC width (fixed here)

`families/flashnext/cuda_store.zig` `detectNorms` iterated `wt.layers_n` (48) layers and required each
`attn_hyper_connection.hc_norm` to hold `wt.wide` (10,240) values. For Qwen4 MoE (40 layers, 4 x 2048 = 8192) every
load stops with `UnexpectedTensor`. This branch takes both from the store's own geometry (`Heads.qwen4_moe` vs
`Heads.full`), leaving Flash Next unchanged (12 + 36 = 48 layers, 4 x 2560).

## Finding 3: Flash Next constants still bound in the CUDA pass (review list, not a blocker)

After the two fixes above the batched decode / verify / prompt pass loads and serves Qwen4-35B-A3B correctly, so
the file-scope Flash Next constants below are capacities, defaults or Flash Next-only paths on the routes exercised
so far. They are listed by file and line for review: any route that does bind a Flash Next size for Qwen4
(48 vs 40 layers, 2560 vs 2048 hidden, 512 vs 256 experts, 11 vs 9 slots, 640 vs 512 expert width, 320 vs 256 HC
rank) would mis-size buffers or refuse. Generated from `a755bf839` (`wt.*` uses plus every use of a file-scope alias of
a `wt` constant); aliases whose values Qwen4 shares (`vocab` 248320, `eps`, `head_dim` 256, `kv_heads` 2,
`index_dim` 128) need no change.

## Flash Next constants these modules bind (`cuda_prompt_wt.zig`) vs Qwen4-35B-A3B

| constant | Flash Next (`wt`) | Qwen4-35B-A3B |
|---|---|---|
| `layers_n` | `48` | 40 |
| `linear_n` | `36` | 30 |
| `attn_n` | `12` | 10 |
| `dims` | `2560` | 2048 |
| `streams` | `4` | 4 |
| `wide` | `streams * dims` | 8192 |
| `low` | `320` | 256 |
| `experts_n` | `512` | 256 |
| `slots` | `11` | 9 (8 routed + shared) |
| `moe_w` | `640` | 512 |
| `q_heads` | `24` | 16 |
| `proj_n` | `13952` | (16*2+2+2)*256+(4+1)*128 = 9856 |

## Primary runtime modules (named for the port)

### `zig/src/families/flashnext/cuda_batch_hc.zig` (28 lines; file-scope aliases: dims, eps, low, streams, wide)

- [ ] L7: `const dims = wt.dims;`
- [ ] L8: `const streams = wt.streams;`
- [ ] L9: `const wide = wt.wide;`
- [ ] L10: `const low = wt.low;`
- [ ] L11: `const eps = wt.eps;`
- [ ] L12: `const pss_n = (dims / 256) * streams;`
- [ ] L25: `return down and std.meta.eql(keep, parts.HcKeep{}) and hc_w.down.k == wide and streams == 4 and pass.tri.writebackOwned() and pass.k.forms.hc_fuse;`
- [ ] L37: `const inj = s.inj + r0 * streams * 2;`
- [ ] L38: `const rs = pass.rows * dims;`
- [ ] L43: `return wbn(pass, hc_w, r0, n, s.moe_f32 + r0 * dims * 4, inj, dummy, dummy, rs, 4, 1);`
- [ ] L45: `try wbn(pass, hc_w, r0, n, dummy, inj, s.y + r0 * s.slots * dims * 4, s.wts + r0 * s.slots * 4, rs, 2, 1);`
- [ ] L63: `const h = s.h + r0 * wide * 2;`
- [ ] L65: `const norm = s.norm + r0 * wide * 2;`
- [ ] L67: `if (feed) |f| return pass.tri.own.?.hcWritebackNormFeed(pass.stream, h, h, pss, branch, inj, y, wts, hc_w.scale.ptr, norm, eps, rs, n, dims, streams, `
- [ ] L68: `try pass.tri.hcWritebackNorm(h, h, pss, branch, inj, y, wts, hc_w.scale.ptr, norm, eps, rs, n, dims, streams, mode, s.slots - 1, s.slots, world);`
- [ ] L87: `if (dims != 2560 or streams != 4 or low != 320) return false;`
- [ ] L94: `if (dn.k != wide or dn.n != hc_w.n_down or up.k != low or up.n != wide) return false;`
- [ ] L95: `const want_ndn = if (hc_w.has_inj == 1) low + streams else low;`
- [ ] L104: `try g.hcBf16Wbn(pass.stream, s.h, s.h, s.pss, br, inj, y, wts, hc_w.scale.ptr, s.norm, rs, eps, n, wb_mode, s.slots - 1, s.slots, world);`
- [ ] L122: `try g.hcReduceAct(pass.stream, s.hc_part, s.act, s.xs_act, inj_ptr, 8, n, streams, low, hc_w.n_down, hc_w.has_inj);`
- [ ] L130: `try pass.k.nativeMatmul(pass.stream, s.act, low, n, up, s.hc_up, s.native_part, .bf16);`
- [ ] L132: `try g.hcDenseMix(pass.stream, s.hc_up, s.norm, s.mixed, s.xsm, n, dims, streams);`
- [ ] L142: `const inj = s.inj + r0 * streams * 2;`
- [ ] L154: `try pass.tri.hcReduceAct(if (sk > 1) s.native_part else s.hc_part, act, xs_act, inj_ptr, sk, n, streams, hc_w.up.k, hc_w.n_down, hc_w.has_inj);`
- [ ] L156: `try pass.tri.hcDenseMix(s.hc_up, norm, s.mixed + r0 * (hc_w.down.k / streams) * 2, s.xsm + r0 * (hc_w.down.k / streams / 32) * 4, n, hc_w.down.k / str`
- [ ] L164: `.down = .{ .w = zero, .s = zero, .b = zero, .n = low, .k = wide, .native = cuda.modelopt.bf16Weight(0, low, wide) },`
- [ ] L165: `.up = .{ .w = zero, .s = zero, .b = zero, .n = wide, .k = low, .native = cuda.modelopt.bf16Weight(0, wide, low) },`
- [ ] L166: `.n_down = low,`

### `zig/src/families/flashnext/cuda_batch_state.zig` (105 lines; file-scope aliases: HcW, Q4, dims, eps, experts_n, half, hc_sk, head_dim, idw, index_dim, index_heads, kv_heads, layers_n, linear_n, low, moe_w, nch, out_k, out_sk, ple_layer, ple_tail_n, proj_n, q_heads, ratio, slots, state_n, streams, tile, top, vocab, wide)

- [ ] L12: `const layers_n = wt.layers_n;`
- [ ] L13: `const linear_n = wt.linear_n;`
- [ ] L14: `const dims = wt.dims;`
- [ ] L15: `const streams = wt.streams;`
- [ ] L16: `const wide = wt.wide;`
- [ ] L17: `const low = wt.low;`
- [ ] L18: `const eps = wt.eps;`
- [ ] L19: `const vocab = wt.vocab;`
- [ ] L20: `const experts_n = wt.experts_n;`
- [ ] L21: `const slots = wt.slots;`
- [ ] L22: `const moe_w = wt.moe_w;`
- [ ] L23: `const tile = wt.tile;`
- [ ] L24: `const q_heads = wt.q_heads;`
- [ ] L25: `const kv_heads = wt.kv_heads;`
- [ ] L26: `const head_dim = wt.head_dim;`
- [ ] L27: `const index_heads = wt.index_heads;`
- [ ] L28: `const index_dim = wt.index_dim;`
- [ ] L29: `const half = wt.half;`
- [ ] L30: `const proj_n = wt.proj_n;`
- [ ] L31: `const out_k = wt.out_k;`
- [ ] L32: `const nch = wt.nch;`
- [ ] L33: `const ple_layer = wt.ple_layer;`
- [ ] L34: `const ple_tail_n = wt.ple_tail_n;`
- [ ] L35: `const state_n = wt.state_n;`
- [ ] L36: `const hc_sk = wt.hc_sk;`
- [ ] L37: `const out_sk = wt.out_sk;`
- [ ] L38: `const Q4 = wt.Q4;`
- [ ] L39: `const HcW = wt.HcW;`
- [ ] L43: `pub const pss_n = (dims / 256) * streams;`
- [ ] L45: `pub const proj_row = @max(gdn.proj_width, proj_n);`
- [ ] L54: `pub const lanes_ptrs: usize = (wt.layers_n / 4) * attn_lanes * 4 * 8;`
- [ ] L57: `pub const gdn_lanes_bytes: usize = linear_n * 1160 + 528;`
- [ ] L64: `const ratio = wt.index_ratio;`
- [ ] L65: `const top = wt.index_top;`
- [ ] L66: `const idw = wt.index_idw;`
- [ ] L189: `hidden: usize = wt.dims,`
- [ ] L192: `slots: usize = slots,`
- [ ] L299: `const xs = emb + cap * dims * 2;`
- [ ] L300: `const tab = std.mem.alignForward(usize, xs + cap * (dims / 32) * 4, 16);`
- [ ] L352: `const items = cdiv(pairs, tile) + experts_n + 1;`
- [ ] L355: `n += cap * streams * 4 + cap * wide * 2 * 2 + cap * pss_n * 4 + cap * (low + 4) * 2 + hcPartRows(cap) * (low + 4) * 4;`
- [ ] L356: `n += cap * wide * 2 + (if (z.lane_reduce) 8 * cap * dims * 4 else 0);`
- [ ] L357: `n += cap * low * 2 + cap * (low / 32) * 4 + cap * streams * 2 + cap * dims * 2 + cap * (dims / 32) * 4;`
- [ ] L358: `n += cap * proj_row * 2 + partRows(cap) * dims * 4 + cap * gdn.value_dim * (2 + 4 + 4) + cap * (gdn.value_dim / 32) * 4;`
- [ ] L361: `n += cap * q_heads * head_dim * 2 + cap * index_heads * index_dim * 2;`
- [ ] L362: `n += att_rows * nch * q_heads * (head_dim + 2) * 4 + cap * out_k * 2 * 2 + cap * (out_k / 32) * 4;`
- [ ] L363: `n += fused_rows * (idw + 2) * 4 + lanes_bytes + gdn_lanes_bytes;`
- [ ] L364: `n += cap * (experts_n + 1) * 4 + pairs * 4 * 2 + pairs * 4 + items * 3 * 4 + 8 + pairs * 4 + nblk * (experts_n + 1) * 4 + pairs * 4;`
- [ ] L366: `n += cap * z.shared * 6 + cap * dims * 4;`
- [ ] L367: `n += pairs * moe_w * 2 + (pairs + z.slots) * dims * 4 + cap * dims * 2;`
- [ ] L368: `n += cap * dims * 2 + cap * (dims / 32) * 4 + cap * wide * 2 + cap * dims * 2 + 4 * cap * dims * 4;`
- [ ] L369: `n += cap * wide * 2 * 2 + cap * streams * 4 + vocab * 2 + head_rows * vocab + half * 4 + 4096 + cap * ple.max_n * 4;`
- [ ] L370: `n += (cap + 1) * dims * 4 + cap * pocket_stride * 4;`
- [ ] L371: `n += cap * out_k * 4 + cap * dims * 6;`
- [ ] L384: `const items = cdiv(pairs, tile) + experts_n + 1;`
- [ ] L388: `s.h = try s.add(gpa, d, cap * wide * 2);`
- [ ] L390: `s.norm = try s.add(gpa, d, cap * wide * 2);`
- [ ] L391: `s.rinv = try s.add(gpa, d, cap * streams * 4);`
- [ ] L392: `s.dn = try s.add(gpa, d, cap * (low + 4) * 2);`
- [ ] L393: `s.hc_part_bytes = hcPartRows(cap) * (low + 4) * 4;`
- [ ] L395: `s.hc_up = try s.add(gpa, d, cap * wide * 2);`
- [ ] L396: `if (z.lane_reduce) s.native_part = try s.add(gpa, d, 8 * cap * dims * 4);`
- [ ] L397: `s.act = try s.add(gpa, d, cap * low * 2);`
- [ ] L398: `s.xs_act = try s.add(gpa, d, cap * (low / 32) * 4);`
- [ ] L399: `s.inj = try s.add(gpa, d, cap * streams * 2);`
- [ ] L400: `s.mixed = try s.add(gpa, d, cap * dims * 2);`
- [ ] L401: `s.xsm = try s.add(gpa, d, cap * (dims / 32) * 4);`
- [ ] L403: `s.rank_input = try s.add(gpa, d, cap * out_k * 2);`
- [ ] L404: `s.rank_gather = try s.add(gpa, d, cap * out_k * 2);`
- [ ] L405: `s.rank_output = try s.add(gpa, d, cap * dims * 2);`
- [ ] L406: `s.rank_result = try s.add(gpa, d, cap * dims * 4);`
- [ ] L407: `s.part = try s.add(gpa, d, partRows(cap) * dims * 4);`
- [ ] L418: `s.q = try s.add(gpa, d, cap * q_heads * head_dim * 2);`
- [ ] L419: `s.iq = try s.add(gpa, d, cap * index_heads * index_dim * 2);`
- [ ] L420: `s.po = try s.add(gpa, d, att_rows * nch * q_heads * head_dim * 4);`
- [ ] L421: `s.pm = try s.add(gpa, d, att_rows * nch * q_heads * 4);`
- [ ] L422: `s.pl = try s.add(gpa, d, att_rows * nch * q_heads * 4);`
- [ ] L423: `s.qids = try s.add(gpa, d, fused_rows * idw * 4);`
- [ ] L428: `s.ao = try s.add(gpa, d, cap * out_k * 2);`
- [ ] L429: `s.gated = try s.add(gpa, d, cap * out_k * 2);`
- [ ] L430: `s.gxs_attn = try s.add(gpa, d, cap * (out_k / 32) * 4);`
- [ ] L431: `s.router_l = try s.add(gpa, d, cap * (experts_n + 1) * 4);`
- [ ] L443: `s.hist = try s.add(gpa, d, nblk * (experts_n + 1) * 4);`
- [ ] L447: `s.shared_out = try s.add(gpa, d, cap * dims * 4);`
- [ ] L448: `s.moe_act = try s.add(gpa, d, pairs * moe_w * 2);`
- [ ] L449: `s.y = try s.add(gpa, d, (pairs + z.slots) * dims * 4); // a spare row: the exchange's odd-row pad`
- [ ] L450: `s.branch = try s.add(gpa, d, cap * dims * 2);`
- [ ] L451: `s.moe_f32 = try s.add(gpa, d, (cap + 1) * dims * 4);`
- [ ] L453: `s.ple_emb = try s.add(gpa, d, cap * dims * 2);`
- [ ] L454: `s.ple_xs = try s.add(gpa, d, cap * (dims / 32) * 4);`
- [ ] L456: `s.ple_keys = try s.add(gpa, d, cap * wide * 2);`
- [ ] L457: `s.ple_vals = try s.add(gpa, d, cap * dims * 2);`
- [ ] L458: `s.ple_part = try s.add(gpa, d, 4 * cap * dims * 4);`
- [ ] L459: `s.ple_gated = try s.add(gpa, d, cap * wide * 2);`
- [ ] L460: `s.ple_pss = try s.add(gpa, d, cap * streams * 4);`
- [ ] L461: `s.ple_nrow = try s.add(gpa, d, cap * wide * 2);`
- [ ] L462: `s.logits = try s.add(gpa, d, vocab * 2);`
- [ ] L463: `s.head_local = try s.add(gpa, d, head_rows * vocab);`
- [ ] L464: `var inv: [half]f32 = undefined;`
- [ ] L465: `for (&inv, 0..) |*o, i| o.* = @floatCast(std.math.pow(f64, 10_000_000.0, -@as(f64, @floatFromInt(i)) / @as(f64, half)));`
- [ ] L466: `s.inv = try s.add(gpa, d, half * 4);`
- [ ] L517: `pub const Lane = struct { seq: SeqState, pos: usize, rows: usize = 1, keep: ?*const Keep = null, streams: u64 = 0, logits: u64 = 0, last: bool = false`
- [ ] L521: `hidden: usize = wt.dims,`
- [ ] L528: `mixer: HcW,`
- [ ] L529: `head: Q4,`

### `zig/src/families/flashnext/cuda_fitq_pass.zig` (45 lines; file-scope aliases: HcW, Q4, dims, low, moe_w, slots, streams, vocab, wide)

- [ ] L10: `const Q4 = wt.Q4;`
- [ ] L11: `const HcW = wt.HcW;`
- [ ] L16: `const dims = wt.dims;`
- [ ] L17: `const streams = wt.streams;`
- [ ] L18: `const wide = wt.wide;`
- [ ] L19: `const low = wt.low;`
- [ ] L20: `const vocab = wt.vocab;`
- [ ] L21: `const moe_w = wt.moe_w;`
- [ ] L22: `const slots = wt.slots;`
- [ ] L24: `fn one(gpa: std.mem.Allocator, list: *std.ArrayList(Call), p: Q4, out: u64) !void {`
- [ ] L30: `fn readoutCalls(gpa: std.mem.Allocator, list: *std.ArrayList(Call), hc_w: HcW, s: *const parts.Scratch, kit: *const Kit) !void {`
- [ ] L82: `pub const Head = struct { layer: *const Layer, mixer: HcW, fc_e: Q4, fc_h: Q4 };`
- [ ] L110: `pub fn ple(pass: anytype, key: Q4, val: Q4, n: usize) !usize {`
- [ ] L121: `pub fn down(k: *const Kernels, s: cuda.Stream, hc_w: HcW, norm: u64, part: u64, native_part: u64, n: usize) !void {`
- [ ] L138: `pub fn downFeed(pass: anytype, hc_w: HcW) ?@import("cuda_glue.zig").HcFeed {`
- [ ] L140: `if (hc_w.down.k != wide or !feedOn() or pass.tri.own == null) return null;`
- [ ] L149: `pub fn readout(pass: anytype, hc_w: HcW, r0: usize, n: usize) !void {`
- [ ] L153: `pub fn readoutFed(pass: anytype, hc_w: HcW, r0: usize, n: usize, fed: bool) !void {`
- [ ] L162: `if (hc_w.down.k != wide or !feedOn() or glue == null) {`
- [ ] L164: `try pass.tri.hcReduceAct(s.hc_part, s.act, s.xs_act, inj_ptr, 1, n, streams, hc_w.up.k, hc_w.n_down, hc_w.has_inj);`
- [ ] L166: `return pass.tri.hcDenseMix(s.hc_up, s.norm, s.mixed, s.xsm, n, hc_w.down.k / streams, streams);`
- [ ] L188: `tsk = if (tailSpreadOn()) try pass.k.native_lane.matmulSlicesSpread(ts, s.norm, wide, n, tw, kit.tail, s.native_part) else try pass.k.nativeSlices(ts,`
- [ ] L192: `if (fused != null and hc_w.has_inj == 1) try g.hcInject(ts, tail, tsk, tn, s.inj, n, streams);`
- [ ] L215: `try g.hcReduceActFitq(pass.stream, kit.ybf, hc_w.n_down, tcol, tail, tsk, tn, s.act, s.xs_act, inj_ptr, n, streams, low, hc_w.has_inj, feed);`
- [ ] L217: `try pass.tri.hcDenseMix(s.hc_up, s.norm, s.mixed, s.xsm, n, dims, streams);`
- [ ] L274: `pub fn foldedArgs(pass: anytype, hc_w: HcW, r0: usize, n: usize, h: u64, pss: u64, eps: f32) ?Folded {`
- [ ] L294: `pub fn foldedWbArgs(pass: anytype, hc_w: HcW, r0: usize, n: usize, h: u64, pss: u64, eps: f32, wb_br: u64, wb_inj: u64, wb_mode: c_int) ?Folded {`
- [ ] L304: `fn fusedArgs(g: anytype, s: anytype, hc_w: HcW, f: anytype, dt: fp.Table, ut: fp.Table, n: usize, kit: *const Kit) ?g_feed.ReadoutArgs {`
- [ ] L312: `if (dl.k != wide or dl.rot_in != g_feed.feed_down.rot_in or ul.k != low or ul.rot_in != g_feed.feed_up.rot_in) return null;`
- [ ] L316: `if (dn.n != low or us.n != wide or us.ldo != wide) return null;`
- [ ] L317: `if (if (f.tail != null) f.tail_col != low else hc_w.has_inj != 0) return null;`
- [ ] L334: `if (f.tail) |tw| if (hc_w.has_inj == 1 and tw.mode == .bf16 and tw.scale == 1.0 and tw.n == streams and tw.k == wide) {`
- [ ] L336: `if (sk <= g_feed.readout.tail_slices and (wide / 64) % sk == 0) {`
- [ ] L377: `pub fn head(pass: anytype, w: Q4, out: u64, n: usize) !void {`
- [ ] L383: `const split: ?*tp2.Tp2 = if (bare) null else if (pass.m.tp2) |x| (if (w.n != vocab) x else null) else null;`
- [ ] L395: `try tp2.headBlock(pass, x, kit.head, w.n, b, out + r0 * vocab * 2, if (pairs != 0) pairs + r0 * @sizeOf(tp2.Pair) else 0);`
- [ ] L397: `} else try pass.copy(out + r0 * vocab * 2, kit.head, b * vocab * 2);`
- [ ] L404: `pub fn headLocal(pass: anytype, w: Q4, dst: u64, n: usize) !void {`
- [ ] L426: `fn f(w_ptr: u64, n: usize, k: usize) Q4 {`
- [ ] L427: `var q: Q4 = undefined;`
- [ ] L442: `fn exact(n: usize, k: usize) Q4 {`
- [ ] L443: `var q: Q4 = undefined;`
- [ ] L472: `ne.shared[0] = if (c.gu_fitq) mkFitq.f(0xA001, moe_w, dims) else mkFitq.exact(moe_w, dims);`
- [ ] L473: `ne.shared[1] = if (c.gu_fitq) mkFitq.f(0xA002, moe_w, dims) else mkFitq.exact(moe_w, dims);`
- [ ] L474: `ne.shared[2] = if (c.dn_fitq) mkFitq.f(0xA003, dims, moe_w) else mkFitq.exact(dims, moe_w);`

### `zig/src/families/flashnext/cuda_fitq_proj.zig` (13 lines; file-scope aliases: HcW, Q4, dims, moe_w, vocab, wide)

- [ ] L18: `const Q4 = wt.Q4;`
- [ ] L19: `const HcW = wt.HcW;`
- [ ] L20: `const dims = wt.dims;`
- [ ] L21: `const wide = wt.wide;`
- [ ] L22: `const vocab = wt.vocab;`
- [ ] L23: `const moe_w = wt.moe_w;`
- [ ] L31: `pub const ybf_width: usize = dims;`
- [ ] L33: `const attn_tail = wt.proj_n - wt.q_heads * 2 * wt.head_dim;`
- [ ] L55: `wide: ?u32 = null,`
- [ ] L104: `const in_kt: i32 = dims / 64;`
- [ ] L106: `const out_n: i32 = dims;`
- [ ] L149: `pub fn add(c: *Call, p: Q4, out: u64) !void {`
- [ ] L160: `pub fn of(p: Q4, out: u64) !Call {`

### `zig/src/families/flashnext/cuda_glue.zig` (13 lines; file-scope aliases: none)

- [ ] L184: `ints(&a, &.{ h.projN(), h.q, h.kv, wt.index_heads, wt.index_dim, wt.half });`
- [ ] L188: `try go(f, s, .{ rows, h.q + h.kv + wt.index_heads + 1, 1 }, tile_head_dim, 0, &a);`
- [ ] L258: `ints(&a, &.{ rows, wt.index_dim, wt.half, wt.index_ratio });`
- [ ] L261: `try go(f, s, .{ rows / wt.index_ratio + 2, 1, 1 }, wt.index_dim, 0, &a);`
- [ ] L265: `if (wt.index_dim != 128 or wt.index_heads > 8) return error.RowShape;`
- [ ] L268: `if (wt.index_heads == 4) {`
- [ ] L281: `ints(&a, &.{ nb, wt.index_heads, wt.index_ratio, wt.index_top });`
- [ ] L480: `try g.route.logitsMid(s, x, x_stride, w, out, rows, wt.dims, wt.experts_n + 1);`
- [ ] L482: `try g.route.logits(s, x, x_stride, w, out, rows, wt.dims, wt.experts_n + 1);`
- [ ] L488: `try g.route.topk(s, logits, wt.experts_n + 1, wt.experts_n, slots - 1, pick, wts, slots, rows, true);`
- [ ] L498: `try g.route.topkEp(s, logits, wt.experts_n + 1, wt.experts_n, wt.slots - 1, pick, wts, wt.slots, rows, true, picks_ep, ep_first, ep_stride, ep_local);`
- [ ] L508: `try g.route.fusedDecode(s, x, x_stride, w, logits, rows, wt.dims, wt.experts_n + 1, wt.experts_n, wt.slots - 1, pick, wts, wt.slots, true, picks_ep, e`
- [ ] L518: `try std.testing.expect(wt.head_dim == tile_head_dim and wt.q_heads / wt.kv_heads <= tile_heads);`


## Further modules binding the same constants

### `zig/src/families/flashnext/cuda_batch_state_keep.zig` (8 lines; file-scope aliases: dims, layers_n, linear_n, streams, wide)

- [ ] L6: `const layers_n = wt.layers_n;`
- [ ] L7: `const linear_n = wt.linear_n;`
- [ ] L8: `const dims = wt.dims;`
- [ ] L9: `const streams = wt.streams;`
- [ ] L10: `const wide = wt.wide;`
- [ ] L44: `layers: [layers_n]LayerKeep = @splat(.{}),`
- [ ] L67: `std.debug.assert(layers_n <= 64); // MoeAdd.layers holds a bit a layer`
- [ ] L77: `streams: u64 = 0,`

### `zig/src/families/flashnext/cuda_batch_blocks.zig` (50 lines; file-scope aliases: dims, eps, experts_n, head_dim, idw, index_dim, index_heads, moe_w, ple_tail_n, ratio, streams, top, wide)

- [ ] L15: `const dims = wt.dims;`
- [ ] L16: `const streams = wt.streams;`
- [ ] L17: `const wide = wt.wide;`
- [ ] L18: `const experts_n = wt.experts_n;`
- [ ] L19: `const moe_w = wt.moe_w;`
- [ ] L20: `const head_dim = wt.head_dim;`
- [ ] L21: `const index_heads = wt.index_heads;`
- [ ] L22: `const index_dim = wt.index_dim;`
- [ ] L23: `const ratio = wt.index_ratio;`
- [ ] L24: `const top = wt.index_top;`
- [ ] L25: `const idw = wt.index_idw;`
- [ ] L26: `const eps = wt.eps;`
- [ ] L29: `const ple_tail_n = wt.ple_tail_n;`
- [ ] L48: `try self.tri.pleGate(s.ple_keys, s.ple_vals, s.h, lw.nk.ptr, lw.nq.ptr, s.ple_gated, s.ple_pss, eps, n, lw.val.n, streams);`
- [ ] L52: `try self.tri.pleConv(s.ple_gated, s.ple_pss, lw.nc.ptr, self.seq.tail.ptr, lw.ple_cw.ptr, s.h, s.h, s.ple_nrow, eps, n, lw.val.n, streams, 4, 3);`
- [ ] L54: `try self.shiftWindow(self.seq.tail.ptr, s.ple_nrow, lw.key.n, n, ple_tail_n, lw.key.n);`
- [ ] L63: `ac.add(eps);`
- [ ] L64: `inline for (.{ lw.val.n, streams, 4, 3 }) |v| ac.add(cint(v));`
- [ ] L70: `as.add(cint(ple_tail_n));`
- [ ] L80: `if (fuse_ple) if (l.keep) |kp| if (kp.ple_tail != 0) try self.copy(kp.ple_tail, l.seq.tail.ptr, ple_tail_n * lw.key.n * 2);`
- [ ] L81: `try self.tri.pleConv(s.ple_gated + g, s.ple_pss + row0 * streams * 4, lw.nc.ptr, l.seq.tail.ptr, lw.ple_cw.ptr, s.h + g, s.h + g, s.ple_nrow + g, eps,`
- [ ] L83: `try self.shiftWindow(l.seq.tail.ptr, s.ple_nrow + g, lw.key.n, l.rows, ple_tail_n, lw.key.n);`
- [ ] L104: `const qw2 = h.q * 2 * head_dim;`
- [ ] L105: `const kw = h.kv * head_dim;`
- [ ] L111: `const xr = h.q * head_dim / 32 * 4; // a row's gate sums`
- [ ] L128: `const qo = row0 * h.q * head_dim * 2;`
- [ ] L131: `const done = try attnRows(self, lw, ai, pa + row0 * pn * 2, l.rows, .{ .pos = s.pos + at_slot * 16, .q = s.q + qo, .iq = s.iq + row0 * index_heads * i`
- [ ] L136: `if (!gate_done) try self.tri.attnGate(s.ao, pa, gated, s.gxs_attn, n, pn, h.q, head_dim);`
- [ ] L147: `const qr = h.q * head_dim * 2; // a row's queries, and its attention output`
- [ ] L153: `if (self.seq.media) |m| try m.attn(self.stream, pa, at.pos, lw.q_scale.ptr, lw.k_scale.ptr, lw.i_scale.ptr, s.inv, at.q, kc, vc, at.iq, ikc, eps, n, h`
- [ ] L155: `if (self.seq.media) |m| try m.pooled(self.stream, ikc, pooled, at.pos, lw.ik_scale.ptr, s.inv, eps, n, pg) else try self.tri.qsaPool(ikc, pooled, at.p`
- [ ] L171: `const iq = at.iq + r0 * index_heads * index_dim * 2;`
- [ ] L174: `const score_blocks = if (self.hooks.sparse_pos_inv) nb else @min(nb, cdiv(ends, ratio));`
- [ ] L175: `if (ends / ratio > top) try self.tri.qsaScores(iq, pooled, pos, self.seq.scores, nb, m, score_blocks, pg);`
- [ ] L179: `a.add(s.qids + sel * idw * 4);`
- [ ] L183: `a.add(cint(idw));`
- [ ] L184: `a.add(cint(top));`
- [ ] L185: `a.add(cint(ratio));`
- [ ] L186: `if (top <= 1024) {`
- [ ] L195: `try g.attnMergeGate(self.stream, s.po, s.pm, s.pl, pos, at.ao + r0 * qr, s.qnk, s.qspr, m, h, true, pa + r0 * pn * 2, at.gated + r0 * qr, at.xs + r0 *`
- [ ] L204: `if (dense < gm) try self.tri.attnFused(at.q + r1 * qr, kc, vc, at.pos + (r1 / att_rows) * 16, at.ao + r1 * qr, s.qids + dense * idw * 4, s.qnk + dense`
- [ ] L225: `const fuse_glue = if (@import("cuda_glue.zig").Glue.routeFuseOn() and cuda.route_rows.canFuse(n, dims, experts_n, s.slots - 1) and s.router_arrive != `
- [ ] L238: `try g.routeFused(self.stream, s.mixed, dims, lw.router.ptr, s.router_l, s.picks, s.wts, s.picks_ep, owned.first, owned.stride, owned.count, s.router_a`
- [ ] L241: `try g.routeFused(self.stream, s.mixed, dims, lw.router.ptr, s.router_l, s.picks, s.wts, 0, 0, 1, 0, s.router_arrive, n);`
- [ ] L244: `try self.tri.routerMany(s.mixed, lw.router.ptr, s.router_l, dims, n);`
- [ ] L259: `const e = experts_n + 1;`
- [ ] L265: `try tiles.experts(self.stream, self.k.tiles.fexp_up, 2, s.mixed, dims, s.slots, lw.experts_up.ptr, dims / 32, moe_w / 32, plan, s.moe_act, moe_w, item`
- [ ] L266: `try tiles.experts(self.stream, self.k.tiles.fexp_down, 4, s.moe_act, moe_w, 0, lw.experts_down.ptr, moe_w / 32, dims / 32, plan, s.y, dims, items64);`
- [ ] L271: `try self.k.moe.run(self.stream, true, s.mixed, dims, s.slots, lw.experts_up.ptr, dims / 32, moe_w / 32, plan, s.moe_act, moe_w, items);`
- [ ] L272: `try self.k.moe.run(self.stream, false, s.moe_act, moe_w, 0, lw.experts_down.ptr, moe_w / 32, dims / 32, plan, s.y, dims, items);`

### `zig/src/families/flashnext/cuda_batch_side.zig` (11 lines; file-scope aliases: Q4, dims)

- [ ] L7: `const dims = wt.dims;`
- [ ] L156: `const Q4 = wt.Q4;`
- [ ] L159: `fn f(w_ptr: u64, n: usize, k: usize) Q4 {`
- [ ] L160: `var q: Q4 = undefined;`
- [ ] L170: `fn exact(n: usize, k: usize) Q4 {`
- [ ] L171: `var q: Q4 = undefined;`
- [ ] L221: `slots: usize = wt.slots,`
- [ ] L222: `hidden: usize = dims,`
- [ ] L257: `ne.shared[0] = if (c.gu) mkFitq.f(0xB001, wt.moe_w, dims) else mkFitq.exact(wt.moe_w, dims);`
- [ ] L258: `ne.shared[1] = if (c.gu) mkFitq.f(0xB002, wt.moe_w, dims) else mkFitq.exact(wt.moe_w, dims);`
- [ ] L259: `ne.shared[2] = if (c.dn) mkFitq.f(0xB003, dims, wt.moe_w) else mkFitq.exact(dims, wt.moe_w);`

### `zig/src/families/flashnext/cuda_batch_train.zig` (29 lines; file-scope aliases: dims, head_dim, kv_heads, nch, out_k, out_sk, ple_layer, ple_tail_n, q_heads, state_n, streams, wide)

- [ ] L8: `const dims = wt.dims;`
- [ ] L9: `const wide = wt.wide;`
- [ ] L10: `const streams = wt.streams;`
- [ ] L11: `const q_heads = wt.q_heads;`
- [ ] L12: `const kv_heads = wt.kv_heads;`
- [ ] L13: `const head_dim = wt.head_dim;`
- [ ] L14: `const out_k = wt.out_k;`
- [ ] L15: `const nch = wt.nch;`
- [ ] L16: `const out_sk = wt.out_sk;`
- [ ] L17: `const state_n = wt.state_n;`
- [ ] L18: `const ple_layer = wt.ple_layer;`
- [ ] L19: `const ple_tail_n = wt.ple_tail_n;`
- [ ] L27: `for (list) |sp| if (sp.at % 2 != 0 or sp.rows == 0 or sp.at + sp.rows > n or sp.rows > nch * 512 or sp.rows > p.seq.cap) return error.UnexpectedTensor`
- [ ] L41: `try p.m.ngram.rows(&hist, ids[sp.at..][0..sp.rows], emb[sp.at * dims ..][0 .. sp.rows * dims], xs[sp.at * (dims / 32) ..][0 .. sp.rows * (dims / 32)])`
- [ ] L44: `try p.tri.embedRows(p.m.table, base.ids, base.h, dims, streams, n);`
- [ ] L53: `if (layer == ple_layer) {`
- [ ] L59: `try zero(p, p.seq.tail.ptr, ple_tail_n * wide / 2);`
- [ ] L61: `view.h += sp.at * wide * 2;`
- [ ] L62: `view.ple_emb += sp.at * dims * 2;`
- [ ] L63: `view.ple_xs += sp.at * (dims / 32) * 4;`
- [ ] L75: `view.mixed += sp.at * dims * 2;`
- [ ] L76: `view.xsm += sp.at * (dims / 32) * 4;`
- [ ] L81: `if (k.pq != 0) k.pq += sp.at * q_heads * 2 * head_dim * 2;`
- [ ] L82: `if (k.pk != 0) k.pk += sp.at * kv_heads * head_dim * 2;`
- [ ] L83: `if (k.pv != 0) k.pv += sp.at * kv_heads * head_dim * 2;`
- [ ] L84: `if (k.gated != 0) k.gated += sp.at * out_k * 2;`
- [ ] L90: `try zero(p, p.seq.state[li].ptr, state_n);`
- [ ] L95: `if (keep.mix_branch != 0) try p.sumSlices(base.part, keep.mix_branch + sp.at * dims * 2, true, sp.rows * dims, out_sk);`
- [ ] L96: `try p.tri.hcWriteback(base.h + sp.at * wide * 2, base.h + sp.at * wide * 2, base.pss + sp.at * pss_n * 4, base.part, "*fp32", base.inj + sp.at * strea`

### `zig/src/families/flashnext/cuda_batch_head.zig` (11 lines; file-scope aliases: streams, vocab)

- [ ] L7: `const streams = wt.streams;`
- [ ] L8: `const vocab = wt.vocab;`
- [ ] L13: `const wide = dims * streams;`
- [ ] L38: `try self.copy(l.logits, out + row0 * vocab * 2, l.rows * vocab * 2);`
- [ ] L45: `try cuda.memory.download(d, out + (n - 1) * vocab * 2, std.mem.sliceAsBytes(lh)[0 .. vocab * 2]);`
- [ ] L60: `try self.copy(s.inj + k * streams * 2, s.inj + r * streams * 2, streams * 2);`
- [ ] L86: `try self.copy(s.inj, s.inj + r * streams * 2, streams * 2);`
- [ ] L97: `try cuda.memory.download(d, s.logits, std.mem.sliceAsBytes(lh)[0 .. vocab * 2]);`
- [ ] L107: `if (self.m.head.n == vocab) {`
- [ ] L111: `if (self.m.head.n != vocab / 2 or n > s.cap or n > s.head_rows) return error.UnexpectedTensor;`
- [ ] L114: `for (0..n) |r| try c.gather(self.stream, s.head_local + r * vocab, out + r * vocab * 2, vocab / 2);`

### `zig/src/families/flashnext/cuda_batch_lanes.zig` (2 lines; file-scope aliases: none)

- [ ] L108: `if (wt.index_heads != 4 or pass.tri.lanesGlue() == null) return false;`
- [ ] L111: `if (l.seq.kc.len > wt.layers_n / 4 or l.seq.scores != pass.lanes[0].seq.scores or l.pos + l.rows > l.seq.cap) return false;`

### `zig/src/families/flashnext/cuda_kv_lanes.zig` (7 lines; file-scope aliases: none)

- [ ] L49: `const tail_bytes = wt.ple_tail_n * wt.wide * 2;`
- [ ] L53: `return wt.linear_n * (al(conv_bytes) + al(state_bytes)) + al(tail_bytes);`
- [ ] L61: `const layers = wt.attn_n + @intFromBool(head != null);`
- [ ] L163: `const paged: pages.Paged = .{ .base = p.arena.buf.ptr, .table = table, .ids = &.{}, .tokens = p.layout.page_tokens, .own_ids = false, .layers = wt.att`
- [ ] L164: `const conv = try gpa.alloc(cuda.DeviceBuffer, wt.linear_n);`
- [ ] L166: `const state = try gpa.alloc(cuda.DeviceBuffer, wt.linear_n);`
- [ ] L422: `try std.testing.expectEqual(pages.pageBytesOf(256, wt.attn_n + 1), h.pageBytes());`

### `zig/src/families/flashnext/cuda_fitq_experts.zig` (4 lines; file-scope aliases: none)

- [ ] L12: `slots: u32 = wt.slots,`
- [ ] L13: `count: u32 = wt.experts_n,`
- [ ] L14: `width: u32 = wt.moe_w,`
- [ ] L15: `hidden: u32 = wt.dims,`

### `zig/src/families/flashnext/cuda_attn.zig` (1 lines; file-scope aliases: none)

- [ ] L192: `if (proj_n != 13952) return error.UnexpectedTensor;`

### `zig/src/families/flashnext/cuda_head.zig` (5 lines; file-scope aliases: none)

- [ ] L17: `if (!t.is(.bf16, &.{ wt.vocab, wt.dims })) return error.UnexpectedTensor;`
- [ ] L20: `if (t.dtype == .u32 and t.rank == 2 and t.dim(1) == wt.dims / 4) {`
- [ ] L22: `return @import("cuda_tfq3.zig").loadMlx8Dense(gpa, driver, store, "language_model.lm_head", wt.vocab, wt.dims);`
- [ ] L30: `if (w.w.len != wt.vocab * (wt.dims / 8) * 4) return error.UnexpectedTensor;`
- [ ] L31: `return wt.uploadQ4(gpa, driver, w.w, w.s, w.b, wt.vocab, wt.dims / 8);`

### `zig/src/families/flashnext/cuda_config.zig` (14 lines; file-scope aliases: none)

- [ ] L13: `.{ .name = "hidden_size", .value = wt.dims },`
- [ ] L14: `.{ .name = "num_hidden_layers", .value = wt.layers_n },`
- [ ] L17: `.{ .name = "num_attention_heads", .value = wt.q_heads },`
- [ ] L20: `.{ .name = "num_experts", .value = wt.experts_n },`
- [ ] L21: `.{ .name = "moe_intermediate_size", .value = wt.moe_w },`
- [ ] L22: `.{ .name = "hc_count", .value = wt.streams },`
- [ ] L23: `.{ .name = "hc_lowrank", .value = wt.low },`
- [ ] L29: `.{ .name = "indexer_n_heads", .value = wt.index_heads },`
- [ ] L30: `.{ .name = "indexer_head_dim", .value = wt.index_dim },`
- [ ] L38: `pub const partial_rotary: f64 = @as(f64, @floatFromInt(2 * wt.half)) / @as(f64, @floatFromInt(wt.head_dim));`
- [ ] L55: `.{ .name = "ple_embed_dim", .value = .{ .int = wt.dims } },`
- [ ] L194: `for (0..wt.layers_n) |layer| {`
- [ ] L230: `return profileSemantics(text, wt.dims, wt.layers_n);`
- [ ] L373: `for (0..wt.layers_n) |i| try kinds.append(.{ .string = if (wt.linearLayer(i)) "linear_attention" else "full_attention" });`

### `zig/src/families/flashnext/cuda_fitq_admit_cap.zig` (3 lines; file-scope aliases: none)

- [ ] L106: `for (0..wt.layers_n) |l| {`
- [ ] L112: `if (l == wt.ple_layer) n += wt.ple_tail_n * wt.wide * 2;`
- [ ] L279: `const saved = wt.linear_n * (seq.convBytes(.full) - seq.convBytes(.half) + seq.stateBytes(.full) - seq.stateBytes(.half)) + wt.attn_n * 2 * (seq.kvByt`

### `zig/src/families/flashnext/cuda_auto_window.zig` (1 lines; file-scope aliases: none)

- [ ] L129: `.{ .heads = .half, .chunk = 1536, .head = wt.vocab, .dflash = true, .image_fixed = 4096 * wt.dims * 2, .image_per_row = 16 },`

### `zig/src/families/flashnext/cuda_layer_plan.zig` (6 lines; file-scope aliases: none)

- [ ] L51: `pub fn parse(argv: []const []const u8, layers: *[wt.layers_n]usize, why: ?*Why) !Args {`
- [ ] L102: `fn layerList(v: []const u8, out: *[wt.layers_n]usize, why: ?*Why) ![]const usize {`
- [ ] L107: `if (l >= wt.layers_n) return refuse(why, error.BadOption, "--layers {d}: past the model's {d} layers", .{ l, wt.layers_n });`
- [ ] L148: `var buf: [wt.layers_n]usize = undefined;`
- [ ] L178: `var buf: [wt.layers_n]usize = undefined;`
- [ ] L192: `var one: [wt.layers_n]usize = undefined;`


Total: 356 lines.
