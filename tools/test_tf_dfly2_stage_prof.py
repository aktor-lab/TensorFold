#!/usr/bin/env python3
"""Offline CPU source-contract and parser regression tests for dfly2-qsa-stage-prof-v1."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tf_dfly2_stage_prof_parser import SCHEMA_VERSION, STAGES, StageProfError, parse_and_validate

REPO_ROOT = Path(__file__).resolve().parent.parent


def _blank_stages() -> Dict[str, Dict[str, Any]]:
    return {
        st: {
            "status": "skipped_not_run",
            "gpu_ms": None,
            "host_ns": 0,
            "stream_kind": "none",
            "overlap_nested": False,
            "shared_batch": False,
            "shared_batch_size": 0,
            "invocations": 0,
            "cuda_err": 0,
        }
        for st in STAGES
    }


def _header(draft_kind: str = "DFly2-QSA", gqa_kernel_path: str = "control_serial") -> Dict[str, Any]:
    return {
        "record_type": "run_header",
        "schema": SCHEMA_VERSION,
        "run_id": "test-run-1",
        "draft_kind": draft_kind,
        "gqa_kernel_path": gqa_kernel_path,
        "kv8": True,
        "pool_pairs": 4096,
        "keep_full_lone": False,
        "deferred_readback": True,
        "wall_ms": 1797430000000,
    }


def _window(
    req_id: str,
    window_index: int,
    turn_id: int,
    commit_kind: str,
    start_index: int,
    emitted: int,
    verify_rows: int,
    offered: int,
    accepted_raw: int,
    *,
    participants: int = 1,
    keep_expected: bool = False,
    keep_called: bool = False,
    rollback_kind: str = "not_run",
    verify_exec_mode: str = "eager",
    verify_exec_reason: str = "dfly2_capture_hook_bypasses_window_graph",
    stages: Dict[str, Dict[str, Any]] | None = None,
    wall_ns: int = 20_000_000,
    gap_ns: int = 150_000,
) -> Dict[str, Any]:
    return {
        "record_type": "window",
        "schema": SCHEMA_VERSION,
        "run_id": "test-run-1",
        "request_id": req_id,
        "request_id_hash": 123456789,
        "window_index": window_index,
        "turn_id": turn_id,
        "commit_kind": commit_kind,
        "participants": participants,
        "start_index": start_index,
        "emitted": emitted,
        "verify_rows": verify_rows,
        "offered": offered,
        "accepted_raw": accepted_raw,
        "truncated": False,
        "keep_expected": keep_expected,
        "keep_called": keep_called,
        "rollback_kind": rollback_kind,
        "verify_exec_mode": verify_exec_mode,
        "verify_exec_reason": verify_exec_reason,
        "verify_batch_streams": participants,
        "verify_batch_rows": verify_rows * participants,
        "graph_tail_best_queued": False,
        "mask_embed_init_ran": False,
        "copy_h2d_bytes": 4488,
        "copy_d2h_bytes": 448,
        "window_host_wall_ns": wall_ns,
        "loop_gap_ns": gap_ns,
        "has_prev_window": window_index > 0,
        "stages": stages if stages is not None else _blank_stages(),
    }


def _write_jsonl(tmp: Path, rows: list[Dict[str, Any]]) -> Path:
    out = tmp / "trace.jsonl"
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return out


class SourceContractTests(unittest.TestCase):
    def test_default_off_and_no_keep_full_lone_change(self) -> None:
        backend_zig = (REPO_ROOT / "zig/src/core/lanes/backend.zig").read_text(encoding="utf-8")
        self.assertIn("keep_full_lone: bool = false,", backend_zig)
        cuda_lanes = (REPO_ROOT / "zig/src/families/flashnext/cuda_lanes.zig").read_text(encoding="utf-8")
        self.assertNotIn("keep_full_lone = true", cuda_lanes)
        prof_zig = (REPO_ROOT / "zig/src/families/flashnext/dfly2_stage_prof.zig").read_text(encoding="utf-8")
        self.assertIn('std.c.getenv("TF_DFLY2_STAGE_PROF_PATH")', prof_zig)

    def test_no_extra_sync_and_capture_safety_in_profiler(self) -> None:
        prof_zig = (REPO_ROOT / "zig/src/families/flashnext/dfly2_stage_prof.zig").read_text(encoding="utf-8")
        # Strip comments before asserting no sync calls exist in code.
        code_only = "\n".join(line.split("//")[0] for line in prof_zig.splitlines())
        self.assertNotIn("cuEventSynchronize", code_only)
        self.assertNotIn("cuStreamSynchronize", code_only)
        self.assertNotIn("cuCtxSynchronize", code_only)
        self.assertNotIn(".synchronize(", code_only)
        self.assertIn("cuStreamIsCapturing", code_only)
        self.assertIn("skipped_capture", code_only)
        self.assertIn("cuEventQuery", code_only)
        self.assertIn("cuEventElapsedTime", code_only)

    def test_all_core_lanes_commit_sites_observed(self) -> None:
        for rel, expected_min in (
            ("zig/src/core/lanes/backend.zig", 1),
            ("zig/src/core/lanes/engine.zig", 3),
            ("zig/src/core/lanes/open.zig", 3),
            ("zig/src/core/lanes/open_first.zig", 3),
        ):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertGreaterEqual(txt.count("noteCommit("), expected_min, msg=f"missing noteCommit in {rel}")

    def test_dfly2_trunk_vs_serial_heads_separated_and_verify_graph_reasons_recorded(self) -> None:
        dfly2 = (REPO_ROOT / "zig/src/families/flashnext/dfly2_qsa.zig").read_text(encoding="utf-8")
        self.assertIn("beginGpu(.copies_h2d", dfly2)
        self.assertIn("beginGpu(.draft_trunk", dfly2)
        self.assertIn("beginGpu(.draft_heads", dfly2)
        self.assertIn("recordHostOnly(.host_sync", dfly2)
        self.assertIn("recordHostOnly(.copies_d2h", dfly2)
        pw = (REPO_ROOT / "zig/src/families/flashnext/cuda_prompt_windows.zig").read_text(encoding="utf-8")
        self.assertIn("dfly2_capture_hook_bypasses_window_graph", pw)
        self.assertIn("dfly2_capture_hook_bypasses_shared_graph", pw)
        wg = (REPO_ROOT / "zig/src/families/flashnext/cuda_window_graph.zig").read_text(encoding="utf-8")
        self.assertIn("graph_cache_hit_replay", wg)
        self.assertIn("graph_capture_failed_fallback_eager", wg)

    def test_zig_017_type_info_enum_field_names_compatibility(self) -> None:
        prof_zig = (REPO_ROOT / "zig/src/families/flashnext/dfly2_stage_prof.zig").read_text(encoding="utf-8")
        self.assertNotIn('.@"enum".fields', prof_zig)
        self.assertNotIn("field.name", prof_zig)
        self.assertEqual(prof_zig.count('@typeInfo(StageId).@"enum".field_names'), 3)
        # Verify StageId enum order matches parser STAGES tuple 1-to-1 (schema dfly2-qsa-stage-prof-v1).
        m = re.search(r"pub const StageId = enum\(usize\) \{(.*?)\};", prof_zig, flags=re.S)
        self.assertIsNotNone(m)
        parsed = re.findall(r"([a-z0-9_]+)\s*=\s*(\d+)", m.group(1))
        self.assertEqual([name for name, _ in parsed], list(STAGES))
        self.assertEqual([int(idx) for _, idx in parsed], list(range(len(STAGES))))

    def test_all_backend_wrappers_forward_commit_observer_and_keep_null_default(self) -> None:
        backend_zig = (REPO_ROOT / "zig/src/core/lanes/backend.zig").read_text(encoding="utf-8")
        self.assertIn("commit_observer: ?CommitObserver = null,", backend_zig)

        cuda_zig = (REPO_ROOT / "zig/src/native/cuda.zig").read_text(encoding="utf-8")
        self.assertIn(".commit_observer = h.inner.commit_observer", cuda_zig)
        self.assertIn("CUDA host forwards commit_observer across initial and lone verify commits", cuda_zig)

        drafted_zig = (REPO_ROOT / "zig/src/core/lanes/drafted.zig").read_text(encoding="utf-8")
        self.assertIn(".commit_observer = x.target.commit_observer", drafted_zig)
        drafted_test_zig = (REPO_ROOT / "zig/src/core/lanes/drafted_test.zig").read_text(encoding="utf-8")
        self.assertIn("drafted backend forwards target commit_observer across initial and lone commits", drafted_test_zig)

        recorder_zig = (REPO_ROOT / "zig/src/core/lanes/recorder.zig").read_text(encoding="utf-8")
        self.assertIn(".commit_observer = x.inner.commit_observer", recorder_zig)
        recorder_test_zig = (REPO_ROOT / "zig/src/core/lanes/recorder_test.zig").read_text(encoding="utf-8")
        self.assertIn("recorded backend forwards commit_observer across initial and lone commits", recorder_test_zig)

        prof_zig = (REPO_ROOT / "zig/src/families/flashnext/dfly2_stage_prof.zig").read_text(encoding="utf-8")
        self.assertIn("const w = p.ensureWindow(ev.stream, true) orelse return;", prof_zig)


class ParserRegressionTests(unittest.TestCase):
    def test_lone_skip_keep_and_async_side_rollback_and_plain_graph_replay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            st0 = _blank_stages()
            st0["verify"].update(status="ok", gpu_ms=5.1, host_ns=300_000, stream_kind="main", invocations=1)
            st0["verify_draws"].update(status="host_only", host_ns=5_200_000, stream_kind="host", invocations=1)
            st0["accept_rollback"].update(
                status="ok",
                gpu_ms=0.42,
                host_ns=80_000,
                stream_kind="side_rollback",
                overlap_nested=True,
                invocations=1,
            )
            st0["qsa_prep"].update(status="ok", gpu_ms=0.05, host_ns=20_000, stream_kind="main", invocations=1)
            st0["copies_h2d"].update(status="ok", gpu_ms=0.04, host_ns=35_000, stream_kind="main", invocations=1)
            st0["draft_trunk"].update(status="ok", gpu_ms=7.8, host_ns=250_000, stream_kind="main", invocations=1)
            st0["draft_heads"].update(status="ok", gpu_ms=10.2, host_ns=400_000, stream_kind="main", invocations=1)
            st0["host_sync"].update(status="host_only", host_ns=17_900_000, stream_kind="host", invocations=1)
            st0["copies_d2h"].update(status="host_only", host_ns=25_000, stream_kind="host", invocations=1)

            # Second lone window: full accept (keep_expected=False, keep_called=False, rollback skipped_not_run).
            st1 = _blank_stages()
            st1["verify"].update(status="ok", gpu_ms=5.0, host_ns=280_000, stream_kind="main", invocations=1)
            st1["verify_draws"].update(status="host_only", host_ns=5_100_000, stream_kind="host", invocations=1)
            st1["qsa_prep"].update(status="ok", gpu_ms=0.05, host_ns=18_000, stream_kind="main", invocations=1)
            st1["draft_trunk"].update(status="ok", gpu_ms=7.7, host_ns=240_000, stream_kind="main", invocations=1)
            st1["draft_heads"].update(status="ok", gpu_ms=10.1, host_ns=390_000, stream_kind="main", invocations=1)

            rows = [
                _header(),
                _window(
                    "req-1",
                    0,
                    0,
                    "initial",
                    0,
                    1,
                    0,
                    0,
                    0,
                    verify_exec_mode="not_run",
                    verify_exec_reason="not_run",
                ),
                _window(
                    "req-1",
                    1,
                    1,
                    "lone",
                    1,
                    3,
                    8,
                    7,
                    2,
                    keep_expected=True,
                    keep_called=True,
                    rollback_kind="gpu_replay",
                    stages=st0,
                ),
                _window(
                    "req-1",
                    2,
                    2,
                    "lone",
                    4,
                    8,
                    8,
                    7,
                    7,
                    keep_expected=False,
                    keep_called=False,
                    rollback_kind="settle_noop",
                    stages=st1,
                ),
                {
                    "record_type": "stream_summary",
                    "schema": SCHEMA_VERSION,
                    "run_id": "test-run-1",
                    "request_id": "req-1",
                    "request_id_hash": 123456789,
                    "windows": 3,
                    "total_emitted": 12,
                },
            ]
            rep = parse_and_validate(_write_jsonl(Path(td), rows))
            self.assertEqual(rep["requests"]["req-1"]["emitted"], 12)
            self.assertEqual(rep["requests"]["req-1"]["overlap_nested_events"], 1)
            self.assertEqual(rep["verify_mode_counts"]["eager"], 2)
            self.assertEqual(rep["verify_reason_counts"]["dfly2_capture_hook_bypasses_window_graph"], 2)

    def test_shared_batch_dedup_and_pipelined_and_capture_skip_and_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            st_shared = _blank_stages()
            st_shared["verify"].update(
                status="ok",
                gpu_ms=8.5,
                host_ns=400_000,
                stream_kind="main",
                shared_batch=True,
                shared_batch_size=2,
                invocations=1,
            )
            st_shared["draft_trunk"].update(
                status="skipped_capture",
                gpu_ms=None,
                host_ns=120_000,
                stream_kind="main",
                shared_batch=True,
                shared_batch_size=2,
                invocations=1,
            )
            st_shared["draft_heads"].update(
                status="unavailable_not_ready",
                gpu_ms=None,
                host_ns=200_000,
                stream_kind="main",
                shared_batch=True,
                shared_batch_size=2,
                invocations=1,
            )
            rows = [
                _header(),
                _window(
                    "sA",
                    0,
                    5,
                    "shared",
                    0,
                    4,
                    8,
                    7,
                    3,
                    participants=2,
                    keep_expected=True,
                    keep_called=True,
                    verify_exec_mode="eager",
                    verify_exec_reason="dfly2_capture_hook_bypasses_shared_graph",
                    stages=st_shared,
                ),
                _window(
                    "sB",
                    0,
                    5,
                    "shared",
                    0,
                    2,
                    8,
                    7,
                    1,
                    participants=2,
                    keep_expected=True,
                    keep_called=True,
                    verify_exec_mode="eager",
                    verify_exec_reason="dfly2_capture_hook_bypasses_shared_graph",
                    stages=st_shared,
                ),
                _window(
                    "sC",
                    0,
                    6,
                    "pipelined",
                    0,
                    1,
                    1,
                    0,
                    0,
                    verify_exec_mode="graph_replay",
                    verify_exec_reason="round_graph_cache_hit_replay",
                ),
                _window(
                    "sC",
                    1,
                    7,
                    "land_inflight",
                    1,
                    1,
                    1,
                    0,
                    0,
                    verify_exec_mode="graph_replay",
                    verify_exec_reason="round_graph_cache_hit_replay",
                ),
            ]
            rep = parse_and_validate(_write_jsonl(Path(td), rows))
            # Shared verify turn 5 (8.5 ms) must be counted ONCE across sA and sB, not 17.0 ms.
            self.assertAlmostEqual(rep["dedup_shared_gpu_ms_by_stage"]["verify"], 8.5, places=6)
            self.assertEqual(rep["commit_kind_counts"]["pipelined"], 1)
            self.assertEqual(rep["commit_kind_counts"]["land_inflight"], 1)
            self.assertEqual(rep["status_counts"]["draft_trunk"]["skipped_capture"], 2)
            self.assertEqual(rep["status_counts"]["draft_heads"]["unavailable_not_ready"], 2)

    def test_rejects_fabricated_zero_gpu_ms_on_non_ok_status(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad = _blank_stages()
            bad["draft_trunk"].update(status="event_error", gpu_ms=0.0, host_ns=100, stream_kind="main", invocations=1, cuda_err=700)
            rows = [_header(), _window("req-bad", 0, 1, "lone", 0, 1, 8, 7, 0, stages=bad)]
            with self.assertRaises(StageProfError):
                parse_and_validate(_write_jsonl(Path(td), rows))

    def test_rejects_keep_full_lone_true_in_header(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            h = _header()
            h["keep_full_lone"] = True
            with self.assertRaises(StageProfError):
                parse_and_validate(_write_jsonl(Path(td), [h]))

    def test_c1_strict_committed_coverage_accepts_full_trace_and_rejects_epoch490_collapse(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hdr = _header()
            hdr.update(weight_path="fitq", linear_code="t6", linear_dispatch="cuda_fitq_dense_kit", gqa_kernel_path="split_k")
            st_init = _blank_stages()
            st_init["draft_trunk"].update(status="ok", gpu_ms=4.1, host_ns=150_000, stream_kind="main", shared_batch_size=1, invocations=1)
            st_init["draft_heads"].update(status="ok", gpu_ms=6.2, host_ns=220_000, stream_kind="main", shared_batch_size=1, invocations=1)
            st_init["host_sync"].update(status="host_only", host_ns=10_500_000, stream_kind="host", shared_batch_size=1, invocations=1)

            st_lone = _blank_stages()
            st_lone["verify"].update(status="ok", gpu_ms=5.0, host_ns=250_000, stream_kind="main", shared_batch_size=1, invocations=1)
            st_lone["verify_draws"].update(status="host_only", host_ns=5_100_000, stream_kind="host", shared_batch_size=1, invocations=1)
            st_lone["draft_trunk"].update(status="ok", gpu_ms=4.0, host_ns=140_000, stream_kind="main", shared_batch_size=1, invocations=1)
            st_lone["draft_heads"].update(status="ok", gpu_ms=6.1, host_ns=210_000, stream_kind="main", shared_batch_size=1, invocations=1)
            st_lone["host_sync"].update(status="host_only", host_ns=10_300_000, stream_kind="host", shared_batch_size=1, invocations=1)

            good_rows = [
                hdr,
                _window("req-a", 0, 0, "initial", 0, 1, 0, 0, 0, verify_exec_mode="not_run", verify_exec_reason="not_run", stages=st_init, gap_ns=0),
                _window("req-a", 1, 1, "lone", 1, 3, 8, 7, 2, keep_expected=True, keep_called=True, rollback_kind="gpu_replay", stages=st_lone),
                {"record_type": "stream_summary", "schema": SCHEMA_VERSION, "run_id": "test-run-1", "request_id": "req-a", "request_id_hash": 123456789, "windows": 2, "total_emitted": 4},
                _window("req-b", 0, 0, "initial", 0, 1, 0, 0, 0, verify_exec_mode="not_run", verify_exec_reason="not_run", stages=st_init, gap_ns=0),
                _window("req-b", 1, 2, "lone", 1, 8, 8, 7, 7, keep_expected=False, keep_called=False, rollback_kind="settle_noop", stages=st_lone),
                {"record_type": "stream_summary", "schema": SCHEMA_VERSION, "run_id": "test-run-1", "request_id": "req-b", "request_id_hash": 987654321, "windows": 2, "total_emitted": 9},
            ]
            rep = parse_and_validate(_write_jsonl(Path(td), good_rows), require_committed=True)
            self.assertEqual(rep["commit_kind_counts"], {"initial": 2, "lone": 2})
            self.assertEqual(rep["requests"]["req-a"]["emitted"], 4)
            self.assertEqual(rep["requests"]["req-b"]["emitted"], 9)

            # Negative: EA epoch 490 failure shape (dropped commit_observer -> 1 uncommitted window per request).
            bad_rows = [hdr]
            for j in range(4):
                rid = f"req-{j}"
                bad_rows.append(_window(rid, 0, 0, "uncommitted", 0, 0, 8, 0, 0, stages=st_lone, gap_ns=0))
                bad_rows.append({"record_type": "stream_summary", "schema": SCHEMA_VERSION, "run_id": "test-run-1", "request_id": rid, "request_id_hash": 100 + j, "windows": 1, "total_emitted": 0})
            self.assertEqual(len(bad_rows), 9)
            with self.assertRaises(StageProfError):
                parse_and_validate(_write_jsonl(Path(td), bad_rows), require_committed=True)


if __name__ == "__main__":
    unittest.main()
