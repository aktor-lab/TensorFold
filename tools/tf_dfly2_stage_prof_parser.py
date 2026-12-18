#!/usr/bin/env python3
"""Offline parser and strict validator for `dfly2-qsa-stage-prof-v1` JSONL traces.

Fail-closed validation rules:
- Exact schema version (`dfly2-qsa-stage-prof-v1`).
- Valid run header with `keep_full_lone == False` and `deferred_readback == True`.
- Per-request contiguous window indices (0..W-1) and monotonic non-overlapping commit output spans.
- Strict stage status vs `gpu_ms` consistency:
  - `status == "ok"` MUST have finite non-negative float `gpu_ms`.
  - Every non-`"ok"` status (`skipped_not_run`, `host_only`, `skipped_capture`, `pool_exhausted`,
    `unavailable_not_ready`, `event_error`, `incomplete`) MUST have `gpu_ms is None` (never fabricated 0).
- Explicit verify execution mode & reason validation (`graph_replay`, `graph_capture`, `graph_update`,
  `eager`, `fallback`, `not_run`).
- Shared-batch deduplication by `(turn_id, stage)` so multi-stream shared GPU work is never double-counted.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCHEMA_VERSION = "dfly2-qsa-stage-prof-v1"
STAGES = (
    "verify",
    "verify_draws",
    "accept_rollback",
    "qsa_prep",
    "copies_h2d",
    "draft_trunk",
    "draft_heads",
    "copies_d2h",
    "host_sync",
)
VALID_STATUSES = {
    "skipped_not_run",
    "ok",
    "host_only",
    "skipped_capture",
    "pool_exhausted",
    "unavailable_not_ready",
    "event_error",
    "incomplete",
}
VALID_STREAM_KINDS = {"none", "main", "side_rollback", "host"}
VALID_COMMIT_KINDS = {"initial", "lone", "shared", "pipelined", "land_inflight", "uncommitted"}
VALID_VERIFY_MODES = {"not_run", "graph_replay", "graph_capture", "graph_update", "eager", "fallback"}
VALID_ROLLBACK_KINDS = {"not_run", "gpu_replay", "settle_noop", "idempotent_noop"}
VALID_WEIGHT_PATHS = {"bf16", "fitq", "none"}
VALID_LINEAR_CODES = {"bf16", "plain8", "t6", "t4", "none"}
VALID_LINEAR_DISPATCHES = {"glm_mm_bf16", "cuda_fitq_dense_kit", "none"}
VALID_GQA_PATHS = {"control_serial", "split_k", "none"}

# Per-draftBatch exact kernel call invariants for Qwen4-35B-A3B B8 DFly2-QSA:
# - FITQ: 1 eh_proj + 5*4 trunk + 1 hc.kv + 7*3 hc (guq, down, o) = 43 fitq_linear_calls, 0 bf16_linear_calls.
# - BF16: 1 eh_proj + 5*4 trunk + 1 hc.w_h + 1 hc.kv + 7*3 hc (w_e, down, o) = 44 bf16_linear_calls, 0 fitq_linear_calls.
# - GQA: 5 trunk + 7 causal HC = 12 GQA calls per draftBatch (exclusively control_serial OR split_k).
FITQ_LINEAR_CALLS_PER_BATCH = 43
BF16_LINEAR_CALLS_PER_BATCH = 44
GQA_CALLS_PER_BATCH = 12


class StageProfError(ValueError):
    pass


def parse_and_validate(path: Path, *, require_committed: bool = False) -> Dict[str, Any]:
    headers: List[Dict[str, Any]] = []
    windows_by_req: Dict[str, List[Dict[str, Any]]] = {}
    summaries_by_req: Dict[str, Dict[str, Any]] = {}

    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise StageProfError(f"line {lineno}: invalid JSON: {exc}") from exc
            if not isinstance(rec, dict):
                raise StageProfError(f"line {lineno}: record must be an object")
            if rec.get("schema") != SCHEMA_VERSION:
                raise StageProfError(f"line {lineno}: bad schema {rec.get('schema')!r}")
            rtype = rec.get("record_type")
            if rtype == "run_header":
                if rec.get("keep_full_lone") is not False:
                    raise StageProfError(f"line {lineno}: keep_full_lone must be false")
                if rec.get("deferred_readback") is not True:
                    raise StageProfError(f"line {lineno}: deferred_readback must be true")
                _validate_run_header_dispatch(rec, lineno)
                headers.append(rec)
            elif rtype == "window":
                _validate_window(rec, lineno)
                req_id = rec["request_id"]
                windows_by_req.setdefault(req_id, []).append(rec)
            elif rtype == "stream_summary":
                req_id = rec.get("request_id")
                if not isinstance(req_id, str) or not req_id:
                    raise StageProfError(f"line {lineno}: stream_summary missing request_id")
                if req_id in summaries_by_req:
                    raise StageProfError(f"line {lineno}: duplicate stream_summary for {req_id}")
                summaries_by_req[req_id] = rec
            else:
                raise StageProfError(f"line {lineno}: unknown record_type {rtype!r}")

    if not headers:
        raise StageProfError("missing run_header record")

    req_reports: Dict[str, Dict[str, Any]] = {}
    turn_stage_gpu_ms: Dict[Tuple[int, str], float] = {}
    verify_mode_counts: Dict[str, int] = {}
    verify_reason_counts: Dict[str, int] = {}
    commit_kind_counts: Dict[str, int] = {}
    status_counts: Dict[str, Dict[str, int]] = {st: {} for st in STAGES}

    for req_id, wins in windows_by_req.items():
        expected_out_idx = 0
        req_emitted = 0
        req_offered = 0
        req_accepted_raw = 0
        req_wall_ns = 0
        req_gap_ns = 0
        req_stage_gpu = {st: 0.0 for st in STAGES}
        req_stage_host_ns = {st: 0 for st in STAGES}
        req_stage_ok = {st: 0 for st in STAGES}
        req_overlap_count = 0

        for idx, w in enumerate(wins):
            if w["window_index"] != idx:
                raise StageProfError(
                    f"request {req_id}: non-contiguous window_index {w['window_index']} != {idx}"
                )
            ck = w["commit_kind"]
            commit_kind_counts[ck] = commit_kind_counts.get(ck, 0) + 1
            if require_committed and ck == "uncommitted":
                raise StageProfError(
                    f"request {req_id} window {idx}: uncommitted window forbidden under strict C1 coverage"
                )
            if ck != "uncommitted":
                if w["start_index"] != expected_out_idx:
                    raise StageProfError(
                        f"request {req_id} window {idx}: output start_index {w['start_index']} != expected {expected_out_idx}"
                    )
                expected_out_idx += w["emitted"]

            req_emitted += w["emitted"]
            req_offered += w["offered"]
            req_accepted_raw += w["accepted_raw"]
            req_wall_ns += w["window_host_wall_ns"]
            req_gap_ns += w["loop_gap_ns"]

            vm = w["verify_exec_mode"]
            vr = w["verify_exec_reason"]
            verify_mode_counts[vm] = verify_mode_counts.get(vm, 0) + 1
            verify_reason_counts[vr] = verify_reason_counts.get(vr, 0) + 1

            for st in STAGES:
                sd = w["stages"][st]
                status = sd["status"]
                status_counts[st][status] = status_counts[st].get(status, 0) + 1
                req_stage_host_ns[st] += sd["host_ns"]
                if sd["overlap_nested"]:
                    req_overlap_count += 1
                if status == "ok":
                    req_stage_gpu[st] += sd["gpu_ms"]
                    req_stage_ok[st] += 1
                    if sd["shared_batch"]:
                        key = (w["turn_id"], st)
                        if key not in turn_stage_gpu_ms:
                            turn_stage_gpu_ms[key] = sd["gpu_ms"]

        if req_id in summaries_by_req:
            summ = summaries_by_req[req_id]
            if summ.get("windows") != len(wins):
                raise StageProfError(
                    f"request {req_id}: summary windows {summ.get('windows')} != observed {len(wins)}"
                )
            if summ.get("total_emitted") != req_emitted:
                raise StageProfError(
                    f"request {req_id}: summary total_emitted {summ.get('total_emitted')} != observed {req_emitted}"
                )

        req_reports[req_id] = {
            "windows": len(wins),
            "emitted": req_emitted,
            "offered": req_offered,
            "accepted_raw": req_accepted_raw,
            "window_host_wall_ms": req_wall_ns / 1e6,
            "loop_gap_ms": req_gap_ns / 1e6,
            "stage_gpu_ms": req_stage_gpu,
            "stage_gpu_ok_windows": req_stage_ok,
            "stage_host_ms": {st: ns / 1e6 for st, ns in req_stage_host_ns.items()},
            "overlap_nested_events": req_overlap_count,
        }

    return {
        "schema": SCHEMA_VERSION,
        "header": headers[0],
        "requests": req_reports,
        "commit_kind_counts": commit_kind_counts,
        "verify_mode_counts": verify_mode_counts,
        "verify_reason_counts": verify_reason_counts,
        "status_counts": status_counts,
        "dedup_shared_gpu_ms_by_stage": {
            st: sum(ms for (_, s), ms in turn_stage_gpu_ms.items() if s == st) for st in STAGES
        },
    }


def _validate_run_header_dispatch(rec: Dict[str, Any], lineno: int) -> None:
    gqa = rec.get("gqa_kernel_path")
    if gqa is not None and gqa not in VALID_GQA_PATHS:
        raise StageProfError(f"line {lineno}: bad gqa_kernel_path {gqa!r}")
    wp = rec.get("weight_path")
    lc = rec.get("linear_code")
    ld = rec.get("linear_dispatch")
    if wp is None and lc is None and ld is None:
        return
    if wp not in VALID_WEIGHT_PATHS:
        raise StageProfError(f"line {lineno}: bad weight_path {wp!r}")
    if lc not in VALID_LINEAR_CODES:
        raise StageProfError(f"line {lineno}: bad linear_code {lc!r}")
    if ld not in VALID_LINEAR_DISPATCHES:
        raise StageProfError(f"line {lineno}: bad linear_dispatch {ld!r}")
    if wp == "bf16" and (lc != "bf16" or ld != "glm_mm_bf16"):
        raise StageProfError(f"line {lineno}: bf16 weight_path mismatch (linear_code={lc!r}, linear_dispatch={ld!r})")
    if wp == "fitq" and (lc not in {"plain8", "t6", "t4"} or ld != "cuda_fitq_dense_kit"):
        raise StageProfError(f"line {lineno}: fitq weight_path mismatch (linear_code={lc!r}, linear_dispatch={ld!r})")
    if wp == "none" and (lc != "none" or ld != "none"):
        raise StageProfError(f"line {lineno}: none weight_path mismatch (linear_code={lc!r}, linear_dispatch={ld!r})")


_KV_RE = re.compile(r"([a-zA-Z0-9_]+)=([^\s,)]+)")


def _parse_kv_fields(line: str) -> Dict[str, str]:
    return {m.group(1): m.group(2) for m in _KV_RE.finditer(line)}


def verify_dispatch_log(
    log_text: str,
    *,
    expected_weight_path: str,
    expected_linear_code: str,
    expected_gqa_kernel_path: str,
    expected_fitq_sha256: Optional[str] = None,
    require_shutdown: bool = True,
) -> Dict[str, Any]:
    """Fail-closed proof parser for TensorFold `engine.log` DFly2-QSA startup + live dispatch records."""
    if expected_weight_path not in ("bf16", "fitq"):
        raise StageProfError(f"unsupported expected_weight_path {expected_weight_path!r}")
    if expected_gqa_kernel_path not in ("control_serial", "split_k"):
        raise StageProfError(f"unsupported expected_gqa_kernel_path {expected_gqa_kernel_path!r}")
    want_dispatch = "cuda_fitq_dense_kit" if expected_weight_path == "fitq" else "glm_mm_bf16"
    want_gqa_split = "true" if expected_gqa_kernel_path == "split_k" else "false"

    load_lines: List[Dict[str, str]] = []
    first_lines: List[Dict[str, str]] = []
    shutdown_lines: List[Dict[str, str]] = []
    for raw in log_text.splitlines():
        if "dfly2-qsa: loaded " in raw:
            load_lines.append(_parse_kv_fields(raw))
        elif "dfly2-qsa: first draft batch executed" in raw:
            first_lines.append(_parse_kv_fields(raw))
        elif "dfly2-qsa: shutdown dispatch summary" in raw:
            shutdown_lines.append(_parse_kv_fields(raw))

    if len(load_lines) != 1:
        raise StageProfError(f"expected exactly 1 dfly2-qsa load line, found {len(load_lines)}")
    if len(first_lines) != 1:
        raise StageProfError(f"expected exactly 1 dfly2-qsa first draft batch line, found {len(first_lines)}")
    if require_shutdown and len(shutdown_lines) != 1:
        raise StageProfError(f"expected exactly 1 dfly2-qsa shutdown dispatch summary line, found {len(shutdown_lines)}")

    ld = load_lines[0]
    if ld.get("weight_path") != expected_weight_path:
        raise StageProfError(f"load weight_path={ld.get('weight_path')!r} != {expected_weight_path!r}")
    if ld.get("linear_code") != expected_linear_code:
        raise StageProfError(f"load linear_code={ld.get('linear_code')!r} != {expected_linear_code!r}")
    if ld.get("linear_dispatch") != want_dispatch:
        raise StageProfError(f"load linear_dispatch={ld.get('linear_dispatch')!r} != {want_dispatch!r}")
    if ld.get("gqa_kernel_path") != expected_gqa_kernel_path:
        raise StageProfError(f"load gqa_kernel_path={ld.get('gqa_kernel_path')!r} != {expected_gqa_kernel_path!r}")
    if ld.get("gqa_split") != want_gqa_split:
        raise StageProfError(f"load gqa_split={ld.get('gqa_split')!r} != {want_gqa_split!r}")
    if ld.get("persistent_drafter_kv") != "0B":
        raise StageProfError(f"load persistent_drafter_kv={ld.get('persistent_drafter_kv')!r} != '0B'")
    if not ld.get("resolved_file"):
        raise StageProfError("load missing resolved_file")
    if expected_weight_path == "fitq":
        sha = ld.get("fitq_weights_sha256", "")
        if not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise StageProfError(f"load missing/invalid fitq_weights_sha256={sha!r}")
        if expected_fitq_sha256 is not None and sha != expected_fitq_sha256:
            raise StageProfError(f"load fitq_weights_sha256={sha} != expected {expected_fitq_sha256}")
        if ld.get("fitq_linear_tensors") != "43" or ld.get("fitq_exact_tensors") != "30":
            raise StageProfError(
                f"load unexpected FITQ tensor counts: linear={ld.get('fitq_linear_tensors')!r}, exact={ld.get('fitq_exact_tensors')!r}"
            )

    def _check_counts(rec: Dict[str, str], batches: int, label: str) -> Dict[str, int]:
        if rec.get("weight_path") != expected_weight_path or rec.get("linear_code") != expected_linear_code:
            raise StageProfError(f"{label}: weight_path/linear_code mismatch")
        if rec.get("linear_dispatch") != want_dispatch or rec.get("gqa_kernel_path") != expected_gqa_kernel_path:
            raise StageProfError(f"{label}: dispatch/gqa mismatch")
        bf16_c = int(rec["bf16_linear_calls"])
        fitq_c = int(rec["fitq_linear_calls"])
        ctrl_c = int(rec["gqa_control_calls"])
        split_c = int(rec["gqa_split_calls"])
        if batches <= 0:
            raise StageProfError(f"{label}: non-positive draft_batches={batches}")
        if expected_weight_path == "fitq":
            if bf16_c != 0 or fitq_c != batches * FITQ_LINEAR_CALLS_PER_BATCH:
                raise StageProfError(f"{label}: FITQ linear calls invalid (bf16={bf16_c}, fitq={fitq_c}, batches={batches})")
        else:
            if fitq_c != 0 or bf16_c != batches * BF16_LINEAR_CALLS_PER_BATCH:
                raise StageProfError(f"{label}: BF16 linear calls invalid (bf16={bf16_c}, fitq={fitq_c}, batches={batches})")
        if expected_gqa_kernel_path == "split_k":
            if ctrl_c != 0 or split_c != batches * GQA_CALLS_PER_BATCH:
                raise StageProfError(f"{label}: split_k GQA calls invalid (ctrl={ctrl_c}, split={split_c}, batches={batches})")
        else:
            if split_c != 0 or ctrl_c != batches * GQA_CALLS_PER_BATCH:
                raise StageProfError(f"{label}: control_serial GQA calls invalid (ctrl={ctrl_c}, split={split_c}, batches={batches})")
        return dict(batches=batches, bf16_linear_calls=bf16_c, fitq_linear_calls=fitq_c, gqa_control_calls=ctrl_c, gqa_split_calls=split_c)

    first_counts = _check_counts(first_lines[0], 1, "first_batch")
    shut_counts = None
    if shutdown_lines:
        sh = shutdown_lines[0]
        shut_counts = _check_counts(sh, int(sh["draft_batches"]), "shutdown")
    return {"load": ld, "first_batch": first_counts, "shutdown": shut_counts}


def _validate_window(w: Dict[str, Any], lineno: int) -> None:
    req_id = w.get("request_id")
    if not isinstance(req_id, str) or not req_id:
        raise StageProfError(f"line {lineno}: missing request_id")
    for key in (
        "request_id_hash",
        "window_index",
        "turn_id",
        "participants",
        "start_index",
        "emitted",
        "verify_rows",
        "offered",
        "accepted_raw",
        "window_host_wall_ns",
        "loop_gap_ns",
    ):
        val = w.get(key)
        if not isinstance(val, int) or isinstance(val, bool) or val < 0:
            raise StageProfError(f"line {lineno}: invalid integer field {key}={val!r}")
    if w.get("commit_kind") not in VALID_COMMIT_KINDS:
        raise StageProfError(f"line {lineno}: bad commit_kind {w.get('commit_kind')!r}")
    if w.get("verify_exec_mode") not in VALID_VERIFY_MODES:
        raise StageProfError(f"line {lineno}: bad verify_exec_mode {w.get('verify_exec_mode')!r}")
    if not isinstance(w.get("verify_exec_reason"), str) or not w["verify_exec_reason"]:
        raise StageProfError(f"line {lineno}: empty verify_exec_reason")
    if w.get("rollback_kind") not in VALID_ROLLBACK_KINDS:
        raise StageProfError(f"line {lineno}: bad rollback_kind {w.get('rollback_kind')!r}")
    if w.get("verify_exec_mode") != "not_run" and w.get("verify_rows", 0) == 0:
        raise StageProfError(f"line {lineno}: verify_exec_mode set with verify_rows=0")

    stages = w.get("stages")
    if not isinstance(stages, dict):
        raise StageProfError(f"line {lineno}: missing stages map")
    for st in STAGES:
        if st not in stages or not isinstance(stages[st], dict):
            raise StageProfError(f"line {lineno}: missing stage {st!r}")
        sd = stages[st]
        status = sd.get("status")
        if status not in VALID_STATUSES:
            raise StageProfError(f"line {lineno}: stage {st} invalid status {status!r}")
        if sd.get("stream_kind") not in VALID_STREAM_KINDS:
            raise StageProfError(f"line {lineno}: stage {st} invalid stream_kind {sd.get('stream_kind')!r}")
        gpu_ms = sd.get("gpu_ms")
        if status == "ok":
            if not isinstance(gpu_ms, (int, float)) or isinstance(gpu_ms, bool) or not math.isfinite(gpu_ms) or gpu_ms < 0:
                raise StageProfError(f"line {lineno}: stage {st} ok must have finite non-negative gpu_ms, got {gpu_ms!r}")
        else:
            if gpu_ms is not None:
                raise StageProfError(
                    f"line {lineno}: stage {st} status {status!r} must have gpu_ms=null (no fabricated zeros), got {gpu_ms!r}"
                )
        host_ns = sd.get("host_ns")
        if not isinstance(host_ns, int) or isinstance(host_ns, bool) or host_ns < 0:
            raise StageProfError(f"line {lineno}: stage {st} invalid host_ns {host_ns!r}")
        if not isinstance(sd.get("overlap_nested"), bool):
            raise StageProfError(f"line {lineno}: stage {st} overlap_nested must be bool")
        if not isinstance(sd.get("shared_batch"), bool):
            raise StageProfError(f"line {lineno}: stage {st} shared_batch must be bool")


def main(argv: List[str]) -> int:
    if len(argv) != 2:
        print(f"Usage: {argv[0]} <stage_prof.jsonl>", file=sys.stderr)
        return 2
    report = parse_and_validate(Path(argv[1]))
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
