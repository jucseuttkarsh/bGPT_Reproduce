#!/usr/bin/env python3
"""
Post-hoc statistical and error analysis for bGPT CPU States evaluation outputs.

Pure Python standard library (zero PyTorch / GPU / external dependencies).
Reads outputs produced by `evaluate_cpu_states_bgpt.py` (and optionally
`evaluate_cpu_bpb_bgpt.py`) and generates:
  - `cpu_analysis_report.json`  (structured machine-readable analysis)
  - `cpu_analysis_report.md`    (report-ready Markdown summary tables)

Includes:
  - Verified comparison against paper Table 6 (arXiv:2402.19155)
  - Micro-averaged byte-wise accuracy, exact 16-byte state accuracy, and
    full-trace exact match rate
  - Wilson 95% confidence intervals (proportion reference) AND deterministic
    file-cluster bootstrap 95% confidence intervals (accounts for within-trace
    byte correlation!)
  - Stratified accuracy by future trace length buckets (vs. paper avg ~128)
  - First-mismatch state/offset distribution and worst-performing files
  - Optional deep per-field (`PC`, `ACC`, `IR`, `Registers A-J`) and per-opcode
    error breakdown when `--predictions-dir` and `--test-dir` are supplied.

IMPORTANT: This script has NOT been executed in the preparation environment.
"""

import argparse
import csv
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import evaluate_cpu_states_bgpt as ev


# Exact opcode map verified from upstream cpu-simulation.py (lines 17-39)
OPCODE_NAMES: Dict[int, str] = {
    0: "HLT",
    1: "CLR",
    2: "INC",
    3: "DEC",
    4: "SHL",
    5: "SHR",
    6: "ROL",
    7: "ROR",
    8: "NOT",
    9: "PUSH",
    10: "POP",
    11: "LOADI",
    12: "SWAP",
    13: "ADD",
    14: "SUB",
    15: "MUL",
    16: "DIV",
    17: "AND",
    18: "OR",
    19: "XOR",
    20: "MOV",
}

PAPER_TABLE_6: List[Dict[str, Any]] = [
    {"model": "bGPT^4 (10^4 train)", "bpb": 0.6924, "acc_percent": 27.2404},
    {"model": "bGPT^5 (10^5 train)", "bpb": 0.0969, "acc_percent": 99.9702},
    {"model": "bGPT^6 (10^6 train)", "bpb": 0.0969, "acc_percent": 99.9961},
]

LENGTH_BUCKETS: List[Tuple[str, int, int]] = [
    ("1-16", 1, 16),
    ("17-64", 17, 64),
    ("65-128", 65, 128),
    ("129-192", 129, 192),
    ("193-256", 193, 256),
    (">256", 257, 10**9),
]


def _field_name_for_offset(offset: int) -> str:
    if offset == 0:
        return "PC"
    if offset == 1:
        return "ACC"
    if 2 <= offset <= 5:
        return f"IR[{offset - 2}]"
    if 6 <= offset <= 15:
        return f"REG_{chr(ord('A') + offset - 6)}"
    return f"BYTE_{offset}"


def _field_group_for_offset(offset: int) -> str:
    if offset == 0:
        return "PC"
    if offset == 1:
        return "ACC"
    if 2 <= offset <= 5:
        return "IR"
    if 6 <= offset <= 15:
        return "Registers_A_J"
    return "Other"


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> Optional[Dict[str, float]]:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return None
    if successes < 0 or successes > total:
        raise ValueError(f"Invalid counts for Wilson CI: successes={successes}, total={total}")
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    low = max(0.0, center - half_width)
    high = min(1.0, center + half_width)
    return {"point": p, "low": low, "high": high}


def cluster_bootstrap_ratio_ci(
    pairs: Sequence[Tuple[int, int]],
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Optional[Dict[str, float]]:
    """
    Deterministic file-cluster bootstrap CI for micro-averaged ratios
    `sum(numerators) / sum(denominators)`.

    Accounts for within-file correlation across bytes/states (more statistically
    honest than an IID byte binomial CI when errors cluster in long traces).
    """
    n = len(pairs)
    if n == 0:
        return None
    total_den = sum(d for _, d in pairs)
    if total_den <= 0:
        return None
    point = sum(num for num, _ in pairs) / total_den
    if n == 1:
        return {"point": point, "low": point, "high": point, "n_resamples": 0, "seed": seed}

    rng = random.Random(seed)
    estimates: List[float] = []
    for _ in range(n_resamples):
        num_sum = 0
        den_sum = 0
        for _ in range(n):
            num, den = pairs[rng.randrange(n)]
            num_sum += num
            den_sum += den
        if den_sum > 0:
            estimates.append(num_sum / den_sum)

    if not estimates:
        return None
    estimates.sort()
    low_idx = max(0, min(len(estimates) - 1, int(math.floor((alpha / 2.0) * len(estimates)))))
    high_idx = max(0, min(len(estimates) - 1, int(math.ceil((1.0 - alpha / 2.0) * len(estimates)) - 1)))
    return {
        "point": point,
        "low": estimates[low_idx],
        "high": estimates[high_idx],
        "n_resamples": len(estimates),
        "seed": seed,
    }


def _to_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    return int(val)


def _to_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    return float(val)


def _to_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("true", "1", "yes")


def _safe_pct(val: Optional[float], digits: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.{digits}f}%"


def _safe_num(val: Optional[float], digits: int = 6) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{digits}f}"


def load_evaluation_rows(csv_path: Path) -> List[Dict[str, Any]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def analyze_csv_rows(
    rows: Sequence[Dict[str, Any]],
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 42,
    worst_k: int = 10,
) -> Dict[str, Any]:
    """Compute aggregate statistics, CIs, length buckets, and error onset analysis."""
    eval_rows = [r for r in rows if r.get("status") != "skipped_invalid"]
    skipped_rows = [r for r in rows if r.get("status") == "skipped_invalid"]

    byte_pairs: List[Tuple[int, int]] = []
    state_pairs: List[Tuple[int, int]] = []
    per_file_byte_accs: List[float] = []
    trace_lengths: List[int] = []
    elapsed_times: List[float] = []

    full_trace_exact = 0
    incomplete_count = 0
    premature_stop_count = 0
    context_limit_count = 0
    total_premature_tokens = 0

    first_mismatch_offset_counter: Counter = Counter()
    first_mismatch_group_counter: Counter = Counter()
    first_mismatch_state_values: List[int] = []

    bucket_data: Dict[str, Dict[str, Any]] = {
        label: {
            "files": 0,
            "matched_bytes": 0,
            "ref_bytes": 0,
            "exact_states": 0,
            "ref_states": 0,
            "full_trace_exact": 0,
            "incomplete": 0,
        }
        for label, _, _ in LENGTH_BUCKETS
    }

    scored_files: List[Dict[str, Any]] = []

    for r in eval_rows:
        ref_bytes = _to_int(r.get("reference_future_bytes")) or 0
        matched_bytes = _to_int(r.get("matched_bytes")) or 0
        ref_states = _to_int(r.get("reference_future_states")) or 0
        exact_states = _to_int(r.get("exact_matched_states")) or 0
        is_exact_trace = _to_bool(r.get("full_trace_exact_match"))
        is_incomplete = _to_bool(r.get("incomplete"))
        is_premature = _to_bool(r.get("stopped_prematurely"))
        is_ctx_limit = _to_bool(r.get("context_limit_reached"))
        prem_tok = _to_int(r.get("premature_special_token_count")) or 0
        elapsed = _to_float(r.get("elapsed_seconds"))

        byte_pairs.append((matched_bytes, ref_bytes))
        state_pairs.append((exact_states, ref_states))
        trace_lengths.append(ref_states)
        if elapsed is not None:
            elapsed_times.append(elapsed)

        file_acc = (matched_bytes / ref_bytes) if ref_bytes > 0 else None
        if file_acc is not None:
            per_file_byte_accs.append(file_acc)

        if is_exact_trace:
            full_trace_exact += 1
        if is_incomplete:
            incomplete_count += 1
        if is_premature:
            premature_stop_count += 1
        if is_ctx_limit:
            context_limit_count += 1
        total_premature_tokens += prem_tok

        fm_off = _to_int(r.get("first_mismatch_offset_in_state"))
        fm_state = _to_int(r.get("first_mismatch_state"))
        if fm_off is not None:
            first_mismatch_offset_counter[_field_name_for_offset(fm_off)] += 1
            first_mismatch_group_counter[_field_group_for_offset(fm_off)] += 1
        if fm_state is not None:
            first_mismatch_state_values.append(fm_state)

        for label, lo, hi in LENGTH_BUCKETS:
            if lo <= ref_states <= hi:
                b = bucket_data[label]
                b["files"] += 1
                b["matched_bytes"] += matched_bytes
                b["ref_bytes"] += ref_bytes
                b["exact_states"] += exact_states
                b["ref_states"] += ref_states
                if is_exact_trace:
                    b["full_trace_exact"] += 1
                if is_incomplete:
                    b["incomplete"] += 1
                break

        scored_files.append(
            {
                "relpath": r.get("relpath", r.get("filename", "")),
                "ref_states": ref_states,
                "matched_bytes": matched_bytes,
                "ref_bytes": ref_bytes,
                "byte_accuracy": file_acc,
                "exact_matched_states": exact_states,
                "first_mismatch_state": fm_state,
                "first_mismatch_offset": fm_off,
                "stopped_prematurely": is_premature,
                "incomplete": is_incomplete,
            }
        )

    n_files = len(eval_rows)
    total_matched_bytes = sum(x for x, _ in byte_pairs)
    total_ref_bytes = sum(y for _, y in byte_pairs)
    total_exact_states = sum(x for x, _ in state_pairs)
    total_ref_states = sum(y for _, y in state_pairs)

    byte_acc = (total_matched_bytes / total_ref_bytes) if total_ref_bytes > 0 else None
    exact_state_acc = (total_exact_states / total_ref_states) if total_ref_states > 0 else None
    full_trace_rate = (full_trace_exact / n_files) if n_files > 0 else None

    length_buckets_out: List[Dict[str, Any]] = []
    for label, _, _ in LENGTH_BUCKETS:
        b = bucket_data[label]
        if b["files"] == 0:
            continue
        length_buckets_out.append(
            {
                "bucket": label,
                "files": b["files"],
                "ref_bytes": b["ref_bytes"],
                "matched_bytes": b["matched_bytes"],
                "byte_accuracy": (b["matched_bytes"] / b["ref_bytes"]) if b["ref_bytes"] > 0 else None,
                "exact_state_accuracy": (b["exact_states"] / b["ref_states"]) if b["ref_states"] > 0 else None,
                "full_trace_exact_rate": b["full_trace_exact"] / b["files"],
                "incomplete_files": b["incomplete"],
            }
        )

    scored_files.sort(
        key=lambda d: (
            d["byte_accuracy"] if d["byte_accuracy"] is not None else -1.0,
            -d["ref_bytes"],
            d["relpath"],
        )
    )

    def _stats(vals: Sequence[float]) -> Optional[Dict[str, float]]:
        if not vals:
            return None
        return {
            "mean": float(statistics.mean(vals)),
            "median": float(statistics.median(vals)),
            "min": float(min(vals)),
            "max": float(max(vals)),
        }

    return {
        "counts": {
            "total_csv_rows": len(rows),
            "evaluated_files": n_files,
            "skipped_invalid_files": len(skipped_rows),
            "incomplete_files": incomplete_count,
            "files_stopped_prematurely_token_256": premature_stop_count,
            "files_stopped_by_context_limit": context_limit_count,
            "total_premature_special_tokens": total_premature_tokens,
            "full_trace_exact_matches": full_trace_exact,
            "total_reference_bytes": total_ref_bytes,
            "total_matched_bytes": total_matched_bytes,
            "total_mismatched_bytes": total_ref_bytes - total_matched_bytes,
            "total_reference_states": total_ref_states,
            "total_exact_matched_states": total_exact_states,
        },
        "metrics": {
            "micro_byte_accuracy": byte_acc,
            "micro_byte_accuracy_wilson_95ci_iid_ref": wilson_ci(total_matched_bytes, total_ref_bytes),
            "micro_byte_accuracy_cluster_bootstrap_95ci": cluster_bootstrap_ratio_ci(
                byte_pairs, n_resamples=bootstrap_resamples, seed=bootstrap_seed
            ),
            "macro_file_byte_accuracy": _stats(per_file_byte_accs),
            "exact_state_record_accuracy": exact_state_acc,
            "exact_state_cluster_bootstrap_95ci": cluster_bootstrap_ratio_ci(
                state_pairs, n_resamples=bootstrap_resamples, seed=bootstrap_seed
            ),
            "full_trace_exact_match_rate": full_trace_rate,
            "full_trace_exact_wilson_95ci": wilson_ci(full_trace_exact, n_files),
        },
        "trace_length_states": _stats([float(x) for x in trace_lengths]),
        "elapsed_seconds_per_file": _stats(elapsed_times),
        "total_elapsed_seconds": sum(elapsed_times) if elapsed_times else None,
        "length_buckets": length_buckets_out,
        "first_mismatch_analysis": {
            "files_with_mismatch": len(first_mismatch_state_values),
            "by_field_group": dict(first_mismatch_group_counter.most_common()),
            "by_exact_byte_offset": dict(first_mismatch_offset_counter.most_common()),
            "first_mismatch_state_stats": _stats([float(x) for x in first_mismatch_state_values]),
        },
        "worst_files": scored_files[:worst_k],
    }


def analyze_deep_predictions(
    rows: Sequence[Dict[str, Any]],
    predictions_dir: str,
    test_dir: str,
    memory_size: int = ev.DEFAULT_MEMORY_SIZE,
    state_size: int = ev.DEFAULT_STATE_SIZE,
) -> Dict[str, Any]:
    """
    Compare saved `.pred_states.bin` files against held-out `.bin` files to report:
      - Byte accuracy per CPU state field (`PC`, `ACC`, `IR`, `Registers A-J`)
      - Byte accuracy per exact byte offset `0..15`
      - State-transition accuracy grouped by the opcode executed right BEFORE that
        state was recorded (remember: state `t` reflects execution of `inst[t-2]`!).
    """
    pred_root = Path(predictions_dir)
    test_root = Path(test_dir)
    if not pred_root.exists():
        raise FileNotFoundError(f"predictions_dir does not exist: {pred_root}")
    if not test_root.exists():
        raise FileNotFoundError(f"test_dir does not exist: {test_root}")

    offset_matched = [0] * state_size
    offset_total = [0] * state_size
    group_matched: Counter = Counter()
    group_total: Counter = Counter()

    opcode_matched_bytes: Counter = Counter()
    opcode_total_bytes: Counter = Counter()
    opcode_exact_states: Counter = Counter()
    opcode_total_states: Counter = Counter()

    files_analyzed = 0
    files_missing_prediction = 0

    for r in rows:
        if r.get("status") == "skipped_invalid":
            continue
        relpath = r.get("relpath") or r.get("filename", "")
        if not relpath:
            continue
        ref_path = test_root / Path(relpath)
        stem = ev._safe_artifact_stem(relpath)
        pred_path = pred_root / f"{stem}.pred_states.bin"
        if not ref_path.exists() or not pred_path.exists():
            files_missing_prediction += 1
            continue

        raw_ref = ref_path.read_bytes()
        _, _, ref_future = ev.parse_cpu_bin_file(
            raw_ref, memory_size=memory_size, state_size=state_size
        )
        pred_future = pred_path.read_bytes()
        pred_len = len(pred_future)
        ref_states = len(ref_future) // state_size
        files_analyzed += 1

        for s in range(ref_states):
            base = s * state_size
            # Determine which opcode's execution effect appears in state (s + 1)
            # In cpu-simulation.py, state 1 is written after fetching inst[0] (no prior exec);
            # state (s+1) for s >= 1 reflects the execution of inst[s-1] whose IR is in state s!
            if s == 0:
                op_label = "FETCH_INIT_ONLY"
            else:
                prev_ir_op = ref_future[(s - 1) * state_size + 2]
                op_label = OPCODE_NAMES.get(prev_ir_op, f"OP_{prev_ir_op}")

            state_matched_all = True
            for off in range(state_size):
                idx = base + off
                is_match = idx < pred_len and pred_future[idx] == ref_future[idx]
                offset_total[off] += 1
                grp = _field_group_for_offset(off)
                group_total[grp] += 1
                opcode_total_bytes[op_label] += 1
                if is_match:
                    offset_matched[off] += 1
                    group_matched[grp] += 1
                    opcode_matched_bytes[op_label] += 1
                else:
                    state_matched_all = False

            opcode_total_states[op_label] += 1
            if state_matched_all:
                opcode_exact_states[op_label] += 1

    by_offset = [
        {
            "offset": off,
            "field": _field_name_for_offset(off),
            "matched_bytes": offset_matched[off],
            "total_bytes": offset_total[off],
            "accuracy": (offset_matched[off] / offset_total[off]) if offset_total[off] > 0 else None,
        }
        for off in range(state_size)
    ]

    by_group = [
        {
            "field_group": grp,
            "matched_bytes": group_matched[grp],
            "total_bytes": group_total[grp],
            "accuracy": (group_matched[grp] / group_total[grp]) if group_total[grp] > 0 else None,
        }
        for grp in ("PC", "ACC", "IR", "Registers_A_J")
        if group_total[grp] > 0
    ]

    by_opcode = []
    for op_label in sorted(opcode_total_states.keys()):
        tb = opcode_total_bytes[op_label]
        ts = opcode_total_states[op_label]
        by_opcode.append(
            {
                "executed_opcode": op_label,
                "states": ts,
                "total_bytes": tb,
                "matched_bytes": opcode_matched_bytes[op_label],
                "byte_accuracy": (opcode_matched_bytes[op_label] / tb) if tb > 0 else None,
                "exact_state_accuracy": (opcode_exact_states[op_label] / ts) if ts > 0 else None,
            }
        )
    by_opcode.sort(
        key=lambda d: (d["byte_accuracy"] if d["byte_accuracy"] is not None else -1.0, -d["states"])
    )

    return {
        "files_analyzed": files_analyzed,
        "files_missing_prediction_or_ref": files_missing_prediction,
        "by_field_group": by_group,
        "by_byte_offset": by_offset,
        "by_previous_executed_opcode": by_opcode,
    }


def render_markdown_report(report: Dict[str, Any]) -> str:
    core = report["evaluation_analysis"]
    cnt = core["counts"]
    met = core["metrics"]
    bpb = report.get("bpb_summary")
    deep = report.get("deep_prediction_analysis")

    lines: List[str] = []
    lines.append("# bGPT CPU States Reproduction — Metric & Error Analysis Report")
    lines.append("")
    lines.append(f"- Generated (UTC): `{report['timestamp_utc']}`")
    lines.append(f"- Source CSV: `{report['inputs']['results_csv']}`")
    lines.append(f"- Paper reference: [arXiv:2402.19155](https://arxiv.org/abs/2402.19155) (Table 6, Section 5.3.2, Appendix B)")
    lines.append("")

    # Table 6 comparison
    lines.append("## 1. Comparison Against Paper Table 6")
    lines.append("")
    lines.append("> Note: `94.50%` / `95.09%–96.03%` in the paper belong to **Table 3** (AG News & Speech Commands v2), **not** CPU States. CPU States Table 6 benchmarks are `99.9702%` (`bGPT^5`) and `99.9961%` (`bGPT^6`).")
    lines.append("")
    lines.append("| Model / Run | Eval Files | BPB (Full + EOF) | Autoregressive Byte Acc (%) |")
    lines.append("|---|---:|---:|---:|")
    for p in PAPER_TABLE_6:
        lines.append(f"| Paper: {p['model']} | 21,000 | {p['bpb']:.4f} | {p['acc_percent']:.4f}% |")
    our_bpb_str = "N/A (run `evaluate_cpu_bpb_bgpt.py`)"
    if bpb and bpb.get("bpb_segments", {}).get("full_with_eof", {}).get("bpb") is not None:
        our_bpb_str = f"{bpb['bpb_segments']['full_with_eof']['bpb']:.4f}"
    lines.append(
        f"| **This Run** | {cnt['evaluated_files']} | {our_bpb_str} | **{_safe_pct(met['micro_byte_accuracy'], 4)}** |"
    )
    lines.append("")

    # Core metrics & CIs
    lines.append("## 2. Detailed Accuracy & Uncertainty Estimates")
    lines.append("")
    wilson_b = met["micro_byte_accuracy_wilson_95ci_iid_ref"]
    boot_b = met["micro_byte_accuracy_cluster_bootstrap_95ci"]
    boot_s = met["exact_state_cluster_bootstrap_95ci"]
    wilson_t = met["full_trace_exact_wilson_95ci"]
    lines.append("| Metric | Value | 95% CI | Counts |")
    lines.append("|---|---:|---:|---|")
    w_str = f"[{_safe_pct(wilson_b['low'])}, {_safe_pct(wilson_b['high'])}]" if wilson_b else "N/A"
    bb_str = f"[{_safe_pct(boot_b['low'])}, {_safe_pct(boot_b['high'])}]" if boot_b else "N/A"
    bs_str = f"[{_safe_pct(boot_s['low'])}, {_safe_pct(boot_s['high'])}]" if boot_s else "N/A"
    wt_str = f"[{_safe_pct(wilson_t['low'])}, {_safe_pct(wilson_t['high'])}]" if wilson_t else "N/A"
    lines.append(f"| Primary: Micro byte-wise accuracy (bootstrap CI) | {_safe_pct(met['micro_byte_accuracy'], 4)} | {bb_str} | {cnt['total_matched_bytes']} / {cnt['total_reference_bytes']} bytes |")
    lines.append(f"| Primary: Micro byte-wise accuracy (IID Wilson ref) | {_safe_pct(met['micro_byte_accuracy'], 4)} | {w_str} | {cnt['total_mismatched_bytes']} mismatches |")
    lines.append(f"| Diagnostic: Exact 16-byte state accuracy (bootstrap CI) | {_safe_pct(met['exact_state_record_accuracy'], 4)} | {bs_str} | {cnt['total_exact_matched_states']} / {cnt['total_reference_states']} states |")
    lines.append(f"| Diagnostic: Full-trace exact match rate (Wilson CI) | {_safe_pct(met['full_trace_exact_match_rate'], 2)} | {wt_str} | {cnt['full_trace_exact_matches']} / {cnt['evaluated_files']} files |")
    lines.append(f"| Incomplete files / premature token `256` stops | {cnt['incomplete_files']} / {cnt['files_stopped_prematurely_token_256']} | — | {cnt['total_premature_special_tokens']} premature tokens |")
    if core["trace_length_states"]:
        tl = core["trace_length_states"]
        lines.append(f"| Trace length (future states; paper avg ≈ 128) | mean `{tl['mean']:.2f}` | min `{tl['min']:.0f}`, max `{tl['max']:.0f}` | median `{tl['median']:.1f}` |")
    lines.append("")

    # BPB breakdown
    if bpb and "bpb_segments" in bpb:
        lines.append("## 3. Bits-Per-Byte (BPB) Segment Breakdown")
        lines.append("")
        lines.append("| Segment | Tokens | BPB | Mean Loss (nats) | Teacher-Forced Acc (%) |")
        lines.append("|---|---:|---:|---:|---:|")
        for seg_name in ("full_with_eof", "file_no_eof", "program", "initial_state", "program_init", "future_states", "eof_sentinel"):
            s = bpb["bpb_segments"].get(seg_name)
            if not s:
                continue
            lines.append(
                f"| `{seg_name}` | {s['token_count']} | {_safe_num(s['bpb'], 6)} | "
                f"{_safe_num(s['mean_loss_nats'], 6)} | {_safe_pct(s['teacher_forced_token_accuracy'], 4)} |"
            )
        lines.append("")

    # Length buckets
    lines.append("## 4. Accuracy by Trace Length Bucket")
    lines.append("")
    lines.append("| Future States | Files | Byte Accuracy | Exact State Acc | Full-Trace Match | Incomplete |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for b in core["length_buckets"]:
        lines.append(
            f"| `{b['bucket']}` | {b['files']} | {_safe_pct(b['byte_accuracy'], 4)} | "
            f"{_safe_pct(b['exact_state_accuracy'], 4)} | {_safe_pct(b['full_trace_exact_rate'], 2)} | {b['incomplete_files']} |"
        )
    lines.append("")

    # First mismatch
    fm = core["first_mismatch_analysis"]
    lines.append("## 5. First-Mismatch Diagnostics")
    lines.append("")
    lines.append(f"- Files with at least 1 mismatch: **{fm['files_with_mismatch']} / {cnt['evaluated_files']}**")
    if fm["by_field_group"]:
        lines.append(f"- By field group: `{fm['by_field_group']}`")
    if fm["by_exact_byte_offset"]:
        lines.append(f"- By exact byte offset: `{fm['by_exact_byte_offset']}`")
    if fm["first_mismatch_state_stats"]:
        st = fm["first_mismatch_state_stats"]
        lines.append(
            f"- First-mismatch state index: mean `{st['mean']:.2f}`, median `{st['median']:.1f}`, "
            f"min `{st['min']:.0f}`, max `{st['max']:.0f}`"
        )
    lines.append("")

    # Deep prediction breakdown
    if deep:
        lines.append("## 6. Per-Field & Per-Opcode Breakdown (from Saved Predictions)")
        lines.append("")
        lines.append("| Field Group | Matched Bytes | Total Bytes | Accuracy |")
        lines.append("|---|---:|---:|---:|")
        for g in deep["by_field_group"]:
            lines.append(
                f"| `{g['field_group']}` | {g['matched_bytes']} | {g['total_bytes']} | {_safe_pct(g['accuracy'], 4)} |"
            )
        lines.append("")
        lines.append("| Executed Opcode (prior step) | States | Byte Acc | Exact State Acc |")
        lines.append("|---|---:|---:|---:|")
        for op in deep["by_previous_executed_opcode"]:
            lines.append(
                f"| `{op['executed_opcode']}` | {op['states']} | "
                f"{_safe_pct(op['byte_accuracy'], 4)} | {_safe_pct(op['exact_state_accuracy'], 4)} |"
            )
        lines.append("")

    # Worst files
    if core["worst_files"]:
        lines.append("## 7. Lowest-Scoring Files")
        lines.append("")
        lines.append("| File | Ref States | Byte Acc | First Mismatch State | Offset | Premature `256` |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for w in core["worst_files"]:
            lines.append(
                f"| `{w['relpath']}` | {w['ref_states']} | {_safe_pct(w['byte_accuracy'], 4)} | "
                f"{w['first_mismatch_state'] if w['first_mismatch_state'] is not None else '—'} | "
                f"{w['first_mismatch_offset'] if w['first_mismatch_offset'] is not None else '—'} | "
                f"{w['stopped_prematurely']} |"
            )
        lines.append("")

    # Caveats
    lines.append("## 8. Reproduction Caveats to State Explicitly")
    lines.append("")
    if cnt["evaluated_files"] < 21000:
        lines.append(
            f"- Evaluated **{cnt['evaluated_files']}** of the paper's **21,000** test files "
            f"({cnt['evaluated_files'] / 21000.0 * 100.0:.2f}%)."
        )
    if not bpb:
        lines.append("- **BPB** (second column of Table 6) has not been attached; run `evaluate_cpu_bpb_bgpt.py` and pass `--bpb-summary-json`.")
    lines.append("- If using released pretrained weights (`weights-cpu.pth`), report this as a **pretrained-checkpoint reproduction** rather than from-scratch `bGPT^4/5/6` scaling training (Table 1 benchmarks 2.1M files at 36 V100 GPU-hours/epoch).")
    lines.append("- Upstream `cpu-simulation.py` hashes only program instructions (`MD5(''.join(program))`), omitting initial CPU state; cite `dataset_integrity_report.json` for duplicates / overlap checks.")
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze bGPT CPU States evaluation CSV/JSON outputs and render report tables."
    )
    parser.add_argument("--results-csv", type=str, required=True, help="Path to cpu_evaluation_results.csv.")
    parser.add_argument("--summary-json", type=str, default=None, help="Optional path to cpu_evaluation_summary.json.")
    parser.add_argument("--bpb-summary-json", type=str, default=None, help="Optional path to cpu_bpb_summary.json.")
    parser.add_argument("--predictions-dir", type=str, default=None, help="Optional predictions/ directory for per-field & per-opcode breakdown.")
    parser.add_argument("--test-dir", type=str, default=None, help="Optional held-out test directory (required with --predictions-dir).")
    parser.add_argument("--output-dir", type=str, required=True, help="Writable output directory for analysis JSON/Markdown.")
    parser.add_argument("--bootstrap-resamples", type=int, default=2000, help="Bootstrap resamples for cluster 95% CI (default: 2000).")
    parser.add_argument("--bootstrap-seed", type=int, default=42, help="RNG seed for deterministic bootstrap.")
    parser.add_argument("--worst-k", type=int, default=10, help="Number of lowest-scoring files to list.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if bool(args.predictions_dir) != bool(args.test_dir):
        raise ValueError("Provide BOTH --predictions-dir and --test-dir together for deep analysis.")

    csv_path = Path(args.results_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Results CSV not found: {csv_path}")

    out_dir = ev.ensure_safe_output_dir(
        args.output_dir,
        input_dirs=[args.test_dir] if args.test_dir else [],
    )

    rows = load_evaluation_rows(csv_path)
    eval_analysis = analyze_csv_rows(
        rows,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
        worst_k=args.worst_k,
    )

    eval_summary = None
    if args.summary_json:
        with Path(args.summary_json).open("r", encoding="utf-8") as f:
            eval_summary = json.load(f)

    bpb_summary = None
    if args.bpb_summary_json:
        with Path(args.bpb_summary_json).open("r", encoding="utf-8") as f:
            bpb_summary = json.load(f)

    deep_analysis = None
    if args.predictions_dir and args.test_dir:
        deep_analysis = analyze_deep_predictions(
            rows=rows,
            predictions_dir=args.predictions_dir,
            test_dir=args.test_dir,
        )

    report: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "paper_reference": "https://arxiv.org/abs/2402.19155",
        "paper_table_6_reference": PAPER_TABLE_6,
        "inputs": {
            "results_csv": str(csv_path),
            "summary_json": args.summary_json,
            "bpb_summary_json": args.bpb_summary_json,
            "predictions_dir": args.predictions_dir,
            "test_dir": args.test_dir,
        },
        "evaluation_analysis": eval_analysis,
        "evaluation_summary_metadata": (
            {
                "checkpoint": eval_summary.get("checkpoint"),
                "environment": eval_summary.get("environment"),
                "dataset_integrity_summary": eval_summary.get("dataset_integrity_summary"),
            }
            if eval_summary
            else None
        ),
        "bpb_summary": bpb_summary,
        "deep_prediction_analysis": deep_analysis,
    }

    json_path = out_dir / "cpu_analysis_report.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md_path = out_dir / "cpu_analysis_report.md"
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    print(f"Saved analysis JSON:     {json_path}")
    print(f"Saved analysis Markdown: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
