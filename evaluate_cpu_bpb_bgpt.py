#!/usr/bin/env python3
"""
Fast teacher-forced Bits-Per-Byte (BPB) evaluation for bGPT CPU States (Table 6).

Complements `evaluate_cpu_states_bgpt.py`:
  - `evaluate_cpu_states_bgpt.py` measures conditional autoregressive greedy
    byte-wise accuracy (requires sequential decoding per byte).
  - `evaluate_cpu_bpb_bgpt.py` measures Bits-Per-Byte (BPB) using ONE batched
    teacher-forced forward pass per batch, matching `train-gen.py` `eval_epoch()`
    and paper Table 6 (`bGPT^4`: 0.6924, `bGPT^5`: 0.0969, `bGPT^6`: 0.0969).

In addition to `bpb_full_file_with_eof` (exact match to `train-gen.py` validation
loss divided by ln(2)), this script breaks BPB down by segment in the same pass:
  1. `bpb_full_file_with_eof`: patches 1 .. 65+K+1 (program + init + future + EOF)
  2. `bpb_file_bytes_no_eof`:  patches 1 .. 65+K   (all raw .bin file bytes)
  3. `bpb_program_and_init`:   patches 1 .. 65     (random program + initial state)
  4. `bpb_future_states`:      patches 66 .. 65+K  (deterministic CPU transitions)
  5. `bpb_eof_sentinel`:       patch   65+K+1      (trailing [256]*16 sentinel)

Also computes per-field BPB & teacher-forced byte accuracy inside future states
(`PC`, `ACC`, `IR`, `Registers A-J`), clearly labelled as teacher-forced diagnostics
(NOT primary autoregressive accuracy).

IMPORTANT: This script has NOT been executed in the preparation environment.
"""

import argparse
import contextlib
import csv
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import evaluate_cpu_states_bgpt as ev


LN2 = math.log(2.0)


@dataclass
class SegmentTotals:
    """Accumulates exact negative log-likelihood (nats), matches, and token counts."""

    nll_nats: float = 0.0
    correct_tokens: int = 0
    token_count: int = 0

    def add(self, nll_nats: float, correct_tokens: int, token_count: int) -> None:
        self.nll_nats += float(nll_nats)
        self.correct_tokens += int(correct_tokens)
        self.token_count += int(token_count)

    @property
    def mean_loss_nats(self) -> Optional[float]:
        return (self.nll_nats / self.token_count) if self.token_count > 0 else None

    @property
    def bpb(self) -> Optional[float]:
        return (self.nll_nats / (self.token_count * LN2)) if self.token_count > 0 else None

    @property
    def accuracy(self) -> Optional[float]:
        return (self.correct_tokens / self.token_count) if self.token_count > 0 else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "token_count": self.token_count,
            "nll_nats": self.nll_nats,
            "mean_loss_nats": self.mean_loss_nats,
            "bpb": self.bpb,
            "teacher_forced_token_accuracy": self.accuracy,
            "teacher_forced_token_accuracy_percent": (
                self.accuracy * 100.0 if self.accuracy is not None else None
            ),
        }


def build_full_training_sequence(
    raw_bytes: bytes,
    extension: str = ev.DEFAULT_EXTENSION,
    patch_size: int = ev.DEFAULT_PATCH_SIZE,
    special_token_id: int = ev.DEFAULT_SPECIAL_TOKEN_ID,
    patch_length: int = 512,
) -> Tuple[List[int], List[int]]:
    """
    Reproduce `read_bytes()` from upstream `train-gen.py` (lines 97-128) for a
    complete CPU States `.bin` file WITHOUT random truncation.

    Layout:
        [bos_patch (16)] + [raw_file_bytes (1024 + 16 + 16*K)] + [EOF (256 * 16)]

    Raises ValueError if the file exceeds `patch_length * patch_size` bytes or is
    not divisible by `patch_size`.
    """
    if len(raw_bytes) % patch_size != 0:
        raise ValueError(
            f"Raw CPU file length ({len(raw_bytes)}) must be divisible by patch_size ({patch_size})."
        )

    bos_patch = ev.build_bos_patch(
        extension=extension,
        patch_size=patch_size,
        special_token_id=special_token_id,
    )
    tokens = bos_patch + list(raw_bytes) + ([special_token_id] * patch_size)
    num_patches = len(tokens) // patch_size
    if num_patches > patch_length:
        raise ValueError(
            f"Sequence requires {num_patches} patches, exceeding model.patch_length ({patch_length}). "
            f"Verify model.patch_length in your config JSON."
        )
    masks = [1] * num_patches
    return tokens, masks


def compute_target_segment_slices(
    memory_size: int = ev.DEFAULT_MEMORY_SIZE,
    state_size: int = ev.DEFAULT_STATE_SIZE,
    patch_size: int = ev.DEFAULT_PATCH_SIZE,
    num_future_states: int = 0,
) -> Dict[str, Tuple[int, int]]:
    """
    Return half-open [start, end) indices into the shifted target-patch list
    (i.e. AFTER dropping input patch 0 = `bos_patch`, matching `masks[:, 0] = 0`
    in upstream `bGPTLMHeadModel.forward()`).

    For standard settings (memory_size=1024, state_size=16, patch_size=16):
      - program:       [0, 64)               (64 patches = 1,024 bytes)
      - initial_state: [64, 65)              (1 patch   = 16 bytes)
      - program_init:  [0, 65)               (65 patches = 1,040 bytes)
      - future_states: [65, 65 + K)          (K patches = 16 * K bytes)
      - file_no_eof:   [0, 65 + K)           (all raw .bin file bytes)
      - eof_sentinel:  [65 + K, 66 + K)      (trailing [256] * 16 sentinel)
      - full_with_eof: [0, 66 + K)           (matches train-gen.py eval_epoch loss)
    """
    if memory_size % patch_size != 0:
        raise ValueError(
            f"memory_size ({memory_size}) must be divisible by patch_size ({patch_size})."
        )
    if state_size != patch_size:
        raise ValueError(
            f"state_size ({state_size}) must equal patch_size ({patch_size}) for patch-aligned BPB."
        )
    if num_future_states < 0:
        raise ValueError(f"num_future_states must be >= 0, got {num_future_states}")

    prog_patches = memory_size // patch_size
    init_end = prog_patches + 1
    future_end = init_end + num_future_states
    eof_end = future_end + 1
    return {
        "program": (0, prog_patches),
        "initial_state": (prog_patches, init_end),
        "program_init": (0, init_end),
        "future_states": (init_end, future_end),
        "file_no_eof": (0, future_end),
        "eof_sentinel": (future_end, eof_end),
        "full_with_eof": (0, eof_end),
    }


def _slice_sum_and_correct(
    token_nll_2d,
    token_correct_2d,
    start_patch: int,
    end_patch: int,
    patch_size: int,
) -> Tuple[float, int, int]:
    """Sum per-token NLL (nats) and correct counts over target patches [start_patch, end_patch)."""
    if end_patch <= start_patch:
        return 0.0, 0, 0
    nll_val = float(token_nll_2d[start_patch:end_patch].sum().item())
    corr_val = int(token_correct_2d[start_patch:end_patch].sum().item())
    tok_count = (end_patch - start_patch) * patch_size
    return nll_val, corr_val, tok_count


def _evaluate_batch_bpb(
    model,
    batch_items: Sequence[Tuple[Path, str, List[int], List[int], int]],
    data_cfg: ev.DataConfig,
    model_cfg: ev.ModelConfig,
    device,
    use_amp: bool,
    torch_module,
) -> List[Dict[str, Any]]:
    """
    Run one batched teacher-forced forward pass matching `bGPTLMHeadModel.forward()`
    and return per-file NLL/accuracy segment counts.

    Each element of `batch_items` is:
        (file_path, relpath, tokens, masks, num_future_states)
    """
    patch_size = model_cfg.patch_size
    special_token_id = model_cfg.special_token_id
    vocab_size = special_token_id + 1

    # Pad batch identically to train-gen.py collate_batch() (padding_value=256 / mask=0)
    patch_tensors = [torch_module.tensor(item[2], dtype=torch_module.long) for item in batch_items]
    mask_tensors = [torch_module.tensor(item[3], dtype=torch_module.long) for item in batch_items]

    input_patches = torch_module.nn.utils.rnn.pad_sequence(
        patch_tensors, batch_first=True, padding_value=special_token_id
    ).to(device)
    input_masks = torch_module.nn.utils.rnn.pad_sequence(
        mask_tensors, batch_first=True, padding_value=0
    ).to(device)

    bsz = int(input_patches.shape[0])
    patches_3d = input_patches.reshape(bsz, -1, patch_size)

    amp_enabled = bool(use_amp and device.type == "cuda")
    amp_ctx = (
        torch_module.cuda.amp.autocast(enabled=True)
        if amp_enabled
        else contextlib.nullcontext()
    )
    with torch_module.no_grad():
        with amp_ctx:
            encoded_all = model.patch_level_decoder(patches_3d, input_masks)["last_hidden_state"]

            # Exact alignment from upstream bGPTLMHeadModel.forward() (utils.py lines 126-132)
            left_shift_masks = input_masks * (
                input_masks.flip(1).cumsum(1).flip(1) > 1
            )
            target_masks = input_masks.clone()
            target_masks[:, 0] = 0

            valid_encoded = encoded_all[left_shift_masks == 1]
            valid_targets = patches_3d[target_masks == 1]

            # Exact alignment from upstream ByteLevelDecoder.forward() (utils.py lines 56-74)
            prefix_col = (
                torch_module.ones_like(valid_targets[:, 0:1]) * special_token_id
            )
            decoder_targets = torch_module.cat((prefix_col, valid_targets), dim=1)
            inputs_embeds = torch_module.nn.functional.embedding(
                decoder_targets, model.byte_level_decoder.base.transformer.wte.weight
            )
            valid_encoded = valid_encoded.to(inputs_embeds.dtype)
            inputs_embeds = torch_module.cat(
                (valid_encoded.unsqueeze(1), inputs_embeds[:, 1:, :]), dim=1
            )

            logits = model.byte_level_decoder.base(inputs_embeds=inputs_embeds).logits
            # Cast to float32 before cross-entropy for exact numerical precision
            shift_logits = logits[:, :-1, :].float()
            shift_labels = decoder_targets[:, 1:]  # equals valid_targets

            per_token_nll = torch_module.nn.functional.cross_entropy(
                shift_logits.reshape(-1, vocab_size),
                shift_labels.reshape(-1),
                reduction="none",
            ).reshape(valid_targets.shape[0], patch_size)

            preds = torch_module.argmax(shift_logits, dim=-1)
            per_token_correct = preds.eq(shift_labels)

    # Split flat valid target patches back per file
    results: List[Dict[str, Any]] = []
    offset = 0
    for fp, relpath, tokens, masks, num_future_states in batch_items:
        num_valid_patches = len(masks) - 1  # matches target_masks[:, 0] = 0
        file_nll = per_token_nll[offset : offset + num_valid_patches]
        file_corr = per_token_correct[offset : offset + num_valid_patches]
        offset += num_valid_patches

        slices = compute_target_segment_slices(
            memory_size=data_cfg.memory_size,
            state_size=data_cfg.state_size,
            patch_size=patch_size,
            num_future_states=num_future_states,
        )
        expected_total_patches = slices["full_with_eof"][1]
        if num_valid_patches != expected_total_patches:
            raise AssertionError(
                f"Target patch count mismatch for {relpath}: "
                f"{num_valid_patches} != {expected_total_patches}"
            )

        seg_data: Dict[str, Tuple[float, int, int]] = {}
        for name, (s, e) in slices.items():
            seg_data[name] = _slice_sum_and_correct(file_nll, file_corr, s, e, patch_size)

        # Per-field stats inside future CPU states (16-byte layout: PC, ACC, IR[4], Regs A-J[10])
        fs, fe = slices["future_states"]
        field_stats: Dict[str, Tuple[float, int, int]] = {}
        if fe > fs:
            fut_nll = file_nll[fs:fe]
            fut_corr = file_corr[fs:fe]
            n_states = fe - fs
            field_specs = [
                ("pc", 0, 1),
                ("acc", 1, 2),
                ("ir", 2, 2 + data_cfg.instruction_size),
                ("registers_a_to_j", 2 + data_cfg.instruction_size, data_cfg.state_size),
            ]
            for fname, b0, b1 in field_specs:
                field_stats[fname] = (
                    float(fut_nll[:, b0:b1].sum().item()),
                    int(fut_corr[:, b0:b1].sum().item()),
                    n_states * (b1 - b0),
                )
        else:
            for fname in ("pc", "acc", "ir", "registers_a_to_j"):
                field_stats[fname] = (0.0, 0, 0)

        results.append(
            {
                "filename": fp.name,
                "relpath": relpath,
                "num_future_states": num_future_states,
                "segments": seg_data,
                "future_fields": field_stats,
            }
        )

    return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fast teacher-forced BPB evaluation for bGPT CPU States (paper Table 6). "
            "Computes exact full-file BPB (matching train-gen.py) plus segment BPB "
            "for program+init, future CPU states, and trailing EOF sentinel."
        )
    )
    parser.add_argument("--config", type=str, required=True, help="Path to evaluation config JSON.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained bGPT checkpoint (.pth).")
    parser.add_argument("--test-dir", type=str, required=True, help="Held-out CPU States test directory (read-only).")
    parser.add_argument("--output-dir", type=str, required=True, help="Writable output directory (never inside --test-dir or /kaggle/input/).")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for teacher-forced forward passes (default: 8).")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Execution device.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on sorted test files.")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA FP16 autocast for faster evaluation (loss still computed in float32).")
    parser.add_argument("--skip-invalid", action="store_true", help="Skip invalid files instead of aborting.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.limit is not None and args.limit <= 0:
        raise ValueError(f"--limit must be >= 1, got {args.limit}")

    eval_config = ev.load_evaluation_config(args.config)
    data_cfg = eval_config.data
    model_cfg = eval_config.model
    out_dir = ev.ensure_safe_output_dir(args.output_dir, input_dirs=[args.test_dir])

    test_root = Path(args.test_dir)
    all_files = ev.discover_dataset_files(args.test_dir, extension=data_cfg.extension)
    selected_files = all_files[: args.limit] if args.limit is not None else all_files
    if not selected_files:
        raise ValueError(f"No .{data_cfg.extension} files found in {args.test_dir}")

    device = ev.resolve_device(args.device)
    model, ckpt_metadata = ev.load_bgpt_checkpoint(args.checkpoint, eval_config, device)

    import torch
    import transformers
    from tqdm import tqdm

    segment_names = (
        "full_with_eof",
        "file_no_eof",
        "program",
        "initial_state",
        "program_init",
        "future_states",
        "eof_sentinel",
    )
    field_names = ("pc", "acc", "ir", "registers_a_to_j")

    totals: Dict[str, SegmentTotals] = {name: SegmentTotals() for name in segment_names}
    field_totals: Dict[str, SegmentTotals] = {name: SegmentTotals() for name in field_names}

    csv_path = out_dir / "cpu_bpb_results.csv"
    csv_fields = [
        "filename",
        "relpath",
        "status",
        "num_future_states",
        "tokens_full_with_eof",
        "bpb_full_with_eof",
        "bpb_file_no_eof",
        "bpb_program",
        "bpb_initial_state",
        "bpb_program_init",
        "bpb_future_states",
        "bpb_eof_sentinel",
        "teacher_forced_future_byte_acc",
        "error",
    ]

    prepared_batch: List[Tuple[Path, str, List[int], List[int], int]] = []
    evaluated_files = 0
    skipped_files = 0
    t_start = time.perf_counter()

    with csv_path.open("w", encoding="utf-8", newline="") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=csv_fields)
        writer.writeheader()

        def flush_batch() -> None:
            nonlocal evaluated_files
            if not prepared_batch:
                return
            batch_out = _evaluate_batch_bpb(
                model=model,
                batch_items=prepared_batch,
                data_cfg=data_cfg,
                model_cfg=model_cfg,
                device=device,
                use_amp=args.amp,
                torch_module=torch,
            )
            for item in batch_out:
                evaluated_files += 1
                segs = item["segments"]
                for sname in segment_names:
                    totals[sname].add(*segs[sname])
                for fname in field_names:
                    field_totals[fname].add(*item["future_fields"][fname])

                def _bpb_str(name: str) -> str:
                    nll, _, cnt = segs[name]
                    return f"{nll / (cnt * LN2):.8f}" if cnt > 0 else ""

                _, fut_corr, fut_cnt = segs["future_states"]
                fut_acc_str = f"{fut_corr / fut_cnt:.8f}" if fut_cnt > 0 else ""
                writer.writerow(
                    {
                        "filename": item["filename"],
                        "relpath": item["relpath"],
                        "status": "ok",
                        "num_future_states": item["num_future_states"],
                        "tokens_full_with_eof": segs["full_with_eof"][2],
                        "bpb_full_with_eof": _bpb_str("full_with_eof"),
                        "bpb_file_no_eof": _bpb_str("file_no_eof"),
                        "bpb_program": _bpb_str("program"),
                        "bpb_initial_state": _bpb_str("initial_state"),
                        "bpb_program_init": _bpb_str("program_init"),
                        "bpb_future_states": _bpb_str("future_states"),
                        "bpb_eof_sentinel": _bpb_str("eof_sentinel"),
                        "teacher_forced_future_byte_acc": fut_acc_str,
                        "error": "",
                    }
                )
            csv_f.flush()
            prepared_batch.clear()

        for fp in tqdm(selected_files, desc="Evaluating BPB"):
            relpath = fp.relative_to(test_root).as_posix()
            try:
                raw_bytes = fp.read_bytes()
                _, _, future_trace = ev.parse_cpu_bin_file(
                    raw_bytes,
                    memory_size=data_cfg.memory_size,
                    state_size=data_cfg.state_size,
                )
                num_future_states = len(future_trace) // data_cfg.state_size
                tokens, masks = build_full_training_sequence(
                    raw_bytes=raw_bytes,
                    extension=data_cfg.extension,
                    patch_size=model_cfg.patch_size,
                    special_token_id=model_cfg.special_token_id,
                    patch_length=model_cfg.patch_length,
                )
            except ValueError as exc:
                if not args.skip_invalid:
                    raise ValueError(f"Invalid file {relpath}: {exc}") from exc
                skipped_files += 1
                writer.writerow(
                    {
                        "filename": fp.name,
                        "relpath": relpath,
                        "status": "skipped_invalid",
                        "error": str(exc),
                    }
                )
                continue

            prepared_batch.append((fp, relpath, tokens, masks, num_future_states))
            if len(prepared_batch) >= args.batch_size:
                flush_batch()

        flush_batch()

    elapsed = time.perf_counter() - t_start
    summary: Dict[str, Any] = {
        "experiment": "bGPT CPU States teacher-forced BPB evaluation (paper Table 6)",
        "paper_reference": "https://arxiv.org/abs/2402.19155",
        "paper_table_6_reference": {
            "bGPT_4_10k": {"bpb": 0.6924, "autoregressive_byte_acc_percent": 27.2404},
            "bGPT_5_100k": {"bpb": 0.0969, "autoregressive_byte_acc_percent": 99.9702},
            "bGPT_6_1M": {"bpb": 0.0969, "autoregressive_byte_acc_percent": 99.9961},
        },
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_seconds": round(elapsed, 4),
        "cli_args": {
            "config": args.config,
            "checkpoint": args.checkpoint,
            "test_dir": args.test_dir,
            "output_dir": str(out_dir),
            "batch_size": args.batch_size,
            "device": args.device,
            "limit": args.limit,
            "amp": args.amp,
            "skip_invalid": args.skip_invalid,
        },
        "environment": {
            "python_version": sys.version,
            "torch_version": getattr(torch, "__version__", "unknown"),
            "transformers_version": getattr(transformers, "__version__", "unknown"),
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_name": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda" and torch.cuda.is_available()
                else None
            ),
        },
        "checkpoint": ckpt_metadata,
        "configuration": asdict(eval_config),
        "counts": {
            "total_discovered_files": len(all_files),
            "total_selected_files": len(selected_files),
            "evaluated_files": evaluated_files,
            "skipped_invalid_files": skipped_files,
        },
        "bpb_segments": {name: totals[name].to_dict() for name in segment_names},
        "future_state_fields_teacher_forced_diagnostic": {
            name: field_totals[name].to_dict() for name in field_names
        },
        "note": (
            "bpb_full_with_eof matches upstream train-gen.py eval_epoch() loss / ln(2) "
            "(compare directly to paper Table 6). Teacher-forced accuracy in this file is "
            "a diagnostic only — use evaluate_cpu_states_bgpt.py for primary conditional "
            "autoregressive greedy byte-wise accuracy."
        ),
    }

    summary_path = out_dir / "cpu_bpb_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    full_bpb = totals["full_with_eof"].bpb
    fut_bpb = totals["future_states"].bpb
    prog_bpb = totals["program_init"].bpb
    print(f"Saved BPB CSV:     {csv_path}")
    print(f"Saved BPB summary: {summary_path}")
    if full_bpb is not None:
        print(f"BPB (full file + EOF, Table 6 comparable): {full_bpb:.6f}")
    if prog_bpb is not None:
        print(f"BPB (program + initial state only):        {prog_bpb:.6f}")
    if fut_bpb is not None:
        print(f"BPB (future CPU states only):              {fut_bpb:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
