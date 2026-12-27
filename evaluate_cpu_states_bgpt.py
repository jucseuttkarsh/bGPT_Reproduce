#!/usr/bin/env python3
"""
Conditional autoregressive CPU-state evaluation for bGPT.

Evaluates a trained bGPT checkpoint (arXiv:2402.19155) on held-out CPU States
binary files (`cpu_states/test/*.bin`).

For each test file:
    raw_file = [1024-byte program memory][16-byte initial CPU state][future CPU states]

Only the BOS/extension prefix, program memory, and initial CPU state are passed
to the model:
    conditioning_context = [bos_patch (16)][program_memory (1024)][initial_state (16)]
                         = 66 patches (1,056 tokens)

The ground-truth future trace (`raw_file[1040:]`) is NEVER entered into the
model context and is NEVER used to choose the generation horizon. The expected
number of future 16-byte state records is derived solely from the program's
4-byte instruction slots up to the terminating HLT instruction (opcode 0),
matching `SimpleCPUSimulator.run()` in `cpu-simulation.py`.

Decoding uses deterministic greedy selection:
    predicted_token = argmax(next_token_logits)

Primary metric (from paper Section 5.3.2):
    byte_accuracy = total_matching_predicted_bytes / total_reference_state_bytes
"""

import argparse
import csv
import hashlib
import inspect
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Constants verified from upstream bGPT source (commit 56b98d647b97c086bf9b3c0b840f0d662545e81c)
# ---------------------------------------------------------------------------

DEFAULT_PATCH_SIZE = 16
DEFAULT_SPECIAL_TOKEN_ID = 256
DEFAULT_MEMORY_SIZE = 1024
DEFAULT_STATE_SIZE = 16
DEFAULT_INSTRUCTION_SIZE = 4
DEFAULT_HLT_OPCODE = 0
DEFAULT_NUM_REGISTERS = 10
DEFAULT_EXTENSION = "bin"
DEFAULT_CHECKPOINT_STATE_KEY = "model"

REPO_ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    patch_size: int
    patch_length: int
    patch_num_layers: int
    byte_num_layers: int
    hidden_size: int
    n_head: int
    n_inner: int
    special_token_id: int = DEFAULT_SPECIAL_TOKEN_ID


@dataclass
class DataConfig:
    extension: str = DEFAULT_EXTENSION
    memory_size: int = DEFAULT_MEMORY_SIZE
    state_size: int = DEFAULT_STATE_SIZE
    instruction_size: int = DEFAULT_INSTRUCTION_SIZE
    hlt_opcode: int = DEFAULT_HLT_OPCODE
    num_registers: int = DEFAULT_NUM_REGISTERS


@dataclass
class EvalRuntimeConfig:
    decoding: str = "greedy"
    on_special_token: str = "stop"
    save_predictions: bool = True
    save_reconstructed: bool = False
    skip_invalid_files: bool = False
    strict_horizon_match: bool = True
    check_dataset_integrity: bool = True
    checkpoint_state_key: str = DEFAULT_CHECKPOINT_STATE_KEY
    allow_raw_state_dict: bool = False


@dataclass
class EvaluationConfig:
    model: ModelConfig
    data: DataConfig
    evaluation: EvalRuntimeConfig
    source_path: Optional[str] = None


@dataclass
class HorizonInfo:
    num_executed_instructions: int
    expected_future_states: int
    expected_future_bytes: int
    hlt_slot_index: int
    initial_pc: int
    is_canonical_hlt: bool
    hlt_instruction_bytes: Tuple[int, int, int, int]


@dataclass
class FileValidationResult:
    path: str
    relpath: str
    file_size: int
    valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    program_memory_sha256: Optional[str] = None
    active_program_sha256: Optional[str] = None
    initial_state_sha256: Optional[str] = None
    expected_future_states: Optional[int] = None
    reference_future_states: Optional[int] = None
    hlt_slot_index: Optional[int] = None
    initial_pc: Optional[int] = None
    is_canonical_hlt: Optional[bool] = None
    filename_matches_md5_warning: bool = False


@dataclass
class GenerationResult:
    generated_bytes: List[int]
    generated_states: int
    expected_states: int
    expected_bytes: int
    premature_special_tokens: List[Dict[str, int]]
    stopped_prematurely: bool
    context_limit_reached: bool
    incomplete: bool
    elapsed_seconds: float


@dataclass
class SampleMetrics:
    reference_future_states: int
    reference_future_bytes: int
    generated_states: int
    generated_bytes: int
    matched_bytes: int
    byte_accuracy: Optional[float]
    exact_matched_states: int
    exact_state_accuracy: Optional[float]
    full_trace_exact_match: bool
    first_mismatch_byte: Optional[int]
    first_mismatch_state: Optional[int]
    first_mismatch_offset_in_state: Optional[int]
    premature_special_token_count: int
    premature_special_token_positions: List[Dict[str, int]]
    stopped_prematurely: bool
    context_limit_reached: bool
    incomplete: bool


# ---------------------------------------------------------------------------
# Configuration loading & validation
# ---------------------------------------------------------------------------


def _require_int(mapping: Dict[str, Any], key: str, section: str, min_value: int = 1) -> int:
    if key not in mapping or mapping[key] is None:
        raise ValueError(
            f"Missing required configuration field '{section}.{key}'. "
            f"Copy configs/cpu_evaluation.example.json and fill in the exact "
            f"hyperparameters used to train your checkpoint."
        )
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Configuration field '{section}.{key}' must be an integer, got {type(value).__name__}: {value!r}"
        )
    if value < min_value:
        raise ValueError(
            f"Configuration field '{section}.{key}' must be >= {min_value}, got {value}"
        )
    return value


def _optional_bool(mapping: Dict[str, Any], key: str, default: bool, section: str) -> bool:
    if key not in mapping:
        return default
    value = mapping[key]
    if not isinstance(value, bool):
        raise ValueError(
            f"Configuration field '{section}.{key}' must be a boolean, got {type(value).__name__}: {value!r}"
        )
    return value


def load_evaluation_config(config_path: str) -> EvaluationConfig:
    """Load and strictly validate evaluation configuration from JSON."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {path}. "
            f"Copy configs/cpu_evaluation.example.json to configs/cpu_evaluation.json "
            f"and set model.patch_length (512 vs 1024) and other fields to match your checkpoint."
        )

    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"Configuration root must be a JSON object, got {type(raw).__name__}")

    if "model" not in raw or not isinstance(raw["model"], dict):
        raise ValueError("Configuration must contain a 'model' object.")
    model_raw = raw["model"]

    patch_size = _require_int(model_raw, "patch_size", "model", min_value=1)
    patch_length = _require_int(model_raw, "patch_length", "model", min_value=1)
    patch_num_layers = _require_int(model_raw, "patch_num_layers", "model", min_value=1)
    byte_num_layers = _require_int(model_raw, "byte_num_layers", "model", min_value=1)
    hidden_size = _require_int(model_raw, "hidden_size", "model", min_value=1)

    if "n_head" in model_raw and model_raw["n_head"] is not None:
        n_head = _require_int(model_raw, "n_head", "model", min_value=1)
    else:
        if hidden_size % 64 != 0:
            raise ValueError(
                f"model.n_head is omitted and hidden_size ({hidden_size}) is not divisible by 64. "
                f"Specify model.n_head explicitly."
            )
        n_head = hidden_size // 64

    if hidden_size % n_head != 0:
        raise ValueError(
            f"Invalid Transformer config: model.hidden_size ({hidden_size}) must be divisible "
            f"by model.n_head ({n_head})."
        )

    if "n_inner" in model_raw and model_raw["n_inner"] is not None:
        n_inner = _require_int(model_raw, "n_inner", "model", min_value=1)
    else:
        n_inner = hidden_size * 4

    special_token_id = model_raw.get("special_token_id", DEFAULT_SPECIAL_TOKEN_ID)
    if isinstance(special_token_id, bool) or not isinstance(special_token_id, int) or special_token_id != 256:
        raise ValueError(
            f"model.special_token_id must be 256 (verified from upstream utils.py), got {special_token_id!r}"
        )

    model_cfg = ModelConfig(
        patch_size=patch_size,
        patch_length=patch_length,
        patch_num_layers=patch_num_layers,
        byte_num_layers=byte_num_layers,
        hidden_size=hidden_size,
        n_head=n_head,
        n_inner=n_inner,
        special_token_id=special_token_id,
    )

    data_raw = raw.get("data", {})
    if not isinstance(data_raw, dict):
        raise ValueError("Configuration field 'data' must be a JSON object if provided.")

    extension = str(data_raw.get("extension", DEFAULT_EXTENSION)).lstrip(".")
    if not extension:
        raise ValueError("data.extension must be a non-empty file extension string (e.g. 'bin').")

    memory_size = _require_int(
        {"memory_size": data_raw.get("memory_size", DEFAULT_MEMORY_SIZE)},
        "memory_size",
        "data",
        min_value=1,
    )
    state_size = _require_int(
        {"state_size": data_raw.get("state_size", DEFAULT_STATE_SIZE)},
        "state_size",
        "data",
        min_value=1,
    )
    instruction_size = _require_int(
        {"instruction_size": data_raw.get("instruction_size", DEFAULT_INSTRUCTION_SIZE)},
        "instruction_size",
        "data",
        min_value=1,
    )
    hlt_opcode = _require_int(
        {"hlt_opcode": data_raw.get("hlt_opcode", DEFAULT_HLT_OPCODE)},
        "hlt_opcode",
        "data",
        min_value=0,
    )
    if hlt_opcode > 255:
        raise ValueError(f"data.hlt_opcode must be in [0, 255], got {hlt_opcode}")

    num_registers = _require_int(
        {"num_registers": data_raw.get("num_registers", DEFAULT_NUM_REGISTERS)},
        "num_registers",
        "data",
        min_value=1,
    )

    if state_size != 2 + instruction_size + num_registers:
        raise ValueError(
            f"Inconsistent data layout: state_size ({state_size}) != "
            f"PC(1) + ACC(1) + instruction_size({instruction_size}) + num_registers({num_registers}) "
            f"= {2 + instruction_size + num_registers}."
        )
    if memory_size % instruction_size != 0:
        raise ValueError(
            f"data.memory_size ({memory_size}) must be divisible by data.instruction_size ({instruction_size})."
        )
    if memory_size % patch_size != 0:
        raise ValueError(
            f"data.memory_size ({memory_size}) must be divisible by model.patch_size ({patch_size}) "
            f"to preserve exact patch alignment between program memory and CPU states."
        )
    if state_size != patch_size:
        raise ValueError(
            f"For the standard bGPT CPU States alignment, data.state_size ({state_size}) must equal "
            f"model.patch_size ({patch_size})."
        )

    data_cfg = DataConfig(
        extension=extension,
        memory_size=memory_size,
        state_size=state_size,
        instruction_size=instruction_size,
        hlt_opcode=hlt_opcode,
        num_registers=num_registers,
    )

    eval_raw = raw.get("evaluation", {})
    if not isinstance(eval_raw, dict):
        raise ValueError("Configuration field 'evaluation' must be a JSON object if provided.")

    decoding = str(eval_raw.get("decoding", "greedy")).lower()
    if decoding != "greedy":
        raise ValueError(
            f"Unsupported evaluation.decoding={decoding!r}. This evaluator implements only "
            f"deterministic 'greedy' decoding (argmax of next_token_logits) to reproduce "
            f"paper Section 5.3.2."
        )

    on_special_token = str(eval_raw.get("on_special_token", "stop")).lower()
    if on_special_token != "stop":
        raise ValueError(
            f"Unsupported evaluation.on_special_token={on_special_token!r}. "
            f"Only 'stop' is supported (matching upstream bGPTLMHeadModel.generate() / inference.py)."
        )

    checkpoint_state_key = eval_raw.get("checkpoint_state_key", DEFAULT_CHECKPOINT_STATE_KEY)
    if not isinstance(checkpoint_state_key, str) or not checkpoint_state_key:
        raise ValueError("evaluation.checkpoint_state_key must be a non-empty string.")

    eval_cfg = EvalRuntimeConfig(
        decoding=decoding,
        on_special_token=on_special_token,
        save_predictions=_optional_bool(eval_raw, "save_predictions", True, "evaluation"),
        save_reconstructed=_optional_bool(eval_raw, "save_reconstructed", False, "evaluation"),
        skip_invalid_files=_optional_bool(eval_raw, "skip_invalid_files", False, "evaluation"),
        strict_horizon_match=_optional_bool(eval_raw, "strict_horizon_match", True, "evaluation"),
        check_dataset_integrity=_optional_bool(eval_raw, "check_dataset_integrity", True, "evaluation"),
        checkpoint_state_key=checkpoint_state_key,
        allow_raw_state_dict=_optional_bool(eval_raw, "allow_raw_state_dict", False, "evaluation"),
    )

    return EvaluationConfig(
        model=model_cfg,
        data=data_cfg,
        evaluation=eval_cfg,
        source_path=str(path),
    )


# ---------------------------------------------------------------------------
# Pure binary parsing, preprocessing & horizon derivation (no PyTorch needed)
# ---------------------------------------------------------------------------


def parse_cpu_bin_file(
    raw_bytes: bytes,
    memory_size: int = DEFAULT_MEMORY_SIZE,
    state_size: int = DEFAULT_STATE_SIZE,
) -> Tuple[bytes, bytes, bytes]:
    """
    Split a raw CPU States binary record into its three logical segments.

    Layout verified from `cpu-simulation.py` (`SimpleCPUSimulator.export_state` & `run`):
        - program_memory: raw_bytes[0 : memory_size]                     (1,024 bytes)
        - initial_state:  raw_bytes[memory_size : memory_size+state_size] (16 bytes)
        - future_trace:   raw_bytes[memory_size+state_size :]             (16 * K bytes)

    Raises ValueError if the file is too short or future_trace is not state-aligned.
    """
    min_size = memory_size + state_size
    if len(raw_bytes) < min_size:
        raise ValueError(
            f"CPU binary file is too short: got {len(raw_bytes)} bytes, "
            f"expected at least {min_size} bytes ({memory_size} memory + {state_size} initial state)."
        )

    program_memory = raw_bytes[:memory_size]
    initial_state = raw_bytes[memory_size:min_size]
    future_trace = raw_bytes[min_size:]

    if len(future_trace) % state_size != 0:
        raise ValueError(
            f"Future CPU trace length ({len(future_trace)} bytes) is not divisible by "
            f"state_size ({state_size} bytes)."
        )

    return program_memory, initial_state, future_trace


def build_bos_patch(
    extension: str = DEFAULT_EXTENSION,
    patch_size: int = DEFAULT_PATCH_SIZE,
    special_token_id: int = DEFAULT_SPECIAL_TOKEN_ID,
) -> List[int]:
    """
    Construct the file-extension BOS patch exactly as `read_bytes()` in
    upstream `train-gen.py` (lines 97-111) and `inference.py` (lines 35-51).

    For extension `.bin` and patch_size=16:
        [98, 105, 110, 256, 256, ..., 256]  (length 16)
    """
    ext_clean = extension.lstrip(".")
    if not ext_clean:
        raise ValueError("File extension must be non-empty.")

    ext_bytes = list(bytearray(ext_clean, "utf-8"))[:patch_size]
    bos_patch = ext_bytes + [special_token_id] * (patch_size - len(ext_bytes))
    if len(bos_patch) != patch_size:
        raise AssertionError(f"BOS patch length mismatch: {len(bos_patch)} != {patch_size}")
    return bos_patch


def build_conditioning_context(
    program_memory: bytes,
    initial_state: bytes,
    extension: str = DEFAULT_EXTENSION,
    patch_size: int = DEFAULT_PATCH_SIZE,
    special_token_id: int = DEFAULT_SPECIAL_TOKEN_ID,
    expected_memory_size: int = DEFAULT_MEMORY_SIZE,
    expected_state_size: int = DEFAULT_STATE_SIZE,
) -> List[int]:
    """
    Build the exact bGPT conditioning context for conditional CPU-state evaluation.

    NOTE: By design, this function accepts ONLY `program_memory` and `initial_state`.
    It never accepts or appends `future_trace` and does NOT append the trailing EOF
    `[256] * patch_size` sentinel patch used at the end of complete training files.

    Result for standard settings (patch_size=16, memory_size=1024, state_size=16):
        - Patch 0:     bos_patch       (16 tokens)
        - Patches 1..64: program_memory (1,024 tokens)
        - Patch 65:    initial_state   (16 tokens)
        - Total:       66 patches      (1,056 tokens)
    """
    if len(program_memory) != expected_memory_size:
        raise ValueError(
            f"program_memory length must be {expected_memory_size} bytes, got {len(program_memory)}"
        )
    if len(initial_state) != expected_state_size:
        raise ValueError(
            f"initial_state length must be {expected_state_size} bytes, got {len(initial_state)}"
        )

    bos_patch = build_bos_patch(
        extension=extension,
        patch_size=patch_size,
        special_token_id=special_token_id,
    )
    tokens = bos_patch + list(program_memory) + list(initial_state)

    if len(tokens) % patch_size != 0:
        raise ValueError(
            f"Conditioning context length ({len(tokens)}) is not divisible by patch_size ({patch_size})."
        )
    return tokens


def tokens_to_patches(tokens: Sequence[int], patch_size: int = DEFAULT_PATCH_SIZE) -> List[List[int]]:
    """Reshape a flat token list into a list of complete `patch_size` patches."""
    if len(tokens) % patch_size != 0:
        raise ValueError(
            f"Token sequence length ({len(tokens)}) is not divisible by patch_size ({patch_size})."
        )
    return [list(tokens[i : i + patch_size]) for i in range(0, len(tokens), patch_size)]


def derive_expected_horizon(
    program_memory: bytes,
    initial_state: bytes,
    instruction_size: int = DEFAULT_INSTRUCTION_SIZE,
    hlt_opcode: int = DEFAULT_HLT_OPCODE,
    state_size: int = DEFAULT_STATE_SIZE,
) -> HorizonInfo:
    """
    Independently derive the expected number of future 16-byte CPU state records
    WITHOUT looking at the ground-truth future trace.

    Verified from `SimpleCPUSimulator._fetch()`, `_decode()`, `_execute()`, and `run()`
    in `cpu-simulation.py`:
      - Before the loop, state 0 (initial state) is written.
      - Each iteration executes:
          1. `_fetch()`: loads `memory[PC*4 : PC*4+4]` into `IR`, increments `PC = min(PC+1, num_slots-1)`
          2. Writes a 16-byte state record (BEFORE `_execute()`)
          3. `_execute()`: returns `False` iff `op == HLT (0)`, breaking the loop.
      - There are no jump/branch instructions in the simulator's ISA.
      - Therefore, starting from `initial_pc` (0 for standard dataset files), the exact
        number of recorded future states equals the number of instructions fetched up to
        and including the first `HLT` instruction (`hlt_slot_index - initial_pc + 1`).
    """
    if len(program_memory) % instruction_size != 0:
        raise ValueError(
            f"program_memory length ({len(program_memory)}) is not divisible by "
            f"instruction_size ({instruction_size})."
        )
    if len(initial_state) != state_size:
        raise ValueError(
            f"initial_state length ({len(initial_state)}) does not match state_size ({state_size})."
        )

    num_slots = len(program_memory) // instruction_size
    initial_pc = int(initial_state[0])
    if initial_pc < 0 or initial_pc >= num_slots:
        raise ValueError(
            f"Initial PC ({initial_pc}) is out of range for memory with {num_slots} instruction slots."
        )

    pc = initial_pc
    steps = 0
    while steps < num_slots:
        start = pc * instruction_size
        inst = program_memory[start : start + instruction_size]
        op = inst[0]
        steps += 1
        if op == hlt_opcode:
            inst_tuple = (int(inst[0]), int(inst[1]), int(inst[2]), int(inst[3]))
            is_canonical_hlt = inst_tuple[1] == 0 and inst_tuple[2] == 0 and inst_tuple[3] == 0
            return HorizonInfo(
                num_executed_instructions=steps,
                expected_future_states=steps,
                expected_future_bytes=steps * state_size,
                hlt_slot_index=pc,
                initial_pc=initial_pc,
                is_canonical_hlt=is_canonical_hlt,
                hlt_instruction_bytes=inst_tuple,
            )
        pc = min(pc + 1, num_slots - 1)

    raise ValueError(
        f"No terminating HLT instruction (opcode={hlt_opcode}) found within {num_slots} "
        f"instruction slots starting from PC={initial_pc}."
    )


# ---------------------------------------------------------------------------
# Dataset discovery & integrity validation
# ---------------------------------------------------------------------------


def discover_dataset_files(directory: str, extension: str = DEFAULT_EXTENSION) -> List[Path]:
    """Return sorted list of files matching `.<extension>` recursively under `directory`."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {root}")

    ext_lower = "." + extension.lstrip(".").lower()
    matched = [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() == ext_lower
    ]
    matched.sort(key=lambda p: p.relative_to(root).as_posix())
    return matched


def validate_cpu_file(
    file_path: Path,
    base_dir: Path,
    data_cfg: DataConfig,
    strict_horizon_match: bool = True,
) -> FileValidationResult:
    """Validate structure, alignment, HLT termination, and horizon consistency of one file."""
    relpath = file_path.relative_to(base_dir).as_posix()
    errors: List[str] = []
    warnings: List[str] = []

    raw_bytes = file_path.read_bytes()
    file_size = len(raw_bytes)

    result = FileValidationResult(
        path=str(file_path),
        relpath=relpath,
        file_size=file_size,
        valid=False,
        errors=errors,
        warnings=warnings,
    )

    try:
        program_memory, initial_state, future_trace = parse_cpu_bin_file(
            raw_bytes,
            memory_size=data_cfg.memory_size,
            state_size=data_cfg.state_size,
        )
    except ValueError as exc:
        errors.append(str(exc))
        return result

    result.program_memory_sha256 = hashlib.sha256(program_memory).hexdigest()
    result.initial_state_sha256 = hashlib.sha256(initial_state).hexdigest()
    reference_future_states = len(future_trace) // data_cfg.state_size
    result.reference_future_states = reference_future_states

    initial_pc = int(initial_state[0])
    result.initial_pc = initial_pc
    if initial_pc != 0:
        warnings.append(
            f"Initial PC is {initial_pc} (expected 0 for standard cpu-simulation.py output)."
        )

    if reference_future_states == 0:
        errors.append("File contains 0 future CPU states after the 16-byte initial state.")

    try:
        horizon = derive_expected_horizon(
            program_memory=program_memory,
            initial_state=initial_state,
            instruction_size=data_cfg.instruction_size,
            hlt_opcode=data_cfg.hlt_opcode,
            state_size=data_cfg.state_size,
        )
    except ValueError as exc:
        errors.append(str(exc))
        return result

    result.expected_future_states = horizon.expected_future_states
    result.hlt_slot_index = horizon.hlt_slot_index
    result.is_canonical_hlt = horizon.is_canonical_hlt

    active_end = (horizon.hlt_slot_index + 1) * data_cfg.instruction_size
    result.active_program_sha256 = hashlib.sha256(program_memory[:active_end]).hexdigest()

    if not horizon.is_canonical_hlt:
        warnings.append(
            f"Non-canonical HLT instruction bytes at slot {horizon.hlt_slot_index}: "
            f"{horizon.hlt_instruction_bytes} (expected ({data_cfg.hlt_opcode}, 0, 0, 0))."
        )

    if reference_future_states != horizon.expected_future_states:
        msg = (
            f"Horizon mismatch: program-derived expected future states = "
            f"{horizon.expected_future_states} (HLT at slot {horizon.hlt_slot_index}), "
            f"but recorded reference trace has {reference_future_states} states."
        )
        if strict_horizon_match:
            errors.append(msg)
        else:
            warnings.append(msg)

    # Check whether stem looks like a 32-hex MD5 filename (from cpu-simulation.py)
    stem = file_path.stem
    if len(stem) == 32 and all(c in "0123456789abcdefABCDEF" for c in stem):
        result.filename_matches_md5_warning = True

    result.valid = len(errors) == 0
    return result


def build_dataset_integrity_report(
    test_dir: str,
    data_cfg: DataConfig,
    strict_horizon_match: bool = True,
    limit: Optional[int] = None,
    train_dir: Optional[str] = None,
) -> Tuple[List[FileValidationResult], Dict[str, Any]]:
    """
    Validate test files (and optionally detect program overlap with a training directory).
    Never modifies any file inside `test_dir` or `train_dir`.
    """
    test_root = Path(test_dir)
    all_test_files = discover_dataset_files(test_dir, extension=data_cfg.extension)
    selected_files = all_test_files[:limit] if limit is not None else all_test_files

    validations: List[FileValidationResult] = []
    program_hash_to_files: Dict[str, List[str]] = {}
    md5_named_count = 0
    valid_count = 0
    invalid_count = 0
    warning_count = 0
    horizon_mismatches = 0
    missing_hlt_count = 0
    non_canonical_hlt_count = 0
    nonzero_initial_pc_count = 0

    for fp in selected_files:
        v = validate_cpu_file(fp, test_root, data_cfg, strict_horizon_match=strict_horizon_match)
        validations.append(v)
        if v.valid:
            valid_count += 1
        else:
            invalid_count += 1
        if v.warnings:
            warning_count += 1
        if v.filename_matches_md5_warning:
            md5_named_count += 1
        if v.expected_future_states is None and any("HLT" in e for e in v.errors):
            missing_hlt_count += 1
        if v.is_canonical_hlt is False:
            non_canonical_hlt_count += 1
        if v.initial_pc is not None and v.initial_pc != 0:
            nonzero_initial_pc_count += 1
        if (
            v.expected_future_states is not None
            and v.reference_future_states is not None
            and v.expected_future_states != v.reference_future_states
        ):
            horizon_mismatches += 1
        if v.program_memory_sha256 is not None:
            program_hash_to_files.setdefault(v.program_memory_sha256, []).append(v.relpath)

    duplicate_programs = {
        h: paths for h, paths in program_hash_to_files.items() if len(paths) > 1
    }

    overlap_report: Optional[Dict[str, Any]] = None
    if train_dir is not None:
        train_root = Path(train_dir)
        train_files = discover_dataset_files(train_dir, extension=data_cfg.extension)
        train_program_hashes = set()
        train_unreadable = 0
        for tfp in train_files:
            try:
                with tfp.open("rb") as f:
                    header = f.read(data_cfg.memory_size)
                if len(header) >= data_cfg.memory_size:
                    train_program_hashes.add(hashlib.sha256(header).hexdigest())
                else:
                    train_unreadable += 1
            except OSError:
                train_unreadable += 1

        overlapping_test_hashes = sorted(
            h for h in program_hash_to_files.keys() if h in train_program_hashes
        )
        overlapping_test_files = [
            p for h in overlapping_test_hashes for p in program_hash_to_files[h]
        ]
        overlap_report = {
            "train_dir": str(train_root),
            "train_files_scanned": len(train_files),
            "train_unreadable_or_short_files": train_unreadable,
            "train_unique_program_hashes": len(train_program_hashes),
            "overlapping_unique_program_hashes": len(overlapping_test_hashes),
            "overlapping_test_file_count": len(overlapping_test_files),
            "overlapping_test_files_sample": overlapping_test_files[:50],
        }

    report: Dict[str, Any] = {
        "test_dir": str(test_root),
        "total_discovered_test_files": len(all_test_files),
        "files_checked": len(selected_files),
        "valid_files": valid_count,
        "invalid_files": invalid_count,
        "files_with_warnings": warning_count,
        "missing_hlt_files": missing_hlt_count,
        "non_canonical_hlt_files": non_canonical_hlt_count,
        "nonzero_initial_pc_files": nonzero_initial_pc_count,
        "horizon_mismatch_files": horizon_mismatches,
        "unique_program_memory_hashes": len(program_hash_to_files),
        "duplicate_program_memory_hash_groups": len(duplicate_programs),
        "duplicate_program_memory_examples": {
            h: paths for h, paths in list(duplicate_programs.items())[:20]
        },
        "md5_like_filename_count": md5_named_count,
        "filename_collision_note": (
            "Upstream cpu-simulation.py names files as MD5(''.join(program)) + '.bin', "
            "omitting initial CPU state (ACC and registers). Duplicate programs generated "
            "with different initial states overwrite the same file inside train/ or test/, "
            "and identical programs (especially short ones such as 1-instruction ['HLT']) "
            "can appear in both train/ and test/."
        ),
        "train_test_program_overlap": overlap_report,
        "invalid_file_details": [
            {"relpath": v.relpath, "file_size": v.file_size, "errors": v.errors, "warnings": v.warnings}
            for v in validations
            if not v.valid
        ][:100],
    }
    return validations, report


# ---------------------------------------------------------------------------
# Metrics (primary paper metric + diagnostic metrics)
# ---------------------------------------------------------------------------


def compute_sample_metrics(
    reference_future_bytes: bytes,
    generated_result: GenerationResult,
    state_size: int = DEFAULT_STATE_SIZE,
) -> SampleMetrics:
    """
    Compare generated future CPU-state bytes against the held-out reference trace.

    Primary paper metric (Section 5.3.2):
        byte_accuracy = matched_bytes / len(reference_future_bytes)

    Note: Ungenerated bytes after a premature <eop> (token 256) stop or context-limit
    stop count toward `reference_future_bytes` (the denominator) and do NOT match.
    """
    ref_len = len(reference_future_bytes)
    if ref_len % state_size != 0:
        raise ValueError(
            f"reference_future_bytes length ({ref_len}) must be divisible by state_size ({state_size})."
        )
    ref_states = ref_len // state_size
    pred = generated_result.generated_bytes
    pred_len = len(pred)

    matched_bytes = 0
    compare_len = min(ref_len, pred_len)
    for i in range(compare_len):
        if pred[i] == reference_future_bytes[i]:
            matched_bytes += 1

    # First mismatch across full reference trace (including truncation mismatch)
    first_mismatch_byte: Optional[int] = None
    for i in range(ref_len):
        if i >= pred_len or pred[i] != reference_future_bytes[i]:
            first_mismatch_byte = i
            break
    if first_mismatch_byte is None and pred_len != ref_len:
        first_mismatch_byte = ref_len

    first_mismatch_state = (
        first_mismatch_byte // state_size if first_mismatch_byte is not None else None
    )
    first_mismatch_offset = (
        first_mismatch_byte % state_size if first_mismatch_byte is not None else None
    )

    # Diagnostic: exact 16-byte CPU-state record accuracy (NOT the primary paper metric)
    exact_matched_states = 0
    for s in range(ref_states):
        start = s * state_size
        end = start + state_size
        if end <= pred_len and bytes(pred[start:end]) == reference_future_bytes[start:end]:
            exact_matched_states += 1

    byte_accuracy = (matched_bytes / ref_len) if ref_len > 0 else None
    exact_state_accuracy = (exact_matched_states / ref_states) if ref_states > 0 else None
    full_trace_exact_match = (pred_len == ref_len) and (matched_bytes == ref_len)

    return SampleMetrics(
        reference_future_states=ref_states,
        reference_future_bytes=ref_len,
        generated_states=generated_result.generated_states,
        generated_bytes=pred_len,
        matched_bytes=matched_bytes,
        byte_accuracy=byte_accuracy,
        exact_matched_states=exact_matched_states,
        exact_state_accuracy=exact_state_accuracy,
        full_trace_exact_match=full_trace_exact_match,
        first_mismatch_byte=first_mismatch_byte,
        first_mismatch_state=first_mismatch_state,
        first_mismatch_offset_in_state=first_mismatch_offset,
        premature_special_token_count=len(generated_result.premature_special_tokens),
        premature_special_token_positions=list(generated_result.premature_special_tokens),
        stopped_prematurely=generated_result.stopped_prematurely,
        context_limit_reached=generated_result.context_limit_reached,
        incomplete=generated_result.incomplete,
    )


def aggregate_metrics(sample_metrics_list: Sequence[SampleMetrics]) -> Dict[str, Any]:
    """Compute aggregate primary and diagnostic metrics across all evaluated files."""
    num_files = len(sample_metrics_list)
    total_ref_bytes = sum(m.reference_future_bytes for m in sample_metrics_list)
    total_matched_bytes = sum(m.matched_bytes for m in sample_metrics_list)
    total_ref_states = sum(m.reference_future_states for m in sample_metrics_list)
    total_exact_states = sum(m.exact_matched_states for m in sample_metrics_list)
    total_generated_bytes = sum(m.generated_bytes for m in sample_metrics_list)
    total_generated_states = sum(m.generated_states for m in sample_metrics_list)
    total_premature_tokens = sum(m.premature_special_token_count for m in sample_metrics_list)
    files_with_premature_stop = sum(1 for m in sample_metrics_list if m.stopped_prematurely)
    files_with_context_limit = sum(1 for m in sample_metrics_list if m.context_limit_reached)
    incomplete_files = sum(1 for m in sample_metrics_list if m.incomplete)
    full_trace_exact_matches = sum(1 for m in sample_metrics_list if m.full_trace_exact_match)

    byte_accuracy = (total_matched_bytes / total_ref_bytes) if total_ref_bytes > 0 else None
    exact_state_accuracy = (total_exact_states / total_ref_states) if total_ref_states > 0 else None
    full_trace_exact_accuracy = (full_trace_exact_matches / num_files) if num_files > 0 else None

    return {
        "primary_paper_metric": {
            "name": "byte_wise_accuracy",
            "definition": "total_matching_predicted_bytes / total_reference_state_bytes (excluding 1024-byte memory and 16-byte initial state)",
            "value": byte_accuracy,
            "percent": (byte_accuracy * 100.0) if byte_accuracy is not None else None,
            "total_matching_predicted_bytes": total_matched_bytes,
            "total_reference_state_bytes": total_ref_bytes,
        },
        "diagnostic_metrics_not_paper_primary": {
            "evaluated_files": num_files,
            "total_generated_bytes": total_generated_bytes,
            "total_generated_states": total_generated_states,
            "total_reference_states": total_ref_states,
            "total_exact_matched_states": total_exact_states,
            "exact_cpu_state_record_accuracy": exact_state_accuracy,
            "exact_cpu_state_record_accuracy_percent": (
                exact_state_accuracy * 100.0 if exact_state_accuracy is not None else None
            ),
            "full_trace_exact_matches": full_trace_exact_matches,
            "full_trace_exact_match_rate": full_trace_exact_accuracy,
            "premature_special_token_count": total_premature_tokens,
            "files_stopped_prematurely_by_token_256": files_with_premature_stop,
            "files_stopped_by_context_limit": files_with_context_limit,
            "incomplete_prediction_files": incomplete_files,
        },
    }


# ---------------------------------------------------------------------------
# Output safety & saving helpers
# ---------------------------------------------------------------------------


def ensure_safe_output_dir(
    output_dir: str,
    input_dirs: Sequence[str],
) -> Path:
    """
    Create output_dir if needed and prevent writing outputs into dataset input folders
    or Kaggle read-only `/kaggle/input` paths.
    """
    out_path = Path(output_dir).resolve()
    out_str_posix = out_path.as_posix().lower()
    if out_str_posix == "/kaggle/input" or out_str_posix.startswith("/kaggle/input/"):
        raise ValueError(
            f"Refusing to write outputs under read-only Kaggle input path: {out_path}. "
            f"Use a writable path under /kaggle/working/."
        )

    for inp in input_dirs:
        if inp is None:
            continue
        in_path = Path(inp).resolve()
        if out_path == in_path or in_path in out_path.parents:
            raise ValueError(
                f"Refusing to write outputs ({out_path}) inside dataset input directory ({in_path})."
            )

    out_path.mkdir(parents=True, exist_ok=True)
    return out_path


def _safe_artifact_stem(relpath: str) -> str:
    """Convert a relative file path into a collision-free flat filename stem."""
    p = Path(relpath)
    no_suffix = p.with_suffix("")
    return "__".join(no_suffix.parts)


def write_results_csv(csv_path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    fieldnames = [
        "filename",
        "relpath",
        "status",
        "expected_future_states",
        "expected_future_bytes",
        "reference_future_states",
        "reference_future_bytes",
        "generated_states",
        "generated_bytes",
        "matched_bytes",
        "byte_accuracy",
        "exact_matched_states",
        "exact_state_accuracy",
        "full_trace_exact_match",
        "first_mismatch_byte",
        "first_mismatch_state",
        "first_mismatch_offset_in_state",
        "premature_special_token_count",
        "premature_special_token_positions",
        "stopped_prematurely",
        "context_limit_reached",
        "incomplete",
        "elapsed_seconds",
        "error",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


# ---------------------------------------------------------------------------
# PyTorch / bGPT model loading & greedy autoregressive generation (lazy imports)
# ---------------------------------------------------------------------------


def _import_torch_and_bgpt():
    """Lazily import PyTorch, Transformers, and upstream bGPT model classes."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to run model evaluation. See requirements-cpu-evaluation.txt "
            "and CPU_EVALUATION.md for installation instructions."
        ) from exc

    try:
        from transformers import GPT2Config
    except ImportError as exc:
        raise ImportError(
            "Hugging Face `transformers` is required to run model evaluation. "
            "Install dependencies listed in requirements-cpu-evaluation.txt."
        ) from exc

    repo_root_str = str(REPO_ROOT)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)

    try:
        import utils as bgpt_utils
    except ImportError as exc:
        raise ImportError(
            f"Failed to import upstream `utils.py` ({exc}). Note that `utils.py` imports "
            f"`from samplings import top_p_sampling, top_k_sampling, temperature_sampling` "
            f"at module load time, so the `samplings` package (samplings==0.1.7) must be installed "
            f"even though this evaluator uses deterministic greedy argmax decoding."
        ) from exc

    return torch, GPT2Config, bgpt_utils


def resolve_device(device_arg: str):
    """Resolve 'auto', 'cuda', or 'cpu' into a torch.device object."""
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required to resolve device.") from exc

    choice = device_arg.lower()
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Requested --device cuda, but torch.cuda.is_available() is False. "
                "Use --device auto or --device cpu, or check your CUDA installation."
            )
        return torch.device("cuda")
    if choice == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Invalid --device value {device_arg!r}. Choose from: auto, cuda, cpu.")


def _torch_load_cpu(torch_module, checkpoint_path: Path):
    """Load checkpoint onto CPU safely across PyTorch 1.13 through 2.6+."""
    load_kwargs: Dict[str, Any] = {"map_location": torch_module.device("cpu")}
    try:
        sig = inspect.signature(torch_module.load)
        if "weights_only" in sig.parameters:
            # Upstream train-gen.py checkpoints include optimizer, lr_sched, and Python floats.
            load_kwargs["weights_only"] = False
    except (TypeError, ValueError):
        pass
    return torch_module.load(str(checkpoint_path), **load_kwargs)


def load_bgpt_checkpoint(
    checkpoint_path: str,
    eval_config: EvaluationConfig,
    device,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Construct the upstream `bGPTLMHeadModel` and strictly load a trained checkpoint.

    Guarantees:
      - Uses exact upstream `PatchLevelDecoder`, `ByteLevelDecoder`, and `bGPTLMHeadModel`.
      - Strict `state_dict` loading (`strict=True`) with NO silent `strict=False` fallback.
      - Clear, actionable errors for missing keys, DDP `module.` prefixes, or `patch_length`
        mismatches (e.g., 512 vs 1024).
      - Moves model to `device` and sets `model.eval()`.
    """
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_file}")
    if not ckpt_file.is_file():
        raise ValueError(f"Checkpoint path is not a file: {ckpt_file}")

    torch, GPT2Config, bgpt_utils = _import_torch_and_bgpt()
    model_cfg = eval_config.model

    # Upstream utils.py captures PATCH_SIZE at import time via `from config import *`.
    upstream_patch_size = getattr(bgpt_utils, "PATCH_SIZE", None)
    if upstream_patch_size != model_cfg.patch_size:
        print(
            f"[WARNING] config.py has PATCH_SIZE={upstream_patch_size}, but evaluation config "
            f"specifies model.patch_size={model_cfg.patch_size}. Synchronizing utils.PATCH_SIZE "
            f"in memory without modifying config.py.",
            file=sys.stderr,
        )
        bgpt_utils.PATCH_SIZE = model_cfg.patch_size

    # Match upstream train-gen.py GPT2Config construction (lines 42-53)
    patch_config = GPT2Config(
        vocab_size=1,
        n_positions=model_cfg.patch_length,
        n_embd=model_cfg.hidden_size,
        n_layer=model_cfg.patch_num_layers,
        n_head=model_cfg.n_head,
        n_inner=model_cfg.n_inner,
    )
    byte_config = GPT2Config(
        vocab_size=model_cfg.special_token_id + 1,
        n_positions=model_cfg.patch_size + 1,
        n_embd=model_cfg.hidden_size,
        n_layer=model_cfg.byte_num_layers,
        n_head=model_cfg.n_head,
        n_inner=model_cfg.n_inner,
    )

    model = bgpt_utils.bGPTLMHeadModel(patch_config, byte_config)
    raw_checkpoint = _torch_load_cpu(torch, ckpt_file)

    state_key = eval_config.evaluation.checkpoint_state_key
    ckpt_metadata: Dict[str, Any] = {
        "checkpoint_path": str(ckpt_file),
        "checkpoint_state_key": state_key,
    }

    if isinstance(raw_checkpoint, dict) and state_key in raw_checkpoint:
        state_dict = raw_checkpoint[state_key]
        for meta_key in ("epoch", "best_epoch", "min_eval_loss"):
            if meta_key in raw_checkpoint:
                value = raw_checkpoint[meta_key]
                if isinstance(value, (int, float, str, bool)) or value is None:
                    ckpt_metadata[meta_key] = value
    elif (
        eval_config.evaluation.allow_raw_state_dict
        and isinstance(raw_checkpoint, dict)
        and len(raw_checkpoint) > 0
        and all(torch.is_tensor(v) for v in raw_checkpoint.values())
    ):
        state_dict = raw_checkpoint
        ckpt_metadata["checkpoint_format"] = "raw_state_dict"
    else:
        available_keys = list(raw_checkpoint.keys())[:20] if isinstance(raw_checkpoint, dict) else type(raw_checkpoint).__name__
        raise ValueError(
            f"Incompatible checkpoint format at {ckpt_file}. Expected a dict containing key "
            f"{state_key!r} (matching upstream train-gen.py line 370). "
            f"Found: {available_keys}. "
            f"If this is a bare state_dict, set evaluation.allow_raw_state_dict=true explicitly."
        )

    if not isinstance(state_dict, dict):
        raise ValueError(
            f"Checkpoint[{state_key!r}] must be a state_dict mapping, got {type(state_dict).__name__}."
        )

    if any(k.startswith("module.") for k in state_dict.keys()):
        raise ValueError(
            f"Checkpoint state_dict keys start with 'module.' (looks like an unwrapped DDP "
            f"checkpoint). Upstream train-gen.py saves `model.module.state_dict()` without the "
            f"'module.' prefix. Convert or unwrap the checkpoint explicitly before evaluation."
        )

    # Helpful diagnostic for the known 512 vs 1024 PATCH_LENGTH discrepancy
    wpe_key = "patch_level_decoder.base.transformer.wpe.weight"
    if wpe_key in state_dict:
        ckpt_wpe_shape = tuple(state_dict[wpe_key].shape)
        model_wpe_shape = tuple(model.patch_level_decoder.base.transformer.wpe.weight.shape)
        if ckpt_wpe_shape != model_wpe_shape:
            raise RuntimeError(
                f"Checkpoint architecture mismatch on {wpe_key}: "
                f"checkpoint has shape {ckpt_wpe_shape}, but configured model expects "
                f"{model_wpe_shape}. Note that the bGPT paper Table 2 lists PATCH_LENGTH=512 "
                f"while upstream config.py has PATCH_LENGTH=1024. Update model.patch_length "
                f"(and model.hidden_size if needed) in your config JSON to match the checkpoint."
            )

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Strict checkpoint loading failed (strict=True, no fallback allowed) for {ckpt_file}. "
            f"Verify model.patch_size, model.patch_length, model.patch_num_layers, "
            f"model.byte_num_layers, model.hidden_size, model.n_head, and model.n_inner "
            f"against the training run.\nOriginal PyTorch error:\n{exc}"
        ) from exc

    model = model.to(device)
    model.eval()

    ckpt_metadata["trainable_or_total_parameters"] = int(
        sum(p.numel() for p in model.parameters())
    )
    ckpt_metadata["device"] = str(device)
    return model, ckpt_metadata


def greedy_generate_next_patch(
    model,
    encoded_patch,
    patch_size: int = DEFAULT_PATCH_SIZE,
    special_token_id: int = DEFAULT_SPECIAL_TOKEN_ID,
    torch_module=None,
) -> Tuple[List[int], Optional[int]]:
    """
    Autoregressively generate one `patch_size`-byte patch using greedy argmax on logits.

    Reproduces the exact conditioning convention of `ByteLevelDecoder.forward()` and
    `ByteLevelDecoder.generate()` in upstream `utils.py`:
      - Position 0 embedding is replaced by `encoded_patch` (from the patch-level decoder).
      - Logit at position `j` (0..patch_size-1) predicts byte `j` of the target patch.
      - Each predicted token is fed back as the next input token inside the patch.
      - Uses `argmax(next_token_logits)` directly (no softmax sampling, no top-k/top-p).

    Returns:
      (generated_bytes, premature_byte_index)
      - If token `special_token_id` (256) is predicted at byte index `j`, stops immediately
        without appending 256 to `generated_bytes` and returns `premature_byte_index = j`.
      - Otherwise returns `patch_size` bytes in [0, 255] and `premature_byte_index = None`.
    """
    if torch_module is None:
        import torch as torch_module

    device = encoded_patch.device
    tokens = torch_module.tensor([special_token_id], dtype=torch_module.long, device=device)
    wte_weight = model.byte_level_decoder.base.transformer.wte.weight
    encoded_patch_3d = encoded_patch.reshape(1, 1, -1)
    generated_bytes: List[int] = []

    for byte_idx in range(patch_size):
        token_embeds = torch_module.nn.functional.embedding(tokens.unsqueeze(0), wte_weight)
        inputs_embeds = torch_module.cat((encoded_patch_3d, token_embeds[:, 1:, :]), dim=1)
        outputs = model.byte_level_decoder.base(inputs_embeds=inputs_embeds)
        next_token_logits = outputs.logits[0, -1, :]
        predicted_token = int(torch_module.argmax(next_token_logits).item())

        if predicted_token == special_token_id:
            return generated_bytes, byte_idx

        if predicted_token < 0 or predicted_token > 255:
            raise ValueError(
                f"Unexpected token ID {predicted_token} outside byte range [0, 255] "
                f"and special_token_id ({special_token_id})."
            )

        generated_bytes.append(predicted_token)
        tokens = torch_module.cat(
            (tokens, torch_module.tensor([predicted_token], dtype=torch_module.long, device=device)),
            dim=0,
        )

    return generated_bytes, None


def generate_future_states_autoregressively(
    model,
    conditioning_tokens: Sequence[int],
    expected_num_states: int,
    patch_size: int = DEFAULT_PATCH_SIZE,
    patch_length: int = 512,
    special_token_id: int = DEFAULT_SPECIAL_TOKEN_ID,
    device=None,
    torch_module=None,
) -> GenerationResult:
    """
    Conditionally and autoregressively generate `expected_num_states` future CPU states.

    IMPORTANT:
      - Accepts NO ground-truth future trace parameter.
      - Only completed model-generated patches are appended to the patch context.
      - Expects `conditioning_tokens` to end with the initial CPU state patch (not EOF pad).
      - The FIRST generated patch corresponds to state step 1 (immediately after initial state).
    """
    if torch_module is None:
        import torch as torch_module

    if len(conditioning_tokens) == 0 or len(conditioning_tokens) % patch_size != 0:
        raise ValueError(
            f"conditioning_tokens length ({len(conditioning_tokens)}) must be a positive "
            f"multiple of patch_size ({patch_size})."
        )
    if expected_num_states < 0:
        raise ValueError(f"expected_num_states must be >= 0, got {expected_num_states}")

    if device is None:
        device = next(model.parameters()).device

    t0 = time.perf_counter()
    patches = tokens_to_patches(conditioning_tokens, patch_size=patch_size)
    context_patches = torch_module.tensor([patches], dtype=torch_module.long, device=device)

    all_generated_bytes: List[int] = []
    premature_special_tokens: List[Dict[str, int]] = []
    stopped_prematurely = False
    context_limit_reached = False
    completed_states = 0

    model.eval()
    with torch_module.no_grad():
        for state_idx in range(expected_num_states):
            current_num_patches = int(context_patches.shape[1])
            if current_num_patches > patch_length:
                context_limit_reached = True
                break

            patch_outputs = model.patch_level_decoder(context_patches)
            encoded_last_patch = patch_outputs["last_hidden_state"][0, -1, :]

            patch_bytes, premature_byte_idx = greedy_generate_next_patch(
                model=model,
                encoded_patch=encoded_last_patch,
                patch_size=patch_size,
                special_token_id=special_token_id,
                torch_module=torch_module,
            )

            all_generated_bytes.extend(patch_bytes)

            if premature_byte_idx is not None:
                premature_special_tokens.append(
                    {"state_index": state_idx, "byte_index": premature_byte_idx}
                )
                stopped_prematurely = True
                break

            completed_states += 1

            # Append ONLY the completed model-generated patch for subsequent steps.
            if state_idx + 1 < expected_num_states:
                next_patch_tensor = torch_module.tensor(
                    [[patch_bytes]], dtype=torch_module.long, device=device
                )
                context_patches = torch_module.cat((context_patches, next_patch_tensor), dim=1)

    elapsed = time.perf_counter() - t0
    expected_bytes = expected_num_states * patch_size
    incomplete = (
        stopped_prematurely
        or context_limit_reached
        or completed_states < expected_num_states
        or len(all_generated_bytes) < expected_bytes
    )

    return GenerationResult(
        generated_bytes=all_generated_bytes,
        generated_states=completed_states,
        expected_states=expected_num_states,
        expected_bytes=expected_bytes,
        premature_special_tokens=premature_special_tokens,
        stopped_prematurely=stopped_prematurely,
        context_limit_reached=context_limit_reached,
        incomplete=incomplete,
        elapsed_seconds=elapsed,
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Conditional autoregressive CPU-state evaluation for bGPT (arXiv:2402.19155). "
            "Feeds [BOS][program memory][initial CPU state] and greedily generates subsequent "
            "CPU states without ground-truth teacher forcing."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to evaluation config JSON (copy configs/cpu_evaluation.example.json).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to trained bGPT checkpoint (.pth). Required unless --validate-only is set.",
    )
    parser.add_argument(
        "--test-dir",
        type=str,
        required=True,
        help="Directory containing held-out CPU States test files (read-only).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Writable directory for CSV, JSON, and predicted trace outputs (never inside --test-dir or /kaggle/input/).",
    )
    parser.add_argument(
        "--train-dir",
        type=str,
        default=None,
        help="Optional training directory to check for train/test program-memory hash overlap (read-only).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Execution device: auto (default), cuda, or cpu.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of sorted test files to evaluate (e.g., 1, 10, 100).",
    )
    parser.add_argument(
        "--save-reconstructed",
        action="store_true",
        help="Also save reconstructed .bin files ([program][initial state][predicted future states]).",
    )
    parser.add_argument(
        "--skip-invalid",
        action="store_true",
        help="Skip invalid test files instead of aborting (recorded in CSV and integrity report).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Run dataset integrity checks only without loading model weights or running inference.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.limit is not None and args.limit <= 0:
        raise ValueError(f"--limit must be a positive integer, got {args.limit}")

    eval_config = load_evaluation_config(args.config)
    save_reconstructed = args.save_reconstructed or eval_config.evaluation.save_reconstructed
    skip_invalid = args.skip_invalid or eval_config.evaluation.skip_invalid_files

    out_dir = ensure_safe_output_dir(
        args.output_dir,
        input_dirs=[args.test_dir] + ([args.train_dir] if args.train_dir else []),
    )

    if eval_config.evaluation.check_dataset_integrity or args.validate_only:
        validations, integrity_report = build_dataset_integrity_report(
            test_dir=args.test_dir,
            data_cfg=eval_config.data,
            strict_horizon_match=eval_config.evaluation.strict_horizon_match,
            limit=args.limit,
            train_dir=args.train_dir,
        )
        integrity_path = out_dir / "dataset_integrity_report.json"
        with integrity_path.open("w", encoding="utf-8") as f:
            json.dump(integrity_report, f, indent=2)
        print(
            f"Dataset integrity report written to {integrity_path}: "
            f"{integrity_report['valid_files']}/{integrity_report['files_checked']} valid files."
        )
    else:
        test_root = Path(args.test_dir)
        files = discover_dataset_files(args.test_dir, extension=eval_config.data.extension)
        if args.limit is not None:
            files = files[: args.limit]
        validations = [
            validate_cpu_file(
                fp,
                test_root,
                eval_config.data,
                strict_horizon_match=eval_config.evaluation.strict_horizon_match,
            )
            for fp in files
        ]
        integrity_report = None

    if args.validate_only:
        if integrity_report and integrity_report["invalid_files"] > 0:
            print(
                f"[WARNING] Found {integrity_report['invalid_files']} invalid files.",
                file=sys.stderr,
            )
            return 1
        return 0

    if not args.checkpoint:
        raise ValueError("--checkpoint is required unless --validate-only is specified.")

    invalid_validations = [v for v in validations if not v.valid]
    if invalid_validations and not skip_invalid:
        first = invalid_validations[0]
        raise ValueError(
            f"Found {len(invalid_validations)} invalid file(s) in test set. "
            f"First invalid file: {first.relpath} -> {first.errors}. "
            f"Inspect dataset_integrity_report.json or pass --skip-invalid explicitly."
        )

    device = resolve_device(args.device)
    model, ckpt_metadata = load_bgpt_checkpoint(args.checkpoint, eval_config, device)

    import torch
    import transformers
    from tqdm import tqdm

    predictions_dir = out_dir / "predictions"
    reconstructed_dir = out_dir / "reconstructed"
    if eval_config.evaluation.save_predictions:
        predictions_dir.mkdir(parents=True, exist_ok=True)
    if save_reconstructed:
        reconstructed_dir.mkdir(parents=True, exist_ok=True)

    csv_rows: List[Dict[str, Any]] = []
    sample_metrics_list: List[SampleMetrics] = []
    skipped_count = 0
    eval_start = time.perf_counter()

    data_cfg = eval_config.data
    model_cfg = eval_config.model

    for v in tqdm(validations, desc="Evaluating CPU States"):
        fp = Path(v.path)
        if not v.valid:
            skipped_count += 1
            csv_rows.append(
                {
                    "filename": fp.name,
                    "relpath": v.relpath,
                    "status": "skipped_invalid",
                    "error": "; ".join(v.errors),
                }
            )
            continue

        raw_bytes = fp.read_bytes()
        program_memory, initial_state, reference_future_bytes = parse_cpu_bin_file(
            raw_bytes,
            memory_size=data_cfg.memory_size,
            state_size=data_cfg.state_size,
        )

        # Build conditioning context strictly WITHOUT future_trace
        conditioning_tokens = build_conditioning_context(
            program_memory=program_memory,
            initial_state=initial_state,
            extension=data_cfg.extension,
            patch_size=model_cfg.patch_size,
            special_token_id=model_cfg.special_token_id,
            expected_memory_size=data_cfg.memory_size,
            expected_state_size=data_cfg.state_size,
        )

        # Derive generation horizon strictly WITHOUT future_trace
        horizon = derive_expected_horizon(
            program_memory=program_memory,
            initial_state=initial_state,
            instruction_size=data_cfg.instruction_size,
            hlt_opcode=data_cfg.hlt_opcode,
            state_size=data_cfg.state_size,
        )

        gen_result = generate_future_states_autoregressively(
            model=model,
            conditioning_tokens=conditioning_tokens,
            expected_num_states=horizon.expected_future_states,
            patch_size=model_cfg.patch_size,
            patch_length=model_cfg.patch_length,
            special_token_id=model_cfg.special_token_id,
            device=device,
            torch_module=torch,
        )

        metrics = compute_sample_metrics(
            reference_future_bytes=reference_future_bytes,
            generated_result=gen_result,
            state_size=data_cfg.state_size,
        )
        sample_metrics_list.append(metrics)

        safe_stem = _safe_artifact_stem(v.relpath)
        if eval_config.evaluation.save_predictions:
            pred_path = predictions_dir / f"{safe_stem}.pred_states.bin"
            pred_path.write_bytes(bytes(gen_result.generated_bytes))

        if save_reconstructed:
            recon_path = reconstructed_dir / f"{safe_stem}.reconstructed.bin"
            recon_path.write_bytes(program_memory + initial_state + bytes(gen_result.generated_bytes))

        csv_rows.append(
            {
                "filename": fp.name,
                "relpath": v.relpath,
                "status": "ok" if not metrics.incomplete else "incomplete",
                "expected_future_states": horizon.expected_future_states,
                "expected_future_bytes": horizon.expected_future_bytes,
                "reference_future_states": metrics.reference_future_states,
                "reference_future_bytes": metrics.reference_future_bytes,
                "generated_states": metrics.generated_states,
                "generated_bytes": metrics.generated_bytes,
                "matched_bytes": metrics.matched_bytes,
                "byte_accuracy": (
                    f"{metrics.byte_accuracy:.8f}" if metrics.byte_accuracy is not None else ""
                ),
                "exact_matched_states": metrics.exact_matched_states,
                "exact_state_accuracy": (
                    f"{metrics.exact_state_accuracy:.8f}"
                    if metrics.exact_state_accuracy is not None
                    else ""
                ),
                "full_trace_exact_match": metrics.full_trace_exact_match,
                "first_mismatch_byte": (
                    metrics.first_mismatch_byte if metrics.first_mismatch_byte is not None else ""
                ),
                "first_mismatch_state": (
                    metrics.first_mismatch_state if metrics.first_mismatch_state is not None else ""
                ),
                "first_mismatch_offset_in_state": (
                    metrics.first_mismatch_offset_in_state
                    if metrics.first_mismatch_offset_in_state is not None
                    else ""
                ),
                "premature_special_token_count": metrics.premature_special_token_count,
                "premature_special_token_positions": json.dumps(
                    metrics.premature_special_token_positions
                ),
                "stopped_prematurely": metrics.stopped_prematurely,
                "context_limit_reached": metrics.context_limit_reached,
                "incomplete": metrics.incomplete,
                "elapsed_seconds": f"{gen_result.elapsed_seconds:.4f}",
                "error": "",
            }
        )

    total_elapsed = time.perf_counter() - eval_start
    csv_path = out_dir / "cpu_evaluation_results.csv"
    write_results_csv(csv_path, csv_rows)

    agg = aggregate_metrics(sample_metrics_list)
    summary: Dict[str, Any] = {
        "experiment": "bGPT conditional autoregressive CPU-state evaluation",
        "paper_reference": "https://arxiv.org/abs/2402.19155",
        "upstream_repo": "https://github.com/sanderwood/bgpt",
        "upstream_commit": "56b98d647b97c086bf9b3c0b840f0d662545e81c",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_seconds": round(total_elapsed, 4),
        "cli_args": {
            "config": args.config,
            "checkpoint": args.checkpoint,
            "test_dir": args.test_dir,
            "train_dir": args.train_dir,
            "output_dir": str(out_dir),
            "device": args.device,
            "limit": args.limit,
            "save_reconstructed": save_reconstructed,
            "skip_invalid": skip_invalid,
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
            "total_selected_files": len(validations),
            "evaluated_files": len(sample_metrics_list),
            "skipped_invalid_files": skipped_count,
        },
        "metrics": agg,
        "dataset_integrity_summary": (
            {
                "valid_files": integrity_report["valid_files"],
                "invalid_files": integrity_report["invalid_files"],
                "horizon_mismatch_files": integrity_report["horizon_mismatch_files"],
                "duplicate_program_memory_hash_groups": integrity_report[
                    "duplicate_program_memory_hash_groups"
                ],
                "train_test_program_overlap": integrity_report["train_test_program_overlap"],
            }
            if integrity_report is not None
            else None
        ),
    }

    summary_path = out_dir / "cpu_evaluation_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    byte_acc = agg["primary_paper_metric"]["percent"]
    exact_acc = agg["diagnostic_metrics_not_paper_primary"]["exact_cpu_state_record_accuracy_percent"]
    print(f"Saved per-file CSV results: {csv_path}")
    print(f"Saved aggregate JSON summary: {summary_path}")
    if byte_acc is not None:
        print(f"Primary metric — Byte-wise accuracy: {byte_acc:.6f}%")
    if exact_acc is not None:
        print(f"Diagnostic metric — Exact 16-byte state accuracy: {exact_acc:.6f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
