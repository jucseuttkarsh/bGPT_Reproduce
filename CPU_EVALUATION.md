# CPU States Conditional Evaluation Guide (`bGPT`)

> **Important Notice:** All commands in this document are **documented examples and have NOT been executed** in the repository preparation environment. Follow `docs/FIRST_EXECUTION_CHECKLIST.md` when running them for the first time.

This guide explains how to reproduce the **CPU States conditional evaluation experiment** from:

- **Paper:** *Beyond Language Models: Byte Models are Digital World Simulators* ([arXiv:2402.19155](https://arxiv.org/abs/2402.19155), Section 4.2, Section 5.3.2, Table 6, Appendix B)
- **Official Repository:** [sanderwood/bgpt](https://github.com/sanderwood/bgpt) (pinned commit `56b98d647b97c086bf9b3c0b840f0d662545e81c`, MIT License)

---

## 1. What This Experiment Is Trying to Prove

The goal is to test whether a trained **bGPT** byte-level Transformer has learned the deterministic execution behavior of a simple virtual CPU — **not** by memorizing outputs, and **not** by randomly generating `.bin` files from scratch.

Given an **unseen CPU program** and its **initial CPU state**, bGPT must autoregressively predict every subsequent 16-byte CPU state until the program halts.

- It **is** conditional autoregressive next-byte generation.
- It is **not** unconditional generation from the `.bin` extension alone (`inference.py` `generate` mode).
- It is **not** classification (`train-cls.py`).
- It is **not** teacher-forced evaluation (ground-truth future states are never fed back to the model).

---

## 2. How the Original CPU Dataset Is Generated

The official script `cpu-simulation.py` implements `SimpleCPUSimulator`:

- **Memory:** `1,024` bytes (`1 KB`) holding up to `256` four-byte instructions `[OP, ADDR1, ADDR2, ADDR3]`. Unused bytes are zero-padded.
- **Instruction Set:** `21` opcodes (`HLT=0`, `CLR=1`, `INC=2`, …, `MOV=20`) with no jump/branch instructions.
- **Registers:** `PC` (1 byte), `ACC` (1 byte), `IR` (4 bytes), and 10 general-purpose registers `A–J` (10 bytes).
- **Random Initialization:** `PC=0`, `IR=[0,0,0,0]`, and random `ACC` and `A–J` values in `0..255`.
- **Execution Loop (`SimpleCPUSimulator.run`):**
  1. Writes the 1,024-byte program memory and initial 16-byte state (step 0).
  2. Repeatedly executes:
     - `_fetch()`: loads `memory[PC*4 : PC*4+4]` into `IR` and increments `PC = min(PC + 1, 255)`.
     - Writes the current 16-byte CPU state **before** calling `_execute()`.
     - `_execute()`: halts and breaks the loop when `op == 0` (`HLT`).

> **Known Dataset Bug (`cpu-simulation.py` lines 409–415, 473, 484):**
> Filenames are computed as `MD5(''.join(program)) + '.bin'`, which omits the initial CPU state (`ACC` and registers). Identical programs with different initial states overwrite each other, and identical short programs (especially 1-instruction `["HLT"]`) can appear in both `train/` and `test/`. Use `--train-dir` during validation to measure overlap.

---

## 3. What One `.bin` File Contains

```text
Offset (bytes)   Length (bytes)   Contents
--------------   --------------   ------------------------------------------
0    .. 1023     1,024            Program memory (256 x 4-byte instructions)
1024 .. 1039        16            Initial CPU state (step 0: PC, ACC, IR, A-J)
1040 .. end         16 * K        K subsequent CPU states (steps 1 .. K)
```

For a program whose first `HLT` opcode (`0`) is at 0-indexed instruction slot `h` (with `initial_pc = 0`), the simulator records exactly `K = h + 1` future 16-byte states (`16 * K` bytes).

---

## 4. What Is Supplied to bGPT vs. What Is Withheld

**Supplied to bGPT (66 patches = 1,056 tokens):**
1. **Patch 0 (BOS extension prefix):** `[98, 105, 110, 256, 256, ..., 256]` (UTF-8 `"bin"` padded with `<eop>` token `256` to 16 tokens, matching `read_bytes()` in `train-gen.py`).
2. **Patches 1–64:** `raw_file[0:1024]` (the complete 1,024-byte program memory).
3. **Patch 65:** `raw_file[1024:1040]` (the 16-byte initial CPU state).

**Withheld from bGPT (never enters model context):**
- `raw_file[1040:]` (all ground-truth future CPU states).
- The trailing `[256] * 16` EOF sentinel patch used after the end of a full training file.

**How the generation horizon is chosen without leakage:**
`derive_expected_horizon()` scans the 4-byte instruction slots inside `program_memory` starting from `initial_pc` (0) until the first opcode `0` (`HLT`). It never reads `raw_file[1040:]`.

---

## 5. Evaluation Pipeline Diagram

```text
                     Held-out test file (.bin)
  +-------------------+------------------+--------------------------+
  | Program (1024 B)  | Init State (16B) | Future Trace (16*K B)    |
  +---------+---------+--------+---------+------------+-------------+
            |                  |                      |
            |                  |                      | (HELD OUT — used ONLY
            v                  v                      |  for final comparison)
   [BOS ".bin" (16)] + [Program] + [Init State]       |
            = 66 patches (1,056 tokens)               |
            |                                         |
            |   Horizon K derived from HLT slot       |
            v   in Program Memory alone               |
  +-----------------------------------------+         |
  | PatchLevelDecoder (12-layer GPT-2)      |         |
  | Encodes context -> last hidden vector   |         |
  +--------------------+--------------------+         |
                       | encoded_patch                |
                       v                              |
  +-----------------------------------------+         |
  | ByteLevelDecoder (3-layer GPT-2)        |         |
  | Generates 16 bytes greedily (argmax)    |         |
  | Stop early if token 256 (<eop>) emitted |         |
  +--------------------+--------------------+         |
                       |                              |
         Append ONLY generated 16-byte patch          |
         back to context; repeat K times              |
                       |                              |
                       v                              v
         Predicted Future States  <---- compare ----> Reference Future States
                       |
                       v
        byte_accuracy = matched_bytes / total_reference_bytes
        (+ exact-state accuracy & diagnostics)
```

---

## 6. How the Two Transformer Decoders Participate

1. **`PatchLevelDecoder` (`utils.py`):** One-hot encodes each 16-byte patch over 257 tokens (`0..255` + `<eop>` token `256`), flattens each patch to length `4,112`, linearly projects it to `hidden_size` (`768`), and runs a causal GPT-2 model. Its final position hidden state `encoded_patches[0, -1]` represents what the **next** 16-byte patch should be.
2. **`ByteLevelDecoder` (`utils.py`):** Places `encoded_patch` in position `0` (replacing the `<eop>` placeholder embedding) and autoregressively predicts bytes `0, 1, …, 15` one at a time. Each predicted byte is embedded and appended inside the patch to predict the next byte.

---

## 7. How Greedy Autoregressive Prediction Works

At every byte step `j ∈ {0, …, 15}` inside every predicted state patch:

```text
predicted_token = argmax(next_token_logits)
```

- **No** random multinomial sampling, **no** temperature scaling, **no** top-k, and **no** top-p sampling are used.
- `argmax` runs directly on raw logits (avoiding softmax rounding ties).
- After byte `15` completes a 16-byte state, **only that model-predicted patch** is appended to the patch-level context before predicting the next state.
- If the model emits token `256` (`<eop>`) before completing all `K` states, generation stops (matching upstream `bGPTLMHeadModel.generate()`), the exact `(state_index, byte_index)` is logged, and all ungenerated reference bytes count as mismatches.

---

## 8. Independent Reference Trace & Metrics

The reference trace `raw_file[1040:]` comes directly from `SimpleCPUSimulator` (an independent deterministic Python CPU simulator). The simulator is **never** called to supply future bytes to bGPT.

### Primary Paper Metric (Section 5.3.2)

```text
byte_accuracy = total_matching_predicted_bytes / total_reference_state_bytes
```

This is a **micro-average** across all evaluated files, strictly **excluding** the 1,024-byte program memory and 16-byte initial CPU state.

### Additional Diagnostic Metrics (NOT the Paper's Primary Metric)

- `exact_cpu_state_record_accuracy`: fraction of 16-byte CPU state records where **all 16 bytes** match exactly. Even a 1-byte error in a state makes that entire state wrong, so this is much stricter than byte-wise accuracy.
- `full_trace_exact_match_rate`: fraction of test files where the **entire** future trace matches byte-for-byte with no early termination.
- `first_mismatch_byte` / `first_mismatch_state` / `first_mismatch_offset_in_state`: exact location of the earliest divergence for each file.
- `premature_special_token_count` & `files_stopped_prematurely_by_token_256`: how often the model emitted `<eop>` token `256` inside a CPU state patch.
- `incomplete_prediction_files` & `files_stopped_by_context_limit`: files whose generation ended before producing `K` full states.

---

## 9. Dependencies & Compatibility Notes

See `requirements-cpu-evaluation.txt`. Upstream `README.md` used Python `3.7.9`, `torch==1.13.1+cu116`, `transformers==4.18.0`, and `samplings==0.1.7`.

- **`samplings` is required at import time** even for greedy evaluation because unmodified upstream `utils.py` executes `from samplings import ...` (there is no local `samplings.py` file in the repository).
- On modern Google Colab / Kaggle environments (Python `3.10–3.12`), the legacy `transformers==4.18.0` / `numpy==1.21.6` pins may not build from source; test imports with the pre-installed PyTorch/Transformers stack if needed, and keep `samplings` installed.
- `evaluate_cpu_states_bgpt.py` handles `torch.load(..., weights_only=False)` dynamically for PyTorch `2.6+` compatibility while remaining compatible with PyTorch `1.13.1`.

---

## 10. Configuring the Checkpoint

```bash
cp configs/cpu_evaluation.example.json configs/cpu_evaluation.json
```

Edit `configs/cpu_evaluation.json` to match the **exact architecture used during training**:

- **`model.patch_length` (CRITICAL):** The paper Table 2 states `512` (8 KB), whereas upstream `config.py` line 32 has `1024` (16 KB). `load_bgpt_checkpoint()` uses `strict=True` (no silent `strict=False` fallback) and will report the exact `patch_level_decoder.base.transformer.wpe.weight` shape mismatch if these differ.
- `model.patch_size`: `16` (must match `config.py` / training).
- `model.patch_num_layers`: `12`, `model.byte_num_layers`: `3`, `model.hidden_size`: `768`, `model.n_head`: `12`, `model.n_inner`: `3072`.
- `evaluation.checkpoint_state_key`: `"model"` (matches `train-gen.py` line 370).

---

## 11. Example Execution Commands (NOT Executed)

### A. Local Computer

1. **Optional dataset validation only (no checkpoint or GPU needed):**
   ```bash
   python evaluate_cpu_states_bgpt.py --config configs/cpu_evaluation.json --test-dir cpu_states/test --output-dir outputs/validate --validate-only
   ```
   To also check train/test program overlap:
   ```bash
   python evaluate_cpu_states_bgpt.py --config configs/cpu_evaluation.json --test-dir cpu_states/test --train-dir cpu_states/train --output-dir outputs/validate --validate-only
   ```

2. **1-sample smoke test:**
   ```bash
   python evaluate_cpu_states_bgpt.py --config configs/cpu_evaluation.json --checkpoint path/to/weights-cpu.pth --test-dir cpu_states/test --output-dir outputs/smoke_1 --limit 1 --device auto --save-reconstructed
   ```

3. **10-sample check:**
   ```bash
   python evaluate_cpu_states_bgpt.py --config configs/cpu_evaluation.json --checkpoint path/to/weights-cpu.pth --test-dir cpu_states/test --output-dir outputs/eval_10 --limit 10 --device auto
   ```

4. **100-sample pilot:**
   ```bash
   python evaluate_cpu_states_bgpt.py --config configs/cpu_evaluation.json --checkpoint path/to/weights-cpu.pth --test-dir cpu_states/test --output-dir outputs/eval_100 --limit 100 --device auto
   ```

5. **Full test dataset:**
   ```bash
   python evaluate_cpu_states_bgpt.py --config configs/cpu_evaluation.json --checkpoint path/to/weights-cpu.pth --test-dir cpu_states/test --output-dir outputs/eval_full --device auto
   ```

### B. Google Colab

```bash
# In a Colab notebook cell (after uploading/cloning repo and mounting Drive/data):
!python evaluate_cpu_states_bgpt.py \
  --config configs/cpu_evaluation.json \
  --checkpoint /content/drive/MyDrive/bgpt/weights-cpu.pth \
  --test-dir /content/cpu_states/test \
  --output-dir /content/outputs/cpu_eval_100 \
  --limit 100 \
  --device auto
```

### C. Kaggle (Respecting Read-Only `/kaggle/input/` & Writable `/kaggle/working/`)

```bash
python evaluate_cpu_states_bgpt.py \
  --config configs/cpu_evaluation.json \
  --checkpoint /kaggle/input/bgpt-checkpoint/model.pth \
  --test-dir /kaggle/input/cpu-states/test \
  --output-dir /kaggle/working/cpu-evaluation \
  --limit 100 \
  --device auto
```

The evaluator explicitly refuses to write outputs inside `--test-dir`, `--train-dir`, or `/kaggle/input/`.

---

## 12. Interpreting the Output Files

Inside `--output-dir`:

1. **`cpu_evaluation_results.csv`** — one row per test file:
   - `filename`, `relpath`, `status` (`ok`, `incomplete`, or `skipped_invalid`)
   - `expected_future_states`, `reference_future_states`, `generated_states`
   - `matched_bytes`, `byte_accuracy`, `exact_matched_states`, `exact_state_accuracy`, `full_trace_exact_match`
   - `first_mismatch_byte`, `first_mismatch_state`, `first_mismatch_offset_in_state`
   - `premature_special_token_count`, `premature_special_token_positions`, `stopped_prematurely`, `context_limit_reached`, `incomplete`, `elapsed_seconds`
2. **`cpu_evaluation_summary.json`** — aggregate metrics (separating `primary_paper_metric` from `diagnostic_metrics_not_paper_primary`), environment versions, checkpoint metadata (`epoch`, `best_epoch`, `min_eval_loss`), resolved config, and dataset integrity summary.
3. **`dataset_integrity_report.json`** — counts of invalid files, missing/non-canonical `HLT`, non-zero initial `PC`, horizon mismatches, duplicate program-memory SHA-256 hashes, MD5 filename collision warning, and optional train/test overlap stats.
4. **`predictions/<stem>.pred_states.bin`** — raw predicted future CPU-state bytes (excluding memory and initial state).
5. **`reconstructed/<stem>.reconstructed.bin`** *(when `--save-reconstructed` is set)* — `[original 1024-byte program][original 16-byte initial state][predicted future states]`, readable with `python cpu-simulation.py --mode translate --states_path <file>`.

---

## 13. Common Errors & Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `Checkpoint architecture mismatch on patch_level_decoder.base.transformer.wpe.weight` | `model.patch_length` (`512` vs `1024`) does not match the checkpoint | Set `model.patch_length` in `configs/cpu_evaluation.json` to the first dimension of the checkpoint's `wpe.weight`. |
| `Failed to import upstream utils.py (No module named 'samplings')` | External pip package `samplings` missing | Install `samplings==0.1.7` (required because upstream `utils.py` imports it at module load time). |
| `Incompatible checkpoint format ... Expected key 'model'` | Bare state dict or non-standard wrapper | Verify checkpoint keys; set `evaluation.allow_raw_state_dict=true` only if it is intentionally a bare `state_dict`. |
| `keys start with 'module.'` | Unwrapped DDP checkpoint | Unwrap `module.` prefixes explicitly before evaluating. |
| `Refusing to write outputs under read-only Kaggle input path` | `--output-dir` points under `/kaggle/input/` | Point `--output-dir` to `/kaggle/working/...`. |
| `Horizon mismatch` | Program's `HLT` slot count does not match recorded trace length | Inspect `dataset_integrity_report.json` to find corrupted/truncated files. |
| Slow CPU-only evaluation | `--device cpu` runs 16 byte-level forward passes per state | Use a CUDA GPU (`--device auto` / `--device cuda`) and start with `--limit 1` or `--limit 10`. |

---

## 14. Known Differences Between Paper and Official Repository

See `docs/ORIGINAL_IMPLEMENTATION_ANALYSIS.md` for the complete source-grounded table. The most critical differences are:

1. **`PATCH_LENGTH`:** Paper Table 2 says `512`; `config.py` line 32 has `1024`.
2. **State recording timing:** Appendix B prose says "post-execution of each instruction", whereas `cpu-simulation.py` records the state **after `_fetch()` and before `_execute()`** (consistent with Appendix B's own printed example trace).
3. **Max program length:** Paper mentions `1..256`; `cpu-simulation.py` defaults to `--num_min_program 1 --num_max_program 255`.
4. **`inference.py` decoding:** Uses stochastic sampling (`top_k`, `top_p`, `temperature`) rather than deterministic `argmax`.
5. **`samplings.py`:** No local file exists; comes from PyPI package `samplings==0.1.7`.
6. **Dataset filename collision bug:** `MD5(''.join(program))` ignores initial CPU state, causing overwrites and short-program train/test overlap.
