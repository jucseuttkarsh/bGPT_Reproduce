# Original bGPT Implementation Analysis

This document records source-verified findings from inspecting the official bGPT repository (`https://github.com/sanderwood/bgpt`) at commit **`56b98d647b97c086bf9b3c0b840f0d662545e81c`** (date: `2024-06-06T08:57:42Z`, default branch: `main`, license: MIT) alongside the research paper *Beyond Language Models: Byte Models are Digital World Simulators* ([arXiv:2402.19155](https://arxiv.org/abs/2402.19155), Section 3.1, Section 4.2, Section 5.1, Table 2, Section 5.3.2, Table 6, and Appendix B).

---

## 1. Repository Inventory

The pinned upstream commit contains **9 files** at the repository root:

| File | Role | Safe to Import? |
|---|---|---|
| `LICENSE` | MIT License (`Copyright (c) 2024 Sander Wood`) | N/A |
| `README.md` | Usage documentation, Hugging Face weights list, CPU States overview | N/A |
| `requirements.txt` | Pinned legacy Python dependencies (notably `transformers==4.18.0`, `samplings==0.1.7`, `tqdm==4.66.1`) | N/A |
| `config.py` | Global Python constants for paths, architecture, training, and inference | Yes (constants only) |
| `utils.py` | Model classes: `PatchLevelDecoder`, `ByteLevelDecoder`, `bGPTLMHeadModel`, `bGPTForClassification` | Yes, but captures `PATCH_SIZE` & `PATCH_SAMPLING_BATCH_SIZE` at import time and requires `samplings` |
| `train-gen.py` | Generative & conversion training loop, `read_bytes()`, checkpoint saving | **No** — constructs model/optimizer/DDP at module top level |
| `train-cls.py` | Classification fine-tuning loop | **No** — executes setup at module top level |
| `inference.py` | Generic `convert` and unconditional `generate` modes, `read_bytes()` | **No** — loads weights and runs inference at module top level |
| `cpu-simulation.py` | `SimpleCPUSimulator` with `generate`, `translate`, and `evaluate` modes | Yes (`if __name__ == "__main__":` guarded) |

> **Finding — `samplings.py` does not exist in the repository:**
> `utils.py` line 5 executes `from samplings import top_p_sampling, top_k_sampling, temperature_sampling`. This module is provided by the external PyPI package `samplings==0.1.7` listed in `requirements.txt` line 36, not by a local `samplings.py` file. Even though greedy evaluation (`argmax`) never calls those functions, importing `utils.py` still requires `samplings` to be installed.

---

## 2. Core Model Architecture (`utils.py`)

### 2.1 `PatchLevelDecoder(PreTrainedModel)` (`utils.py` lines 7–35)
- `self.patch_embedding = torch.nn.Linear(PATCH_SIZE * (256+1), config.n_embd)` (initialized with normal std `0.02`).
  - For `PATCH_SIZE=16`, input feature size is `16 * 257 = 4,112`.
- `self.base = GPT2Model(config)`.
- `forward(patches, masks=None)`:
  1. One-hot encodes `patches` over `num_classes = 256 + 1 = 257` and casts to `self.dtype`.
  2. Reshapes to `(batch_size, num_patches, PATCH_SIZE * 257)`.
  3. Projects with `self.patch_embedding(...)`.
  4. Calls `self.base(inputs_embeds=patches)` (or with `attention_mask=masks` when provided).
- Output `["last_hidden_state"]` has shape `(batch_size, num_patches, hidden_size)`.

### 2.2 `ByteLevelDecoder(PreTrainedModel)` (`utils.py` lines 37–92)
- `self.special_token_id = 256`.
- `self.base = GPT2LMHeadModel(config)` with `vocab_size = 257` and `n_positions = PATCH_SIZE + 1 = 17`.
- `forward(encoded_patches, target_patches)` (training):
  1. Prepends token `256` to each target patch → shape `(num_selected_patches, PATCH_SIZE + 1)`.
  2. Looks up embeddings via `self.base.transformer.wte.weight`.
  3. **Replaces position 0 embedding** with `encoded_patches.unsqueeze(1)`.
  4. Calls `self.base(inputs_embeds=inputs_embeds, labels=target_patches)`.
  5. Under Hugging Face `GPT2LMHeadModel` standard internal shift, logit at index `j` (`0..15`) predicts `target_patches[j + 1]`, i.e. byte `j` of the next patch (`encoded_patch` at index `0` predicts byte `0`).
- `generate(encoded_patch, tokens)` (single-patch step):
  1. Reshapes `encoded_patch` to `(1, 1, hidden_size)` and `tokens` to `(1, len)`.
  2. Embeds `tokens` via `wte.weight` and replaces index `0` with `encoded_patch`.
  3. Runs `self.base(inputs_embeds=tokens)` and returns `softmax(outputs.logits.squeeze(0)[-1], dim=-1)`.
  - **Note for greedy evaluation:** Taking `torch.argmax(outputs.logits[0, -1, :])` directly on logits avoids unnecessary softmax rounding and numpy conversion.

### 2.3 `bGPTLMHeadModel(PreTrainedModel)` (`utils.py` lines 94–171)
- Contains `self.patch_level_decoder`, `self.byte_level_decoder`, and `self.special_token_id = 256`.
- `forward(patches, masks)`:
  - Reshapes `patches` to `(batch, num_patches, PATCH_SIZE)`.
  - `left_shift_masks = masks * (masks.flip(1).cumsum(1).flip(1) > 1)` selects patch indices `0 .. L-2`.
  - `masks[:, 0] = 0` selects target patch indices `1 .. L-1`.
  - Thus `encoded_patches[i]` (conditioned on patches `0..i`) is trained to predict **patch `i + 1`**.
- `generate(patches, top_k=0, top_p=1, temperature=1.0)`:
  - Uses stochastic sampling functions from `samplings` (`top_k_sampling`, `top_p_sampling`, `temperature_sampling`) and converts probabilities to NumPy on CPU.
  - Stops early and returns a **short** (`< 16`-byte) patch if `token == 256`.
  - Therefore, it is NOT suitable as-is for strict deterministic greedy CPU-state evaluation with premature-token diagnostics.

### 2.4 Why `inference.py` Cannot Be Reused Directly
- `inference.py` has only two modes:
  - `convert`: reads input file with `INPUT_EXT`, appends `TARGET_EXT` BOS patch, and generates until `256` using sampling parameters.
  - `generate`: starts **only** from `bos_patch` (unconditional generation from file extension alone).
- Neither mode performs conditional autoregressive generation from `[BOS(.bin)][1024-byte program][16-byte initial state]` with deterministic `argmax` decoding and horizon-bounded state evaluation.

---

## 3. Exact Preprocessing (`read_bytes()`) and Role of Token `256`

From `train-gen.py` lines 97–128 and `inference.py` lines 35–55:

```python
ext = filename.split('.')[-1]
ext = bytearray(ext, 'utf-8')
ext = [byte for byte in ext][:PATCH_SIZE]

# read raw file bytes (values 0..255)
if len(bytes) % PATCH_SIZE != 0:
    bytes = bytes + [256] * (PATCH_SIZE - len(bytes) % PATCH_SIZE)

bos_patch = ext + [256] * (PATCH_SIZE - len(ext))
bytes = bos_patch + bytes + [256] * PATCH_SIZE
```

For a valid CPU States `.bin` file (`1024 + 16 + 16*K` bytes):
1. File extension `"bin"` → UTF-8 bytes `[98, 105, 110]`.
2. **Patch 0 (BOS prefix)**: `[98, 105, 110, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256]` (16 tokens).
3. **Patches 1–64 (program memory)**: `raw_file[0:1024]` (1,024 tokens, values `0..255`).
4. **Patch 65 (initial CPU state)**: `raw_file[1024:1040]` (16 tokens, values `0..255`).
5. **Patches 66 to 66+K−1 (future CPU states)**: `raw_file[1040 : 1040 + 16*K]` (values `0..255`).
6. **Patch 66+K (EOF sentinel patch)**: `[256] * 16`.

**Exact roles of special token `256` (`<eop>` in the paper):**
- Pads the extension string inside the BOS patch (positions `3..15` for `.bin`).
- Pads the final partial patch if a file length is not divisible by `16` (does NOT occur for valid CPU `.bin` files).
- Forms the trailing 16-token EOF sentinel patch `[256] * 16` after the entire file during training.
- Serves as the placeholder at position `0` inside `ByteLevelDecoder` before being replaced by `encoded_patch`.
- **Does NOT occur inside valid CPU program memory or CPU state bytes (`0..255`).** Therefore, emitting `256` while generating a CPU state patch before the expected `K` states is a *premature `<eop>`/EOF prediction*, not a normal CPU instruction.

**Conditioning context alignment verified:**
- Context supplied to bGPT: **Patches 0..65 = 66 patches = 1,056 tokens**.
- Trailing `[256] * 16` EOF patch is **excluded** from the conditioning context.
- `encoded_patches[0, -1]` (index 65) predicts patch 66 = **first future CPU state** (`raw_file[1040:1056]`), NOT a repeat of the initial state.

---

## 4. Model Construction & Checkpoint Schema (`train-gen.py`)

`train-gen.py` lines 42–55 constructs the model with:

```python
patch_config = GPT2Config(
    vocab_size=1,
    n_positions=PATCH_LENGTH,
    n_embd=HIDDEN_SIZE,
    n_layer=PATCH_NUM_LAYERS,
    n_head=HIDDEN_SIZE // 64,
    n_inner=HIDDEN_SIZE * 4,
)
byte_config = GPT2Config(
    vocab_size=256 + 1,
    n_positions=PATCH_SIZE + 1,
    n_embd=HIDDEN_SIZE,
    n_layer=BYTE_NUM_LAYERS,
    n_head=HIDDEN_SIZE // 64,
    n_inner=HIDDEN_SIZE * 4,
)
model = bGPTLMHeadModel(patch_config, byte_config)
```

`train-gen.py` lines 369–376 saves checkpoints as a Python `dict`:

```python
checkpoint = {
    'model': model.module.state_dict() if hasattr(model, "module") else model.state_dict(),
    'optimizer': optimizer.state_dict(),
    'lr_sched': lr_scheduler.state_dict(),
    'epoch': epoch,
    'best_epoch': best_epoch,
    'min_eval_loss': min_eval_loss,
}
torch.save(checkpoint, WEIGHTS_PATH)
```

Notice `model.module.state_dict()` strips the DDP `module.` prefix when saving.

---

## 5. CPU Simulator Execution & Horizon (`cpu-simulation.py`)

### 5.1 Instruction Set & Serialization
- 21 instructions (`HLT=0`, `CLR=1`, ..., `MOV=20`), 4 bytes each: `[OP, ADDR1, ADDR2, ADDR3]`.
- 10 general-purpose registers `A..J` (addressed as `1..10`; `0` means unused/ACC depending on instruction variant).
- State record (16 bytes): `[PC (1), ACC (1), IR[0..3] (4), RegA..RegJ (10)]`.
- Initial state before execution: `PC=0`, `ACC=random(0..255)`, `IR=[0,0,0,0]`, `RegA..RegJ=random(0..255)`.
- No jump or branch instructions exist in the ISA.

### 5.2 Exact Execution Loop (`SimpleCPUSimulator.run`, lines 225–238)
1. Writes `[memory (1024)][initial_state (16)]` (state 0).
2. Loops:
   - `_fetch()`: sets `self.IR = self.memory[PC*4 : PC*4+4]`, then `self.PC = min(self.PC + 1, len(memory)//4 - 1)`.
   - Writes `[PC, ACC, IR, registers]` (16 bytes) **BEFORE** calling `_execute()`.
   - `_execute()`: if `op == 0` (`HLT`), returns `False` and breaks.

**Exact horizon relation:**
If the first `HLT` instruction (`op == 0`) sits at 0-indexed slot `h` (with `initial_pc == 0`), the simulator writes exactly **`K = h + 1`** subsequent 16-byte states (`16 * (h + 1)` future bytes). Note that `memory` is zero-padded, so opcode `0` acts as `HLT` regardless of operand bytes (non-zero operand bytes on `HLT` are flagged as non-canonical warnings by our evaluator).

### 5.3 Dataset Filename Collision / Overlap Bug (`cpu-simulation.py` lines 409–415, 473, 484)
```python
def calculate_md5_of_list(input_list):
    list_str = ''.join(str(e) for e in input_list)
    return hashlib.md5(list_str.encode()).hexdigest()

filename = dir_path + "/train/" + calculate_md5_of_list(program) + ".bin"
filename = dir_path + "/test/" + calculate_md5_of_list(program) + ".bin"
```
- The filename hashes **only the program instructions**, ignoring initial `ACC` and registers.
- Consequences:
  1. Two runs generating the same program with different initial CPU states **overwrite each other** in `train/` or `test/`. For 1-instruction programs, the only possible program is `["HLT"]`, so all such instances collapse to a single file; short programs (e.g., 2–3 instructions) collide frequently.
  2. Identical short programs can appear in **both** `train/` and `test/` with the exact same filename, creating train/test program overlap.
- Our evaluator detects both duplicate `program_memory` SHA-256 hashes inside `test_dir` and (when `--train-dir` is supplied) exact `program_memory` SHA-256 overlap between `train_dir` and `test_dir`, recording results in `dataset_integrity_report.json`.

---

## 6. Discrepancies Between Research Paper and Released Code

| Aspect | Research Paper (arXiv:2402.19155) | Released Repository (`56b98d64...`) | Impact on Evaluation |
|---|---|---|---|
| `PATCH_LENGTH` | `512` (8 KB max) — Table 2, Section 5.1, README prose | `1024` (16 KB max) — `config.py` line 32 | **Critical:** `wpe.weight` shape differs; config must match checkpoint strictly. |
| Active default `config.py` task | CPU States / task-specific | `irishman/train`, `weights-irish.pth`, `LR=1e-5`, `BATCH_SIZE=8` | Do NOT blindly trust `config.py` defaults for a CPU checkpoint. |
| Pre-training `LR` / `BATCH_SIZE` | `1e-4` / `16` — Table 2 | `1e-5` / `8` — `config.py` | Informational (training, not inference). |
| Max program length | `1 to 256` instructions — Section 4.2 & Appendix B | `--num_min_program 1 --num_max_program 255` — `cpu-simulation.py` | Both fit comfortably inside `PATCH_LENGTH=512` (max 323 patches with BOS+EOF). |
| When each state is recorded | "status post-execution of each instruction" — Appendix B prose | Written **after `_fetch()` and before `_execute()`** — `cpu-simulation.py` lines 231–237 (confirmed by Appendix B's own printed trace!) | State `t` reflects post-execution registers of instruction `t-2` alongside fetched `IR` and incremented `PC` of instruction `t-1`. |
| Initial `IR` display | Shown as `IR: HLT` in Appendix B example | `self.IR = [0, 0, 0, 0]`, which `back_translate()` prints as `"HLT"` | Expected and faithful to simulator output. |
| `samplings.py` | Not mentioned | Imported via `from samplings import ...` from pip package `samplings==0.1.7` (no local file) | `samplings` must be installed to import `utils.py`. |
| Decoding rule in `inference.py` | "selecting the highest probability byte at each step" — Section 5.3.2 | `bGPTLMHeadModel.generate()` uses stochastic sampling helpers | Custom deterministic `argmax(next_token_logits)` loop implemented in `evaluate_cpu_states_bgpt.py`. |
| Reported metric | Byte-wise accuracy: `bGPT^4`: 27.2404%, `bGPT^5`: 99.9702%, `bGPT^6`: 99.9961% (Table 6) | `cpu-simulation.py --mode evaluate` breaks on first mismatch (not full-dataset byte acc) | `evaluate_cpu_states_bgpt.py` evaluates all files and reports exact aggregate byte-wise accuracy plus separate diagnostic metrics. |
| `<eop>` / token `256` handling in greedy eval | Not explicitly specified | `bGPTLMHeadModel.generate()` stops on token `256` | Evaluator stops on premature `256`, records exact `(state_index, byte_index)`, and counts ungenerated bytes as mismatches. |
