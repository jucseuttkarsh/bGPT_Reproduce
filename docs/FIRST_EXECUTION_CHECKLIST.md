# First Execution Checklist

Use this checklist before and during the first execution of the bGPT conditional CPU-state evaluation pipeline on a local machine, Google Colab, or Kaggle.

---

## 1. Required Files & Inputs (Must Be Supplied Externally)

- [ ] **Trained CPU States bGPT checkpoint** (`.pth`), e.g. `weights-cpu.pth` (official weights are listed in `README.md` at Hugging Face `sander-wood/bgpt`).
- [ ] **Exact model architecture configuration** used when training that checkpoint:
  - Especially `model.patch_length`: **`512`** (paper Table 2) vs **`1024`** (upstream `config.py`).
  - Confirm `patch_size`, `patch_num_layers`, `byte_num_layers`, `hidden_size`, `n_head`, `n_inner`.
- [ ] **Held-out CPU States test directory** containing `.bin` files (`cpu_states/test/`).
- [ ] *(Optional, recommended once)* **CPU States training directory** (`cpu_states/train/`) if checking train/test program overlap via `--train-dir`.
- [ ] **Writable output directory** (never inside the dataset directory, and never under `/kaggle/input/`).

---

## 2. Environment & Dependency Setup

- [ ] Python environment available (upstream README used Python `3.7.9`; modern Kaggle/Colab uses Python `3.10–3.12` — note legacy pin warnings in `requirements-cpu-evaluation.txt`).
- [ ] PyTorch installed (matching your CUDA GPU or CPU).
- [ ] `transformers`, `samplings` (`samplings==0.1.7` is required by upstream `utils.py` import!), and `tqdm` installed.
- [ ] Verify CUDA availability if using GPU (`--device auto` or `--device cuda`).

---

## 3. Pre-Flight Syntax & Unit Tests (First Time Only)

- [ ] Compile-check Python files without running the experiment:
  ```bash
  python -m py_compile evaluate_cpu_states_bgpt.py tests/test_cpu_evaluation.py
  ```
- [ ] Run the lightweight mocked unit test suite (no checkpoint or GPU needed):
  ```bash
  python -m unittest discover -s tests -v
  ```
- [ ] Confirm all tests pass before running against real checkpoints.

---

## 4. Configuration Setup

- [ ] Copy the template config (do not commit personal paths or local overrides):
  ```bash
  cp configs/cpu_evaluation.example.json configs/cpu_evaluation.json
  ```
- [ ] Open `configs/cpu_evaluation.json` and confirm every field in `model`, `data`, and `evaluation` (especially `model.patch_length`: `512` vs `1024`).
- [ ] Confirm `evaluation.decoding` is `"greedy"`.
- [ ] Confirm `evaluation.allow_raw_state_dict` is `false` unless you intentionally supply a bare state dict.

---

## 5. Dataset Integrity Validation (No Model Needed)

- [ ] Run validation-only check on the test set (optionally include `--train-dir` for overlap detection):
  ```bash
  python evaluate_cpu_states_bgpt.py \
    --config configs/cpu_evaluation.json \
    --test-dir <PATH_TO_TEST_DIR> \
    --output-dir <WRITABLE_OUTPUT_DIR>/validate \
    --validate-only
  ```
- [ ] Inspect `<WRITABLE_OUTPUT_DIR>/validate/dataset_integrity_report.json`:
  - Check `invalid_files`, `missing_hlt_files`, `horizon_mismatch_files`, `non_canonical_hlt_files`, `nonzero_initial_pc_files`, `duplicate_program_memory_hash_groups`, and `train_test_program_overlap` (if run).

---

## 6. Staged Evaluation Runs

### Step A — 1-Sample Smoke Test
- [ ] Confirm strict checkpoint loading, device placement, output creation, and zero crashes:
  ```bash
  python evaluate_cpu_states_bgpt.py \
    --config configs/cpu_evaluation.json \
    --checkpoint <PATH_TO_CHECKPOINT> \
    --test-dir <PATH_TO_TEST_DIR> \
    --output-dir <WRITABLE_OUTPUT_DIR>/smoke_1 \
    --limit 1 \
    --device auto \
    --save-reconstructed
  ```
- [ ] Verify the 1-sample `cpu_evaluation_results.csv`, `cpu_evaluation_summary.json`, and `predictions/*.pred_states.bin`.
- [ ] Optionally inspect the reconstructed `.bin` file with upstream `cpu-simulation.py --mode translate --states_path <reconstructed.bin>`.

### Step B — 10-Sample Sanity Check
- [ ] Run with `--limit 10` into a new output directory (`.../run_10`).
- [ ] Check byte-wise accuracy, exact 16-byte state accuracy, premature token `256` count, and per-file runtime.

### Step C — 100-Sample Pilot Evaluation
- [ ] Run with `--limit 100` into a new output directory (`.../run_100`).
- [ ] Estimate total wall-clock time for the full test set based on `total_elapsed_seconds`.

### Step D — Full Test Evaluation
- [ ] Omit `--limit` to evaluate the full test set into `.../full_eval`.
- [ ] Archive `cpu_evaluation_summary.json`, `cpu_evaluation_results.csv`, and `dataset_integrity_report.json` together with the exact config used.

---

## 7. Quick Git Initialization Note

If the folder was transferred without `.git` metadata (because Git was unavailable in the preparation environment), initialize a clean repo before pushing:

```bash
git clone https://github.com/sanderwood/bgpt.git bgpt-official
cd bgpt-official
git checkout 56b98d647b97c086bf9b3c0b840f0d662545e81c
git checkout -b cpu-state-evaluation
# Copy the added files from this handoff folder into bgpt-official, then review git status & git diff.
```
