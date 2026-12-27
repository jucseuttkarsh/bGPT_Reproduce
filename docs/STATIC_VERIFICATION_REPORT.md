# Static Verification Report

> **Strict Execution Policy Honored:** No project code, training script, inference script, dataset generator, evaluator, notebook, model weight loading, or unit test was executed. No packages were installed and no datasets or model checkpoints were downloaded.

---

## 1. Environment Constraints Encountered

During repository preparation on Windows:

- **`git` is not installed** on this machine (checked PATH and standard installation directories). Therefore, the upstream repository `https://github.com/sanderwood/bgpt` was **not** cloned via `git clone`; instead, the official GitHub archive for the exact pinned commit **`56b98d647b97c086bf9b3c0b840f0d662545e81c`** was fetched via `curl.exe` and extracted cleanly. No `.git` metadata or `cpu-state-evaluation` branch exists yet in the local folder until initialized on a machine with Git.
- **`python` is not installed** on this machine (only the Microsoft Store alias stub exists). Therefore, even syntax-only checks such as `python -m py_compile` or `ast.parse` could **not** be run here. Verification was performed strictly through direct source-level inspection and line-by-line review.

---

## 2. What Was Verified Statically

| Check | Status | Notes |
|---|---|---|
| Upstream repo identity & commit hash | Verified via GitHub API | `sanderwood/bgpt`, `main`, commit `56b98d647b97c086bf9b3c0b840f0d662545e81c` (`2024-06-06T08:57:42Z`). |
| Upstream license preserved | Verified | `LICENSE` (MIT License, Sander Wood, 2024) retained unmodified. |
| All 9 upstream files preserved verbatim | Verified | No upstream files were modified or overwritten. |
| Paper details cross-checked | Verified | Downloaded HTML of `https://arxiv.org/abs/2402.19155` and read Sections 3.1, 4.2, 5.1, Table 2, 5.3.2, Table 6, and Appendix B. |
| Exact `read_bytes()` BOS prefix alignment | Verified by source inspection | `.bin` → `[98, 105, 110] + [256]*13`, total conditioning context = `66` patches (`1,056` tokens), trailing `[256]*16` EOF sentinel excluded. |
| No-ground-truth leakage by signature | Verified by source inspection | `build_conditioning_context()`, `derive_expected_horizon()`, and `generate_future_states_autoregressively()` do not accept `future_trace` or any reference trace parameter. |
| Horizon formula matches `SimpleCPUSimulator.run()` | Verified by source trace | `SimpleCPUSimulator` writes state 0 before loop, then writes 1 state per `_fetch()` before `_execute()`, halting when `op == 0`. For `initial_pc == 0`, future state count = `hlt_slot_index + 1`. |
| Deterministic greedy decoding | Verified by source inspection | Uses `torch_module.argmax(next_token_logits)` directly on logits; zero calls to `top_k`, `top_p`, temperature, multinomial, or `samplings`. |
| Strict checkpoint loading | Verified by source inspection | Uses `model.load_state_dict(state_dict, strict=True)` with no `strict=False` fallback, validates `'model'` key, flags DDP `module.` prefix, and checks `wpe.weight` shape explicitly for `512` vs `1024`. |
| `utils.PATCH_SIZE` import-time coupling handled | Verified by source inspection | `load_bgpt_checkpoint()` warns and synchronizes `utils.PATCH_SIZE` in memory if config overrides `config.py`. |
| Output safety checks | Verified by source inspection | `ensure_safe_output_dir()` blocks writing inside `--test-dir`, `--train-dir`, or `/kaggle/input/`. |
| No hardcoded absolute user paths | Verified by inspection | Only `Path(__file__).resolve().parent` and read-only `/kaggle/input` guard check. |
| No datasets, checkpoints, logs, or secrets included | Verified by directory listing | `outputs/` contains only `.gitkeep`. |
| `configs/cpu_evaluation.example.json` validity | Verified via PowerShell `ConvertFrom-Json` check (see final review) | Syntactically valid JSON with explicit `[VERIFIED_*]` vs `[MUST_VERIFY]` notes. |

---

## 3. Manual Source Review Checklist for New Python Files

Reviewed line-by-line without executing Python:
- `evaluate_cpu_states_bgpt.py`:
  - Only stdlib imports at module top level; `torch`, `transformers`, `utils`, and `tqdm` are imported lazily inside runtime functions.
  - Indentation (4 spaces consistently), matching parentheses/brackets/braces, f-strings, dataclass definitions, and CLI argument names checked manually.
  - `torch.load` signature checked dynamically for `weights_only` parameter (PyTorch 1.13 through 2.6+ compatibility).
  - Tensor shapes traced manually: `context_patches` `(1, N, 16)` → `last_hidden_state` `(1, N, H)` → `encoded_patch_3d` `(1, 1, H)` → `token_embeds` `(1, j+1, H)` → `inputs_embeds` `(1, j+1, H)` → `logits` `(1, j+1, 257)` → `argmax` scalar int.
  - Next patch appended as `(1, 1, 16)` along `dim=1`.
  - Context-limit check prevents passing `> patch_length` patches into GPT-2 positional embeddings.
- `tests/test_cpu_evaluation.py`:
  - Uses only `unittest` + stdlib + lightweight fake tensor classes.
  - **Not executed** in this environment.

---

## 4. What Remains Unverified Until Execution

The following **cannot** be confirmed without executing code on a machine with Python, PyTorch, Transformers, `samplings`, the trained checkpoint, and the CPU States test set:

1. Python syntax compilation (`python -m py_compile evaluate_cpu_states_bgpt.py tests/test_cpu_evaluation.py`).
2. Unit test execution (`python -m unittest discover -s tests -v`).
3. Runtime import compatibility between the teammate's Python/PyTorch/`transformers`/`samplings` versions (especially legacy `transformers==4.18.0` vs newer Kaggle/Colab stacks).
4. Actual `model.patch_length` (`512` vs `1024`) and all other architecture dimensions inside the teammate's `.pth` checkpoint.
5. Exact checkpoint dictionary structure (whether `'model'` key exists, whether `weights_only=False` succeeds cleanly on the teammate's PyTorch version).
6. Dataset integrity on the actual test/train folders (file counts, HLT termination, canonical HLT bytes, horizon agreement, duplicate program hashes, and train/test program overlap).
7. Numerical correctness and runtime speed of autoregressive generation on GPU/CPU (including whether the trained checkpoint ever emits token `256` prematurely during CPU state patches).
8. Reproduction of the paper's Table 6 byte-wise accuracy (which also depends on how the checkpoint itself was trained, data scale, and exact hyperparameters).
