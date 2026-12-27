"""
Unit tests for the bGPT conditional CPU-state evaluation pipeline.

IMPORTANT:
  - These tests use only Python's standard library (`unittest`) and lightweight
    in-memory mock objects. No trained checkpoint, GPU, dataset, or external
    ML package is required.
  - These tests were written as part of repository preparation and have NOT
    been executed in the preparation environment (execution was prohibited).
    Run them locally once Python is available:

        python -m unittest discover -s tests -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import evaluate_cpu_states_bgpt as ev


# ---------------------------------------------------------------------------
# Helpers for synthetic CPU States binary files
# ---------------------------------------------------------------------------


def make_synthetic_program(instructions: List[List[int]], memory_size: int = 1024) -> bytes:
    """Pack 4-byte instructions into a zero-padded `memory_size`-byte buffer."""
    buf = bytearray(memory_size)
    offset = 0
    for inst in instructions:
        if len(inst) != 4:
            raise ValueError(f"Expected 4-byte instruction, got {inst}")
        buf[offset : offset + 4] = bytes(inst)
        offset += 4
    return bytes(buf)


def make_state(pc: int, acc: int, ir: List[int], registers: List[int]) -> bytes:
    """Serialize one 16-byte CPU state: PC(1) + ACC(1) + IR(4) + Regs A-J(10)."""
    assert len(ir) == 4
    assert len(registers) == 10
    return bytes([pc, acc] + ir + registers)


# ---------------------------------------------------------------------------
# Minimal fake tensor / model harness (no PyTorch dependency)
# ---------------------------------------------------------------------------


class _FakeTensor:
    """Tiny nested-list tensor supporting just the ops used in the generation loop."""

    def __init__(self, data, device="cpu"):
        self.data = data
        self.device = device

    @property
    def shape(self):
        dims = []
        cur = self.data
        while isinstance(cur, list):
            dims.append(len(cur))
            cur = cur[0] if cur else []
        return tuple(dims)

    def unsqueeze(self, dim):
        if dim == 0:
            return _FakeTensor([self.data], device=self.device)
        raise NotImplementedError(f"unsqueeze dim={dim}")

    def reshape(self, *shape):
        if shape == (1, 1, -1):
            return _FakeTensor([[list(self.data)]], device=self.device)
        raise NotImplementedError(f"reshape shape={shape}")

    def __getitem__(self, key):
        if isinstance(key, tuple):
            # Support [0, -1, :] and [:, 1:, :]
            if key == (0, -1, slice(None)):
                return _FakeTensor(self.data[0][-1], device=self.device)
            if key == (slice(None), slice(1, None), slice(None)):
                return _FakeTensor([row[1:] for row in self.data], device=self.device)
        raise NotImplementedError(f"__getitem__ key={key}")

    def item(self):
        return self.data


class _FakeNoGrad:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


class _FakeNNFunctional:
    @staticmethod
    def embedding(indices_tensor, weight):
        # Return one vector per token ID: [token_id] as a 1-element list
        return _FakeTensor(
            [[[float(tok)] for tok in row] for row in indices_tensor.data],
            device=indices_tensor.device,
        )


class _FakeNN:
    functional = _FakeNNFunctional()


class _FakeTorch:
    long = "long"
    nn = _FakeNN()

    @staticmethod
    def tensor(data, dtype=None, device="cpu"):
        return _FakeTensor(data, device=device)

    @staticmethod
    def cat(tensors, dim=0):
        if dim == 0:
            out = []
            for t in tensors:
                out.extend(t.data)
            return _FakeTensor(out, device=tensors[0].device)
        if dim == 1:
            batch = len(tensors[0].data)
            out = []
            for b in range(batch):
                row = []
                for t in tensors:
                    row.extend(t.data[b])
                out.append(row)
            return _FakeTensor(out, device=tensors[0].device)
        raise NotImplementedError(f"cat dim={dim}")

    @staticmethod
    def argmax(logits_tensor):
        vals = logits_tensor.data
        best_idx = max(range(len(vals)), key=lambda i: vals[i])
        return _FakeTensor(best_idx, device=logits_tensor.device)

    @staticmethod
    def no_grad():
        return _FakeNoGrad()


class _FakeOutputs:
    def __init__(self, logits):
        self.logits = logits


class _FakeTransformer:
    def __init__(self):
        self.wte = type("_WTE", (), {"weight": None})()


class _FakeByteLM:
    def __init__(self, script_patches: List[List[int]], vocab_size: int = 257):
        self.transformer = _FakeTransformer()
        self._script_patches = script_patches
        self._vocab_size = vocab_size
        self._patch_calls = 0

    def __call__(self, inputs_embeds):
        # inputs_embeds.data[0][0] carries encoded patch vector [patch_step_id]
        patch_step_idx = int(inputs_embeds.data[0][0][0])
        byte_pos = len(inputs_embeds.data[0]) - 1
        target_token = self._script_patches[patch_step_idx][byte_pos]

        # Build logits peaking uniquely at target_token
        logits_row = [-1.0] * self._vocab_size
        logits_row[target_token] = 10.0
        # Return shape (1, seq_len, vocab_size); only [-1] is read
        return _FakeOutputs(_FakeTensor([[logits_row]], device="cpu"))


class _FakeByteDecoder:
    def __init__(self, script_patches: List[List[int]]):
        self.base = _FakeByteLM(script_patches)


class _FakePatchDecoder:
    def __init__(self):
        self.seen_contexts: List[List[List[int]]] = []

    def __call__(self, context_patches):
        # Record a deep copy of every patch context passed into the patch decoder
        snapshot = [[list(p) for p in seq] for seq in context_patches.data][0]
        self.seen_contexts.append(snapshot)
        step_idx = len(self.seen_contexts) - 1
        # Encode the final patch position with [float(step_idx)] so FakeByteLM knows which patch to emit
        last_hidden = [[[float(step_idx)] for _ in range(len(snapshot))]]
        return {"last_hidden_state": _FakeTensor(last_hidden, device="cpu")}


class _FakeBGPTModel:
    def __init__(self, script_patches: List[List[int]]):
        self.patch_level_decoder = _FakePatchDecoder()
        self.byte_level_decoder = _FakeByteDecoder(script_patches)
        self.is_eval = False

    def eval(self):
        self.is_eval = True
        return self


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


class TestBinaryParsingAndAlignment(unittest.TestCase):
    def test_parse_valid_file_segments(self):
        program = make_synthetic_program([[11, 42, 0, 0], [0, 0, 0, 0]])
        init_state = make_state(0, 7, [0, 0, 0, 0], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        future_1 = make_state(1, 7, [11, 42, 0, 0], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        future_2 = make_state(2, 42, [0, 0, 0, 0], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        raw = program + init_state + future_1 + future_2

        parsed_prog, parsed_init, parsed_future = ev.parse_cpu_bin_file(raw)
        self.assertEqual(len(parsed_prog), 1024)
        self.assertEqual(len(parsed_init), 16)
        self.assertEqual(len(parsed_future), 32)
        self.assertEqual(parsed_prog, program)
        self.assertEqual(parsed_init, init_state)
        self.assertEqual(parsed_future, future_1 + future_2)

    def test_parse_rejects_short_file(self):
        with self.assertRaises(ValueError):
            ev.parse_cpu_bin_file(b"\x00" * 1039)

    def test_parse_rejects_unaligned_future_trace(self):
        raw = b"\x00" * (1024 + 16 + 15)
        with self.assertRaises(ValueError):
            ev.parse_cpu_bin_file(raw)

    def test_bos_patch_for_bin_extension(self):
        bos = ev.build_bos_patch(extension="bin", patch_size=16, special_token_id=256)
        expected = [ord("b"), ord("i"), ord("n")] + [256] * 13
        self.assertEqual(bos, expected)
        self.assertEqual(len(bos), 16)

    def test_bos_patch_strips_leading_dot(self):
        bos = ev.build_bos_patch(extension=".bin", patch_size=16, special_token_id=256)
        self.assertEqual(bos[:3], [98, 105, 110])

    def test_conditioning_context_is_66_patches_1056_tokens(self):
        program = bytes([i % 256 for i in range(1024)])
        init_state = bytes([100 + i for i in range(16)])
        ctx = ev.build_conditioning_context(program, init_state, extension="bin", patch_size=16)

        self.assertEqual(len(ctx), 1056)
        patches = ev.tokens_to_patches(ctx, patch_size=16)
        self.assertEqual(len(patches), 66)
        self.assertEqual(patches[0], [98, 105, 110] + [256] * 13)
        self.assertEqual(ctx[16:1040], list(program))
        self.assertEqual(patches[65], list(init_state))
        # Ensure NO trailing EOF [256]*16 sentinel patch is appended
        self.assertNotEqual(patches[-1], [256] * 16)

    def test_conditioning_context_rejects_bad_lengths(self):
        with self.assertRaises(ValueError):
            ev.build_conditioning_context(b"\x00" * 512, b"\x00" * 16)
        with self.assertRaises(ValueError):
            ev.build_conditioning_context(b"\x00" * 1024, b"\x00" * 12)


class TestHorizonDerivation(unittest.TestCase):
    def test_single_hlt_instruction(self):
        program = make_synthetic_program([[0, 0, 0, 0]])
        init_state = make_state(0, 0, [0, 0, 0, 0], [0] * 10)
        horizon = ev.derive_expected_horizon(program, init_state)
        self.assertEqual(horizon.hlt_slot_index, 0)
        self.assertEqual(horizon.num_executed_instructions, 1)
        self.assertEqual(horizon.expected_future_states, 1)
        self.assertEqual(horizon.expected_future_bytes, 16)
        self.assertTrue(horizon.is_canonical_hlt)

    def test_multi_instruction_program(self):
        # 3 non-HLT instructions + 1 HLT at slot 3 => 4 future states (64 bytes)
        program = make_synthetic_program(
            [
                [11, 5, 0, 0],   # LOADI 5
                [2, 0, 0, 0],    # INC
                [10, 1, 0, 0],   # POP A
                [0, 0, 0, 0],    # HLT
            ]
        )
        init_state = make_state(0, 0, [0, 0, 0, 0], [0] * 10)
        horizon = ev.derive_expected_horizon(program, init_state)
        self.assertEqual(horizon.hlt_slot_index, 3)
        self.assertEqual(horizon.expected_future_states, 4)
        self.assertEqual(horizon.expected_future_bytes, 64)

    def test_non_canonical_hlt_flagged(self):
        program = make_synthetic_program([[11, 1, 0, 0], [0, 9, 0, 0]])
        init_state = make_state(0, 0, [0, 0, 0, 0], [0] * 10)
        horizon = ev.derive_expected_horizon(program, init_state)
        self.assertEqual(horizon.expected_future_states, 2)
        self.assertFalse(horizon.is_canonical_hlt)

    def test_missing_hlt_raises(self):
        # Fill all 256 instruction slots with non-zero opcode (INC = 2)
        program = make_synthetic_program([[2, 0, 0, 0]] * 256)
        init_state = make_state(0, 0, [0, 0, 0, 0], [0] * 10)
        with self.assertRaises(ValueError):
            ev.derive_expected_horizon(program, init_state)

    def test_max_256_instructions_ending_with_hlt(self):
        program = make_synthetic_program([[2, 0, 0, 0]] * 255 + [[0, 0, 0, 0]])
        init_state = make_state(0, 0, [0, 0, 0, 0], [0] * 10)
        horizon = ev.derive_expected_horizon(program, init_state)
        self.assertEqual(horizon.hlt_slot_index, 255)
        self.assertEqual(horizon.expected_future_states, 256)
        self.assertEqual(horizon.expected_future_bytes, 4096)


class TestNoGroundTruthLeakageAndAutoregressiveContext(unittest.TestCase):
    def test_mutating_future_trace_cannot_change_context_or_horizon(self):
        program = make_synthetic_program([[11, 9, 0, 0], [0, 0, 0, 0]])
        init_state = make_state(0, 1, [0, 0, 0, 0], [2] * 10)
        file_a = program + init_state + (b"\xAA" * 32)
        file_b = program + init_state + (b"\x55" * 32)

        pa, ia, _ = ev.parse_cpu_bin_file(file_a)
        pb, ib, _ = ev.parse_cpu_bin_file(file_b)

        ctx_a = ev.build_conditioning_context(pa, ia)
        ctx_b = ev.build_conditioning_context(pb, ib)
        hor_a = ev.derive_expected_horizon(pa, ia)
        hor_b = ev.derive_expected_horizon(pb, ib)

        self.assertEqual(ctx_a, ctx_b)
        self.assertEqual(hor_a, hor_b)

    def test_autoregressive_loop_appends_only_generated_patches(self):
        program = make_synthetic_program([[11, 7, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0]])
        init_state = make_state(0, 0, [0, 0, 0, 0], [0] * 10)
        ctx = ev.build_conditioning_context(program, init_state)

        pred_state_1 = list(make_state(1, 0, [11, 7, 0, 0], [0] * 10))
        pred_state_2 = list(make_state(2, 7, [2, 0, 0, 0], [0] * 10))
        pred_state_3 = list(make_state(3, 8, [0, 0, 0, 0], [0] * 10))
        fake_model = _FakeBGPTModel([pred_state_1, pred_state_2, pred_state_3])

        result = ev.generate_future_states_autoregressively(
            model=fake_model,
            conditioning_tokens=ctx,
            expected_num_states=3,
            patch_size=16,
            patch_length=512,
            special_token_id=256,
            device="cpu",
            torch_module=_FakeTorch,
        )

        self.assertTrue(fake_model.is_eval)
        self.assertEqual(result.generated_states, 3)
        self.assertFalse(result.incomplete)
        self.assertFalse(result.stopped_prematurely)
        self.assertEqual(result.generated_bytes, pred_state_1 + pred_state_2 + pred_state_3)

        # Verify patch context grew strictly by previously generated patches
        seen = fake_model.patch_level_decoder.seen_contexts
        self.assertEqual(len(seen), 3)
        self.assertEqual(len(seen[0]), 66)
        self.assertEqual(len(seen[1]), 67)
        self.assertEqual(seen[1][-1], pred_state_1)
        self.assertEqual(len(seen[2]), 68)
        self.assertEqual(seen[2][-2], pred_state_1)
        self.assertEqual(seen[2][-1], pred_state_2)

    def test_premature_special_token_256_stops_and_records_position(self):
        program = make_synthetic_program([[11, 7, 0, 0], [0, 0, 0, 0]])
        init_state = make_state(0, 0, [0, 0, 0, 0], [0] * 10)
        ctx = ev.build_conditioning_context(program, init_state)

        # Emit 5 bytes then special token 256 at byte_index 5 in state_index 0
        early_stop_patch = [1, 2, 3, 4, 5, 256] + [0] * 10
        fake_model = _FakeBGPTModel([early_stop_patch, [9] * 16])

        result = ev.generate_future_states_autoregressively(
            model=fake_model,
            conditioning_tokens=ctx,
            expected_num_states=2,
            patch_size=16,
            patch_length=512,
            special_token_id=256,
            device="cpu",
            torch_module=_FakeTorch,
        )

        self.assertTrue(result.stopped_prematurely)
        self.assertTrue(result.incomplete)
        self.assertEqual(result.generated_states, 0)
        self.assertEqual(result.generated_bytes, [1, 2, 3, 4, 5])
        self.assertEqual(
            result.premature_special_tokens,
            [{"state_index": 0, "byte_index": 5}],
        )

    def test_context_limit_stops_cleanly(self):
        program = make_synthetic_program([[11, 7, 0, 0], [2, 0, 0, 0], [0, 0, 0, 0]])
        init_state = make_state(0, 0, [0, 0, 0, 0], [0] * 10)
        ctx = ev.build_conditioning_context(program, init_state)  # 66 patches

        fake_model = _FakeBGPTModel([[1] * 16, [2] * 16, [3] * 16])
        result = ev.generate_future_states_autoregressively(
            model=fake_model,
            conditioning_tokens=ctx,
            expected_num_states=3,
            patch_size=16,
            patch_length=67,  # allows 66-patch and 67-patch inputs, blocks 68-patch input
            special_token_id=256,
            device="cpu",
            torch_module=_FakeTorch,
        )

        self.assertTrue(result.context_limit_reached)
        self.assertTrue(result.incomplete)
        self.assertEqual(result.generated_states, 2)
        self.assertEqual(len(result.generated_bytes), 32)


class TestMetrics(unittest.TestCase):
    def test_byte_accuracy_vs_exact_state_accuracy(self):
        ref_state_1 = bytes([1] * 16)
        ref_state_2 = bytes([2] * 16)
        ref = ref_state_1 + ref_state_2

        # State 1 exact match (16/16), State 2 has 1 wrong byte (15/16)
        pred_state_2 = [2] * 15 + [9]
        gen = ev.GenerationResult(
            generated_bytes=list(ref_state_1) + pred_state_2,
            generated_states=2,
            expected_states=2,
            expected_bytes=32,
            premature_special_tokens=[],
            stopped_prematurely=False,
            context_limit_reached=False,
            incomplete=False,
            elapsed_seconds=0.1,
        )

        m = ev.compute_sample_metrics(ref, gen, state_size=16)
        self.assertEqual(m.matched_bytes, 31)
        self.assertEqual(m.reference_future_bytes, 32)
        self.assertAlmostEqual(m.byte_accuracy, 31 / 32)
        self.assertEqual(m.exact_matched_states, 1)
        self.assertAlmostEqual(m.exact_state_accuracy, 0.5)
        self.assertFalse(m.full_trace_exact_match)
        self.assertEqual(m.first_mismatch_byte, 31)
        self.assertEqual(m.first_mismatch_state, 1)
        self.assertEqual(m.first_mismatch_offset_in_state, 15)

    def test_premature_truncation_penalizes_byte_accuracy(self):
        ref = bytes([5] * 32)
        gen = ev.GenerationResult(
            generated_bytes=[5] * 10,
            generated_states=0,
            expected_states=2,
            expected_bytes=32,
            premature_special_tokens=[{"state_index": 0, "byte_index": 10}],
            stopped_prematurely=True,
            context_limit_reached=False,
            incomplete=True,
            elapsed_seconds=0.05,
        )
        m = ev.compute_sample_metrics(ref, gen, state_size=16)
        self.assertEqual(m.matched_bytes, 10)
        self.assertAlmostEqual(m.byte_accuracy, 10 / 32)
        self.assertEqual(m.exact_matched_states, 0)
        self.assertEqual(m.first_mismatch_byte, 10)
        self.assertEqual(m.premature_special_token_count, 1)
        self.assertTrue(m.incomplete)

    def test_aggregate_metrics_uses_micro_byte_average(self):
        # Sample 1: 16/16 bytes; Sample 2: 0/48 bytes => micro byte acc = 16/64 = 0.25
        m1 = ev.compute_sample_metrics(
            bytes([1] * 16),
            ev.GenerationResult([1] * 16, 1, 1, 16, [], False, False, False, 0.1),
        )
        m2 = ev.compute_sample_metrics(
            bytes([2] * 48),
            ev.GenerationResult([9] * 48, 3, 3, 48, [], False, False, False, 0.1),
        )
        agg = ev.aggregate_metrics([m1, m2])
        self.assertAlmostEqual(agg["primary_paper_metric"]["value"], 16 / 64)
        self.assertEqual(agg["primary_paper_metric"]["total_matching_predicted_bytes"], 16)
        self.assertEqual(agg["primary_paper_metric"]["total_reference_state_bytes"], 64)
        self.assertAlmostEqual(
            agg["diagnostic_metrics_not_paper_primary"]["exact_cpu_state_record_accuracy"],
            1 / 4,
        )


class TestDatasetIntegrityAndConfig(unittest.TestCase):
    def test_dataset_integrity_detects_train_test_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_dir = root / "train"
            test_dir = root / "test"
            train_dir.mkdir()
            test_dir.mkdir()

            shared_prog = make_synthetic_program([[0, 0, 0, 0]])
            unique_prog = make_synthetic_program([[11, 3, 0, 0], [0, 0, 0, 0]])

            (train_dir / "a.bin").write_bytes(shared_prog + make_state(0, 1, [0] * 4, [0] * 10) + make_state(1, 1, [0] * 4, [0] * 10))
            (test_dir / "a.bin").write_bytes(shared_prog + make_state(0, 2, [0] * 4, [0] * 10) + make_state(1, 2, [0] * 4, [0] * 10))
            (test_dir / "b.bin").write_bytes(unique_prog + make_state(0, 0, [0] * 4, [0] * 10) + make_state(1, 0, [11, 3, 0, 0], [0] * 10) + make_state(2, 3, [0] * 4, [0] * 10))

            _, report = ev.build_dataset_integrity_report(
                test_dir=str(test_dir),
                data_cfg=ev.DataConfig(),
                train_dir=str(train_dir),
            )
            self.assertEqual(report["valid_files"], 2)
            self.assertEqual(report["invalid_files"], 0)
            self.assertEqual(report["train_test_program_overlap"]["overlapping_unique_program_hashes"], 1)
            self.assertEqual(report["train_test_program_overlap"]["overlapping_test_file_count"], 1)

    def test_config_rejects_non_greedy_decoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "bad.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "model": {
                            "patch_size": 16,
                            "patch_length": 512,
                            "patch_num_layers": 12,
                            "byte_num_layers": 3,
                            "hidden_size": 768,
                        },
                        "evaluation": {"decoding": "top_p"},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                ev.load_evaluation_config(str(cfg_path))

    def test_safe_output_dir_blocks_writing_into_test_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            test_dir = Path(tmp) / "test"
            test_dir.mkdir()
            with self.assertRaises(ValueError):
                ev.ensure_safe_output_dir(str(test_dir / "nested"), input_dirs=[str(test_dir)])


if __name__ == "__main__":
    unittest.main()
