"""
Unit tests for `evaluate_cpu_bpb_bgpt.py` and `analyze_cpu_evaluation.py`.

Uses only Python's standard library (`unittest`). No PyTorch, GPU, checkpoint,
or real dataset required.

IMPORTANT: These tests were written during repository preparation and have NOT
been executed here. Run locally via:

    python -m unittest discover -s tests -v
"""

import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import analyze_cpu_evaluation as an
import evaluate_cpu_bpb_bgpt as bpb_ev
import evaluate_cpu_states_bgpt as ev


class TestBPBSequenceAndSlices(unittest.TestCase):
    def test_build_full_training_sequence_matches_read_bytes(self):
        # 1024 memory + 16 init + 2*16 future = 1072 raw bytes (67 patches)
        raw = bytes([i % 256 for i in range(1024 + 16 + 32)])
        tokens, masks = bpb_ev.build_full_training_sequence(
            raw_bytes=raw,
            extension="bin",
            patch_size=16,
            special_token_id=256,
            patch_length=512,
        )
        # bos(1) + raw(67) + eof(1) = 69 patches (1104 tokens)
        self.assertEqual(len(masks), 69)
        self.assertEqual(masks, [1] * 69)
        self.assertEqual(len(tokens), 69 * 16)
        self.assertEqual(tokens[:16], [98, 105, 110] + [256] * 13)
        self.assertEqual(tokens[16:16 + len(raw)], list(raw))
        self.assertEqual(tokens[-16:], [256] * 16)

    def test_build_full_training_sequence_rejects_overflow(self):
        raw = b"\x00" * (1024 + 16 + 16)  # 66 raw + bos + eof = 68 patches
        with self.assertRaises(ValueError):
            bpb_ev.build_full_training_sequence(raw_bytes=raw, patch_length=67)

    def test_segment_slices_exact_alignment(self):
        slices = bpb_ev.compute_target_segment_slices(
            memory_size=1024, state_size=16, patch_size=16, num_future_states=5
        )
        self.assertEqual(slices["program"], (0, 64))
        self.assertEqual(slices["initial_state"], (64, 65))
        self.assertEqual(slices["program_init"], (0, 65))
        self.assertEqual(slices["future_states"], (65, 70))
        self.assertEqual(slices["file_no_eof"], (0, 70))
        self.assertEqual(slices["eof_sentinel"], (70, 71))
        self.assertEqual(slices["full_with_eof"], (0, 71))

    def test_segment_totals_bpb_math(self):
        seg = bpb_ev.SegmentTotals()
        # 16 tokens with loss = ln(2) nats/token => BPB = 1.0 exactly
        seg.add(nll_nats=16.0 * math.log(2.0), correct_tokens=12, token_count=16)
        self.assertAlmostEqual(seg.mean_loss_nats, math.log(2.0))
        self.assertAlmostEqual(seg.bpb, 1.0)
        self.assertAlmostEqual(seg.accuracy, 12 / 16)


class TestStatisticalAnalysis(unittest.TestCase):
    def test_wilson_ci_bounds(self):
        ci = an.wilson_ci(99, 100)
        self.assertAlmostEqual(ci["point"], 0.99)
        self.assertGreater(ci["low"], 0.94)
        self.assertLess(ci["high"], 1.0)

        ci_perfect = an.wilson_ci(100, 100)
        self.assertEqual(ci_perfect["point"], 1.0)
        self.assertEqual(ci_perfect["high"], 1.0)
        self.assertLess(ci_perfect["low"], 1.0)

    def test_cluster_bootstrap_is_deterministic(self):
        pairs = [(16, 16), (15, 16), (32, 32), (30, 32), (16, 16)]
        c1 = an.cluster_bootstrap_ratio_ci(pairs, n_resamples=300, seed=123)
        c2 = an.cluster_bootstrap_ratio_ci(pairs, n_resamples=300, seed=123)
        self.assertEqual(c1, c2)
        self.assertLessEqual(c1["low"], c1["point"])
        self.assertLessEqual(c1["point"], c1["high"])

    def test_analyze_csv_rows_and_markdown_render(self):
        rows = [
            {
                "filename": "f1.bin",
                "relpath": "f1.bin",
                "status": "ok",
                "reference_future_states": "10",
                "reference_future_bytes": "160",
                "matched_bytes": "160",
                "exact_matched_states": "10",
                "full_trace_exact_match": "True",
                "first_mismatch_byte": "",
                "first_mismatch_state": "",
                "first_mismatch_offset_in_state": "",
                "premature_special_token_count": "0",
                "stopped_prematurely": "False",
                "context_limit_reached": "False",
                "incomplete": "False",
                "elapsed_seconds": "1.2",
            },
            {
                "filename": "f2.bin",
                "relpath": "f2.bin",
                "status": "incomplete",
                "reference_future_states": "20",
                "reference_future_bytes": "320",
                "matched_bytes": "300",
                "exact_matched_states": "18",
                "full_trace_exact_match": "False",
                "first_mismatch_byte": "289",
                "first_mismatch_state": "18",
                "first_mismatch_offset_in_state": "1",
                "premature_special_token_count": "1",
                "stopped_prematurely": "True",
                "context_limit_reached": "False",
                "incomplete": "True",
                "elapsed_seconds": "2.4",
            },
        ]
        analysis = an.analyze_csv_rows(rows, bootstrap_resamples=200, bootstrap_seed=7)
        self.assertEqual(analysis["counts"]["evaluated_files"], 2)
        self.assertEqual(analysis["counts"]["total_matched_bytes"], 460)
        self.assertEqual(analysis["counts"]["total_reference_bytes"], 480)
        self.assertAlmostEqual(analysis["metrics"]["micro_byte_accuracy"], 460 / 480)
        self.assertEqual(analysis["first_mismatch_analysis"]["by_field_group"], {"ACC": 1})
        self.assertEqual(analysis["first_mismatch_analysis"]["by_exact_byte_offset"], {"ACC": 1})

        report = {
            "timestamp_utc": "2026-12-28T00:00:00Z",
            "inputs": {"results_csv": "dummy.csv"},
            "evaluation_analysis": analysis,
            "bpb_summary": None,
            "deep_prediction_analysis": None,
        }
        md = an.render_markdown_report(report)
        self.assertIn("99.9702%", md)
        self.assertIn("99.9961%", md)
        self.assertIn("Table 3", md)

    def test_deep_prediction_field_and_opcode_breakdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            test_dir = root / "test"
            pred_dir = root / "preds"
            test_dir.mkdir()
            pred_dir.mkdir()

            program = bytearray(1024)
            program[0:4] = bytes([11, 42, 0, 0])  # LOADI 42
            program[4:8] = bytes([0, 0, 0, 0])    # HLT
            init = bytes([0, 0, 0, 0, 0, 0] + [0] * 10)
            s1 = bytes([1, 0, 11, 42, 0, 0] + [0] * 10)  # FETCH_INIT_ONLY
            s2 = bytes([2, 42, 0, 0, 0, 0] + [0] * 10)   # result of LOADI

            (test_dir / "sample.bin").write_bytes(bytes(program) + init + s1 + s2)
            # Corrupt only ACC (offset 1) in state s2
            pred_s2 = bytearray(s2)
            pred_s2[1] = 99
            stem = ev._safe_artifact_stem("sample.bin")
            (pred_dir / f"{stem}.pred_states.bin").write_bytes(s1 + bytes(pred_s2))

            deep = an.analyze_deep_predictions(
                rows=[{"relpath": "sample.bin", "status": "ok"}],
                predictions_dir=str(pred_dir),
                test_dir=str(test_dir),
            )
            self.assertEqual(deep["files_analyzed"], 1)
            groups = {g["field_group"]: g for g in deep["by_field_group"]}
            self.assertAlmostEqual(groups["PC"]["accuracy"], 1.0)
            self.assertAlmostEqual(groups["ACC"]["accuracy"], 0.5)
            ops = {o["executed_opcode"]: o for o in deep["by_previous_executed_opcode"]}
            self.assertAlmostEqual(ops["FETCH_INIT_ONLY"]["byte_accuracy"], 1.0)
            self.assertAlmostEqual(ops["LOADI"]["byte_accuracy"], 15 / 16)
            self.assertAlmostEqual(ops["LOADI"]["exact_state_accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()
