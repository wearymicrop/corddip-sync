"""M7 adhesion_audit 模块单元测试：五态批不变对拍、批前批后对账与线性基准。"""

from __future__ import annotations

import unittest

from corddip_sync.pipeline import CordDipPipeline


class TestAdhesionAuditService(unittest.TestCase):
    def test_five_mode_parity_holds_within_strict_tolerance(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        sample = pipe.load_sample_batch()
        report = pipe.audit.run_five_mode_parity(
            raw_records=list(sample["records"]),
            rule_version=int(sample["rule_version"]),
            tolerance=1e-11,
        )
        self.assertTrue(report.all_equivalent)
        self.assertEqual(len(report.outcomes), 5)
        self.assertLessEqual(report.max_weight_drift, 1e-11)
        self.assertLessEqual(report.max_bias_drift, 1e-11)
        self.assertLessEqual(report.max_loss_drift, 1e-11)

    def test_five_mode_parity_keeps_identical_valid_sample_count_with_padding(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        sample = pipe.load_sample_batch()
        report = pipe.audit.run_five_mode_parity(list(sample["records"]), rule_version=1)
        counts = {o.valid_samples for o in report.outcomes}
        self.assertEqual(len(counts), 1)
        self.assertEqual(next(iter(counts)), 7)

    def test_reconcile_batch_confirms_pre_and_post_consistency(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        sample = pipe.load_sample_batch()
        out = pipe.run_batch(
            batch_id="recon-01",
            raw_records=list(sample["records"]),
            rule_version=1,
            micro_batch_size=3,
        )
        recon = out["reconciliation"]
        assert isinstance(recon, dict)
        self.assertTrue(recon["reconciled"])
        self.assertEqual(recon["valid_samples"], 7)
        self.assertEqual(recon["dropped_samples"], 1)
        self.assertGreater(recon["weight_delta_l2"], 0.0)

    def test_reconcile_detects_rule_version_drift(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        sample = pipe.load_sample_batch()
        env = pipe.intake.ingest_batch("drift-b", list(sample["records"]), rule_version=1, micro_batch_size=4)
        bundles = pipe.norm.normalize_envelope(env)
        red = pipe.reducer.reduce_bundles(bundles, (0.35, 0.25, 0.2, 0.15), 0.1)
        verdict = pipe.guard.evaluate_rolls(red.roll_summaries, rule_version=1)
        step = pipe.accum.accumulate_and_preview([red], 1, "drift-b", "h-drift")
        fake_step = type(step)(
            rule_version=2,
            step_count=step.step_count,
            checkpoint_id=step.checkpoint_id,
            lock_rev=step.lock_rev,
            samples_applied=step.samples_applied,
            mean_loss=step.mean_loss,
            raw_grad_l2=step.raw_grad_l2,
            clipped_grad_l2=step.clipped_grad_l2,
            was_clipped=step.was_clipped,
            clipped_grad_weights=step.clipped_grad_weights,
            clipped_grad_bias=step.clipped_grad_bias,
            weights_before=step.weights_before,
            weights_after=step.weights_after,
            bias_before=step.bias_before,
            bias_after=step.bias_after,
        )
        recon = pipe.audit.reconcile_batch(env, fake_step, verdict)
        self.assertFalse(recon.reconciled)
        self.assertIn("rule_version_drift_between_intake_and_step", recon.discrepancy_notes)

    def test_linear_benchmark_reports_throughput_p95_and_memory(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        bench = pipe.audit.run_linear_benchmark(items_per_batch=30, batch_count=3, rule_version=1)
        self.assertEqual(bench.total_items, 90)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreater(bench.p95_batch_ms, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)
        self.assertLess(bench.scaling_ratio_2x, 6.0)

    def test_parity_with_extreme_offset_features_remains_equivalent(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        sample = pipe.load_sample_batch()
        shifted = []
        for idx, rec in enumerate(sample["records"]):
            row = dict(rec)
            if row["slot_mask"] == 1:
                row["stretch_tension_n"] = 142.0 + 0.001 * (idx + 1)
            shifted.append(row)
        report = pipe.audit.run_five_mode_parity(shifted, rule_version=1, tolerance=1e-11)
        self.assertTrue(report.all_equivalent)


if __name__ == "__main__":
    unittest.main()
