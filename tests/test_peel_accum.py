"""M4 peel_accum 模块单元测试：微批累积等价、梯度裁剪、版本代次隔离与冲突回滚。"""

from __future__ import annotations

import math
import unittest

from corddip_sync.fabric_intake.service import FabricIntakeService
from corddip_sync.latex_norm.service import LatexNormService
from corddip_sync.oven_reduce.service import OvenReduceService
from corddip_sync.peel_accum.contracts import VersionMismatchError
from corddip_sync.peel_accum.service import PeelAccumService
from corddip_sync.roll_ledger.contracts import DipRuleRevision, LedgerConflictError
from corddip_sync.roll_ledger.service import RollLedgerStore


def _setup_ledger(clip_l2: float = 2.5) -> RollLedgerStore:
    ledger = RollLedgerStore(":memory:")
    for ver in (1, 2):
        ledger.upsert_rule_revision(
            DipRuleRevision(
                rule_version=ver,
                policy_id=f"peel-pol-v{ver}",
                watermark_ts=1735689600,
                lookback_window_sec=86400,
                feature_anchors={
                    "rfl_solids_pct": {"center": 19.5, "scale": 1.25},
                    "stretch_tension_n": {"center": 142.0, "scale": 18.0},
                    "oven_zone_temp_c": {"center": 218.0, "scale": 6.5},
                    "dwell_time_sec": {"center": 48.0, "scale": 5.0},
                },
                gradient_clip_l2=clip_l2,
                learning_rate=0.045,
                min_safe_peel_n=112.0,
                delam_z_threshold=3.2,
                high_tenacity_codes=("NY66-1400D2", "NY66-1890D2"),
            )
        )
    return ledger


def _sample_rows() -> list[dict[str, object]]:
    return [
        {
            "sample_id": f"S-{i}",
            "roll_id": f"ROLL-{i % 2}",
            "oven_id": f"OVEN-{i % 3}",
            "cord_grade": "NY66-1400D2",
            "event_ts": 1735689000 + i * 30,
            "rfl_solids_pct": 19.1 + 0.3 * i,
            "stretch_tension_n": 138.0 + 3.2 * i,
            "oven_zone_temp_c": 216.5 + 1.1 * i,
            "dwell_time_sec": 47.0 + 0.6 * i,
            "peel_force_n": 126.0 + 2.8 * i,
            "slot_mask": 1,
        }
        for i in range(6)
    ]


class TestPeelAccumService(unittest.TestCase):
    def test_micro_batch_accumulation_equals_full_batch_and_single_item(self) -> None:
        ledger = _setup_ledger()
        self.addCleanup(ledger.close)
        intake = FabricIntakeService(ledger)
        norm = LatexNormService(ledger)
        reducer = OvenReduceService()
        accum = PeelAccumService(ledger)
        rows = _sample_rows()
        state = accum.load_model_state(1)

        results = []
        for mb in (1, 2, 6):
            env = intake.ingest_batch(f"mb-{mb}", rows, rule_version=1, micro_batch_size=mb)
            bundles = norm.normalize_envelope(env)
            reds = [reducer.reduce_bundles([b], state.weights, state.bias) for b in bundles]
            results.append(accum.accumulate_and_preview(reds, 1, f"mb-{mb}", f"h-{mb}"))

        ref = results[0]
        for cand in results[1:]:
            for i in range(4):
                self.assertAlmostEqual(ref.weights_after[i], cand.weights_after[i], places=12)
            self.assertAlmostEqual(ref.bias_after, cand.bias_after, places=12)
            self.assertAlmostEqual(ref.mean_loss, cand.mean_loss, places=12)

    def test_version_change_resets_stale_accumulator_buffer(self) -> None:
        ledger = _setup_ledger()
        self.addCleanup(ledger.close)
        intake = FabricIntakeService(ledger)
        norm = LatexNormService(ledger)
        reducer = OvenReduceService()
        accum = PeelAccumService(ledger)

        env_v1 = intake.ingest_batch("b-v1", _sample_rows()[:2], rule_version=1, micro_batch_size=2)
        red_v1 = reducer.reduce_bundles(norm.normalize_envelope(env_v1), (0.3, 0.2, 0.1, 0.1), 0.1)
        accum.accumulate_reduction(red_v1)
        self.assertEqual(accum.buffer_snapshot().pending_samples, 2)

        reset_done = accum.ensure_version_epoch(2)
        self.assertTrue(reset_done)
        self.assertEqual(accum.buffer_snapshot().pending_samples, 0)
        self.assertEqual(accum.buffer_snapshot().rule_version, 2)

    def test_strict_version_mismatch_rejects_cross_epoch_reduction(self) -> None:
        ledger = _setup_ledger()
        self.addCleanup(ledger.close)
        intake = FabricIntakeService(ledger)
        norm = LatexNormService(ledger)
        reducer = OvenReduceService()
        accum = PeelAccumService(ledger)

        env_v1 = intake.ingest_batch("b1", _sample_rows()[:2], rule_version=1, micro_batch_size=2)
        env_v2 = intake.ingest_batch("b2", _sample_rows()[:2], rule_version=2, micro_batch_size=2)
        red_v1 = reducer.reduce_bundles(norm.normalize_envelope(env_v1), (0.3, 0.2, 0.1, 0.1), 0.1)
        red_v2 = reducer.reduce_bundles(norm.normalize_envelope(env_v2), (0.3, 0.2, 0.1, 0.1), 0.1)

        accum.accumulate_reduction(red_v1, strict_version=True)
        with self.assertRaises(VersionMismatchError):
            accum.accumulate_reduction(red_v2, strict_version=True)

    def test_deterministic_l2_clipping_caps_gradient_norm(self) -> None:
        ledger = _setup_ledger(clip_l2=0.25)
        self.addCleanup(ledger.close)
        intake = FabricIntakeService(ledger)
        norm = LatexNormService(ledger)
        reducer = OvenReduceService()
        accum = PeelAccumService(ledger)

        rows = _sample_rows()
        rows[0]["peel_force_n"] = 220.0
        env = intake.ingest_batch("b-clip", rows, rule_version=1, micro_batch_size=6)
        red = reducer.reduce_bundles(norm.normalize_envelope(env), (0.35, 0.25, 0.20, 0.15), 0.1)
        res = accum.accumulate_and_preview([red], 1, "b-clip", "h-clip")
        self.assertTrue(res.was_clipped)
        self.assertAlmostEqual(res.clipped_grad_l2, 0.25, places=9)
        self.assertGreater(res.raw_grad_l2, 0.25)

    def test_optimistic_lock_conflict_clears_dirty_buffer_before_retry(self) -> None:
        ledger = _setup_ledger()
        self.addCleanup(ledger.close)
        intake = FabricIntakeService(ledger)
        norm = LatexNormService(ledger)
        reducer = OvenReduceService()
        accum = PeelAccumService(ledger)

        env = intake.ingest_batch("b-1", _sample_rows(), rule_version=1, micro_batch_size=3)
        bundles = norm.normalize_envelope(env)
        st = accum.load_model_state(1)
        for b in bundles:
            accum.accumulate_reduction(reducer.reduce_bundles([b], st.weights, st.bias))
        first = accum.apply_accumulated_step("b-1", "h-1", 1, commit_to_ledger=True)
        self.assertEqual(first.lock_rev, 1)

        for b in bundles:
            accum.accumulate_reduction(reducer.reduce_bundles([b], first.weights_after, first.bias_after))
        with self.assertRaises(LedgerConflictError):
            accum.apply_accumulated_step("b-2", "h-2", 1, commit_to_ledger=True, expected_lock_rev=0)
        # 冲突回滚后缓冲区必须已清空，不能把失败批次残留累加到后续重试中
        self.assertEqual(accum.buffer_snapshot().pending_samples, 0)

    def test_idempotent_duplicate_batch_replays_saved_checkpoint(self) -> None:
        ledger = _setup_ledger()
        self.addCleanup(ledger.close)
        intake = FabricIntakeService(ledger)
        norm = LatexNormService(ledger)
        reducer = OvenReduceService()
        accum = PeelAccumService(ledger)

        env = intake.ingest_batch("b-dup", _sample_rows(), rule_version=1, micro_batch_size=6)
        red = reducer.reduce_bundles(norm.normalize_envelope(env), (0.35, 0.25, 0.20, 0.15), 0.1)
        accum.accumulate_reduction(red)
        first = accum.apply_accumulated_step("b-dup", "hash-dup", 1, commit_to_ledger=True)

        accum.accumulate_reduction(red)
        second = accum.apply_accumulated_step("b-dup", "hash-dup", 1, commit_to_ledger=True)
        self.assertTrue(second.replayed_from_receipt)
        self.assertEqual(first.checkpoint_id, second.checkpoint_id)
        self.assertEqual(first.weights_after, second.weights_after)

    def test_empty_buffer_step_is_safe_noop(self) -> None:
        ledger = _setup_ledger()
        self.addCleanup(ledger.close)
        accum = PeelAccumService(ledger)
        res = accum.apply_accumulated_step("b-empty", "h-empty", 1, commit_to_ledger=False)
        self.assertEqual(res.samples_applied, 0)
        self.assertEqual(res.weights_before, res.weights_after)
        self.assertTrue(all(math.isfinite(w) for w in res.weights_after))


if __name__ == "__main__":
    unittest.main()
