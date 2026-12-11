"""M5 delam_guard 模块单元测试：脱层离群隔离、高强帘布保护与撤回。"""

from __future__ import annotations

import unittest

from corddip_sync.delam_guard.service import DelamGuardService
from corddip_sync.oven_reduce.contracts import RollSummaryStats
from corddip_sync.peel_accum.contracts import AccumulatedStepResult
from corddip_sync.roll_ledger.contracts import DipRuleRevision
from corddip_sync.roll_ledger.service import RollLedgerStore


def _ledger_with_rule() -> RollLedgerStore:
    ledger = RollLedgerStore(":memory:")
    ledger.upsert_rule_revision(
        DipRuleRevision(
            rule_version=1,
            policy_id="delam-pol",
            watermark_ts=1735689600,
            lookback_window_sec=86400,
            feature_anchors={},
            gradient_clip_l2=2.5,
            learning_rate=0.05,
            min_safe_peel_n=112.0,
            delam_z_threshold=3.0,
            high_tenacity_codes=("NY66-1400D2", "NY66-1890D2"),
        )
    )
    return ledger


class TestDelamGuardService(unittest.TestCase):
    def test_severe_delamination_roll_is_quarantined_and_persisted(self) -> None:
        ledger = _ledger_with_rule()
        self.addCleanup(ledger.close)
        guard = DelamGuardService(ledger)
        summaries = [
            RollSummaryStats("ROLL-1", "OVEN-1", "NY6-1260D2", 4, 132.0, 129.0, 0.1),
            RollSummaryStats("ROLL-2", "OVEN-2", "NY6-1260D2", 4, 130.0, 127.0, 0.1),
            RollSummaryStats("ROLL-3", "OVEN-3", "NY6-1260D2", 4, 133.0, 131.0, 0.1),
            RollSummaryStats("ROLL-DELAM", "OVEN-2", "NY6-1260D2", 4, 82.0, 78.0, -1.5),
        ]
        verdict = guard.evaluate_rolls(summaries, rule_version=1)
        self.assertIn("ROLL-DELAM", verdict.quarantined_rolls)
        self.assertEqual(verdict.roll_weight_map["ROLL-DELAM"], 0.0)
        self.assertFalse(verdict.batch_safe_to_release)
        stored = ledger.list_quarantined(1)
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0].roll_id, "ROLL-DELAM")

    def test_high_tenacity_superior_peel_roll_is_protected_not_penalized(self) -> None:
        ledger = _ledger_with_rule()
        self.addCleanup(ledger.close)
        guard = DelamGuardService(ledger)
        summaries = [
            RollSummaryStats("ROLL-1", "OVEN-1", "NY6-1260D2", 4, 126.0, 124.0, 0.1),
            RollSummaryStats("ROLL-2", "OVEN-2", "NY6-1260D2", 4, 127.0, 125.0, 0.1),
            RollSummaryStats("ROLL-HT", "OVEN-3", "NY66-1890D2", 4, 168.0, 164.0, 0.8),
        ]
        verdict = guard.evaluate_rolls(summaries, rule_version=1)
        self.assertIn("ROLL-HT", verdict.protected_high_tenacity_rolls)
        self.assertEqual(verdict.roll_weight_map["ROLL-HT"], 1.0)
        self.assertEqual(verdict.quarantined_rolls, ())
        self.assertTrue(verdict.batch_safe_to_release)

    def test_borderline_roll_is_downweighted_between_zero_and_one(self) -> None:
        ledger = _ledger_with_rule()
        self.addCleanup(ledger.close)
        guard = DelamGuardService(ledger)
        summaries = [
            RollSummaryStats("ROLL-1", "OVEN-1", "NY6-1260D2", 4, 122.0, 118.0, 0.0),
            RollSummaryStats("ROLL-2", "OVEN-2", "NY6-1260D2", 4, 121.0, 117.0, 0.0),
            RollSummaryStats("ROLL-EDGE", "OVEN-3", "NY6-1260D2", 4, 117.5, 109.0, -0.3),
        ]
        verdict = guard.evaluate_rolls(summaries, rule_version=1)
        self.assertIn("ROLL-EDGE", verdict.downweighted_rolls)
        w = verdict.roll_weight_map["ROLL-EDGE"]
        self.assertGreater(w, 0.0)
        self.assertLess(w, 1.0)

    def test_post_step_safety_checks_finite_params_and_quarantine(self) -> None:
        ledger = _ledger_with_rule()
        self.addCleanup(ledger.close)
        guard = DelamGuardService(ledger)
        verdict = guard.evaluate_rolls(
            [RollSummaryStats("ROLL-1", "OVEN-1", "NY66-1400D2", 3, 134.0, 130.0, 0.1)],
            rule_version=1,
        )
        step = AccumulatedStepResult(
            rule_version=1,
            step_count=1,
            checkpoint_id="ckpt-ok",
            lock_rev=1,
            samples_applied=3,
            mean_loss=0.12,
            raw_grad_l2=0.5,
            clipped_grad_l2=0.5,
            was_clipped=False,
            clipped_grad_weights=(0.1, 0.1, 0.1, 0.1),
            clipped_grad_bias=0.1,
            weights_before=(0.3, 0.2, 0.2, 0.1),
            weights_after=(0.29, 0.19, 0.19, 0.09),
            bias_before=0.1,
            bias_after=0.09,
        )
        safety = guard.verify_post_step_safety(step, verdict)
        self.assertTrue(safety["approved_for_production"])
        self.assertTrue(safety["finite_parameters"])

    def test_retract_delaminated_roll_updates_ledger_state(self) -> None:
        ledger = _ledger_with_rule()
        self.addCleanup(ledger.close)
        guard = DelamGuardService(ledger)
        ok = guard.retract_delaminated_roll("ROLL-LATE", rule_version=1, reason="late_qc_reject")
        self.assertTrue(ok)
        self.assertTrue(ledger.is_roll_retracted("ROLL-LATE", rule_version=1))

    def test_empty_roll_list_returns_safe_verdict(self) -> None:
        ledger = _ledger_with_rule()
        self.addCleanup(ledger.close)
        guard = DelamGuardService(ledger)
        verdict = guard.evaluate_rolls([], rule_version=1)
        self.assertEqual(verdict.total_rolls, 0)
        self.assertTrue(verdict.batch_safe_to_release)


if __name__ == "__main__":
    unittest.main()
