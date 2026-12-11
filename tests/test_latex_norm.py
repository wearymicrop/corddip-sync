"""M2 latex_norm 模块单元测试：大偏置稳定化、极端尺度保护、零方差兜底与版本化缩放。"""

from __future__ import annotations

import math
import unittest

from corddip_sync.fabric_intake.service import FabricIntakeService
from corddip_sync.latex_norm.service import LatexNormService
from corddip_sync.roll_ledger.contracts import DipRuleRevision
from corddip_sync.roll_ledger.service import RollLedgerStore


def _make_ledger(zero_scale: bool = False) -> RollLedgerStore:
    ledger = RollLedgerStore(":memory:")
    ledger.upsert_rule_revision(
        DipRuleRevision(
            rule_version=1,
            policy_id="norm-pol",
            watermark_ts=1735689600,
            lookback_window_sec=86400,
            feature_anchors={
                "rfl_solids_pct": {"center": 19.5, "scale": 0.0 if zero_scale else 1.25},
                "stretch_tension_n": {"center": 142.0, "scale": 18.0},
                "oven_zone_temp_c": {"center": 218.0, "scale": 6.5},
                "dwell_time_sec": {"center": 48.0, "scale": 5.0},
            },
            gradient_clip_l2=2.5,
            learning_rate=0.05,
            min_safe_peel_n=112.0,
            delam_z_threshold=3.2,
            high_tenacity_codes=("NY66-1400D2",),
        )
    )
    return ledger


class TestLatexNormService(unittest.TestCase):
    def test_huge_offset_moments_avoid_catastrophic_cancellation(self) -> None:
        ledger = _make_ledger()
        self.addCleanup(ledger.close)
        norm = LatexNormService(ledger)
        values = [1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0, 1e9 + 4.0]
        report = norm.compute_cohort_moments("stretch_tension_n", values)
        self.assertAlmostEqual(report.mean, 1e9 + 2.5, places=6)
        self.assertAlmostEqual(report.variance, 1.25, places=9)
        self.assertAlmostEqual(report.std_dev, math.sqrt(1.25), places=9)

    def test_extreme_large_and_tiny_scales_stay_finite(self) -> None:
        ledger = _make_ledger()
        self.addCleanup(ledger.close)
        norm = LatexNormService(ledger)
        big = norm.compute_cohort_moments("big_f", [1e120, 2e120, 3e120])
        tiny = norm.compute_cohort_moments("tiny_f", [1e-120, 2e-120, 3e-120])
        self.assertTrue(big.extreme_scale_rescaled)
        self.assertTrue(math.isfinite(big.mean))
        self.assertTrue(math.isfinite(big.std_dev))
        self.assertTrue(tiny.extreme_scale_rescaled)
        self.assertTrue(math.isfinite(tiny.mean))

    def test_zero_variance_column_triggers_safe_guard(self) -> None:
        ledger = _make_ledger(zero_scale=True)
        self.addCleanup(ledger.close)
        norm = LatexNormService(ledger)
        profile = norm.build_profile(1)
        self.assertIn("rfl_solids_pct", profile.zero_var_guarded_fields)
        self.assertEqual(profile.scales[0], 1.0)

        const_report = norm.compute_cohort_moments("const_f", [218.0, 218.0, 218.0])
        self.assertTrue(const_report.zero_variance_guarded)
        self.assertEqual(const_report.std_dev, 1.0)

    def test_versioned_profile_produces_batch_size_invariant_features(self) -> None:
        ledger = _make_ledger()
        self.addCleanup(ledger.close)
        intake = FabricIntakeService(ledger)
        norm = LatexNormService(ledger)
        rows = [
            {
                "sample_id": f"S-{i}",
                "roll_id": "ROLL-1",
                "oven_id": "OVEN-1",
                "cord_grade": "NY66-1400D2",
                "event_ts": 1735689000 + i * 60,
                "rfl_solids_pct": 19.1 + 0.2 * i,
                "stretch_tension_n": 140.0 + i,
                "oven_zone_temp_c": 217.5 + 0.5 * i,
                "dwell_time_sec": 47.0 + 0.4 * i,
                "peel_force_n": 130.0 + i,
                "slot_mask": 1,
            }
            for i in range(4)
        ]
        env_single = intake.ingest_batch("b1", rows, rule_version=1, micro_batch_size=1)
        env_full = intake.ingest_batch("b4", rows, rule_version=1, micro_batch_size=4)
        feats_single = [it.scaled_features for b in norm.normalize_envelope(env_single) for it in b.items]
        feats_full = [it.scaled_features for b in norm.normalize_envelope(env_full) for it in b.items]
        self.assertEqual(feats_single, feats_full)

    def test_slice_profile_version_mismatch_raises(self) -> None:
        ledger = _make_ledger()
        self.addCleanup(ledger.close)
        ledger.upsert_rule_revision(
            DipRuleRevision(
                rule_version=2,
                policy_id="norm-pol-v2",
                watermark_ts=1735689600,
                lookback_window_sec=86400,
                feature_anchors=ledger.fetch_rule_revision(1).feature_anchors,
                gradient_clip_l2=2.5,
                learning_rate=0.05,
                min_safe_peel_n=112.0,
                delam_z_threshold=3.2,
                high_tenacity_codes=("NY66-1400D2",),
            )
        )
        intake = FabricIntakeService(ledger)
        norm = LatexNormService(ledger)
        env = intake.ingest_batch(
            "b-v1",
            [
                {
                    "sample_id": "S1",
                    "roll_id": "R1",
                    "oven_id": "O1",
                    "event_ts": 1735689000,
                    "rfl_solids_pct": 19.5,
                    "stretch_tension_n": 142.0,
                    "oven_zone_temp_c": 218.0,
                    "dwell_time_sec": 48.0,
                    "peel_force_n": 130.0,
                }
            ],
            rule_version=1,
            micro_batch_size=1,
        )
        profile_v2 = norm.build_profile(2)
        with self.assertRaises(ValueError):
            norm.normalize_slice(env.slices[0], profile_v2)

    def test_safe_standardize_vector_handles_zero_scale_and_bounds(self) -> None:
        ledger = _make_ledger()
        self.addCleanup(ledger.close)
        norm = LatexNormService(ledger)
        vec = norm.safe_standardize_vector([10.0, 1e120], center=10.0, scale=0.0)
        self.assertEqual(vec[0], 0.0)
        self.assertTrue(math.isfinite(vec[1]))
        self.assertLessEqual(abs(vec[1]), 50.0)

    def test_empty_cohort_moments_returns_safe_defaults(self) -> None:
        ledger = _make_ledger()
        self.addCleanup(ledger.close)
        norm = LatexNormService(ledger)
        report = norm.compute_cohort_moments("empty_col", [math.nan, math.inf])
        self.assertEqual(report.count, 0)
        self.assertTrue(report.zero_variance_guarded)
        self.assertEqual(report.std_dev, 1.0)


if __name__ == "__main__":
    unittest.main()
