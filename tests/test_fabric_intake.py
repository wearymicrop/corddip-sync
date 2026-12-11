"""M1 fabric_intake 模块单元测试：填充掩码、未来时间窗截断、撤回过滤与规范排序。"""

from __future__ import annotations

import math
import unittest

from corddip_sync.fabric_intake.service import FabricIntakeService
from corddip_sync.roll_ledger.contracts import DipRuleRevision
from corddip_sync.roll_ledger.service import RollLedgerStore


def _base_ledger() -> RollLedgerStore:
    ledger = RollLedgerStore(":memory:")
    ledger.upsert_rule_revision(
        DipRuleRevision(
            rule_version=1,
            policy_id="intake-pol",
            watermark_ts=1735689600,
            lookback_window_sec=3600,
            feature_anchors={
                "rfl_solids_pct": {"center": 19.5, "scale": 1.2},
                "stretch_tension_n": {"center": 140.0, "scale": 15.0},
                "oven_zone_temp_c": {"center": 218.0, "scale": 6.0},
                "dwell_time_sec": {"center": 48.0, "scale": 4.0},
            },
            gradient_clip_l2=2.0,
            learning_rate=0.05,
            min_safe_peel_n=110.0,
            delam_z_threshold=3.0,
            high_tenacity_codes=("NY66-1890D2",),
        )
    )
    return ledger


def _sample(sid: str, ts: int, roll: str = "ROLL-1", oven: str = "OVEN-1", mask: int = 1) -> dict[str, object]:
    return {
        "sample_id": sid,
        "roll_id": roll,
        "oven_id": oven,
        "cord_grade": "NY66-1400D2",
        "event_ts": ts,
        "rfl_solids_pct": 19.6,
        "stretch_tension_n": 141.0,
        "oven_zone_temp_c": 218.5,
        "dwell_time_sec": 48.2,
        "peel_force_n": 133.0,
        "slot_mask": mask,
    }


class TestFabricIntakeService(unittest.TestCase):
    def test_future_timestamp_records_are_blocked_by_watermark(self) -> None:
        ledger = _base_ledger()
        self.addCleanup(ledger.close)
        svc = FabricIntakeService(ledger)
        rows = [
            _sample("S1", 1735689500),
            _sample("S2", 1735689600),
            _sample("S3-FUTURE", 1735689601),
            _sample("S4-EXPIRED", 1735685000),
        ]
        env = svc.ingest_batch("b-time", rows, rule_version=1, micro_batch_size=2)
        self.assertEqual(env.stats.valid_kept, 2)
        self.assertEqual(env.stats.future_dropped, 1)
        self.assertEqual(env.stats.expired_dropped, 1)

    def test_padding_mask_and_splice_slots_have_zero_contribution(self) -> None:
        ledger = _base_ledger()
        self.addCleanup(ledger.close)
        svc = FabricIntakeService(ledger)
        rows = [_sample("S1", 1735689000), _sample("S2", 1735689100)]
        padded = svc.inject_padding_slots(rows, pad_count=4)
        env = svc.ingest_batch("b-pad", padded, rule_version=1, micro_batch_size=2)
        self.assertEqual(env.stats.valid_kept, 2)
        self.assertEqual(env.stats.masked_padding, 4)

    def test_retracted_rolls_are_excluded_during_ingest(self) -> None:
        ledger = _base_ledger()
        self.addCleanup(ledger.close)
        ledger.retract_roll_shard("ROLL-BAD", rule_version=1, reason="late_delam")
        svc = FabricIntakeService(ledger)
        rows = [
            _sample("S1", 1735689000, roll="ROLL-OK"),
            _sample("S2", 1735689100, roll="ROLL-BAD"),
        ]
        env = svc.ingest_batch("b-retract", rows, rule_version=1, micro_batch_size=2)
        self.assertEqual(env.stats.valid_kept, 1)
        self.assertEqual(env.stats.retracted_dropped, 1)
        self.assertEqual(env.slices[0].records[0].roll_id, "ROLL-OK")

    def test_non_finite_values_are_filtered_out(self) -> None:
        ledger = _base_ledger()
        self.addCleanup(ledger.close)
        svc = FabricIntakeService(ledger)
        bad = _sample("S-NAN", 1735689000)
        bad["rfl_solids_pct"] = math.nan
        ok = _sample("S-OK", 1735689000)
        env = svc.ingest_batch("b-nan", [bad, ok], rule_version=1, micro_batch_size=2)
        self.assertEqual(env.stats.non_finite_dropped, 1)
        self.assertEqual(env.stats.valid_kept, 1)

    def test_canonical_sorting_is_permutation_invariant(self) -> None:
        ledger = _base_ledger()
        self.addCleanup(ledger.close)
        svc = FabricIntakeService(ledger)
        rows_a = [
            _sample("S3", 1735689000, roll="ROLL-2", oven="OVEN-2"),
            _sample("S1", 1735689000, roll="ROLL-1", oven="OVEN-1"),
            _sample("S2", 1735689000, roll="ROLL-1", oven="OVEN-2"),
        ]
        rows_b = list(reversed(rows_a))
        env_a = svc.ingest_batch("b-a", rows_a, rule_version=1, micro_batch_size=2)
        env_b = svc.ingest_batch("b-b", rows_b, rule_version=1, micro_batch_size=2)
        ids_a = [r.sample_id for s in env_a.slices for r in s.records]
        ids_b = [r.sample_id for s in env_b.slices for r in s.records]
        self.assertEqual(ids_a, ["S1", "S2", "S3"])
        self.assertEqual(ids_a, ids_b)

    def test_invalid_micro_batch_size_raises_value_error(self) -> None:
        ledger = _base_ledger()
        self.addCleanup(ledger.close)
        svc = FabricIntakeService(ledger)
        with self.assertRaises(ValueError):
            svc.ingest_batch("b-err", [], rule_version=1, micro_batch_size=0)


if __name__ == "__main__":
    unittest.main()
