"""M6 roll_ledger 模块单元测试：WAL 持久化、版本管理、幂等、撤回与乐观锁冲突。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from corddip_sync.roll_ledger.contracts import (
    BatchPayloadMismatch,
    DipRuleRevision,
    LedgerConflictError,
    QuarantinedRollEntry,
    RollCheckpoint,
)
from corddip_sync.roll_ledger.service import RollLedgerStore


def _make_rule(version: int = 1, watermark_ts: int = 1735689600) -> DipRuleRevision:
    return DipRuleRevision(
        rule_version=version,
        policy_id=f"corddip-pol-v{version}",
        watermark_ts=watermark_ts,
        lookback_window_sec=86400,
        feature_anchors={
            "rfl_solids_pct": {"center": 19.5, "scale": 1.25},
            "stretch_tension_n": {"center": 142.0, "scale": 18.0},
            "oven_zone_temp_c": {"center": 218.0, "scale": 6.5},
            "dwell_time_sec": {"center": 48.0, "scale": 5.0},
        },
        gradient_clip_l2=2.5,
        learning_rate=0.045,
        min_safe_peel_n=112.0,
        delam_z_threshold=3.2,
        high_tenacity_codes=("NY66-1400D2", "NY66-1890D2"),
    )


class TestRollLedgerStore(unittest.TestCase):
    def test_sqlite_wal_persistence_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "dip_ledger.sqlite3"
            store = RollLedgerStore(db_file)
            store.upsert_rule_revision(_make_rule(1))
            ckpt = RollCheckpoint(
                checkpoint_id="ckpt-wal-01",
                rule_version=1,
                lock_rev=0,
                step_count=1,
                weights=(0.31, 0.24, 0.19, 0.14),
                bias=0.09,
                sample_total=12,
                batch_digest="digest-a",
            )
            saved = store.commit_checkpoint(ckpt, expected_lock_rev=0, batch_id="b-01", payload_hash="h-01")
            self.assertEqual(saved.lock_rev, 1)
            store.close()

            reopened = RollLedgerStore(db_file)
            try:
                loaded_rule = reopened.fetch_rule_revision(1)
                loaded_ckpt = reopened.latest_checkpoint(1)
                self.assertEqual(loaded_rule.policy_id, "corddip-pol-v1")
                self.assertIsNotNone(loaded_ckpt)
                assert loaded_ckpt is not None
                self.assertEqual(loaded_ckpt.checkpoint_id, "ckpt-wal-01")
                self.assertEqual(loaded_ckpt.lock_rev, 1)
            finally:
                reopened.close()

    def test_optimistic_lock_conflict_rejects_stale_revision(self) -> None:
        store = RollLedgerStore(":memory:")
        self.addCleanup(store.close)
        store.upsert_rule_revision(_make_rule(1))
        first = RollCheckpoint("ckpt-1", 1, 0, 1, (0.3, 0.2, 0.1, 0.1), 0.1, 5, "d1")
        store.commit_checkpoint(first, expected_lock_rev=0)

        stale = RollCheckpoint("ckpt-2", 1, 0, 2, (0.2, 0.2, 0.1, 0.1), 0.1, 10, "d2")
        with self.assertRaises(LedgerConflictError) as ctx:
            store.commit_checkpoint(stale, expected_lock_rev=0)
        self.assertEqual(ctx.exception.expected_rev, 0)
        self.assertEqual(ctx.exception.actual_rev, 1)

    def test_idempotent_replay_token_roundtrip(self) -> None:
        store = RollLedgerStore(":memory:")
        self.addCleanup(store.close)
        store.upsert_rule_revision(_make_rule(1))
        ckpt = RollCheckpoint("ckpt-idem", 1, 0, 1, (0.4, 0.3, 0.2, 0.1), 0.05, 8, "h123")
        store.commit_checkpoint(ckpt, expected_lock_rev=0, batch_id="batch-idem", payload_hash="h123")
        receipt = store.lookup_replay("batch-idem")
        self.assertIsNotNone(receipt)
        assert receipt is not None
        self.assertEqual(receipt.checkpoint_id, "ckpt-idem")
        self.assertEqual(receipt.payload_hash, "h123")

    def test_late_roll_retraction_invalidates_checkpoint(self) -> None:
        store = RollLedgerStore(":memory:")
        self.addCleanup(store.close)
        store.upsert_rule_revision(_make_rule(1))
        ckpt = RollCheckpoint("ckpt-pre", 1, 0, 1, (0.3, 0.2, 0.2, 0.1), 0.1, 6, "d-pre")
        store.commit_checkpoint(ckpt, expected_lock_rev=0)
        self.assertIsNotNone(store.latest_checkpoint(1))

        store.retract_roll_shard("ROLL-BAD-9", rule_version=1, reason="late_lab_failure")
        self.assertTrue(store.is_roll_retracted("ROLL-BAD-9", rule_version=1))
        self.assertIsNone(store.latest_checkpoint(1))

    def test_rule_revision_isolation_and_latest_fetch(self) -> None:
        store = RollLedgerStore(":memory:")
        self.addCleanup(store.close)
        store.upsert_rule_revision(_make_rule(1, watermark_ts=1700000000))
        store.upsert_rule_revision(_make_rule(2, watermark_ts=1700003600))
        latest = store.fetch_rule_revision()
        self.assertEqual(latest.rule_version, 2)
        self.assertEqual(store.fetch_rule_revision(1).watermark_ts, 1700000000)

    def test_quarantine_upsert_and_audit_journal_entries(self) -> None:
        store = RollLedgerStore(":memory:")
        self.addCleanup(store.close)
        store.upsert_rule_revision(_make_rule(1))
        entry = QuarantinedRollEntry("ROLL-Q1", "OVEN-2", 1, "low_peel", 0.25, False)
        store.record_quarantine(entry)
        items = store.list_quarantined(1)
        self.assertEqual(len(items), 1)
        self.assertAlmostEqual(items[0].penalty_weight, 0.25)
        journal = store.list_journal(limit=10)
        self.assertGreaterEqual(len(journal), 2)
        self.assertEqual(journal[0].event_kind, "ROLL_QUARANTINE")

    def test_payload_hash_is_deterministic_across_dict_key_orders(self) -> None:
        h1 = RollLedgerStore.compute_payload_hash([{"a": 1, "b": 2}], rule_version=1)
        h2 = RollLedgerStore.compute_payload_hash([{"b": 2, "a": 1}], rule_version=1)
        h3 = RollLedgerStore.compute_payload_hash([{"a": 1, "b": 2}], rule_version=2)
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)

    def test_same_batch_changed_payload_is_rejected_and_receipt_preserved(self) -> None:
        store = RollLedgerStore(":memory:")
        self.addCleanup(store.close)
        store.upsert_rule_revision(_make_rule(1))
        ckpt = RollCheckpoint("ckpt-orig", 1, 0, 1, (0.3, 0.2, 0.1, 0.1), 0.1, 5, "h-orig")
        store.commit_checkpoint(ckpt, expected_lock_rev=0, batch_id="b-keep", payload_hash="h-orig")
        before = store.latest_checkpoint(1)

        other = RollCheckpoint("ckpt-other", 1, 0, 2, (0.0, 0.0, 0.0, 0.0), 0.0, 9, "h-other")
        with self.assertRaises(BatchPayloadMismatch):
            store.commit_checkpoint(other, expected_lock_rev=0, batch_id="b-keep", payload_hash="h-other")

        receipt = store.lookup_replay("b-keep")
        assert receipt is not None
        self.assertEqual(receipt.checkpoint_id, "ckpt-orig")
        self.assertEqual(receipt.payload_hash, "h-orig")
        self.assertEqual(store.latest_checkpoint(1), before)

    def test_same_batch_identical_payload_commit_is_idempotent(self) -> None:
        store = RollLedgerStore(":memory:")
        self.addCleanup(store.close)
        store.upsert_rule_revision(_make_rule(1))
        ckpt = RollCheckpoint("ckpt-1", 1, 0, 1, (0.3, 0.2, 0.1, 0.1), 0.1, 5, "h-1")
        first = store.commit_checkpoint(ckpt, expected_lock_rev=0, batch_id="b-1", payload_hash="h-1")
        again = store.commit_checkpoint(ckpt, expected_lock_rev=0, batch_id="b-1", payload_hash="h-1")
        self.assertEqual(first, again)
        self.assertEqual(first.lock_rev, 1)


if __name__ == "__main__":
    unittest.main()
