"""并发对账隔离、同批换料拒收与接缝补报幂等回放测试。"""

from __future__ import annotations

import json
import threading
import unittest
from http import HTTPStatus

from corddip_sync.http_api import CordDipHttpApp
from corddip_sync.pipeline import CordDipPipeline
from corddip_sync.roll_ledger.contracts import BatchPayloadMismatch


def _sample(pipe: CordDipPipeline) -> dict[str, object]:
    return pipe.load_sample_batch()


def _padding_row(idx: int) -> dict[str, object]:
    return {
        "sample_id": f"SPLICE-PAD-{idx:03d}",
        "roll_id": "ROLL-SPLICE",
        "oven_id": "OVEN-PAD",
        "cord_grade": "NY66-1400D2",
        "event_ts": 0,
        "rfl_solids_pct": -999.0,
        "stretch_tension_n": -999.0,
        "oven_zone_temp_c": -999.0,
        "dwell_time_sec": -999.0,
        "peel_force_n": -999.0,
        "slot_mask": 0,
    }


class TestConcurrentReconcileIsolation(unittest.TestCase):
    def test_parity_never_drifts_while_training_commits_concurrently(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        records = list(_sample(pipe)["records"])

        stop = threading.Event()
        train_errors: list[str] = []
        parity_reports: list[dict[str, object]] = []
        parity_errors: list[str] = []

        def trainer() -> None:
            idx = 0
            while not stop.is_set():
                try:
                    pipe.run_batch(f"conc-{idx}", records, rule_version=1, micro_batch_size=2)
                except Exception as exc:  # noqa: BLE001 - 记录任何并发失败
                    train_errors.append(repr(exc))
                idx += 1

        def reconciler() -> None:
            for _ in range(25):
                try:
                    parity_reports.append(pipe.run_parity_audit(records, rule_version=1))
                except Exception as exc:  # noqa: BLE001
                    parity_errors.append(repr(exc))

        trainer_thread = threading.Thread(target=trainer)
        reconciler_thread = threading.Thread(target=reconciler)
        trainer_thread.start()
        reconciler_thread.start()
        reconciler_thread.join(timeout=30)
        stop.set()
        trainer_thread.join(timeout=30)

        self.assertEqual(train_errors, [])
        self.assertEqual(parity_errors, [])
        self.assertTrue(parity_reports)
        for report in parity_reports:
            self.assertTrue(report["all_equivalent"])
            # 五态在同一快照上试算，漂移必须落在严格容差内且权重完全一致
            self.assertEqual(report["max_weight_drift"], 0.0)
            self.assertLessEqual(report["max_loss_drift"], 1e-11)

    def test_parallel_batches_across_oven_lines_do_not_conflict(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        records = list(_sample(pipe)["records"])

        errors: list[str] = []
        results: list[dict[str, object]] = []
        guard = threading.Lock()

        def worker(batch_no: int) -> None:
            try:
                out = pipe.run_batch(f"line-{batch_no}", records, rule_version=1, micro_batch_size=3)
                with guard:
                    results.append(out)
            except Exception as exc:  # noqa: BLE001
                with guard:
                    errors.append(repr(exc))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 8)
        # 并发提交的 lock_rev 必须覆盖 1..8 且互不覆盖
        self.assertEqual(sorted(r["lock_rev"] for r in results), list(range(1, 9)))
        self.assertEqual(pipe.ledger.latest_checkpoint(1).lock_rev, 8)


class TestIdempotentReceipts(unittest.TestCase):
    def test_reordered_retry_with_splice_padding_replays_original_receipt(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        records = list(_sample(pipe)["records"])

        first = pipe.run_batch("retry-batch", records, rule_version=1, micro_batch_size=3)
        original = pipe.ledger.lookup_replay("retry-batch")
        assert original is not None

        # 仅打乱顺序 + 补接缝空位，属于合法重试
        retried_rows = list(reversed(records)) + [_padding_row(i) for i in range(3)]
        retry = pipe.run_batch("retry-batch", retried_rows, rule_version=1, micro_batch_size=2)

        self.assertTrue(retry["replayed_from_receipt"])
        self.assertEqual(retry["checkpoint_id"], original.checkpoint_id)
        self.assertEqual(retry["checkpoint_id"], first["checkpoint_id"])
        self.assertEqual(retry["lock_rev"], first["lock_rev"])
        # 回执与检查点都未被改写
        after = pipe.ledger.lookup_replay("retry-batch")
        assert after is not None
        self.assertEqual(after.checkpoint_id, original.checkpoint_id)
        self.assertEqual(after.payload_hash, original.payload_hash)

    def test_payload_hash_is_invariant_to_order_and_padding(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        records = list(_sample(pipe)["records"])

        h_base = pipe.ledger.compute_payload_hash(records, 1)
        h_shuffled = pipe.ledger.compute_payload_hash(list(reversed(records)), 1)
        h_padded = pipe.ledger.compute_payload_hash(records + [_padding_row(9)], 1)
        h_changed = pipe.ledger.compute_payload_hash(
            [{**records[0], "peel_force_n": records[0]["peel_force_n"] + 1.0}] + records[1:], 1
        )
        self.assertEqual(h_base, h_shuffled)
        self.assertEqual(h_base, h_padded)
        self.assertNotEqual(h_base, h_changed)
        self.assertNotEqual(h_base, pipe.ledger.compute_payload_hash(records, 2))


class TestSameBatchMaterialChangeIsRejected(unittest.TestCase):
    def test_changed_material_under_same_batch_id_is_rejected_and_receipt_preserved(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        records = list(_sample(pipe)["records"])

        pipe.run_batch("shift-1", records, rule_version=1, micro_batch_size=3)
        original = pipe.ledger.lookup_replay("shift-1")
        ckpt_before = pipe.ledger.latest_checkpoint(1)
        assert original is not None and ckpt_before is not None

        changed = [dict(r) for r in records]
        changed[0]["peel_force_n"] = float(changed[0]["peel_force_n"]) - 20.0

        with self.assertRaises(BatchPayloadMismatch) as ctx:
            pipe.run_batch("shift-1", changed, rule_version=1, micro_batch_size=3)
        self.assertEqual(ctx.exception.batch_id, "shift-1")
        self.assertEqual(ctx.exception.stored_payload_hash, original.payload_hash)

        # 参数与回执均保持原样，未发生任何步进
        self.assertEqual(pipe.ledger.latest_checkpoint(1), ckpt_before)
        preserved = pipe.ledger.lookup_replay("shift-1")
        assert preserved is not None
        self.assertEqual(preserved.checkpoint_id, original.checkpoint_id)
        self.assertEqual(preserved.payload_hash, original.payload_hash)

        # 原载荷重试仍命中同一回执
        replay = pipe.run_batch("shift-1", records, rule_version=1, micro_batch_size=3)
        self.assertTrue(replay["replayed_from_receipt"])
        self.assertEqual(replay["checkpoint_id"], original.checkpoint_id)

    def test_conflict_rejection_surfaces_buffer_free_retry(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        records = list(_sample(pipe)["records"])

        pipe.run_batch("shift-2", records, rule_version=1, micro_batch_size=3)
        changed = [dict(r) for r in records]
        changed[1]["rfl_solids_pct"] = float(changed[1]["rfl_solids_pct"]) + 0.5
        with self.assertRaises(BatchPayloadMismatch):
            pipe.run_batch("shift-2", changed, rule_version=1, micro_batch_size=3)

        # 拒收不得留下脏缓冲：新批次正常步进一次且样本数正确
        fresh = pipe.run_batch("shift-3", records, rule_version=1, micro_batch_size=3)
        self.assertFalse(fresh["replayed_from_receipt"])
        self.assertEqual(fresh["step"]["samples_applied"], 7)

    def test_http_rejects_same_batch_material_change_with_409(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        app = CordDipHttpApp(pipe)
        sample = _sample(pipe)

        code, first = app.dispatch("POST", "/v1/dip/ingest", json.dumps(sample).encode("utf-8"))
        self.assertEqual(code, HTTPStatus.OK)
        self.assertFalse(first["replayed_from_receipt"])

        changed = dict(sample)
        changed["records"] = [dict(r) for r in sample["records"]]
        changed["records"][0]["peel_force_n"] = float(changed["records"][0]["peel_force_n"]) + 5.0
        code, err = app.dispatch("POST", "/v1/dip/ingest", json.dumps(changed).encode("utf-8"))
        self.assertEqual(code, HTTPStatus.CONFLICT)
        self.assertEqual(err["code"], "BATCH_PAYLOAD_MISMATCH")
        self.assertTrue(err["receipt_preserved"])

        # 原样重试仍然返回原回执
        code, replay = app.dispatch("POST", "/v1/dip/ingest", json.dumps(sample).encode("utf-8"))
        self.assertEqual(code, HTTPStatus.OK)
        self.assertTrue(replay["replayed_from_receipt"])
        self.assertEqual(replay["checkpoint_id"], first["checkpoint_id"])

    def test_reconcile_response_explains_snapshot_policy(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        records = list(_sample(pipe)["records"])
        pipe.run_batch("seed", records, rule_version=1, micro_batch_size=3)

        report = pipe.run_parity_audit(records, rule_version=1)
        self.assertTrue(report["all_equivalent"])
        self.assertEqual(report["snapshot_policy"], "confirmed_snapshot")
        self.assertEqual(report["snapshot_lock_rev"], 1)
        self.assertEqual(report["snapshot_step_count"], 1)
        self.assertGreater(len(report["snapshot_rationale"]), 0)
        self.assertEqual(report["commits_after_snapshot"], 0)


if __name__ == "__main__":
    unittest.main()
