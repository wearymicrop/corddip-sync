"""顶层管线、HTTP API 与 CLI 端到端集成测试。"""

from __future__ import annotations

import json
import threading
import unittest
from http import HTTPStatus
from urllib.request import urlopen

from corddip_sync.cli import CordDipRunner
from corddip_sync.http_api import CordDipHttpApp, create_http_server
from corddip_sync.pipeline import CordDipPipeline


class TestCordDipPipelineAndApi(unittest.TestCase):
    def test_http_dispatch_healthz_routes_and_ingest_idempotency(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        app = CordDipHttpApp(pipe)

        code, health = app.dispatch("GET", "/healthz")
        self.assertEqual(code, HTTPStatus.OK)
        self.assertEqual(health["status"], "ok")

        code, routes = app.dispatch("GET", "/routes")
        self.assertEqual(code, HTTPStatus.OK)
        self.assertGreaterEqual(len(routes["routes"]), 5)

        sample = pipe.load_sample_batch()
        body = json.dumps(sample).encode("utf-8")
        c1, r1 = app.dispatch("POST", "/v1/dip/ingest", body)
        self.assertEqual(c1, HTTPStatus.OK)
        self.assertFalse(r1["replayed_from_receipt"])

        c2, r2 = app.dispatch("POST", "/v1/dip/ingest", body)
        self.assertEqual(c2, HTTPStatus.OK)
        self.assertTrue(r2["replayed_from_receipt"])
        self.assertEqual(r1["checkpoint_id"], r2["checkpoint_id"])

    def test_http_dispatch_reconcile_retract_and_conflict(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        app = CordDipHttpApp(pipe)
        sample = pipe.load_sample_batch()

        c_rec, parity = app.dispatch("POST", "/v1/dip/reconcile", json.dumps(sample).encode("utf-8"))
        self.assertEqual(c_rec, HTTPStatus.OK)
        self.assertTrue(parity["all_equivalent"])

        app.dispatch("POST", "/v1/dip/ingest", json.dumps(sample).encode("utf-8"))
        stale_payload = dict(sample)
        stale_payload["batch_id"] = "batch-conflict"
        stale_payload["expected_lock_rev"] = 0
        c_conf, err = app.dispatch("POST", "/v1/dip/ingest", json.dumps(stale_payload).encode("utf-8"))
        self.assertEqual(c_conf, HTTPStatus.CONFLICT)
        self.assertEqual(err["code"], "LEDGER_CONFLICT")

        c_ret, ret = app.dispatch(
            "POST",
            "/v1/dip/retract",
            json.dumps({"roll_id": "ROLL-A101", "rule_version": 1}).encode("utf-8"),
        )
        self.assertEqual(c_ret, HTTPStatus.OK)
        self.assertTrue(ret["retracted"])

    def test_http_dispatch_ledger_status_and_404(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        self.addCleanup(pipe.close)
        app = CordDipHttpApp(pipe)

        c_st, st = app.dispatch("GET", "/v1/dip/ledger/status?rule_version=1")
        self.assertEqual(c_st, HTTPStatus.OK)
        self.assertEqual(st["rule_version"], 1)

        c_nf, _ = app.dispatch("GET", "/v1/unknown")
        self.assertEqual(c_nf, HTTPStatus.NOT_FOUND)

    def test_cli_demo_and_fault_replay_return_clean_reports(self) -> None:
        runner = CordDipRunner(db_path=":memory:")
        demo = runner.run_demo()
        self.assertTrue(demo["parity"]["all_equivalent"])

        fault = runner.run_fault_replay()
        self.assertTrue(fault["five_mode_parity"]["all_equivalent"])
        self.assertTrue(fault["conflict_rollback_check"]["conflict_caught"])
        self.assertTrue(fault["conflict_rollback_check"]["buffer_cleared_after_conflict"])

    def test_cli_bench_reports_positive_metrics(self) -> None:
        runner = CordDipRunner(db_path=":memory:")
        bench = runner.run_bench(items=50, batches=3)
        self.assertEqual(bench["metrics"]["total_items"], 150)
        self.assertGreater(bench["metrics"]["throughput_items_per_sec"], 0.0)

    def test_ephemeral_http_server_smoke(self) -> None:
        pipe = CordDipPipeline(db_path=":memory:")
        server = create_http_server(pipe, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            pipe.close()


if __name__ == "__main__":
    unittest.main()
