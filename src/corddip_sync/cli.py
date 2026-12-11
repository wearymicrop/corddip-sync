"""命令行入口：支持 demo、bench、fault-replay 与 serve 四类运维诊断命令。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from typing import Sequence

from corddip_sync.http_api import create_http_server
from corddip_sync.pipeline import CordDipPipeline
from corddip_sync.roll_ledger.contracts import LedgerConflictError


class CordDipRunner:
    """封装命令行子任务执行逻辑，输出结构化 JSON 便于脚本自动化验收。"""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    def run_demo(self) -> dict[str, object]:
        pipe = CordDipPipeline(db_path=self.db_path)
        try:
            sample = pipe.load_sample_batch()
            ingest_out = pipe.run_batch(
                batch_id=str(sample["batch_id"]),
                raw_records=list(sample["records"]),
                rule_version=int(sample["rule_version"]),
                micro_batch_size=3,
            )
            parity_out = pipe.run_parity_audit(
                raw_records=list(sample["records"]),
                rule_version=int(sample["rule_version"]),
            )
            return {
                "command": "demo",
                "ingest": ingest_out,
                "parity": {
                    "all_equivalent": parity_out["all_equivalent"],
                    "max_weight_drift": parity_out["max_weight_drift"],
                    "max_bias_drift": parity_out["max_bias_drift"],
                    "max_loss_drift": parity_out["max_loss_drift"],
                },
            }
        finally:
            pipe.close()

    def run_bench(self, items: int, batches: int) -> dict[str, object]:
        pipe = CordDipPipeline(db_path=":memory:")
        try:
            report = pipe.audit.run_linear_benchmark(
                items_per_batch=items,
                batch_count=batches,
                rule_version=1,
            )
            return {"command": "bench", "metrics": asdict(report)}
        finally:
            pipe.close()

    def run_fault_replay(self) -> dict[str, object]:
        pipe = CordDipPipeline(db_path=":memory:")
        try:
            sample = pipe.load_sample_batch()
            records = list(sample["records"])
            rule_ver = int(sample["rule_version"])

            # 1. 五态等价验证
            parity = pipe.run_parity_audit(records, rule_version=rule_ver)

            # 2. 极大偏置方差稳定性验证 (1e9 + delta) 与极小尺度 (1e-120)
            huge_vals = [1e9 + 0.1 * i for i in range(1, 9)]
            huge_moments = pipe.norm.compute_cohort_moments("huge_offset_tension", huge_vals)
            tiny_vals = [1e-120 * i for i in range(1, 7)]
            tiny_moments = pipe.norm.compute_cohort_moments("tiny_scale_delta", tiny_vals)

            # 3. 乐观锁冲突回滚无脏态验证
            first = pipe.run_batch("fault-batch-01", records, rule_version=rule_ver, micro_batch_size=2)
            conflict_caught = False
            try:
                pipe.run_batch(
                    "fault-batch-02",
                    records,
                    rule_version=rule_ver,
                    micro_batch_size=2,
                    expected_lock_rev=0,
                )
            except LedgerConflictError:
                conflict_caught = True
            snap_after_conflict = pipe.accum.buffer_snapshot()
            clean_retry = pipe.run_batch(
                "fault-batch-02",
                records,
                rule_version=rule_ver,
                micro_batch_size=2,
                expected_lock_rev=int(first["lock_rev"]),
            )

            return {
                "command": "fault-replay",
                "five_mode_parity": {
                    "all_equivalent": parity["all_equivalent"],
                    "max_weight_drift": parity["max_weight_drift"],
                    "max_loss_drift": parity["max_loss_drift"],
                },
                "extreme_offset_check": {
                    "mean": huge_moments.mean,
                    "variance": round(huge_moments.variance, 8),
                    "expected_variance": 0.0525,
                    "tiny_scale_rescaled": tiny_moments.extreme_scale_rescaled,
                },
                "conflict_rollback_check": {
                    "conflict_caught": conflict_caught,
                    "buffer_cleared_after_conflict": snap_after_conflict.pending_samples == 0,
                    "retry_lock_rev": clean_retry["lock_rev"],
                },
            }
        finally:
            pipe.close()

    def run_serve(self, host: str, port: int) -> None:
        pipe = CordDipPipeline(db_path=self.db_path)
        server = create_http_server(pipe, host=host, port=port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipe.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="corddip_sync.cli",
        description="尼龙帘子布浸胶热定型粘合剥离力微批梯度累积与数值对齐工具",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("CORDDIP_DB_PATH", ":memory:"),
        help="SQLite 账本文件路径（默认 :memory:）",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)
    sub.add_parser("demo", help="加载样例浸胶批次执行训练与五态对拍")

    bench_p = sub.add_parser("bench", help="运行 O(N) 吞吐、P95 延迟与内存峰值评测")
    bench_p.add_argument("--items", type=int, default=120, help="单批样本数")
    bench_p.add_argument("--batches", type=int, default=8, help="评测批次数")

    sub.add_parser("fault-replay", help="执行五态等价、大偏置方差与乐观锁回滚重放")

    serve_p = sub.add_parser("serve", help="启动纯标准库 HTTP 诊断服务")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    runner = CordDipRunner(db_path=args.db)
    if args.subcommand == "serve":
        runner.run_serve(args.host, args.port)
        return 0
    if args.subcommand == "demo":
        output = runner.run_demo()
    elif args.subcommand == "bench":
        output = runner.run_bench(items=args.items, batches=args.batches)
    elif args.subcommand == "fault-replay":
        output = runner.run_fault_replay()
    else:
        raise ValueError(f"unsupported subcommand: {args.subcommand}")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
