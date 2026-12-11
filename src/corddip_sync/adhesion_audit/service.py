"""M7 批前批后剥离力数值对账、五态等价对拍与 O(N) 性能基准服务。"""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Mapping, Sequence

from corddip_sync.delam_guard.contracts import DelamGuardVerdict
from corddip_sync.fabric_intake.contracts import IntakeBatchEnvelope
from corddip_sync.fabric_intake.service import FabricIntakeService
from corddip_sync.latex_norm.service import LatexNormService
from corddip_sync.oven_reduce.service import FixedExponentAccumulator, OvenReduceService
from corddip_sync.peel_accum.contracts import AccumulatedStepResult
from corddip_sync.peel_accum.service import PeelAccumService
from corddip_sync.roll_ledger.service import RollLedgerStore

from .contracts import (
    BatchReconciliationReport,
    FiveModeParityReport,
    LinearBenchReport,
    ModeOutcome,
)


class AdhesionAuditService:
    """负责五态批不变数值对拍、批前批后账实对账以及线性扩展基准评测。"""

    def __init__(
        self,
        ledger: RollLedgerStore,
        intake: FabricIntakeService,
        norm: LatexNormService,
        reducer: OvenReduceService,
        accum: PeelAccumService,
    ) -> None:
        self._ledger = ledger
        self._intake = intake
        self._norm = norm
        self._reducer = reducer
        self._accum = accum

    def run_five_mode_parity(
        self,
        raw_records: Sequence[Mapping[str, object]],
        rule_version: int,
        tolerance: float = 1e-11,
        seed: int = 202611,
    ) -> FiveModeParityReport:
        """执行单条、微批、全批、随机打乱与填充空位五种运行形态等价验证。"""
        base_rows = [dict(r) for r in raw_records]
        shuffled_rows = [dict(r) for r in raw_records]
        rng = random.Random(seed)
        rng.shuffle(shuffled_rows)
        padded_rows = self._intake.inject_padding_slots(base_rows, pad_count=5)

        mode_specs = (
            ("single_item", base_rows, 1),
            ("micro_batch_2", base_rows, 2),
            ("full_batch", base_rows, max(1, len(base_rows) + 4)),
            ("shuffled_records", shuffled_rows, 3),
            ("padded_slots", padded_rows, 3),
        )

        outcomes: list[ModeOutcome] = []
        for mode_name, rows, mb_size in mode_specs:
            outcomes.append(
                self._evaluate_single_mode(
                    mode_name=mode_name,
                    rows=rows,
                    rule_version=rule_version,
                    micro_batch_size=mb_size,
                )
            )

        ref = outcomes[0]
        max_w_drift = 0.0
        max_b_drift = 0.0
        max_l_drift = 0.0
        for item in outcomes[1:]:
            for idx in range(4):
                max_w_drift = max(max_w_drift, abs(item.weights_after[idx] - ref.weights_after[idx]))
            max_b_drift = max(max_b_drift, abs(item.bias_after - ref.bias_after))
            max_l_drift = max(max_l_drift, abs(item.mean_loss - ref.mean_loss))

        all_eq = (
            max_w_drift <= tolerance
            and max_b_drift <= tolerance
            and max_l_drift <= tolerance
            and all(o.valid_samples == ref.valid_samples for o in outcomes)
        )
        return FiveModeParityReport(
            rule_version=rule_version,
            tolerance=tolerance,
            all_equivalent=all_eq,
            max_weight_drift=max_w_drift,
            max_bias_drift=max_b_drift,
            max_loss_drift=max_l_drift,
            outcomes=tuple(outcomes),
        )

    def reconcile_batch(
        self,
        envelope: IntakeBatchEnvelope,
        step_result: AccumulatedStepResult,
        verdict: DelamGuardVerdict,
    ) -> BatchReconciliationReport:
        """核对批前有效样本剥离力均值与批后检查点参数变化是否一致。"""
        all_peels = [
            rec.peel_force_n
            for slc in envelope.slices
            for rec in slc.records
        ]
        mean_peel = (
            FixedExponentAccumulator.sum_exact(all_peels) / len(all_peels)
            if all_peels
            else 0.0
        )
        weight_delta_l2 = math.hypot(
            *[step_result.weights_after[i] - step_result.weights_before[i] for i in range(4)],
            step_result.bias_after - step_result.bias_before,
        )
        dropped = (
            envelope.stats.masked_padding
            + envelope.stats.future_dropped
            + envelope.stats.expired_dropped
            + envelope.stats.retracted_dropped
            + envelope.stats.non_finite_dropped
        )

        notes: list[str] = []
        if not all(math.isfinite(w) for w in step_result.weights_after):
            notes.append("non_finite_weights_detected")
        if step_result.rule_version != envelope.rule_version:
            notes.append("rule_version_drift_between_intake_and_step")
        if verdict.rule_version != envelope.rule_version:
            notes.append("rule_version_drift_between_intake_and_guard")
        if not step_result.replayed_from_receipt and envelope.stats.valid_kept > 0:
            expected_applied = sum(
                1
                for slc in envelope.slices
                for rec in slc.records
                if verdict.roll_weight_map.get(rec.roll_id, 1.0) > 0.0
            )
            if step_result.samples_applied != expected_applied:
                notes.append(
                    f"sample_count_mismatch(applied={step_result.samples_applied},expected={expected_applied})"
                )

        return BatchReconciliationReport(
            batch_id=envelope.batch_id,
            rule_version=envelope.rule_version,
            checkpoint_id=step_result.checkpoint_id,
            valid_samples=envelope.stats.valid_kept,
            dropped_samples=dropped,
            reconciled=len(notes) == 0,
            pre_batch_mean_peel_n=mean_peel,
            post_step_mean_loss=step_result.mean_loss,
            weight_delta_l2=weight_delta_l2,
            discrepancy_notes=tuple(notes),
        )

    def run_linear_benchmark(
        self,
        items_per_batch: int = 120,
        batch_count: int = 8,
        rule_version: int = 1,
    ) -> LinearBenchReport:
        """执行 O(N) 吞吐、P95 延迟与内存峰值采样评测。"""
        rule = self._ledger.fetch_rule_revision(rule_version)
        batches = [
            self._synthesize_records(items_per_batch, rule.watermark_ts, batch_idx)
            for batch_idx in range(batch_count)
        ]

        tracemalloc.start()
        latencies_ms: list[float] = []
        t0 = time.perf_counter()
        for idx, rows in enumerate(batches):
            bt0 = time.perf_counter()
            self._evaluate_single_mode(
                mode_name=f"bench-{idx}",
                rows=rows,
                rule_version=rule.rule_version,
                micro_batch_size=16,
            )
            latencies_ms.append((time.perf_counter() - bt0) * 1000.0)
        elapsed_ms = max(1e-6, (time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # 测量 1x 与 2x 规模耗时比以检验线性复杂度
        half_n = max(40, items_per_batch)
        rows_1x = self._synthesize_records(half_n, rule.watermark_ts, 901)
        rows_2x = self._synthesize_records(half_n * 2, rule.watermark_ts, 902)
        s1 = time.perf_counter()
        self._evaluate_single_mode("scale-1x", rows_1x, rule.rule_version, 16)
        d1 = max(1e-6, time.perf_counter() - s1)
        s2 = time.perf_counter()
        self._evaluate_single_mode("scale-2x", rows_2x, rule.rule_version, 16)
        d2 = max(1e-6, time.perf_counter() - s2)

        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1)
        total_items = items_per_batch * batch_count
        throughput = total_items / (elapsed_ms / 1000.0)

        return LinearBenchReport(
            items_per_batch=items_per_batch,
            batch_count=batch_count,
            total_items=total_items,
            elapsed_ms=round(elapsed_ms, 3),
            throughput_items_per_sec=round(throughput, 1),
            p95_batch_ms=round(sorted_lat[p95_idx], 3),
            peak_memory_kb=round(peak_bytes / 1024.0, 2),
            scaling_ratio_2x=round(d2 / d1, 3),
        )

    def _evaluate_single_mode(
        self,
        mode_name: str,
        rows: Sequence[Mapping[str, object]],
        rule_version: int,
        micro_batch_size: int,
    ) -> ModeOutcome:
        envelope = self._intake.ingest_batch(
            batch_id=f"parity-{mode_name}",
            raw_records=rows,
            rule_version=rule_version,
            micro_batch_size=micro_batch_size,
        )
        bundles = self._norm.normalize_envelope(envelope)
        state = self._accum.load_model_state(rule_version)
        reductions = [
            self._reducer.reduce_bundles([bundle], state.weights, state.bias)
            for bundle in bundles
        ]
        step = self._accum.accumulate_and_preview(
            reductions=reductions,
            rule_version=rule_version,
            batch_id=f"parity-{mode_name}",
            payload_hash=f"hash-{mode_name}",
        )
        return ModeOutcome(
            mode_name=mode_name,
            slice_count=len(envelope.slices),
            valid_samples=envelope.stats.valid_kept,
            mean_loss=step.mean_loss,
            clipped_grad_l2=step.clipped_grad_l2,
            weights_after=step.weights_after,
            bias_after=step.bias_after,
        )

    @staticmethod
    def _synthesize_records(count: int, watermark_ts: int, seed: int) -> list[dict[str, object]]:
        rng = random.Random(seed)
        ovens = ("OVEN-1", "OVEN-2", "OVEN-3")
        grades = ("NY66-1400D2", "NY66-1890D2", "NY6-1260D2")
        rows: list[dict[str, object]] = []
        for idx in range(count):
            rows.append(
                {
                    "sample_id": f"B{seed:03d}-{idx:05d}",
                    "roll_id": f"ROLL-{seed:03d}-{idx % 12:02d}",
                    "oven_id": ovens[idx % len(ovens)],
                    "cord_grade": grades[idx % len(grades)],
                    "event_ts": watermark_ts - 60 - (idx % 3600),
                    "rfl_solids_pct": 19.2 + rng.uniform(-0.8, 0.9),
                    "stretch_tension_n": 140.0 + rng.uniform(-9.0, 11.0),
                    "oven_zone_temp_c": 218.0 + rng.uniform(-3.0, 3.5),
                    "dwell_time_sec": 48.0 + rng.uniform(-2.5, 2.5),
                    "peel_force_n": 131.0 + rng.uniform(-8.0, 12.0),
                    "slot_mask": 1,
                }
            )
        return rows
