"""M1 多烘箱帘子布浸胶微批接入、换卷空位掩码与时间窗裁剪服务。"""

from __future__ import annotations

import math
from typing import Iterable, Mapping

from corddip_sync.roll_ledger.contracts import DipRuleRevision
from corddip_sync.roll_ledger.service import RollLedgerStore

from .contracts import DipSampleRecord, IntakeBatchEnvelope, IntakeStats, MicroBatchSlice

SENTINEL_ABS_LIMIT = 1e150


class FabricIntakeService:
    """负责多烘箱采样接入、换卷空位掩码剔除、未来时间窗截断与微批切片。"""

    def __init__(self, ledger: RollLedgerStore) -> None:
        self._ledger = ledger

    def ingest_batch(
        self,
        batch_id: str,
        raw_records: Iterable[Mapping[str, object] | DipSampleRecord],
        rule_version: int | None = None,
        micro_batch_size: int = 4,
        watermark_override: int | None = None,
    ) -> IntakeBatchEnvelope:
        if micro_batch_size < 1:
            raise ValueError("micro_batch_size must be >= 1")
        rule = self._ledger.fetch_rule_revision(rule_version)
        watermark_ts = rule.watermark_ts if watermark_override is None else int(watermark_override)
        window_start = watermark_ts - rule.lookback_window_sec

        valid_records: list[DipSampleRecord] = []
        total_seen = 0
        masked_padding = 0
        future_dropped = 0
        expired_dropped = 0
        retracted_dropped = 0
        non_finite_dropped = 0

        for item in raw_records:
            total_seen += 1
            rec = self._coerce_record(item, rule.rule_version)
            if rec.slot_mask == 0 or self._is_splice_padding(rec):
                masked_padding += 1
                continue
            if not self._all_finite_values(rec):
                non_finite_dropped += 1
                continue
            if rec.event_ts > watermark_ts:
                future_dropped += 1
                continue
            if rec.event_ts < window_start:
                expired_dropped += 1
                continue
            if self._ledger.is_roll_retracted(rec.roll_id, rule.rule_version):
                retracted_dropped += 1
                continue
            valid_records.append(rec)

        valid_records.sort(key=lambda r: r.canonical_key())
        slices = self._partition_slices(
            valid_records=valid_records,
            rule=rule,
            watermark_ts=watermark_ts,
            micro_batch_size=micro_batch_size,
        )
        stats = IntakeStats(
            total_seen=total_seen,
            valid_kept=len(valid_records),
            masked_padding=masked_padding,
            future_dropped=future_dropped,
            expired_dropped=expired_dropped,
            retracted_dropped=retracted_dropped,
            non_finite_dropped=non_finite_dropped,
        )
        return IntakeBatchEnvelope(
            batch_id=batch_id,
            rule_version=rule.rule_version,
            watermark_ts=watermark_ts,
            slices=tuple(slices),
            stats=stats,
        )

    def inject_padding_slots(
        self,
        records: list[dict[str, object]],
        pad_count: int,
    ) -> list[dict[str, object]]:
        """构造换卷接缝哨兵填充位，用于验证零贡献屏蔽。"""
        padded = [dict(row) for row in records]
        for idx in range(pad_count):
            padded.append(
                {
                    "sample_id": f"SPLICE-PAD-{idx:03d}",
                    "roll_id": "ROLL-SPLICE",
                    "oven_id": "OVEN-PAD",
                    "cord_grade": "NY66-1400D2",
                    "event_ts": 0,
                    "rfl_solids_pct": -999.0,
                    "stretch_tension_n": 999999.0,
                    "oven_zone_temp_c": -999.0,
                    "dwell_time_sec": -999.0,
                    "peel_force_n": 999999.0,
                    "slot_mask": 0,
                }
            )
        return padded

    @staticmethod
    def _coerce_record(
        item: Mapping[str, object] | DipSampleRecord,
        rule_version: int,
    ) -> DipSampleRecord:
        if isinstance(item, DipSampleRecord):
            return DipSampleRecord(
                sample_id=item.sample_id,
                roll_id=item.roll_id,
                oven_id=item.oven_id,
                cord_grade=item.cord_grade,
                event_ts=item.event_ts,
                rfl_solids_pct=item.rfl_solids_pct,
                stretch_tension_n=item.stretch_tension_n,
                oven_zone_temp_c=item.oven_zone_temp_c,
                dwell_time_sec=item.dwell_time_sec,
                peel_force_n=item.peel_force_n,
                slot_mask=item.slot_mask,
                rule_version=rule_version,
            )
        return DipSampleRecord(
            sample_id=str(item["sample_id"]),
            roll_id=str(item["roll_id"]),
            oven_id=str(item["oven_id"]),
            cord_grade=str(item.get("cord_grade", "NY66-1400D2")),
            event_ts=int(item["event_ts"]),
            rfl_solids_pct=float(item["rfl_solids_pct"]),
            stretch_tension_n=float(item["stretch_tension_n"]),
            oven_zone_temp_c=float(item["oven_zone_temp_c"]),
            dwell_time_sec=float(item["dwell_time_sec"]),
            peel_force_n=float(item["peel_force_n"]),
            slot_mask=int(item.get("slot_mask", 1)),
            rule_version=rule_version,
        )

    @staticmethod
    def _is_splice_padding(rec: DipSampleRecord) -> bool:
        if rec.roll_id.startswith("ROLL-SPLICE") or rec.sample_id.startswith("SPLICE-PAD"):
            return True
        return False

    @staticmethod
    def _all_finite_values(rec: DipSampleRecord) -> bool:
        vals = (
            rec.rfl_solids_pct,
            rec.stretch_tension_n,
            rec.oven_zone_temp_c,
            rec.dwell_time_sec,
            rec.peel_force_n,
        )
        return all(math.isfinite(v) and abs(v) <= SENTINEL_ABS_LIMIT for v in vals)

    @staticmethod
    def _partition_slices(
        valid_records: list[DipSampleRecord],
        rule: DipRuleRevision,
        watermark_ts: int,
        micro_batch_size: int,
    ) -> list[MicroBatchSlice]:
        if not valid_records:
            return []
        slices: list[MicroBatchSlice] = []
        for idx in range(0, len(valid_records), micro_batch_size):
            chunk = tuple(valid_records[idx : idx + micro_batch_size])
            pad_needed = max(0, micro_batch_size - len(chunk))
            slices.append(
                MicroBatchSlice(
                    slice_index=len(slices),
                    rule_version=rule.rule_version,
                    watermark_ts=watermark_ts,
                    records=chunk,
                    padded_slots=pad_needed,
                )
            )
        return slices
