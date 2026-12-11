"""M1 浸胶微批接入数据结构契约。"""

from __future__ import annotations

from dataclasses import dataclass

FEATURE_KEYS = (
    "rfl_solids_pct",
    "stretch_tension_n",
    "oven_zone_temp_c",
    "dwell_time_sec",
)


@dataclass(frozen=True, slots=True)
class DipSampleRecord:
    """单条浸胶热定型工况采样记录。"""

    sample_id: str
    roll_id: str
    oven_id: str
    cord_grade: str
    event_ts: int
    rfl_solids_pct: float
    stretch_tension_n: float
    oven_zone_temp_c: float
    dwell_time_sec: float
    peel_force_n: float
    slot_mask: int = 1
    rule_version: int = 1

    def canonical_key(self) -> tuple[str, str, str]:
        return (self.oven_id, self.roll_id, self.sample_id)

    def raw_vector(self) -> tuple[float, float, float, float]:
        return (
            self.rfl_solids_pct,
            self.stretch_tension_n,
            self.oven_zone_temp_c,
            self.dwell_time_sec,
        )


@dataclass(frozen=True, slots=True)
class MicroBatchSlice:
    """按固定微批宽度切分后的有效采样切片。"""

    slice_index: int
    rule_version: int
    watermark_ts: int
    records: tuple[DipSampleRecord, ...]
    padded_slots: int = 0


@dataclass(frozen=True, slots=True)
class IntakeStats:
    """接入阶段掩码、时间窗与撤回过滤统计。"""

    total_seen: int
    valid_kept: int
    masked_padding: int
    future_dropped: int
    expired_dropped: int
    retracted_dropped: int
    non_finite_dropped: int


@dataclass(frozen=True, slots=True)
class IntakeBatchEnvelope:
    """接入模块向归一化与归约阶段输出的规范批次包。"""

    batch_id: str
    rule_version: int
    watermark_ts: int
    slices: tuple[MicroBatchSlice, ...]
    stats: IntakeStats
